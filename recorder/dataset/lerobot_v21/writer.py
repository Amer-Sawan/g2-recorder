"""LeRobot v2.1 dataset writer — per-episode files, JSONL metadata.

v2.1 is the format Isaac-GR00T consumes natively; recording it directly removes
the v3→v2.1 conversion step (and its double disk cost) from the training
pipeline. The on-disk layout matches what Isaac-GR00T's ``convert_v3_to_v2.py``
emits — including the ``data_path``/``video_path``/``chunks_size``/``splits``
keys its loaders read (``groot-finetune-g2`` had to backfill those for datasets
that omit them, so we emit them from the start):

    meta/info.json                  codebase_version "v2.1", legacy path templates
    meta/episodes.jsonl             one row per episode (+ operator, training_pose_id)
    meta/episodes_stats.jsonl       per-episode feature statistics
    meta/tasks.jsonl                task registry
    meta/stats.json                 aggregated dataset statistics
    data/chunk-XXX/episode_XXXXXX.parquet          one parquet per episode
    videos/chunk-XXX/<video_key>/episode_XXXXXX.mp4  one mp4 per episode and camera

Streaming-wise v2.1 is *simpler* than v3: no concatenated videos, no size-based
file rolling, no dataset_from/to_index surgery — appending an episode is
appending files, which also makes resume trivial.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from recorder.dataset.features import (
    frame_suffix_for_key,
    is_metric_depth_key,
    video_codec_for_key,
)
from recorder.dataset.lerobot.compute_stats import aggregate_stats, compute_episode_stats
from recorder.dataset.lerobot.image_writer import AsyncImageWriter
from recorder.dataset.lerobot.utils import (
    DEFAULT_FEATURES,
    DEFAULT_IMAGE_PATH,
    cast_stats_to_numpy,
    get_hf_features_from_features,
    serialize_dict,
    write_info,
)
from recorder.dataset.lerobot.video_utils import encode_video_frames, get_video_info
from recorder.dataset.training_pose import (
    TRAINING_POSE_KEY,
    TrainingPosePolicy,
    pose_from_info,
    resolve_training_pose,
)
from recorder.models import TrainingPose

RESCUE_DIR = ".rescue"  # takes that could not be saved (hidden: outside the upload tree)
CODEBASE_VERSION = "v2.1"
CHUNKS_SIZE = 1000

DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

EPISODES_PATH = "meta/episodes.jsonl"
EPISODES_STATS_PATH = "meta/episodes_stats.jsonl"
TASKS_PATH = "meta/tasks.jsonl"
STATS_PATH = "meta/stats.json"
INFO_PATH = "meta/info.json"


def _write_text_atomic(path: Path, text: str) -> None:
    """tmp + rename: a crash mid-write must not leave a truncated metadata file."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _encode_episode_video(imgs_dir: str, dest: str, fps: int, vcodec: str) -> None:
    """Top-level so ProcessPoolExecutor can pickle it (one worker per camera)."""
    encode_video_frames(Path(imgs_dir), Path(dest), fps, vcodec=vcodec, overwrite=True)


def _lower_process_priority(nice: int) -> None:
    """Pool initializer: a background encode yields to the capture path."""
    import contextlib
    import os

    if nice > 0:
        with contextlib.suppress(OSError):
            os.nice(nice)


@dataclass
class PendingV21Episode:
    """A detached v2.1 episode: column buffers + frame paths + per-episode
    attribution frozen at detach time."""

    episode_index: int
    frame_count: int
    columns: dict[str, list] = field(repr=False)
    image_paths: dict[str, list[str]] = field(repr=False)
    task_description: str = ""
    operator: str = ""
    training_pose_id: str = ""
    started_unix: float = 0.0
    chassis_offset: tuple[float, float] = (0.0, 0.0)


class LeRobotV21DatasetWriter:
    """Same surface as the v3 writer (recorder.dataset.base.DatasetWriter).

    Two-phase saves: `detach_episode` freezes the buffers under the
    index the episode was recorded at (num_episodes + pending) and resets them;
    `save_detached` writes the files and is the only path that touches
    info/tasks/stats — it may run on a background thread while add_frame fills
    the next buffer. Call `save_detached` in detach order.

    Resumes an existing v2.1 dataset when ``<storage>/<id>/meta/info.json`` is
    present, with the same embodiment guard as v3 (the fingerprint fields
    live in the same place in both formats).
    """

    def __init__(
        self,
        storage_path: Path,
        dataset_id: str,
        robot_type: str,
        fps: int,
        features: dict,
        task_description: str = "teleoperation",
        vcodec: str = "auto",
        training_pose: TrainingPose | None = None,
        training_pose_policy: TrainingPosePolicy | None = None,
        encoder_nice: int = 0,
    ) -> None:
        from recorder.dataset.writer import DEFAULT_TASK, _assert_resume_compatible

        if not features:
            raise ValueError("features dict is required (see recorder.dataset.features).")

        self.root = Path(storage_path) / dataset_id
        self._fps = fps
        self._vcodec = vcodec
        self._encoder_nice = encoder_nice
        # detached-but-unsaved episodes; the live buffer records at
        # num_episodes + pending
        self._pending = 0
        self._lock = threading.Lock()
        # info.json is rewritten by the saver (totals) and by set_training_pose
        # (control path) — serialise the two
        self._info_lock = threading.Lock()
        self._task_description = task_description or DEFAULT_TASK
        self._operator = ""
        self._episode_started_unix = 0.0
        self._chassis_offset = (0.0, 0.0)
        # Frame images are written off-thread, like the v3 path: ~90 synchronous
        # filesystem writes/s (3 cams × 30 fps) in the dora tick handler blow
        # the 33 ms budget on any flash-write stall and the staleness gate then
        # drops real frames. save/discard drain the queue before touching disk.
        self._image_writer = AsyncImageWriter(num_processes=0, num_threads=4)

        if (self.root / INFO_PATH).exists():
            self._info = json.loads((self.root / INFO_PATH).read_text())
            for ft in self._info["features"].values():
                # JSON round-trip turns shape tuples into lists; the hf-features
                # builder keys scalar detection on the (1,) tuple — normalise back.
                ft["shape"] = tuple(ft["shape"])
            _assert_resume_compatible(self._info, fps, features, expected_version="v2.1")
            pose, write_pose = resolve_training_pose(
                pose_from_info(self._info), training_pose, training_pose_policy
            )
            self._tasks = self._load_tasks()
            self._stats = self._load_global_stats()
            # A crash between the episodes.jsonl append and the info.json rewrite
            # (the last step of a save) leaves a row for an episode info.json
            # does not count; the retake would append a duplicate index.
            self._truncate_jsonl(EPISODES_PATH)
            self._truncate_jsonl(EPISODES_STATS_PATH)
            self.resumed = True
        else:
            self._info = {
                "codebase_version": CODEBASE_VERSION,
                "robot_type": robot_type,
                "total_episodes": 0,
                "total_frames": 0,
                "total_tasks": 0,
                "total_videos": 0,
                "total_chunks": 0,
                "chunks_size": CHUNKS_SIZE,
                "fps": fps,
                "splits": {},
                "data_path": DATA_PATH,
                "video_path": VIDEO_PATH,
                "features": {**features, **DEFAULT_FEATURES},
            }
            pose, write_pose = training_pose, training_pose is not None
            self._tasks = {}
            self._stats = None
            self.root.mkdir(parents=True, exist_ok=True)
            write_info(self._info, self.root)
            self.resumed = False

        self.training_pose = pose
        if write_pose and pose is not None:
            self._write_training_pose(pose)

        self._features: dict = dict(self._info["features"])
        self._video_keys = [k for k, ft in self._features.items() if ft["dtype"] == "video"]
        self._hf_features = get_hf_features_from_features(self._features)
        self._reset_buffer()
        # Frames sitting in the NEXT episode's dir can only come from a take
        # killed mid-recording (save and discard both clean up after
        # themselves). The encoder globs the whole dir, so they would be packed
        # into the next take's video — video rows > data rows.
        self._delete_frame_dirs(self.num_episodes(), reason="unfinished take")

    # ── writer surface ─────────────────────────────────────────────────────────

    def num_episodes(self) -> int:
        """Episodes already on disk (the next episode's index)."""
        return int(self._info["total_episodes"])

    def set_task_description(self, task_description: str) -> None:
        if task_description:
            self._task_description = task_description

    def set_operator(self, operator: str) -> None:
        self._operator = operator

    def set_chassis_offset(self, dx_m: float, dy_m: float) -> None:
        self._chassis_offset = (dx_m, dy_m)

    def set_training_pose(self, pose: TrainingPose) -> None:
        self.training_pose = pose
        self._write_training_pose(pose)

    def add_frame(self, observation: dict, action: dict) -> None:
        if self._frame_count == 0:
            import time

            self._episode_started_unix = time.time()
        episode_index = self._episode_index
        frame_index = self._frame_count
        for key, value in {**observation, **action}.items():
            feature = self._features.get(key)
            if feature is None:
                raise ValueError(f"unknown feature '{key}' (not in the dataset features)")
            if feature["dtype"] == "video":
                self._image_paths[key].append(
                    str(self._write_camera_frame(key, episode_index, frame_index, value))
                )
            else:
                self._columns[key].append(np.asarray(value, dtype=feature["dtype"]))
        self._frame_count += 1

    def get_frame_count(self) -> int:
        return self._frame_count

    def _next_episode_index(self) -> int:
        """The index the live buffer records under — fixed when the buffer was
        created (see _reset_buffer), never recomputed per frame."""
        return self._episode_index

    def detach_episode(self) -> PendingV21Episode:
        """Freeze the buffered episode under its recording index; reset buffers."""
        if self._frame_count == 0:
            raise ValueError("cannot save an episode with 0 frames")
        with self._lock:
            pending = PendingV21Episode(
                episode_index=self._episode_index,
                frame_count=self._frame_count,
                columns=self._columns,
                image_paths=self._image_paths,
                task_description=self._task_description,
                operator=self._operator,
                training_pose_id=self.training_pose.id if self.training_pose else "",
                started_unix=self._episode_started_unix,
                chassis_offset=self._chassis_offset,
            )
            self._pending += 1
            self._reset_buffer()
        return pending

    def save_detached(self, pending: PendingV21Episode) -> int:
        try:
            # stats sample and the encoder glob the frame files — every queued
            # image write must be on disk first (the queue also carries the
            # next episode's frames; it drains at write speed, so this is short)
            self._image_writer.wait_until_done()
            episode_index = pending.episode_index
            if episode_index != self.num_episodes():
                raise RuntimeError(
                    f"episode {episode_index} saved out of order (dataset has "
                    f"{self.num_episodes()} episodes) — an earlier save failed?"
                )
            length = pending.frame_count
            chunk = episode_index // int(self._info["chunks_size"])

            buffer = self._episode_arrays(
                pending.columns, pending.task_description, episode_index, length
            )
            stats = compute_episode_stats({**buffer, **pending.image_paths}, self._features)

            self._write_data_parquet(buffer, chunk, episode_index)
            self._encode_videos(pending.image_paths, chunk, episode_index)
            self._append_jsonl(
                EPISODES_PATH,
                {
                    "episode_index": episode_index,
                    "tasks": [pending.task_description],
                    "length": length,
                    # per-episode attribution + recording wall time;
                    # JSONL rows are schema-free and the LeRobot/GR00T loaders read
                    # only the standard keys, so extras never affect training
                    "operator": pending.operator,
                    "training_pose_id": pending.training_pose_id,
                    "recorded_at_unix": pending.started_unix,
                    "chassis_offset_x": pending.chassis_offset[0],
                    "chassis_offset_y": pending.chassis_offset[1],
                },
            )
            self._append_jsonl(
                EPISODES_STATS_PATH,
                {"episode_index": episode_index, "stats": serialize_dict(stats)},
            )
            self._write_global_stats(stats)
            self._update_info_totals(length)
            self._delete_frame_dirs(episode_index)
        finally:
            with self._lock:
                self._pending -= 1
                if self._frame_count == 0:
                    # an idle buffer follows the disk: a failed save leaves its
                    # index unclaimed and the next take must record under it
                    self._episode_index = self.num_episodes() + self._pending
        return episode_index

    def save_episode(self) -> int:
        return self.save_detached(self.detach_episode())

    def rescue_detached(self, pending: PendingV21Episode) -> Path:
        """Keep a detached take that cannot be saved into the dataset (its
        index is burnt by an earlier failed save): the column buffers go to a
        parquet, the camera frame dirs move next to it, under the hidden
        `.rescue/` (never part of the upload tree, never touched by the
        leftover-frame cleanup at open)."""
        import time

        import pyarrow as pa
        import pyarrow.parquet as pq

        self._image_writer.wait_until_done()
        dest = self.root / RESCUE_DIR / f"episode-{pending.episode_index:06d}-{int(time.time())}"
        dest.mkdir(parents=True, exist_ok=True)
        columns = {key: np.stack(values) for key, values in pending.columns.items() if values}
        columns["frame_index"] = np.arange(pending.frame_count, dtype=np.int64)
        columns["timestamp"] = (np.arange(pending.frame_count) / self._fps).astype(np.float64)
        pq.write_table(pa.table({k: v.tolist() for k, v in columns.items()}), dest / "data.parquet")
        for key, paths in pending.image_paths.items():
            if paths:
                src = Path(paths[0]).parent
                if src.is_dir():
                    shutil.move(str(src), str(dest / key))
        (dest / "meta.json").write_text(
            json.dumps(
                {
                    "episode_index": pending.episode_index,
                    "frames": pending.frame_count,
                    "task": pending.task_description,
                    "operator": pending.operator,
                    "training_pose_id": pending.training_pose_id,
                    "recorded_at_unix": pending.started_unix,
                    "chassis_offset_x": pending.chassis_offset[0],
                    "chassis_offset_y": pending.chassis_offset[1],
                    "fps": self._fps,
                    "reason": "an earlier save of this dataset failed; index unavailable",
                },
                indent=2,
            )
        )
        return dest

    def discard_episode(self) -> None:
        # Drain queued image writes BEFORE deleting: a write completing after
        # the delete would resurrect the discarded take's frames in the dir.
        self._image_writer.wait_until_done()
        # Delete the frame dirs for ALL camera keys (video included) — a discarded
        # episode does not advance the index, so a longer discarded take would
        # otherwise leak its extra frames into the retake's video (fix ecb97b8).
        self._delete_frame_dirs(self._next_episode_index())
        with self._lock:
            self._reset_buffer()

    def finalize(self) -> None:
        """Nothing buffered across episodes in v2.1 — every save is complete."""
        if self._pending:
            raise RuntimeError(
                f"finalize with {self._pending} episode save(s) pending — drain the saver first"
            )

    def close(self) -> None:
        self._image_writer.stop()
        self._frame_count = 0

    # ── internals ──────────────────────────────────────────────────────────────

    def _reset_buffer(self) -> None:
        # The recording index is FIXED here, for the whole life of the buffer.
        # Recomputing it per frame (num_episodes + pending) raced the saver:
        # `total_episodes` rises in _update_info_totals before `_pending` drops
        # in save_detached's finally, and every frame sampled inside that
        # window (write_info + three rmtree's) landed one index too high — in a
        # dir that did not exist yet (write swallowed → mp4 shorter than the
        # parquet) or in the NEXT take's dir. Seen in practice.
        # Callers hold self._lock or run before any saver exists.
        self._episode_index = self.num_episodes() + self._pending
        self._frame_count = 0
        self._columns: dict[str, list] = {
            k: []
            for k, ft in self._features.items()
            if ft["dtype"] != "video" and k not in DEFAULT_FEATURES
        }
        self._image_paths: dict[str, list[str]] = {k: [] for k in self._video_keys}

    def _write_camera_frame(
        self, key: str, episode_index: int, frame_index: int, value: object
    ) -> Path:
        path = self.root / DEFAULT_IMAGE_PATH.format(
            image_key=key, episode_index=episode_index, frame_index=frame_index
        )
        if frame_index == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, (bytes, bytearray)):
            # raw pre-encoded camera frame — written verbatim (the 3→30 fps
            # lesson); the video encoder reads the file directly at
            # save_episode. The suffix comes from the *feature* (which camera
            # this is), not from the payload's type — depth arrives as bytes
            # too, and writing it as .jpg would hand the encoder a file whose
            # name lies about its contents.
            path = path.with_suffix(frame_suffix_for_key(key))
        self._image_writer.save_image(value, path)
        return path

    def _episode_arrays(
        self, columns: dict[str, list], task: str, episode_index: int, length: int
    ) -> dict[str, np.ndarray]:
        start = int(self._info["total_frames"])
        arrays: dict[str, np.ndarray] = {key: np.stack(values) for key, values in columns.items()}
        arrays["timestamp"] = (np.arange(length) / self._fps).astype(np.float64)
        arrays["frame_index"] = np.arange(length, dtype=np.int64)
        arrays["episode_index"] = np.full((length,), episode_index, dtype=np.int64)
        arrays["index"] = np.arange(start, start + length, dtype=np.int64)
        arrays["task_index"] = np.full((length,), self._task_index(task), dtype=np.int64)
        return arrays

    def _write_data_parquet(self, arrays: dict, chunk: int, episode_index: int) -> None:
        import datasets

        path = self.root / DATA_PATH.format(episode_chunk=chunk, episode_index=episode_index)
        path.parent.mkdir(parents=True, exist_ok=True)
        ep_dict = {key: arrays[key] for key in self._hf_features}
        datasets.Dataset.from_dict(ep_dict, features=self._hf_features, split="train").to_parquet(
            path
        )

    def _encode_videos(self, image_paths: dict[str, list], chunk: int, episode_index: int) -> None:
        # Per-camera codec: metric depth must not inherit the lossy colour
        # settings, so the depth job gets a lossless codec while the three
        # colour cameras keep whatever the dataset was configured with.
        jobs = {
            key: (
                str(Path(image_paths[key][0]).parent),
                str(
                    self.root
                    / VIDEO_PATH.format(
                        episode_chunk=chunk, video_key=key, episode_index=episode_index
                    )
                ),
                video_codec_for_key(key, self._vcodec),
            )
            for key in self._video_keys
        }
        if len(jobs) > 1:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=len(jobs),
                initializer=_lower_process_priority,
                initargs=(self._encoder_nice,),
            ) as pool:
                futures = [
                    pool.submit(_encode_episode_video, imgs, dest, self._fps, vcodec)
                    for imgs, dest, vcodec in jobs.values()
                ]
                for future in futures:
                    future.result()
        else:
            for imgs, dest, vcodec in jobs.values():
                _encode_episode_video(imgs, dest, self._fps, vcodec)

        for key in self._video_keys:
            if not self._features[key].get("info"):
                video_path = self.root / VIDEO_PATH.format(
                    episode_chunk=chunk, video_key=key, episode_index=episode_index
                )
                self._features[key]["info"] = get_video_info(
                    video_path, is_depth_map=is_metric_depth_key(key)
                )
                self._info["features"][key]["info"] = self._features[key]["info"]

    def _task_index(self, task: str) -> int:
        if task not in self._tasks:
            self._tasks[task] = len(self._tasks)
            lines = [
                json.dumps({"task_index": index, "task": text}, ensure_ascii=False)
                for text, index in sorted(self._tasks.items(), key=lambda kv: kv[1])
            ]
            _write_text_atomic(self.root / TASKS_PATH, "\n".join(lines) + "\n")
        return self._tasks[task]

    def _load_tasks(self) -> dict[str, int]:
        path = self.root / TASKS_PATH
        if not path.exists():
            return {}
        tasks: dict[str, int] = {}
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                tasks[row["task"]] = int(row["task_index"])
        return tasks

    def _load_global_stats(self) -> dict | None:
        path = self.root / STATS_PATH
        if not path.exists():
            return None
        return cast_stats_to_numpy(json.loads(path.read_text()))

    def _write_global_stats(self, episode_stats: dict) -> None:
        self._stats = (
            aggregate_stats([self._stats, episode_stats])
            if self._stats is not None
            else episode_stats
        )
        _write_text_atomic(
            self.root / STATS_PATH,
            json.dumps(serialize_dict(self._stats), indent=4, ensure_ascii=False),
        )

    def _truncate_jsonl(self, rel_path: str) -> None:
        path = self.root / rel_path
        if not path.exists():
            return
        total = self.num_episodes()
        rows = [line for line in path.read_text().splitlines() if line.strip()]
        kept = [line for line in rows if int(json.loads(line)["episode_index"]) < total]
        if len(kept) != len(rows):
            print(
                f"[writer] dropped {len(rows) - len(kept)} row(s) of {rel_path} beyond "
                f"total_episodes={total} (a save was interrupted before info.json)",
                flush=True,
            )
            _write_text_atomic(path, "".join(line + "\n" for line in kept))

    def _append_jsonl(self, rel_path: str, row: dict) -> None:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _update_info_totals(self, length: int) -> None:
        info = self._info
        info["total_episodes"] += 1
        info["total_frames"] += length
        info["total_tasks"] = len(self._tasks)
        info["total_videos"] = info["total_episodes"] * len(self._video_keys)
        info["total_chunks"] = math.ceil(info["total_episodes"] / info["chunks_size"])
        info["splits"] = {"train": f"0:{info['total_episodes']}"}
        with self._info_lock:
            write_info(info, self.root)

    def _write_training_pose(self, pose: TrainingPose) -> None:
        with self._info_lock:
            self._info[TRAINING_POSE_KEY] = pose.model_dump()
            write_info(self._info, self.root)

    def _delete_frame_dirs(self, episode_index: int, reason: str = "") -> None:
        import contextlib
        import os

        for key in self._video_keys:
            img_dir = (
                self.root
                / DEFAULT_IMAGE_PATH.format(
                    image_key=key, episode_index=episode_index, frame_index=0
                )
            ).parent
            if img_dir.is_dir():
                shutil.rmtree(img_dir)
                if reason:
                    print(
                        f"[writer] dropped leftover camera frames of an "
                        f"{reason} (episode {episode_index}, key {key})",
                        flush=True,
                    )
            # drop the now-empty images/<key>/ and images/ parents: `images` is a
            # stray top-level entry the dataset tree must not contain
            for parent in (img_dir.parent, img_dir.parent.parent):
                with contextlib.suppress(OSError):
                    os.rmdir(parent)

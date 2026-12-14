"""LeRobot v3.0 dataset writer over the vendored torch-free write path."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from recorder.dataset.features import CAMERA_KEY_PREFIX
from recorder.dataset.training_pose import (
    TRAINING_POSE_KEY,
    TrainingPosePolicy,
    pose_from_info,
    resolve_training_pose,
)
from recorder.models import TrainingPose

DEFAULT_TASK = "teleoperation"
_IMAGE_WRITER_THREADS = 4
_METADATA_BUFFER_SIZE = 1  # flush the episodes parquet after every episode

# Extra per-episode columns written into meta/episodes (operator, pose, chassis offset + recording
# wall time). Always present (empty string / 0.0, never a missing column):
# appended episode parquets must keep an identical schema or reading the
# meta/episodes directory breaks. Non-standard keys are ignored by the LeRobot
# loaders (they read episode_index/tasks/length), so training compatibility is
# unaffected.
EPISODE_METADATA_KEYS = (
    "operator",
    "training_pose_id",
    "recorded_at_unix",
    "chassis_offset_x",
    "chassis_offset_y",
)


@dataclass
class PendingV3Episode:
    """A detached v3 episode: the vendored episode buffer plus the per-episode
    metadata frozen at detach time."""

    episode_index: int
    frame_count: int
    buffer: dict = field(repr=False)
    metadata: dict = field(repr=False)


class LeRobotDatasetWriter:
    """Buffers frames and writes LeRobot v3 episodes via the vendored dataset.

    Saves are two-phase: `detach_episode` hands the buffered episode
    out with its index already allocated and starts a fresh buffer;
    `save_detached` persists it and is the ONLY path that touches the dataset's
    metadata/parquet/video state — so it may run on a background thread while
    `add_frame` fills the next buffer. Call `save_detached` in detach order.

    If the target dataset already exists on disk (``<storage>/<id>/meta/info.json``)
    the writer **resumes** it: episodes are appended with continuing indices and
    chunk/file numbering rather than overwriting. The vendored write path supports
    this — on the first ``save_episode`` after reopening it reads the last episode's
    chunk/file/frame indices and carries on. Appending requires the embodiment to be
    identical (fps, action/state shapes + joint names, camera set) so downstream tools'
    embodiment fingerprint stays stable; a mismatch raises rather than corrupting the
    dataset. Pass a stable ``dataset_id`` across a campaign to append into one dataset.
    """

    def __init__(
        self,
        storage_path: Path,
        dataset_id: str,
        robot_type: str,
        fps: int,
        features: dict,
        task_description: str = DEFAULT_TASK,
        vcodec: str = "auto",
        training_pose: TrainingPose | None = None,
        training_pose_policy: TrainingPosePolicy | None = None,
        encoder_nice: int = 0,
    ) -> None:
        from recorder.dataset.lerobot.lerobot_dataset import LeRobotDataset
        from recorder.dataset.lerobot.utils import load_info

        if not features:
            raise ValueError("features dict is required (see recorder.dataset.features).")

        root = Path(storage_path) / dataset_id
        repo_id = f"g2-recorder/{dataset_id}"
        self._episode_metadata_keys = EPISODE_METADATA_KEYS
        if (root / "meta" / "info.json").exists():
            # Resume an existing dataset: validate the embodiment *before* opening (so
            # an incompatible append never spins up image-writer threads), then load
            # its metadata and append to it.
            info = load_info(root)
            _assert_resume_compatible(info, fps, features)
            # The pose conflict must also resolve before opening (same clean-idle rule).
            pose, write_pose = resolve_training_pose(
                pose_from_info(info), training_pose, training_pose_policy
            )
            self._dataset = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                vcodec=vcodec,
                image_writer_threads=_IMAGE_WRITER_THREADS,
                encoder_nice=encoder_nice,
            )
            self._dataset.meta.metadata_buffer_size = _METADATA_BUFFER_SIZE
            self.resumed = True
            self._restrict_metadata_to_existing_columns()
        else:
            pose, write_pose = training_pose, training_pose is not None
            self._dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=fps,
                features=features,
                robot_type=robot_type,
                root=root,
                use_videos=True,
                image_writer_threads=_IMAGE_WRITER_THREADS,
                vcodec=vcodec,
                metadata_buffer_size=_METADATA_BUFFER_SIZE,
                encoder_nice=encoder_nice,
            )
            self.resumed = False
        self._discard_leftover_frames()
        self.training_pose = pose
        if write_pose and pose is not None:
            self._write_training_pose(pose)
        self._task_description = task_description or DEFAULT_TASK
        self._operator = ""
        self._chassis_offset = (0.0, 0.0)
        self._frame_count = 0
        # Wall clock of the episode's first frame — "when was this recorded",
        # written to the episode metadata as recorded_at_unix.
        self._episode_started_unix = 0.0
        # Detached episodes whose save has not completed yet. The live
        # buffer's index is num_episodes + pending — the index a detached
        # episode will land at, not the one on disk right now.
        self._pending = 0
        self._lock = threading.Lock()

    def _discard_leftover_frames(self) -> None:
        """Drop camera frames left by a take that never completed.

        save_episode and discard_episode both clean up after themselves, so
        frames sitting in the NEXT episode's dir at open time can only come
        from a take killed mid-recording (crash, stack restart, power loss).
        The encoder globs the whole dir, so leaving them means the retake's mp4
        carries the dead take's tail frames — video rows > data rows, the same
        corruption the discard fix closed for the discard path.
        """
        removed = self._dataset.remove_frame_dirs(self._dataset.num_episodes)
        if removed:
            print(
                f"[writer] dropped leftover camera frames of an unfinished take "
                f"(episode {self._dataset.num_episodes}, {removed} camera dir(s))",
                flush=True,
            )

    def _restrict_metadata_to_existing_columns(self) -> None:
        """Appended episode rows must match the existing meta/episodes schema.

        An older dataset has no operator/training_pose_id
        columns; appending rows that add them would give the episodes directory
        mixed parquet schemas and break reading it back as one dataset. Drop the
        unknown keys (and say so) instead of corrupting the campaign.
        """
        episodes = self._dataset.meta.episodes
        if episodes is None:
            return  # no episode rows yet — the appended row defines the schema
        allowed = tuple(k for k in EPISODE_METADATA_KEYS if k in episodes.column_names)
        if allowed != self._episode_metadata_keys:
            skipped = sorted(set(EPISODE_METADATA_KEYS) - set(allowed))
            print(
                f"[writer] resumed dataset predates episode metadata column(s) "
                f"{skipped} — not recording them for appended episodes",
                flush=True,
            )
            self._episode_metadata_keys = allowed

    def num_episodes(self) -> int:
        """Episodes already on disk (the next episode's index)."""
        return self._dataset.num_episodes

    def set_task_description(self, task_description: str) -> None:
        if task_description:
            self._task_description = task_description

    def set_operator(self, operator: str) -> None:
        """Operator name pinned to episodes saved from now on."""
        self._operator = operator

    def set_chassis_offset(self, dx_m: float, dy_m: float) -> None:
        """Chassis start-offset (vs. the campaign start position) recorded with
        the episodes saved from now on."""
        self._chassis_offset = (dx_m, dy_m)

    def set_training_pose(self, pose: TrainingPose) -> None:
        """(Re)define the dataset's training pose mid-campaign.

        Episodes saved from now on reference the new pose id; the dataset-wide
        definition in info.json is replaced (the per-episode ids keep the history
        attributable).
        """
        self.training_pose = pose
        self._write_training_pose(pose)

    def _write_training_pose(self, pose: TrainingPose) -> None:
        from recorder.dataset.lerobot.utils import write_info

        self._dataset.meta.info[TRAINING_POSE_KEY] = pose.model_dump()
        write_info(self._dataset.meta.info, self._dataset.meta.root)

    def add_frame(self, observation: dict, action: dict) -> None:
        if self._frame_count == 0:
            import time

            self._episode_started_unix = time.time()
        frame = {**observation, **action, "task": self._task_description}
        for key, value in frame.items():
            if key == "task" or not isinstance(value, (list, tuple)):
                continue
            feature = self._dataset.features.get(key)
            if feature and feature["dtype"] not in ("image", "video", "string"):
                frame[key] = np.asarray(value, dtype=feature["dtype"])
        self._dataset.add_frame(frame)
        self._frame_count += 1

    def get_frame_count(self) -> int:
        return self._frame_count

    def _episode_metadata(self) -> dict:
        values = {
            "operator": self._operator,
            "training_pose_id": self.training_pose.id if self.training_pose else "",
            "recorded_at_unix": self._episode_started_unix,
            "chassis_offset_x": self._chassis_offset[0],
            "chassis_offset_y": self._chassis_offset[1],
        }
        return {key: values[key] for key in self._episode_metadata_keys}

    def _next_episode_index(self) -> int:
        with self._lock:
            return self._dataset.num_episodes + self._pending

    def detach_episode(self) -> PendingV3Episode:
        """Freeze the buffered episode and start a fresh buffer (fast, no I/O).

        The episode keeps the index its buffer was created with; the new buffer
        gets the next one, so indices are fixed at detach time and the saves —
        run in detach order — find the dataset exactly as they expect it.
        """
        buffer = self._dataset.episode_buffer
        if buffer is None or buffer["size"] == 0:
            raise ValueError("cannot save an episode with 0 frames")
        pending = PendingV3Episode(
            episode_index=int(buffer["episode_index"]),
            frame_count=int(buffer["size"]),
            buffer=buffer,
            metadata=self._episode_metadata(),
        )
        with self._lock:
            self._pending += 1
            next_index = self._dataset.num_episodes + self._pending
        self._dataset.episode_buffer = self._dataset.create_episode_buffer(next_index)
        self._frame_count = 0
        return pending

    def save_detached(self, pending: PendingV3Episode) -> int:
        """Persist a detached episode (stats, encode, parquet, metadata).

        Touches only dataset state the sampling thread never reads; safe to
        run on the saver thread while add_frame fills the next buffer.
        """
        try:
            self._dataset.save_episode(episode_data=pending.buffer, extra_metadata=pending.metadata)
            # Close the streaming parquet writers NOW, not at finalize: their
            # footers are written on close, and a crash/SIGKILL with them open
            # lost every episode since the dataset was opened, not just the
            # in-flight one. The next save rolls to a
            # new data/meta file (one file per episode) instead of reopening.
            self._dataset.finalize()
        finally:
            with self._lock:
                self._pending -= 1
        return pending.episode_index

    def save_episode(self) -> int:
        return self.save_detached(self.detach_episode())

    def rescue_detached(self, pending: PendingV3Episode) -> Path:
        """Keep a detached take whose index is burnt by an earlier failed save
        (see the v2.1 writer): scalar/array columns to a parquet, the camera
        frame dirs moved next to it under the hidden `.rescue/`."""
        import json
        import shutil
        import time

        import pyarrow as pa
        import pyarrow.parquet as pq

        if self._dataset.image_writer is not None:
            self._dataset.image_writer.wait_until_done()
        root = self._dataset.root
        dest = root / ".rescue" / f"episode-{pending.episode_index:06d}-{int(time.time())}"
        dest.mkdir(parents=True, exist_ok=True)
        columns = {}
        for key, values in pending.buffer.items():
            if key in ("size", "episode_index") or key.startswith(CAMERA_KEY_PREFIX):
                continue
            if isinstance(values, list) and len(values) == pending.frame_count:
                columns[key] = [v.tolist() if isinstance(v, np.ndarray) else v for v in values]
        pq.write_table(pa.table(columns), dest / "data.parquet")
        for key in pending.buffer:
            if key.startswith(CAMERA_KEY_PREFIX):
                src = self._dataset._get_image_file_dir(pending.episode_index, key)
                if src.is_dir():
                    shutil.move(str(src), str(dest / key))
        (dest / "meta.json").write_text(
            json.dumps(
                {
                    "episode_index": pending.episode_index,
                    "frames": pending.frame_count,
                    **pending.metadata,
                    "fps": self._dataset.fps,
                    "reason": "an earlier save of this dataset failed; index unavailable",
                },
                indent=2,
                default=str,
            )
        )
        return dest

    def discard_episode(self) -> None:
        # clears the LIVE buffer (and its frame dir); the vendored reset would
        # index the fresh buffer at num_episodes, which is wrong while detached
        # episodes are still pending — re-point it at the real next index
        self._dataset.clear_episode_buffer()
        self._dataset.episode_buffer = self._dataset.create_episode_buffer(
            self._next_episode_index()
        )
        self._frame_count = 0

    def finalize(self) -> None:
        if self._pending:
            raise RuntimeError(
                f"finalize with {self._pending} episode save(s) pending — drain the saver first"
            )
        self._dataset.finalize()

    def close(self) -> None:
        self._dataset.stop_image_writer()
        self._frame_count = 0


def _assert_resume_compatible(
    info: dict, fps: int, features: dict, expected_version: str = "v3"
) -> None:
    """Refuse to append unless the format and embodiment match the existing dataset.

    Dataset identity downstream is the embodiment fingerprint {fps, action/state dims,
    action.names, camera set}. Appending episodes with a different embodiment would
    silently break that fingerprint (and downstream QC), so fail loudly instead.
    Likewise appending one format into a dataset of the other (a mid-campaign
    G2_REC__DATASET_FORMAT flip) must fail with a readable message, not corrupt
    the layout.
    """
    version = str(info.get("codebase_version", ""))
    if not version.startswith(expected_version):
        raise ValueError(
            f"cannot append: existing dataset is codebase_version {version!r} but the "
            f"recorder is writing {expected_version}.x — pick a new dataset_id or set "
            "G2_REC__DATASET_FORMAT to match"
        )
    existing = info.get("features", {})
    if info.get("fps") != fps:
        raise ValueError(
            f"cannot append: existing dataset fps={info.get('fps')} != recorder fps={fps}"
        )
    for key, spec in features.items():
        if key not in existing:
            raise ValueError(f"cannot append: feature '{key}' missing in existing dataset")
        want_shape = list(spec["shape"])
        have_shape = list(existing[key].get("shape", []))
        if want_shape != have_shape:
            raise ValueError(f"cannot append: feature '{key}' shape {have_shape} != {want_shape}")
        # Joint order (action/state names) is part of the embodiment fingerprint.
        have_names = existing[key].get("names")
        if "names" in spec and have_names is not None and list(have_names) != list(spec["names"]):
            raise ValueError(f"cannot append: feature '{key}' names changed (joint order differs)")
    have_cams = {k for k in existing if k.startswith(CAMERA_KEY_PREFIX)}
    want_cams = {k for k in features if k.startswith(CAMERA_KEY_PREFIX)}
    if have_cams != want_cams:
        raise ValueError(
            f"cannot append: camera set changed {sorted(have_cams)} != {sorted(want_cams)}"
        )

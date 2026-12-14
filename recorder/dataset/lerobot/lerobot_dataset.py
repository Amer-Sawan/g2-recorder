"""LeRobot v3.0 dataset — write-only, torch-free.

Vendored from lerobot.datasets.lerobot_dataset (commit 18d9cb5a).
Stripped: torch.utils.data.Dataset base, __getitem__, read path, push_to_hub,
download, streaming encoder, delta_timestamps.

Copyright 2024 The HuggingFace Inc. team. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import os
import shutil
import tempfile
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import PIL.Image
import pyarrow as pa
import pyarrow.parquet as pq

from recorder.dataset.features import (
    frame_suffix_for_key,
    is_metric_depth_key,
    video_codec_for_key,
)
from recorder.dataset.lerobot.compute_stats import aggregate_stats, compute_episode_stats
from recorder.dataset.lerobot.constants import HF_LEROBOT_HOME
from recorder.dataset.lerobot.image_writer import AsyncImageWriter, write_image
from recorder.dataset.lerobot.utils import (
    DEFAULT_EPISODES_PATH,
    DEFAULT_FEATURES,
    DEFAULT_IMAGE_PATH,
    INFO_PATH,
    _validate_feature_names,
    create_empty_dataset_info,
    embed_images,
    flatten_dict,
    get_file_size_in_mb,
    get_hf_features_from_features,
    load_episodes,
    load_info,
    load_stats,
    load_tasks,
    update_chunk_file_indices,
    validate_episode_buffer,
    validate_frame,
    write_info,
    write_json,
    write_stats,
    write_tasks,
)
from recorder.dataset.lerobot.video_utils import (
    encode_video_frames,
    get_video_duration_in_s,
    get_video_info,
    resolve_vcodec,
)

CODEBASE_VERSION = "v3.0"


class LeRobotDatasetMetadata:
    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        metadata_buffer_size: int = 10,
    ):
        self.repo_id = repo_id
        self.root = Path(root)
        self.writer = None
        self.latest_episode = None
        self.metadata_buffer: list[dict] = []
        self.metadata_buffer_size = metadata_buffer_size

        self.load_metadata()

    def load_metadata(self):
        self.info = load_info(self.root)
        self.tasks = (
            load_tasks(self.root) if (self.root / "meta" / "tasks.parquet").exists() else None
        )
        self.subtasks = None
        try:
            self.episodes = load_episodes(self.root)
        except FileNotFoundError:
            self.episodes = None
        self.stats = load_stats(self.root)

    def _flush_metadata_buffer(self) -> None:
        if not hasattr(self, "metadata_buffer") or len(self.metadata_buffer) == 0:
            return

        combined_dict = {}
        for episode_dict in self.metadata_buffer:
            for key, value in episode_dict.items():
                if key not in combined_dict:
                    combined_dict[key] = []
                val = value[0] if isinstance(value, list) else value
                combined_dict[key].append(val.tolist() if isinstance(val, np.ndarray) else val)

        first_ep = self.metadata_buffer[0]
        chunk_idx = first_ep["meta/episodes/chunk_index"][0]
        file_idx = first_ep["meta/episodes/file_index"][0]

        table = pa.Table.from_pydict(combined_dict)

        if not self.writer:
            path = Path(
                self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )

        self.writer.write_table(table)

        self.latest_episode = self.metadata_buffer[-1]
        self.metadata_buffer.clear()

    def _close_writer(self) -> None:
        self._flush_metadata_buffer()
        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            self.writer = None

    def __del__(self):
        self._close_writer()

    @property
    def fps(self) -> int:
        return self.info["fps"]

    @property
    def features(self) -> dict[str, dict]:
        return self.info["features"]

    @property
    def image_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] == "image"]

    @property
    def video_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def camera_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] in ["video", "image"]]

    @property
    def total_episodes(self) -> int:
        return self.info["total_episodes"]

    @property
    def total_frames(self) -> int:
        return self.info["total_frames"]

    @property
    def total_tasks(self) -> int:
        return self.info["total_tasks"]

    @property
    def chunks_size(self) -> int:
        return self.info["chunks_size"]

    @property
    def data_files_size_in_mb(self) -> int:
        return self.info["data_files_size_in_mb"]

    @property
    def video_files_size_in_mb(self) -> int:
        return self.info["video_files_size_in_mb"]

    @property
    def data_path(self) -> str:
        return self.info["data_path"]

    @property
    def video_path(self) -> str | None:
        return self.info["video_path"]

    def get_task_index(self, task: str) -> int | None:
        if self.tasks is not None and task in self.tasks.index:
            return int(self.tasks.loc[task].task_index)
        return None

    def save_episode_tasks(self, tasks: list[str]):
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"Tasks are not unique: {tasks}")

        if self.tasks is None:
            new_tasks = tasks
            task_indices = range(len(tasks))
            self.tasks = pd.DataFrame({"task_index": task_indices}, index=tasks)
        else:
            new_tasks = [task for task in tasks if task not in self.tasks.index]
            new_task_indices = range(len(self.tasks), len(self.tasks) + len(new_tasks))
            for task_idx, task in zip(new_task_indices, new_tasks, strict=False):
                self.tasks.loc[task] = task_idx

        if len(new_tasks) > 0:
            write_tasks(self.tasks, self.root)

    def _save_episode_metadata(self, episode_dict: dict) -> None:
        episode_dict = {key: [value] for key, value in episode_dict.items()}
        num_frames = episode_dict["length"][0]

        if self.latest_episode is None:
            chunk_idx, file_idx = 0, 0
            if self.episodes is not None and len(self.episodes) > 0:
                chunk_idx = self.episodes[-1]["meta/episodes/chunk_index"]
                file_idx = self.episodes[-1]["meta/episodes/file_index"]
                latest_num_frames = self.episodes[-1]["dataset_to_index"]
                episode_dict["dataset_from_index"] = [latest_num_frames]
                episode_dict["dataset_to_index"] = [latest_num_frames + num_frames]
                chunk_idx, file_idx = update_chunk_file_indices(
                    chunk_idx, file_idx, self.chunks_size
                )
            else:
                episode_dict["dataset_from_index"] = [0]
                episode_dict["dataset_to_index"] = [num_frames]

            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
        else:
            chunk_idx = self.latest_episode["meta/episodes/chunk_index"][0]
            file_idx = self.latest_episode["meta/episodes/file_index"][0]

            latest_path = (
                self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
                if self.writer is None
                else self.writer.where
            )

            if self.writer is None and Path(latest_path).exists():
                # g2-recorder: the writer was closed after the previous episode (so
                # its footer is on disk and a crash loses nothing); reopening
                # the same path would TRUNCATE it — always roll to a new file.
                chunk_idx, file_idx = update_chunk_file_indices(
                    chunk_idx, file_idx, self.chunks_size
                )
            elif Path(latest_path).exists():
                latest_size_in_mb = get_file_size_in_mb(Path(latest_path))
                latest_num_frames = self.latest_episode["episode_index"][0]
                av_size_per_frame = (
                    latest_size_in_mb / latest_num_frames if latest_num_frames > 0 else 0.0
                )

                if latest_size_in_mb + av_size_per_frame * num_frames >= self.data_files_size_in_mb:
                    self._flush_metadata_buffer()
                    chunk_idx, file_idx = update_chunk_file_indices(
                        chunk_idx, file_idx, self.chunks_size
                    )
                    self._close_writer()

            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
            episode_dict["dataset_from_index"] = [self.latest_episode["dataset_to_index"][0]]
            episode_dict["dataset_to_index"] = [
                self.latest_episode["dataset_to_index"][0] + num_frames
            ]

        self.metadata_buffer.append(episode_dict)
        self.latest_episode = episode_dict

        if len(self.metadata_buffer) >= self.metadata_buffer_size:
            self._flush_metadata_buffer()

    def save_episode(
        self,
        episode_index: int,
        episode_length: int,
        episode_tasks: list[str],
        episode_stats: dict[str, dict],
        episode_metadata: dict,
    ) -> None:
        episode_dict = {
            "episode_index": episode_index,
            "tasks": episode_tasks,
            "length": episode_length,
        }
        episode_dict.update(episode_metadata)
        episode_dict.update(flatten_dict({"stats": episode_stats}))
        self._save_episode_metadata(episode_dict)

        self.info["total_episodes"] += 1
        self.info["total_frames"] += episode_length
        self.info["total_tasks"] = len(self.tasks) if self.tasks is not None else 0
        self.info["splits"] = {"train": f"0:{self.info['total_episodes']}"}

        write_info(self.info, self.root)

        self.stats = (
            aggregate_stats([self.stats, episode_stats])
            if self.stats is not None
            else episode_stats
        )
        write_stats(self.stats, self.root)

    def update_video_info(self, video_key: str | None = None) -> None:
        video_keys = [video_key] if video_key is not None else self.video_keys
        for key in video_keys:
            if not self.features[key].get("info", None):
                video_path = self.root / self.video_path.format(
                    video_key=key, chunk_index=0, file_index=0
                )
                self.info["features"][key]["info"] = get_video_info(
                    video_path, is_depth_map=is_metric_depth_key(key)
                )

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict,
        robot_type: str | None = None,
        root: str | Path | None = None,
        use_videos: bool = True,
        metadata_buffer_size: int = 10,
        chunks_size: int | None = None,
        data_files_size_in_mb: int | None = None,
        video_files_size_in_mb: int | None = None,
    ) -> LeRobotDatasetMetadata:
        obj = cls.__new__(cls)
        obj.repo_id = repo_id
        obj.root = Path(root) if root is not None else HF_LEROBOT_HOME / repo_id

        obj.root.mkdir(parents=True, exist_ok=True)

        features = {**features, **DEFAULT_FEATURES}
        _validate_feature_names(features)

        obj.tasks = None
        obj.subtasks = None
        obj.episodes = None
        obj.stats = None
        obj.info = create_empty_dataset_info(
            CODEBASE_VERSION,
            fps,
            features,
            use_videos,
            robot_type,
            chunks_size,
            data_files_size_in_mb,
            video_files_size_in_mb,
        )
        if len(obj.video_keys) > 0 and not use_videos:
            raise ValueError("Features contain video keys but use_videos=False")
        write_json(obj.info, obj.root / INFO_PATH)
        obj.writer = None
        obj.latest_episode = None
        obj.metadata_buffer = []
        obj.metadata_buffer_size = metadata_buffer_size
        return obj


def _lower_process_priority(nice: int) -> None:
    """ProcessPoolExecutor initializer: a background encode must not
    out-schedule the capture path recording the next episode on the same cores."""
    if nice > 0:
        with contextlib.suppress(OSError):
            os.nice(nice)


def _encode_video_worker(
    video_key: str,
    episode_index: int,
    root: Path,
    fps: int,
    vcodec: str = "libsvtav1",
    encoder_threads: int | None = None,
) -> Path:
    temp_path = Path(tempfile.mkdtemp(dir=root)) / f"{video_key}_{episode_index:03d}.mp4"
    fpath = DEFAULT_IMAGE_PATH.format(
        image_key=video_key, episode_index=episode_index, frame_index=0
    )
    img_dir = (root / fpath).parent
    encode_video_frames(
        img_dir, temp_path, fps, vcodec=vcodec, overwrite=True, encoder_threads=encoder_threads
    )
    shutil.rmtree(img_dir)
    return temp_path


class LeRobotDataset:
    """Write-only LeRobot v3.0 dataset — no torch dependency."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        vcodec: str = "libsvtav1",
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
        encoder_threads: int | None = None,
        encoder_nice: int = 0,
    ):
        self.repo_id = repo_id
        self.root = Path(root)
        self.vcodec = resolve_vcodec(vcodec)
        self._encoder_threads = encoder_threads
        self._encoder_nice = encoder_nice

        self.image_writer = None
        self.episode_buffer = None
        self.writer = None
        self.latest_episode = None
        self._current_file_start_frame = None

        self.meta = LeRobotDatasetMetadata(self.repo_id, self.root)

        if image_writer_processes or image_writer_threads:
            self.start_image_writer(image_writer_processes, image_writer_threads)

        self.episode_buffer = self.create_episode_buffer()

    def _close_writer(self) -> None:
        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            self.writer = None

    def __del__(self):
        self._close_writer()

    @property
    def fps(self) -> int:
        return self.meta.fps

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    @property
    def hf_features(self) -> datasets.Features:
        return get_hf_features_from_features(self.features)

    @property
    def num_episodes(self) -> int:
        return self.meta.total_episodes

    def finalize(self):
        self._close_writer()
        self.meta._close_writer()

    def create_episode_buffer(self, episode_index: int | None = None) -> dict:
        current_ep_idx = self.meta.total_episodes if episode_index is None else episode_index
        ep_buffer = {}
        ep_buffer["size"] = 0
        ep_buffer["task"] = []
        for key in self.features:
            ep_buffer[key] = current_ep_idx if key == "episode_index" else []
        return ep_buffer

    def _get_image_file_path(self, episode_index: int, image_key: str, frame_index: int) -> Path:
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def _get_image_file_dir(self, episode_index: int, image_key: str) -> Path:
        return self._get_image_file_path(episode_index, image_key, frame_index=0).parent

    def _save_image(
        self, image: np.ndarray | PIL.Image.Image, fpath: Path, compress_level: int = 1
    ) -> None:
        if self.image_writer is None:
            write_image(image, fpath, compress_level=compress_level)
        else:
            self.image_writer.save_image(image=image, fpath=fpath, compress_level=compress_level)

    def add_frame(self, frame: dict) -> None:
        """Buffer a frame for the current episode. Images are written to disk immediately."""
        validate_frame(frame, self.features)

        if self.episode_buffer is None:
            self.episode_buffer = self.create_episode_buffer()

        frame_index = self.episode_buffer["size"]
        timestamp = frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)
        self.episode_buffer["task"].append(frame.pop("task"))

        for key in frame:
            if key not in self.features:
                raise ValueError(
                    f"An element of the frame is not in the features. '{key}' not in '{self.features.keys()}'."
                )

            if self.features[key]["dtype"] in ["image", "video"]:
                img_path = self._get_image_file_path(
                    episode_index=self.episode_buffer["episode_index"],
                    image_key=key,
                    frame_index=frame_index,
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                value = frame[key]
                if isinstance(value, (bytes, bytearray)):
                    # g2-recorder modification: raw pre-encoded frame (JPEG from camera).
                    # Write verbatim — no JPEG->RGB->PNG transcode. The video
                    # encoder reads the file directly at save_episode. The
                    # suffix comes from the feature key, not the payload type:
                    # depth also arrives as bytes and must not become .jpg.
                    img_path = img_path.with_suffix(frame_suffix_for_key(key))
                    img_path.write_bytes(value)
                else:
                    compress_level = 1 if self.features[key]["dtype"] == "video" else 6
                    self._save_image(value, img_path, compress_level)
                self.episode_buffer[key].append(str(img_path))
            else:
                self.episode_buffer[key].append(frame[key])

        self.episode_buffer["size"] += 1

    def save_episode(
        self,
        episode_data: dict | None = None,
        parallel_encoding: bool = True,
        extra_metadata: dict | None = None,
    ) -> None:
        """Save current episode to disk: write parquet data + encode videos.

        g2-recorder modification: ``extra_metadata`` is merged into the
        episode's row in ``meta/episodes`` (e.g. ``operator``,
        ``training_pose_id``) — the metadata level already supports arbitrary
        keys via ``episode_metadata``; this plumbs them through from the caller.
        """
        episode_buffer = episode_data if episode_data is not None else self.episode_buffer

        validate_episode_buffer(episode_buffer, self.meta.total_episodes, self.features)

        episode_length = episode_buffer.pop("size")
        tasks = episode_buffer.pop("task")
        episode_tasks = list(set(tasks))
        episode_index = episode_buffer["episode_index"]

        episode_buffer["index"] = np.arange(
            self.meta.total_frames, self.meta.total_frames + episode_length
        )
        episode_buffer["episode_index"] = np.full((episode_length,), episode_index)

        self.meta.save_episode_tasks(episode_tasks)
        episode_buffer["task_index"] = np.array([self.meta.get_task_index(task) for task in tasks])

        for key, ft in self.features.items():
            if key in ["index", "episode_index", "task_index"] or ft["dtype"] in ["image", "video"]:
                continue
            episode_buffer[key] = np.stack(episode_buffer[key])

        # Wait for image writer before computing stats
        self._wait_image_writer()

        ep_stats = compute_episode_stats(episode_buffer, self.features)
        ep_metadata = self._save_episode_data(episode_buffer)

        has_video_keys = len(self.meta.video_keys) > 0
        if has_video_keys:
            num_cameras = len(self.meta.video_keys)
            if parallel_encoding and num_cameras > 1:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=num_cameras,
                    initializer=_lower_process_priority,
                    initargs=(self._encoder_nice,),
                ) as executor:
                    future_to_key = {
                        executor.submit(
                            _encode_video_worker,
                            video_key,
                            episode_index,
                            self.root,
                            self.fps,
                            # depth must not inherit the lossy colour codec
                            video_codec_for_key(video_key, self.vcodec),
                            self._encoder_threads,
                        ): video_key
                        for video_key in self.meta.video_keys
                    }
                    results = {}
                    for future in concurrent.futures.as_completed(future_to_key):
                        video_key = future_to_key[future]
                        temp_path = future.result()
                        results[video_key] = temp_path

                    for video_key in self.meta.video_keys:
                        temp_path = results[video_key]
                        ep_metadata.update(
                            self._save_episode_video(video_key, episode_index, temp_path=temp_path)
                        )
            else:
                for video_key in self.meta.video_keys:
                    ep_metadata.update(self._save_episode_video(video_key, episode_index))

        if extra_metadata:
            # g2-recorder modification: caller-supplied episode metadata columns
            ep_metadata.update(extra_metadata)
        self.meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats, ep_metadata)

        if not episode_data:
            self.clear_episode_buffer(delete_images=len(self.meta.image_keys) > 0)

    def _save_episode_data(self, episode_buffer: dict) -> dict:
        """Save episode data to a parquet file."""
        ep_dict = {key: episode_buffer[key] for key in self.hf_features}
        ep_dataset = datasets.Dataset.from_dict(ep_dict, features=self.hf_features, split="train")
        ep_dataset = embed_images(ep_dataset)
        ep_num_frames = len(ep_dataset)

        if self.latest_episode is None:
            chunk_idx, file_idx = 0, 0
            global_frame_index = 0
            self._current_file_start_frame = 0
            if self.meta.episodes is not None and len(self.meta.episodes) > 0:
                latest_ep = self.meta.episodes[-1]
                global_frame_index = latest_ep["dataset_to_index"]
                chunk_idx = latest_ep["data/chunk_index"]
                file_idx = latest_ep["data/file_index"]
                chunk_idx, file_idx = update_chunk_file_indices(
                    chunk_idx, file_idx, self.meta.chunks_size
                )
                self._current_file_start_frame = global_frame_index
        else:
            latest_ep = self.latest_episode
            chunk_idx = latest_ep["data/chunk_index"]
            file_idx = latest_ep["data/file_index"]
            global_frame_index = latest_ep["index"][-1] + 1

            latest_path = self.root / self.meta.data_path.format(
                chunk_index=chunk_idx, file_index=file_idx
            )
            latest_size_in_mb = get_file_size_in_mb(latest_path)

            frames_in_current_file = global_frame_index - self._current_file_start_frame
            av_size_per_frame = (
                latest_size_in_mb / frames_in_current_file if frames_in_current_file > 0 else 0
            )

            if self.writer is None and latest_path.exists():
                # g2-recorder: closed after the previous episode (footer on disk);
                # a ParquetWriter on the same path would truncate it — roll.
                chunk_idx, file_idx = update_chunk_file_indices(
                    chunk_idx, file_idx, self.meta.chunks_size
                )
                self._current_file_start_frame = global_frame_index
            elif (
                latest_size_in_mb + av_size_per_frame * ep_num_frames
                >= self.meta.data_files_size_in_mb
            ):
                chunk_idx, file_idx = update_chunk_file_indices(
                    chunk_idx, file_idx, self.meta.chunks_size
                )
                self._close_writer()
                self._current_file_start_frame = global_frame_index

        ep_dict["data/chunk_index"] = chunk_idx
        ep_dict["data/file_index"] = file_idx

        path = self.root / self.meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        path.parent.mkdir(parents=True, exist_ok=True)

        table = ep_dataset.with_format("arrow")[:]
        if not self.writer:
            self.writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )
        self.writer.write_table(table)

        metadata = {
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": global_frame_index,
            "dataset_to_index": global_frame_index + ep_num_frames,
        }

        self.latest_episode = {**ep_dict, **metadata}
        return metadata

    def _save_episode_video(
        self,
        video_key: str,
        episode_index: int,
        temp_path: Path | None = None,
    ) -> dict:
        if temp_path is None:
            ep_path = self._encode_temporary_episode_video(video_key, episode_index)
        else:
            ep_path = temp_path

        ep_size_in_mb = get_file_size_in_mb(ep_path)
        ep_duration_in_s = get_video_duration_in_s(ep_path)

        if (
            episode_index == 0
            or self.meta.latest_episode is None
            or f"videos/{video_key}/chunk_index" not in self.meta.latest_episode
        ):
            chunk_idx, file_idx = 0, 0
            if self.meta.episodes is not None and len(self.meta.episodes) > 0:
                old_chunk_idx = self.meta.episodes[-1][f"videos/{video_key}/chunk_index"]
                old_file_idx = self.meta.episodes[-1][f"videos/{video_key}/file_index"]
                chunk_idx, file_idx = update_chunk_file_indices(
                    old_chunk_idx, old_file_idx, self.meta.chunks_size
                )
            latest_duration_in_s = 0.0
            new_path = self.root / self.meta.video_path.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            new_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ep_path), str(new_path))
        else:
            from recorder.dataset.lerobot.video_utils import concatenate_video_files

            latest_ep = self.meta.latest_episode
            chunk_idx = latest_ep[f"videos/{video_key}/chunk_index"][0]
            file_idx = latest_ep[f"videos/{video_key}/file_index"][0]

            latest_path = self.root / self.meta.video_path.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            latest_size_in_mb = get_file_size_in_mb(latest_path)
            latest_duration_in_s = latest_ep[f"videos/{video_key}/to_timestamp"][0]

            if latest_size_in_mb + ep_size_in_mb >= self.meta.video_files_size_in_mb:
                chunk_idx, file_idx = update_chunk_file_indices(
                    chunk_idx, file_idx, self.meta.chunks_size
                )
                new_path = self.root / self.meta.video_path.format(
                    video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
                )
                new_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(ep_path), str(new_path))
                latest_duration_in_s = 0.0
            else:
                concatenate_video_files([latest_path, ep_path], latest_path)

        shutil.rmtree(str(ep_path.parent))

        if episode_index == 0:
            self.meta.update_video_info(video_key)
            write_info(self.meta.info, self.meta.root)

        metadata = {
            "episode_index": episode_index,
            f"videos/{video_key}/chunk_index": chunk_idx,
            f"videos/{video_key}/file_index": file_idx,
            f"videos/{video_key}/from_timestamp": latest_duration_in_s,
            f"videos/{video_key}/to_timestamp": latest_duration_in_s + ep_duration_in_s,
        }
        return metadata

    def clear_episode_buffer(self, delete_images: bool = True) -> None:
        if delete_images and self.episode_buffer is not None:
            if self.image_writer is not None:
                self._wait_image_writer()
            episode_index = self.episode_buffer["episode_index"]
            if isinstance(episode_index, np.ndarray):
                episode_index = (
                    episode_index.item() if episode_index.size == 1 else episode_index[0]
                )
            # g2-recorder fix: also clear VIDEO-key frame dirs, not just image_keys. Camera
            # frames are written to disk for both dtypes; a discarded episode does NOT
            # advance total_episodes, so the retake reuses this episode_index and its
            # image dir. Leaving a longer discarded take's frames behind meant the
            # retake's encoded video packed those extra frames (video rows > data rows,
            # breaking per-episode slicing downstream). On save the video dirs are
            # already rmtree'd by _encode_video_worker, and delete_images is False for
            # video datasets, so this only fires on discard.
            self.remove_frame_dirs(episode_index)

        self.episode_buffer = self.create_episode_buffer()

    def remove_frame_dirs(self, episode_index: int) -> int:
        """g2-recorder addition: delete every camera's on-disk frame dir for an episode.

        Returns how many dirs were removed. Used by clear_episode_buffer
        (discard) and at writer open, where a take killed mid-recording (crash,
        stack restart) leaves frames behind that the next take's encoder would
        otherwise glob into its video.
        """
        removed = 0
        for cam_key in [*self.meta.image_keys, *self.meta.video_keys]:
            img_dir = self._get_image_file_dir(episode_index, cam_key)
            if img_dir.is_dir():
                shutil.rmtree(img_dir)
                removed += 1
        return removed

    def start_image_writer(self, num_processes: int = 0, num_threads: int = 4) -> None:
        if isinstance(self.image_writer, AsyncImageWriter):
            logging.warning(
                "You are starting a new AsyncImageWriter that is replacing an already existing one."
            )
        self.image_writer = AsyncImageWriter(
            num_processes=num_processes,
            num_threads=num_threads,
        )

    def stop_image_writer(self) -> None:
        if self.image_writer is not None:
            self.image_writer.stop()
            self.image_writer = None

    def _wait_image_writer(self) -> None:
        if self.image_writer is not None:
            self.image_writer.wait_until_done()

    def _encode_temporary_episode_video(self, video_key: str, episode_index: int) -> Path:
        return _encode_video_worker(
            video_key, episode_index, self.root, self.fps, self.vcodec, self._encoder_threads
        )

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict,
        root: str | Path | None = None,
        robot_type: str | None = None,
        use_videos: bool = True,
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
        vcodec: str = "libsvtav1",
        metadata_buffer_size: int = 10,
        encoder_threads: int | None = None,
        encoder_nice: int = 0,
    ) -> LeRobotDataset:
        """Create a LeRobot Dataset from scratch for recording data."""
        vcodec = resolve_vcodec(vcodec)
        obj = cls.__new__(cls)
        obj.meta = LeRobotDatasetMetadata.create(
            repo_id=repo_id,
            fps=fps,
            robot_type=robot_type,
            features=features,
            root=root,
            use_videos=use_videos,
            metadata_buffer_size=metadata_buffer_size,
        )
        obj.repo_id = obj.meta.repo_id
        obj.root = obj.meta.root
        obj.vcodec = vcodec
        obj._encoder_threads = encoder_threads
        obj._encoder_nice = encoder_nice
        obj.image_writer = None
        obj.writer = None
        obj.latest_episode = None
        obj._current_file_start_frame = None

        if image_writer_processes or image_writer_threads:
            obj.start_image_writer(image_writer_processes, image_writer_threads)

        obj.episode_buffer = obj.create_episode_buffer()

        return obj

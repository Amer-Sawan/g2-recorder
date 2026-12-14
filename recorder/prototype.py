"""End-to-end recorder run in a single process: readers -> sampler -> writer.

Drives the readers at a fixed fps for a fixed number of frames and episodes and
writes a LeRobot v3.0 dataset to disk, without the dora dataflow or control node.
Works with mock readers (G2_REC__MOCK=1) or the real ones.

    python -m recorder.prototype --frames 60 --episodes 1 --out /tmp/rec
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

from recorder.config import load_config
from recorder.dataset.factory import make_dataset_writer
from recorder.dataset.features import build_features
from recorder.factory import make_camera_reader, make_joint_reader
from recorder.models import RecordingConfig
from recorder.sampler import EpisodeSampler


def record(
    cfg: RecordingConfig,
    dataset_id: str,
    frames_per_episode: int,
    episodes: int,
    task_description: str = "prototype",
    real_time: bool = False,
    hard_exit: bool = False,
) -> Path:
    # Create the camera reader before the joint reader: in a single process,
    # initializing the GDK Camera after the dds subscribers starves the joint
    # callback thread. Separate dataflow processes are unaffected.
    cameras = make_camera_reader(cfg)
    joints = make_joint_reader()
    keys = tuple(key for key in cfg.camera_keys if key in cameras.keys)

    # Same seam as the dataflow's writer node: the format (v3.0/v2.1) comes from
    # cfg.dataset_format (G2_REC__DATASET_FORMAT), storage root is created if
    # missing, and cfg.operator (G2_REC__OPERATOR) is stamped into episodes.
    writer = make_dataset_writer(
        dataset_format=cfg.dataset_format,
        storage_path=Path(cfg.storage_root),
        dataset_id=dataset_id,
        robot_type=cfg.robot_type,
        fps=cfg.fps,
        features=build_features(keys),
        task_description=task_description,
    )
    writer.set_operator(cfg.operator)
    sampler = EpisodeSampler(
        writer=writer, camera_keys=keys, max_sensor_skew_ms=cfg.max_sensor_skew_ms
    )

    frame_interval_s = 1.0 / cfg.fps
    try:
        for episode in range(episodes):
            print(
                f"[prototype] recording episode {episode} "
                f"({frames_per_episode} frames @ {cfg.fps} fps) — teleop now",
                flush=True,
            )
            written = 0
            while written < frames_per_episode:
                frame_written = sampler.sample(
                    joints.read_state(),
                    joints.read_action(),
                    {key: cameras.read_frame(key) for key in keys},
                    now_ns=time.time_ns(),
                    wrench=joints.read_wrench(),
                )
                if frame_written:
                    written += 1
                if real_time:
                    time.sleep(frame_interval_s)
            episode_index = writer.save_episode()
            print(f"[prototype] saved episode {episode_index}: {written} frames", flush=True)
        writer.finalize()
    finally:
        # Flush the image-writer threads. The GDK readers are left open: their
        # non-daemon threads would block a clean exit, so the CLI force-exits below.
        with contextlib.suppress(Exception):
            writer.close()

    root = Path(cfg.storage_root) / dataset_id
    print(
        f"[prototype] dataset at {root} "
        f"(written={sampler.frames_written} dropped={sampler.frames_dropped})",
        flush=True,
    )
    if hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the g2-recorder in a single process.")
    parser.add_argument("--frames", type=int, default=30, help="frames per episode")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--dataset-id", default="proto_0001")
    parser.add_argument("--out", default=None, help="override storage root")
    parser.add_argument(
        "--format",
        choices=("v3.0", "v2.1"),
        default=None,
        help="override the dataset format (default: G2_REC__DATASET_FORMAT)",
    )
    parser.add_argument("--real-time", action="store_true", help="pace capture at 1/fps")
    args = parser.parse_args()

    cfg = load_config()
    if args.out:
        cfg = cfg.model_copy(update={"storage_root": args.out})
    if args.format:
        cfg = cfg.model_copy(update={"dataset_format": args.format})
    # hard_exit: the GDK SDK and the video-encode subprocesses keep the interpreter
    # from exiting cleanly, so force-terminate once the dataset is on disk.
    record(
        cfg,
        args.dataset_id,
        args.frames,
        args.episodes,
        real_time=args.real_time,
        hard_exit=True,
    )


if __name__ == "__main__":
    main()

"""Vendored LeRobot v3.0 dataset write path — torch-free.

This package contains the write-path subset of lerobot.datasets, stripped of
torch/torchvision dependencies. It produces LeRobot v3.0 format datasets
(Parquet + MP4) using only pyarrow, datasets, av, pandas, and numpy.

Source: https://github.com/huggingface/lerobot (commit 18d9cb5a)
License: Apache 2.0 — see LICENSE in this directory.
"""

from recorder.dataset.lerobot.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

__all__ = ["LeRobotDataset", "LeRobotDatasetMetadata"]

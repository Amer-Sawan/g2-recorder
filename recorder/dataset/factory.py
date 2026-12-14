"""Dataset-writer factory: pick the on-disk format from configuration.

The format seam mirrors the transport/reader factories (see
recorder/factory.py): the RecordingController drives a `DatasetWriter` and never
knows which format is behind it. Select with G2_REC__DATASET_FORMAT
("v2.1" default | "v3.0"); GR00T trains from v2.1.
"""

from __future__ import annotations

from pathlib import Path

from recorder.dataset.base import DatasetWriter

DATASET_FORMATS = ("v3.0", "v2.1")


def make_dataset_writer(
    *, dataset_format: str = "v2.1", storage_path: Path, **kwargs
) -> DatasetWriter:
    """Build the configured writer. Creates the storage root if missing —
    /data/g2-recorder/datasets (the default) does not exist on a fresh robot."""
    storage_path = Path(storage_path)
    storage_path.mkdir(parents=True, exist_ok=True)
    if dataset_format == "v2.1":
        from recorder.dataset.lerobot_v21.writer import LeRobotV21DatasetWriter

        return LeRobotV21DatasetWriter(storage_path=storage_path, **kwargs)
    if dataset_format == "v3.0":
        from recorder.dataset.writer import LeRobotDatasetWriter

        return LeRobotDatasetWriter(storage_path=storage_path, **kwargs)
    raise ValueError(
        f"unknown dataset_format {dataset_format!r} (expected one of {DATASET_FORMATS})"
    )

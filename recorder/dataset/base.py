"""The dataset-writer seam the RecordingController drives.

Both the LeRobot v3.0 writer (vendored write path) and the native v2.1 writer
satisfy this protocol; `recorder.dataset.factory.make_dataset_writer` picks one
from `RecordingConfig.dataset_format`. Test doubles (tests/doubles.py) mirror it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from recorder.models import TrainingPose


@runtime_checkable
class PendingEpisode(Protocol):
    """A detached, not-yet-saved episode (opaque to the controller)."""

    episode_index: int
    frame_count: int


@runtime_checkable
class DatasetWriter(Protocol):
    """One open dataset: buffers aligned frames and persists episodes."""

    # True when the writer attached to an existing dataset (appending episodes).
    resumed: bool
    # The dataset's training pose after open (created, inherited or overridden).
    training_pose: TrainingPose | None

    def set_task_description(self, task_description: str) -> None: ...
    def set_operator(self, operator: str) -> None: ...
    def set_training_pose(self, pose: TrainingPose) -> None: ...
    def set_chassis_offset(self, dx_m: float, dy_m: float) -> None: ...
    def add_frame(self, observation: dict, action: dict) -> None: ...
    def get_frame_count(self) -> int: ...
    # Two-phase save: `detach_episode` freezes the buffered episode
    # and allocates its index (fast, on the sampling thread); `save_detached`
    # persists it and may run on another thread while frames of the NEXT
    # episode are already being added. Saves must be called in detach order.
    def detach_episode(self) -> PendingEpisode: ...
    def save_detached(self, pending: PendingEpisode) -> int: ...
    # Convenience: detach + save inline.
    def save_episode(self) -> int: ...
    def discard_episode(self) -> None: ...
    def num_episodes(self) -> int: ...
    def finalize(self) -> None: ...
    def close(self) -> None: ...

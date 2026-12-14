"""Training-pose persistence in a dataset's ``meta/info.json``.

The full pose definition lives dataset-wide under the ``training_pose_definition``
key (an extra key in ``info.json`` travels with the dataset and does not
touch the upload tree); each episode additionally records a ``training_pose_id``
column so a mid-campaign redefinition stays attributable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from recorder.models import TrainingPose

TRAINING_POSE_KEY = "training_pose_definition"

TrainingPosePolicy = Literal["keep", "override"]


def pose_from_info(info: dict) -> TrainingPose | None:
    """The training pose stored in an ``info.json`` dict, if any."""
    raw = info.get(TRAINING_POSE_KEY)
    return TrainingPose.model_validate(raw) if raw else None


def read_training_pose(dataset_root: Path) -> TrainingPose | None:
    """Read the training pose from an existing dataset on disk (or None)."""
    info_path = Path(dataset_root) / "meta" / "info.json"
    if not info_path.exists():
        return None
    return pose_from_info(json.loads(info_path.read_text()))


def resolve_training_pose(
    existing: TrainingPose | None,
    requested: TrainingPose | None,
    policy: TrainingPosePolicy | None,
) -> tuple[TrainingPose | None, bool]:
    """Decide the dataset's effective pose when (re)opening it.

    Returns ``(pose, write)`` — the pose the dataset should carry and whether it
    must be (re)written to ``info.json``. A conflicting pose on resume requires an
    explicit policy: silently swapping the start pose mid-campaign is exactly the
    kind of quiet inconsistency `_assert_resume_compatible` already blocks for the
    embodiment, so refuse loudly instead.
    """
    if requested is None:
        return existing, False  # inherit whatever the dataset has (possibly None)
    if existing is None:
        return requested, True
    if existing.id == requested.id and existing.joints == requested.joints:
        return existing, False
    if policy == "keep":
        return existing, False
    if policy == "override":
        return requested, True
    raise ValueError(
        f"training pose conflict: dataset has '{existing.id}' but "
        f"'{requested.id}' is active — pass training_pose_policy='keep' or "
        "'override' to resolve"
    )

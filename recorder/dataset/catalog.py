"""Catalog of datasets on this host's storage root.

Lets a client (the TUI, the CLI) discover existing datasets and
pick one to APPEND to — resuming a campaign requires knowing its dataset_id.
Read-only over the on-disk metadata; works for both formats (the summary fields
live in the same place in v2.1 and v3.0 info.json).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from recorder.dataset.training_pose import TRAINING_POSE_KEY


class DatasetSummary(BaseModel):
    """One recorded dataset, as listed by GET /api/v1/datasets."""

    dataset_id: str
    codebase_version: str
    robot_type: str = ""
    fps: int = 0
    total_episodes: int = 0
    total_frames: int = 0
    # Operator/pose context so a resume attaches to the RIGHT campaign.
    training_pose_id: str | None = None
    # Task of the most recently recorded episode — lets a client prefill the
    # task fields when resuming this dataset.
    task_description: str | None = None
    # Local wall time of the last metadata write ("YYYY-MM-DD HH:MM:SS") —
    # effectively when the dataset last recorded an episode.
    modified_at: str = ""


def _last_task(meta_dir: Path) -> str | None:
    """Task of the LAST RECORDED episode, for both dataset formats.

    Not the task registry (meta/tasks.jsonl): v3.0 has no such file at all
    (meta/tasks.parquet), and in v2.1 the registry is de-duplicated and ordered
    by first use — its last line is the task added most recently, which is not
    the task of the most recent episode once a campaign alternates tasks. The
    episode records are the authoritative per-episode history.
    """
    episodes_jsonl = meta_dir / "episodes.jsonl"  # v2.1
    if episodes_jsonl.exists():
        try:
            lines = [ln for ln in episodes_jsonl.read_text().splitlines() if ln.strip()]
            for line in reversed(lines):
                tasks = json.loads(line).get("tasks") or []
                if tasks:
                    return str(tasks[0]) or None
        except (OSError, ValueError):
            return None
        return None
    return _last_task_v3(meta_dir)


def _last_task_v3(meta_dir: Path) -> str | None:
    """v3.0: the last row of the newest meta/episodes/chunk-*/file-*.parquet."""
    files = sorted((meta_dir / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        return None
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(files[-1])
        if "tasks" not in table.column_names or table.num_rows == 0:
            return None
        tasks = table.column("tasks")[-1].as_py()
    except (OSError, ValueError, KeyError):
        return None
    if isinstance(tasks, list):
        return str(tasks[0]) if tasks else None
    return str(tasks) if tasks else None


def list_datasets(storage_root: str | Path) -> list[DatasetSummary]:
    """Summaries of every dataset under storage_root, newest first."""
    root = Path(storage_root)
    if not root.is_dir():
        return []
    out: list[DatasetSummary] = []
    for info_path in sorted(root.glob("*/meta/info.json")):
        try:
            info = json.loads(info_path.read_text())
        except (OSError, ValueError):
            continue  # a half-written/corrupt dataset must not break the listing
        pose = info.get(TRAINING_POSE_KEY) or {}
        out.append(
            DatasetSummary(
                dataset_id=info_path.parent.parent.name,
                codebase_version=str(info.get("codebase_version", "")),
                robot_type=str(info.get("robot_type", "")),
                fps=int(info.get("fps", 0)),
                total_episodes=int(info.get("total_episodes", 0)),
                total_frames=int(info.get("total_frames", 0)),
                training_pose_id=pose.get("id"),
                task_description=_last_task(info_path.parent),
                modified_at=datetime.fromtimestamp(info_path.stat().st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            )
        )
    out.sort(key=lambda s: s.modified_at, reverse=True)
    return out

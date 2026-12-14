"""Validation of client-supplied dataset ids."""

from __future__ import annotations


class UnsafeDatasetId(ValueError):
    """A dataset_id that would address something outside storage_root."""


def check_dataset_id(dataset_id: str) -> str:
    """Reject ids that escape storage_root — a single plain name, nothing else.

    dataset_id comes from clients (start requests, the CLI) and is joined into
    filesystem paths, so 'rec/../../etc/x' must never reach a join.
    """
    if not dataset_id or dataset_id in (".", ".."):
        raise UnsafeDatasetId("dataset_id must be a non-empty name")
    if "/" in dataset_id or "\\" in dataset_id or "\x00" in dataset_id:
        raise UnsafeDatasetId(
            f"dataset_id {dataset_id!r} must be a plain name — no path separators"
        )
    if dataset_id.startswith("."):
        raise UnsafeDatasetId(f"dataset_id {dataset_id!r} must not start with '.'")
    return dataset_id

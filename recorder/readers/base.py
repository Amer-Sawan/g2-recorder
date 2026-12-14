"""Reader protocols shared by real (GDK) and mock implementations.

A JointReader exposes the latest state and action samples (already mapped into
CANONICAL_JOINTS order, radians). A CameraReader exposes the latest encoded frame
per camera key — JPEG for colour, 16-bit PNG for depth (see
recorder.models.FrameEncoding). Both are non-blocking: they return the most recent
cached reading, or None if nothing has arrived yet. Time-alignment is the writer's
job.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from recorder.models import CameraFrame, JointSample, WrenchSample


@runtime_checkable
class JointReader(Protocol):
    def read_state(self) -> JointSample | None:
        """Latest observation.state, 24 DOF (joint_state.motor_position + ee position, rad)."""

    def read_action(self) -> JointSample | None:
        """Latest action, 24 DOF (from /retarget/target_state, rad)."""

    def read_wrench(self) -> WrenchSample | None:
        """Latest end-effector force/torque per arm, or None if not yet published."""

    def close(self) -> None: ...


@runtime_checkable
class CameraReader(Protocol):
    @property
    def keys(self) -> tuple[str, ...]:
        """Camera keys this reader provides (e.g. 'head_color')."""

    def read_frame(self, key: str) -> CameraFrame | None:
        """Latest encoded frame for `key`, or None if unavailable."""

    def close(self) -> None: ...

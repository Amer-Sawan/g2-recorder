"""Fixed-rate sensor alignment into LeRobot frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from recorder.dataset.features import (
    CAMERA_KEY_PREFIX,
    JOINT_EFFORT_KEY,
    WRENCH_LEFT_KEY,
    WRENCH_MODE_KEY,
    WRENCH_RIGHT_KEY,
    WRENCH_VALID_KEY,
)
from recorder.joints import NUM_JOINTS
from recorder.models import CameraFrame, JointSample, WrenchSample


class FrameWriter(Protocol):
    def add_frame(self, observation: dict, action: dict) -> None: ...


@dataclass
class EpisodeSampler:
    """Assembles aligned observation/action frames and forwards them to a writer.

    The caller invokes `sample` at the target fps with the latest sensor readings.
    A reading is dropped (and counted) when a sensor is missing or older than
    `max_sensor_skew_ms` relative to the sample time. Staleness is judged per sensor
    against the sample clock, never by comparing sensors to one another, because the
    joint and camera clocks run at a fixed offset.

    One sampler serves a whole dataset, but the counters are per EPISODE
    (`begin_episode`): they pair with `RecordingStatus.frame_count`, which is,
    and — more importantly — the warm-up/anomaly split is only meaningful per
    episode. Every episode re-aligns its inputs at the start (the arms have just
    been homed, cameras re-latch), so without the reset those by-design drops
    counted as `frames_dropped` anomalies from episode 2 onwards.
    """

    writer: FrameWriter
    camera_keys: tuple[str, ...]
    max_sensor_skew_ms: float = 250.0
    frames_written: int = 0
    # Data lost after recording is rolling (a real stall) — the anomaly signal.
    frames_dropped: int = 0
    # Alignment drops before the first written frame — by-design warm-up, kept
    # separate so they don't masquerade as anomalies in `frames_dropped`.
    frames_warmup_dropped: int = 0
    # Frames whose action was the pre-command state seed (is_commanded=False) rather
    # than a real commanded target — recorded so the proxy stretch is auditable.
    frames_seeded: int = 0
    # Frames written without complete force/torque data: no wrist wrench (or a
    # stale one), an arm flagged invalid, or a state sample carrying no joint
    # effort. Those columns are always written so the schema stays constant, so
    # this is the only in-band signal separating a real measurement from the
    # placeholder — check it before trusting force/torque.
    frames_force_invalid: int = 0
    # Which sensor blocked the most recent tick ("" after a written frame). A
    # camera that never streams keeps this pinned to its name for the whole
    # episode — the one signal that separates "recording fine" from "recording
    # nothing" (2026-08-18: seven episodes, all empty, status showed 0 dropped).
    stall_reason: str = ""
    _skew_ns: int = field(init=False)

    def __post_init__(self) -> None:
        self._skew_ns = int(self.max_sensor_skew_ms * 1e6)

    def begin_episode(self) -> None:
        """Reset the per-episode counters (called at every recording start)."""
        self.frames_written = 0
        self.frames_dropped = 0
        self.frames_warmup_dropped = 0
        self.frames_seeded = 0
        self.frames_force_invalid = 0
        self.stall_reason = ""

    def sample(
        self,
        state: JointSample | None,
        action: JointSample | None,
        frames: dict[str, CameraFrame | None],
        now_ns: int,
        wrench: WrenchSample | None = None,
    ) -> bool:
        """Write one aligned frame and return True, or drop it and return False."""
        if state is None or action is None:
            return self._drop("joint state missing" if state is None else "action missing")
        # State + cameras are continuous streams, so staleness means a real stall —
        # gate on them. The action (a commanded setpoint) is deliberately NOT gated:
        # it is latched between the retargeter's motion-gated publishes (see
        # readers.gdk_bus.select_action), so a "stale" action is just a held command.
        if self._is_stale(state, now_ns):
            return self._drop("joint state stale")
        # The wrench is a continuous stream too, so a stale reading is a real stall
        # — but only once it has EVER published. Before that the topic may simply
        # not exist on this unit, and refusing every frame would block recording
        # entirely; those frames are written with valid=0 and counted instead.
        if wrench is not None and self._is_stale(wrench, now_ns):
            wrench = None

        observation: dict[str, object] = {
            "observation.state": state.joints,
            # wall-clock anchor of this frame (host clock, seconds).
            # Scalar, like the built-in relative `timestamp` column.
            "timestamp_unix": state.ts_ns / 1e9,
            # Absent effort is not a zero torque, but the column has to exist for
            # the parquet schema to be stable — so it is zeroed and the frame is
            # counted in frames_force_invalid. On hardware this is None only until
            # all 24 joints have reported once (~1 s after bus-up, long before an
            # episode can start).
            JOINT_EFFORT_KEY: state.effort if state.effort is not None else [0.0] * NUM_JOINTS,
        }
        self._add_force(observation, wrench)
        for key in self.camera_keys:
            frame = frames.get(key)
            if frame is None:
                return self._drop(f"camera {key}: no frame")
            if self._is_stale(frame, now_ns):
                return self._drop(f"camera {key}: stale frame")
            observation[f"{CAMERA_KEY_PREFIX}{key}"] = frame.data

        self.writer.add_frame(observation, {"action": action.joints})
        self.frames_written += 1
        self.stall_reason = ""
        if not action.is_commanded:
            self.frames_seeded += 1
        # Counted only now that the frame is actually on its way to disk — a tick
        # dropped by a camera below must not show up as a force-data anomaly.
        if state.effort is None or wrench is None or not (wrench.left_valid and wrench.right_valid):
            self.frames_force_invalid += 1
        return True

    def _add_force(self, observation: dict[str, object], wrench: WrenchSample | None) -> None:
        """Write the wrist force/torque columns, their validity flags and the mode.

        The columns are always present so the dataset schema does not depend on
        whether the topic published: a missing or stale wrench becomes zeros with
        `valid=0`, which says "not measured" instead of quietly reading as a
        perfectly still arm.
        """
        if wrench is None:
            wrench = WrenchSample.unavailable(ts_ns=0)
        observation[WRENCH_LEFT_KEY] = wrench.left
        observation[WRENCH_RIGHT_KEY] = wrench.right
        observation[WRENCH_MODE_KEY] = wrench.mode
        observation[WRENCH_VALID_KEY] = [int(wrench.left_valid), int(wrench.right_valid)]

    def _drop(self, reason: str) -> bool:
        """Account a dropped tick and return False.

        Drops before the first written frame are warm-up: the pipeline is still
        aligning its inputs (state + action + every camera fresh in one tick), which
        is by-design, not a fault. Counting those as `frames_dropped` would make a
        real mid-episode stall indistinguishable from a normal start, so they go to a
        separate `frames_warmup_dropped`. `frames_dropped` therefore only reflects
        data lost *after* recording is genuinely rolling — the anomaly signal.
        """
        self.stall_reason = reason
        if self.frames_written > 0:
            self.frames_dropped += 1
        else:
            self.frames_warmup_dropped += 1
        return False

    def _is_stale(self, reading: JointSample | CameraFrame | WrenchSample, now_ns: int) -> bool:
        return abs(now_ns - reading.ts_ns) > self._skew_ns

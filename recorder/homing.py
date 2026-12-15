"""Move the robot back to the captured start pose between episodes.

Used by the operator console (``scripts/teleop_record.py --return-to-start``). This is
the only part of g2-recorder that moves the robot; the recorder dataflow itself stays
read-only.

Groups, moved one after the other: both arms, then the head, then (opt-in) the waist.
Grippers are never moved. A group whose joints are all within ``SKIP_BELOW_RAD`` of the
target is skipped; a head/waist group that would have to move more than
``MAX_BODY_DELTA_RAD`` is skipped with a warning (guards against a bad reading).

Uses the GDK's blocking joint position planning call (``joint_control_request``, joint
position control mode). Needs ``source /home/agi/app/env.sh`` in the console's terminal.
With ``G2_REC__MOCK=1`` a mock robot is used.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable

ARM_JOINTS: tuple[str, ...] = (
    *(f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)),
    *(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)),
)
HEAD_JOINTS: tuple[str, ...] = tuple(f"idx1{i}_head_joint{i}" for i in range(1, 4))
WAIST_JOINTS: tuple[str, ...] = tuple(f"idx0{i}_body_joint{i}" for i in range(1, 6))

CONTROL_MODE_POSITION = 1
CONTROL_MODES_FOR_JOINT_MOVES = (1, 3)  # joint position, joint impedance (GDK docs)
SKIP_BELOW_RAD = 0.01  # group already there: no command
MAX_BODY_DELTA_RAD = 1.0  # head/waist: refuse larger moves (likely a bad reading)
WAIST_MAX_VELOCITY = 0.1  # rad/s: the waist moves the whole upper body


def pose_groups(training_pose: dict, *, head: bool, waist: bool) -> list[tuple[str, dict]]:
    """[(group name, {joint: target})] from a training pose (as in /api/v1/status)."""
    by_name = dict(zip(training_pose["joint_names"], training_pose["joints"], strict=True))
    wanted = [("arms", ARM_JOINTS)]
    if head:
        wanted.append(("head", HEAD_JOINTS))
    if waist:
        wanted.append(("waist", WAIST_JOINTS))
    groups = []
    for group, names in wanted:
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"training pose lacks {group} joints: {missing}")
        groups.append((group, {n: float(by_name[n]) for n in names}))
    return groups


class Homer:
    """Slow, blocking moves of joint groups to a target through the AgiBot GDK."""

    def __init__(self, velocity: float) -> None:
        if not 0.0 < velocity <= 0.6:
            raise ValueError("return velocity must be in (0, 0.6] rad/s")
        self.velocity = velocity
        try:
            import agibot_gdk
        except ImportError as error:
            raise RuntimeError(
                "agibot_gdk not importable — run `source /home/agi/app/env.sh` in this "
                "terminal before starting the console with --return-to-start"
            ) from error
        self._gdk = agibot_gdk
        res = agibot_gdk.gdk_init()
        if res not in (0, agibot_gdk.GDKRes.kSuccess):
            raise RuntimeError(f"gdk_init failed ({res})")
        self._robot = agibot_gdk.Robot()
        time.sleep(1.5)  # Robot() initializes asynchronously

    def current(self) -> dict[str, float]:
        js = self._robot.get_joint_states()
        states = js.get("states", []) if isinstance(js, dict) else js.states
        pos = {}
        for s in states:
            name = s["name"] if isinstance(s, dict) else s.name
            value = s["motor_position"] if isinstance(s, dict) else s.motor_position
            pos[name] = float(value)
        return pos

    def _ensure_joint_mode(self) -> None:
        mode = int(self._robot.get_motion_control_status().control_mode)
        if mode not in CONTROL_MODES_FOR_JOINT_MOVES:
            self._robot.set_control_mode(CONTROL_MODE_POSITION)
            time.sleep(0.5)

    def _move(self, targets: dict[str, float], velocity: float, delta: float, group: str) -> None:
        req = self._gdk.JointControlReq()
        req.joint_names = list(targets)
        req.joint_positions = list(targets.values())
        req.joint_velocities = [velocity] * len(targets)
        req.life_time = delta / velocity + 5.0
        req.detail = f"g2-recorder return to start pose ({group})"
        res = self._robot.joint_control_request(req)
        if res not in (0, self._gdk.GDKRes.kSuccess):
            raise RuntimeError(f"{group}: joint_control_request returned {res}")

    def move_groups(self, groups: list[tuple[str, dict]], say: Callable[[str], None]) -> None:
        """Move each group in order (blocking). `say` reports progress and skips."""
        self._ensure_joint_mode()
        for group, targets in groups:
            now = self.current()
            missing = [n for n in targets if n not in now]
            if missing:
                say(f"{group}: skipped, no live reading for {missing}")
                continue
            delta = max(abs(targets[n] - now[n]) for n in targets)
            if delta < SKIP_BELOW_RAD:
                continue
            if group != "arms" and delta > MAX_BODY_DELTA_RAD:
                say(f"{group}: skipped, {delta:.2f} rad away (> {MAX_BODY_DELTA_RAD}) — check it")
                continue
            velocity = min(self.velocity, WAIST_MAX_VELOCITY) if group == "waist" else self.velocity
            say(f"{group}: moving {delta:.2f} rad at {velocity:.2f} rad/s …")
            self._move(targets, velocity, delta, group)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._gdk.gdk_release()


class MockHomer:
    """No robot: pretends to move each group for ~0.5 s (G2_REC__MOCK=1)."""

    def __init__(self, velocity: float) -> None:
        self.velocity = velocity

    def move_groups(self, groups: list[tuple[str, dict]], say: Callable[[str], None]) -> None:
        for group, _ in groups:
            say(f"{group}: moving (mock) …")
            time.sleep(0.5)

    def close(self) -> None:
        pass


def make_homer(velocity: float) -> Homer | MockHomer:
    if os.environ.get("G2_REC__MOCK", "") not in ("", "0", "false", "False"):
        return MockHomer(velocity)
    return Homer(velocity)

"""Move both arms back to the captured start pose between episodes.

Used by the operator console (``scripts/teleop_record.py --return-to-start``). This is
the only part of g2-recorder that moves the robot; the recorder dataflow itself stays
read-only. Head, waist and grippers are not moved.

Uses the GDK's blocking joint position planning call (``joint_control_request``, joint
position control mode). Needs ``source /home/agi/app/env.sh`` in the console's terminal.
With ``G2_REC__MOCK=1`` a mock arm is used (no robot).
"""

from __future__ import annotations

import contextlib
import os
import time

ARM_JOINTS: tuple[str, ...] = (
    *(f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)),
    *(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)),
)
CONTROL_MODE_POSITION = 1
CONTROL_MODES_FOR_JOINT_MOVES = (1, 3)  # joint position, joint impedance (GDK docs)


def arm_targets(training_pose: dict) -> dict[str, float]:
    """The 14 arm joint targets of a training pose (as returned by /api/v1/status)."""
    by_name = dict(zip(training_pose["joint_names"], training_pose["joints"], strict=True))
    missing = [n for n in ARM_JOINTS if n not in by_name]
    if missing:
        raise ValueError(f"training pose lacks arm joints: {missing}")
    return {n: float(by_name[n]) for n in ARM_JOINTS}


class ArmHomer:
    """Slow, blocking arm move to a joint target through the AgiBot GDK."""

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

    def current_arms(self) -> dict[str, float]:
        js = self._robot.get_joint_states()
        states = js.get("states", []) if isinstance(js, dict) else js.states
        pos = {}
        for s in states:
            name = s["name"] if isinstance(s, dict) else s.name
            value = s["motor_position"] if isinstance(s, dict) else s.motor_position
            pos[name] = float(value)
        return {n: pos[n] for n in ARM_JOINTS if n in pos}

    def _ensure_joint_mode(self) -> None:
        mode = int(self._robot.get_motion_control_status().control_mode)
        if mode not in CONTROL_MODES_FOR_JOINT_MOVES:
            self._robot.set_control_mode(CONTROL_MODE_POSITION)
            time.sleep(0.5)

    def move_arms(self, targets: dict[str, float]) -> None:
        """Blocking: returns once the arms arrived (or raises)."""
        self._ensure_joint_mode()
        current = self.current_arms()
        delta = max((abs(targets[n] - current[n]) for n in targets if n in current), default=0.0)
        req = self._gdk.JointControlReq()
        req.joint_names = list(targets)
        req.joint_positions = list(targets.values())
        req.joint_velocities = [self.velocity] * len(targets)
        req.life_time = delta / self.velocity + 5.0
        req.detail = "g2-recorder return to start pose"
        res = self._robot.joint_control_request(req)
        if res not in (0, self._gdk.GDKRes.kSuccess):
            raise RuntimeError(f"joint_control_request returned {res}")

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._gdk.gdk_release()


class MockHomer:
    """No robot: pretends to move for ~1 s (G2_REC__MOCK=1)."""

    def __init__(self, velocity: float) -> None:
        self.velocity = velocity

    def move_arms(self, targets: dict[str, float]) -> None:
        time.sleep(1.0)

    def close(self) -> None:
        pass


def make_homer(velocity: float) -> ArmHomer | MockHomer:
    if os.environ.get("G2_REC__MOCK", "") not in ("", "0", "false", "False"):
        return MockHomer(velocity)
    return ArmHomer(velocity)

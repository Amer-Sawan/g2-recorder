#!/usr/bin/env python3
"""Read-only G2 bus probe — confirms state/action topics are readable.

Subscribes (NEVER publishes) to the joint + gripper state/command topics and
prints a 1 Hz heartbeat per topic: message rate, DOF count, a sample of
positions, and whether the values MOVED during the window. Run it, then teleop
the arms AND actuate the grippers; the command topics should come alive and change.

Gripper coverage (the 22-DOF gap): the omnipicker is NOT on /hal/joint_state.
Its state is on /hal/{left,right}_ee_data (EndState); its commanded target comes
with the full 24-DOF /retarget/target_state (verified 2026-07-06). The
/wbc/{left,right}_ee_command topics probed below turned out DEAD for the
omnipicker (0 msgs under teleop) — kept here as the historical check.

Usage (on a machine on the robot's network):
    source ~/.cache/agibot/app/env.sh
    python3 probe_bus.py            # runs 60s
    python3 probe_bus.py 120        # custom duration (seconds)

Safe: this only creates subscribers. It issues no joint write / control calls.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

from agibot_gdk import dds
from genie_msgs_pb.msg import JointCommand_pb2, JointState_pb2

try:
    from genie_msgs_pb.msg import JointPositionControl_pb2

    HAS_WBC = True
except Exception:
    HAS_WBC = False

# EndState carries the gripper (end-effector) STATE on /hal/{left,right}_ee_data.
# Lazily probed so the script still runs on SDKs that lack the type.
try:
    from genie_msgs_pb.msg import EndState_pb2

    HAS_ENDSTATE = True
except Exception:
    HAS_ENDSTATE = False

# The gripper COMMAND topics /wbc/{left,right}_ee_command are published as
# sensor_msgs (NOT genie_msgs) JointState — verified live via `aorta topic info`.
# The DDS type name must match the publisher's or the subscriber gets no data.
try:
    from sensor_msgs_pb.msg import JointState_pb2 as SensorJointState_pb2

    HAS_EE_CMD = True
except Exception:
    HAS_EE_CMD = False

DURATION = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0

# Positions live in a flat `position`/`positions` field on JointState/JointCommand,
# but nest under `end_state[*].position` on EndState. Each extractor returns a flat
# list[float] so the range/MOVED logic below is type-agnostic.
Extractor = Callable[[object], "list[float]"]


def _flat_positions(msg) -> list[float]:
    return list(getattr(msg, "position", []) or getattr(msg, "positions", []) or [])


def _endstate_positions(msg) -> list[float]:
    return [float(getattr(ms, "position", 0.0)) for ms in getattr(msg, "end_state", [])]


def _reactive_positions(msg) -> list[float]:
    """Flatten target_joint_positions across all retarget groups (VR teleop input)."""
    out: list[float] = []
    for grp in getattr(msg, "retarget_groups", []):
        out.extend(float(p) for p in getattr(grp, "target_joint_positions", []))
    return out


_GRIPPER_JOINTS = ("idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1")


def _named_grippers(msg) -> list[float]:
    """Pull ONLY the gripper joints out of a named JointState, by name (order-safe).

    Isolates the gripper columns of /retarget/target_state so their MOVED range is
    not masked by arm motion, and lets us compare commanded target vs ee_data.
    """
    names = list(getattr(msg, "name", []) or [])
    pos = list(getattr(msg, "position", []) or [])
    idx = {n: i for i, n in enumerate(names)}
    return [float(pos[idx[j]]) for j in _GRIPPER_JOINTS if j in idx and idx[j] < len(pos)]


def _msg_names(msg) -> list[str]:
    """Joint names if the message carries them (JointState), else group ids."""
    names = list(getattr(msg, "name", []) or [])
    if names:
        return names
    groups = getattr(msg, "retarget_groups", None)
    if groups is not None:
        return [f"grp{getattr(g, 'group_id', '?')}" for g in groups]
    return []


class TopicStat:
    def __init__(self, tag: str, extractor: Extractor) -> None:
        self.tag = tag
        self.extract = extractor
        self.count = 0
        self.njoints = 0
        self.last_pos: list[float] = []
        self.names: list[str] = []
        self.lo: list[float] = []
        self.hi: list[float] = []
        self.last_ts = 0

    def update(self, msg, info) -> None:
        pos = self.extract(msg)
        self.count += 1
        self.njoints = len(pos)
        self.last_pos = pos
        names = _msg_names(msg)
        if names:
            self.names = names
        self.last_ts = getattr(info, "source_ts_ns", 0)
        if not self.lo:
            self.lo, self.hi = list(pos), list(pos)
        else:
            for i, p in enumerate(pos[: len(self.lo)]):
                self.lo[i] = min(self.lo[i], p)
                self.hi[i] = max(self.hi[i], p)

    def moved(self) -> float:
        return max((hi - lo for hi, lo in zip(self.hi, self.lo, strict=True)), default=0.0)


def main() -> None:
    node = dds.Node("g2_bus_probe")
    # BEST_EFFORT reader is compatible with the RELIABLE publishers on the ee
    # topics (a reader may request weaker reliability than the writer offers).
    qos = dds.GDKQoS(
        history=dds.GDKQoSHistory.KEEP_LAST,
        depth=10,
        reliability=dds.GDKQoSReliability.BEST_EFFORT,
        durability=dds.GDKQoSDurability.VOLATILE,
    )

    stats: dict[str, TopicStat] = {}

    def sub(
        topic: str,
        proto_type,
        extractor: Extractor = _flat_positions,
        label: str | None = None,
    ) -> None:
        # Key by label, not topic, so a topic can be probed under two message
        # types at once (see the ee_command dual-publisher case below).
        key = label or topic
        st = TopicStat(key, extractor)
        stats[key] = st
        node.create_subscriber(topic, proto_type, qos, lambda m, i: st.update(m, i))

    # --- Arms/body/head: 22-DOF state + commanded action (already recorded) ---
    sub("/hal/joint_state", JointState_pb2.JointState)
    sub("/hal/joint_cmd", JointCommand_pb2.JointCommand)
    if HAS_WBC:
        sub("/wbc/joint_position_control", JointPositionControl_pb2.JointPositionControl)

    # --- Grippers: the missing 2 DOF (idx31/71_gripper_l/r_inner_joint1) ---
    # STATE: EndState.end_state[0].position (radians, range ~[-0.785, 0]).
    if HAS_ENDSTATE:
        sub("/hal/left_ee_data", EndState_pb2.EndState, _endstate_positions)
        sub("/hal/right_ee_data", EndState_pb2.EndState, _endstate_positions)
    # COMMAND candidates. arbitrator_runner (the action-source arbiter) publishes
    # the commanded gripper target as genie_msgs JointState. /wbc/gripper_command
    # is the primary suspect (dds_record subscribes to it); /wbc/hand_command is
    # the dexterous-hand analog. Whichever MOVES under teleop is the bus-native
    # gripper ACTION to record (no mirror needed).
    sub("/wbc/gripper_command", JointState_pb2.JointState)
    sub("/wbc/hand_command", JointState_pb2.JointState)
    # /wbc/{left,right}_ee_command has two publishers of different types; probe
    # both. Kept as a fallback — showed 0 msgs under both control paths so far.
    for side in ("left", "right"):
        topic = f"/wbc/{side}_ee_command"
        sub(topic, JointState_pb2.JointState, label=f"{topic} (genie)")
        if HAS_EE_CMD:
            sub(topic, SensorJointState_pb2.JointState, label=f"{topic} (sensor)")
    # Alternative gripper STATE at joint level (sensor_msgs JointState).
    if HAS_EE_CMD:
        sub("/hal/gripper_joint_state", SensorJointState_pb2.JointState)

    # VR TELEOP INPUT (GenieLink via /gdk/retarget). The pinch/gripper gesture
    # enters here before the arbitrator. /retarget/target_state is the retargeted
    # joint TARGET as a flat JointState — if its `name` list includes the gripper
    # joints, that's the bus-native gripper ACTION. The ReactiveControl topics
    # carry per-group target_joint_positions (gripper group id 7/... ).
    if HAS_EE_CMD:
        # NOTE: aorta's Python binding delivers a topic to only ONE subscriber per
        # node, so we subscribe target_state once. Use the gripper-only extractor:
        # njoints=2, last_pos=[gripper_l, gripper_r], MOVED range = commanded gripper
        # travel (compare against /hal/*_ee_data achieved). The full 24-name list was
        # already confirmed in the prior run.
        sub(
            "/retarget/target_state",
            SensorJointState_pb2.JointState,
            _named_grippers,
            label="/retarget/target_state GRIPPERS",
        )
    try:
        from genie_msgs_pb.msg import ReactiveControl_pb2

        for topic in ("/gdk/retarget", "/teleop/retarget", "/teleop/joint_position"):
            sub(topic, ReactiveControl_pb2.ReactiveControl, _reactive_positions)
    except Exception:
        print("WARN: ReactiveControl_pb2 unavailable — retarget topics not probed.\n", flush=True)

    print(
        f"listening {DURATION:.0f}s on {len(stats)} topics — "
        "teleop the arms AND open/close the grippers now...\n",
        flush=True,
    )
    if not HAS_ENDSTATE:
        print("WARN: EndState_pb2 unavailable — gripper STATE topics not probed.\n", flush=True)
    if not HAS_EE_CMD:
        print("WARN: sensor_msgs JointState unavailable — command topics not probed.\n", flush=True)
    start = time.monotonic()
    last = {t: 0 for t in stats}
    while time.monotonic() - start < DURATION:
        time.sleep(1.0)
        line = []
        for t, st in stats.items():
            rate = st.count - last[t]
            last[t] = st.count
            sample = [round(p, 3) for p in st.last_pos[:3]]
            line.append(f"{t}: {rate:3d}Hz n={st.njoints} {sample}")
        print(" | ".join(line), flush=True)

    print("\n=== SUMMARY ===", flush=True)
    for t, st in stats.items():
        verdict = "MOVED ✓" if st.moved() > 1e-3 else "static (no change seen)"
        print(
            f"{t:32s} msgs={st.count:6d} njoints={st.njoints} "
            f"max-range={st.moved():.4f} -> {verdict}",
            flush=True,
        )
        # Names reveal whether a JointState/retarget target includes the grippers.
        if st.names and st.count:
            print(f"{'':34s}names[{len(st.names)}]: {st.names}", flush=True)
    print(
        "\nExpected while teleoping:\n  /hal/joint_state + /hal/joint_cmd MOVED (arms, 22 DOF).",
        flush=True,
    )
    print(
        "  /hal/{left,right}_ee_data MOVED when you open/close a gripper "
        "= bus-native gripper STATE.\n"
        "  /wbc/{left,right}_ee_command MOVED then too = bus-native gripper ACTION "
        "(record it directly; no mirror).\n"
        "  If ee_command stays static but ee_data moves, the command isn't streamed "
        "under teleop -> fall back to action = gripper state.",
        flush=True,
    )


if __name__ == "__main__":
    main()

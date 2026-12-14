"""Joint reader backed by direct DDS subscription through agibot_gdk.

24-DOF state and action, verified on-robot 2026-07-06:

- observation.state = /hal/joint_state.motor_position (22: body/head/arms) merged
  with the two gripper joints from /hal/{left,right}_ee_data (EndState.position).
  motor_position is radians and matches the commanded target; the raw `position`
  field is encoder-count junk for the arms.
- action = /retarget/target_state (sensor_msgs JointState, 24 DOF INCLUDING both
  grippers) — the VR-teleop retarget target. The omnipicker command is NOT on
  /hal/joint_cmd (arms only) nor on any /wbc/*_command topic (dead for this
  end-effector); /retarget/target_state is the only bus-native source carrying it.

Force/torque:

- observation.joint_effort comes free with the two topics above — `effort` on
  /hal/joint_state and EndState.end_state[0].effort on the grippers, both motor
  torque in N·m, merged into the same 24-DOF canonical order as the state.
- observation.wrench.* = /wbc/motion_control_status (genie_msgs MotionControlStatus),
  field `frame_wrenchs`: Cartesian wrist force (N) and torque (N·m) per end-effector
  frame. This is a *status* topic and is NOT one of the dead /wbc/*_command topics of
  measured 100 Hz RELIABLE. Do not confuse it with
  /hal/{left,right}_ee_force_data, which looks like an alternative but
  whose message type has never been determined on this robot — it looks like a gripper
  tactile array, not a wrist wrench, and is deliberately not subscribed.

agibot_gdk, genie_msgs_pb and sensor_msgs_pb are imported lazily; they exist only
on the robot (after `source ~/.cache/agibot/app/env.sh`). Use recorder.readers.mock off-robot.
"""

from __future__ import annotations

import threading
import time

from recorder.joints import reorder_by_name, reorder_mapping
from recorder.models import WRENCH_DIM, JointSample, WrenchSample

STATE_TOPIC = "/hal/joint_state"
LEFT_EE_TOPIC = "/hal/left_ee_data"
RIGHT_EE_TOPIC = "/hal/right_ee_data"
ACTION_TOPIC = "/retarget/target_state"
WRENCH_TOPIC = "/wbc/motion_control_status"


def wrench_side(frame_name: str) -> str | None:
    """Classify an end-effector frame name as "left", "right" or neither.

    The four published frames are `arm_l_end_link`, `left_tool0_body`,
    `arm_r_end_link`, `right_tool0_body`, so the side is a whole underscore token —
    "l"/"r" or "left"/"right". A naive substring test on "l"/"r" is wrong here:
    `arm_l_end_link` contains an "r" in "arm". Unrecognised names return None and are
    dropped rather than guessed at.
    """
    tokens = frame_name.split("_")
    if "left" in tokens or "l" in tokens:
        return "left"
    if "right" in tokens or "r" in tokens:
        return "right"
    return None


def extract_wrenches(frame_names, frame_wrenchs) -> tuple[list[float] | None, list[float] | None]:
    """Collapse `frame_wrenchs` to one 6-vector per arm, or None where absent.

    `frame_wrenchs` has four entries but only two independent signals: the wrist
    (`arm_l_end_link`) and the tool (`left_tool0_body`) carry an identical value in
    every measured sample, same on the right. Recording both would double every row
    and imply four independent measurement sites that do not exist, so the first
    entry per arm wins.
    """
    sides: dict[str, list[float]] = {}
    for name, wrench in zip(frame_names, frame_wrenchs, strict=False):
        side = wrench_side(name)
        if side is None or side in sides:
            continue
        sides[side] = [
            wrench.force.x,
            wrench.force.y,
            wrench.force.z,
            wrench.torque.x,
            wrench.torque.y,
            wrench.torque.z,
        ]
    return sides.get("left"), sides.get("right")


def _message_timestamp(info) -> int:
    """Return the message epoch-ns timestamp, preferring the publisher's clock.

    source_ts_ns is unset without PTP, so fall through publish_ts_ns and recv_ts_ns
    to the local wall clock; a zero timestamp would break sensor alignment.
    """
    for field_name in ("source_ts_ns", "publish_ts_ns", "recv_ts_ns"):
        ts = int(getattr(info, field_name, 0) or 0)
        if ts:
            return ts
    return time.time_ns()


def select_action(target: JointSample | None, state: JointSample | None) -> JointSample | None:
    """Latch the last commanded target; before the first one, seed from state.

    `/retarget/target_state` is motion-gated — the retargeter only publishes while
    the VR input changes, so it goes silent whenever the operator holds a pose. A
    commanded target is a setpoint that persists until changed, so we carry the last
    one forward (latched) rather than letting it "go stale". Before the very first
    target arrives (episode cold-start), the implicit command is "hold the current
    pose", so we seed from the observed state and mark it is_commanded=False for audit.

    Returns None only when neither a command nor a complete state vector exists yet.
    """
    if target is not None:
        return JointSample(ts_ns=target.ts_ns, joints=target.joints, is_commanded=True)
    if state is not None:
        return JointSample(ts_ns=state.ts_ns, joints=state.joints, is_commanded=False)
    return None


class GdkBusJointReader:
    """Caches the latest joint state, action and wrist wrench from the bus.

    State is assembled from three topics (joint_state + both ee_data); action from
    the single 24-DOF retarget target. read_state returns None until every source
    has published at least once (so the merged vector is complete). The wrench has
    its own source and its own clock, so it is a separate read.
    """

    def __init__(self) -> None:
        from agibot_gdk import dds
        from genie_msgs_pb.msg import EndState_pb2, JointState_pb2, MotionControlStatus_pb2
        from sensor_msgs_pb.msg import JointState_pb2 as SensorJointState_pb2

        self._lock = threading.Lock()
        # State is merged by name across three topics; keep the latest of each,
        # WITH its own timestamp — the merged sample is only as fresh as its
        # oldest source (see read_state).
        self._state_joints: dict[str, float] = {}
        self._state_effort: dict[str, float] = {}
        self._grippers: dict[str, float] = {}
        self._gripper_effort: dict[str, float] = {}
        self._gripper_ts: dict[str, int] = {}
        self._state_ts: int = 0
        self._action: JointSample | None = None
        self._wrench: WrenchSample | None = None

        qos = dds.GDKQoS(
            reliability=dds.GDKQoSReliability.BEST_EFFORT,
            durability=dds.GDKQoSDurability.VOLATILE,
        )
        node = dds.Node("g2_recorder_bus")
        node.create_subscriber(STATE_TOPIC, JointState_pb2.JointState, qos, self._on_state)
        node.create_subscriber(LEFT_EE_TOPIC, EndState_pb2.EndState, qos, self._on_end_state)
        node.create_subscriber(RIGHT_EE_TOPIC, EndState_pb2.EndState, qos, self._on_end_state)
        node.create_subscriber(ACTION_TOPIC, SensorJointState_pb2.JointState, qos, self._on_action)
        # A subscriber may request weaker reliability than the publisher offers, so
        # the same BEST_EFFORT/VOLATILE QoS is fine against this RELIABLE topic.
        node.create_subscriber(
            WRENCH_TOPIC, MotionControlStatus_pb2.MotionControlStatus, qos, self._on_wrench
        )
        self._node = node

    def _on_state(self, msg, info) -> None:
        joints = dict(zip(msg.name, msg.motor_position, strict=True))
        # `effort` is motor torque in N·m on the same joints. Kept as a separate
        # mapping rather than zipped into `joints` so a message missing either
        # field degrades one signal instead of failing the other.
        effort = (
            dict(zip(msg.name, msg.effort, strict=True)) if len(msg.effort) == len(msg.name) else {}
        )
        with self._lock:
            self._state_joints = joints
            if effort:
                self._state_effort = effort
            self._state_ts = _message_timestamp(info)

    def _on_end_state(self, msg, info) -> None:
        # EndState.name[i] maps to EndState.end_state[i] (a MotorState). Use
        # .position — the gripper opening, matching the retarget action target — and
        # .effort for the same joint's motor torque in N·m.
        grippers = {name: ms.position for name, ms in zip(msg.name, msg.end_state, strict=True)}
        efforts = {name: ms.effort for name, ms in zip(msg.name, msg.end_state, strict=True)}
        ts = _message_timestamp(info)
        with self._lock:
            self._grippers.update(grippers)
            self._gripper_effort.update(efforts)
            for name in grippers:
                self._gripper_ts[name] = ts

    def _on_action(self, msg, info) -> None:
        sample = JointSample(
            ts_ns=_message_timestamp(info),
            joints=reorder_by_name(list(msg.name), list(msg.position)),
        )
        with self._lock:
            self._action = sample

    def _on_wrench(self, msg, info) -> None:
        left, right = extract_wrenches(msg.frame_names, msg.frame_wrenchs)
        if left is None and right is None:
            # No frame name classified — recording this as a valid zero would be
            # exactly the silent corruption the validity flags exist to prevent.
            return
        with self._lock:
            self._wrench = WrenchSample(
                ts_ns=_message_timestamp(info),
                mode=int(msg.mode),
                left=left or [0.0] * WRENCH_DIM,
                right=right or [0.0] * WRENCH_DIM,
                left_valid=left is not None,
                right_valid=right is not None,
            )

    def read_state(self) -> JointSample | None:
        """The merged 24-DOF state, stamped with its OLDEST source.

        /hal/joint_state and the two /hal/{left,right}_ee_data topics are
        independent publishers: stamping the merged vector with the joint
        clock alone hid a frozen gripper feed completely — the sampler's
        staleness gate saw a fresh sample and recorded the stuck gripper value
        as valid observed state (silent training-data corruption). The vector
        is one reading, so it is exactly as fresh as its stalest component.

        `effort` rides along on the same two sources and gets the same treatment:
        it is None until all 24 joints have reported one.
        """
        with self._lock:
            merged = {**self._state_joints, **self._grippers}
            efforts = {**self._state_effort, **self._gripper_effort}
            timestamps = [self._state_ts, *self._gripper_ts.values()]
        joints = reorder_mapping(merged)
        if joints is None or not all(timestamps):
            return None
        return JointSample(
            ts_ns=min(timestamps),
            joints=joints,
            # A 24-vector once every joint reported, else None — the sampler
            # records an absent effort as absent rather than as a zero, because a
            # real 0 N·m and "not measured" must not look the same in the data.
            effort=reorder_mapping(efforts),
        )

    def read_action(self) -> JointSample | None:
        # Latch the last commanded target; seed from state before the first one
        # (see select_action). Never returns a "stale" action to drop on — a held
        # setpoint is the current command.
        with self._lock:
            target = self._action
        # the state seed is only consulted before the first target — skip the
        # full merged-state assembly (lock + dict merges + 24-joint reorder)
        # that select_action would throw away on every steady-state tick
        return select_action(target, self.read_state() if target is None else None)

    def read_wrench(self) -> WrenchSample | None:
        """The latest wrist wrench, or None until the topic has published.

        Separate from read_state on purpose: it is a different publisher on a
        different clock, so the sampler gates it on its own staleness instead of
        inheriting the joint vector's.
        """
        with self._lock:
            return self._wrench

    def wrench_seen(self) -> bool:
        """True once /wbc/motion_control_status has published at least once."""
        with self._lock:
            return self._wrench is not None

    def self_check(self, tol: float = 0.2) -> bool:
        """Return True when state and action agree within `tol` radians per joint.

        Observed state (motor_position + ee position) tracks the commanded retarget
        target; a large mismatch means state was read from a wrong field.
        """
        state, action = self.read_state(), self.read_action()
        if state is None or action is None:
            return False
        return all(abs(s - a) < tol for s, a in zip(state.joints, action.joints, strict=True))

    def close(self) -> None:
        if getattr(self, "_node", None) is not None:
            del self._node

"""Canonical joint ordering for the G2 state and action vectors.

Readings are mapped by joint name into this fixed order so state and action stay
aligned regardless of the order the bus publishes them in.

The order (and the two gripper joints) matches the retarget action topic
`/hal/... /retarget/target_state` exactly — body, head, arm_l, gripper_l, arm_r,
gripper_r — so the 24-DOF action vector reorders straight into it, and the state
vector (joint_state + the two end-effector topics) reorders into the same slots.
The omnipicker is 1 actuated DOF per hand; its many URDF linkage joints are not
on the bus. Verified on-robot 2026-07-06.
"""

from __future__ import annotations

# The two actuated gripper joints (omnipicker), one per hand. Sourced from the
# end-effector state topics (/hal/{left,right}_ee_data) and the action topic.
GRIPPER_JOINTS: tuple[str, ...] = (
    "idx31_gripper_l_inner_joint1",
    "idx71_gripper_r_inner_joint1",
)

CANONICAL_JOINTS: tuple[str, ...] = (
    "idx01_body_joint1",
    "idx02_body_joint2",
    "idx03_body_joint3",
    "idx04_body_joint4",
    "idx05_body_joint5",
    "idx11_head_joint1",
    "idx12_head_joint2",
    "idx13_head_joint3",
    "idx21_arm_l_joint1",
    "idx22_arm_l_joint2",
    "idx23_arm_l_joint3",
    "idx24_arm_l_joint4",
    "idx25_arm_l_joint5",
    "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
    "idx31_gripper_l_inner_joint1",
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
    "idx71_gripper_r_inner_joint1",
)

NUM_JOINTS: int = len(CANONICAL_JOINTS)


def reorder_by_name(names: list[str], values: list[float]) -> list[float]:
    """Return `values` reordered into CANONICAL_JOINTS order, keyed by joint name.

    Names outside CANONICAL_JOINTS are dropped. Raises KeyError if a canonical
    joint is absent from `names`, ValueError if `names` and `values` differ in length.
    """
    if len(names) != len(values):
        raise ValueError(f"names/values length mismatch: {len(names)} != {len(values)}")
    by_name = dict(zip(names, values, strict=True))
    return [by_name[name] for name in CANONICAL_JOINTS]


def reorder_mapping(by_name: dict[str, float]) -> list[float] | None:
    """Reorder a {name: value} mapping into CANONICAL_JOINTS order.

    Returns None if any canonical joint is missing (e.g. an end-effector topic
    hasn't published yet) so callers can treat the sample as not-yet-available
    rather than raising mid-recording.
    """
    if not all(name in by_name for name in CANONICAL_JOINTS):
        return None
    return [by_name[name] for name in CANONICAL_JOINTS]


# Command limits the GDK enforces (config_parser.cpp rejects the WHOLE
# JointControl request when one value is out of range). Arms: vendor URDF of
# the robot's gripper profile, G2_t2_crsB_ctek90d — 0.035 rad (2°) tighter than
# the omnipicker URDF this table was first taken from. On-robot 2026-08-21 an
# auto-captured pose held idx67_arm_r_joint7 between the two (≤ 1.5708, yet
# "Param idx67_arm_r_joint7 value is out of range"), so the omnipicker values
# let the 500 through; 2026-08-19 the same with idx66_arm_r_joint6 past
# 1.0472. Every homing attempt 500'd, motion FAULTed, the robot never moved
# between episodes. Body/head/gripper values stay as accepted on-robot so far
# (the two URDFs disagree on the head by 2×; no rejection seen there).
# The live bus state can sit slightly outside the command range (overshoot at
# a mechanical stop, teleop pushing past a soft limit), so a captured state
# must be clamped before it is ever replayed as a command.
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "idx01_body_joint1": (-1.06, 0.0),
    "idx02_body_joint2": (0.0, 2.65),
    "idx03_body_joint3": (-1.91, 1.57),
    "idx04_body_joint4": (-0.43, 0.43),
    "idx05_body_joint5": (-3.05, 3.05),
    "idx11_head_joint1": (-1.57, 1.57),
    "idx12_head_joint2": (-0.349, 0.349),
    "idx13_head_joint3": (-0.523, 0.523),
    "idx21_arm_l_joint1": (-3.0718, 3.0718),
    "idx22_arm_l_joint2": (-2.0595, 2.0595),
    "idx23_arm_l_joint3": (-3.0718, 3.0718),
    "idx24_arm_l_joint4": (-2.4959, 1.0123),
    "idx25_arm_l_joint5": (-3.0718, 3.0718),
    "idx26_arm_l_joint6": (-1.0123, 1.0123),
    "idx27_arm_l_joint7": (-1.5359, 1.5359),
    "idx31_gripper_l_inner_joint1": (-0.7854, 0.0),
    "idx61_arm_r_joint1": (-3.0718, 3.0718),
    "idx62_arm_r_joint2": (-2.0595, 2.0595),
    "idx63_arm_r_joint3": (-3.0718, 3.0718),
    "idx64_arm_r_joint4": (-2.4959, 1.0123),
    "idx65_arm_r_joint5": (-3.0718, 3.0718),
    "idx66_arm_r_joint6": (-1.0123, 1.0123),
    "idx67_arm_r_joint7": (-1.5359, 1.5359),
    "idx71_gripper_r_inner_joint1": (-0.7854, 0.0),
}


def clamp_to_limits(values: list[float]) -> tuple[list[float], dict[str, tuple[float, float]]]:
    """Clamp a canonical-order joint vector into the command limits.

    Returns the clamped vector plus {joint: (original, clamped)} for every
    value that moved. Boundary values are legal commands (the GDK accepted
    body_joint1 at exactly 0.0 while rejecting the out-of-range wrist), so the
    clamp is exact — no extra margin that would nudge valid boundary poses.
    """
    clamped: list[float] = []
    changes: dict[str, tuple[float, float]] = {}
    for name, value in zip(CANONICAL_JOINTS, values, strict=True):
        lo, hi = JOINT_LIMITS[name]
        bounded = min(max(value, lo), hi)
        if bounded != value:
            changes[name] = (value, bounded)
        clamped.append(bounded)
    return clamped, changes

"""HighTorque Mini Pi Plus (pi_plus) robot constants for SuperMimic."""

from __future__ import annotations

import re

# Natural joint order of the ported pi_plus MJCF (XML body order == actuator order):
# left leg 6, left arm 4, right leg 6, right arm 4.
PI_PLUS_JOINT_NAMES = (
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_thigh_joint",
    "l_calf_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_upper_arm_joint",
    "l_elbow_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_thigh_joint",
    "r_calf_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_upper_arm_joint",
    "r_elbow_joint",
    "head_yaw_joint",
    "head_pitch_joint",
)  # fmt: skip
NUM_JOINTS = len(PI_PLUS_JOINT_NAMES)

ROOT_BODY = "base_link"
COM_BODY = "base_link"

# Tracked bodies for the tracking reward and critic (same selection as the
# upstream BeyondMimic pi_plus configuration and the G1 SuperMimic reference task).
TRACKED_BODIES = (
    "base_link",
    "l_hip_roll_link",
    "l_calf_link",
    "l_ankle_roll_link",
    "r_hip_roll_link",
    "r_calf_link",
    "r_ankle_roll_link",
    "l_shoulder_roll_link",
    "l_elbow_link",
    "l_wrist_link",
    "r_shoulder_roll_link",
    "r_elbow_link",
    "r_wrist_link",
    "head_yaw_link",
    "head_pitch_link",
)  # fmt: skip

# Collision geoms of src/unilab/assets/robots/pi_plus/pi_plus.xml.
COLLISION_GEOM_NAMES = (
    "base_geom_0",
    "base_geom_1",
    "base_geom_2",
    "base_geom_3",
    "base_geom_4",
    "l_hip_pitch_geom",
    "l_hip_roll_geom",
    "l_thigh_geom",
    "l_calf_geom_0",
    "l_calf_geom_1",
    "l_calf_geom_2",
    "l_calf_geom_3",
    "l_ankle_pitch_geom",
    "l_ankle_roll_geom",
    "l_shoulder_pitch_geom",
    "l_shoulder_roll_geom",
    "l_upper_arm_geom",
    "l_elbow_geom",
    "l_wrist_geom",
    "r_hip_pitch_geom",
    "r_hip_roll_geom",
    "r_thigh_geom",
    "r_calf_geom_0",
    "r_calf_geom_1",
    "r_calf_geom_2",
    "r_calf_geom_3",
    "r_ankle_pitch_geom",
    "r_ankle_roll_geom",
    "r_shoulder_pitch_geom",
    "r_shoulder_roll_geom",
    "r_upper_arm_geom",
    "r_elbow_geom",
    "r_wrist_geom",
    "head_yaw_geom",
    "head_pitch_geom",
)  # fmt: skip

# Position-servo stiffness and effort limit of pi_plus.xml:
# legs kp=80, ankles kp=60, arms kp=30, head kp=10 (effort 3 Nm per URDF);
# leg/ankle/arm forcerange +/-20 Nm, head +/-3 Nm.
JOINT_STIFFNESS = {
    "hip_pitch": 80.0,
    "hip_roll": 80.0,
    "thigh": 80.0,
    "calf": 80.0,
    "ankle_pitch": 60.0,
    "ankle_roll": 60.0,
    "shoulder_pitch": 30.0,
    "shoulder_roll": 30.0,
    "upper_arm": 30.0,
    "elbow": 30.0,
    "head_yaw": 10.0,
    "head_pitch": 10.0,
}
JOINT_EFFORT = {
    "hip_pitch": 20.0,
    "hip_roll": 20.0,
    "thigh": 20.0,
    "calf": 20.0,
    "ankle_pitch": 20.0,
    "ankle_roll": 20.0,
    "shoulder_pitch": 20.0,
    "shoulder_roll": 20.0,
    "upper_arm": 20.0,
    "elbow": 20.0,
    "head_yaw": 3.0,
    "head_pitch": 3.0,
}

# Default (home keyframe) joint positions. The environment reads the live
# default pose from the scene keyframe (``default_keyframe_name: home``); this
# table documents the same pose for tooling.
DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.25,
    ".*_calf_joint": 0.65,
    ".*_ankle_pitch_joint": -0.4,
    ".*_elbow_joint": -1.2,
    "l_shoulder_roll_joint": 0.2,
    "r_shoulder_roll_joint": -0.2,
    "head_yaw_joint": 0.0,
    "head_pitch_joint": 0.0,
}


def joint_key(joint_name: str) -> str:
    """Return the motor key (e.g. ``hip_pitch``) of a pi_plus joint name."""
    stripped = joint_name
    if stripped.startswith(("l_", "r_")):
        stripped = stripped[2:]
    if not stripped.endswith("_joint"):
        raise ValueError(f"Unknown pi_plus joint name: {joint_name!r}")
    return stripped[: -len("_joint")]


def action_scale(joint_name: str) -> float:
    """Position-action scale reproducing the 0.25-effort-fraction convention.

    ``alpha = 0.25 * effort_limit / stiffness`` so a unit policy action moves
    the target by the same fraction of the actuator's static deflection range
    as in the upstream SuperMimic / BeyondMimic recipes.
    """
    key = joint_key(joint_name)
    return 0.25 * JOINT_EFFORT[key] / JOINT_STIFFNESS[key]


def default_joint_pos_list() -> list[float]:
    """Return the home-keyframe default joint positions in natural order."""
    positions = []
    for name in PI_PLUS_JOINT_NAMES:
        value = 0.0
        for pattern, position in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                value = position
        positions.append(value)
    return positions


__all__ = [
    "COLLISION_GEOM_NAMES",
    "COM_BODY",
    "DEFAULT_JOINT_POS",
    "JOINT_EFFORT",
    "JOINT_STIFFNESS",
    "NUM_JOINTS",
    "PI_PLUS_JOINT_NAMES",
    "ROOT_BODY",
    "TRACKED_BODIES",
    "action_scale",
    "default_joint_pos_list",
    "joint_key",
]

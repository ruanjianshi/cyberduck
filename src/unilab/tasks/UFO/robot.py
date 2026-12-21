"""pi_plus robot constants and UFO control defaults.

The pi_plus asset (22 DoF: 20 limb joints + head_yaw/head_pitch, wrists fixed)
is shared with the SuperMimic task, so the natural joint order, effort limits,
stiffness tables, collision geoms and action scale come from
:mod:`unilab.tasks.supermimic.robot`.
"""

from __future__ import annotations

from unilab.tasks.supermimic.robot import (
    COLLISION_GEOM_NAMES,
    COM_BODY,
    DEFAULT_JOINT_POS,
    JOINT_EFFORT,
    JOINT_STIFFNESS,
    NUM_JOINTS,
    PI_PLUS_JOINT_NAMES,
    ROOT_BODY,
    TRACKED_BODIES,
    action_scale,
    default_joint_pos_list,
    joint_key,
)

# UFO (G1 training recipe) control mapping:
#   policy action in [-1, 1] --normalize_action_to--> raw action in [-5, 5]
#   target = default_q + action_scale * effort / stiffness * raw_action
# This reproduces the upstream ``normalize_action`` + ``action_rescale``
# recipe: a unit policy action moves each joint target by
# ``1.25 * effort / stiffness`` radians.
BFM_ACTION_SCALE = 0.25
BFM_ACTION_CLIP_VALUE = 5.0
BFM_NORMALIZE_ACTION_FROM = 1.0
BFM_NORMALIZE_ACTION_TO = 5.0

# Feet and ankle-roll joints used by the auxiliary rewards.
FOOT_BODIES = ("l_ankle_roll_link", "r_ankle_roll_link")
ANKLE_ROLL_JOINTS = ("l_ankle_roll_joint", "r_ankle_roll_joint")
ANKLE_ROLL_INDICES = tuple(PI_PLUS_JOINT_NAMES.index(name) for name in ANKLE_ROLL_JOINTS)

# Per-joint soft velocity limits (rad/s) for the aux ``limits_dof_vel`` term.
# The pi_plus URDF does not publish joint velocity limits; these conservative
# values keep the term well-scaled for the ported task.
DOF_VEL_LIMITS = tuple(
    40.0 if key.startswith(("hip", "thigh", "calf", "ankle")) else 30.0
    for key in (joint_key(name) for name in PI_PLUS_JOINT_NAMES)
)

# Auxiliary reward names and scaling from the upstream UFO G1 recipe
# (train_ufo defaults); all penalties are positive raw values and enter
# the aux critic with negative weights.
AUX_REWARD_NAMES = (
    "penalty_torques",
    "penalty_action_rate",
    "limits_dof_pos",
    "limits_torque",
    "penalty_undesired_contact",
    "penalty_feet_ori",
    "penalty_ankle_roll",
    "penalty_slippage",
)

AUX_REWARD_SCALING = {
    "penalty_torques": 0.0,
    "penalty_action_rate": -0.1,
    "limits_dof_pos": -10.0,
    "limits_torque": 0.0,
    "penalty_undesired_contact": -1.0,
    "penalty_feet_ori": -0.4,
    "penalty_ankle_roll": -4.0,
    "penalty_slippage": -2.0,
}

__all__ = [
    "ANKLE_ROLL_INDICES",
    "ANKLE_ROLL_JOINTS",
    "AUX_REWARD_NAMES",
    "AUX_REWARD_SCALING",
    "BFM_ACTION_CLIP_VALUE",
    "BFM_ACTION_SCALE",
    "BFM_NORMALIZE_ACTION_FROM",
    "BFM_NORMALIZE_ACTION_TO",
    "COLLISION_GEOM_NAMES",
    "COM_BODY",
    "DEFAULT_JOINT_POS",
    "DOF_VEL_LIMITS",
    "FOOT_BODIES",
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

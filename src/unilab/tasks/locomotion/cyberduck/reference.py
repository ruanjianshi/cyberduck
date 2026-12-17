"""Reference actions and fixed policy-layout constants for CyberDuck skills.

The side-step reference is deliberately small and analytic.  It is not the
final controller: it gives behavior cloning and early PPO rollouts a safe,
periodic seed that combines a narrow stance, alternating unloading, gentle
hip-yaw steering, and zero-mean fore/aft wheel motion.  PPO is expected to
adapt this seed to contact dynamics and produce net lateral progress.
"""

from __future__ import annotations

import torch

CYBERDUCK_ACTION_WIDTH = 14
CYBERDUCK_POLICY_OBS_WIDTH = 59
CYBERDUCK_CRITIC_OBS_WIDTH = 62

# policy = ang_vel(3) + gravity(3) + joint_pos(12) + joint_vel(14)
#          + last_action(14) + twist(3) + head_pose(4) + body_pose(6)
TWIST_SLICE = slice(46, 49)
BODY_POSE_SLICE = slice(53, 59)


def side_step_reference_action(
    twist: torch.Tensor,
    body_pose: torch.Tensor,
    *,
    narrow_roll: float = 0.20,
    sway_roll: float = 0.10,
    steer_yaw: float = 0.12,
    swing_hip_pitch: float = 0.16,
    swing_calf: float = 0.12,
    wheel_speed: float = 4.0,
    joint_action_scale: float = 0.5,
    wheel_action_scale: float = 20.0,
) -> torch.Tensor:
    """Return the normalized 14-D side-step teacher action.

    ``body_pose[..., 4:6]`` is the common CyberDuck skill clock
    ``[sin(phase), cos(phase)]``.  Positive and negative lateral commands share
    one mirrored reference.  Wheel velocity is zero-mean over a cycle while
    hip yaw changes sign with the wheel velocity, so the fore/aft components
    cancel and their lateral components reinforce each other.
    """

    if twist.ndim != 2 or twist.shape[1] != 3:
        raise ValueError(f"twist must have shape (N, 3), got {tuple(twist.shape)}")
    if body_pose.ndim != 2 or body_pose.shape[1] != 6:
        raise ValueError(f"body_pose must have shape (N, 6), got {tuple(body_pose.shape)}")
    if twist.shape[0] != body_pose.shape[0]:
        raise ValueError("twist and body_pose must have the same batch size")
    if joint_action_scale <= 0.0 or wheel_action_scale <= 0.0:
        raise ValueError("action scales must be positive")

    dtype = twist.dtype
    device = twist.device
    phase_sin = body_pose[:, 4].to(dtype=dtype, device=device)
    phase_cos = body_pose[:, 5].to(dtype=dtype, device=device)
    norm = torch.sqrt(phase_sin.square() + phase_cos.square()).clamp_min(1.0e-6)
    phase_sin = phase_sin / norm
    phase_cos = phase_cos / norm
    direction = torch.sign(twist[:, 1].to(dtype=dtype, device=device))

    # Mirroring the direction also mirrors which leg unloads first.  This must
    # agree with the phase-conditioned load target used by the PPO reward.
    signed_phase = direction * phase_sin
    left_swing = torch.clamp_min(signed_phase, 0.0)
    right_swing = torch.clamp_min(-signed_phase, 0.0)
    common_roll = direction * sway_roll * phase_cos
    steering = direction * steer_yaw * phase_sin

    action = torch.zeros(
        (twist.shape[0], CYBERDUCK_ACTION_WIDTH), dtype=dtype, device=device
    )
    # Joint-position action order is pinned by cyberduck_stand_flat/base.yaml.
    action[:, 0] = steering / joint_action_scale
    action[:, 1] = (-narrow_roll + common_roll) / joint_action_scale
    action[:, 2] = -(swing_hip_pitch * left_swing) / joint_action_scale
    action[:, 3] = -(swing_calf * left_swing) / joint_action_scale
    action[:, 7] = -(0.5 * common_roll) / joint_action_scale
    action[:, 8] = steering / joint_action_scale
    action[:, 9] = (narrow_roll + common_roll) / joint_action_scale
    action[:, 10] = -(swing_hip_pitch * right_swing) / joint_action_scale
    action[:, 11] = -(swing_calf * right_swing) / joint_action_scale
    wheel_action = wheel_speed * phase_sin / wheel_action_scale
    action[:, 12] = wheel_action
    action[:, 13] = wheel_action
    return action.clamp(-1.0, 1.0)


def side_step_reference_action_from_policy_obs(obs: torch.Tensor) -> torch.Tensor:
    """Extract commands from the fixed 59-D actor observation and run the teacher."""

    if obs.ndim != 2 or obs.shape[1] != CYBERDUCK_POLICY_OBS_WIDTH:
        raise ValueError(
            f"policy observation must have shape (N, {CYBERDUCK_POLICY_OBS_WIDTH}), "
            f"got {tuple(obs.shape)}"
        )
    return side_step_reference_action(obs[:, TWIST_SLICE], obs[:, BODY_POSE_SLICE])


__all__ = [
    "BODY_POSE_SLICE",
    "CYBERDUCK_ACTION_WIDTH",
    "CYBERDUCK_CRITIC_OBS_WIDTH",
    "CYBERDUCK_POLICY_OBS_WIDTH",
    "TWIST_SLICE",
    "side_step_reference_action",
    "side_step_reference_action_from_policy_obs",
]

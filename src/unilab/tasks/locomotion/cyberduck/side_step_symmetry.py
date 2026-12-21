"""Left-right mirror symmetry augmentation for the CyberDuck side-step task.

The mirror is a reflection across the sagittal (x-z) plane in the body frame:
left/right legs and wheels swap; yaw/roll joint angles, roll/yaw rates, lateral
gravity/velocity, and the lateral command flip sign; pitch/knee/ankle angles
keep their sign.  The 1 Hz gait clock is shifted by half a period so the
left/right swing windows swap, matching the task's phase-conditioned lift
reward.
"""

from __future__ import annotations

from typing import Any

import torch


def mirror_side_step_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror a batch of 59-D policy observations (or 62-D critic observations)."""
    if obs.ndim != 2 or obs.shape[1] < 59:
        raise ValueError(f"expected (B, >=59) observations, got {tuple(obs.shape)}")
    out = obs.clone()
    # 0:3 base angular velocity (roll, pitch, yaw rates): flip roll/yaw.
    out[:, 0] = -obs[:, 0]
    out[:, 1] = obs[:, 1]
    out[:, 2] = -obs[:, 2]
    # 3:6 projected gravity: flip lateral component.
    out[:, 3] = obs[:, 3]
    out[:, 4] = -obs[:, 4]
    out[:, 5] = obs[:, 5]
    # 6:18 joint positions: [l4, neck, head_pitch, head_yaw, head_roll, r4].
    jp = obs[:, 6:18]
    l4 = jp[:, 0:4]
    head = jp[:, 4:8]
    r4 = jp[:, 8:12]
    nl4 = torch.stack([-r4[:, 0], -r4[:, 1], r4[:, 2], r4[:, 3]], dim=1)
    nhead = torch.stack([head[:, 0], head[:, 1], -head[:, 2], -head[:, 3]], dim=1)
    nr4 = torch.stack([-l4[:, 0], -l4[:, 1], l4[:, 2], l4[:, 3]], dim=1)
    out[:, 6:18] = torch.cat([nl4, nhead, nr4], dim=1)
    # 18:32 joint velocities: [l4, l_ankle, neck, head_pitch, head_yaw, head_roll, r4, r_ankle].
    jv = obs[:, 18:32]
    l4 = jv[:, 0:4]
    la = jv[:, 4]
    head = jv[:, 5:9]
    r4 = jv[:, 9:13]
    ra = jv[:, 13]
    nl4 = torch.stack([-r4[:, 0], -r4[:, 1], r4[:, 2], r4[:, 3]], dim=1)
    nhead = torch.stack([head[:, 0], head[:, 1], -head[:, 2], -head[:, 3]], dim=1)
    nr4 = torch.stack([-l4[:, 0], -l4[:, 1], l4[:, 2], l4[:, 3]], dim=1)
    out[:, 18:32] = torch.cat([nl4, ra[:, None], nhead, nr4, la[:, None]], dim=1)
    # 32:46 last_action(14): [l4, head0(4), r4, l_ankle, r_ankle].
    ac = obs[:, 32:46]
    l4 = ac[:, 0:4]
    head = ac[:, 4:8]
    r4 = ac[:, 8:12]
    la = ac[:, 12]
    ra = ac[:, 13]
    nl4 = torch.stack([-r4[:, 0], -r4[:, 1], r4[:, 2], r4[:, 3]], dim=1)
    nhead = torch.stack([head[:, 0], head[:, 1], -head[:, 2], -head[:, 3]], dim=1)
    nr4 = torch.stack([-l4[:, 0], -l4[:, 1], l4[:, 2], l4[:, 3]], dim=1)
    out[:, 32:46] = torch.cat([nl4, nhead, nr4, ra[:, None], la[:, None]], dim=1)
    # 46:49 twist command [vx, vy, wz].
    out[:, 46] = obs[:, 46]
    out[:, 47] = -obs[:, 47]
    out[:, 48] = -obs[:, 48]
    # 49:53 head pose command (zero in side-step; mirror yaw/roll signs).
    out[:, 49] = obs[:, 49]
    out[:, 50] = obs[:, 50]
    out[:, 51] = -obs[:, 51]
    out[:, 52] = -obs[:, 52]
    # 53:59 body pose clock [0,0,0,0,sin,cos]: half-period shift swaps swing legs.
    out[:, 53:57] = obs[:, 53:57]
    out[:, 57] = -obs[:, 57]
    out[:, 58] = -obs[:, 58]
    if obs.shape[1] >= 62:
        # critic extra base_lin_vel [vx, vy, vz] in body frame.
        out[:, 59] = obs[:, 59]
        out[:, 60] = -obs[:, 60]
        out[:, 61] = obs[:, 61]
    if obs.shape[1] > 59 and obs.shape[1] != 62:
        out[:, 59:] = obs[:, 59:]
    return out


def mirror_side_step_action(action: torch.Tensor) -> torch.Tensor:
    """Mirror a batch of 10-D side-step actions."""
    if action.ndim != 2 or action.shape[1] != 10:
        raise ValueError(f"expected (B, 10) actions, got {tuple(action.shape)}")
    l4 = action[:, 0:4]
    r4 = action[:, 4:8]
    ankle = action[:, 8:10]
    nl4 = torch.stack([-r4[:, 0], -r4[:, 1], r4[:, 2], r4[:, 3]], dim=1)
    nr4 = torch.stack([-l4[:, 0], -l4[:, 1], l4[:, 2], l4[:, 3]], dim=1)
    nankle = torch.stack([ankle[:, 1], ankle[:, 0]], dim=1)
    return torch.cat([nl4, nr4, nankle], dim=1)


def _mirror_obs_container(obs: Any) -> Any:
    if torch.is_tensor(obs):
        return mirror_side_step_obs(obs)
    try:
        from tensordict import TensorDict
    except ImportError:  # pragma: no cover
        raise TypeError(f"unsupported observation container {type(obs)!r}") from None
    if isinstance(obs, TensorDict):
        mirrored = TensorDict(
            {key: _mirror_obs_container(value) for key, value in obs.items()},
            batch_size=obs.batch_size,
            device=obs.device,
        )
        return mirrored
    raise TypeError(f"unsupported observation container {type(obs)!r}")


def side_step_symmetry_augmentation(obs: Any = None, actions: torch.Tensor | None = None, env: Any = None) -> tuple[Any, torch.Tensor | None]:
    """RSL-RL symmetry callback: return [original, mirrored] along batch dim."""
    del env
    obs_out = None
    actions_out = None
    if obs is not None:
        mirrored_obs = _mirror_obs_container(obs)
        if torch.is_tensor(obs):
            obs_out = torch.cat([obs, mirrored_obs], dim=0)
        else:
            import torch as _torch

            obs_out = _torch.cat([obs, mirrored_obs], dim=0)
    if actions is not None:
        actions_out = torch.cat([actions, mirror_side_step_action(actions)], dim=0)
    return obs_out, actions_out

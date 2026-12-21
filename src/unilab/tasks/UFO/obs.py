"""UFO pi_plus observation, history, and privileged-state helpers.

Layouts follow the upstream HumanoidVerse/G1Env observation contract scaled to
pi_plus (22 joints, 25 bodies):

- ``state`` (50): ``[dof_pos_rel(22), dof_vel(22), projected_gravity(3),
  base_ang_vel(3)]`` where ``base_ang_vel`` is scaled by 1.0 and
  ``dof_pos_rel = q - (default_q + default_offset)``.
- ``last_action`` (22): raw normalized action in ``[-5, 5]`` (``actions`` in
  the upstream env; the policy itself outputs in ``[-1, 1]``).
- ``history_actor`` (4 * 72 = 288): the previous 4 raw actor-obs frames grouped
  by alphabetically sorted key (``actions, base_ang_vel, dof_pos, dof_vel,
  projected_gravity``), each key's 4 history frames flattened newest first.
- ``privileged_state`` (15 * num_bodies - 2 = 373 for pi_plus): root height,
  heading-local body positions (root excluded), tan/norm rotation encoding,
  heading-local body linear/angular velocities for all 25 bodies.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from unilab.tasks.supermimic.contracts.geometry import matmul, matvec, yaw_mat

from .robot import NUM_JOINTS

HISTORY_LENGTH = 4
STATE_DIM = 2 * NUM_JOINTS + 6
LAST_ACTION_DIM = NUM_JOINTS
BASE_ANG_VEL_OBS_SCALE = 1.0

# Alphabetical order used by upstream ``_get_obs_history_actor`` (sorted(keys)).
HISTORY_KEY_NAMES = (
    "actions",
    "base_ang_vel",
    "dof_pos",
    "dof_vel",
    "projected_gravity",
)
HISTORY_KEY_DIMS = (NUM_JOINTS, 3, NUM_JOINTS, NUM_JOINTS, 3)
FRAME_DIM = sum(HISTORY_KEY_DIMS)
HISTORY_ACTOR_DIM = HISTORY_LENGTH * FRAME_DIM

# Uniform noise half-widths on the state components (upstream noise_scales):
# base_ang_vel 0.2 (scaled by BASE_ANG_VEL_OBS_SCALE, now 1.0), gravity
# 0.05, dof_pos 0.01, dof_vel 0.5.
_STATE_NOISE = torch.cat(
    (
        torch.full((NUM_JOINTS,), 0.01),
        torch.full((NUM_JOINTS,), 0.5),
        torch.full((3,), 0.05),
        torch.full((3,), 0.2 * BASE_ANG_VEL_OBS_SCALE),
    )
)


def privileged_dim(num_bodies: int) -> int:
    """Width of ``privileged_state`` for ``num_bodies`` (root height included)."""
    return 1 + 3 * (num_bodies - 1) + 6 * num_bodies + 3 * num_bodies + 3 * num_bodies


def state_components(
    root_p: torch.Tensor,
    root_R: torch.Tensor,
    root_v: torch.Tensor,
    root_w: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    default_q: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return the raw (un-noised) actor state components for a batch."""
    del root_v
    rotation_t = root_R.transpose(-1, -2)
    projected_gravity = -root_R[..., 2, :]
    base_ang_vel = matvec(rotation_t, root_w) * BASE_ANG_VEL_OBS_SCALE
    return {
        "base_ang_vel": base_ang_vel,
        "dof_pos": joint_pos - default_q,
        "dof_vel": joint_vel,
        "projected_gravity": projected_gravity,
    }


def state_vector(components: dict[str, torch.Tensor]) -> torch.Tensor:
    """Assemble the 50-D G1Env-style state vector."""
    return torch.cat(
        (
            components["dof_pos"],
            components["dof_vel"],
            components["projected_gravity"],
            components["base_ang_vel"],
        ),
        -1,
    )


def state_components_from_vector(
    state: torch.Tensor, actions: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Split a 50-D state vector plus normalized action into history keys."""
    n = NUM_JOINTS
    return {
        "actions": actions,
        "base_ang_vel": state[..., 2 * n + 3 : 2 * n + 6],
        "dof_pos": state[..., :n],
        "dof_vel": state[..., n : 2 * n],
        "projected_gravity": state[..., 2 * n : 2 * n + 3],
    }


def frame_vector(
    actions: torch.Tensor,
    components: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Flatten one history frame in the sorted-key layout (width 72)."""
    return torch.cat(
        (
            actions,
            components["base_ang_vel"],
            components["dof_pos"],
            components["dof_vel"],
            components["projected_gravity"],
        ),
        -1,
    )


def state_frame_vector(state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Build the 72-D history frame from a state vector and normalized action."""
    n = NUM_JOINTS
    dof_pos = state[..., :n]
    dof_vel = state[..., n : 2 * n]
    gravity = state[..., 2 * n : 2 * n + 3]
    ang_vel = state[..., 2 * n + 3 : 2 * n + 6]
    return torch.cat((actions, ang_vel, dof_pos, dof_vel, gravity), -1)


def history_actor_from_frames(history_frames: torch.Tensor) -> torch.Tensor:
    """Flatten ``(..., H, FRAME_DIM)`` newest-first frames into the actor history.

    The upstream HistoryHandler stores history per key newest-first and
    ``_get_obs_history_actor`` concatenates keys in alphabetical order, each
    key's ``H * dim`` block flattened. That is reproduced here from the full
    frame buffers.
    """
    if (
        history_frames.ndim < 2
        or history_frames.shape[-1] != FRAME_DIM
        or history_frames.shape[-2] <= 0
    ):
        raise ValueError(
            f"history_frames must have trailing shape (H, {FRAME_DIM}), "
            f"got {tuple(history_frames.shape)}"
        )
    pieces = []
    start = 0
    for dim in HISTORY_KEY_DIMS:
        pieces.append(
            history_frames[..., :, start : start + dim].reshape(*history_frames.shape[:-2], -1)
        )
        start += dim
    return torch.cat(pieces, -1)


def privileged_from_bodies(
    root_p: torch.Tensor,
    root_R: torch.Tensor,
    body_p: torch.Tensor,
    body_R: torch.Tensor,
    body_v: torch.Tensor,
    body_w: torch.Tensor,
) -> torch.Tensor:
    """Compute the upstream ``max_local_self`` privileged critic state.

    ``root_p``/``root_R`` are the floating-base root body (body 0);
    ``body_*`` include every body of the skeleton in kinematic tree order.
    Uses the heading-yaw frame (upstream ``local_root_obs=True``).
    """
    heading_inv = yaw_mat(root_R).transpose(-1, -2)
    heading_inv_body = heading_inv.unsqueeze(-3)
    root_height = root_p[..., 2:3]
    local_body_p = matvec(heading_inv_body, body_p - root_p.unsqueeze(-2))
    local_body_p = local_body_p.reshape(*local_body_p.shape[:-2], -1)[..., 3:]
    local_body_R = matmul(heading_inv_body, body_R)
    tan_norm = torch.cat((local_body_R[..., :, 0], local_body_R[..., :, 2]), -1)
    local_body_R_obs = tan_norm.reshape(*tan_norm.shape[:-2], -1)
    local_body_v = matvec(heading_inv_body, body_v).reshape(*body_v.shape[:-2], -1)
    local_body_w = matvec(heading_inv_body, body_w).reshape(*body_w.shape[:-2], -1)
    return torch.cat((root_height, local_body_p, local_body_R_obs, local_body_v, local_body_w), -1)


def add_state_noise(state: torch.Tensor) -> torch.Tensor:
    """Apply upstream uniform observation noise to the 50-D state vector."""
    noise = _STATE_NOISE.to(device=state.device, dtype=state.dtype)
    return state + (2 * torch.rand_like(state) - 1) * noise


class HistoryBuffer:
    """Newest-first rolling history of raw history frames for vectorized envs."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        history_length: int = HISTORY_LENGTH,
    ):
        self.history_length = history_length
        self.frames = torch.zeros(
            (num_envs, history_length, FRAME_DIM), dtype=torch.float32, device=device
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.frames.zero_()
        else:
            self.frames[env_ids] = 0.0

    def current(self) -> torch.Tensor:
        return history_actor_from_frames(self.frames)

    def push(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.frames[:, 1:] = self.frames[:, :-1].clone()
            self.frames[:, 0] = frame
            return
        if env_ids.numel() == 0:
            return
        selected = frame[env_ids] if frame.shape[0] == self.frames.shape[0] else frame
        shifted = self.frames[env_ids, :-1].clone()
        self.frames[env_ids, 1:] = shifted
        self.frames[env_ids, 0] = selected

    def to(self, device: torch.device | str) -> "HistoryBuffer":
        self.frames = self.frames.to(device)
        return self


def build_history_from_sequence(
    frames: torch.Tensor,
    clip_starts: Sequence[int],
    clip_lengths: Sequence[int],
    history_length: int = HISTORY_LENGTH,
) -> torch.Tensor:
    """Build per-frame history blocks from per-clip frame sequences.

    ``frames`` is ``(num_frames, FRAME_DIM)`` concatenated per clip. At frame
    ``t`` of a clip the history is the previous ``history_length`` frames
    newest-first (zero-padded at the clip start), matching the online loop
    where the current frame is appended after the observation is assembled.
    """
    output = torch.zeros(
        (frames.shape[0], history_length, frames.shape[1]),
        dtype=frames.dtype,
        device=frames.device,
    )
    cursor = 0
    for start, length in zip(clip_starts, clip_lengths, strict=True):
        clip = frames[start : start + length]
        for lag in range(history_length):
            shift = lag + 1
            if shift >= length:
                break
            output[start + shift : start + length, lag] = clip[: length - shift]
        cursor += length
    if cursor != frames.shape[0]:
        raise ValueError("clip starts/lengths do not cover the frame sequence")
    return history_actor_from_frames(output)


__all__ = [
    "BASE_ANG_VEL_OBS_SCALE",
    "FRAME_DIM",
    "HISTORY_ACTOR_DIM",
    "HISTORY_KEY_DIMS",
    "HISTORY_KEY_NAMES",
    "HISTORY_LENGTH",
    "HistoryBuffer",
    "LAST_ACTION_DIM",
    "STATE_DIM",
    "_STATE_NOISE",
    "add_state_noise",
    "build_history_from_sequence",
    "frame_vector",
    "history_actor_from_frames",
    "privileged_dim",
    "privileged_from_bodies",
    "state_components",
    "state_components_from_vector",
    "state_frame_vector",
    "state_vector",
]

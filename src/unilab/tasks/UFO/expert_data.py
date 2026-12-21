"""Expert motion dataset (UFO pkl-equivalent) built from pi_plus clips.

The upstream trainer loads ``lafan_29dof*.pkl`` expert trajectories built from
global body poses. Here the same role is served directly by the 117-clip
pi_plus reference-motion library: every clip is converted once into the
per-frame observation dictionary used by the FB-CPR-Aux agent
(``state``, ``privileged_state``, ``last_action``, ``history_actor``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from unilab.tasks.supermimic.kinematics import PiPlusKinematics
from unilab.tasks.supermimic.motion import MotionLib

from .obs import (
    FRAME_DIM,
    HISTORY_ACTOR_DIM,
    HISTORY_LENGTH,
    LAST_ACTION_DIM,
    STATE_DIM,
    build_history_from_sequence,
    frame_vector,
    history_actor_from_frames,
    privileged_dim,
    privileged_from_bodies,
    state_components,
    state_vector,
)
from .robot import NUM_JOINTS


@dataclass
class ExpertDataset:
    """Per-frame expert observations concatenated over all clips."""

    state: torch.Tensor
    privileged_state: torch.Tensor
    last_action: torch.Tensor
    history_actor: torch.Tensor
    clip_start: torch.Tensor
    clip_lengths: torch.Tensor
    clip_id: torch.Tensor
    names: tuple[str, ...]

    @property
    def num_frames(self) -> int:
        return int(self.state.shape[0])

    @property
    def num_clips(self) -> int:
        return len(self.names)

    @property
    def obs_dims(self) -> dict[str, int]:
        return {
            "state": int(self.state.shape[1]),
            "privileged_state": int(self.privileged_state.shape[1]),
            "last_action": int(self.last_action.shape[1]),
            "history_actor": int(self.history_actor.shape[1]),
        }

    def obs_at(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Gather observation tensors at flat frame indices."""
        return {
            "state": self.state[frames],
            "privileged_state": self.privileged_state[frames],
            "last_action": self.last_action[frames],
            "history_actor": self.history_actor[frames],
        }

    def _valid_clip_mask(self, seq_length: int) -> torch.Tensor:
        return self.clip_lengths > seq_length

    def sample(
        self, batch_size: int, seq_length: int
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Sample ``batch_size // seq_length`` contiguous expert sequences.

        Each sequence contains ``seq_length`` consecutive frames from one clip
        and its ``next`` observations (shifted by one frame, staying inside the
        clip). The returned batch is flattened in sequence-major order so the
        agent's ``encode_expert`` can reshape it to
        ``(batch_size // seq_length, seq_length, ...)``.
        """
        if batch_size < seq_length:
            raise ValueError(f"batch_size {batch_size} must be >= seq_length {seq_length}")
        if batch_size % seq_length != 0:
            raise ValueError(
                f"batch_size {batch_size} must be divisible by seq_length {seq_length}"
            )
        valid = self._valid_clip_mask(seq_length)
        if not bool(valid.any()):
            raise ValueError(f"No expert clip is longer than seq_length={seq_length}")
        valid_indices = valid.nonzero(as_tuple=False).flatten()
        num_slices = batch_size // seq_length
        choices = valid_indices[torch.randint(0, valid_indices.numel(), (num_slices,))]
        lengths = self.clip_lengths[choices]
        starts = self.clip_start[choices]
        offsets = (torch.rand(num_slices) * (lengths - seq_length).float()).long()
        offsets = offsets.clamp(max=(lengths - seq_length).clamp(min=0))
        frame_starts = starts + offsets
        frames = frame_starts[:, None] + torch.arange(seq_length, dtype=torch.long)[None, :]
        next_frames = frames + 1
        flat_frames = frames.reshape(-1)
        flat_next = next_frames.reshape(-1)
        observation = self.obs_at(flat_frames)
        next_observation = self.obs_at(flat_next)
        return {
            "observation": observation,
            "next": {"observation": next_observation},
            "motion_id": self.clip_id[flat_frames],
        }

    def sample_future(self, batch_size: int, horizon: int) -> dict[str, dict[str, torch.Tensor]]:
        """Sample base observations and near/far future observations for LOGO.

        Frames are clamped at each clip's endpoint (I-BFM's intact-window
        convention for frames near the trajectory end).  Returns normalized-
        free observation dicts under keys ``base``, ``local`` (t+1) and
        ``goal`` (t+horizon).
        """
        if batch_size <= 0 or horizon <= 0:
            raise ValueError("sample_future requires positive batch_size and horizon")
        frames = torch.randint(0, self.num_frames, (batch_size,))
        clips = self.clip_id[frames]
        ends = self.clip_start[clips] + self.clip_lengths[clips] - 1
        local_frames = torch.minimum(frames + 1, ends)
        goal_frames = torch.minimum(frames + horizon, ends)
        return {
            "base": self.obs_at(frames),
            "local": self.obs_at(local_frames),
            "goal": self.obs_at(goal_frames),
        }

    def sample_windows(self, length: int, num_slices: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``num_slices`` contiguous frame windows of ``length`` frames.

        Windows longer than the chosen clip are clamped to the clip's last
        frame (used for long expert-rollout tracking prompts). Returns
        ``(frames, clip_ids)`` with shapes ``(num_slices, length)`` and
        ``(num_slices,)``.
        """
        if length <= 0 or num_slices <= 0:
            raise ValueError("sample_windows requires positive length and num_slices")
        choices = torch.randint(0, self.num_clips, (num_slices,))
        clip_starts = self.clip_start[choices]
        clip_ends = clip_starts + self.clip_lengths[choices] - 1
        max_offset = (self.clip_lengths[choices] - length).clamp(min=0)
        offsets = (torch.rand(num_slices) * (max_offset + 1).float()).long()
        offsets = torch.minimum(offsets, max_offset)
        frames = clip_starts[:, None] + offsets[:, None] + torch.arange(length)[None, :]
        frames = torch.minimum(frames, clip_ends[:, None])
        return frames, choices

    def to(self, device: torch.device | str) -> "ExpertDataset":
        target = torch.device(device)
        return ExpertDataset(
            state=self.state.to(target),
            privileged_state=self.privileged_state.to(target),
            last_action=self.last_action.to(target),
            history_actor=self.history_actor.to(target),
            clip_start=self.clip_start.to(target),
            clip_lengths=self.clip_lengths.to(target),
            clip_id=self.clip_id.to(target),
            names=self.names,
        )


def build_expert_dataset(
    motion: MotionLib,
    kin: PiPlusKinematics,
    default_q: torch.Tensor,
    history_length: int = HISTORY_LENGTH,
    chunk_size: int = 16384,
) -> ExpertDataset:
    """Build the expert dataset from a loaded pi_plus :class:`MotionLib`.

    Runs on CPU (expert tensors are later gathered and moved to the learner
    device per batch). ``default_q`` is the home-keyframe joint vector in
    natural joint order.
    """
    device = torch.device("cpu")
    default = default_q.detach().to(device=device, dtype=torch.float32).reshape(1, NUM_JOINTS)
    root_p = motion.root_p.to(device)
    root_R = motion.root_R.to(device)
    root_v = motion.root_v.to(device)
    root_w = motion.root_w.to(device)
    q = motion.q.to(device)
    qd = motion.qd.to(device)
    num_frames = root_p.shape[0]

    components = state_components(
        root_p, root_R, root_v, root_w, q, qd, default.expand(num_frames, -1)
    )
    state = state_vector(components)

    priv_dim = privileged_dim(kin.num_bodies)
    privileged = torch.zeros((num_frames, priv_dim), dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, num_frames, chunk_size):
            end = min(start + chunk_size, num_frames)
            body_p, body_R, body_v, body_w = kin.forward(
                root_p[start:end],
                root_R[start:end],
                root_v[start:end],
                root_w[start:end],
                q[start:end],
                qd[start:end],
                all_bodies=True,
            )
            privileged[start:end] = privileged_from_bodies(
                root_p[start:end], root_R[start:end], body_p, body_R, body_v, body_w
            )

    clip_starts = motion.clip_start.detach().to(device=device, dtype=torch.long).tolist()
    clip_lengths = motion.clip_len.detach().to(device=device, dtype=torch.long).tolist()
    clip_starts_t = torch.tensor(clip_starts, dtype=torch.long, device=device)
    clip_lengths_t = torch.tensor(clip_lengths, dtype=torch.long, device=device)
    clip_id = torch.repeat_interleave(
        torch.arange(len(clip_starts), dtype=torch.long, device=device), clip_lengths_t
    )

    zeros_action = torch.zeros((num_frames, NUM_JOINTS), dtype=torch.float32, device=device)
    frames = frame_vector(zeros_action, components)
    history = build_history_from_sequence(
        frames,
        clip_starts,
        clip_lengths,
        history_length=history_length,
    )
    history_actor = history_actor_from_frames(history) if history.ndim == 3 else history
    if history_actor.shape[-1] != HISTORY_LENGTH * FRAME_DIM and history_length == HISTORY_LENGTH:
        raise RuntimeError("unexpected history width")

    # Reduce peak memory: free temporary body/FK tensors when this function returns.
    del components, frames, history
    return ExpertDataset(
        state=state,
        privileged_state=privileged,
        last_action=zeros_action,
        history_actor=history_actor,
        clip_start=clip_starts_t,
        clip_lengths=clip_lengths_t,
        clip_id=clip_id,
        names=tuple(motion.names),
    )


__all__ = ["ExpertDataset", "build_expert_dataset"]

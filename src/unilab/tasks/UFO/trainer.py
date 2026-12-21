"""Online trainer for the pi_plus UFO (FB-CPR-Aux) port.

The loop mirrors ``humanoidverse.train``:

1. every iteration steps all vectorized worlds once and appends the
   transition (observation, policy action, latent prompt ``z``, auxiliary
   rewards, next observation) to the replay buffer;
2. the first ``num_seed_steps`` use uniform random actions;
3. latent prompts follow the upstream mixture: every ``update_z_every_step``
   env steps resample from the ``z`` buffer (or the uniform sphere), and a
   ``rollout_expert_trajectories_percentage`` subset of worlds tracks encoded
   expert trajectories for ``rollout_expert_trajectories_length`` steps;
4. once past the seed period, every ``update_agent_every`` env steps run
   ``num_agent_updates`` FB-CPR-Aux gradient updates;
5. checkpoints and a CSV training log are written under ``log_dir``.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .algorithms import build_agent
from .buffers import OnlineReplayBuffer
from .config import FBCTrainConfig, FBModelConfig, RunConfig, UFOConfig
from .expert_data import ExpertDataset, build_expert_dataset
from .obs import HistoryBuffer, state_frame_vector

CHECKPOINT_ALGORITHM = "ufo"


def _plain(value: Any) -> Any:
    """Convert nested dataclass/tuple values into weights-only-safe containers."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return str(value)


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


class UFOLearner:
    """Owns the env interaction loop, replay/expert buffers, and selected UFO agent."""

    def __init__(
        self,
        env: Any,
        config: UFOConfig,
        log_dir: str | Path,
        *,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ):
        self.env = env
        self.config = config
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if device is None:
            device = env.device
        self.device = torch.device(device)
        self.env_device = torch.device(env.device)
        try:
            self.command = env.command_manager.get_term("motion")
        except KeyError as exc:
            raise KeyError("UFO environment requires a 'motion' command term") from exc
        from .manager_terms import UFOCommand

        if not isinstance(self.command, UFOCommand):
            raise TypeError(
                f"UFO command term must be UFOCommand, got {type(self.command).__name__}"
            )
        self.model_cfg: FBModelConfig = config.model_config()
        self.train_cfg: FBCTrainConfig = config.train_config()
        if self.train_cfg.batch_size % self.model_cfg.seq_length != 0:
            raise ValueError(
                f"batch_size {self.train_cfg.batch_size} must be divisible by "
                f"seq_length {self.model_cfg.seq_length}"
            )
        self.obs_dims = dict(self.command.obs_dims)
        self.action_dim = int(self.command.default_q.shape[-1])
        self.algorithm = config.algorithm
        self.agent = build_agent(
            self.algorithm,
            self.obs_dims,
            self.action_dim,
            self.model_cfg,
            self.train_cfg,
            device=self.device,
            seed=config.seed if seed is None else seed,
        )
        # Expert dataset always lives on CPU; update batches are gathered then
        # moved to the learner device.
        self.expert: ExpertDataset = build_expert_dataset(
            self.command.motion.to("cpu"),
            self.command.kin.to("cpu"),
            self.command.default_q[0].detach().to("cpu"),
        )
        buffer_device = torch.device(getattr(config, "buffer_device", "cpu"))
        self.replay = OnlineReplayBuffer(
            capacity=config.buffer_size,
            obs_dims=self.obs_dims,
            action_dim=self.action_dim,
            z_dim=self.model_cfg.z_dim,
            aux_reward_names=tuple(self.command.aux_reward_names),
            device=buffer_device,
        )
        self.history = HistoryBuffer(env.num_envs, self.env_device, self.model_cfg.history_length)
        self.env_steps = 0
        self.iteration = 0
        self.total_updates = 0
        self._last_update_env_step = 0
        self.obs: dict[str, torch.Tensor] | None = None
        self.z_context: torch.Tensor | None = None
        self.env_idx_with_expert_rollout: torch.Tensor | None = None
        self.tracking_z: torch.Tensor | None = None
        self._closed = False
        self._init_rollout_state()

    # -------------------------------------------------------------- env obs
    def _obs_map_state(self, obs_map: Mapping[str, Any]) -> torch.Tensor:
        tensor = obs_map.get("obs")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("UFO env observation map must contain tensor 'obs'")
        return tensor

    def _compose_obs(
        self,
        state_vec: torch.Tensor,
        history_actor: torch.Tensor,
        privileged: torch.Tensor | None = None,
        last_action: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if privileged is None:
            privileged = self.command.privileged_obs()
        if last_action is None:
            last_action = self.command.a_prev
        return {
            "state": state_vec.detach().clone(),
            "privileged_state": privileged.detach().clone(),
            "last_action": last_action.detach().clone(),
            "history_actor": history_actor.detach().clone(),
        }

    def _init_rollout_state(self) -> None:
        state = self.env.init_state()
        state_vec = self._obs_map_state(state.obs).detach().clone()
        self.history.reset()
        self.obs = self._compose_obs(state_vec, self.history.current())
        # Append frame 0 for the next observation's history window.
        frame0 = state_frame_vector(state_vec, self.command.a_prev.clone())
        self.history.push(frame0)

    # ------------------------------------------------------------- z prompts
    def _sample_expert_tracking_z(self, num_envs: int) -> torch.Tensor:
        length = self.train_cfg.rollout_expert_trajectories_length
        frames, clip_ids = self.expert.sample_windows(length, num_envs)
        clip_ends = self.expert.clip_start[clip_ids] + self.expert.clip_lengths[clip_ids] - 1
        next_frames = torch.minimum(frames + 1, clip_ends[:, None])
        flat_obs = self.expert.obs_at(next_frames.reshape(-1))
        b = self.agent.encode_obs(flat_obs).view(num_envs, length, self.model_cfg.z_dim)
        seq = self.model_cfg.seq_length
        z = b.clone()
        for step in range(length):
            end = min(step + seq, length)
            z[:, step] = b[:, step:end].mean(dim=1)
        return self.agent.model.project_z(z)

    def _update_rollout_context(self) -> None:
        cfg = self.train_cfg
        n = self.env.num_envs
        step = self.env_steps
        if self.z_context is None or step % cfg.update_z_every_step == 0:
            if cfg.use_mix_rollout and not self.agent.z_buffer.empty():
                z = self.agent.z_buffer.sample(n, device=self.device)
            else:
                z = self.agent.model.sample_z(n, self.device)
        else:
            z = self.z_context
        if cfg.rollout_expert_trajectories and cfg.rollout_expert_trajectories_percentage > 0:
            length = cfg.rollout_expert_trajectories_length
            mod_step = step % length
            if self.env_idx_with_expert_rollout is None or mod_step == 0:
                n_elem = int(cfg.rollout_expert_trajectories_percentage * n)
                n_elem = max(0, min(n_elem, n))
                if n_elem == 0:
                    self.env_idx_with_expert_rollout = None
                    self.tracking_z = None
                else:
                    self.env_idx_with_expert_rollout = torch.randperm(n, device=self.device)[
                        :n_elem
                    ]
                    self.tracking_z = self._sample_expert_tracking_z(n_elem)
            if self.env_idx_with_expert_rollout is not None and self.tracking_z is not None:
                idx = self.env_idx_with_expert_rollout
                mod_time = torch.full(
                    (idx.numel(),), mod_step, dtype=torch.long, device=self.device
                )
                z[idx] = self.tracking_z[torch.arange(idx.numel(), device=self.device), mod_time]
        self.z_context = z.to(self.device, dtype=torch.float32)

    # ------------------------------------------------------------ collection
    def _select_action(self) -> torch.Tensor:
        assert self.obs is not None
        if self.env_steps < self.config.num_seed_steps:
            return (
                2.0 * torch.rand((self.env.num_envs, self.action_dim), device=self.env_device) - 1.0
            )
        assert self.z_context is not None
        obs = {key: value.to(self.device) for key, value in self.obs.items()}
        action = self.agent.act(obs, self.z_context, mean=False)
        return action.to(self.env_device, dtype=torch.float32)

    def _step_and_record(self) -> None:
        assert self.obs is not None
        assert self.z_context is not None
        obs_t = {key: value.detach().clone() for key, value in self.obs.items()}
        z_t = self.z_context.detach().clone()
        action = self._select_action()
        next_state = self.env.step(action)
        next_state_vec = self._obs_map_state(next_state.obs).detach().clone()
        privileged_next = self.command.privileged_obs().detach().clone()
        last_action_next = self.command.a_prev.detach().clone()
        hist_next = self.history.current().detach().clone()
        next_obs = {
            "state": next_state_vec,
            "privileged_state": privileged_next,
            "last_action": last_action_next,
            "history_actor": hist_next,
        }
        aux = self.command.aux_rewards()
        terminated = next_state.terminated.detach().clone()
        truncated = next_state.truncated.detach().clone()
        reward = next_state.reward.detach().clone()
        transition = {
            "observation": obs_t,
            "action": action.detach().clone(),
            "z": z_t,
            "next": {"observation": next_obs},
            "terminated": terminated,
            "truncated": truncated,
            "aux_rewards": {name: value.detach().clone() for name, value in aux.items()},
            "reward": reward,
        }
        self.replay.add(transition)

        # Push the post-step frame for every world, then replace the finished
        # rows with a fresh reset episode.
        frame_next = state_frame_vector(next_state_vec, last_action_next)
        self.history.push(frame_next)
        done = terminated | truncated
        if bool(done.any()):
            done_ids = done.nonzero(as_tuple=False).flatten()
            reset_obs_map, _ = self.env.reset(done_ids)
            reset_state_vec = self._obs_map_state(reset_obs_map).detach().clone()
            if reset_state_vec.shape[0] == self.env.num_envs:
                reset_state_selected = reset_state_vec[done_ids]
            else:
                reset_state_selected = reset_state_vec
            self.history.reset(done_ids)
            reset_privileged = self.command.privileged_obs().detach().clone()
            reset_last_action = self.command.a_prev.detach().clone()
            reset_hist_full = self.history.current().detach().clone()
            reset_frame0 = state_frame_vector(reset_state_selected, reset_last_action[done_ids])
            self.history.push(reset_frame0, done_ids)
            next_obs = {
                "state": torch.where(done[:, None], reset_state_selected, next_obs["state"]),
                "privileged_state": torch.where(
                    done[:, None], reset_privileged[done_ids], next_obs["privileged_state"]
                ),
                "last_action": torch.where(
                    done[:, None], reset_last_action[done_ids], next_obs["last_action"]
                ),
                "history_actor": torch.where(
                    done[:, None], reset_hist_full[done_ids], next_obs["history_actor"]
                ),
            }
        self.obs = {key: value.detach().clone() for key, value in next_obs.items()}

    # --------------------------------------------------------------- updates
    def _maybe_update(self) -> dict[str, torch.Tensor] | None:
        cfg = self.config
        if self.env_steps <= cfg.num_seed_steps:
            return None
        if self.env_steps - self._last_update_env_step < cfg.update_agent_every:
            return None
        if len(self.replay) < self.train_cfg.batch_size:
            return None
        self._last_update_env_step = self.env_steps
        totals: dict[str, torch.Tensor] = {}
        for _ in range(cfg.num_agent_updates):
            metrics = self.agent.update(
                {"train": self.replay, "expert": self.expert}, self.env_steps
            )
            self.total_updates += 1
            for key, value in metrics.items():
                if isinstance(value, torch.Tensor):
                    totals[key] = totals.get(key, 0.0) + value.detach()
                else:
                    totals[key] = totals.get(key, 0.0) + float(value)
        return {key: value / cfg.num_agent_updates for key, value in totals.items()}

    # ----------------------------------------------------------- checkpoints
    def _checkpoint_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "algorithm": CHECKPOINT_ALGORITHM,
            "design": self.algorithm,
            "iteration": self.iteration,
            "env_steps": self.env_steps,
            "total_updates": self.total_updates,
            "obs_dims": dict(self.obs_dims),
            "action_dim": self.action_dim,
            "model_cfg": _plain(asdict(self.model_cfg)),
            "train_cfg": _plain(asdict(self.train_cfg)),
            "config": _plain(self.config.to_dict()),
            "agent": self.agent.state_dict(),
        }
        if self.config.save_buffer:
            payload["replay"] = self.replay.state_dict()
        return payload

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(), path)
        return path

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("algorithm") != CHECKPOINT_ALGORITHM:
            raise ValueError(f"{path}: not a UFO checkpoint")
        self.agent.load_state_dict(payload["agent"])
        if payload.get("replay") is not None:
            self.replay.load_state_dict(payload["replay"])
        self.env_steps = int(payload.get("env_steps", 0))
        self.iteration = int(payload.get("iteration", 0))
        self.total_updates = int(payload.get("total_updates", 0))
        self._last_update_env_step = self.env_steps
        return payload

    # ------------------------------------------------------------ main loop
    def train(
        self,
        *,
        run: RunConfig,
        resume: str | Path | None = None,
    ) -> dict[str, Any]:
        if run.iterations <= 0:
            raise ValueError("run.iterations must be positive")
        if resume is not None:
            self.load_checkpoint(resume)
        log_path = self.log_dir / "train_log.csv"
        columns = [
            "iteration",
            "env_steps",
            "total_updates",
            "fb_loss",
            "disc_loss",
            "critic_loss",
            "aux_critic_loss",
            "actor_loss",
            "Q_fb",
            "Q_discriminator",
            "Q_aux",
        ]
        file_exists = log_path.is_file() and log_path.stat().st_size > 0
        last_metrics: dict[str, torch.Tensor] = {}
        start_iteration = self.iteration
        end_iteration = start_iteration + run.iterations
        with log_path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            for iteration_index in range(start_iteration, end_iteration):
                self._update_rollout_context()
                self._step_and_record()
                self.env_steps += self.env.num_envs
                self.iteration += 1
                metrics = self._maybe_update()
                if metrics is not None:
                    last_metrics = metrics
                completed_iterations = self.iteration - start_iteration
                if completed_iterations % max(run.log_every, 1) == 0:
                    row: dict[str, Any] = {
                        "iteration": self.iteration,
                        "env_steps": self.env_steps,
                        "total_updates": self.total_updates,
                    }
                    for key in columns[3:]:
                        if key in last_metrics:
                            value = last_metrics[key]
                            row[key] = float(
                                value.item() if isinstance(value, torch.Tensor) else value
                            )
                    writer.writerow(row)
                    stream.flush()
                if run.checkpoint_every > 0 and completed_iterations % run.checkpoint_every == 0:
                    self.save_checkpoint(self.log_dir / f"ckpt_{self.iteration:06d}.pt")
            final_path = self.save_checkpoint(self.log_dir / "last.pt")
        summary: dict[str, Any] = {
            "completed": True,
            "iterations": self.iteration,
            "env_steps": self.env_steps,
            "total_updates": self.total_updates,
            "last_checkpoint": str(final_path),
            "log_path": str(log_path),
        }
        for key, value in last_metrics.items():
            summary[key] = float(value.item() if isinstance(value, torch.Tensor) else value)
        (self.log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def close(self) -> None:
        self._closed = True


def load_ufo_agent(
    checkpoint_path: str | Path, *, device: str | torch.device = "cpu"
) -> tuple[Any, dict[str, Any]]:
    """Rebuild the selected UFO-family agent from a saved checkpoint."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("algorithm") != CHECKPOINT_ALGORITHM:
        raise ValueError(f"{checkpoint_path}: not a UFO checkpoint")
    config = UFOConfig(**payload["config"])
    agent = build_agent(
        payload.get("design", config.algorithm),
        payload["obs_dims"],
        int(payload["action_dim"]),
        config.model_config(),
        config.train_config(),
        device=device,
    )
    agent.load_state_dict(payload["agent"])
    return agent, payload


__all__ = ["UFOLearner", "CHECKPOINT_ALGORITHM", "load_ufo_agent"]

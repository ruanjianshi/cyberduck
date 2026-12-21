"""Prompt encoding and evaluation helpers for the pi_plus UFO port."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .obs import HistoryBuffer, state_frame_vector
from .trainer import load_ufo_agent

__all__ = [
    "encode_clip_tracking_z",
    "evaluate_goal",
    "evaluate_reward",
    "evaluate_tracking",
    "goal_prompt_z",
    "load_checkpoint_summary",
    "main",
    "reward_prompt_z",
]


def _clip_frames(expert: Any, clip: str | int) -> tuple[int, int, str]:
    if isinstance(clip, int):
        index = clip
    else:
        if clip not in expert.names:
            raise KeyError(f"Unknown pi_plus motion clip {clip!r}")
        index = expert.names.index(clip)
    start = int(expert.clip_start[index].item())
    length = int(expert.clip_lengths[index].item())
    return start, length, expert.names[index]


@torch.no_grad()
def encode_clip_tracking_z(agent: Any, expert: Any, clip: str | int) -> torch.Tensor:
    """Encode one reference clip as per-frame tracking prompts ``z_t``."""
    start, length, _ = _clip_frames(expert, clip)
    frames = torch.arange(start, start + length, dtype=torch.long)
    obs = expert.obs_at(frames)
    return agent.tracking_z(obs, seq_length=agent.model_cfg.seq_length)


@torch.no_grad()
def goal_prompt_z(
    agent: Any, expert: Any, goal_obs: dict[str, torch.Tensor] | None = None
) -> torch.Tensor:
    """Compute a goal prompt ``z = project(B(s_goal))``."""
    if goal_obs is None:
        raise ValueError("goal_prompt_z requires a goal observation dictionary")
    return agent.goal_z(goal_obs)


@torch.no_grad()
def reward_prompt_z(
    agent: Any,
    next_obs: dict[str, torch.Tensor],
    reward: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute a reward prompt ``z = project(sum_i r_i B(s'_i))``."""
    return agent.reward_z(next_obs, reward, weight)


@torch.no_grad()
def evaluate_tracking(
    env: Any,
    agent: Any,
    expert: Any,
    *,
    clip: str | int = 0,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Deterministic tracking-prompt rollout on an evaluation environment.

    Resets all worlds to the first frame of ``clip`` and rolls out the mean
    policy for the clip duration with the precomputed tracking prompt
    ``z_t``. Returns scalar diagnostics used by CLI evaluation and tests.
    """
    command = env.command_manager.get_term("motion")
    start, length, name = _clip_frames(expert, clip)
    z_seq = encode_clip_tracking_z(agent, expert, clip)
    steps = length if max_steps is None else min(length, max_steps)
    device = torch.device(env.device)
    frames = torch.full((env.num_envs,), start, dtype=torch.int64, device=device)
    command.request_frames(frames)
    obs_map, _ = env.reset()
    state_vec = obs_map["obs"].detach().clone()
    history = HistoryBuffer(env.num_envs, device, agent.model_cfg.history_length)
    history.reset()
    obs = {
        "state": state_vec,
        "privileged_state": command.privileged_obs().detach().clone(),
        "last_action": command.a_prev.detach().clone(),
        "history_actor": history.current().detach().clone(),
    }
    history.push(state_frame_vector(state_vec, command.a_prev.clone()))
    total_reward = 0.0
    action_abs = 0.0
    for step in range(steps):
        z = z_seq[min(step, z_seq.shape[0] - 1)].unsqueeze(0).expand(env.num_envs, -1)
        obs_device = {key: value.to(agent.device) for key, value in obs.items()}
        action = agent.act(obs_device, z.to(agent.device), mean=True).to(
            device=device, dtype=torch.float32
        )
        action_abs += float(action.abs().mean().detach().cpu())
        next_state = env.step(action)
        total_reward += float(next_state.reward.mean().detach().cpu())
        state_next = next_state.obs["obs"].detach().clone()
        last_next = command.a_prev.detach().clone()
        next_obs = {
            "state": state_next,
            "privileged_state": command.privileged_obs().detach().clone(),
            "last_action": last_next,
            "history_actor": history.current().detach().clone(),
        }
        history.push(state_frame_vector(state_next, last_next))
        done = next_state.terminated | next_state.truncated
        if bool(done.all()):
            obs = next_obs
            break
        if bool(done.any()):
            next_obs = {
                key: torch.where(done[:, None], next_obs[key], next_obs[key]) for key in next_obs
            }
        obs = next_obs
    return {
        "clip": name,
        "steps": steps,
        "z_shape": list(z_seq.shape),
        "mean_reward": total_reward / max(steps, 1),
        "mean_abs_action": action_abs / max(steps, 1),
    }


@torch.no_grad()
def _rollout_constant_z(
    env: Any,
    agent: Any,
    z: torch.Tensor,
    *,
    start_frame: int,
    steps: int,
) -> dict[str, Any]:
    """Roll out the mean policy from ``start_frame`` with a fixed prompt ``z``."""
    command = env.command_manager.get_term("motion")
    device = torch.device(env.device)
    if z.ndim == 1:
        z = z.unsqueeze(0)
    z = z.expand(env.num_envs, -1)
    command.request_frames(
        torch.full((env.num_envs,), int(start_frame), dtype=torch.int64, device=device)
    )
    obs_map, _ = env.reset()
    state_vec = obs_map["obs"].detach().clone()
    history = HistoryBuffer(env.num_envs, device, agent.model_cfg.history_length)
    history.reset()
    obs = {
        "state": state_vec,
        "privileged_state": command.privileged_obs().detach().clone(),
        "last_action": command.a_prev.detach().clone(),
        "history_actor": history.current().detach().clone(),
    }
    history.push(state_frame_vector(state_vec, command.a_prev.clone()))
    total_reward = 0.0
    action_abs = 0.0
    root_height = 0.0
    steps_run = 0
    for _ in range(steps):
        obs_device = {key: value.to(agent.device) for key, value in obs.items()}
        action = agent.act(obs_device, z.to(agent.device), mean=True).to(
            device=device, dtype=torch.float32
        )
        action_abs += float(action.abs().mean().detach().cpu())
        next_state = env.step(action)
        steps_run += 1
        total_reward += float(next_state.reward.mean().detach().cpu())
        root_height += float(command.state()[0][:, 2].mean().detach().cpu())
        state_next = next_state.obs["obs"].detach().clone()
        last_next = command.a_prev.detach().clone()
        next_obs = {
            "state": state_next,
            "privileged_state": command.privileged_obs().detach().clone(),
            "last_action": last_next,
            "history_actor": history.current().detach().clone(),
        }
        history.push(state_frame_vector(state_next, last_next))
        obs = next_obs
        done = next_state.terminated | next_state.truncated
        if bool(done.all()):
            break
    return {
        "steps": steps_run,
        "mean_reward": total_reward / max(steps_run, 1),
        "mean_abs_action": action_abs / max(steps_run, 1),
        "mean_root_height": root_height / max(steps_run, 1),
    }


@torch.no_grad()
def evaluate_goal(
    env: Any,
    agent: Any,
    expert: Any,
    *,
    clip: str | int = 0,
    goal_frame: int | None = None,
    start_frame: int | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Goal-prompt evaluation: ``z = project(B(s_goal))``, rollout from a start frame."""
    start, length, name = _clip_frames(expert, clip)
    goal = start + length - 1 if goal_frame is None else int(goal_frame)
    goal_obs = expert.obs_at(torch.tensor([goal], dtype=torch.long))
    z = agent.goal_z(goal_obs)
    steps = length if max_steps is None else min(length, max_steps)
    result = _rollout_constant_z(
        env, agent, z, start_frame=start if start_frame is None else int(start_frame), steps=steps
    )
    result.update({"clip": name, "goal_frame": goal, "z_shape": list(z.shape)})
    return result


@torch.no_grad()
def evaluate_reward(
    env: Any,
    agent: Any,
    expert: Any,
    *,
    obs_frames: torch.Tensor,
    rewards: torch.Tensor,
    weight: torch.Tensor | None = None,
    clip: str | int = 0,
    start_frame: int | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Reward-prompt evaluation: ``z = project(sum r_i B(s_i))``, rollout with fixed ``z``."""
    frames = torch.as_tensor(obs_frames, dtype=torch.long)
    obs = expert.obs_at(frames)
    z = agent.reward_z(obs, torch.as_tensor(rewards, dtype=torch.float32), weight)
    start, length, name = _clip_frames(expert, clip)
    steps = length if max_steps is None else min(length, max_steps)
    result = _rollout_constant_z(
        env, agent, z, start_frame=start if start_frame is None else int(start_frame), steps=steps
    )
    result.update({"clip": name, "z_shape": list(z.shape)})
    return result


def load_checkpoint_summary(checkpoint_path: str | Path, device: str = "cpu") -> dict[str, Any]:
    agent, payload = load_ufo_agent(checkpoint_path, device=device)
    return {
        "algorithm": payload.get("algorithm"),
        "iteration": payload.get("iteration"),
        "env_steps": payload.get("env_steps"),
        "z_dim": agent.model_cfg.z_dim,
        "obs_dims": payload.get("obs_dims"),
        "action_dim": payload.get("action_dim"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect / evaluate a pi_plus UFO checkpoint")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--backend", default="mujoco")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--policy_device", default=None)
    parser.add_argument("--clip", default=None)
    args = parser.parse_args(argv)
    del args.backend, args.policy_device
    summary = load_checkpoint_summary(args.ckpt, device=args.device)
    if args.clip is not None:
        summary["clip"] = args.clip
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

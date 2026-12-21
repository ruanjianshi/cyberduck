"""I-BFM design: FB-CPR-Aux with LOGO (Local-Goal Objective Geometry).

Port of RoboParty I-BFM's interaction variant of BFM-Zero to the UFO package.
The core is FB-CPR-Aux; I-BFM adds a *hindsight* actor objective:

- sample a clip/window of future observations;
- encode the near future (t+1) and far future (t+H) with the backward map ``B``
  into a local prompt ``z_local`` and a goal prompt ``z_goal`` (the "LOGO"
  operator extracting both an immediate local objective and a farther task
  objective from the same trajectory);
- evaluate the unmodified native BFM actor objective under both prompts and
  blend them into the baseline actor loss with a small residual coefficient
  (I-BFM Scheme 4 defaults: local 4/7, goal 3/7, residual 0.02).

For the pi_plus flat task future observations come from the expert motion
library; an interaction task with object/contact observations can inject its
own ``future_sampler`` in the replay-buffer mapping and extend the observation
keys in its task/environment.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .fb_cpr_aux import FBcprAuxAgent

__all__ = [
    "IBFMAgent",
    "combine_baseline_and_native_actor_losses",
    "combine_native_actor_losses",
    "select_hindsight_prompt_embeddings",
]


def combine_native_actor_losses(
    local_loss: torch.Tensor,
    goal_loss: torch.Tensor,
    local_coef: float,
    goal_coef: float,
) -> torch.Tensor:
    """Normalize and combine I-BFM local/goal native actor losses."""
    weight_sum = local_coef + goal_coef
    if weight_sum <= 0:
        raise ValueError("I-BFM LOGO requires local_coef + goal_coef > 0")
    return (local_coef * local_loss + goal_coef * goal_loss) / weight_sum


def combine_baseline_and_native_actor_losses(
    base_loss: torch.Tensor,
    native_loss: torch.Tensor,
    residual_coef: float,
) -> torch.Tensor:
    """Add the LOGO native objective as a residual on the baseline BFM loss."""
    return base_loss + residual_coef * native_loss


def select_hindsight_prompt_embeddings(
    future_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(goal_b, local_b)`` as the far-future and near-future endpoints.

    ``future_b`` has shape ``(horizon, batch, z_dim)`` ordered from offset 1
    to horizon, matching I-BFM's ``_select_hindsight_prompt_embeddings``
    (``future_b[-1]`` -> goal, ``future_b[0]`` -> local).
    """
    if future_b.ndim != 3 or future_b.shape[0] < 2:
        raise ValueError(
            f"future_b must have shape (horizon>=2, batch, z_dim), got {tuple(future_b.shape)}"
        )
    return future_b[-1], future_b[0]


class IBFMAgent(FBcprAuxAgent):
    """FB-CPR-Aux + I-BFM LOGO actor objective (Scheme 4 residual weighting)."""

    algorithm_name = "ibfm"
    supports_reward_inference = True

    def _prepare_logo_batch(
        self,
        replay_buffer,
        train_obs_n,
        train_next_obs_n,
        batch_size: int,
    ):
        del train_obs_n, train_next_obs_n
        cfg = self.train_cfg
        if not cfg.logo_enabled:
            return None
        sampler = replay_buffer.get("future_sampler") if hasattr(replay_buffer, "get") else None
        if sampler is not None:
            raw = sampler(batch_size, cfg.logo_horizon)
        else:
            raw = replay_buffer["expert"].sample_future(batch_size, cfg.logo_horizon)
        if not isinstance(raw, dict) or not {"base", "local", "goal"} <= set(raw):
            raise ValueError(
                "I-BFM future sampler must return obs dicts under keys 'base', 'local', 'goal'"
            )
        # Normalize with the current evaluation-mode running statistics (the
        # online replay batch has already updated those statistics).
        return {
            "obs": self._normalize_eval(raw["base"]),
            "local": self._normalize_eval(raw["local"]),
            "goal": self._normalize_eval(raw["goal"]),
        }

    def _native_actor_objective(self, norm_obs, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Evaluate the unmodified BFM actor objective for one prompt ``z``."""
        cfg = self.train_cfg
        dist = self.model.actor_dist(norm_obs, z)
        sampled_action = dist.sample(clip=cfg.stddev_clip)
        qs_disc = self.model.critic_q(norm_obs, z, sampled_action)
        _, _, q_disc = self.get_targets_uncertainty(qs_disc, cfg.actor_pessimism_penalty)
        qs_aux = self.model.aux_critic_q(norm_obs, z, sampled_action)
        _, _, q_aux = self.get_targets_uncertainty(qs_aux, cfg.actor_pessimism_penalty)
        fs = self.model.forward(norm_obs, z, sampled_action)
        qs_fb = (fs * z).sum(dim=-1)
        _, _, q_fb = self.get_targets_uncertainty(qs_fb, cfg.actor_pessimism_penalty)
        weight = q_fb.abs().mean().detach() if cfg.scale_reg else 1.0
        loss = (
            -q_disc.mean() * cfg.reg_coeff * weight
            - q_aux.mean() * cfg.reg_coeff_aux * weight
            - q_fb.mean()
        )
        return {
            "loss": loss,
            "mean_action": dist.mean,
            "Q_discriminator": q_disc,
            "Q_aux": q_aux,
            "Q_fb": q_fb,
        }

    def update_actor(
        self,
        obs,
        action,
        z: torch.Tensor,
        clip_grad_norm: float | None,
        logo_batch=None,
    ) -> dict[str, torch.Tensor]:
        del action
        cfg = self.train_cfg
        base = self._native_actor_objective(obs, z)
        actor_loss = base["loss"]
        metrics = {
            "Q_discriminator": base["Q_discriminator"].detach().mean(),
            "Q_aux": base["Q_aux"].detach().mean(),
            "Q_fb": base["Q_fb"].detach().mean(),
        }
        if cfg.logo_enabled and logo_batch is not None:
            with torch.no_grad():
                local_b = self.model.backward(logo_batch["local"])
                goal_b = self.model.backward(logo_batch["goal"])
                q_local = self.model.project_z(local_b)
                q_goal = self.model.project_z(goal_b)
            local_obj = self._native_actor_objective(logo_batch["obs"], q_local)
            goal_obj = self._native_actor_objective(logo_batch["obs"], q_goal)
            pair = combine_native_actor_losses(
                local_obj["loss"], goal_obj["loss"], cfg.logo_local_coef, cfg.logo_goal_coef
            )
            actor_loss = combine_baseline_and_native_actor_losses(
                base["loss"], pair, cfg.logo_residual_coef
            )
            metrics.update(
                {
                    "intact_local_loss": local_obj["loss"].detach(),
                    "intact_goal_loss": goal_obj["loss"].detach(),
                    "intact_pair_loss": pair.detach(),
                    "intact_prompt_cosine": F.cosine_similarity(q_local, q_goal, dim=-1)
                    .mean()
                    .detach(),
                    "intact_action_mse": F.mse_loss(
                        local_obj["mean_action"], goal_obj["mean_action"]
                    ).detach(),
                }
            )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), clip_grad_norm)
        self.actor_optimizer.step()
        metrics["actor_loss"] = actor_loss.detach()
        return metrics

"""TeCH (Temporal Distance Modeling via Contrastive Representation Learning).

Port of the UFO ``--agent tech`` algorithm to the pi_plus task:

- a goal encoder ``phi(s)`` maps privileged/state observations into a latent
  space whose distances encode temporal reachability;
- a temporal-embedding pretraining phase (softplus temporal-distance objective
  plus a dual Lagrange multiplier on local consistency) runs before RL;
- the policy is goal-conditioned: ``z`` is sampled from goal/expert/uniform
  mixture and the reward is the latent temporal progress
  ``||z_goal - z_cur|| - ||z_goal - z_next||`` plus discriminator reward;
- tracking/goal inference use the goal encoder; reward inference is not
  supported (same limitation as UFO's TeCH baseline).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

import torch
import torch.nn.functional as F
 
from ..buffers import ZBuffer
from ..config import FBModelConfig, TeCHTrainConfig
from ..networks import (
    EMA,
    Actor,
    BackwardMap,
    Discriminator,
    ForwardMap,
    ObsNormalizer,
    get_targets_uncertainty,
    soft_update_params,
    weight_init,
)

ACTOR_KEYS = ("state", "last_action", "history_actor")
CRITIC_KEYS = ("state", "privileged_state", "last_action", "history_actor")
BWD_KEYS = ("state", "privileged_state")


def _move_obs(obs: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device=device, dtype=torch.float32) for key, value in obs.items()}


def _flatten(obs: Mapping[str, torch.Tensor], keys: tuple[str, ...]) -> torch.Tensor:
    return torch.cat([obs[key] for key in keys], dim=-1)


def _roll_obs(obs: Mapping[str, torch.Tensor], shifts: int = 1, dim: int = 0):
    return {key: torch.roll(value, shifts=shifts, dims=dim) for key, value in obs.items()}


class TeCHModel(torch.nn.Module):
    """Goal encoder, actor, critics and discriminator of UFO TeCH."""

    def __init__(self, obs_dims: Mapping[str, int], action_dim: int, cfg: FBModelConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dims = dict(obs_dims)
        self.action_dim = action_dim
        missing = [key for key in CRITIC_KEYS if key not in self.obs_dims]
        if missing:
            raise ValueError(f"TeCHModel missing observation keys {missing}")
        actor_in = sum(self.obs_dims[key] for key in ACTOR_KEYS)
        critic_in = sum(self.obs_dims[key] for key in CRITIC_KEYS)
        bwd_in = sum(self.obs_dims[key] for key in BWD_KEYS)
        self.actor_in_dim = actor_in
        self.critic_in_dim = critic_in
        self.bwd_in_dim = bwd_in

        self.goal_encoder = BackwardMap(bwd_in, cfg.z_dim, cfg.b)
        self.actor = Actor(actor_in, cfg.z_dim, action_dim, cfg.actor)
        self.critic = ForwardMap(critic_in, cfg.z_dim, action_dim, cfg.critic, output_dim=1)
        self.aux_critic = ForwardMap(critic_in, cfg.z_dim, action_dim, cfg.aux_critic, output_dim=1)
        self.discriminator = Discriminator(bwd_in, cfg.z_dim, cfg.discriminator)
        self.obs_normalizer = ObsNormalizer(self.obs_dims, momentum=cfg.obs_norm_momentum)
        self.target_critic: Any = None
        self.target_aux_critic: Any = None

    def prepare_targets(self) -> None:
        self.target_critic = copy.deepcopy(self.critic)
        self.target_aux_critic = copy.deepcopy(self.aux_critic)
        self.target_critic.requires_grad_(False)
        self.target_aux_critic.requires_grad_(False)

    def project_z(self, z: torch.Tensor) -> torch.Tensor:
        if self.cfg.z_geometry == "poincare_ball":
            radius = float(self.cfg.poincare_radius)
            eps = float(self.cfg.poincare_eps)
            norm = torch.linalg.norm(z, dim=-1, keepdim=True).clamp_min(eps)
            return radius * torch.tanh(norm / radius) * (z / norm)
        if self.cfg.norm_z:
            return math.sqrt(z.shape[-1]) * F.normalize(z, dim=-1)
        return z

    def sample_z(self, size: int, device: torch.device | str) -> torch.Tensor:
        z = torch.randn((size, self.cfg.z_dim), dtype=torch.float32, device=device)
        return self.project_z(z)

    def normalize_obs(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.obs_normalizer(dict(obs))

    def backward(self, norm_obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.goal_encoder(_flatten(norm_obs, BWD_KEYS))

    def goal_embedding(self, norm_obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.project_z(self.backward(norm_obs))

    def actor_dist(self, norm_obs: Mapping[str, torch.Tensor], z: torch.Tensor):
        return self.actor(_flatten(norm_obs, ACTOR_KEYS), z, self.cfg.actor_std)

    def critic_q(
        self, norm_obs: Mapping[str, torch.Tensor], z: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        return self.critic(_flatten(norm_obs, CRITIC_KEYS), z, action)

    def aux_critic_q(
        self, norm_obs: Mapping[str, torch.Tensor], z: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        return self.aux_critic(_flatten(norm_obs, CRITIC_KEYS), z, action)

    def discriminator_logits(
        self, norm_obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        return self.discriminator.compute_logits(_flatten(norm_obs, BWD_KEYS), z)

    def discriminator_reward(
        self, norm_obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        return self.discriminator.compute_reward(_flatten(norm_obs, BWD_KEYS), z)


class TeCHAgent:
    """TeCH learner compatible with the UFO pi_plus trainer/checkpoint contract."""

    algorithm_name = "tech"
    supports_reward_inference = False

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        action_dim: int,
        model_cfg: FBModelConfig,
        train_cfg: TeCHTrainConfig,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ):
        if seed is not None:
            torch.manual_seed(seed)
        if not isinstance(train_cfg, TeCHTrainConfig):
            raise TypeError("TeCHAgent requires TeCHTrainConfig")
        self.device = torch.device(device)
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.action_dim = action_dim
        self.obs_dims = dict(obs_dims)
        self.model = TeCHModel(obs_dims, action_dim, model_cfg).to(self.device)
        self.model.apply(weight_init)
        self.model.prepare_targets()
        assert self.model.target_critic is not None
        assert self.model.target_aux_critic is not None
        self.model.target_critic.to(self.device)
        self.model.target_aux_critic.to(self.device)
        self.aux_reward_normalizer = EMA(
            tau=model_cfg.aux_reward_ema_tau, translate=False, scale=True
        ).to(self.device)

        self.goal_encoder_optimizer = torch.optim.Adam(
            self.model.goal_encoder.parameters(),
            lr=train_cfg.lr_goal_encoder,
            weight_decay=train_cfg.weight_decay,
        )
        self.actor_optimizer = torch.optim.Adam(
            self.model.actor.parameters(),
            lr=train_cfg.lr_actor,
            weight_decay=train_cfg.weight_decay,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.model.critic.parameters(),
            lr=train_cfg.lr_critic,
            weight_decay=train_cfg.weight_decay,
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.model.discriminator.parameters(),
            lr=train_cfg.lr_discriminator,
            weight_decay=train_cfg.weight_decay_discriminator,
        )
        self.aux_critic_optimizer = torch.optim.Adam(
            self.model.aux_critic.parameters(),
            lr=train_cfg.lr_aux_critic,
            weight_decay=train_cfg.weight_decay,
        )
        self.dual_lam_log_param = torch.nn.Parameter(
            torch.tensor(math.log(train_cfg.dual_lam_init), dtype=torch.float32, device=self.device)
        )
        self.dual_lam_optimizer = torch.optim.Adam(
            [self.dual_lam_log_param], lr=train_cfg.lr_dual_lam
        )
        self.z_buffer = ZBuffer(train_cfg.z_buffer_size, model_cfg.z_dim, self.device)
        self.model.train(True)
        self.model.obs_normalizer.eval()

    @property
    def z_dim(self) -> int:
        return self.model_cfg.z_dim

    def optimizer_dict(self) -> dict[str, Any]:
        return {
            "goal_encoder_optimizer": self.goal_encoder_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
            "aux_critic_optimizer": self.aux_critic_optimizer.state_dict(),
            "dual_lam_optimizer": self.dual_lam_optimizer.state_dict(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm_name,
            "model": self.model.state_dict(),
            "optimizers": self.optimizer_dict(),
            "aux_reward_normalizer": self.aux_reward_normalizer.state_dict(),
            "dual_lam_log_param": self.dual_lam_log_param.detach().clone(),
            "model_cfg": asdict(self.model_cfg),
            "train_cfg": asdict(self.train_cfg),
            "obs_dims": dict(self.obs_dims),
            "action_dim": self.action_dim,
        }

    def load_state_dict(self, state: Mapping[str, Any], strict_optimizers: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=True)
        if "aux_reward_normalizer" in state:
            self.aux_reward_normalizer.load_state_dict(state["aux_reward_normalizer"])
        if "dual_lam_log_param" in state:
            with torch.no_grad():
                self.dual_lam_log_param.copy_(state["dual_lam_log_param"].to(self.device))
        if "optimizers" in state:
            try:
                for name, optimizer in (
                    ("goal_encoder_optimizer", self.goal_encoder_optimizer),
                    ("actor_optimizer", self.actor_optimizer),
                    ("critic_optimizer", self.critic_optimizer),
                    ("discriminator_optimizer", self.discriminator_optimizer),
                    ("aux_critic_optimizer", self.aux_critic_optimizer),
                    ("dual_lam_optimizer", self.dual_lam_optimizer),
                ):
                    optimizer.load_state_dict(state["optimizers"][name])
            except (KeyError, ValueError):
                if strict_optimizers:
                    raise
        self.model.train(True)
        self.model.obs_normalizer.eval()

    def _normalize_eval(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        obs = _move_obs(obs, self.device)
        self.model.obs_normalizer.eval()
        with torch.no_grad():
            return self.model.normalize_obs(obs)

    def get_targets_uncertainty(self, preds: torch.Tensor, pessimism_penalty: float):
        return get_targets_uncertainty(preds, pessimism_penalty)

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def act(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor, *, mean: bool = False
    ) -> torch.Tensor:
        norm_obs = self._normalize_eval(obs)
        z = z.to(self.device, dtype=torch.float32)
        dist = self.model.actor_dist(norm_obs, z)
        return (dist.mean if mean else dist.sample()).float()

    @torch.no_grad()
    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        norm_obs = self._normalize_eval(obs)
        return self.model.backward(norm_obs)

    @torch.no_grad()
    def goal_z(self, goal_obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.model.project_z(self.encode_obs(goal_obs))

    @torch.no_grad()
    def tracking_z(
        self, obs: Mapping[str, torch.Tensor], seq_length: int | None = None
    ) -> torch.Tensor:
        del seq_length
        return self.model.project_z(self.encode_obs(obs))

    def reward_z(
        self,
        next_obs: Mapping[str, torch.Tensor],
        reward: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del next_obs, reward, weight
        raise NotImplementedError(
            "TeCH supports tracking and goal inference only; reward inference requires FB"
        )

    # ---------------------------------------------------------------- updates
    @torch.no_grad()
    def sample_mixed_z(
        self,
        train_goal_raw: Mapping[str, torch.Tensor],
        expert_encodings: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.train_cfg
        batch = cfg.batch_size
        z = self.model.sample_z(batch, self.device)
        p_goal = cfg.train_goal_ratio
        p_expert = cfg.expert_asm_ratio
        probs = torch.tensor(
            [p_goal, p_expert, 1.0 - p_goal - p_expert],
            dtype=torch.float32,
            device=self.device,
        )
        mix_idxs = torch.multinomial(probs, num_samples=batch, replacement=True).reshape(-1, 1)
        goal_obs = _roll_obs(train_goal_raw, shifts=1, dim=0)
        goals = self.model.goal_embedding(self._normalize_eval(goal_obs))
        z = torch.where(mix_idxs == 0, goals, z)
        if p_expert > 0:
            expert_roll = torch.roll(expert_encodings, shifts=1, dims=0)
            z = torch.where(mix_idxs == 1, expert_roll, z)
        return z

    @torch.no_grad()
    def encode_expert(
        self, next_obs_raw: Mapping[str, torch.Tensor], batch_size: int | None = None
    ) -> torch.Tensor:
        cfg = self.train_cfg
        seq_length = self.model_cfg.seq_length
        batch = cfg.batch_size if batch_size is None else batch_size
        if batch < seq_length or batch % seq_length != 0:
            raise ValueError(
                f"batch_size {batch} must be a positive multiple of seq_length {seq_length}"
            )
        norm_obs = self._normalize_eval(next_obs_raw)
        b_expert = self.model.backward(norm_obs)
        grouped = b_expert.view(batch // seq_length, seq_length, b_expert.shape[-1])
        z_expert = self.model.project_z(grouped.mean(dim=1))
        return torch.repeat_interleave(z_expert, seq_length, dim=0)

    def gradient_penalty_wgan(
        self,
        real_obs: Mapping[str, torch.Tensor],
        real_z: torch.Tensor,
        fake_obs: Mapping[str, torch.Tensor],
        fake_z: torch.Tensor,
    ) -> torch.Tensor:
        batch = real_z.shape[0]
        alpha = torch.rand(batch, 1, device=real_z.device)
        interpolated: dict[str, torch.Tensor] = {}
        inputs: list[torch.Tensor] = []
        for key in BWD_KEYS:
            value = alpha * real_obs[key] + (1.0 - alpha) * fake_obs[key]
            value = value.detach().requires_grad_(True)
            interpolated[key] = value
            inputs.append(value)
        interpolated_z = (alpha * real_z + (1.0 - alpha) * fake_z).detach().requires_grad_(True)
        logits = self.model.discriminator.compute_logits(
            _flatten(interpolated, BWD_KEYS), interpolated_z
        )
        gradients = torch.autograd.grad(
            outputs=logits,
            inputs=inputs + [interpolated_z],
            grad_outputs=torch.ones_like(logits),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True,
        )
        grads = [gradient for gradient in gradients if gradient is not None]
        cat_grads = torch.cat(grads, dim=1)
        return ((cat_grads.norm(2, dim=1) - 1.0) ** 2).mean()

    def update_discriminator(
        self,
        expert_obs: Mapping[str, torch.Tensor],
        expert_z: torch.Tensor,
        train_obs: Mapping[str, torch.Tensor],
        train_z: torch.Tensor,
        grad_penalty: float | None,
    ) -> dict[str, torch.Tensor]:
        expert_logits = self.model.discriminator_logits(expert_obs, expert_z)
        unlabeled_logits = self.model.discriminator_logits(train_obs, train_z)
        expert_loss = -F.logsigmoid(expert_logits)
        unlabeled_loss = F.softplus(unlabeled_logits)
        loss = (expert_loss + unlabeled_loss).mean()
        wgan_gp = None
        if grad_penalty is not None:
            wgan_gp = self.gradient_penalty_wgan(expert_obs, expert_z, train_obs, train_z)
            loss = loss + grad_penalty * wgan_gp
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.discriminator_optimizer.step()
        metrics = {
            "disc_loss": loss.detach(),
            "disc_expert_loss": expert_loss.detach().mean(),
            "disc_train_loss": unlabeled_loss.detach().mean(),
        }
        if wgan_gp is not None:
            metrics["disc_wgan_gp_loss"] = wgan_gp.detach()
        return metrics

    def update_tech_te(
        self,
        train_obs_raw: Mapping[str, torch.Tensor],
        train_next_obs_raw: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        t = self.train_cfg
        train_goals_raw = _roll_obs(train_next_obs_raw, shifts=1, dim=0)
        phi_x = self.model.goal_embedding(self._normalize_eval(train_obs_raw)).float()
        phi_y = self.model.goal_embedding(self._normalize_eval(train_next_obs_raw)).float()
        phi_g = self.model.goal_embedding(self._normalize_eval(train_goals_raw)).float()
        squared_dist = ((phi_x - phi_g) ** 2).sum(dim=-1)
        dist = torch.sqrt(torch.clamp(squared_dist, min=1e-6))
        cst_penalty = 1.0 - torch.square(phi_y - phi_x).mean(dim=1)
        cst_penalty = torch.clamp(cst_penalty, max=t.dual_slack)
        dual_lam = self.dual_lam_log_param.exp()
        soft_term = -F.softplus(t.tech_softplus_scale - dist, beta=t.tech_softplus_beta).mean()
        dual_term = (dual_lam.detach() * cst_penalty).mean()
        te_obj = soft_term + dual_term
        loss_te = -te_obj
        self.goal_encoder_optimizer.zero_grad(set_to_none=True)
        loss_te.backward()
        self.goal_encoder_optimizer.step()
        loss_dual = torch.zeros((), device=self.device)
        if t.dual_reg:
            loss_dual = self.dual_lam_log_param * cst_penalty.detach().mean()
            self.dual_lam_optimizer.zero_grad(set_to_none=True)
            loss_dual.backward()
            self.dual_lam_optimizer.step()
        return {
            "tech_te_loss": loss_te.detach(),
            "tech_te_obj_mean": te_obj.detach(),
            "tech_dist_mean": dist.mean().detach(),
            "tech_cst_penalty_mean": cst_penalty.mean().detach(),
            "tech_dual_lam": dual_lam.detach(),
            "tech_dual_loss": loss_dual.detach(),
            "tech_soft_term": soft_term.detach(),
        }

    def _maybe_tech_pretrain_only(
        self, replay_buffer: Mapping[str, Any], step: int
    ) -> dict[str, torch.Tensor] | None:
        t = self.train_cfg
        if not t.use_tech_pretrain or step >= t.tech_pretrain_env_steps:
            return None
        train_buffer = replay_buffer["train"]
        if len(train_buffer) == 0:
            return {"tech_te_loss": torch.zeros((), device=self.device)}
        batch = train_buffer.sample(t.batch_size)
        train_obs_raw = _move_obs(batch["observation"], self.device)
        train_next_obs_raw = _move_obs(batch["next"]["observation"], self.device)
        self.model.obs_normalizer.train()
        self.model.obs_normalizer(train_obs_raw)
        self.model.obs_normalizer(train_next_obs_raw)
        self.model.obs_normalizer.eval()
        metrics = self.update_tech_te(train_obs_raw, train_next_obs_raw)
        metrics.update(
            {
                "disc_loss": torch.zeros((), device=self.device),
                "critic_loss": torch.zeros((), device=self.device),
                "aux_critic_loss": torch.zeros((), device=self.device),
                "actor_loss": torch.zeros((), device=self.device),
                "Q_fb": torch.zeros((), device=self.device),
                "Q_discriminator": torch.zeros((), device=self.device),
                "Q_aux": torch.zeros((), device=self.device),
            }
        )
        return metrics

    def update_critic(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        reward: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        target_dist: Any = None,
    ) -> dict[str, torch.Tensor]:
        num_parallel = self.model.critic.num_parallel
        with torch.no_grad():
            dist = target_dist if target_dist is not None else self.model.actor_dist(next_obs, z)
            next_action = dist.sample(clip=self.train_cfg.stddev_clip)
            next_qs = self.model.target_critic(_flatten(next_obs, CRITIC_KEYS), z, next_action)
            q_mean, q_unc, next_v = self.get_targets_uncertainty(
                next_qs, self.train_cfg.critic_pessimism_penalty
            )
            target_q = reward.reshape(-1, 1) + discount.reshape(-1, 1) * next_v
            expanded_targets = target_q.expand(num_parallel, -1, -1)
        qs = self.model.critic_q(obs, z, action)
        critic_loss = 0.5 * num_parallel * F.mse_loss(qs, expanded_targets)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        return {
            "critic_loss": critic_loss.detach(),
            "target_Q": target_q.detach().mean(),
            "Q1": qs.detach().mean(),
            "mean_next_Q": q_mean.detach().mean(),
            "unc_Q": q_unc.detach().mean(),
        }

    def update_aux_critic(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        aux_reward: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        target_dist: Any = None,
    ) -> dict[str, torch.Tensor]:
        num_parallel = self.model.aux_critic.num_parallel
        with torch.no_grad():
            dist = target_dist if target_dist is not None else self.model.actor_dist(next_obs, z)
            next_action = dist.sample(clip=self.train_cfg.stddev_clip)
            next_qs = self.model.target_aux_critic(_flatten(next_obs, CRITIC_KEYS), z, next_action)
            q_mean, q_unc, next_v = self.get_targets_uncertainty(
                next_qs, self.train_cfg.aux_critic_pessimism_penalty
            )
            target_q = aux_reward.reshape(-1, 1) + discount.reshape(-1, 1) * next_v
            expanded_targets = target_q.expand(num_parallel, -1, -1)
        qs = self.model.aux_critic_q(obs, z, action)
        aux_loss = 0.5 * num_parallel * F.mse_loss(qs, expanded_targets)
        self.aux_critic_optimizer.zero_grad(set_to_none=True)
        aux_loss.backward()
        self.aux_critic_optimizer.step()
        return {
            "aux_critic_loss": aux_loss.detach(),
            "target_auxQ": target_q.detach().mean(),
            "mean_aux_reward": aux_reward.detach().mean(),
        }

    def update_actor(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        clip_grad_norm: float | None,
    ) -> dict[str, torch.Tensor]:
        cfg = self.train_cfg
        dist = self.model.actor_dist(obs, z)
        action = dist.sample(clip=cfg.stddev_clip)
        qs = self.model.critic_q(obs, z, action)
        _, _, q = self.get_targets_uncertainty(qs, cfg.actor_pessimism_penalty)
        qs_aux = self.model.aux_critic_q(obs, z, action)
        _, _, q_aux = self.get_targets_uncertainty(qs_aux, cfg.actor_pessimism_penalty)
        disc_reward = self.model.discriminator_reward(obs, z)
        weight = q.abs().mean().detach() if cfg.scale_reg else 1.0
        disc_actor_weight = cfg.reg_coeff_disc * weight
        aux_actor_weight = cfg.reg_coeff_aux_tech * weight
        actor_loss = (
            -q.mean() - disc_actor_weight * disc_reward.mean() - aux_actor_weight * q_aux.mean()
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), clip_grad_norm)
        self.actor_optimizer.step()
        return {
            "actor_loss": actor_loss.detach(),
            "Q_discriminator": q.mean().detach(),
            "Q_aux": q_aux.mean().detach(),
            "Q_fb": q.mean().detach(),
            "disc_reward_actor": disc_reward.mean().detach(),
        }

    def update(self, replay_buffer: Mapping[str, Any], step: int) -> dict[str, torch.Tensor]:
        cfg = self.train_cfg
        pre = self._maybe_tech_pretrain_only(replay_buffer, step)
        if pre is not None:
            return pre
        batch_size = cfg.batch_size
        train_buffer = replay_buffer["train"]
        expert = replay_buffer["expert"]
        expert_batch = expert.sample(batch_size, self.model_cfg.seq_length)
        train_batch = train_buffer.sample(batch_size)
        train_obs_raw = _move_obs(train_batch["observation"], self.device)
        train_next_obs_raw = _move_obs(train_batch["next"]["observation"], self.device)
        train_action = train_batch["action"].to(self.device, dtype=torch.float32)
        discount = cfg.discount * (~train_batch["next"]["terminated"].to(self.device)).float()
        expert_obs_raw = _move_obs(expert_batch["observation"], self.device)
        expert_next_obs_raw = _move_obs(expert_batch["next"]["observation"], self.device)

        self.model.obs_normalizer.train()
        self.model.obs_normalizer(train_obs_raw)
        self.model.obs_normalizer(train_next_obs_raw)
        self.model.obs_normalizer(expert_obs_raw)
        self.model.obs_normalizer(expert_next_obs_raw)
        self.model.obs_normalizer.eval()
        with torch.no_grad():
            train_obs = self.model.normalize_obs(train_obs_raw)
            train_next_obs = self.model.normalize_obs(train_next_obs_raw)
            expert_obs = self.model.normalize_obs(expert_obs_raw)

        metrics: dict[str, torch.Tensor] = {}
        if cfg.tech_te_during_rl and step >= cfg.tech_pretrain_env_steps:
            metrics.update(self.update_tech_te(train_obs_raw, train_next_obs_raw))

        expert_z = self.encode_expert(expert_next_obs_raw, batch_size=batch_size)
        train_z = train_batch["z"].to(self.device, dtype=torch.float32)
        z_mixed = self.sample_mixed_z(train_next_obs_raw, expert_z).clone()
        self.z_buffer.add(z_mixed)
        if cfg.relabel_ratio is not None:
            mask = torch.rand((batch_size, 1), device=self.device) <= cfg.relabel_ratio
            train_z = torch.where(mask, z_mixed, train_z)

        disc_reward = self.model.discriminator_reward(train_obs, train_z)
        with torch.no_grad():
            cur_z = self.model.goal_embedding(train_obs).float()
            next_z = self.model.goal_embedding(train_next_obs).float()
            goal_z = train_z.float()
            tech_reward = torch.linalg.norm(goal_z - cur_z, dim=-1) - torch.linalg.norm(
                goal_z - next_z, dim=-1
            )
            tech_reward = tech_reward.unsqueeze(-1) * cfg.tech_reward_scale
        total_reward = tech_reward + cfg.disc_reward_coef * disc_reward

        grad_penalty = (
            cfg.grad_penalty_discriminator if cfg.grad_penalty_discriminator > 0 else None
        )
        metrics.update(
            self.update_discriminator(
                expert_obs=expert_obs,
                expert_z=expert_z,
                train_obs=train_obs,
                train_z=train_z,
                grad_penalty=grad_penalty,
            )
        )
        aux_batch = train_batch["aux_rewards"]
        aux_reward = torch.zeros((batch_size, 1), device=self.device, dtype=torch.float32)
        for name in cfg.aux_reward_names:
            if name in aux_batch:
                aux_reward = aux_reward + cfg.aux_reward_scaling.get(name, 0.0) * aux_batch[
                    name
                ].to(self.device, dtype=torch.float32)
        aux_reward = self.aux_reward_normalizer(aux_reward)
        clip_grad_norm = cfg.clip_grad_norm if cfg.clip_grad_norm > 0 else None
        with torch.no_grad():
            target_dist = self.model.actor_dist(train_next_obs, train_z)
        metrics.update(
            self.update_critic(
                obs=train_obs,
                action=train_action,
                discount=discount,
                reward=total_reward,
                next_obs=train_next_obs,
                z=train_z,
                target_dist=target_dist,
            )
        )
        metrics.update(
            self.update_aux_critic(
                obs=train_obs,
                action=train_action,
                discount=discount,
                aux_reward=aux_reward,
                next_obs=train_next_obs,
                z=train_z,
                target_dist=target_dist,
            )
        )
        metrics.update(self.update_actor(obs=train_obs, z=train_z, clip_grad_norm=clip_grad_norm))
        with torch.no_grad():
            assert self.model.target_critic is not None
            assert self.model.target_aux_critic is not None
            soft_update_params(
                list(self.model.critic.parameters()),
                list(self.model.target_critic.parameters()),
                cfg.critic_target_tau,
            )
            soft_update_params(
                list(self.model.aux_critic.parameters()),
                list(self.model.target_aux_critic.parameters()),
                cfg.critic_target_tau,
            )
        metrics["mean_disc_reward"] = disc_reward.mean().detach()
        metrics["mean_total_reward"] = total_reward.mean().detach()
        return metrics


__all__ = ["ACTOR_KEYS", "BWD_KEYS", "CRITIC_KEYS", "TeCHAgent", "TeCHModel"]

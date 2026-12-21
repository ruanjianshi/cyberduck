"""UFO FB-CPR-Aux agent (RoboParty UFO baseline on pi_plus).

The agent holds the five networks of the upstream BFM-Zero/FB-CPR-Aux recipe (backward
map ``B``, forward map ``F``, actor, discriminator, critic and auxiliary
critic), their target networks, the observation/aux-reward normalizers, and
the exact update equations of ``FBcprAuxAgent.update``:

1. encode expert trajectories with ``B`` and mix latent prompts ``z``
   (uniform sphere / encoded goals / encoded expert trajectories),
2. update the conditional discriminator (WGAN-GP) whose logit reward replaces
   the handcrafted task reward,
3. update ``F``/``B`` with the forward-backward consistency + orthonormality
   loss (and optional implicit-reward Q loss),
4. update the critic on the discriminator reward,
5. update the auxiliary critic on the weighted environment penalty rewards,
6. update the actor on ``-Q_FB - reg|Q_FB|Q_D - reg_aux|Q_FB|Q_aux``,
7. soft-update target networks.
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
from ..config import FBCTrainConfig, FBModelConfig
from ..networks import (
    EMA,
    Actor,
    BackwardMap,
    Discriminator,
    ForwardMap,
    ObsNormalizer,
    SharedCritic,
    get_targets_uncertainty,
    soft_update_params,
    weight_init,
)

ACTOR_KEYS = ("state", "last_action", "history_actor")
CRITIC_KEYS = ("state", "privileged_state", "last_action", "history_actor")
BWD_KEYS = ("state", "privileged_state")


def _move_obs(obs: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device=device, dtype=torch.float32) for key, value in obs.items()}


def _gather_obs(obs: Mapping[str, torch.Tensor], index: torch.Tensor) -> dict[str, torch.Tensor]:
    return {key: value[index] for key, value in obs.items()}


def _flatten(obs: Mapping[str, torch.Tensor], keys: tuple[str, ...]) -> torch.Tensor:
    return torch.cat([obs[key] for key in keys], dim=-1)


class FBcprAuxModel(torch.nn.Module):
    """Container for the FB-CPR-Aux networks and their target copies."""

    def __init__(self, obs_dims: Mapping[str, int], action_dim: int, cfg: FBModelConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dims = dict(obs_dims)
        self.action_dim = action_dim
        missing = [key for key in CRITIC_KEYS if key not in self.obs_dims]
        if missing:
            raise ValueError(f"FBcprAuxModel missing observation keys {missing}")
        actor_in = sum(self.obs_dims[key] for key in ACTOR_KEYS)
        critic_in = sum(self.obs_dims[key] for key in CRITIC_KEYS)
        bwd_in = sum(self.obs_dims[key] for key in BWD_KEYS)
        self.actor_in_dim = actor_in
        self.critic_in_dim = critic_in
        self.bwd_in_dim = bwd_in

        self.backward_map = BackwardMap(bwd_in, cfg.z_dim, cfg.b)
        self.forward_map = ForwardMap(critic_in, cfg.z_dim, action_dim, cfg.f)
        self.actor = Actor(actor_in, cfg.z_dim, action_dim, cfg.actor)
        if cfg.shared_critic:
            self.critic = SharedCritic(critic_in, cfg.z_dim, action_dim, cfg.critic)
            self.aux_critic = None
        else:
            self.critic = ForwardMap(critic_in, cfg.z_dim, action_dim, cfg.critic, output_dim=1)
            self.aux_critic = ForwardMap(
                critic_in, cfg.z_dim, action_dim, cfg.aux_critic, output_dim=1
            )
        self.discriminator = Discriminator(bwd_in, cfg.z_dim, cfg.discriminator)
        self.obs_normalizer = ObsNormalizer(self.obs_dims, momentum=cfg.obs_norm_momentum)
        # Target copies are prepared after weight initialization (see build_agent).
        self.target_backward_map: BackwardMap | None = None
        self.target_forward_map: ForwardMap | None = None
        self.target_critic: Any = None
        self.target_aux_critic: Any = None

    def prepare_targets(self) -> None:
        self.target_backward_map = copy.deepcopy(self.backward_map)
        self.target_forward_map = copy.deepcopy(self.forward_map)
        self.target_critic = copy.deepcopy(self.critic)
        if not self.cfg.shared_critic:
            self.target_aux_critic = copy.deepcopy(self.aux_critic)
        for target in (
            self.target_backward_map,
            self.target_forward_map,
            self.target_critic,
            self.target_aux_critic,
        ):
            if target is not None:
                target.requires_grad_(False)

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

    def backward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.backward_map(_flatten(obs, BWD_KEYS))

    def forward(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_map(_flatten(obs, CRITIC_KEYS), z, action)

    def actor_dist(self, obs: Mapping[str, torch.Tensor], z: torch.Tensor):
        return self.actor(_flatten(obs, ACTOR_KEYS), z, self.cfg.actor_std)

    def critic_q(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        out = self.critic(_flatten(obs, CRITIC_KEYS), z, action)
        return out[0] if self.cfg.shared_critic else out

    def aux_critic_q(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        if self.cfg.shared_critic:
            return self.critic(_flatten(obs, CRITIC_KEYS), z, action)[1]
        return self.aux_critic(_flatten(obs, CRITIC_KEYS), z, action)

    def discriminator_logits(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        return self.discriminator.compute_logits(_flatten(obs, BWD_KEYS), z)

    def discriminator_reward(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        return self.discriminator.compute_reward(_flatten(obs, BWD_KEYS), z)


class FBcprAuxAgent:
    """FB-CPR-Aux learner (networks, optimizers, update equations and inference)."""

    algorithm_name = "fb"
    supports_reward_inference = True

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        action_dim: int,
        model_cfg: FBModelConfig,
        train_cfg: FBCTrainConfig,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ):
        if seed is not None:
            torch.manual_seed(seed)
        self.device = torch.device(device)
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.action_dim = action_dim
        self.model = FBcprAuxModel(obs_dims, action_dim, model_cfg).to(self.device)
        self.model.apply(weight_init)
        self.model.prepare_targets()
        for target in (
            self.model.target_backward_map,
            self.model.target_forward_map,
            self.model.target_critic,
            self.model.target_aux_critic,
        ):
            if target is not None:
                target.to(self.device)
        self.aux_reward_normalizer = EMA(
            tau=model_cfg.aux_reward_ema_tau, translate=False, scale=True
        ).to(self.device)

        self.backward_optimizer = torch.optim.Adam(
            self.model.backward_map.parameters(),
            lr=train_cfg.lr_b,
            weight_decay=train_cfg.weight_decay,
        )
        self.forward_optimizer = torch.optim.Adam(
            self.model.forward_map.parameters(),
            lr=train_cfg.lr_f,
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
        if model_cfg.shared_critic:
            if not math.isclose(train_cfg.lr_critic, train_cfg.lr_aux_critic):
                raise ValueError("UFO shared critic requires algo.lr_critic == algo.lr_aux_critic")
            self.aux_critic_optimizer: torch.optim.Optimizer | None = None
        else:
            self.aux_critic_optimizer = torch.optim.Adam(
                self.model.aux_critic.parameters(),
                lr=train_cfg.lr_aux_critic,
                weight_decay=train_cfg.weight_decay,
            )
        self.z_buffer = ZBuffer(train_cfg.z_buffer_size, model_cfg.z_dim, self.device)
        self._off_diag_cache: dict[int, tuple[torch.Tensor, float]] = {}
        # The model remains fully trainable; observation normalization mode is
        # controlled explicitly around each update / inference call.
        self.model.train(True)
        self.model.obs_normalizer.eval()

    # ------------------------------------------------------------------ utils
    @property
    def z_dim(self) -> int:
        return self.model_cfg.z_dim

    def optimizer_dict(self) -> dict[str, Any]:
        out = {
            "backward_optimizer": self.backward_optimizer.state_dict(),
            "forward_optimizer": self.forward_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
        }
        if self.aux_critic_optimizer is not None:
            out["aux_critic_optimizer"] = self.aux_critic_optimizer.state_dict()
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizers": self.optimizer_dict(),
            "aux_reward_normalizer": self.aux_reward_normalizer.state_dict(),
            "model_cfg": asdict(self.model_cfg),
            "train_cfg": asdict(self.train_cfg),
            "obs_dims": dict(self.model.obs_dims),
            "action_dim": self.action_dim,
        }

    def load_state_dict(self, state: Mapping[str, Any], strict_optimizers: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=True)
        if "aux_reward_normalizer" in state:
            self.aux_reward_normalizer.load_state_dict(state["aux_reward_normalizer"])
        if "optimizers" in state:
            try:
                optimizers = [
                    ("backward_optimizer", self.backward_optimizer),
                    ("forward_optimizer", self.forward_optimizer),
                    ("actor_optimizer", self.actor_optimizer),
                    ("critic_optimizer", self.critic_optimizer),
                    ("discriminator_optimizer", self.discriminator_optimizer),
                ]
                if self.aux_critic_optimizer is not None:
                    optimizers.append(("aux_critic_optimizer", self.aux_critic_optimizer))
                for name, optimizer in optimizers:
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

    def _off_diag(self, batch: int) -> tuple[torch.Tensor, float]:
        cached = self._off_diag_cache.get(batch)
        if cached is None:
            off_diag = 1.0 - torch.eye(batch, device=self.device)
            off_diag_sum = float(batch * (batch - 1))
            if off_diag_sum <= 0.0:
                raise ValueError("FB loss requires batch_size >= 2")
            cached = (off_diag, off_diag_sum)
            self._off_diag_cache[batch] = cached
        return cached

    def get_targets_uncertainty(
        self, preds: torch.Tensor, pessimism_penalty: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return get_targets_uncertainty(preds, pessimism_penalty)

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def act(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        *,
        mean: bool = False,
    ) -> torch.Tensor:
        norm_obs = self._normalize_eval(obs)
        z = z.to(self.device, dtype=torch.float32)
        dist = self.model.actor_dist(norm_obs, z)
        action = dist.mean if mean else dist.sample()
        return action.float()

    @torch.no_grad()
    def encode_obs(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return ``B(obs)`` (raw, unprojected) for a batch."""
        norm_obs = self._normalize_eval(obs)
        return self.model.backward(norm_obs)

    @torch.no_grad()
    def goal_z(self, goal_obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Goal prompt: ``z = project(B(s_goal))``."""
        return self.model.project_z(self.encode_obs(goal_obs))

    @torch.no_grad()
    def tracking_z(
        self, obs: Mapping[str, torch.Tensor], seq_length: int | None = None
    ) -> torch.Tensor:
        """Tracking prompt: per-frame ``z_t = project(B(s_t))``.

        Matches UFO's ``tracking_inference``: each frame's backward encoding is
        projected independently (no temporal averaging). Training-time expert
        rollout prompts apply their own sliding-window average in the trainer.
        """
        del seq_length
        return self.model.project_z(self.encode_obs(obs))

    @torch.no_grad()
    def reward_z(
        self,
        next_obs: Mapping[str, torch.Tensor],
        reward: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reward prompt: ``z = project(sum_i w_i r_i B(s'_i))``."""
        obs = _move_obs(next_obs, self.device)
        r = reward.to(self.device, dtype=torch.float32).reshape(-1, 1)
        if weight is not None:
            r = r * weight.to(self.device, dtype=torch.float32).reshape(-1, 1)
        b = self.encode_obs(obs)
        return self.model.project_z((b * r).sum(dim=0, keepdim=True))

    # ---------------------------------------------------------------- updates
    @torch.no_grad()
    def sample_mixed_z(
        self,
        train_goal: Mapping[str, torch.Tensor],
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

        perm = torch.randperm(batch, device=self.device)
        goals = self.model.backward(_gather_obs(train_goal, perm))
        goals = self.model.project_z(goals)
        z = torch.where(mix_idxs == 0, goals, z)

        perm = torch.randperm(batch, device=self.device)
        z = torch.where(mix_idxs == 1, expert_encodings[perm], z)
        return z

    @torch.no_grad()
    def encode_expert(
        self, next_obs: Mapping[str, torch.Tensor], batch_size: int | None = None
    ) -> torch.Tensor:
        """Encode expert sequences through ``B`` and repeat the mean per sequence."""
        cfg = self.train_cfg
        seq_length = self.model_cfg.seq_length
        batch = cfg.batch_size if batch_size is None else batch_size
        if batch < seq_length or batch % seq_length != 0:
            raise ValueError(
                f"batch_size {batch} must be a positive multiple of seq_length {seq_length}"
            )
        norm_obs = self._normalize_eval(next_obs)
        b_expert = self.model.backward(norm_obs)
        grouped = b_expert.view(batch // seq_length, seq_length, b_expert.shape[-1])
        z_expert = self.model.project_z(grouped.mean(dim=1))
        return torch.repeat_interleave(z_expert, seq_length, dim=0)

    @torch.no_grad()
    def sample_action_from_norm_obs(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        dist = self.model.actor_dist(obs, z)
        return dist.sample(clip=self.train_cfg.stddev_clip)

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

    def update_fb(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        goal: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        q_loss_coef: float | None,
        clip_grad_norm: float | None,
    ) -> dict[str, torch.Tensor]:
        cfg = self.train_cfg
        batch = action.shape[0]
        off_diag, off_diag_sum = self._off_diag(batch)
        with torch.no_grad():
            next_action = self.sample_action_from_norm_obs(next_obs, z)
            target_fs = self.model.target_forward_map(
                _flatten(next_obs, CRITIC_KEYS), z, next_action
            )
            target_b = self.model.target_backward_map(_flatten(goal, BWD_KEYS))
            target_ms = torch.matmul(target_fs, target_b.T)
            _, _, target_m = self.get_targets_uncertainty(target_ms, cfg.fb_pessimism_penalty)

        fs = self.model.forward(obs, z, action)
        b = self.model.backward(goal)
        ms = torch.matmul(fs, b.T)
        discount_col = discount.reshape(-1, 1)
        diff = ms - discount_col * target_m
        fb_offdiag = 0.5 * (diff * off_diag).pow(2).sum() / off_diag_sum
        fb_diag = -torch.diagonal(diff, dim1=1, dim2=2).mean() * ms.shape[0]
        fb_loss = fb_offdiag + fb_diag

        cov = torch.matmul(b, b.T)
        orth_loss_diag = -cov.diag().mean()
        orth_loss_offdiag = 0.5 * (cov * off_diag).pow(2).sum() / off_diag_sum
        orth_loss = orth_loss_offdiag + orth_loss_diag
        fb_loss = fb_loss + cfg.ortho_coef * orth_loss

        q_loss = torch.zeros((), device=z.device, dtype=z.dtype)
        if q_loss_coef is not None and q_loss_coef > 0:
            with torch.no_grad():
                next_qs = (target_fs * z).sum(dim=-1)
                _, _, next_q = self.get_targets_uncertainty(next_qs, cfg.fb_pessimism_penalty)
                cov_b = torch.matmul(b.T, b) / b.shape[0]
                b_inv_cov = torch.linalg.solve(cov_b, b, left=False)
                implicit_reward = (b_inv_cov * z).sum(dim=-1)
                target_q = implicit_reward.detach() + discount.reshape(-1) * next_q
                expanded_targets = target_q.expand(fs.shape[0], -1)
            qs = (fs * z).sum(dim=-1)
            q_loss = 0.5 * fs.shape[0] * F.mse_loss(qs, expanded_targets)
            fb_loss = fb_loss + q_loss_coef * q_loss

        self.forward_optimizer.zero_grad(set_to_none=True)
        self.backward_optimizer.zero_grad(set_to_none=True)
        fb_loss.backward()
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.forward_map.parameters(), clip_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.model.backward_map.parameters(), clip_grad_norm)
        self.forward_optimizer.step()
        self.backward_optimizer.step()
        return {
            "fb_loss": fb_loss.detach(),
            "fb_diag": fb_diag.detach(),
            "fb_offdiag": fb_offdiag.detach(),
            "orth_loss": orth_loss.detach(),
            "q_loss": q_loss.detach(),
        }

    def update_critic(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cfg = self.train_cfg
        num_parallel = self.model.critic.num_parallel
        with torch.no_grad():
            reward = self.model.discriminator_reward(obs, z)
            dist = self.model.actor_dist(next_obs, z)
            next_action = dist.sample(clip=cfg.stddev_clip)
            next_qs = self.model.target_critic(_flatten(next_obs, CRITIC_KEYS), z, next_action)
            q_mean, q_unc, next_v = self.get_targets_uncertainty(
                next_qs, cfg.critic_pessimism_penalty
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
            "mean_disc_reward": reward.detach().mean(),
            "unc_Q": q_unc.detach().mean() if isinstance(q_unc, torch.Tensor) else q_unc,
            "mean_next_Q": q_mean.detach().mean(),
        }

    def update_aux_critic(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        aux_reward: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cfg = self.train_cfg
        num_parallel = self.model.aux_critic.num_parallel
        with torch.no_grad():
            dist = self.model.actor_dist(next_obs, z)
            next_action = dist.sample(clip=cfg.stddev_clip)
            next_qs = self.model.target_aux_critic(_flatten(next_obs, CRITIC_KEYS), z, next_action)
            _, _, next_v = self.get_targets_uncertainty(next_qs, cfg.aux_critic_pessimism_penalty)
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

    def update_shared_critic(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        aux_reward: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """UFO shared-critic update: one trunk, discriminator + auxiliary heads."""
        cfg = self.train_cfg
        num_parallel = self.model.critic.num_parallel
        with torch.no_grad():
            reward = self.model.discriminator_reward(obs, z)
            dist = self.model.actor_dist(next_obs, z)
            next_action = dist.sample(clip=cfg.stddev_clip)
            next_disc_qs, next_aux_qs = self.model.target_critic(
                _flatten(next_obs, CRITIC_KEYS), z, next_action
            )
            _, _, value_disc = self.get_targets_uncertainty(
                next_disc_qs, cfg.critic_pessimism_penalty
            )
            _, _, value_aux = self.get_targets_uncertainty(
                next_aux_qs, cfg.aux_critic_pessimism_penalty
            )
            target_disc = reward.reshape(-1, 1) + discount.reshape(-1, 1) * value_disc
            target_aux = aux_reward.reshape(-1, 1) + discount.reshape(-1, 1) * value_aux
            expanded_disc = target_disc.expand(num_parallel, -1, -1)
            expanded_aux = target_aux.expand(num_parallel, -1, -1)
        q_disc, q_aux = self.model.critic(_flatten(obs, CRITIC_KEYS), z, action)
        disc_loss = 0.5 * num_parallel * F.mse_loss(q_disc, expanded_disc)
        aux_loss = 0.5 * num_parallel * F.mse_loss(q_aux, expanded_aux)
        loss = disc_loss + aux_loss
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        return {
            "critic_loss": disc_loss.detach(),
            "aux_critic_loss": aux_loss.detach(),
            "target_Q": target_disc.detach().mean(),
            "target_auxQ": target_aux.detach().mean(),
            "Q1": q_disc.detach().mean(),
            "mean_disc_reward": reward.detach().mean(),
            "mean_aux_reward": aux_reward.detach().mean(),
        }

    def _prepare_logo_batch(
        self,
        replay_buffer: Mapping[str, Any],
        train_obs_n: Mapping[str, torch.Tensor],
        train_next_obs_n: Mapping[str, torch.Tensor],
        batch_size: int,
    ) -> dict[str, Mapping[str, torch.Tensor]] | None:
        """Hook for interaction/BFM designs (I-BFM LOGO); base FB returns None."""
        del replay_buffer, train_obs_n, train_next_obs_n, batch_size
        return None

    def update_actor(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        z: torch.Tensor,
        clip_grad_norm: float | None,
        logo_batch: dict[str, Mapping[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        del action, logo_batch
        cfg = self.train_cfg
        dist = self.model.actor_dist(obs, z)
        sampled_action = dist.sample(clip=cfg.stddev_clip)

        qs_discriminator = self.model.critic_q(obs, z, sampled_action)
        _, _, q_discriminator = self.get_targets_uncertainty(
            qs_discriminator, cfg.actor_pessimism_penalty
        )
        qs_aux = self.model.aux_critic_q(obs, z, sampled_action)
        _, _, q_aux = self.get_targets_uncertainty(qs_aux, cfg.actor_pessimism_penalty)
        fs = self.model.forward(obs, z, sampled_action)
        qs_fb = (fs * z).sum(dim=-1)
        _, _, q_fb = self.get_targets_uncertainty(qs_fb, cfg.actor_pessimism_penalty)

        weight = q_fb.abs().mean().detach() if cfg.scale_reg else 1.0
        actor_loss = (
            -q_discriminator.mean() * cfg.reg_coeff * weight
            - q_aux.mean() * cfg.reg_coeff_aux * weight
            - q_fb.mean()
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), clip_grad_norm)
        self.actor_optimizer.step()
        return {
            "actor_loss": actor_loss.detach(),
            "Q_discriminator": q_discriminator.detach().mean(),
            "Q_aux": q_aux.detach().mean(),
            "Q_fb": q_fb.detach().mean(),
        }

    def update(self, replay_buffer: Mapping[str, Any], step: int) -> dict[str, torch.Tensor]:
        del step
        cfg = self.train_cfg
        batch = cfg.batch_size
        train_buffer = replay_buffer["train"]
        expert = replay_buffer["expert"]
        expert_batch = expert.sample(batch, self.model_cfg.seq_length)
        train_batch = train_buffer.sample(batch)

        train_obs = _move_obs(train_batch["observation"], self.device)
        train_next_obs = _move_obs(train_batch["next"]["observation"], self.device)
        train_action = train_batch["action"].to(self.device, dtype=torch.float32)
        discount = cfg.discount * (~train_batch["next"]["terminated"].to(self.device)).float()
        expert_obs = _move_obs(expert_batch["observation"], self.device)
        expert_next_obs = _move_obs(expert_batch["next"]["observation"], self.device)

        # Update observation-normalizer running statistics on online data, then
        # normalize all batches with the evaluation-mode running statistics.
        self.model.obs_normalizer.train()
        self.model.obs_normalizer(train_obs)
        self.model.obs_normalizer(train_next_obs)
        self.model.obs_normalizer.eval()
        with torch.no_grad():
            train_obs_n = self.model.normalize_obs(train_obs)
            train_next_obs_n = self.model.normalize_obs(train_next_obs)
            expert_obs_n = self.model.normalize_obs(expert_obs)

        # ``encode_expert`` normalizes the raw expert next observations itself
        # with the evaluation-mode running statistics (same result as
        # ``expert_next_obs_n``, keeping the upstream call path explicit).
        expert_z = self.encode_expert(expert_next_obs, batch_size=batch)
        train_z = train_batch["z"].to(self.device, dtype=torch.float32)

        grad_penalty = (
            cfg.grad_penalty_discriminator if cfg.grad_penalty_discriminator > 0 else None
        )
        metrics = self.update_discriminator(
            expert_obs=expert_obs_n,
            expert_z=expert_z,
            train_obs=train_obs_n,
            train_z=train_z,
            grad_penalty=grad_penalty,
        )

        z = self.sample_mixed_z(train_next_obs_n, expert_z).clone()
        self.z_buffer.add(z)
        if cfg.relabel_ratio is not None:
            mask = torch.rand((batch, 1), device=self.device) <= cfg.relabel_ratio
            train_z = torch.where(mask, z, train_z)

        q_loss_coef = cfg.q_loss_coef if cfg.q_loss_coef > 0 else None
        clip_grad_norm = cfg.clip_grad_norm if cfg.clip_grad_norm > 0 else None

        metrics.update(
            self.update_fb(
                obs=train_obs_n,
                action=train_action,
                discount=discount,
                next_obs=train_next_obs_n,
                goal=train_next_obs_n,
                z=train_z,
                q_loss_coef=q_loss_coef,
                clip_grad_norm=clip_grad_norm,
            )
        )
        aux_batch = train_batch["aux_rewards"]
        aux_reward = torch.zeros((batch, 1), device=self.device, dtype=torch.float32)
        for name in cfg.aux_reward_names:
            if name in aux_batch:
                aux_reward = aux_reward + cfg.aux_reward_scaling.get(name, 0.0) * aux_batch[
                    name
                ].to(self.device, dtype=torch.float32)
        aux_reward = self.aux_reward_normalizer(aux_reward)
        if self.model_cfg.shared_critic:
            metrics.update(
                self.update_shared_critic(
                    obs=train_obs_n,
                    action=train_action,
                    discount=discount,
                    aux_reward=aux_reward,
                    next_obs=train_next_obs_n,
                    z=train_z,
                )
            )
        else:
            metrics.update(
                self.update_critic(
                    obs=train_obs_n,
                    action=train_action,
                    discount=discount,
                    next_obs=train_next_obs_n,
                    z=train_z,
                )
            )
            metrics.update(
                self.update_aux_critic(
                    obs=train_obs_n,
                    action=train_action,
                    discount=discount,
                    aux_reward=aux_reward,
                    next_obs=train_next_obs_n,
                    z=train_z,
                )
            )
        logo_batch = self._prepare_logo_batch(replay_buffer, train_obs_n, train_next_obs_n, batch)
        metrics.update(
            self.update_actor(
                obs=train_obs_n,
                action=train_action,
                z=train_z,
                clip_grad_norm=clip_grad_norm,
                logo_batch=logo_batch,
            )
        )

        with torch.no_grad():
            assert self.model.target_forward_map is not None
            assert self.model.target_backward_map is not None
            assert self.model.target_critic is not None
            if not self.model_cfg.shared_critic:
                assert self.model.target_aux_critic is not None
            soft_update_params(
                list(self.model.forward_map.parameters()),
                list(self.model.target_forward_map.parameters()),
                cfg.fb_target_tau,
            )
            soft_update_params(
                list(self.model.backward_map.parameters()),
                list(self.model.target_backward_map.parameters()),
                cfg.fb_target_tau,
            )
            soft_update_params(
                list(self.model.critic.parameters()),
                list(self.model.target_critic.parameters()),
                cfg.critic_target_tau,
            )
            if not self.model_cfg.shared_critic:
                soft_update_params(
                    list(self.model.aux_critic.parameters()),
                    list(self.model.target_aux_critic.parameters()),
                    cfg.critic_target_tau,
                )
        return metrics


__all__ = ["ACTOR_KEYS", "BWD_KEYS", "CRITIC_KEYS", "FBcprAuxAgent", "FBcprAuxModel"]

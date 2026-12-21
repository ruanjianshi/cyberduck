"""PyTorch networks of the UFO FB-CPR-Aux agent.

Adapted from the upstream HumanoidVerse/Meta ``humanoidverse.agents.nn_models``
networks (forward map, backward map, actor, discriminator, target updates and
normalizers) to the pi_plus observation dictionary. The multi-head ensemble is
implemented as a ``ModuleList`` of parallel MLPs with stacked outputs of shape
``(num_parallel, batch, out_dim)``, matching the upstream batched ensemble
semantics.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions as pyd

from .config import (
    ActivatorArchiConfig,
    BackwardArchiConfig,
    DiscriminatorArchiConfig,
    ForwardArchiConfig,
)


class TruncatedNormal(pyd.Normal):
    """Normal distribution truncated (with straight-through clamp) to ``[low, high]``."""

    def __init__(
        self,
        loc: torch.Tensor,
        scale: torch.Tensor,
        low: float = -1.0,
        high: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__(loc, scale, validate_args=False)
        self.low = low
        self.high = high
        self.eps = eps

    def _clamp(self, x: torch.Tensor) -> torch.Tensor:
        clamped = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        return x - x.detach() + clamped.detach()

    def sample(
        self, clip: float | None = None, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:  # type: ignore[override]
        eps = torch.randn(
            self._extended_shape(sample_shape), dtype=self.loc.dtype, device=self.loc.device
        )
        eps = eps * self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        return self._clamp(self.loc + eps)


class Norm(nn.Module):
    """Scale normalized embeddings to norm ``sqrt(d)``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.sqrt(x.shape[-1]) * F.normalize(x, dim=-1)


def _linear(input_dim: int, output_dim: int) -> nn.Linear:
    return nn.Linear(input_dim, output_dim)


def _simple_embedding(input_dim: int, hidden_dim: int, embedding_layers: int) -> nn.Sequential:
    if embedding_layers < 2:
        raise ValueError("embedding_layers must be >= 2")
    seq: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Tanh(),
    ]
    for _ in range(embedding_layers - 2):
        seq += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    seq += [nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU()]
    return nn.Sequential(*seq)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Mish())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class Block(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, activation: bool):
        super().__init__()
        seq: list[nn.Module] = [nn.LayerNorm(input_dim), nn.Linear(input_dim, output_dim)]
        if activation:
            seq.append(nn.Mish())
        self.mlp = nn.Sequential(*seq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def _residual_embedding(input_dim: int, hidden_dim: int, embedding_layers: int) -> nn.Sequential:
    if embedding_layers < 2:
        raise ValueError("embedding_layers must be >= 2")
    seq: list[nn.Module] = [Block(input_dim, hidden_dim, True)]
    for _ in range(embedding_layers - 2):
        seq.append(ResidualBlock(hidden_dim))
    seq.append(Block(hidden_dim, hidden_dim // 2, True))
    return nn.Sequential(*seq)


def _embedding(input_dim: int, hidden_dim: int, embedding_layers: int, model: str) -> nn.Module:
    if model == "simple":
        return _simple_embedding(input_dim, hidden_dim, embedding_layers)
    if model == "residual":
        return _residual_embedding(input_dim, hidden_dim, embedding_layers)
    raise ValueError(f"Unsupported model {model!r}")


class _SingleForwardMap(nn.Module):
    """One member of the forward-map / critic ensemble."""

    def __init__(
        self,
        obs_dim: int,
        z_dim: int,
        action_dim: int,
        cfg: ForwardArchiConfig,
        output_dim: int | None,
    ):
        super().__init__()
        self.embed_z = _embedding(obs_dim + z_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model)
        self.embed_sa = _embedding(
            obs_dim + action_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model
        )
        out_dim = z_dim if output_dim is None else output_dim
        if cfg.model == "simple":
            seq: list[nn.Module] = []
            for _ in range(cfg.hidden_layers):
                seq += [nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU()]
            seq.append(nn.Linear(cfg.hidden_dim, out_dim))
            self.trunk = nn.Sequential(*seq)
        else:
            seq = [ResidualBlock(cfg.hidden_dim) for _ in range(cfg.hidden_layers)]
            seq.append(Block(cfg.hidden_dim, out_dim, False))
            self.trunk = nn.Sequential(*seq)

    def forward(self, obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z_embedding = self.embed_z(torch.cat((obs, z), -1))
        sa_embedding = self.embed_sa(torch.cat((obs, action), -1))
        return self.trunk(torch.cat((sa_embedding, z_embedding), -1))


class ForwardMap(nn.Module):
    """Ensemble forward map ``F(obs, z, action) -> (P, batch, out_dim)``."""

    def __init__(
        self,
        obs_dim: int,
        z_dim: int,
        action_dim: int,
        cfg: ForwardArchiConfig,
        output_dim: int | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.num_parallel = cfg.num_parallel
        self.models = nn.ModuleList(
            [
                _SingleForwardMap(obs_dim, z_dim, action_dim, cfg, output_dim)
                for _ in range(cfg.num_parallel)
            ]
        )

    def forward(self, obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.stack([model(obs, z, action) for model in self.models], dim=0)


class BackwardMap(nn.Module):
    """Backward map ``B(obs) -> z`` (unit-sphere normalized when ``cfg.norm``)."""

    def __init__(self, obs_dim: int, z_dim: int, cfg: BackwardArchiConfig):
        super().__init__()
        seq: list[nn.Module] = [
            nn.Linear(obs_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Tanh(),
        ]
        for _ in range(cfg.hidden_layers - 1):
            seq += [nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU()]
        seq.append(nn.Linear(cfg.hidden_dim, z_dim))
        if cfg.norm:
            seq.append(Norm())
        self.net = nn.Sequential(*seq)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class _SingleActor(nn.Module):
    def __init__(self, obs_dim: int, z_dim: int, action_dim: int, cfg: ActivatorArchiConfig):
        super().__init__()
        self.embed_z = _embedding(obs_dim + z_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model)
        self.embed_s = _embedding(obs_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model)
        if cfg.model == "simple":
            seq: list[nn.Module] = []
            for _ in range(cfg.hidden_layers):
                seq += [nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU()]
            seq.append(nn.Linear(cfg.hidden_dim, action_dim))
            self.policy = nn.Sequential(*seq)
        else:
            seq = [ResidualBlock(cfg.hidden_dim) for _ in range(cfg.hidden_layers)]
            seq.append(Block(cfg.hidden_dim, action_dim, False))
            self.policy = nn.Sequential(*seq)

    def forward(self, obs: torch.Tensor, z: torch.Tensor, std: float) -> TruncatedNormal:
        z_embedding = self.embed_z(torch.cat((obs, z), -1))
        s_embedding = self.embed_s(obs)
        embedding = torch.cat((s_embedding, z_embedding), -1)
        mu = torch.tanh(self.policy(embedding))
        return TruncatedNormal(mu, torch.ones_like(mu) * std)


class Actor(nn.Module):
    """Policy ``pi(a | obs, z)`` with a truncated-normal action distribution."""

    def __init__(self, obs_dim: int, z_dim: int, action_dim: int, cfg: ActivatorArchiConfig):
        super().__init__()
        self.cfg = cfg
        self.model = _SingleActor(obs_dim, z_dim, action_dim, cfg)

    def forward(self, obs: torch.Tensor, z: torch.Tensor, std: float) -> TruncatedNormal:
        return self.model(obs, z, std)


class Discriminator(nn.Module):
    """Conditional discriminator ``D(obs, z) -> logit``."""

    def __init__(self, obs_dim: int, z_dim: int, cfg: DiscriminatorArchiConfig):
        super().__init__()
        seq: list[nn.Module] = [
            nn.Linear(obs_dim + z_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Tanh(),
        ]
        for _ in range(cfg.hidden_layers - 1):
            seq += [nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU()]
        seq.append(nn.Linear(cfg.hidden_dim, 1))
        self.trunk = nn.Sequential(*seq)

    def compute_logits(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat((z, obs), dim=-1))

    def forward(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.compute_logits(obs, z))

    def compute_reward(self, obs: torch.Tensor, z: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        s = self.forward(obs, z).clamp(eps, 1.0 - eps)
        return s.log() - (1.0 - s).log()


class ObsNormalizer(nn.Module):
    """Per-observation-key BatchNorm running normalizer (upstream momentum 0.01)."""

    def __init__(self, dims: dict[str, int], momentum: float = 0.01):
        super().__init__()
        self.keys = tuple(dims)
        self.norm = nn.ModuleDict(
            {key: nn.BatchNorm1d(dim, affine=False, momentum=momentum) for key, dim in dims.items()}
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Upstream sets ``allow_mismatching_keys=True``: prompt/inference calls
        # may pass only the observation keys a network consumes.
        out: dict[str, torch.Tensor] = {}
        for key in self.keys:
            if key in obs:
                out[key] = self.norm[key](obs[key])
        return out


class EMA:
    """Exponential moving average reward normalizer (upstream ``norm_aux_reward``)."""

    def __init__(
        self, tau: float = 0.99, epsilon: float = 1e-8, translate: bool = False, scale: bool = True
    ):
        self.tau = tau
        self.epsilon = epsilon
        self.translate = translate
        self.scale = scale
        self.mean = torch.zeros(1)
        self.mean_square = torch.zeros(1)
        self.counter = 0

    def to(self, device: torch.device | str) -> "EMA":
        self.mean = self.mean.to(device)
        self.mean_square = self.mean_square.to(device)
        return self

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.clone(),
            "mean_square": self.mean_square.clone(),
            "counter": self.counter,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = state["mean"].clone()
        self.mean_square = state["mean_square"].clone()
        self.counter = int(state["counter"])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean()
        sm = x.pow(2).mean()
        self.mean = self.tau * self.mean.to(x.device) + (1 - self.tau) * m
        self.mean_square = self.tau * self.mean_square.to(x.device) + (1 - self.tau) * sm
        self.mean = self.mean.to(x.device)
        self.mean_square = self.mean_square.to(x.device)
        self.counter += 1
        norm = 1 - self.tau**self.counter
        ema_mean = self.mean / norm
        ema_mean_square = self.mean_square / norm
        var = torch.clamp(ema_mean_square - ema_mean**2, min=self.epsilon)
        translate_mean = ema_mean if self.translate else 0.0
        scale_std = torch.sqrt(var) if self.scale else 1.0
        return (x - translate_mean) / scale_std


def weight_init(module: nn.Module) -> None:
    """Orthogonal init for linear layers and zero bias (upstream ``weight_init``)."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight.data)
        if module.bias is not None:
            module.bias.data.fill_(0.0)
    elif hasattr(module, "reset_parameters"):
        module.reset_parameters()


@torch.no_grad()
def soft_update_params(
    net_params: list[torch.nn.Parameter], target_params: list[torch.nn.Parameter], tau: float
) -> None:
    for target, source in zip(target_params, net_params, strict=True):
        target.data.mul_(1.0 - tau).add_(source.data, alpha=tau)


def get_targets_uncertainty(
    preds: torch.Tensor, pessimism_penalty: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ensemble mean, pairwise-disagreement uncertainty, and pessimistically adjusted value.

    ``preds`` has shape ``(num_parallel, batch, ...)``. Mirrors the upstream
    ``get_targets_uncertainty`` (mean over ensemble members; uncertainty is the
    mean pairwise absolute difference; target = mean - penalty * uncertainty).
    """
    num_parallel = preds.shape[0]
    mean = preds.mean(dim=0)
    if num_parallel < 2:
        zeros = torch.zeros_like(mean)
        return mean, zeros, mean
    uns = preds.unsqueeze(0)
    uns2 = preds.unsqueeze(1)
    diffs = torch.abs(uns - uns2)
    scaling = num_parallel**2 - num_parallel
    uncertainty = diffs.sum(dim=(0, 1)) / scaling
    return mean, uncertainty, mean - pessimism_penalty * uncertainty


class _SingleSharedCritic(nn.Module):
    """One ensemble member of the shared discriminator-reward / auxiliary critic trunk."""

    def __init__(self, obs_dim: int, z_dim: int, action_dim: int, cfg: ForwardArchiConfig):
        super().__init__()
        self.embed_z = _embedding(obs_dim + z_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model)
        self.embed_sa = _embedding(
            obs_dim + action_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model
        )
        if cfg.model == "simple":
            seq: list[nn.Module] = []
            for _ in range(cfg.hidden_layers):
                seq += [nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU()]
            self.trunk = nn.Sequential(*seq)
            self.head_disc = nn.Linear(cfg.hidden_dim, 1)
            self.head_aux = nn.Linear(cfg.hidden_dim, 1)
        else:
            self.trunk = nn.Sequential(
                *[ResidualBlock(cfg.hidden_dim) for _ in range(cfg.hidden_layers)]
            )
            self.head_disc = Block(cfg.hidden_dim, 1, False)
            self.head_aux = Block(cfg.hidden_dim, 1, False)

    def forward(
        self, obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_embedding = self.embed_z(torch.cat((obs, z), -1))
        sa_embedding = self.embed_sa(torch.cat((obs, action), -1))
        features = self.trunk(torch.cat((sa_embedding, z_embedding), -1))
        return self.head_disc(features), self.head_aux(features)


class SharedCritic(nn.Module):
    """Shared-trunk critic with independent discriminator and auxiliary heads.

    Mirrors the UFO ``--agent fb`` default (shared critic trunk): both reward
    heads share embeddings and the residual trunk, while keeping separate
    output heads. Forward returns ``(q_disc, q_aux)`` each shaped
    ``(num_parallel, batch, 1)``.
    """

    def __init__(self, obs_dim: int, z_dim: int, action_dim: int, cfg: ForwardArchiConfig):
        super().__init__()
        self.cfg = cfg
        self.num_parallel = cfg.num_parallel
        self.models = nn.ModuleList(
            [_SingleSharedCritic(obs_dim, z_dim, action_dim, cfg) for _ in range(cfg.num_parallel)]
        )

    def forward(
        self, obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = [model(obs, z, action) for model in self.models]
        return (
            torch.stack([item[0] for item in outputs], dim=0),
            torch.stack([item[1] for item in outputs], dim=0),
        )


__all__ = [
    "Actor",
    "BackwardMap",
    "Block",
    "Discriminator",
    "EMA",
    "ForwardMap",
    "Norm",
    "ObsNormalizer",
    "ResidualBlock",
    "SharedCritic",
    "TruncatedNormal",
    "_embedding",
    "get_targets_uncertainty",
    "soft_update_params",
    "weight_init",
]

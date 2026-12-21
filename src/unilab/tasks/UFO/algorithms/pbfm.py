"""P-BFM design components: perceptive behavior foundation model extensions.

Port of the PBFM-specific building blocks on top of UFO's FB-CPR-Aux design:

- temporal depth encoder (shared CNN over 8 depth frames -> GRU latent), from
  P-BFM's ``DirectDepthActor``;
- depth-conditioned actor with optional depth-fused root velocity estimator;
- deployable ERI / QV context utilities: yaw-frame heading and velocity
  observations, reference velocity temporal modes, radial Huber velocity
  reward, heading alignment helpers.

UFO's P-BFM is trained with an additional depth/terrain environment and a full
29/24-DoF robot calibration (simulation raycast depth + ERI commands).  The
pi_plus flat task in this package exposes only proprioceptive observations;
therefore this module provides the ported model/context components and the
design contract, while ``UFOLearner`` training with ``algorithm=pbfm`` requires
a task that provides the configured depth observation key and command terms.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..networks import Block, ResidualBlock, TruncatedNormal, _embedding

__all__ = [
    "DepthEncoder",
    "DirectDepthActor",
    "PBFMActorConfig",
    "PBFMDesign",
    "align_heading_sequence",
    "heading_observation",
    "locomotion_motion_name",
    "normalize_heading_xy",
    "relative_heading_target",
    "root_heading_xy",
    "rotation_between_heading_xy",
    "temporal_reference_velocity",
    "velocity_observation",
    "velocity_reward",
    "world_to_yaw",
    "yaw_to_world",
]


# ------------------------------------------------------------------ context
def normalize_heading_xy(value: torch.Tensor, *, eps: float = 1.0e-6) -> torch.Tensor:
    if value.shape[-1] != 2:
        raise ValueError(f"Expected horizontal vectors ending in 2, got {tuple(value.shape)}")
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    if bool((~torch.isfinite(norm) | (norm <= eps)).any()):
        raise ValueError("Heading vectors must be finite and non-degenerate")
    return value / norm


def _quat_rotate_xyzw(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    x, y, z, w = quat.unbind(-1)
    q_vec = torch.stack((x, y, z), -1)
    t = 2.0 * torch.cross(q_vec, vector, dim=-1)
    return vector + w.unsqueeze(-1) * t + torch.cross(q_vec, t, dim=-1)


def root_heading_xy(root_quat_xyzw: torch.Tensor) -> torch.Tensor:
    if root_quat_xyzw.ndim != 2 or root_quat_xyzw.shape[-1] != 4:
        raise ValueError(f"Expected root quaternion [N,4], got {tuple(root_quat_xyzw.shape)}")
    forward = torch.zeros_like(root_quat_xyzw[:, :3])
    forward[:, 0] = 1.0
    return normalize_heading_xy(_quat_rotate_xyzw(root_quat_xyzw, forward)[:, :2])


def rotation_between_heading_xy(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    source = normalize_heading_xy(source)
    target = normalize_heading_xy(target)
    cos = torch.sum(source * target, dim=-1)
    sin = source[..., 0] * target[..., 1] - source[..., 1] * target[..., 0]
    return normalize_heading_xy(torch.stack((cos, sin), dim=-1))


def _rotate_heading(value: torch.Tensor, rotation_xy: torch.Tensor) -> torch.Tensor:
    value = normalize_heading_xy(value)
    rotation_xy = normalize_heading_xy(rotation_xy)
    x = rotation_xy[..., 0] * value[..., 0] - rotation_xy[..., 1] * value[..., 1]
    y = rotation_xy[..., 1] * value[..., 0] + rotation_xy[..., 0] * value[..., 1]
    return normalize_heading_xy(torch.stack((x, y), dim=-1))


def align_heading_sequence(
    reference_xy: torch.Tensor, current_heading_xy: torch.Tensor, reference_indices: torch.Tensor
) -> torch.Tensor:
    if reference_xy.ndim != 3 or reference_xy.shape[-1] != 2:
        raise ValueError(f"Expected reference headings [N,T,2], got {tuple(reference_xy.shape)}")
    batch = reference_xy.shape[0]
    if current_heading_xy.shape != (batch, 2):
        raise ValueError(
            f"Expected current headings {(batch, 2)}, got {tuple(current_heading_xy.shape)}"
        )
    indices = reference_indices.to(device=reference_xy.device, dtype=torch.long).reshape(-1)
    if indices.shape[0] != batch or bool(
        ((indices < 0) | (indices >= reference_xy.shape[1])).any()
    ):
        raise ValueError("reference_indices must select one valid frame per sequence")
    active = reference_xy[torch.arange(batch, device=reference_xy.device), indices]
    rotation = rotation_between_heading_xy(active, current_heading_xy)
    return _rotate_heading(reference_xy, rotation[:, None, :])


def heading_observation(
    current_heading_xy: torch.Tensor, target_heading_xy: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Zero-centered heading error ``[valid*(1-cos(err)), valid*sin(err)]``."""
    current_heading_xy = normalize_heading_xy(current_heading_xy)
    if target_heading_xy.shape != current_heading_xy.shape:
        raise ValueError("Current/target heading shapes differ")
    valid = valid.to(device=current_heading_xy.device, dtype=current_heading_xy.dtype).reshape(
        -1, 1
    )
    if valid.shape[0] != current_heading_xy.shape[0]:
        raise ValueError("Heading validity must contain one value per environment")
    safe_target = normalize_heading_xy(
        torch.where(valid.bool(), target_heading_xy, current_heading_xy)
    )
    cos = torch.sum(current_heading_xy * safe_target, dim=-1, keepdim=True)
    cos = torch.where(cos > 1.0 - 1.0e-6, torch.ones_like(cos), cos)
    sin = (
        current_heading_xy[:, 0] * safe_target[:, 1] - current_heading_xy[:, 1] * safe_target[:, 0]
    ).unsqueeze(-1)
    return torch.cat((valid * (1.0 - cos), valid * sin), dim=-1)


def relative_heading_target(
    anchor_heading_xy: torch.Tensor,
    reference_heading_xy: torch.Tensor,
    reference_next_heading_xy: torch.Tensor,
) -> torch.Tensor:
    delta = rotation_between_heading_xy(reference_heading_xy, reference_next_heading_xy)
    return _rotate_heading(anchor_heading_xy, delta)


def world_to_yaw(vector_xy: torch.Tensor, heading_xy: torch.Tensor) -> torch.Tensor:
    h = normalize_heading_xy(heading_xy)
    x, y = vector_xy.unbind(-1)
    c, s = h.unbind(-1)
    return torch.stack((c * x + s * y, -s * x + c * y), dim=-1)


def yaw_to_world(vector_xy: torch.Tensor, heading_xy: torch.Tensor) -> torch.Tensor:
    h = normalize_heading_xy(heading_xy)
    x, y = vector_xy.unbind(-1)
    c, s = h.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def velocity_observation(
    target_world_xy: torch.Tensor, current_heading_xy: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    local = world_to_yaw(target_world_xy, current_heading_xy)
    valid = valid.to(device=local.device, dtype=torch.bool)
    if valid.shape != local.shape[:-1] + (1,):
        raise ValueError("valid must have shape (..., 1)")
    return torch.cat(
        (torch.where(valid, local, torch.zeros_like(local)), valid.to(local.dtype)), -1
    )


def velocity_reward(
    actual_world_xy: torch.Tensor,
    target_world_xy: torch.Tensor,
    valid: torch.Tensor,
    *,
    error_scale_mps: float = 0.5,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    if actual_world_xy.shape != target_world_xy.shape or actual_world_xy.shape[-1] != 2:
        raise ValueError("actual/target velocity must have equal (..., 2) shapes")
    if valid.shape != actual_world_xy.shape[:-1] + (1,):
        raise ValueError("valid must have shape (..., 1)")
    valid = valid.to(device=actual_world_xy.device, dtype=torch.bool)
    error = torch.where(valid, actual_world_xy - target_world_xy, torch.zeros_like(actual_world_xy))
    scaled = torch.linalg.vector_norm(error / error_scale_mps, dim=-1, keepdim=True)
    huber = torch.where(
        scaled <= huber_delta,
        0.5 * scaled * scaled,
        huber_delta * (scaled - 0.5 * huber_delta),
    )
    return -huber.mean(dim=-1)


def locomotion_motion_name(name: str) -> bool:
    import re
    from pathlib import Path

    return bool(re.match(r"^(walk|run)(?:\d|_|$)", Path(str(name)).stem.lower()))


def temporal_reference_velocity(
    velocity: torch.Tensor, *, mode: str = "instantaneous", horizon: int = 1
) -> torch.Tensor:
    if velocity.ndim != 2 or velocity.shape[-1] != 2 or len(velocity) < 1:
        raise ValueError("Reference velocity must have shape [T,2] with T >= 1")
    if not torch.isfinite(velocity).all():
        raise ValueError("Reference velocity contains nonfinite values")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("velocity temporal horizon must be a positive integer")
    if mode == "instantaneous":
        return velocity.clone()
    if mode != "future_mean":
        raise ValueError(f"Unknown reference velocity temporal mode: {mode}")
    count = velocity.shape[0]
    starts = torch.arange(count, device=velocity.device)
    ends = torch.clamp(starts + horizon, max=count)
    prefix = torch.cat((velocity.new_zeros((1, 2)), velocity.cumsum(dim=0)), dim=0)
    totals = prefix[ends] - prefix[starts]
    lengths = (ends - starts).to(dtype=velocity.dtype).unsqueeze(-1)
    return totals / lengths


# ----------------------------------------------------------- depth encoding
class _FixedAdaptiveAvgPool2x4(nn.Module):
    """ONNX-friendly adaptive 2x4 pooling for a fixed feature map."""

    def __init__(self, height: int = 9, width: int = 8):
        super().__init__()
        self.height, self.width = height, width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[-2:] != (self.height, self.width):
            raise ValueError(f"Unexpected feature map {tuple(x.shape)}")
        rows = torch.stack(
            tuple(
                x[..., i * self.height // 2 : ((i + 1) * self.height + 1) // 2, :].mean(dim=-2)
                for i in range(2)
            ),
            dim=-2,
        )
        return torch.stack(
            tuple(
                rows[..., i * self.width // 4 : ((i + 1) * self.width + 3) // 4].mean(dim=-1)
                for i in range(4)
            ),
            dim=-1,
        )


class DepthEncoder(nn.Module):
    """Shared CNN per depth frame + GRU over ``K`` history frames (P-BFM)."""

    def __init__(
        self,
        *,
        channels: int = 8,
        height: int = 18,
        width: int = 32,
        latent_dim: int = 256,
        first_conv_stride: int = 2,
        frame_feature_dim: int = 128,
    ):
        super().__init__()
        if first_conv_stride not in (1, 2) or frame_feature_dim not in (128, 256):
            raise ValueError("Depth encoder requires stride 1/2 and frame features 128/256")
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.first_conv_stride = first_conv_stride
        self.frame_feature_dim = frame_feature_dim
        self.frame_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=first_conv_stride, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            _FixedAdaptiveAvgPool2x4(*self.feature_map_shape()),
        )
        self.frame_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4, frame_feature_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(input_size=frame_feature_dim, hidden_size=latent_dim, batch_first=True)

    def feature_map_shape(self) -> tuple[int, int]:
        s = self.first_conv_stride
        return tuple(((n + s - 1) // s + 1) // 2 for n in (self.height, self.width))

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        expected = (self.channels, self.height, self.width)
        if depth.ndim != 4 or tuple(depth.shape[1:]) != expected:
            raise ValueError(
                f"Expected depth [B, {self.channels}, {self.height}, {self.width}], got {tuple(depth.shape)}"
            )
        if depth.dtype == torch.uint8:
            depth = depth.float().div_(255.0)
        elif depth.is_floating_point():
            depth = depth.float()
        else:
            raise TypeError(
                f"Expected uint8 depth or normalized floating-point depth, got {depth.dtype}"
            )
        batch, frames = depth.shape[:2]
        features = self.frame_projection(
            self.frame_cnn(depth.reshape(batch * frames, 1, self.height, self.width))
        )
        _, hidden = self.gru(features.reshape(batch, frames, -1))
        return hidden[-1]


@dataclass
class PBFMActorConfig:
    """Depth-conditioned actor configuration (P-BFM DirectDepthActor)."""

    input_keys: tuple[str, ...] = ("state", "last_action", "history_actor")
    hidden_dim: int = 1024
    hidden_layers: int = 6
    embedding_layers: int = 2
    model: str = "residual"
    depth_key: str = "depth_image"
    depth_channels: int = 8
    depth_height: int = 18
    depth_width: int = 32
    depth_latent_dim: int = 256
    depth_frame_feature_dim: int = 128
    depth_first_conv_stride: int = 2
    estimated_velocity_enabled: bool = False
    velocity_supervision_updates_depth: bool = False


class DirectDepthActor(nn.Module):
    """Depth-fused residual actor with optional yaw-frame velocity estimator."""

    def __init__(
        self,
        obs_dims: dict[str, int],
        action_dim: int,
        z_dim: int,
        cfg: PBFMActorConfig,
    ):
        super().__init__()
        self.cfg = cfg
        missing = [key for key in cfg.input_keys if key not in obs_dims]
        if missing:
            raise ValueError(f"DirectDepthActor missing observation keys {missing}")
        obs_dim = sum(int(obs_dims[key]) for key in cfg.input_keys)
        self.input_dim = obs_dim
        self.depth_encoder = DepthEncoder(
            channels=cfg.depth_channels,
            height=cfg.depth_height,
            width=cfg.depth_width,
            latent_dim=cfg.depth_latent_dim,
            first_conv_stride=cfg.depth_first_conv_stride,
            frame_feature_dim=cfg.depth_frame_feature_dim,
        )
        if cfg.estimated_velocity_enabled:
            velocity_in = obs_dim
            self.velocity_estimator = nn.Sequential(
                nn.Linear(velocity_in + cfg.depth_latent_dim, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 3),
            )
            actor_obs_dim = obs_dim + 3
        else:
            self.velocity_estimator = None
            actor_obs_dim = obs_dim
        self.embed_z = _embedding(
            actor_obs_dim + z_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model
        )
        self.embed_s = _embedding(actor_obs_dim, cfg.hidden_dim, cfg.embedding_layers, cfg.model)
        self.fusion = Block(cfg.hidden_dim + cfg.depth_latent_dim, cfg.hidden_dim, True)
        self.policy = nn.Sequential(
            *[ResidualBlock(cfg.hidden_dim) for _ in range(cfg.hidden_layers)],
            Block(cfg.hidden_dim, action_dim, False),
        )

    def _state(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([obs[key].float() for key in self.cfg.input_keys], dim=-1)

    def estimate_velocity_from_depth_latent(
        self, obs: dict[str, torch.Tensor], depth_latent: torch.Tensor
    ) -> torch.Tensor:
        assert self.velocity_estimator is not None
        state = self._state(obs).detach()
        latent = (
            depth_latent if self.cfg.velocity_supervision_updates_depth else depth_latent.detach()
        )
        return self.velocity_estimator(torch.cat((state, latent), dim=-1))

    def forward_from_depth_latent(
        self,
        obs: dict[str, torch.Tensor],
        z: torch.Tensor,
        std: float,
        depth_latent: torch.Tensor,
    ) -> TruncatedNormal:
        state = self._state(obs)
        velocity_estimate = None
        if self.velocity_estimator is not None:
            velocity_estimate = self.estimate_velocity_from_depth_latent(obs, depth_latent)
            state = torch.cat((state, velocity_estimate.detach()), dim=-1)
        z_embedding = self.embed_z(torch.cat((state, z), dim=-1))
        state_embedding = self.embed_s(state)
        fused = self.fusion(torch.cat((state_embedding, z_embedding, depth_latent), dim=-1))
        mu = torch.tanh(self.policy(fused))
        dist = TruncatedNormal(mu, torch.ones_like(mu) * std)
        if velocity_estimate is not None:
            dist.velocity_estimate = velocity_estimate  # type: ignore[attr-defined]
        return dist

    def forward(self, obs: dict[str, torch.Tensor], z: torch.Tensor, std: float) -> TruncatedNormal:
        if not isinstance(obs, dict):
            raise TypeError("DirectDepthActor requires dictionary observations")
        depth_latent = self.depth_encoder(obs[self.cfg.depth_key])
        return self.forward_from_depth_latent(obs, z, std, depth_latent)

    def estimate_velocity(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.velocity_estimator is None:
            raise RuntimeError("Current-velocity estimator is disabled")
        depth_latent = self.depth_encoder(obs[self.cfg.depth_key])
        return self.estimate_velocity_from_depth_latent(obs, depth_latent)


class PBFMDesign:
    """Metadata/contract for the P-BFM perceptive extension design."""

    name = "pbfm"
    requires_observation_keys = ("depth_image",)
    components = (
        "DepthEncoder",
        "DirectDepthActor",
        "heading_observation",
        "velocity_observation",
        "velocity_reward",
    )
    description = (
        "Perceptive FB behavioral foundation model: depth CNN-GRU + ERI heading/velocity context "
        "+ depth-fused root velocity estimator; requires a depth/terrain-enabled task."
    )

    @staticmethod
    def build_depth_actor(
        obs_dims: dict[str, int], action_dim: int, z_dim: int, cfg: PBFMActorConfig | None = None
    ) -> DirectDepthActor:
        return DirectDepthActor(obs_dims, action_dim, z_dim, cfg or PBFMActorConfig())

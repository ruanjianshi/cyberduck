"""Config-driven residual-block freeze for widened PPO MLP actors.

When a PPO MLP actor is widened (for example ``59 -> 1024 -> 512 -> 256 -> 14``)
from an already-trained narrower subnetwork, this helper keeps the original
subnetwork parameters frozen element-wise while optimizing only the added
residual blocks.  It is used for the CyberDuck single-MLP forward-roll training
recipe and is opt-in through ``training.residual_freeze``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ResidualBlockFreezeConfig:
    """Describes how the legacy subnetwork is embedded in the widened MLP."""

    old_dims: tuple[int, int, int] = (512, 256, 128)
    hidden_layers: tuple[int, int, int] = (0, 2, 4)
    output_layer: int = 6

    def __post_init__(self) -> None:
        if len(self.old_dims) != 3 or any(dim <= 0 for dim in self.old_dims):
            raise ValueError("training.residual_freeze.old_dims must contain 3 positive ints")


def residual_block_freeze_config_from_training(
    training_cfg: Any,
) -> ResidualBlockFreezeConfig | None:
    """Return the residual freeze config when enabled in ``training_cfg``."""
    raw = getattr(training_cfg, "residual_freeze", None)
    if raw is None or not bool(getattr(raw, "enabled", False)):
        return None
    old_dims_raw = getattr(raw, "old_dims", (512, 256, 128))
    old_dims = tuple(int(x) for x in old_dims_raw)
    if len(old_dims) != 3:
        raise ValueError("training.residual_freeze.old_dims must have 3 entries")
    return ResidualBlockFreezeConfig(old_dims=(old_dims[0], old_dims[1], old_dims[2]))


def _freeze_mask(name: str, param: torch.Tensor, cfg: ResidualBlockFreezeConfig) -> torch.Tensor:
    """Return a bool mask where True means the parameter entry stays frozen."""
    mask = torch.ones_like(param, dtype=torch.bool)
    for layer_idx, old_dim in zip(cfg.hidden_layers, cfg.old_dims, strict=True):
        weight_name = f"mlp.{layer_idx}.weight"
        bias_name = f"mlp.{layer_idx}.bias"
        if name == weight_name:
            if param.ndim != 2 or param.shape[0] <= old_dim:
                raise ValueError(
                    f"{weight_name} shape {tuple(param.shape)} is not a widened layer for old_dim={old_dim}"
                )
            mask = mask.clone()
            mask[old_dim:, :] = False
            return mask
        if name == bias_name:
            if param.ndim != 1 or param.shape[0] <= old_dim:
                raise ValueError(
                    f"{bias_name} shape {tuple(param.shape)} is not a widened layer for old_dim={old_dim}"
                )
            mask = mask.clone()
            mask[old_dim:] = False
            return mask
    out_weight = f"mlp.{cfg.output_layer}.weight"
    if name == out_weight:
        old_in = cfg.old_dims[-1]
        if param.ndim != 2 or param.shape[1] <= old_in:
            raise ValueError(
                f"{out_weight} shape {tuple(param.shape)} is not a widened output for old_in={old_in}"
            )
        mask = mask.clone()
        mask[:, old_in:] = False
        return mask
    # Output bias and distribution/normalizer parameters stay fully frozen.
    return mask


def install_residual_block_freeze(
    algorithm: Any,
    cfg: ResidualBlockFreezeConfig,
) -> dict[str, int]:
    """Freeze the legacy subnetwork element-wise and restore it after each step.

    Must be called after the checkpoint warmstart has been loaded into the
    algorithm so the saved legacy slice reflects the loaded weights.
    """
    actor = algorithm.actor
    masks: dict[str, torch.Tensor] = {}
    saved: dict[str, torch.Tensor] = {}
    frozen = 0
    trainable = 0
    for name, param in actor.named_parameters():
        mask = _freeze_mask(name, param, cfg).to(param.device)
        masks[name] = mask
        saved[name] = param.detach().clone()
        frozen += int(mask.sum().item())
        trainable += int((~mask).sum().item())
        param.register_hook(lambda grad, m=mask: grad.masked_fill(m, 0.0))

    optimizer = algorithm.optimizer
    if getattr(optimizer, "_unilab_residual_freeze_installed", False):
        return {"frozen": frozen, "trainable": trainable}
    original_step = optimizer.step

    def restored_step(*args: Any, **kwargs: Any) -> Any:
        result = original_step(*args, **kwargs)
        with torch.no_grad():
            for name, param in actor.named_parameters():
                mask = masks[name]
                if mask.any():
                    param.data[mask] = saved[name][mask]
        return result

    optimizer.step = restored_step  # type: ignore[method-assign]
    optimizer._unilab_residual_freeze_installed = True  # type: ignore[attr-defined]
    return {"frozen": frozen, "trainable": trainable}

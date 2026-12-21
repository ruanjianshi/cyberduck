"""Build the widened single-MLP PPO warmstart for CyberDuck forward roll.

Expands the PPO v2 single MLP actor from ``512/256/128`` to ``1024/512/256``
(hidden layers duplicated in the first half with small symmetry-breaking noise,
cross blocks zeroed, output new columns zeroed) so the initial forward output is
identical to PPO v2.  The fixed action std is reset to ``0.06`` (log std) and
the observation normalizer count is frozen at ``1e12``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def build(base_path: Path, out_path: Path, seed: int = 0) -> None:
    """Create a widened warmstart checkpoint from a PPO v2 checkpoint."""
    torch.manual_seed(seed)
    ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    src = ckpt["actor_state_dict"]
    sd = {}
    for key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        sd[key] = src[key].clone()
    sd["obs_normalizer.count"] = torch.tensor(1.0e12, dtype=src["obs_normalizer.count"].dtype)

    for idx, old_out in ((0, 512), (2, 256), (4, 128)):
        w = src[f"mlp.{idx}.weight"].float()
        b = src[f"mlp.{idx}.bias"].float()
        noise = torch.randn_like(w) * 0.001
        if idx == 0:
            nw = torch.cat([w, w + noise], dim=0)
            nb = torch.cat([b, b + torch.randn_like(b) * 0.001], dim=0)
        elif idx == 2:
            old_cols = w.shape[1]
            cross_new_cols = torch.zeros(old_out, old_cols)
            nw = torch.cat(
                [torch.cat([w, cross_new_cols], dim=1), torch.cat([w + noise, cross_new_cols], dim=1)],
                dim=0,
            )
            nb = torch.cat([b, b + torch.randn_like(b) * 0.001], dim=0)
        else:
            old_cols = w.shape[1]
            cross_new_cols = torch.zeros(old_out, old_cols)
            nw = torch.cat(
                [torch.cat([w, cross_new_cols], dim=1), torch.cat([w + noise, cross_new_cols], dim=1)],
                dim=0,
            )
            nb = torch.cat([b, b + torch.randn_like(b) * 0.001], dim=0)
        sd[f"mlp.{idx}.weight"] = nw
        sd[f"mlp.{idx}.bias"] = nb

    w_out = src["mlp.6.weight"].float()
    sd["mlp.6.weight"] = torch.cat([w_out, torch.zeros(w_out.shape[0], 128)], dim=1)
    sd["mlp.6.bias"] = src["mlp.6.bias"].float().clone()
    sd["distribution.log_std_param"] = torch.log(torch.full((14,), 0.06))

    ckpt["actor_state_dict"] = sd
    opt = ckpt["optimizer_state_dict"]
    opt["state"] = {}
    for group in opt.get("param_groups", []):
        group["lr"] = 1.0e-4
    ckpt["iter"] = 0
    ckpt["infos"] = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    print(f"saved widened roll warmstart to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--base",
        type=Path,
        default=root
        / "logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_12-50-20_mujoco/model_7600.pt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/warmstart_single_model0.pt",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.base, args.out, args.seed)


if __name__ == "__main__":
    main()

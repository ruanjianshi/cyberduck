"""Training entrypoint of the pi_plus UFO (RoboParty multi-design) task."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from unilab.base.config_adapter import create_env
from unilab.base.process_device import configure_backend_process_device
from unilab.tasks.UFO.algorithms import normalize_algorithm
from unilab.tasks.UFO.config import UFOConfig
from unilab.tasks.UFO.config_utils import build_env_override
from unilab.tasks.UFO.evaluate import main as evaluate_main
from unilab.tasks.UFO.trainer import UFOLearner
from unilab.training import ensure_registries, get_log_root, resolve_run_log_dir
from unilab.training.experiment import write_run_config_snapshot
from unilab.training.seed import apply_configured_training_seed
from unilab.training.tensor_runtime import resolve_recorded_collector_tensor_device
from unilab.utils.checkpoint import get_latest_run, normalize_checkpoint_value
from unilab.utils.device import get_default_device

APP_ALGO_KEYS = frozenset(
    {
        "algo",
        "algo_log_name",
        "load_run",
        "checkpoint",
        "resume",
        "iterations",
        "log_every",
        "ckpt_every",
        "log_backend",
    }
)


def build_learner_config(cfg: DictConfig) -> UFOConfig:
    raw = OmegaConf.to_container(cfg.algo, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("cfg.algo must resolve to a mapping")
    normalized = normalize_algorithm(str(raw.get("algorithm", "fb")))
    raw["algorithm"] = normalized
    names = {field.name for field in fields(UFOConfig)}
    unknown = sorted(str(key) for key in set(raw) - names - APP_ALGO_KEYS)
    if unknown:
        raise ValueError(f"Unknown algo keys {unknown}; see UFOConfig and {sorted(APP_ALGO_KEYS)}")
    values = {name: raw[name] for name in names if name in raw}
    if "relabel_ratio" in values and values["relabel_ratio"] is not None:
        values["relabel_ratio"] = float(values["relabel_ratio"])
    return UFOConfig(**values)


def build_run_config(cfg: DictConfig) -> Any:
    from unilab.tasks.UFO.config import RunConfig

    return RunConfig(
        iterations=int(cfg.algo.iterations),
        log_every=int(cfg.algo.log_every),
        checkpoint_every=int(cfg.algo.ckpt_every),
    )


def resolve_ufo_checkpoint(cfg: DictConfig) -> Path:
    root_dir = Path.cwd()
    task_log_root: Path = get_log_root(root_dir, cfg) / str(cfg.training.task_name)
    selected_run = str(cfg.algo.load_run)
    run_dir: Path | None
    if selected_run == "-1":
        run_dir = get_latest_run(task_log_root)
    else:
        candidate = Path(selected_run).expanduser()
        if not candidate.exists():
            candidate = task_log_root / selected_run
        run_dir = candidate
    if run_dir is None:
        raise FileNotFoundError(f"No UFO run found under {task_log_root}")
    if run_dir.is_file():
        return run_dir
    if not run_dir.is_dir():
        raise FileNotFoundError(f"UFO run does not exist: {run_dir}")
    checkpoint: str | None = normalize_checkpoint_value(
        OmegaConf.select(cfg, "algo.checkpoint", default=-1)
    )
    if checkpoint is None:
        path = run_dir / "last.pt"
    elif checkpoint.isdigit():
        path = run_dir / f"ckpt_{int(checkpoint):06d}.pt"
    else:
        path = run_dir / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"UFO checkpoint does not exist: {path}")
    return path


def _close_env(env: Any) -> None:
    env.close()
    env.backend.close()


def main(cfg: DictConfig) -> None:
    ensure_registries()
    if bool(OmegaConf.select(cfg, "training.play_only", default=False)):
        checkpoint_path = resolve_ufo_checkpoint(cfg)
        evaluate_args = [
            "--ckpt",
            str(checkpoint_path),
            "--backend",
            str(cfg.training.sim_backend),
        ]
        configured_device = OmegaConf.select(cfg, "training.device", default=None)
        if configured_device:
            evaluate_args.extend(
                ["--device", str(configured_device), "--policy_device", str(configured_device)]
            )
        evaluate_main(evaluate_args)
        return

    learner_config = build_learner_config(cfg)
    run = build_run_config(cfg)
    seed_info = apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    configured_device = OmegaConf.select(cfg, "training.device", default=None)
    device = str(configured_device) if configured_device else get_default_device()
    bound_device = configure_backend_process_device(str(cfg.training.sim_backend), device)
    if bound_device is not None:
        device = bound_device
    checkpoint = resolve_ufo_checkpoint(cfg) if cfg.algo.resume else None
    env_override = build_env_override(cfg, eval_mode=False, learner_device=str(device))
    if checkpoint is not None:
        log_dir = checkpoint.parent
    else:
        log_dir = Path(resolve_run_log_dir(cfg))
        write_run_config_snapshot(
            log_dir,
            run_metadata={
                "algo": "ufo",
                "design": learner_config.algorithm,
                "task": str(cfg.training.task_name),
                "sim_backend": str(cfg.training.sim_backend),
                "device": str(device),
                "collector_tensor_device": resolve_recorded_collector_tensor_device(
                    str(cfg.training.sim_backend), env_override
                ),
                "seed": seed_info.to_dict(),
            },
            full_cfg=cfg,
        )
    (log_dir / "args.json").write_text(
        json.dumps(asdict(learner_config), indent=2), encoding="utf-8"
    )

    env = None
    learner = None
    try:
        env = create_env(
            cfg,
            num_envs=int(cfg.algo.num_envs),
            env_cfg_override=env_override,
        )
        learner = UFOLearner(
            env,
            learner_config,
            log_dir,
            device=str(device),
            seed=int(cfg.algo.seed),
        )
        summary = learner.train(run=run, resume=checkpoint)
        print(json.dumps(summary, indent=2))
    finally:
        if learner is not None:
            learner.close()
        if env is not None:
            _close_env(env)


@hydra.main(version_base="1.3", config_path="../conf/ufo", config_name="config")
def hydra_main(cfg: DictConfig) -> None:
    main(cfg)


if __name__ == "__main__":
    hydra_main()

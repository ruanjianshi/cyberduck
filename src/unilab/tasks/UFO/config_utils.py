"""Shared Hydra configuration and environment-override helpers for pi_plus UFO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.process_device import apply_collector_tensor_device_override
from unilab.tasks.supermimic.asset_paths import resolve_mjcf_path, resolve_scene_path
from unilab.training.tensor_runtime import select_collector_tensor_device

CONF_DIR = Path(__file__).resolve().parents[2] / "conf" / "ufo"


def build_env_override(
    cfg: DictConfig, *, eval_mode: bool = False, learner_device: str | None = None
) -> dict[str, Any]:
    """Build the task env override and resolve the pi_plus asset paths."""
    override: dict[str, Any] = EnvConfigAdapter(
        cfg, root_dir=Path.cwd()
    ).build_task_env_cfg_override()
    scene = dict(override["scene"])
    scene["model_file"] = resolve_scene_path(scene["model_file"])
    override["scene"] = scene
    commands = dict(override["commands"])
    motion = dict(commands["motion"])
    motion["mjcf_path"] = resolve_mjcf_path(motion["mjcf_path"])
    commands["motion"] = motion
    override["commands"] = commands
    override = apply_collector_tensor_device_override(
        override,
        str(cfg.training.sim_backend),
        collector_tensor_device=select_collector_tensor_device(cfg),
        learner_device=learner_device,
    )
    if eval_mode:
        motion["eval_mode"] = True
        motion["obs_noise"] = False
        override["auto_reset"] = False
    return override


def motion_count(cfg: DictConfig) -> int:
    """Return the number of clips in the configured reference motion library."""
    files = OmegaConf.select(cfg, "env.commands.motion.motion_files")
    if files is None or len(files) == 0:
        raise ValueError("UFO requires a nonempty motion library")
    return len(files)


__all__ = ["CONF_DIR", "build_env_override", "motion_count"]

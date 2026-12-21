"""pi_plus UFO Manager-Based environment factory."""

from __future__ import annotations

from dataclasses import replace

from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.cpu_runtime import apply_cpu_confinement
from unilab.base.entity import EntityCfg
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

from .robot import COLLISION_GEOM_NAMES

SUPPORTED_BACKENDS = ("mjwarp", "mujoco", "motrix")


def make_ufo_env(
    cfg: ManagerBasedRlEnvCfg,
    num_envs: int = 1,
    backend_type: str = "mujoco",
) -> ManagerBasedRlEnv:
    """Construct the UFO pi_plus task through the public backend factory."""
    if backend_type not in SUPPORTED_BACKENDS:
        supported = ", ".join(repr(backend) for backend in SUPPORTED_BACKENDS)
        raise ValueError(f"make_ufo_env supports backends {supported}; got {backend_type!r}")
    if not isinstance(cfg, ManagerBasedRlEnvCfg):
        raise TypeError("make_ufo_env expected ManagerBasedRlEnvCfg")
    assert cfg.scene is not None
    robot_cfg = cfg.scene.entities["robot"]
    if not isinstance(robot_cfg, EntityCfg):
        raise TypeError("UFO robot scene entity must be an EntityCfg")
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
        raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
    if robot_cfg.root_body_name is None:
        raise ValueError("UFO requires robot.root_body_name")
    if robot_cfg.geom_names is None:
        cfg.scene.entities["robot"] = replace(robot_cfg, geom_names=COLLISION_GEOM_NAMES)
    cfg.validate()
    if cfg.fixed_model_variants is not None:
        raise ValueError("UFO does not support fixed model variants")
    apply_cpu_confinement(cfg.cpu_ids)
    backend = create_backend(
        backend_type,
        cfg.scene,
        num_envs,
        cfg.sim_dt,
        body_state_required=True,
        base_name=robot_cfg.root_body_name,
        **env_backend_kwargs(cfg),
    )
    try:
        return ManagerBasedRlEnv(cfg, backend, num_envs)
    except Exception:
        backend.cleanup_scene_assets()
        raise


__all__ = ["SUPPORTED_BACKENDS", "make_ufo_env"]

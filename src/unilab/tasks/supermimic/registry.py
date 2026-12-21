"""Register the pi_plus SuperMimic task with UniLab."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg

from .env import SUPPORTED_BACKENDS, make_supermimic_env

TASK_NAME = "PiPlusSuperMimic"

registry.register_env_config(TASK_NAME, ManagerBasedRlEnvCfg)
for _backend in SUPPORTED_BACKENDS:
    registry.register_env(TASK_NAME, make_supermimic_env, sim_backend=_backend)

__all__ = ["TASK_NAME"]

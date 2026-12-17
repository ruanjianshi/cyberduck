"""Manager-Based CyberDuck task registrations.

CyberDuck V2 is the lab's re-development of the open MicroDuck duck biped:
15 servos (4 per leg + 4 head + mouth), with each ankle driving two belt-coupled
roller wheels. Every CyberDuck task shares one observation/action contract so
policies can be hot-swapped between tasks; the contracts are documented in
``conf/ppo/task/cyberduck_stand_flat/base.yaml``.
"""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

# Only tasks with an owner YAML under conf/ppo/task/cyberduck_* are registered;
# the planned recovery / roll / omni skills join this tuple together with their
# config, so the registry never advertises a task the config tree cannot build.
CYBERDUCK_SKILL_TASKS = (
    "CyberDuckStandFlat",
    "CyberDuckDriveFlat",
    "CyberDuckSideStepFlat",
    "CyberDuckStandUpFlat",
    "CyberDuckRollFlat",
)

for _task_name in CYBERDUCK_SKILL_TASKS:
    registry.register_env_config(_task_name, ManagerBasedRlEnvCfg)
    registry.register_env(_task_name, make_manager_based_rl_env, sim_backend="mujoco")

__all__ = ["CYBERDUCK_SKILL_TASKS"]

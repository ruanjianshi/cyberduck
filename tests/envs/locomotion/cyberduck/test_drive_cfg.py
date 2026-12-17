"""Contract tests for the CyberDuck omni-directional velocity task.

The walk task must keep the stand task's observation/action contract (policy
hot-swap) while exposing a non-zero twist command and leaving the ankle wheels
out of the velocity penalty.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.registry import ensure_registries

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
_TASK = "CyberDuckDriveFlat"


def _compose(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides)


def test_owner_yaml_declares_the_omni_velocity_task() -> None:
    cfg = _compose(["task=cyberduck_drive_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    assert cfg.training.sim_backend == "mujoco"
    ranges = cfg.env.commands.twist.ranges
    assert list(ranges.lin_vel_x) == [-0.5, 0.7]
    # Lateral is a stepping skill: narrow the stance, shift weight, step.
    assert list(ranges.lin_vel_y) == [0.0, 0.0]
    assert list(ranges.ang_vel_z) == [-1.0, 1.0]
    assert cfg.env.commands.twist.rel_standing_envs == pytest.approx(0.1)

    tracking = cfg.reward.tracking_ang_vel
    assert tracking.weight == pytest.approx(2.0)
    assert tracking.params.std == pytest.approx(0.5)
    posture_std = cfg.reward.posture.params.std
    assert posture_std["l_hip_yaw_joint|r_hip_yaw_joint"] == pytest.approx(0.30)
    assert posture_std["l_hip_roll_joint|r_hip_roll_joint"] == pytest.approx(0.35)
    # Side-stepping must be allowed to roll the body onto the stance foot.
    assert cfg.reward.upright.weight == pytest.approx(0.6)
    assert cfg.reward.upright.params.std == pytest.approx(0.30)


def test_walk_keeps_the_stand_contract() -> None:
    stand = _compose(["task=cyberduck_stand_flat/mujoco"])
    walk = _compose(["task=cyberduck_drive_flat/mujoco"])

    assert list(walk.env.actions.joint_pos.actuator_names) == list(
        stand.env.actions.joint_pos.actuator_names
    )
    assert list(walk.env.actions.wheel_vel.actuator_names) == ["l_ankle_joint", "r_ankle_joint"]
    assert list(walk.env.observations.policy.terms) == list(stand.env.observations.policy.terms)
    assert list(walk.env.observations.critic.terms) == list(stand.env.observations.critic.terms)


def test_wheel_velocity_is_not_penalized() -> None:
    cfg = _compose(["task=cyberduck_drive_flat/mujoco"])

    joints = list(cfg.reward.joint_vel.params.asset_cfg.joint_names)
    assert len(joints) == 12
    assert not [name for name in joints if "ankle" in name]


@pytest.mark.slow
def test_runtime_env_builds_with_the_walk_commands() -> None:
    pytest.importorskip("mujoco", reason="mujoco not installed")
    ensure_registries()

    cfg = _compose(["task=cyberduck_drive_flat/mujoco"])
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=2, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (14,)
        obs, _ = env.reset()
        assert obs["obs"].shape == (2, 59)
        assert obs["critic"].shape == (2, 62)
    finally:
        env.close()

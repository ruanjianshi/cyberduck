"""Contract tests for the CyberDuck fall-recovery (stand-up) task."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.registry import ensure_registries

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
_TASK = "CyberDuckStandUpFlat"


def _compose(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides)


def test_standup_declares_14d_action_and_zero_commands() -> None:
    cfg = _compose(["task=cyberduck_standup_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    ranges = cfg.env.commands.twist.ranges
    assert list(ranges.lin_vel_x) == [0.0, 0.0]
    assert list(ranges.lin_vel_y) == [0.0, 0.0]
    assert list(ranges.ang_vel_z) == [0.0, 0.0]
    # Official 14-D action contract: 12 joint-position + 2 wheel velocity.
    assert len(cfg.env.actions.joint_pos.actuator_names) == 12
    assert list(cfg.env.actions.wheel_vel.actuator_names) == ["l_ankle_joint", "r_ankle_joint"]
    assert cfg.algo.max_iterations == 2000
    assert cfg.algo.num_envs == 512
    assert cfg.algo.save_interval == 500
    assert cfg.algo.load_run == "warmstart_single_hybrid/model_0.pt"
    assert cfg.algo.actor.distribution_cfg.init_std == pytest.approx(0.08)
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(1.0e-3)
    assert cfg.env.max_episode_seconds == pytest.approx(10.0)


def test_standup_reward_and_fallen_reset() -> None:
    cfg = _compose(["task=cyberduck_standup_flat/mujoco"])

    assert cfg.reward.tracking_lin_vel.weight == pytest.approx(0.0)
    assert cfg.reward.tracking_ang_vel.weight == pytest.approx(0.0)
    assert cfg.reward.upright.weight == pytest.approx(1.0)
    assert cfg.reward.upright.params.std == pytest.approx(0.8)
    assert cfg.reward.posture.weight == pytest.approx(1.0)
    assert cfg.reward.joint_deviation_l2.weight == pytest.approx(-20.0)
    assert str(cfg.reward.joint_deviation_l2.func).endswith("CyberDuckJointDeviationL2")
    assert cfg.reward.four_wheel_contact.weight == pytest.approx(8.0)
    assert str(cfg.reward.four_wheel_contact.func).endswith("CyberDuckFourWheelContact")
    assert list(cfg.reward.four_wheel_contact.params.contact_sensors) == [
        "l_roller_front_contact",
        "l_roller_back_contact",
        "r_roller_front_contact",
        "r_roller_back_contact",
    ]
    assert cfg.reward.base_height.weight == pytest.approx(-100.0)
    assert cfg.reward.base_height.params.target_height == pytest.approx(0.2196)
    assert cfg.reward.rise.weight == pytest.approx(3.0)
    assert str(cfg.reward.rise.func).endswith("CyberDuckHeightProgress")
    assert cfg.reward.rise.params.min_height == pytest.approx(0.10)
    assert cfg.reward.rise.params.target_height == pytest.approx(0.2196)
    assert cfg.reward.rise.params.tilt_std == pytest.approx(0.50)
    assert cfg.reward.standing.weight == pytest.approx(15.0)
    assert cfg.reward.standing.params.min_height == pytest.approx(0.20)
    assert cfg.reward.standing.params.max_tilt == pytest.approx(0.25)
    assert list(cfg.reward.standing.params.contact_sensors) == [
        "l_roller_front_contact",
        "l_roller_back_contact",
        "r_roller_front_contact",
        "r_roller_back_contact",
    ]
    assert cfg.reward.standing.params.posture_std == pytest.approx(0.20)
    assert cfg.reward.action_rate.weight == pytest.approx(-0.02)
    assert cfg.reward.joint_vel.weight == pytest.approx(-0.0005)
    assert cfg.reward.wheel_vel.weight == pytest.approx(-0.02)
    assert cfg.reward.planar_speed.weight == pytest.approx(-3.0)
    assert str(cfg.reward.planar_speed.func).endswith("CyberDuckPlanarSpeedPenalty")
    assert cfg.reward.yaw_rate.weight == pytest.approx(-0.3)
    assert cfg.reward.position_drift.weight == pytest.approx(-20.0)
    assert str(cfg.reward.position_drift.func).endswith("CyberDuckStartDriftPenalty")
    clip = cfg.env.actions.wheel_vel.clip
    assert list(clip["l_ankle_joint|r_ankle_joint"]) == [-10.0, 10.0]
    # A fall is the starting state: neither orientation nor height terminates.
    assert cfg.env.terminations.bad_orientation is None
    assert cfg.env.terminations.root_height is None
    assert cfg.env.terminations.time_out is not None
    event = cfg.env.events.fallen_reset
    assert str(event.func).endswith("CyberDuckFallenReset")
    assert list(event.params.height_range) == [0.20, 0.26]
    assert event.params.joint_offset == pytest.approx(0.30)
    assert event.params.tilt_max == pytest.approx(3.141592653589793)
    assert event.params.ground_clearance == pytest.approx(0.003)
    stages = cfg.env.curriculum.fall_difficulty.params.stages
    assert cfg.env.curriculum.fall_difficulty.params.event_name == "fallen_reset"
    assert len(stages) == 1
    assert stages[0].step == 0 and stages[0].params.tilt_max == pytest.approx(3.141592653589793)
    assert stages[0].params.joint_offset == pytest.approx(0.30)


@pytest.mark.slow
def test_runtime_env_builds_and_starts_fallen() -> None:
    pytest.importorskip("mujoco", reason="mujoco not installed")
    ensure_registries()

    cfg = _compose(["task=cyberduck_standup_flat/mujoco"])
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=4, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (14,)
        obs, _ = env.reset()
        assert obs["obs"].shape == (4, 59)
        assert obs["critic"].shape == (4, 62)
        data = env.scene["robot"].data
        heights = np.array(data._host_root_link_pos_w, copy=True)[:, 2]
        # Continuation configs start directly at full-flip difficulty; the FK
        # reset lifts every sampled pose just above the floor (no penetration).
        assert float(heights.min()) > 0.02
        assert float(heights.max()) < 0.32
        zero = torch.zeros(4, 14)
        env.step(zero)
        lin_vel = np.array(data._host_root_link_lin_vel_w, copy=True).reshape(4, 3)
        speeds = np.linalg.norm(lin_vel, axis=-1)
        assert float(speeds.max()) < 1.0, "reset must not eject the robot"
    finally:
        env.close()

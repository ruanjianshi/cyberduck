"""Contract tests for the CyberDuck side-step task and its analytic teacher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.registry import ensure_registries
from unilab.tasks.locomotion.cyberduck.reference import side_step_reference_action

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
_TASK = "CyberDuckSideStepFlat"


def _compose(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides)


def test_side_step_declares_lateral_only_commands() -> None:
    cfg = _compose(["task=cyberduck_side_step_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    ranges = cfg.env.commands.twist.ranges
    assert list(ranges.lin_vel_x) == [0.0, 0.0]
    assert list(ranges.lin_vel_y) == [-0.08, 0.08]
    assert list(ranges.ang_vel_z) == [0.0, 0.0]
    assert cfg.algo.max_iterations == 27000
    assert cfg.algo.num_envs == 512
    assert cfg.algo.save_interval == 500
    assert cfg.algo.load_run == "warmstart_leg10_stand/model_1499.pt"
    # Gait discovery needs exploration wider than the stand-tuned default.
    assert cfg.algo.actor.distribution_cfg.init_std == pytest.approx(0.5)
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(3.0e-3)


def test_goal_only_reward_and_no_fall_termination() -> None:
    """Only the goal is given: upright progress pays, falls no longer end episodes."""
    cfg = _compose(["task=cyberduck_side_step_flat/mujoco"])

    assert cfg.reward.lateral_progress.weight == pytest.approx(500.0)
    assert cfg.reward.lateral_progress.params.time_constant == pytest.approx(0.6)
    assert cfg.reward.lateral_progress.params.max_tilt == pytest.approx(0.5)
    assert cfg.reward.lateral_progress.params.max_speed == pytest.approx(0.20)
    assert cfg.reward.lateral_progress.params.forward_speed_std == pytest.approx(0.30)
    assert cfg.reward.lateral_progress.params.yaw_rate_std == pytest.approx(0.30)
    assert cfg.reward.tracking_lin_vel.weight == pytest.approx(0.0)
    # A positive exp kernel at the zero yaw command would pay standing still
    # (weight 2.0 -> 0.04/step), far more than side-stepping. The zero command
    # components are enforced by bounded penalties instead.
    assert cfg.reward.tracking_ang_vel.weight == pytest.approx(0.0)
    assert cfg.reward.forward_speed.weight == pytest.approx(-0.05)
    assert cfg.reward.forward_speed.params.axis == 0
    assert cfg.reward.forward_speed.params.std == pytest.approx(0.25)
    assert cfg.reward.heading_drift.weight == pytest.approx(-0.5)
    assert cfg.reward.yaw_rate.weight == pytest.approx(-0.15)
    assert cfg.reward.yaw_rate.params.axis == 2
    assert cfg.reward.yaw_rate.params.std == pytest.approx(0.25)
    assert cfg.reward.phase_swing.weight == pytest.approx(1.0)
    assert cfg.reward.phase_stride.weight == pytest.approx(0.0)
    assert cfg.reward.phase_stride.params.clearance_gain == pytest.approx(0.5)
    assert cfg.reward.phase_stride.params.step_gain == pytest.approx(0.5)
    assert cfg.reward.fall_penalty.weight == pytest.approx(-25.0)
    assert cfg.reward.phase_swing.params.clock_command_name == "body_pose"
    assert cfg.reward.phase_swing.params.max_air_time == pytest.approx(0.25)
    assert cfg.reward.phase_swing.params.stance_penalty == pytest.approx(0.25)
    assert cfg.reward.phase_swing.params.min_swing_hip_action == pytest.approx(0.3)
    assert cfg.reward.phase_swing.params.yaw_rate_limit == pytest.approx(0.3)
    assert cfg.reward.phase_placement.weight == pytest.approx(0.0)
    assert cfg.reward.phase_placement.params.min_air_time == pytest.approx(0.06)
    assert cfg.reward.phase_placement.params.step_target == pytest.approx(0.015)
    assert len(cfg.env.actions.joint_pos.actuator_names) == 8
    assert list(cfg.env.actions.wheel_vel.actuator_names) == ["l_ankle_joint", "r_ankle_joint"]
    assert {
        cfg.env.observations.policy.terms.actions["func"],
        cfg.env.observations.critic.terms.actions["func"],
    } == {"unilab.tasks.locomotion.cyberduck.manager_terms.CyberDuckPaddedAction"}
    assert str(cfg.env.commands.body_pose._target_).endswith("CyberDuckSkillClockCommandCfg")
    assert cfg.reward.flat_orientation.weight == pytest.approx(-1.0)
    assert cfg.reward.wheel_vel.weight == pytest.approx(-0.02)
    assert list(cfg.reward.wheel_vel.params.asset_cfg.joint_names) == [
        "l_ankle_joint",
        "r_ankle_joint",
    ]
    assert cfg.reward.upright.weight == pytest.approx(0.02)
    assert cfg.reward.base_height.weight == pytest.approx(-20.0)
    assert cfg.reward.posture.weight == pytest.approx(0.0)
    assert cfg.reward.alive.weight == pytest.approx(0.0)
    assert cfg.env.terminations.bad_orientation is None
    # Low-root termination only: it kills lying states without ending honest
    # stepping attempts.
    assert cfg.env.terminations.root_height.params.minimum_height == pytest.approx(0.12)
    assert cfg.env.terminations.time_out is not None


def test_teacher_action_is_antisymmetric_and_finite() -> None:
    twist = torch.tensor([[0.0, 0.08, 0.0], [0.0, -0.08, 0.0]])
    clock = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    action = side_step_reference_action(twist, clock)
    assert action.shape == (2, 14)
    assert torch.isfinite(action).all()
    assert action.abs().sum() > 0.0
    # Mirrored commands produce mirrored steering; the swing legs swap roles.
    assert action[0, 0] == pytest.approx(-action[1, 0])
    assert action[0, 2].abs() > 0.0 and action[1, 2] == pytest.approx(0.0)
    assert action[1, 10].abs() > 0.0 and action[0, 10] == pytest.approx(0.0)


@pytest.mark.slow
def test_runtime_env_builds_for_side_step() -> None:
    pytest.importorskip("mujoco", reason="mujoco not installed")
    ensure_registries()

    cfg = _compose(["task=cyberduck_side_step_flat/mujoco"])
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=2, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (14,)
        obs, _ = env.reset()
        assert obs["obs"].shape == (2, 59)
        assert obs["critic"].shape == (2, 62)
    finally:
        env.close()

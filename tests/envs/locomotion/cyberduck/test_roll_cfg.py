"""Contract tests for the CyberDuck forward-roll (roulade) task."""

from __future__ import annotations

import math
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
_TASK = "CyberDuckRollFlat"


def _compose(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides)


def test_roll_declares_shared_contract_and_roulade_budget() -> None:
    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    assert cfg.env.max_episode_seconds == pytest.approx(6.0)
    assert cfg.algo.max_iterations == 16000
    assert cfg.algo.num_envs == 512
    assert cfg.algo.save_interval == 250
    assert cfg.algo.load_run == "warmstart_roll_v34/model_0.pt"
    assert cfg.algo.actor.distribution_cfg.init_std == pytest.approx(1.0)
    assert cfg.algo.algorithm.learning_rate == pytest.approx(1.0e-4)
    assert cfg.algo.algorithm.schedule == "fixed"
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(0.01)
    # Shared CyberDuck action contract: 12 joint positions + 2 wheel velocities.
    assert len(cfg.env.actions.joint_pos.actuator_names) == 12
    assert list(cfg.env.actions.wheel_vel.actuator_names) == ["l_ankle_joint", "r_ankle_joint"]
    ranges = cfg.env.commands.twist.ranges
    assert list(ranges.lin_vel_x) == [0.0, 0.0]
    assert list(ranges.lin_vel_y) == [0.0, 0.0]
    assert list(ranges.ang_vel_z) == [0.0, 0.0]


def test_roll_reward_set_matches_official_roulade_design() -> None:
    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])

    # Walking / upright blockers removed.
    for name in ("tracking_lin_vel", "tracking_ang_vel", "upright", "posture", "base_height", "joint_vel", "alive"):
        assert cfg.reward[name].weight == pytest.approx(0.0)
    assert cfg.reward.action_rate.weight == pytest.approx(-0.1)
    assert cfg.reward.roulade_progress.weight == pytest.approx(8.0)
    assert str(cfg.reward.roulade_progress.func).endswith("CyberDuckRollProgress")
    assert cfg.reward.roulade_progress.params.target_angle == pytest.approx(2 * math.pi)
    assert cfg.reward.roulade_progress.params.max_paid_rate == pytest.approx(5.0)
    assert cfg.reward.roulade_progress_boost.weight == pytest.approx(16.0)
    assert cfg.reward.roulade_progress_boost.params.boost_lo == pytest.approx(math.radians(120.0))
    assert cfg.reward.roulade_overspeed.weight == pytest.approx(-0.1)
    assert cfg.reward.roulade_overspeed.params.omega_max == pytest.approx(7.0)
    assert cfg.reward.roulade_head_pivot.weight == pytest.approx(0.5)
    assert cfg.reward.roulade_head_tuck.weight == pytest.approx(0.75)
    assert cfg.reward.roulade_head_action.weight == pytest.approx(-0.001)
    assert cfg.reward.roulade_wheel_assist.weight == pytest.approx(0.8)
    assert cfg.reward.roulade_wheel_assist.params.target_action == pytest.approx(1.5)
    assert cfg.reward.roulade_wheel_assist.params.sigma == pytest.approx(1.5)
    assert cfg.reward.roulade_wheel_assist.params.angle_hi == pytest.approx(math.radians(340.0))
    assert cfg.reward.roulade_wheel_assist.params.rate_norm == pytest.approx(0.2)
    assert "roulade_symmetry" not in cfg.reward
    assert cfg.reward.roulade_head_contact_after_roll.weight == pytest.approx(-2.0)
    assert cfg.reward.roulade_wheel_contact_after_roll.weight == pytest.approx(2.0)
    assert cfg.reward.roulade_landing_composite.weight == pytest.approx(4.0)
    assert cfg.reward.roulade_landing_composite.params.target_height == pytest.approx(0.2196)
    assert cfg.reward.roulade_landing_composite.params.gate_lo == pytest.approx(math.radians(260.0))
    assert cfg.reward.roulade_upright_after_roll.weight == pytest.approx(1.5)
    assert cfg.reward.roulade_height_after_roll.weight == pytest.approx(1.0)
    assert cfg.reward.roulade_landing_sharp.weight == pytest.approx(2.0)
    assert cfg.reward.roulade_stand_tax.weight == pytest.approx(5.0)
    assert cfg.reward.roulade_rise_velocity.weight == pytest.approx(0.75)
    assert cfg.reward.roulade_rise_velocity.params.gate_lo == pytest.approx(math.radians(180.0))
    assert cfg.reward.roulade_sagittal.weight == pytest.approx(-0.1)
    assert cfg.reward.roulade_alignment.weight == pytest.approx(-1.0)
    assert cfg.reward.roulade_lateral_vel.weight == pytest.approx(-0.5)
    assert cfg.reward.roulade_flatness.weight == pytest.approx(-0.5)
    for removed in ("roulade_teacher_match", "roulade_return_upright", "roulade_yaw_spin"):
        assert removed not in cfg.reward
    assert cfg.reward.arrival_damping.weight == pytest.approx(0.0)
    assert cfg.reward.gentle_landing.weight == pytest.approx(0.002)
    # No phase clock / reference command: command slots are zero-padded.
    assert "roll_phase" not in cfg.env.commands
    assert all(float(r[1]) == 0.0 for r in cfg.env.commands.body_pose.ranges)


def test_roll_reset_termination_and_curricula() -> None:
    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])

    assert cfg.env.terminations.bad_orientation is None
    assert cfg.env.terminations.root_height is None
    assert cfg.env.terminations.time_out is not None
    assert str(cfg.env.terminations.nan_state.func).endswith("nan_detection")
    event = cfg.env.events.roll_reset
    assert str(event.func).endswith("CyberDuckRollReset")
    assert event.params.standing_prob == pytest.approx(0.5)
    assert event.params.midroll_prob == pytest.approx(0.5)
    assert event.params.standing_tilt_max == pytest.approx(math.radians(5.0))
    assert event.params.standing_pitch_forward_max == pytest.approx(0.0)
    assert event.params.standing_pitch_back_max == pytest.approx(0.0)
    assert list(event.params.standing_omega_range) == [0.0, 0.0]
    assert list(event.params.standing_tuck_factor_range) == [0.0, 0.0]
    assert list(event.params.forward_vel_range) == [0.0, 0.0]
    assert event.params.roll_limit == pytest.approx(math.radians(5.0))
    assert event.params.joint_noise_std == pytest.approx(0.08)
    assert event.params.midroll_pitch_min == pytest.approx(math.radians(50.0))
    assert event.params.midroll_pitch_max == pytest.approx(math.radians(340.0))
    assert list(event.params.midroll_omega_range) == [0.0, 3.0]
    assert event.params.ground_clearance == pytest.approx(0.003)
    assert event.params.tuck_overrides["l_hip_pitch_joint"] == pytest.approx(1.45)
    assert event.params.tuck_overrides["neck_pitch_joint"] == pytest.approx(-0.6)
    mix = cfg.env.curriculum.roulade_spawn_mix
    assert str(mix.func).endswith("event_curriculum")
    assert mix.params.event_name == "roll_reset"
    stages = mix.params.stages
    assert [s.step for s in stages] == [0]
    assert [(s.params.standing_prob, s.params.midroll_prob) for s in stages] == [(1.0, 0.0)]
    assert "standing_lean_ramp" not in cfg.env.curriculum
    ar = cfg.env.curriculum.action_rate_weight.params.stages
    assert [(s.step, s.weight) for s in ar] == [(0, -0.1), (36000, -0.2), (72000, -0.4)]
    ad = cfg.env.curriculum.arrival_damping_weight.params.stages
    assert [(s.step, s.weight) for s in ad] == [(0, 0.0), (60000, -0.025), (84000, -0.05)]
    gl = cfg.env.curriculum.gentle_landing_weight.params.stages
    assert [(s.step, s.weight) for s in gl] == [(0, 0.002), (60000, 0.005)]


@pytest.mark.slow
def test_runtime_env_builds_and_roll_reset_states() -> None:
    pytest.importorskip("mujoco", reason="mujoco not installed")
    ensure_registries()

    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])
    # Force the nominal upright standing start for the smoke test and drop the
    # spawn-mix curriculum so it cannot reinstate mid-roll spawns.
    from omegaconf import OmegaConf

    OmegaConf.set_struct(cfg, False)
    del cfg.env.curriculum["roulade_spawn_mix"]
    if "standing_lean_ramp" in cfg.env.curriculum:
        del cfg.env.curriculum["standing_lean_ramp"]
    params = cfg.env.events.roll_reset.params
    params.standing_prob = 1.0
    params.midroll_prob = 0.0
    params.standing_tilt_max = 0.0
    params.roll_limit = 0.0
    params.joint_noise_std = 0.0
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=8, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (14,)
        obs, _ = env.reset()
        assert obs["obs"].shape == (8, 59)
        assert obs["critic"].shape == (8, 62)
        data = env.scene["robot"].data
        heights = np.array(data._host_root_link_pos_w, copy=True)[:, 2]
        assert float(heights.min()) > 0.02
        assert float(heights.max()) < 0.38
        state = env._cyberduck_roll_state
        accum = state["accum"].numpy()
        latch = state["head_latch"].numpy()
        # Nominal upright HOME start: no pre-wound accumulator, no head latch.
        assert np.isfinite(accum).all()
        assert float(np.abs(accum).max()) == pytest.approx(0.0)
        assert not bool(latch.any())
        assert float(heights.mean()) == pytest.approx(0.221, abs=0.02)
        zero = torch.zeros(8, 14)
        out = env.step(zero)
        assert torch.isfinite(out.reward).all()
        assert not bool(out.terminated.any())
        lin_vel = np.array(data._host_root_link_lin_vel_w, copy=True).reshape(8, 3)
        assert float(np.linalg.norm(lin_vel, axis=-1).max()) < 1.0
    finally:
        env.close()

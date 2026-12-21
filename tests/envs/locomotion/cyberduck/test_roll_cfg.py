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


def test_roll_declares_shared_contract_and_single_mlp_ppo_budget() -> None:
    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    assert cfg.env.max_episode_seconds == pytest.approx(6.0)
    assert cfg.algo.max_iterations == 10000
    assert cfg.algo.num_envs == 512
    assert cfg.algo.save_interval == 50
    assert cfg.algo.load_run == "roll_repro/warmstart_single_model0.pt"
    assert list(cfg.algo.actor.hidden_dims) == [1024, 512, 256]
    assert cfg.algo.actor.distribution_cfg.init_std == pytest.approx(0.06)
    assert cfg.algo.actor.distribution_cfg.std_type == "log"
    assert cfg.algo.algorithm.learning_rate == pytest.approx(1.0e-4)
    assert cfg.algo.algorithm.schedule == "fixed"
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(0.0)
    assert cfg.algo.algorithm.gamma == pytest.approx(0.0)
    assert cfg.algo.algorithm.lam == pytest.approx(0.0)
    assert cfg.training.residual_freeze.enabled is True
    assert list(cfg.training.residual_freeze.old_dims) == [512, 256, 128]
    # Shared CyberDuck action contract: 12 joint positions + 2 wheel velocities.
    assert len(cfg.env.actions.joint_pos.actuator_names) == 12
    assert list(cfg.env.actions.wheel_vel.actuator_names) == ["l_ankle_joint", "r_ankle_joint"]
    ranges = cfg.env.commands.twist.ranges
    assert list(ranges.lin_vel_x) == [0.0, 0.0]
    assert list(ranges.lin_vel_y) == [0.0, 0.0]
    assert list(ranges.ang_vel_z) == [0.0, 0.0]
    assert list(cfg.env.commands.roll_phase.resampling_time_range) == [1000.0, 1000.0]
    assert cfg.env.commands.roll_phase.total_steps == pytest.approx(120.0)


def test_roll_reward_set_matches_single_mlp_teacher_recipe() -> None:
    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])

    nonzero = {
        name: float(term.get("weight", 0.0))
        for name, term in cfg.reward.items()
        if float(term.get("weight", 0.0)) != 0.0
    }
    assert nonzero == {
        "roulade_hybrid_teacher": 200.0,
        "roulade_post_completion_action": -100.0,
    }
    teacher = cfg.reward.roulade_hybrid_teacher
    assert str(teacher.func).endswith("CyberDuckRollHybridTeacherAnchorReward")
    assert teacher.params.t1_steps == pytest.approx(32.0)
    assert teacher.params.t2_steps == pytest.approx(82.0)
    assert teacher.params.roll_only is False
    assert teacher.params.checkpoint_path_early == (
        "logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/soup_0p7.pt"
    )
    assert teacher.params.checkpoint_path_main.endswith("2026-12-19_12-50-20_mujoco/model_7600.pt")
    assert teacher.params.checkpoint_path_rec.endswith("2026-12-19_15-55-19_mujoco/model_100.pt")
    penalty = cfg.reward.roulade_post_completion_action
    assert str(penalty.func).endswith("CyberDuckRollPostCompletionActionPenalty")
    assert penalty.params.gate_lo == pytest.approx(math.radians(330.0))
    assert penalty.params.gate_hi == pytest.approx(math.radians(340.0))
    assert penalty.params.delay_steps == 45
    assert all(float(r[1]) == 0.0 for r in cfg.env.commands.body_pose.ranges)


def test_roll_reset_termination_and_handoff_curriculum() -> None:
    cfg = _compose(["task=cyberduck_roll_flat/mujoco"])

    assert cfg.env.terminations.bad_orientation is None
    assert cfg.env.terminations.root_height is None
    assert cfg.env.terminations.time_out is not None
    assert str(cfg.env.terminations.nan_state.func).endswith("nan_detection")
    event = cfg.env.events.roll_reset
    assert str(event.func).endswith("CyberDuckRollReset")
    assert event.params.standing_prob == pytest.approx(1.0)
    assert event.params.midroll_prob == pytest.approx(0.0)
    assert event.params.standing_tilt_max == pytest.approx(0.0)
    assert event.params.roll_limit == pytest.approx(0.0)
    assert event.params.joint_noise_std == pytest.approx(0.0)
    assert event.params.handoff_prob == pytest.approx(0.5)
    assert event.params.handoff_snapshot_file == (
        "logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/soupv2_snapshots_fixed.npz"
    )
    assert list(event.params.standing_omega_range) == [0, 0]
    assert list(event.params.forward_vel_range) == [0, 0]
    assert event.params.midroll_pitch_min == pytest.approx(math.radians(50.0))
    assert event.params.midroll_pitch_max == pytest.approx(math.radians(340.0))
    assert list(event.params.midroll_omega_range) == [0.0, 3.0]
    assert event.params.ground_clearance == pytest.approx(0.003)
    assert event.params.tuck_overrides["l_hip_pitch_joint"] == pytest.approx(1.45)
    assert event.params.tuck_overrides["neck_pitch_joint"] == pytest.approx(-0.6)
    assert "roulade_spawn_mix" not in cfg.env.curriculum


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

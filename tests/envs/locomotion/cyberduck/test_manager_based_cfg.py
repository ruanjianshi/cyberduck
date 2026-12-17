"""Contract tests for the CyberDuck stand Manager-Based task.

The duck is the lab's re-development of the open MicroDuck. Every CyberDuck task
shares one policy contract so a trained policy can be hot-swapped between
stand / omni-directional / roll / recovery tasks; these tests pin that contract.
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

_TASK = "CyberDuckStandFlat"
_ACTION_WIDTH = 14  # 12 joint-position + 2 wheel-velocity
_POLICY_WIDTH = 59  # 3 + 3 + 12 + 14 + 14 + twist 3 + head 4 + body 6
_CRITIC_WIDTH = 62  # policy + base linear velocity


def _compose(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides)


def test_owner_yaml_declares_the_mujoco_stand_task() -> None:
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    assert cfg.training.sim_backend == "mujoco"
    assert cfg.env.scene.model_file == "src/unilab/assets/robots/cyberduck/scene_flat.xml"
    assert cfg.env.scene.default_keyframe_name == "home"


def test_action_layout_is_twelve_position_joints_plus_two_wheels() -> None:
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    joint_pos = cfg.env.actions.joint_pos
    wheel_vel = cfg.env.actions.wheel_vel

    assert len(joint_pos.actuator_names) == 12
    assert joint_pos.scale == pytest.approx(0.5)
    assert joint_pos.preserve_order is True
    assert list(wheel_vel.actuator_names) == ["l_ankle_joint", "r_ankle_joint"]
    assert wheel_vel.scale == pytest.approx(20.0)
    assert wheel_vel.preserve_order is True


def test_roller_and_wheel_angles_stay_out_of_the_policy_contract() -> None:
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    joints = list(cfg.env.scene.entities.robot.joint_names)
    assert not [name for name in joints if "roller" in name], (
        "roller joints are belt-coupled and passive; exposing them would create "
        "a control channel with no actuator"
    )

    observed = list(cfg.env.observations.policy.terms.joint_pos.params.asset_cfg.joint_names)
    assert not [name for name in observed if "ankle" in name], (
        "a rolling wheel accumulates an unbounded angle; only its rate is observed"
    )
    assert len(observed) == 12


def test_command_slots_are_zero_padded_instead_of_removed() -> None:
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    assert len(cfg.env.commands.twist.ranges.lin_vel_x) == 2
    assert len(cfg.env.commands.head_pose.ranges) == 4
    assert len(cfg.env.commands.body_pose.ranges) == 6
    for term in ("command_twist", "command_head_pose", "command_body_pose"):
        assert term in cfg.env.observations.policy.terms
        assert term in cfg.env.observations.critic.terms


def test_actor_sees_encoder_bias_and_servo_lag() -> None:
    """Deployment-fidelity contract: biased actor encoder + delayed servo targets."""
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    assert cfg.env.observations.policy.terms.joint_pos.params.biased is True
    # The critic keeps the unbiased (privileged) joint state.
    assert cfg.env.observations.critic.terms.joint_pos.params.get("biased") is not True

    joint_pos_action = cfg.env.actions.joint_pos
    assert joint_pos_action.delay_min_lag == 8
    assert joint_pos_action.delay_max_lag == 15


def test_deployment_dr_terms_are_declared() -> None:
    """Servo friction, mounting error and inertia randomization stay wired."""
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    events = cfg.env.events
    assert events.joint_frictionloss.func.endswith("CyberDuckJointFriction")
    assert events.joint_frictionloss.params.field == "frictionloss"
    assert events.joint_damping.params.field == "damping"
    assert "l_ankle_joint|r_ankle_joint" in events.joint_frictionloss.params.ranges
    assert events.head_com.params.asset_cfg.body_names == ["head_roll_link"]
    assert events.base_mass.func.endswith("randomize_body_mass_inertia")
    assert events.gravity.params.operation == "abs"

    policy = cfg.env.observations.policy.terms
    assert policy.base_ang_vel.func.endswith("CyberDuckImuMisaligned")
    assert policy.projected_gravity.func.endswith("CyberDuckImuMisaligned")
    assert policy.base_ang_vel.params.mode == "ang_vel"
    assert policy.projected_gravity.params.mode == "gravity"


@pytest.mark.slow
def test_runtime_env_matches_the_shared_dimension_contract() -> None:
    pytest.importorskip("mujoco", reason="mujoco not installed")
    ensure_registries()

    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=2, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (_ACTION_WIDTH,)
        assert env.obs_groups_spec == {"obs": _POLICY_WIDTH, "critic": _CRITIC_WIDTH}

        obs, _ = env.reset()
        assert obs["obs"].shape == (2, _POLICY_WIDTH)
        assert obs["critic"].shape == (2, _CRITIC_WIDTH)
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()

def test_push_curriculum_ramps_to_three_times_the_first_pass() -> None:
    """The stand task must not stay inside the easy 0.2 m/s push band."""
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    assert cfg.algo.actor.distribution_cfg.init_std == pytest.approx(0.3)
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(1.0e-3)
    assert cfg.reward.action_rate.weight == pytest.approx(-0.05)

    curriculum = cfg.env.curriculum.push_range
    assert curriculum.params.event_name == "push_robot"
    stages = list(curriculum.params.stages)
    assert len(stages) == 4
    assert list(stages[0].params.velocity_range.x) == [-0.2, 0.2]
    assert list(stages[-1].params.velocity_range.x) == [-0.6, 0.6]
    assert [stage.step for stage in stages] == [0, 2000, 4000, 6000]

@pytest.mark.slow
def test_push_curriculum_applies_at_stage_boundaries() -> None:
    pytest.importorskip("mujoco", reason="mujoco not installed")
    ensure_registries()

    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=2, sim_backend="mujoco", env_cfg_override=override)
    try:
        env.reset()
        seen = []
        for step in (0, 2000, 4000, 6000):
            env.common_step_counter = step
            env.curriculum_manager.compute()
            push = env.event_manager.get_term_cfg("push_robot")
            seen.append(list(push.params["velocity_range"]["x"]))
        assert seen == [[-0.2, 0.2], [-0.35, 0.35], [-0.5, 0.5], [-0.6, 0.6]]
    finally:
        env.close()

def test_yaw_hold_is_worth_real_reward() -> None:
    """The quasi-free yaw mode must be actively penalized, not left to chance."""
    cfg = _compose(["task=cyberduck_stand_flat/mujoco"])

    tracking = cfg.reward.tracking_ang_vel
    assert tracking.weight == pytest.approx(1.5)
    assert tracking.params.std == pytest.approx(0.2)

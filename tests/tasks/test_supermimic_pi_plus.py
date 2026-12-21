"""SuperMimic pi_plus task: robot constants, MDP shapes, environment, learner smoke."""

from __future__ import annotations

import importlib.util
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from unilab import cli as cli_module
from unilab.tasks.supermimic.robot import (
    COLLISION_GEOM_NAMES,
    NUM_JOINTS,
    PI_PLUS_JOINT_NAMES,
    TRACKED_BODIES,
    action_scale,
    default_joint_pos_list,
)

ROOT = Path(__file__).resolve().parents[2]
ROBOT_XML = ROOT / "src/unilab/assets/robots/pi_plus/pi_plus.xml"
SCENE_XML = ROOT / "src/unilab/assets/robots/pi_plus/scene_flat.xml"
WALK_CSV = ROOT / "src/unilab/assets/motions/pi_plus/csv/walk.csv"
STAND_CSV = ROOT / "src/unilab/assets/motions/pi_plus/csv/stand.csv"

needs_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="requires the MuJoCo extra"
)
needs_assets = pytest.mark.skipif(
    not (
        ROBOT_XML.is_file() and SCENE_XML.is_file() and WALK_CSV.is_file() and STAND_CSV.is_file()
    ),
    reason="requires the local pi_plus robot and reference-motion assets",
)
needs_render = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "imageio", "PIL")),
    reason="requires mujoco + imageio + Pillow for comparison rendering",
)


def test_pi_plus_robot_constants_match_mjcf() -> None:
    root = ET.parse(ROBOT_XML).getroot()
    worldbody = root.find("worldbody")
    assert worldbody is not None
    joints = [
        joint.get("name")
        for joint in worldbody.iter("joint")
        if joint.get("name") and joint.get("name") != "floating_base_joint"
    ]
    assert tuple(joints) == PI_PLUS_JOINT_NAMES
    assert NUM_JOINTS == 22
    geoms = [g.get("name") for g in root.iter("geom") if g.get("class") == "collision"]
    assert tuple(geoms) == COLLISION_GEOM_NAMES
    bodies = {body.get("name") for body in root.iter("body")}
    assert set(TRACKED_BODIES) <= bodies
    assert PI_PLUS_JOINT_NAMES[-2:] == ("head_yaw_joint", "head_pitch_joint")
    scales = [action_scale(name) for name in PI_PLUS_JOINT_NAMES]
    assert all(0.0 < scale < 0.25 for scale in scales)
    assert action_scale("head_yaw_joint") == 0.075
    assert len(default_joint_pos_list()) == NUM_JOINTS


def test_supermimic_cli_route_is_discovered() -> None:
    assert "supermimic" in cli_module.available_algos(ROOT / "src/unilab")
    route = cli_module.build_route(
        "supermimic", "pi_plus_supermimic", "mujoco", root=ROOT / "src/unilab"
    )
    assert route.script_name == "train_supermimic.py"
    assert route.owner_task == "pi_plus_supermimic/mujoco.yaml"


def _compose_cfg(**overrides: object):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(ROOT / "src/unilab/conf/supermimic"), version_base="1.3"
    ):
        cfg = compose(
            "config",
            overrides=[
                "task=pi_plus_supermimic/mujoco",
                "algo.num_envs=2",
                "env.commands.motion.compile=false",
            ],
        )
    OmegaConf.update(cfg, "env.scene.model_file", str(SCENE_XML), merge=False)
    OmegaConf.update(cfg, "env.commands.motion.mjcf_path", str(ROBOT_XML), merge=False)
    OmegaConf.update(
        cfg, "env.commands.motion.motion_files", [str(WALK_CSV), str(STAND_CSV)], merge=False
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value, merge=False)
    return cfg


@needs_mujoco
@needs_assets
def test_motion_and_mdp_shapes_match_pi_plus() -> None:
    from unilab.tasks.supermimic.contracts.codec import FloatingBaseCodec
    from unilab.tasks.supermimic.kinematics import PiPlusKinematics
    from unilab.tasks.supermimic.mdp import GOAL_FRAME_DIM, MDP, OBS_DIM, XI_DIM
    from unilab.tasks.supermimic.motion import MotionLib

    kin = PiPlusKinematics(str(ROBOT_XML), "cpu")
    assert kin.num_joints == NUM_JOINTS
    assert kin.num_bodies == len(kin.body_names)
    motion = MotionLib([str(WALK_CSV)], kin, "cpu")
    assert motion.q.shape[1] == NUM_JOINTS
    assert motion.num_frames > 100
    codec = FloatingBaseCodec(NUM_JOINTS, structured=True, dt=0.02)
    mdp = MDP(
        kin,
        motion,
        torch.tensor(default_joint_pos_list(), dtype=torch.float32),
        codec,
        goal_frames=10,
        history_length=10,
    )
    assert mdp.obs_dim == OBS_DIM == 3 + 3 + 3 * NUM_JOINTS
    assert GOAL_FRAME_DIM == 59
    assert mdp.goal_dim == GOAL_FRAME_DIM * 10
    assert XI_DIM == 1 + NUM_JOINTS + 3
    frames = torch.arange(3, dtype=torch.int64)
    state = motion.ref_state(frames)
    context = torch.zeros(3, XI_DIM)
    prev_action = torch.zeros(3, NUM_JOINTS)
    obs = mdp.observe(state, prev_action, context, {"f": frames})
    goal = mdp.goal(state, {"f": frames})
    reward = mdp.reward(state, {"f": frames}, prev_action, prev_action)
    critic = mdp.critic_features(state, {"f": frames}, mdp.normalize_context(context))
    soft = mdp.soft_termination(state, {"f": frames})
    assert obs.shape == (3, OBS_DIM)
    assert goal.shape == (3, mdp.goal_dim)
    assert reward.shape == (3,) and torch.isfinite(reward).all()
    assert critic.shape[0] == 3
    assert soft.shape == (3,) and torch.all((soft >= 0.0) & (soft <= 1.0))


@needs_mujoco
@needs_assets
def test_supermimic_env_publishes_transition_records() -> None:
    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.training import ensure_registries

    ensure_registries()
    cfg = _compose_cfg()
    override = EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override()
    env = create_env(cfg, num_envs=2, env_cfg_override=override)
    try:
        state = env.init_state()
        current = state.info["supermimic_state"]
        assert current["s"].shape == (2, 13 + 2 * NUM_JOINTS)
        assert current["xi"].shape == (2, 1 + NUM_JOINTS + 3)
        assert current["a_prev"].shape == (2, NUM_JOINTS)
        assert current["f"].dtype == torch.int64
        command = env.command_manager.get_term("motion")
        np.testing.assert_allclose(
            command.default_q[0].cpu().numpy(), default_joint_pos_list(), atol=1e-5
        )
        next_state = env.step(torch.zeros(2, NUM_JOINTS, device=env.device))
        transition = next_state.info["supermimic"]
        for key in ("s", "s1", "a", "a_prev", "xi", "r", "f", "ep_step", "term", "done"):
            assert key in transition
        assert transition["s"].shape == current["s"].shape
        assert transition["a"].shape == (2, NUM_JOINTS)
        assert torch.isfinite(transition["r"]).all()
    finally:
        env.close()
        env.backend.close()


@needs_mujoco
@needs_assets
def test_supermimic_learner_trains_one_iteration_cpu() -> None:
    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.tasks.supermimic import (
        RunConfig,
        SuperMimicConfig,
        SuperMimicLearner,
    )
    from unilab.training import ensure_registries

    ensure_registries()
    cfg = _compose_cfg()
    cfg.env.commands.motion.goal_frames = 2
    cfg.env.commands.motion.history_length = 2
    override = EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override()
    env = create_env(cfg, num_envs=2, env_cfg_override=override)
    learner_cfg = SuperMimicConfig(
        buffer_steps=64,
        utd=1.0,
        horizon=4,
        z_dim=8,
        wm_hidden=(32, 32, 32),
        policy_hidden=(32, 32, 32),
        critic_hidden=(16, 16),
        wm_window=2,
        wm_batches=1,
        wm_batch=32,
        pi_batch=32,
        critic_epochs=1,
        critic_minibatches=1,
        pi_ema=0.99,
        amp="none",
        compile=False,
        critic_update="eager",
        wm_graph=False,
        policy_graph=False,
        optimizer_graph=False,
        collect_graph=False,
        stats_on_device=False,
    )
    with tempfile.TemporaryDirectory() as tmp:
        learner = SuperMimicLearner(env, learner_cfg, Path(tmp), device="cpu", seed=0)
        try:
            summary = learner.train(run=RunConfig(iterations=1, log_every=1, checkpoint_every=1))
            assert summary["completed"] is True
            assert np.isfinite(summary["wm_loss"])
            assert np.isfinite(summary["pi_loss"])
            last_ckpt = Path(tmp) / "last.pt"
            assert last_ckpt.is_file()
            # Deterministic full-clip evaluation reads the saved checkpoint.
            from unilab.tasks.supermimic.evaluate import evaluate

            checkpoint = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            result = evaluate(env, checkpoint, device="cpu", policy_device="cpu")
            assert np.isfinite(result["norm_return"])
            assert set(result["per_clip"]) == {"walk", "stand"}
        finally:
            learner.close()
            env.close()
            env.backend.close()


@needs_render
@needs_assets
def test_render_comparison_video_with_pi_plus_ghost(tmp_path: Path) -> None:
    from unilab.tasks.supermimic.render import comparison_xml, render_comparison

    ghost_xml = comparison_xml(SCENE_XML)
    assert 'name="ref_base_link"' in ghost_xml
    assert "<keyframe>" not in ghost_xml
    # Two frames of a straight-leg stand pose for the robot and reference halves.
    qpos = np.zeros((2, 29), dtype=np.float32)
    qpos[:, 2] = 0.36
    qpos[:, 3] = 1.0
    output = tmp_path / "comparison.mp4"
    written = render_comparison(
        qpos.copy(),
        qpos.copy(),
        output,
        SCENE_XML,
        clip_name="stand",
        width=160,
        height=120,
        fps=25,
        global_ghost=True,
    )
    assert written >= 1
    assert output.stat().st_size > 0


def test_base_yaml_lists_every_reference_clip() -> None:
    from omegaconf import OmegaConf

    manifest_path = ROOT / "src/unilab/assets/motions/pi_plus/manifest.json"
    if not manifest_path.is_file():
        pytest.skip("pi_plus reference motions are not staged locally")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = OmegaConf.load(ROOT / "src/unilab/conf/supermimic/task/pi_plus_supermimic/base.yaml")
    configured = [Path(item).stem for item in cfg.env.commands.motion.motion_files]
    assert configured == [item["name"] for item in manifest["clips"]]
    assert len(configured) == 117

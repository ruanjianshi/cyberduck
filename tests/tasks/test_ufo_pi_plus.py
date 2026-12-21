"""UFO (RoboParty designs) pi_plus task: config, agents, env and learner smoke."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from unilab import cli as cli_module
from unilab.tasks.UFO.algorithms import (
    ALGORITHM_NAMES,
    DepthEncoder,
    DirectDepthActor,
    FBcprAuxAgent,
    IBFMAgent,
    PBFMActorConfig,
    PBFMDesign,
    TeCHAgent,
    build_agent,
    heading_observation,
    normalize_algorithm,
    temporal_reference_velocity,
    velocity_observation,
    velocity_reward,
)
from unilab.tasks.UFO.config import (
    ActivatorArchiConfig,
    BackwardArchiConfig,
    DiscriminatorArchiConfig,
    FBCTrainConfig,
    FBModelConfig,
    ForwardArchiConfig,
    TeCHTrainConfig,
    UFOConfig,
)
from unilab.tasks.UFO.expert_data import ExpertDataset
from unilab.tasks.UFO.obs import (
    BASE_ANG_VEL_OBS_SCALE,
    HISTORY_ACTOR_DIM,
    STATE_DIM,
    privileged_dim,
)
from unilab.tasks.UFO.robot import AUX_REWARD_NAMES

ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = ROOT / "src/unilab/conf/ufo"
ROBOT_DIR = Path(
    os.environ.get("UNILAB_PI_PLUS_ROBOT_DIR", str(ROOT / "src/unilab/assets/robots/pi_plus"))
)
SCENE_XML = ROBOT_DIR / "scene_flat.xml"
ROBOT_XML = ROBOT_DIR / "pi_plus.xml"
MOTION_CSV_DIR = Path(
    os.environ.get(
        "UNILAB_PI_PLUS_MOTION_CSV_DIR", str(ROOT / "src/unilab/assets/motions/pi_plus/csv")
    )
)
WALK_CSV = MOTION_CSV_DIR / "walk.csv"
STAND_CSV = MOTION_CSV_DIR / "stand.csv"
MANIFEST = ROOT / "src/unilab/assets/motions/pi_plus/manifest.json"

needs_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="requires the MuJoCo extra"
)
needs_assets = pytest.mark.skipif(
    not (
        SCENE_XML.is_file() and ROBOT_XML.is_file() and WALK_CSV.is_file() and STAND_CSV.is_file()
    ),
    reason="requires the local pi_plus robot and reference-motion assets",
)


def _compose_cfg(**overrides: object):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "task=pi_plus_ufo/mujoco",
                "algo.num_envs=2",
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


def test_ufo_cli_route_and_config() -> None:
    assert "ufo" in cli_module.available_algos(ROOT / "src/unilab")
    route = cli_module.build_route("ufo", "pi_plus_ufo", "mujoco", root=ROOT / "src/unilab")
    assert route.script_name == "train_ufo.py"
    assert route.owner_task == "pi_plus_ufo/mujoco.yaml"

    cfg = _compose_cfg()
    assert cfg.training.task_name == "PiPlusUFO"
    assert cfg.training.sim_backend == "mujoco"
    assert cfg.algo.algorithm == "fb"
    assert cfg.algo.shared_critic is True
    assert (
        cfg.env.observations.policy.terms.state.func
        == "unilab.tasks.UFO.manager_terms.bfm_state_obs"
    )
    assert (
        cfg.env.events.push_robots.func == "unilab.tasks.UFO.manager_terms.UFOPushBySettingVelocity"
    )
    assert cfg.env.terminations.timeout.func == "unilab.tasks.UFO.manager_terms.ufo_timeout"
    assert cfg.reward.aux_sum.func == "unilab.tasks.UFO.manager_terms.ufo_reward"
    assert cfg.env.commands.motion.motion_files[0] == str(WALK_CSV)

    from unilab.scripts.train_ufo import build_learner_config

    learner_cfg = build_learner_config(_compose_cfg())
    assert learner_cfg.algorithm == "fb"
    model_cfg = learner_cfg.model_config()
    assert model_cfg.shared_critic is True
    assert model_cfg.z_geometry == "hypersphere"
    assert learner_cfg.train_config().logo_enabled is False


def test_ufo_base_yaml_lists_every_reference_clip() -> None:
    if not MANIFEST.is_file():
        pytest.skip("pi_plus reference motions are not staged locally")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    yaml_cfg = OmegaConf.load(CONF_DIR / "task/pi_plus_ufo/base.yaml")
    configured = [Path(item).stem for item in yaml_cfg.env.commands.motion.motion_files]
    assert configured == [item["name"] for item in manifest["clips"]]
    assert len(configured) == 117


def test_ufo_observation_contract_and_algorithm_configs() -> None:
    assert STATE_DIM == 50
    assert HISTORY_ACTOR_DIM == 288
    assert privileged_dim(25) == 373
    assert BASE_ANG_VEL_OBS_SCALE == 1.0
    assert ALGORITHM_NAMES == ("fb", "tech", "ibfm", "pbfm")
    assert normalize_algorithm("fb_cpr_aux") == "fb"

    fb_cfg = UFOConfig(algorithm="fb")
    assert fb_cfg.model_config().shared_critic is True
    assert type(fb_cfg.train_config()) is FBCTrainConfig
    assert fb_cfg.train_config().logo_enabled is False

    tech_cfg = UFOConfig(algorithm="tech")
    tech_model = tech_cfg.model_config()
    tech_train = tech_cfg.train_config()
    assert tech_model.shared_critic is False
    assert isinstance(tech_train, TeCHTrainConfig)
    assert tech_train.lr_actor == pytest.approx(5.0e-5)
    assert tech_train.lr_goal_encoder == pytest.approx(8.0e-7)
    assert tech_train.update_z_every_step == 10
    assert tech_train.relabel_ratio == pytest.approx(0.4)
    assert tech_train.dual_reg is True
    assert tech_train.disc_reward_coef == pytest.approx(0.5)
    assert tech_train.reg_coeff_disc == pytest.approx(0.03)
    assert tech_train.reg_coeff_aux_tech == pytest.approx(0.01)

    ibfm_cfg = UFOConfig(algorithm="ibfm")
    assert ibfm_cfg.train_config().logo_enabled is True
    assert ibfm_cfg.train_config().logo_horizon == 8
    assert ibfm_cfg.train_config().logo_local_coef == pytest.approx(4.0 / 7.0)
    assert ibfm_cfg.train_config().logo_goal_coef == pytest.approx(3.0 / 7.0)
    assert ibfm_cfg.train_config().logo_residual_coef == pytest.approx(0.02)

    poincare = UFOConfig(algorithm="fb", z_geometry="poincare_ball", poincare_radius=1.0)
    assert poincare.model_config().z_geometry == "poincare_ball"

    assert UFOConfig(algorithm="pbfm").algorithm == "pbfm"
    with pytest.raises(ValueError, match="Unsupported UFO algorithm"):
        UFOConfig(algorithm="unknown")


# --------------------------------------------------------------------------
# Synthetic observation/expert/replay helpers for algorithm unit tests.
# --------------------------------------------------------------------------
OBS_DIMS = {"state": 8, "privileged_state": 10, "last_action": 4, "history_actor": 6}
ACTION_DIM = 4
BATCH = 8


def _obs_batch(n: int = BATCH) -> dict[str, torch.Tensor]:
    return {key: torch.randn(n, dim) for key, dim in OBS_DIMS.items()}


def _make_expert() -> ExpertDataset:
    n_frames = 32
    return ExpertDataset(
        state=torch.randn(n_frames, OBS_DIMS["state"]),
        privileged_state=torch.randn(n_frames, OBS_DIMS["privileged_state"]),
        last_action=torch.randn(n_frames, OBS_DIMS["last_action"]),
        history_actor=torch.randn(n_frames, OBS_DIMS["history_actor"]),
        clip_start=torch.tensor([0, 16]),
        clip_lengths=torch.tensor([16, 16]),
        clip_id=torch.tensor([0] * 16 + [1] * 16, dtype=torch.long),
        names=("clip_a", "clip_b"),
    )


class _FakeReplay:
    def __init__(self, *, z_dim: int = 8):
        self.obs = _obs_batch()
        self.next_obs = _obs_batch()
        self.action = torch.randn(BATCH, ACTION_DIM)
        self.z = torch.nn.functional.normalize(torch.randn(BATCH, z_dim), dim=-1)
        self.terminated = torch.zeros(BATCH, dtype=torch.bool)
        self.aux_rewards = {name: torch.randn(BATCH, 1) for name in AUX_REWARD_NAMES}

    def __len__(self) -> int:
        return BATCH

    def sample(self, batch_size: int) -> dict:
        assert batch_size == BATCH
        return {
            "observation": self.obs,
            "next": {
                "observation": self.next_obs,
                "terminated": self.terminated,
            },
            "action": self.action,
            "z": self.z,
            "aux_rewards": self.aux_rewards,
        }


def _small_model_cfg(
    *, shared_critic: bool = True, z_geometry: str = "hypersphere"
) -> FBModelConfig:
    forward = ForwardArchiConfig(
        hidden_dim=16, hidden_layers=1, embedding_layers=2, model="simple", num_parallel=2
    )
    return FBModelConfig(
        z_dim=8,
        seq_length=2,
        history_length=4,
        actor_std=0.05,
        f=forward,
        b=BackwardArchiConfig(hidden_dim=16, hidden_layers=1, norm=True),
        actor=ActivatorArchiConfig(
            hidden_dim=16, hidden_layers=1, embedding_layers=2, model="simple"
        ),
        critic=forward,
        aux_critic=forward,
        discriminator=DiscriminatorArchiConfig(hidden_dim=16, hidden_layers=1),
        shared_critic=shared_critic,
        z_geometry=z_geometry,
    )


def _small_train_cfg() -> FBCTrainConfig:
    return FBCTrainConfig(
        batch_size=BATCH,
        discount=0.98,
        update_z_every_step=5,
        relabel_ratio=0.8,
        grad_penalty_discriminator=10.0,
    )


def _small_ufo_cfg(algorithm: str, **overrides: object) -> UFOConfig:
    values = dict(
        algorithm=algorithm,
        z_dim=8,
        seq_length=2,
        batch_size=BATCH,
        actor_std=0.05,
        f_hidden_dim=16,
        f_hidden_layers=1,
        f_model="simple",
        b_hidden_dim=16,
        b_hidden_layers=1,
        actor_hidden_dim=16,
        actor_hidden_layers=1,
        actor_embedding_layers=2,
        actor_model="simple",
        critic_hidden_dim=16,
        critic_hidden_layers=1,
        critic_embedding_layers=2,
        critic_model="simple",
        aux_critic_hidden_dim=16,
        aux_critic_hidden_layers=1,
        aux_critic_embedding_layers=2,
        aux_critic_model="simple",
        discriminator_hidden_dim=16,
        discriminator_hidden_layers=1,
    )
    values.update(overrides)
    return UFOConfig(**values)


@pytest.mark.parametrize("shared_critic", [True, False])
def test_ufo_fb_agent_update_and_inference(shared_critic: bool) -> None:
    torch.manual_seed(0)
    model_cfg = _small_model_cfg(shared_critic=shared_critic)
    agent = FBcprAuxAgent(OBS_DIMS, ACTION_DIM, model_cfg, _small_train_cfg(), device="cpu", seed=0)
    metrics = agent.update({"train": _FakeReplay(), "expert": _make_expert()}, step=1)
    for key in (
        "disc_loss",
        "fb_loss",
        "critic_loss",
        "aux_critic_loss",
        "actor_loss",
        "Q_fb",
        "Q_discriminator",
        "Q_aux",
    ):
        assert key in metrics
        assert torch.isfinite(metrics[key]).all()
    obs = _obs_batch(3)
    z = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    action = agent.act(obs, z)
    assert action.shape == (3, ACTION_DIM)
    tracking = agent.tracking_z(obs)
    goal = agent.goal_z(obs)
    reward = agent.reward_z(obs, torch.ones(3, 1))
    assert tracking.shape == (3, 8)
    assert goal.shape == (3, 8)
    assert reward.shape == (1, 8)
    assert torch.isfinite(tracking).all()
    # Shared-critic models have a single optimizer; state round-trip must work.
    agent.load_state_dict(agent.state_dict())


def test_ufo_poincare_projection_and_build_agent() -> None:
    torch.manual_seed(0)
    cfg = _small_model_cfg(shared_critic=True, z_geometry="poincare_ball")
    agent = build_agent("fb", OBS_DIMS, ACTION_DIM, cfg, _small_train_cfg(), device="cpu")
    assert isinstance(agent, FBcprAuxAgent)
    z = torch.randn(5, 8) * 10.0
    projected = agent.model.project_z(z)
    assert projected.shape == z.shape
    assert torch.all(torch.linalg.vector_norm(projected, dim=-1) <= 1.0 + 1e-6)
    assert torch.isfinite(projected).all()


def test_ufo_tech_agent_pretrain_and_rl_update() -> None:
    torch.manual_seed(0)
    cfg = _small_ufo_cfg(
        "tech",
        use_tech_pretrain=True,
        tech_pretrain_env_steps=100,
        tech_te_during_rl=True,
    )
    model_cfg = cfg.model_config()
    train_cfg = cfg.train_config()
    assert model_cfg.z_geometry == "hypersphere"
    agent = build_agent("tech", OBS_DIMS, ACTION_DIM, model_cfg, train_cfg, device="cpu", seed=0)
    assert isinstance(agent, TeCHAgent)
    replay = _FakeReplay()
    expert = _make_expert()
    pre_metrics = agent.update({"train": replay, "expert": expert}, step=0)
    for key in (
        "tech_te_loss",
        "tech_dist_mean",
        "tech_cst_penalty_mean",
        "tech_dual_lam",
        "tech_dual_loss",
    ):
        assert key in pre_metrics
        assert torch.isfinite(pre_metrics[key]).all()
    rl_metrics = agent.update({"train": replay, "expert": expert}, step=100)
    for key in (
        "tech_te_loss",
        "disc_loss",
        "critic_loss",
        "aux_critic_loss",
        "actor_loss",
        "Q_discriminator",
        "Q_aux",
        "mean_total_reward",
    ):
        assert key in rl_metrics
        assert torch.isfinite(rl_metrics[key]).all()
    obs = _obs_batch(3)
    z = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    assert agent.act(obs, z).shape == (3, ACTION_DIM)
    assert agent.tracking_z(obs).shape == (3, 8)
    assert agent.goal_z(obs).shape == (3, 8)
    with pytest.raises(NotImplementedError, match="reward inference"):
        agent.reward_z(obs, torch.ones(3, 1))
    agent.load_state_dict(agent.state_dict())


def test_ufo_tech_poincare_ball() -> None:
    torch.manual_seed(0)
    cfg = _small_ufo_cfg("tech", z_geometry="poincare_ball", poincare_radius=2.0)
    agent = TeCHAgent(
        OBS_DIMS, ACTION_DIM, cfg.model_config(), cfg.train_config(), device="cpu", seed=0
    )
    projected = agent.model.project_z(torch.randn(4, 8) * 5.0)
    assert torch.all(torch.linalg.vector_norm(projected, dim=-1) <= 2.0 + 1e-6)


def test_ufo_ibfm_logo_agent_update() -> None:
    torch.manual_seed(0)
    cfg = _small_ufo_cfg(
        "ibfm",
        ibfm_logo_enabled=True,
        ibfm_future_horizon=4,
        ibfm_residual_coef=0.02,
    )
    agent = build_agent(
        "ibfm",
        OBS_DIMS,
        ACTION_DIM,
        cfg.model_config(),
        cfg.train_config(),
        device="cpu",
        seed=0,
    )
    assert isinstance(agent, IBFMAgent)
    metrics = agent.update({"train": _FakeReplay(), "expert": _make_expert()}, step=1)
    for key in (
        "fb_loss",
        "critic_loss",
        "actor_loss",
        "intact_local_loss",
        "intact_goal_loss",
        "intact_pair_loss",
        "intact_prompt_cosine",
        "intact_action_mse",
    ):
        assert key in metrics
        assert torch.isfinite(metrics[key]).all()
    agent.load_state_dict(agent.state_dict())


def test_ufo_pbfm_components() -> None:
    torch.manual_seed(0)
    cfg = _small_ufo_cfg("pbfm")
    with pytest.raises(NotImplementedError, match="P-BFM"):
        build_agent("pbfm", OBS_DIMS, ACTION_DIM, cfg.model_config(), cfg.train_config())
    assert PBFMDesign.requires_observation_keys == ("depth_image",)

    encoder = DepthEncoder(channels=8, height=18, width=32, latent_dim=16, frame_feature_dim=128)
    uint8_depth = torch.randint(0, 256, (2, 8, 18, 32), dtype=torch.uint8)
    float_depth = torch.rand(2, 8, 18, 32)
    out_u8 = encoder(uint8_depth)
    out_f = encoder(float_depth)
    assert out_u8.shape == (2, 16)
    assert out_f.shape == (2, 16)
    assert torch.isfinite(out_u8).all()

    actor_cfg = PBFMActorConfig(
        hidden_dim=32,
        hidden_layers=1,
        embedding_layers=2,
        model="residual",
        depth_channels=8,
        depth_height=18,
        depth_width=32,
        depth_latent_dim=16,
        estimated_velocity_enabled=True,
    )
    actor = DirectDepthActor(
        {"state": 8, "last_action": 4, "history_actor": 6}, ACTION_DIM, 8, actor_cfg
    )
    obs = {
        "state": torch.randn(2, 8),
        "last_action": torch.randn(2, 4),
        "history_actor": torch.randn(2, 6),
        "depth_image": torch.rand(2, 8, 18, 32),
    }
    dist = actor(obs, torch.randn(2, 8), 0.1)
    action = dist.sample()
    assert action.shape == (2, ACTION_DIM)
    assert dist.velocity_estimate.shape == (2, 3)
    assert torch.isfinite(action).all()

    heading = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    target = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    valid = torch.tensor([[1.0], [0.0]])
    h_obs = heading_observation(heading, target, valid)
    assert h_obs.shape == (2, 2)
    assert torch.allclose(h_obs[1], torch.zeros(2))
    v_obs = velocity_observation(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), heading, valid)
    assert v_obs.shape == (2, 3)
    assert torch.allclose(v_obs[1], torch.zeros(3))
    reward = velocity_reward(
        torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
        torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
        valid,
    )
    assert reward.shape == (2,)
    assert torch.all(torch.isfinite(reward))
    velocity = torch.tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]])
    inst = temporal_reference_velocity(velocity, mode="instantaneous")
    future = temporal_reference_velocity(velocity, mode="future_mean", horizon=2)
    assert torch.equal(inst, velocity)
    assert torch.allclose(future[0], torch.tensor([2.0, 0.0]))
    assert torch.allclose(future[2], torch.tensor([5.0, 0.0]))
    assert future.shape == velocity.shape
    assert torch.isfinite(future).all()


@needs_mujoco
@needs_assets
@pytest.mark.parametrize("algorithm", ["fb", "tech", "ibfm"])
def test_ufo_env_and_learner_smoke(algorithm: str, tmp_path: Path) -> None:
    from unilab.base.config_adapter import create_env
    from unilab.tasks.UFO.config import RunConfig
    from unilab.tasks.UFO.config_utils import build_env_override
    from unilab.tasks.UFO.trainer import UFOLearner, load_ufo_agent
    from unilab.training import ensure_registries

    ensure_registries()
    cfg = _compose_cfg()
    OmegaConf.update(cfg, "env.commands.motion.max_episode_steps", 20, merge=False)
    OmegaConf.update(cfg, "algo.algorithm", algorithm, merge=False)
    OmegaConf.update(cfg, "algo.z_dim", 8, merge=False)
    OmegaConf.update(cfg, "algo.seq_length", 2, merge=False)
    OmegaConf.update(cfg, "algo.batch_size", 4, merge=False)
    OmegaConf.update(cfg, "algo.num_seed_steps", 0, merge=False)
    OmegaConf.update(cfg, "algo.update_agent_every", 1, merge=False)
    OmegaConf.update(cfg, "algo.num_agent_updates", 1, merge=False)
    OmegaConf.update(cfg, "algo.buffer_size", 128, merge=False)
    OmegaConf.update(cfg, "algo.rollout_expert_trajectories", False, merge=False)
    OmegaConf.update(cfg, "algo.use_tech_pretrain", False, merge=False)
    OmegaConf.update(cfg, "algo.tech_pretrain_env_steps", 0, merge=False)
    OmegaConf.update(cfg, "algo.ibfm_future_horizon", 4, merge=False)
    for prefix in ("f", "actor", "critic", "aux_critic"):
        OmegaConf.update(cfg, f"algo.{prefix}_hidden_dim", 16, merge=False)
        OmegaConf.update(cfg, f"algo.{prefix}_hidden_layers", 1, merge=False)
        if prefix != "actor":
            OmegaConf.update(cfg, f"algo.{prefix}_embedding_layers", 2, merge=False)
        OmegaConf.update(cfg, f"algo.{prefix}_model", "simple", merge=False)
    OmegaConf.update(cfg, "algo.b_hidden_dim", 16, merge=False)
    OmegaConf.update(cfg, "algo.discriminator_hidden_dim", 16, merge=False)
    OmegaConf.update(cfg, "algo.discriminator_hidden_layers", 1, merge=False)

    override = build_env_override(cfg, eval_mode=False, learner_device="cpu")
    env = create_env(cfg, num_envs=2, env_cfg_override=override)
    try:
        from unilab.scripts.train_ufo import build_learner_config

        learner_cfg = build_learner_config(cfg)
        learner = UFOLearner(env, learner_cfg, tmp_path, device="cpu", seed=0)
        try:
            summary = learner.train(run=RunConfig(iterations=4, log_every=1, checkpoint_every=4))
            assert summary["completed"] is True
            assert learner.total_updates > 0
            last_ckpt = tmp_path / "last.pt"
            assert last_ckpt.is_file()
            agent, payload = load_ufo_agent(last_ckpt, device="cpu")
            assert payload.get("design") == algorithm
            assert type(agent).__name__ in {"FBcprAuxAgent", "TeCHAgent", "IBFMAgent"}
            assert (tmp_path / "train_log.csv").is_file()
            z = agent.model.sample_z(2, "cpu")
            action = agent.act(learner.obs, z)
            assert action.shape == (2, 22)
            assert torch.isfinite(action).all()
        finally:
            learner.close()
    finally:
        env.close()
        env.backend.close()

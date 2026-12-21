"""Configuration dataclasses for the pi_plus UFO (FB-CPR-Aux) port."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

from .obs import HISTORY_LENGTH
from .robot import AUX_REWARD_NAMES, AUX_REWARD_SCALING


@dataclass
class ForwardArchiConfig:
    """Forward map / critic / aux-critic architecture (upstream ForwardArchiConfig)."""

    hidden_dim: int = 2048
    hidden_layers: int = 6
    embedding_layers: int = 2
    model: str = "residual"  # "simple" | "residual"
    num_parallel: int = 2


@dataclass
class ActivatorArchiConfig:
    """Actor architecture (upstream ActorArchiConfig / SimpleActorArchiConfig)."""

    hidden_dim: int = 2048
    hidden_layers: int = 6
    embedding_layers: int = 2
    model: str = "residual"


@dataclass
class BackwardArchiConfig:
    """Backward map architecture (upstream BackwardArchiConfig)."""

    hidden_dim: int = 256
    hidden_layers: int = 1
    norm: bool = True


@dataclass
class DiscriminatorArchiConfig:
    """Discriminator architecture (upstream DiscriminatorArchiConfig)."""

    hidden_dim: int = 1024
    hidden_layers: int = 3


@dataclass
class FBModelConfig:
    """Model / architecture settings of the FB-CPR-Aux agent."""

    z_dim: int = 256
    norm_z: bool = True
    actor_std: float = 0.05
    seq_length: int = 8
    history_length: int = 4
    f: ForwardArchiConfig = field(default_factory=ForwardArchiConfig)
    b: BackwardArchiConfig = field(default_factory=BackwardArchiConfig)
    actor: ActivatorArchiConfig = field(default_factory=ActivatorArchiConfig)
    critic: ForwardArchiConfig = field(default_factory=ForwardArchiConfig)
    aux_critic: ForwardArchiConfig = field(default_factory=ForwardArchiConfig)
    discriminator: DiscriminatorArchiConfig = field(default_factory=DiscriminatorArchiConfig)
    obs_norm_momentum: float = 0.01
    aux_reward_ema_tau: float = 0.99
    shared_critic: bool = True
    z_geometry: str = "hypersphere"
    poincare_radius: float = 1.0
    poincare_eps: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.f, Mapping):
            self.f = _from_mapping(ForwardArchiConfig, self.f)
        if isinstance(self.b, Mapping):
            self.b = _from_mapping(BackwardArchiConfig, self.b)
        if isinstance(self.actor, Mapping):
            self.actor = _from_mapping(ActivatorArchiConfig, self.actor)
        if isinstance(self.critic, Mapping):
            self.critic = _from_mapping(ForwardArchiConfig, self.critic)
        if isinstance(self.aux_critic, Mapping):
            self.aux_critic = _from_mapping(ForwardArchiConfig, self.aux_critic)
        if isinstance(self.discriminator, Mapping):
            self.discriminator = _from_mapping(DiscriminatorArchiConfig, self.discriminator)
        validate_model_config(self)


@dataclass
class FBCTrainConfig:
    """Hyperparameters of the upstream ``FBcprAuxAgentTrainConfig`` defaults."""

    lr_f: float = 3.0e-4
    lr_b: float = 1.0e-5
    lr_actor: float = 3.0e-4
    lr_critic: float = 3.0e-4
    lr_discriminator: float = 1.0e-5
    lr_aux_critic: float = 3.0e-4
    weight_decay: float = 0.0
    weight_decay_discriminator: float = 0.0
    clip_grad_norm: float = 0.0
    fb_target_tau: float = 0.01
    critic_target_tau: float = 0.005
    ortho_coef: float = 100.0
    train_goal_ratio: float = 0.2
    fb_pessimism_penalty: float = 0.0
    actor_pessimism_penalty: float = 0.5
    critic_pessimism_penalty: float = 0.5
    aux_critic_pessimism_penalty: float = 0.5
    stddev_clip: float = 0.3
    q_loss_coef: float = 0.0
    batch_size: int = 1024
    discount: float = 0.98
    use_mix_rollout: bool = True
    update_z_every_step: int = 100
    z_buffer_size: int = 8192
    rollout_expert_trajectories: bool = True
    rollout_expert_trajectories_length: int = 250
    rollout_expert_trajectories_percentage: float = 0.5
    expert_asm_ratio: float = 0.6
    relabel_ratio: float = 0.8
    grad_penalty_discriminator: float = 10.0
    reg_coeff: float = 0.05
    reg_coeff_aux: float = 0.02
    scale_reg: bool = True
    aux_reward_names: tuple[str, ...] = AUX_REWARD_NAMES
    aux_reward_scaling: dict[str, float] = field(default_factory=lambda: dict(AUX_REWARD_SCALING))
    # I-BFM LOGO (Local-Goal Objective Geometry) residual actor objective.
    logo_enabled: bool = False
    logo_local_coef: float = 4.0 / 7.0
    logo_goal_coef: float = 3.0 / 7.0
    logo_residual_coef: float = 0.02
    logo_horizon: int = 8

    def __post_init__(self) -> None:
        self.aux_reward_names = tuple(str(name) for name in self.aux_reward_names)
        self.aux_reward_scaling = {str(k): float(v) for k, v in self.aux_reward_scaling.items()}
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0.0 <= self.rollout_expert_trajectories_percentage <= 1.0:
            raise ValueError("rollout_expert_trajectories_percentage must be in [0, 1]")
        if not 0.0 <= self.train_goal_ratio <= 1.0:
            raise ValueError("train_goal_ratio must be in [0, 1]")
        if not 0.0 <= self.expert_asm_ratio <= 1.0:
            raise ValueError("expert_asm_ratio must be in [0, 1]")
        if self.train_goal_ratio + self.expert_asm_ratio > 1.0 + 1e-9:
            raise ValueError("train_goal_ratio + expert_asm_ratio must be <= 1")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if self.update_z_every_step <= 0:
            raise ValueError("update_z_every_step must be positive")
        if self.rollout_expert_trajectories_length <= 0:
            raise ValueError("rollout_expert_trajectories_length must be positive")
        if self.relabel_ratio is not None and not 0.0 <= float(self.relabel_ratio) <= 1.0:
            raise ValueError("relabel_ratio must be in [0, 1]")


@dataclass
class TeCHTrainConfig(FBCTrainConfig):
    """TeCH temporal-distance representation hyperparameters (UFO defaults)."""

    lr_goal_encoder: float = 8.0e-7
    lr_actor: float = 5.0e-5
    lr_critic: float = 5.0e-5
    lr_discriminator: float = 2.0e-6
    lr_aux_critic: float = 2.0e-5
    update_z_every_step: int = 10
    relabel_ratio: float = 0.4
    use_tech_pretrain: bool = True
    tech_pretrain_env_steps: int = 200_000
    dual_reg: bool = True
    dual_lam_init: float = 3000.0
    lr_dual_lam: float = 4.0e-5
    dual_slack: float = 1.0
    tech_softplus_scale: float = 500.0
    tech_softplus_beta: float = 0.01
    tech_te_during_rl: bool = True
    tech_reward_scale: float = 1.0
    disc_reward_coef: float = 0.5
    reg_coeff_disc: float = 0.03
    reg_coeff_aux_tech: float = 0.01

    def __post_init__(self) -> None:
        FBCTrainConfig.__post_init__(self)
        if self.tech_pretrain_env_steps < 0:
            raise ValueError("tech_pretrain_env_steps must be non-negative")
        if self.dual_lam_init <= 0 or self.lr_dual_lam <= 0:
            raise ValueError("dual_lam_init and lr_dual_lam must be positive")
        if self.dual_slack <= 0:
            raise ValueError("dual_slack must be positive")
        if self.tech_softplus_scale <= 0 or self.tech_softplus_beta <= 0:
            raise ValueError("tech_softplus_scale and tech_softplus_beta must be positive")
        if self.reg_coeff_disc < 0 or self.reg_coeff_aux_tech < 0:
            raise ValueError("TeCH regularizer coefficients must be non-negative")


@dataclass
class UFOConfig:
    """Learner settings (the ``algo.*`` Hydra section of the UFO CLI).

    ``algorithm`` selects one of the RoboParty UFO-family designs:

    - ``fb`` / ``fb_cpr_aux``: UFO FB-CPR-Aux baseline (with shared critic).
    - ``tech``: UFO TeCH temporal-distance representation (goal/tracking only).
    - ``ibfm``: I-BFM local-goal objective geometry (LOGO) extension of FB.
    - ``pbfm``: P-BFM perceptive extension components (requires depth/command
      observations; see ``algorithms/pbfm.py``).
    """

    algorithm: str = "fb"
    z_dim: int = 256
    norm_z: bool = True
    actor_std: float = 0.05
    seq_length: int = 8
    history_length: int = 4
    f_hidden_dim: int = 2048
    f_hidden_layers: int = 6
    f_embedding_layers: int = 2
    f_model: str = "residual"
    f_num_parallel: int = 2
    b_hidden_dim: int = 256
    b_hidden_layers: int = 1
    b_norm: bool = True
    actor_hidden_dim: int = 2048
    actor_hidden_layers: int = 6
    actor_embedding_layers: int = 2
    actor_model: str = "residual"
    critic_hidden_dim: int = 2048
    critic_hidden_layers: int = 6
    critic_embedding_layers: int = 2
    critic_model: str = "residual"
    critic_num_parallel: int = 2
    aux_critic_hidden_dim: int = 2048
    aux_critic_hidden_layers: int = 6
    aux_critic_embedding_layers: int = 2
    aux_critic_model: str = "residual"
    aux_critic_num_parallel: int = 2
    discriminator_hidden_dim: int = 1024
    discriminator_hidden_layers: int = 3
    lr_f: float = 3.0e-4
    lr_b: float = 1.0e-5
    lr_actor: float = 3.0e-4
    lr_critic: float = 3.0e-4
    lr_discriminator: float = 1.0e-5
    lr_aux_critic: float = 3.0e-4
    weight_decay: float = 0.0
    weight_decay_discriminator: float = 0.0
    clip_grad_norm: float = 0.0
    fb_target_tau: float = 0.01
    critic_target_tau: float = 0.005
    ortho_coef: float = 100.0
    train_goal_ratio: float = 0.2
    fb_pessimism_penalty: float = 0.0
    actor_pessimism_penalty: float = 0.5
    critic_pessimism_penalty: float = 0.5
    aux_critic_pessimism_penalty: float = 0.5
    stddev_clip: float = 0.3
    q_loss_coef: float = 0.0
    batch_size: int = 1024
    discount: float = 0.98
    use_mix_rollout: bool = True
    update_z_every_step: int = 100
    z_buffer_size: int = 8192
    rollout_expert_trajectories: bool = True
    rollout_expert_trajectories_length: int = 250
    rollout_expert_trajectories_percentage: float = 0.5
    expert_asm_ratio: float = 0.6
    relabel_ratio: float = 0.8
    grad_penalty_discriminator: float = 10.0
    reg_coeff: float = 0.05
    reg_coeff_aux: float = 0.02
    scale_reg: bool = True
    # Shared FB/aux critic trunk (UFO --agent fb default).
    shared_critic: bool = True
    z_geometry: str = "hypersphere"
    poincare_radius: float = 1.0
    poincare_eps: float = 1e-6
    # TeCH (UFO --agent tech) hyperparameters.
    tech_lr_goal_encoder: float = 8.0e-7
    tech_lr_actor: float = 5.0e-5
    tech_lr_critic: float = 5.0e-5
    tech_lr_discriminator: float = 2.0e-6
    tech_lr_aux_critic: float = 2.0e-5
    tech_update_z_every_step: int = 10
    tech_relabel_ratio: float = 0.4
    use_tech_pretrain: bool = True
    tech_pretrain_env_steps: int = 200_000
    dual_reg: bool = True
    dual_lam_init: float = 3000.0
    lr_dual_lam: float = 4.0e-5
    dual_slack: float = 1.0
    tech_softplus_scale: float = 500.0
    tech_softplus_beta: float = 0.01
    tech_te_during_rl: bool = True
    tech_reward_scale: float = 1.0
    disc_reward_coef: float = 0.5
    tech_reg_coeff_disc: float = 0.03
    tech_reg_coeff_aux: float = 0.01
    # I-BFM LOGO.
    ibfm_logo_enabled: bool = True
    ibfm_local_coef: float = 4.0 / 7.0
    ibfm_goal_coef: float = 3.0 / 7.0
    ibfm_residual_coef: float = 0.02
    ibfm_future_horizon: int = 8
    # P-BFM perception / command components.
    pbfm_depth_key: str = "depth_image"
    pbfm_depth_channels: int = 8
    pbfm_depth_height: int = 18
    pbfm_depth_width: int = 32
    pbfm_depth_latent_dim: int = 256
    pbfm_depth_frame_feature_dim: int = 128
    pbfm_depth_first_conv_stride: int = 2
    pbfm_estimated_velocity_enabled: bool = True
    pbfm_velocity_supervision_updates_depth: bool = False
    pbfm_heading_context_enabled: bool = True
    pbfm_velocity_critic_enabled: bool = True
    # Run controls.
    num_envs: int = 4096
    num_env_steps: int = 30_000_000
    update_agent_every: int = 500
    num_seed_steps: int = 50_000
    num_agent_updates: int = 50
    buffer_size: int = 5_000_000
    buffer_device: str = "cpu"
    seed: int = 0
    checkpoint_every_steps: int = 5_000_000
    log_every_steps: int = 100_000
    autosave_buffer: bool = False
    # Miscellaneous.
    compile: bool = False
    amp: str = "none"
    save_buffer: bool = False

    def __post_init__(self) -> None:
        normalized = str(self.algorithm).strip().lower()
        aliases = {"fb_cpr_aux": "fb", "fb": "fb", "tech": "tech", "ibfm": "ibfm", "pbfm": "pbfm"}
        if normalized not in aliases:
            raise ValueError(
                f"Unsupported UFO algorithm {self.algorithm!r}; choose from fb, tech, ibfm, pbfm"
            )
        self.algorithm = aliases[normalized]

    def model_config(self) -> FBModelConfig:
        return FBModelConfig(
            z_dim=self.z_dim,
            norm_z=self.norm_z,
            actor_std=self.actor_std,
            seq_length=self.seq_length,
            history_length=self.history_length,
            f=ForwardArchiConfig(
                hidden_dim=self.f_hidden_dim,
                hidden_layers=self.f_hidden_layers,
                embedding_layers=self.f_embedding_layers,
                model=self.f_model,
                num_parallel=self.f_num_parallel,
            ),
            b=BackwardArchiConfig(
                hidden_dim=self.b_hidden_dim,
                hidden_layers=self.b_hidden_layers,
                norm=self.b_norm,
            ),
            actor=ActivatorArchiConfig(
                hidden_dim=self.actor_hidden_dim,
                hidden_layers=self.actor_hidden_layers,
                embedding_layers=self.actor_embedding_layers,
                model=self.actor_model,
            ),
            critic=ForwardArchiConfig(
                hidden_dim=self.critic_hidden_dim,
                hidden_layers=self.critic_hidden_layers,
                embedding_layers=self.critic_embedding_layers,
                model=self.critic_model,
                num_parallel=self.critic_num_parallel,
            ),
            aux_critic=ForwardArchiConfig(
                hidden_dim=self.aux_critic_hidden_dim,
                hidden_layers=self.aux_critic_hidden_layers,
                embedding_layers=self.aux_critic_embedding_layers,
                model=self.aux_critic_model,
                num_parallel=self.aux_critic_num_parallel,
            ),
            discriminator=DiscriminatorArchiConfig(
                hidden_dim=self.discriminator_hidden_dim,
                hidden_layers=self.discriminator_hidden_layers,
            ),
            shared_critic=self.shared_critic if self.algorithm != "tech" else False,
            z_geometry=self.z_geometry,
            poincare_radius=self.poincare_radius,
            poincare_eps=self.poincare_eps,
        )

    def train_config(self) -> FBCTrainConfig:
        common = dict(
            lr_f=self.lr_f,
            lr_b=self.lr_b,
            lr_actor=self.lr_actor,
            lr_critic=self.lr_critic,
            lr_discriminator=self.lr_discriminator,
            lr_aux_critic=self.lr_aux_critic,
            weight_decay=self.weight_decay,
            weight_decay_discriminator=self.weight_decay_discriminator,
            clip_grad_norm=self.clip_grad_norm,
            fb_target_tau=self.fb_target_tau,
            critic_target_tau=self.critic_target_tau,
            ortho_coef=self.ortho_coef,
            train_goal_ratio=self.train_goal_ratio,
            fb_pessimism_penalty=self.fb_pessimism_penalty,
            actor_pessimism_penalty=self.actor_pessimism_penalty,
            critic_pessimism_penalty=self.critic_pessimism_penalty,
            aux_critic_pessimism_penalty=self.aux_critic_pessimism_penalty,
            stddev_clip=self.stddev_clip,
            q_loss_coef=self.q_loss_coef,
            batch_size=self.batch_size,
            discount=self.discount,
            use_mix_rollout=self.use_mix_rollout,
            update_z_every_step=self.update_z_every_step,
            z_buffer_size=self.z_buffer_size,
            rollout_expert_trajectories=self.rollout_expert_trajectories,
            rollout_expert_trajectories_length=self.rollout_expert_trajectories_length,
            rollout_expert_trajectories_percentage=self.rollout_expert_trajectories_percentage,
            expert_asm_ratio=self.expert_asm_ratio,
            relabel_ratio=self.relabel_ratio,
            grad_penalty_discriminator=self.grad_penalty_discriminator,
            reg_coeff=self.reg_coeff,
            reg_coeff_aux=self.reg_coeff_aux,
            scale_reg=self.scale_reg,
            logo_enabled=bool(self.ibfm_logo_enabled) if self.algorithm == "ibfm" else False,
            logo_local_coef=self.ibfm_local_coef,
            logo_goal_coef=self.ibfm_goal_coef,
            logo_residual_coef=self.ibfm_residual_coef,
            logo_horizon=self.ibfm_future_horizon,
        )
        if self.algorithm == "tech":
            tech_common = {
                key: value
                for key, value in common.items()
                if key
                not in {
                    "lr_actor",
                    "lr_critic",
                    "lr_discriminator",
                    "lr_aux_critic",
                    "update_z_every_step",
                    "relabel_ratio",
                }
            }
            return TeCHTrainConfig(
                **tech_common,
                lr_goal_encoder=self.tech_lr_goal_encoder,
                lr_actor=self.tech_lr_actor,
                lr_critic=self.tech_lr_critic,
                lr_discriminator=self.tech_lr_discriminator,
                lr_aux_critic=self.tech_lr_aux_critic,
                update_z_every_step=self.tech_update_z_every_step,
                relabel_ratio=self.tech_relabel_ratio,
                use_tech_pretrain=self.use_tech_pretrain,
                tech_pretrain_env_steps=self.tech_pretrain_env_steps,
                dual_reg=self.dual_reg,
                dual_lam_init=self.dual_lam_init,
                lr_dual_lam=self.lr_dual_lam,
                dual_slack=self.dual_slack,
                tech_softplus_scale=self.tech_softplus_scale,
                tech_softplus_beta=self.tech_softplus_beta,
                tech_te_during_rl=self.tech_te_during_rl,
                tech_reward_scale=self.tech_reward_scale,
                disc_reward_coef=self.disc_reward_coef,
                reg_coeff_disc=self.tech_reg_coeff_disc,
                reg_coeff_aux_tech=self.tech_reg_coeff_aux,
            )
        return FBCTrainConfig(**common)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunConfig:
    """Run controls of a training invocation."""

    iterations: int = 1000
    log_every: int = 1
    checkpoint_every: int = 1000


def validate_model_config(cfg: FBModelConfig) -> None:
    if cfg.z_geometry not in {"hypersphere", "poincare_ball"}:
        raise ValueError(f"Unsupported z_geometry {cfg.z_geometry!r}")
    if cfg.poincare_radius <= 0 or cfg.poincare_eps <= 0:
        raise ValueError("poincare_radius and poincare_eps must be positive")
    if cfg.z_dim <= 0:
        raise ValueError("z_dim must be positive")
    if cfg.seq_length <= 0:
        raise ValueError("seq_length must be positive")
    if cfg.history_length != HISTORY_LENGTH:
        raise ValueError(
            f"UFO pi_plus observation contract uses history_length={HISTORY_LENGTH}, "
            f"got {cfg.history_length}"
        )
    if cfg.f.hidden_dim <= 0 or cfg.b.hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    if cfg.f.model not in {"simple", "residual"}:
        raise ValueError(f"Unsupported forward model {cfg.f.model!r}")
    if cfg.actor.model not in {"simple", "residual"}:
        raise ValueError(f"Unsupported actor model {cfg.actor.model!r}")
    if cfg.critic.model not in {"simple", "residual"}:
        raise ValueError(f"Unsupported critic model {cfg.critic.model!r}")
    if cfg.aux_critic.model not in {"simple", "residual"}:
        raise ValueError(f"Unsupported aux_critic model {cfg.aux_critic.model!r}")
    if cfg.f.embedding_layers < 2:
        raise ValueError("f.embedding_layers must be >= 2")
    if cfg.f.hidden_layers < 1:
        raise ValueError("f.hidden_layers must be >= 1")
    if cfg.f.num_parallel < 1 or cfg.critic.num_parallel < 1 or cfg.aux_critic.num_parallel < 1:
        raise ValueError("ensemble num_parallel must be >= 1")


def _from_mapping(cls: type[Any], mapping: Mapping[str, Any]) -> Any:
    names = {item.name for item in fields(cls)}
    unknown = sorted(set(mapping) - names)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {unknown}")
    return cls(**dict(mapping))


def build_learner_config(raw: Mapping[str, Any]) -> UFOConfig:
    """Validate a resolved ``algo`` mapping and build :class:`UFOConfig`."""
    names = {item.name for item in fields(UFOConfig)}
    unknown = sorted(str(key) for key in set(raw) - names)
    if unknown:
        raise ValueError(f"Unknown algo keys {unknown}; see UFOConfig")
    values = {name: raw[name] for name in names if name in raw}
    if "relabel_ratio" in values and values["relabel_ratio"] is not None:
        values["relabel_ratio"] = float(values["relabel_ratio"])
    return UFOConfig(**values)


__all__ = [
    "ActivatorArchiConfig",
    "UFOConfig",
    "BackwardArchiConfig",
    "DiscriminatorArchiConfig",
    "FBCTrainConfig",
    "FBModelConfig",
    "ForwardArchiConfig",
    "RunConfig",
    "TeCHTrainConfig",
    "build_learner_config",
    "validate_model_config",
]

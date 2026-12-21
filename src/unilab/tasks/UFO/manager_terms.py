"""Manager-Based terms for the pi_plus UFO task.

The task mirrors the upstream UFO/HumanoidVerse training environment scaled
to pi_plus:

- a command term owns the pi_plus reference-motion library, reset sampling,
  observation/privileged-state construction, observation noise, and the
  auxiliary penalty rewards used by the FB-CPR-Aux auxiliary critic;
- an action term maps the policy's ``[-1, 1]`` action to position targets with
  the upstream ``normalize_action`` + ``action_rescale`` recipe;
- events implement the upstream friction/CoM/default-joint-offset domain
  randomization (push and link-mass randomization are left as documented
  extensions).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from unilab.base.reset_selection import ResetSelection, fill_rows_, is_reset_selection
from unilab.base.reset_selectors import resolve_reset_env_ids
from unilab.envs.mdp.events import PushBySettingVelocity, RandomizeRigidBodyMass
from unilab.managers import (
    ActionTerm,
    ActionTermCfg,
    CommandTerm,
    CommandTermCfg,
    EventTermCfg,
    ManagerTermBase,
    SceneEntityCfg,
)
from unilab.tasks.supermimic.contracts.geometry import (
    axis_angle_to_mat,
    mat_to_quat,
    matmul,
    matvec,
    quat_to_mat,
)

from .obs import (
    HISTORY_ACTOR_DIM,
    HISTORY_LENGTH,
    LAST_ACTION_DIM,
    STATE_DIM,
    add_state_noise,
    privileged_dim,
    privileged_from_bodies,
    state_components,
    state_vector,
)
from .robot import (
    ANKLE_ROLL_INDICES,
    AUX_REWARD_NAMES,
    BFM_ACTION_CLIP_VALUE,
    BFM_ACTION_SCALE,
    BFM_NORMALIZE_ACTION_FROM,
    BFM_NORMALIZE_ACTION_TO,
    COLLISION_GEOM_NAMES,
    FOOT_BODIES,
    JOINT_EFFORT,
    JOINT_STIFFNESS,
    NUM_JOINTS,
    PI_PLUS_JOINT_NAMES,
    ROOT_BODY,
    joint_key,
)

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers.types import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _command(env: "ManagerBasedRlEnv", command_name: str = "motion") -> "UFOCommand":
    try:
        command = env.command_manager.get_term(command_name)
    except KeyError as exc:
        raise KeyError(f"UFO command term '{command_name}' not found") from exc
    if not isinstance(command, UFOCommand):
        raise TypeError(
            f"Command term '{command_name}' is {type(command).__name__}, expected UFOCommand"
        )
    return command


@dataclass(kw_only=True)
class UFOCommandCfg(CommandTermCfg):
    """Hydra-owned UFO motion, randomization, and reward parameters."""

    entity_name: str = "robot"
    motion_files: list[str]
    mjcf_path: str
    eval_mode: bool = False
    src_fps: float = 30.0
    reset_noise_scale: float = 0.0
    lie_down_init: bool = True
    lie_down_prob: float = 0.3
    lie_down_root_z: float = 0.15
    max_episode_steps: int = 500
    obs_noise: bool = True
    soft_dof_pos_limit: float = 0.95
    soft_dof_vel_limit: float = 0.95
    soft_torque_limit: float = 0.95
    foot_contact_height: float = 0.06
    undesired_contact_height: float = 0.04
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> "UFOCommand":
        return UFOCommand(self, env)


class UFOCommand(CommandTerm):
    """Reference motion sampling, state/privileged observations, and aux rewards."""

    cfg: UFOCommandCfg
    supports_reset_selection: ClassVar[bool] = True

    def __init__(self, cfg: UFOCommandCfg, env: "ManagerBasedRlEnv"):
        self._validate_cfg(cfg)
        super().__init__(cfg, env)
        from unilab.tasks.supermimic.kinematics import PiPlusKinematics
        from unilab.tasks.supermimic.motion import MotionLib

        self.robot = cast("Entity", env.scene[cfg.entity_name])
        if tuple(self.robot.joint_names) != tuple(PI_PLUS_JOINT_NAMES):
            raise ValueError("UFO requires the pi_plus natural joint order")
        device = self._device
        self.kin = PiPlusKinematics(cfg.mjcf_path, device)
        self.motion = MotionLib(cfg.motion_files, self.kin, device, src_fps=cfg.src_fps)
        self.body_names = tuple(self.kin.body_names)
        if ROOT_BODY not in self.body_names:
            raise ValueError(f"UFO pi_plus skeleton is missing root body {ROOT_BODY!r}")
        self.foot_ids = tuple(self.body_names.index(name) for name in FOOT_BODIES)
        self.nonfoot_ids = tuple(
            index for index, name in enumerate(self.body_names) if name not in FOOT_BODIES
        )
        self.default_q = self.robot.data.default_joint_pos(device).clone()
        if self.default_q.shape != (self.num_envs, NUM_JOINTS):
            raise ValueError(
                f"UFO default joint positions have shape {self.default_q.shape}; "
                f"expected {(self.num_envs, NUM_JOINTS)}"
            )
        self.default_q_offset = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=device
        )
        self.com_offset = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.friction_scale = torch.ones((self.num_envs,), dtype=torch.float32, device=device)
        self.eval_mode = bool(cfg.eval_mode)
        self.obs_noise = bool(cfg.obs_noise) and not self.eval_mode
        self.max_episode_steps = 10**9 if self.eval_mode else int(cfg.max_episode_steps)
        self._env_origins = env.scene.env_origins(device)
        self.f = torch.zeros(self.num_envs, dtype=torch.int64, device=device)
        self.a_prev = torch.zeros((self.num_envs, NUM_JOINTS), dtype=torch.float32, device=device)
        self.pending_action_norm = torch.zeros_like(self.a_prev)
        self.ep_step = torch.zeros(self.num_envs, dtype=torch.int64, device=device)
        self._aux_rewards: dict[str, torch.Tensor] = {
            name: torch.zeros(self.num_envs, dtype=torch.float32, device=device)
            for name in AUX_REWARD_NAMES
        }
        # Precomputed hardware constants.
        self._kp = torch.tensor(
            [JOINT_STIFFNESS[joint_key(name)] for name in PI_PLUS_JOINT_NAMES],
            dtype=torch.float32,
            device=device,
        )
        self._effort = torch.tensor(
            [JOINT_EFFORT[joint_key(name)] for name in PI_PLUS_JOINT_NAMES],
            dtype=torch.float32,
            device=device,
        )
        middle = (self.kin.q_lo + self.kin.q_hi) * 0.5
        half = (self.kin.q_hi - self.kin.q_lo) * 0.5
        self._soft_lo = middle - half * cfg.soft_dof_pos_limit
        self._soft_hi = middle + half * cfg.soft_dof_pos_limit
        self._priv_dim = privileged_dim(len(self.body_names))
        self._q_lo = self.kin.q_lo
        self._q_hi = self.kin.q_hi
        # Reset noise draw bounds (upstream init_noise_scale; zero disables).
        self._reset_noise_scale = float(cfg.reset_noise_scale)
        self._requested_frames: torch.Tensor | None = None
        self._requested_env_ids: torch.Tensor | None = None

    @staticmethod
    def _validate_cfg(cfg: UFOCommandCfg) -> None:
        if not cfg.motion_files:
            raise ValueError("UFOCommandCfg motion_files must be non-empty")
        if not cfg.mjcf_path:
            raise ValueError("UFOCommandCfg mjcf_path must be non-empty")
        if cfg.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        if not 0.0 <= cfg.lie_down_prob <= 1.0:
            raise ValueError("lie_down_prob must be in [0, 1]")
        if not math.isfinite(cfg.src_fps) or cfg.src_fps <= 0.0:
            raise ValueError("src_fps must be finite and positive")
        if cfg.reset_noise_scale < 0.0:
            raise ValueError("reset_noise_scale must be non-negative")

    # ------------------------------------------------------------ state reads
    @property
    def command(self) -> torch.Tensor:
        return self.f.unsqueeze(-1)

    @property
    def privileged_state_dim(self) -> int:
        return self._priv_dim

    @property
    def obs_dims(self) -> dict[str, int]:
        return {
            "state": STATE_DIM,
            "privileged_state": self._priv_dim,
            "last_action": LAST_ACTION_DIM,
            "history_actor": HISTORY_LENGTH * 72,
        }

    @property
    def aux_reward_names(self) -> tuple[str, ...]:
        return AUX_REWARD_NAMES

    def state(self):
        """Return ``(root_p, root_R, root_v, root_w, joint_pos, joint_vel)``."""
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is None or not read_plan.ready:
            return self.motion.ref_state(self.f)
        body = read_plan.body_tensor_view(self.robot, (ROOT_BODY,))
        joint = read_plan.joint_tensor_view(self.robot)
        return (
            body.pos_w[:, 0] - self._env_origins,
            quat_to_mat(body.quat_w[:, 0]),
            body.lin_vel_w[:, 0],
            body.ang_vel_w[:, 0],
            joint.joint_pos,
            joint.joint_vel,
        )

    def _default_pose(self) -> torch.Tensor:
        return self.default_q + self.default_q_offset

    def observation(self) -> torch.Tensor:
        p, R, v, w, q, qd = self.state()
        components = state_components(p, R, v, w, q, qd, self._default_pose())
        state = state_vector(components)
        if self.obs_noise:
            state = add_state_noise(state)
        return state

    def privileged_obs(self) -> torch.Tensor:
        p, R, v, w, q, qd = self.state()
        body_p, body_R, body_v, body_w = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)
        return privileged_from_bodies(p, R, body_p, body_R, body_v, body_w)

    def obs_dict(self, state_vec: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Current observation keys (without history; the learner owns history)."""
        if state_vec is None:
            state_vec = self.observation()
        return {
            "state": state_vec,
            "privileged_state": self.privileged_obs(),
            "last_action": self.a_prev.clone(),
        }

    def aux_rewards(self) -> dict[str, torch.Tensor]:
        return {name: value.clone() for name, value in self._aux_rewards.items()}

    def weighted_aux_reward(self) -> torch.Tensor:
        from .robot import AUX_REWARD_SCALING

        total = torch.zeros(self.num_envs, dtype=torch.float32, device=self._device)
        for name, raw in self._aux_rewards.items():
            total = total + AUX_REWARD_SCALING.get(name, 0.0) * raw
        return total

    # ------------------------------------------------------------ aux rewards
    @torch.no_grad()
    def compute_aux_rewards(
        self, action_norm: torch.Tensor, prev_action_norm: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute the upstream UFO auxiliary penalty terms for pi_plus."""
        p, R, v, w, q, qd = self.state()
        default_pose = self._default_pose()
        body_p, body_R, body_v, body_w = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)
        foot_ids = list(self.foot_ids)
        foot_z = body_p[..., foot_ids, 2]
        contact = (foot_z < self.cfg.foot_contact_height).float()
        foot_R = body_R[..., foot_ids, :, :]
        gravity_z = torch.tensor([0.0, 0.0, -1.0], device=self._device)
        foot_gravity = matvec(foot_R.transpose(-1, -2), gravity_z.expand(*foot_R.shape[:-2], 3))
        feet_ori = (torch.sqrt((foot_gravity[..., :2] ** 2).sum(dim=-1) + 1e-12) * contact).sum(-1)
        foot_vel = body_v[..., foot_ids, :]
        slippage = (torch.linalg.norm(foot_vel, dim=-1) * contact).sum(-1)
        nonfoot_z = body_p[..., list(self.nonfoot_ids), 2]
        undesired_contact = (
            nonfoot_z.min(dim=-1).values < self.cfg.undesired_contact_height
        ).float()
        ankle_roll = (q[..., list(ANKLE_ROLL_INDICES)] ** 2).sum(-1)
        out_of_pos_limits = (torch.relu(q - self._soft_hi) + torch.relu(self._soft_lo - q)).sum(-1)
        ratio = self._effort / self._kp
        target = default_pose + BFM_ACTION_SCALE * ratio * action_norm
        torques = torch.clamp(self._kp * (target - q), -self._effort, self._effort)
        penalty_torques = (torques**2).sum(-1)
        limits_torque = torch.relu(torques.abs() - self.cfg.soft_torque_limit * self._effort).sum(
            -1
        )
        action_rate = ((action_norm - prev_action_norm) ** 2).sum(-1)
        return {
            "penalty_torques": penalty_torques,
            "penalty_action_rate": action_rate,
            "limits_dof_pos": out_of_pos_limits,
            "limits_torque": limits_torque,
            "penalty_undesired_contact": undesired_contact,
            "penalty_feet_ori": feet_ori,
            "penalty_ankle_roll": ankle_roll,
            "penalty_slippage": slippage,
        }

    # ----------------------------------------------------------- reset/update
    def _sample_frames(self, count: int) -> torch.Tensor:
        """Sample uniform frames from the motion library (uniform over clips)."""
        clips = torch.randint(0, len(self.motion.names), (count,), device=self._device)
        starts = self.motion.clip_start[clips]
        lengths = self.motion.clip_len[clips]
        offsets = (torch.rand(count, device=self._device) * lengths.float()).long()
        offsets = torch.minimum(offsets, lengths - 1)
        return starts + offsets

    def request_frames(self, frames: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Pin the frames used by the next full or selected reset."""
        if not isinstance(frames, torch.Tensor):
            raise TypeError("UFO reset frames must be a torch.Tensor")
        if frames.dtype not in (torch.int32, torch.int64):
            raise TypeError("UFO reset frames must use an integer dtype")
        if not torch.all((frames >= 0) & (frames < self.motion.num_frames)):
            raise ValueError("UFO reset frames are outside the motion library")
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.int64, device=self._device)
            expected = self.num_envs
        else:
            ids = resolve_reset_env_ids(
                env_ids,
                num_envs=self.num_envs,
                device=self._device,
                owner="UFOCommand.request_frames",
            )
            if isinstance(ids, ResetSelection):
                raise TypeError("request_frames requires explicit env ids, not a ResetSelection")
            expected = ids.numel()
        if frames.shape != (expected,):
            raise ValueError(
                f"UFO reset frames must have shape ({expected},), got {tuple(frames.shape)}"
            )
        self._requested_frames = frames.to(device=self._device, dtype=torch.int64).clone()
        self._requested_env_ids = ids

    def reset(
        self,
        env_ids: torch.Tensor | slice | ResetSelection | None = None,
        *,
        publish_metrics: bool = True,
    ) -> dict[str, float]:
        del publish_metrics
        if isinstance(env_ids, slice):
            raise TypeError("UFOCommand resets take env ids or a ResetSelection, not a slice")
        ids = resolve_reset_env_ids(
            env_ids, num_envs=self.num_envs, device=self._device, owner="UFOCommand.reset"
        )
        reset_mask = self._reset_mask_buffer.resolve(ids, owner="UFOCommand.reset")
        count = self.num_envs
        if self._requested_frames is not None:
            assert self._requested_env_ids is not None
            if isinstance(ids, ResetSelection):
                raise TypeError("requested-frame resets require explicit env ids")
            if not torch.equal(ids, self._requested_env_ids):
                raise ValueError(
                    "UFO requested-frame reset environment IDs do not match the request"
                )
            requested = torch.full(
                (self.num_envs,),
                int(self._requested_frames[0].item()) if self._requested_frames.numel() else 0,
                dtype=torch.int64,
                device=self._device,
            )
            requested[self._requested_env_ids] = self._requested_frames
            self._requested_frames = None
            self._requested_env_ids = None
            sampled_frames = requested
        else:
            sampled_frames = self._sample_frames(count)
        full_frames = torch.where(reset_mask, sampled_frames, self.f)
        p, rotation, v, w, q, qd = (value.clone() for value in self.motion.ref_state(full_frames))
        if self.cfg.lie_down_init and not self.eval_mode and self.cfg.lie_down_prob > 0.0:
            lie_mask = (self._rng.random((count,)) < self.cfg.lie_down_prob) & reset_mask
            p[:, 2] = torch.where(
                lie_mask, torch.full_like(p[:, 2], self.cfg.lie_down_root_z), p[:, 2]
            )
            sign = torch.where(
                self._rng.random((count,)) < 0.5,
                torch.ones(count, device=self._device),
                -torch.ones(count, device=self._device),
            )
            angle = sign * (-math.pi / 2.0)
            axis = torch.zeros((count, 3), dtype=torch.float32, device=self._device)
            axis[:, 0] = 1.0
            rot_x = axis_angle_to_mat(axis, angle)
            rotated = matmul(rot_x, rotation)
            rotation = torch.where(lie_mask[:, None, None], rotated, rotation)
        if self._reset_noise_scale > 0.0 and not self.eval_mode:
            std = self._reset_noise_scale
            from unilab.tasks.supermimic.contracts.geometry import so3_exp

            p = p + self._rng.standard_normal((count, 3)) * (0.05 * std)
            rot_noise = self._rng.standard_normal((count, 3)) * (math.radians(10.0) * std)
            rotation = matmul(so3_exp(rot_noise), rotation)
            v = v + self._rng.standard_normal((count, 3)) * (0.01 * std)
            w = w + self._rng.standard_normal((count, 3)) * (0.01 * std)
            q = q + self._rng.standard_normal((count, NUM_JOINTS)) * (0.1 * std)
            qd = qd + self._rng.standard_normal((count, NUM_JOINTS)) * (0.15 * std)
        q = torch.clamp(q, self._q_lo, self._q_hi)

        self.f.copy_(full_frames)
        self.a_prev.copy_(
            torch.where(reset_mask[:, None], torch.zeros_like(self.a_prev), self.a_prev)
        )
        self.pending_action_norm.copy_(
            torch.where(
                reset_mask[:, None],
                torch.zeros_like(self.pending_action_norm),
                self.pending_action_norm,
            )
        )
        self.ep_step.copy_(torch.where(reset_mask, torch.zeros_like(self.ep_step), self.ep_step))
        for name in AUX_REWARD_NAMES:
            self._aux_rewards[name] = torch.where(
                reset_mask, torch.zeros_like(self._aux_rewards[name]), self._aux_rewards[name]
            )
        self.time_left.copy_(
            torch.where(
                reset_mask,
                torch.full_like(self.time_left, self._resampling_time_range[0]),
                self.time_left,
            )
        )
        self.command_counter.copy_(
            torch.where(reset_mask, torch.zeros_like(self.command_counter), self.command_counter)
        )
        root_state = torch.cat((p + self._env_origins, mat_to_quat(rotation), v, w), dim=-1)
        self.robot.write_motion_state_tensor_to_sim(
            root_state=root_state,
            position=q,
            velocity=qd,
            reset_mask=reset_mask,
        )
        return {}

    def _update_metrics(self) -> None:
        return

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        del reset_mask

    def _update_command(self) -> None:
        current_action = self.pending_action_norm
        self._aux_rewards = self.compute_aux_rewards(current_action, self.a_prev)
        self.a_prev.copy_(current_action)
        self.f.add_(1)
        self.ep_step.add_(1)

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        del reset_mask

    def post_compute_reset(self) -> None:
        return


@dataclass(kw_only=True)
class UFOActionCfg(ActionTermCfg):
    """UFO policy-action term (normalize + rescale into joint targets)."""

    entity_name: str = "robot"
    command_name: str = "motion"
    action_scale: float = BFM_ACTION_SCALE
    action_clip_value: float = BFM_ACTION_CLIP_VALUE
    normalize_action_from: float = BFM_NORMALIZE_ACTION_FROM
    normalize_action_to: float = BFM_NORMALIZE_ACTION_TO
    action_rescale: bool = True

    def build(self, env: "ManagerBasedRlEnv") -> "UFOAction":
        return UFOAction(self, env)


class UFOAction(ActionTerm):
    """Apply normalized/rescaled position targets to the pi_plus actuators."""

    cfg: UFOActionCfg
    supports_reset_selection: ClassVar[bool] = True

    def __init__(self, cfg: UFOActionCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._command = _command(env, cfg.command_name)
        if self._command.robot is not self._entity:
            raise ValueError("UFO action and command must control the same entity")
        self._policy_actions = torch.zeros(
            (self.num_envs, NUM_JOINTS), dtype=torch.float32, device=env.device
        )
        self._norm_actions = torch.zeros_like(self._policy_actions)
        self._target = torch.zeros_like(self._policy_actions)
        ratio = torch.tensor(
            [
                JOINT_EFFORT[joint_key(name)] / JOINT_STIFFNESS[joint_key(name)]
                for name in PI_PLUS_JOINT_NAMES
            ],
            dtype=torch.float32,
            device=env.device,
        )
        if cfg.action_rescale:
            self._scale = cfg.action_scale * ratio
        else:
            self._scale = torch.full_like(ratio, cfg.action_scale)
        self._policy_limit = float(cfg.normalize_action_from)
        self._rescale = float(cfg.normalize_action_to) / float(cfg.normalize_action_from)
        self._clip_value = float(cfg.action_clip_value)

    @property
    def action_dim(self) -> int:
        return NUM_JOINTS

    @property
    def raw_action(self) -> torch.Tensor:
        return self._policy_actions

    @property
    def normalized_action(self) -> torch.Tensor:
        return self._norm_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        policy = actions.to(device=self._policy_actions.device, dtype=torch.float32)
        if policy.shape != self._policy_actions.shape:
            raise ValueError(
                f"UFO actions must have shape {tuple(self._policy_actions.shape)}, "
                f"got {tuple(policy.shape)}"
            )
        policy = torch.clamp(policy, -self._policy_limit, self._policy_limit)
        self._policy_actions.copy_(policy)
        self._norm_actions.copy_(
            torch.clamp(policy * self._rescale, -self._clip_value, self._clip_value)
        )

    def apply_actions(self) -> None:
        default_pose = self._command.default_q + self._command.default_q_offset
        self._target.copy_(default_pose + self._scale * self._norm_actions)
        cast("Entity", self._entity).set_full_width_joint_position_target(self._target)
        self._command.pending_action_norm.copy_(self._norm_actions)

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        fill_rows_(self._policy_actions, env_ids, 0.0)
        fill_rows_(self._norm_actions, env_ids, 0.0)
        fill_rows_(self._target, env_ids, 0.0)


# ---------------------------------------------------------------- observations
def bfm_state_obs(env: "ManagerBasedRlEnv", command_name: str = "motion") -> torch.Tensor:
    return _command(env, command_name).observation()


def bfm_privileged_obs(env: "ManagerBasedRlEnv", command_name: str = "motion") -> torch.Tensor:
    return _command(env, command_name).privileged_obs()


def ufo_reward(env: "ManagerBasedRlEnv", command_name: str = "motion") -> torch.Tensor:
    return _command(env, command_name).weighted_aux_reward()


def ufo_timeout(env: "ManagerBasedRlEnv", command_name: str = "motion") -> torch.Tensor:
    command = _command(env, command_name)
    # Termination is evaluated before the command's post-physics step increment.
    return command.ep_step + 1 >= command.max_episode_steps


# ------------------------------------------------------------ domain random.
class UFODomainRandomizationEvent(ManagerTermBase):
    """Upstream UFO friction / CoM / default-pose randomization.

    Startup: samples the per-world base CoM offset once and records it in the
    reset baseline. Reset: samples per-episode friction scale and default joint
    offsets. Link-mass randomization uses the built-in ``randomize_rigid_body_mass``
    event and push robots use :class:`UFOPushBySettingVelocity` (configured in
    ``conf/ufo/task/pi_plus_ufo/base.yaml``).
    """

    uses_startup_rows = True
    supports_reset_selection: ClassVar[bool] = True

    def __init__(self, cfg: EventTermCfg, env: "ManagerBasedRlEnv"):
        super().__init__(env)
        if cfg.mode not in ("startup", "reset"):
            raise ValueError("UFODomainRandomizationEvent requires startup or reset mode")
        self._startup = cfg.mode == "startup"
        self._command_name = str(cfg.params.get("command_name", "motion"))
        self._randomize_friction = bool(cfg.params.get("randomize_friction", True))
        self._randomize_com = bool(cfg.params.get("randomize_base_com", True))
        self._randomize_default_q = bool(cfg.params.get("randomize_default_dof_pos", True))
        self._friction_range = tuple(cfg.params.get("friction_range", (0.5, 1.25)))
        self._com_range = tuple(cfg.params.get("base_com_range", (-0.02, 0.02)))
        self._default_q_range = tuple(cfg.params.get("default_dof_pos_range", (-0.02, 0.02)))
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        if not isinstance(asset_cfg, SceneEntityCfg):
            raise TypeError("UFODomainRandomizationEvent asset_cfg must be SceneEntityCfg")
        self._robot = cast("Entity", env.scene[asset_cfg.name])
        self._geom_ids = None
        self._friction_defaults = None
        if self._randomize_friction:
            geom_ids = asset_cfg.geom_ids
            if geom_ids is None:
                geom_ids = [
                    self._robot.geom_names.index(name)
                    for name in COLLISION_GEOM_NAMES
                    if name in self._robot.geom_names
                ]
            self._geom_ids, self._friction_defaults = self._robot.bind_geom_friction_write(
                geom_ids, term_name="ufo_domain_randomization"
            )
        torso_ids, _ = self._robot.find_bodies("base_link", preserve_order=True)
        self._torso_ids, self._ipos_defaults = self._robot.bind_body_ipos_write(
            torso_ids, term_name="ufo_domain_randomization"
        )

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | ResetSelection | None,
        command_name: str = "motion",
        **kwargs: Any,
    ) -> None:
        del command_name, kwargs
        command = _command(env, self._command_name)
        if is_reset_selection(env_ids):
            ids = cast(ResetSelection, env_ids).mask.nonzero(as_tuple=False).flatten()
        else:
            ids = resolve_reset_env_ids(
                cast("torch.Tensor | None", env_ids),
                num_envs=env.num_envs,
                device=env.device,
                owner="UFODomainRandomizationEvent",
            )
        if ids.numel() == 0:
            return
        if self._startup:
            if not self._randomize_com:
                command.com_offset[ids] = 0.0
            elif command.eval_mode:
                command.com_offset[ids] = 0.0
            else:
                low, high = self._com_range
                command.com_offset[ids] = env.rng.uniform(low, high, (ids.numel(), 3))
            ipos = self._selected_defaults(self._ipos_defaults, ids)
            ipos = ipos + command.com_offset[ids].unsqueeze(1)
            self._robot.record_startup_body_ipos_to_sim(
                ipos,
                body_ids=self._torso_ids,
                env_ids=ids,
                term_name="ufo_domain_randomization",
            )
        if self._randomize_friction:
            assert self._geom_ids is not None and self._friction_defaults is not None
            friction = self._selected_defaults(self._friction_defaults, ids)
            if command.eval_mode or not self._randomize_friction:
                command.friction_scale[ids] = 1.0
            else:
                low, high = self._friction_range
                command.friction_scale[ids] = env.rng.uniform(low, high, (ids.numel(),))
            friction[..., 0] = command.friction_scale[ids].unsqueeze(-1)
            self._robot.write_geom_friction_to_sim(
                friction,
                geom_ids=self._geom_ids,
                env_ids=ids,
                term_name="ufo_domain_randomization",
            )
        if not self._startup and self._randomize_default_q:
            if command.eval_mode:
                command.default_q_offset[ids] = 0.0
            else:
                low, high = self._default_q_range
                command.default_q_offset[ids] = env.rng.uniform(
                    low, high, (ids.numel(), NUM_JOINTS)
                )

    @staticmethod
    def _selected_defaults(defaults: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        values = defaults.to(device=ids.device, dtype=torch.float32)
        if values.ndim == 2:
            return values.expand((ids.numel(), *values.shape)).clone()
        if values.ndim == 3:
            return values.index_select(0, ids).clone()
        raise ValueError(f"Domain randomization defaults have invalid shape {values.shape}")


class UFOPushBySettingVelocity(PushBySettingVelocity):
    """Upstream push-robots event (interval root velocity kick), skipped in eval."""

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        velocity_range: dict[str, tuple[float, float]],
        asset_cfg: Any = None,
    ) -> None:
        try:
            command = env.command_manager.get_term("motion")
        except KeyError:
            command = None
        if command is not None and bool(getattr(command, "eval_mode", False)):
            return
        if asset_cfg is None:
            super().__call__(env, env_ids, velocity_range)
        else:
            super().__call__(env, env_ids, velocity_range, asset_cfg)


class UFORandomizeRigidBodyMass(RandomizeRigidBodyMass):
    """Built-in link-mass randomization, skipped in evaluation mode."""

    def __call__(
        self, env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, **kwargs: Any
    ) -> None:
        try:
            command = env.command_manager.get_term("motion")
        except KeyError:
            command = None
        if command is not None and bool(getattr(command, "eval_mode", False)):
            return
        super().__call__(env, env_ids, **kwargs)


__all__ = [
    "UFOAction",
    "UFOActionCfg",
    "UFOCommand",
    "UFOCommandCfg",
    "UFODomainRandomizationEvent",
    "UFOPushBySettingVelocity",
    "UFORandomizeRigidBodyMass",
    "bfm_privileged_obs",
    "ufo_reward",
    "bfm_state_obs",
    "ufo_timeout",
]

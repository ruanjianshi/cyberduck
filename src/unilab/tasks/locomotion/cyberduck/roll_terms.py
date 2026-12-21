"""Manager terms for the CyberDuck forward-roll (roulade) task.

Ported from the official pollen-robotics/microduck_rl roulade design
(``microduck_roulade_env_cfg.py`` + the roulade block of its ``mdp.py``) to the
UniLab Manager runtime and the CyberDuck 59/62 observation + 14-D action
contract.  The task is episodic and state-based (no phase clock / no reference
motion):

* rotation progress is the signed, continuous rotation about the fixed
  horizontal lateral axis recorded at spawn (the sagittal roll axis).  This is
  a true orientation integral: back-and-forth rocking cancels exactly, yaw
  spins and side rolls have no component about the axis, and reaching the
  completion gate requires physically rotating the trunk over the top
  (up-vector passing through inverted);
* like the official task, paid progress is the increment of the max-so-far
  frontier, capped at ``max_paid_rate`` and gated at payment time by ground
  support + sagittal flatness (airborne or side-roll advances are forfeited,
  not deferred); a head-ground contact with the flat top of the head in the
  first-quadrant window latches an "over-the-head" roll;
* landing rewards are gated on completion (and the head latch), so standing
  still earns nothing;
* mid-roll spawns (reverse curriculum) start a slice of episodes tucked at
  50-340 degrees with forward angular momentum and pre-filled accumulator.

CyberDuck-specific adaptations:
* root height is placed by MuJoCo FK (lowest collision geom 3 mm above floor)
  rather than the MicroDuck's fixed z ranges;
* standing height is CyberDuck's HOME height (0.2196 m);
* ``head_roll_link`` +z is the flat head-top normal (the box ``head_roll_geom``
  has no local rotation in ``cyberduck.xml``);
* support contact uses the scene contact sensors added to ``scene_flat.xml``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from unilab.envs.mdp.observations import joint_view
from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg
from unilab.managers.command_manager import CommandTerm, CommandTermCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.tasks.locomotion.common.manager_terms import require_real
from unilab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv

# Forward roll is positive body-frame pitch rate about body +y (face-down = +90
# deg pitch; verified with the MuJoCo model and the official MicroDuck sign).
_ROLL_FWD_SIGN = 1.0

_HEAD_LATCH_LO = math.radians(20.0)
_HEAD_LATCH_HI = math.radians(170.0)
_HEAD_TOP_DOWN_MIN = 0.3

# Sagittal flatness gate on the accumulator: body lateral-axis world-z, 0 when
# flat/sagittal and +-1 when rolled onto a shoulder.
_FLAT_FULL = 0.15
_FLAT_ZERO = 0.40
# Sagittal alignment gate on the orientation-based progress: body lateral axis
# must stay aligned with the initial lateral axis (1 = pure forward pitch).
_ALIGN_FULL = 0.95
_ALIGN_ZERO = 0.80

_STANCE_JOINT_NAMES = (
    "l_hip_yaw_joint",
    "l_hip_roll_joint",
    "l_hip_pitch_joint",
    "l_calf_joint",
    "neck_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "head_roll_joint",
    "r_hip_yaw_joint",
    "r_hip_roll_joint",
    "r_hip_pitch_joint",
    "r_calf_joint",
)

# All robot-ground contact sensors available in scene_flat.xml (including the
# extra body contact sensors added for the roll task).
_DEFAULT_SUPPORT_SENSORS = (
    "l_roller_front_contact",
    "l_roller_back_contact",
    "r_roller_front_contact",
    "r_roller_back_contact",
    "l_calf_contact",
    "r_calf_contact",
    "base_contact_0",
    "base_contact_1",
    "head_contact",
    "l_hip_yaw_contact",
    "l_hip_roll_contact",
    "l_hip_pitch_contact",
    "r_hip_yaw_contact",
    "r_hip_roll_contact",
    "r_hip_pitch_contact",
    "neck_contact",
    "head_pitch_contact",
    "head_yaw_contact",
)

_ROLL_STATE_ATTR = "_cyberduck_roll_state"


def _ensure_roll_state(env: ManagerBasedRlEnv) -> dict[str, Any]:
    state = getattr(env, _ROLL_STATE_ATTR, None)
    if state is None:
        z = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        state = {
            "accum": z.clone(),
            "max_accum": z.clone(),
            "paid": z.clone(),
            "paid_boost": z.clone(),
            "head_latch": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            "prev_vz": torch.zeros(env.num_envs, dtype=torch.float32, device=env.device),
            "last_update_step": -1,
            "last_accel_step": -1,
            "l0_xy": torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device),
            "prev_theta": z.clone(),
            "flat_gate": torch.ones(env.num_envs, dtype=torch.float32, device=env.device),
            "support": torch.ones(env.num_envs, dtype=torch.float32, device=env.device),
            "align_gate": torch.ones(env.num_envs, dtype=torch.float32, device=env.device),
            "prev_aligned": torch.ones(env.num_envs, dtype=torch.bool, device=env.device),
            "episode_step": torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            "done_step": torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device),
            "handoff": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        }
        setattr(env, _ROLL_STATE_ATTR, state)
    return state


def _dev_f32(value: Any, env: ManagerBasedRlEnv, n: int | None = None) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32, device=env.device)
    if n is not None:
        tensor = tensor.reshape(n)
    return tensor


def _sensor_bool(view: Any, env: ManagerBasedRlEnv) -> torch.Tensor:
    return _dev_f32(view.read(), env, env.num_envs) > 0.5


def _lateral_axis_z(quat: torch.Tensor) -> torch.Tensor:
    """World-z component of body local +y (lateral) axis; 0 for pure pitch."""
    return 2.0 * (quat[:, 2] * quat[:, 3] + quat[:, 0] * quat[:, 1])


def _head_top_down(quat_head: torch.Tensor) -> torch.Tensor:
    """True where head_roll_link local +z (flat head top) points at the floor."""
    axis_world_z = 1.0 - 2.0 * (quat_head[:, 1].square() + quat_head[:, 2].square())
    return axis_world_z < -_HEAD_TOP_DOWN_MIN
def _body_axis_world(quat: torch.Tensor, axis: int) -> torch.Tensor:
    """Return body-local axis (0=x,1=y,2=z) expressed in world frame (wxyz quat)."""
    vec = torch.zeros((quat.shape[0], 3), dtype=torch.float32, device=quat.device)
    vec[:, axis] = 1.0
    return quat_apply(quat, vec)


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    return x * x * (3.0 - 2.0 * x)


def _flatness_gate(quat: torch.Tensor) -> torch.Tensor:
    """Sagittal flatness gate: 1 for a level lateral axis, 0 on a shoulder roll."""
    y_z = torch.nan_to_num(_lateral_axis_z(quat), nan=1.0).abs()
    t = torch.clamp((_FLAT_ZERO - y_z) / (_FLAT_ZERO - _FLAT_FULL), 0.0, 1.0)
    return _smoothstep(t)


def _completion_gate(
    env: ManagerBasedRlEnv,
    gate_lo: float,
    gate_hi: float,
    *,
    require_head: bool,
) -> torch.Tensor:
    state = _ensure_roll_state(env)
    t = torch.clamp((state["max_accum"] - gate_lo) / max(gate_hi - gate_lo, 1e-6), 0.0, 1.0)
    gate = _smoothstep(t)
    if require_head:
        gate = gate * state["head_latch"].to(dtype=torch.float32)
    return gate


class _RollTermBase(ManagerTermBase):
    """Shared root/contact binding and accumulator update for roulade terms."""

    _PREFIX_PARAMS = frozenset(
        {"entity_name", "support_sensors", "head_sensor_name", "head_body_name"}
    )
    _PARAMS: frozenset[str] = _PREFIX_PARAMS

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = str(cfg.params.get("entity_name", "robot"))
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = entity_name
        self._root_body_name = root
        sensors = cfg.params.get("support_sensors", _DEFAULT_SUPPORT_SENSORS)
        if isinstance(sensors, str):
            sensors = (sensors,)
        if not sensors:
            raise ValueError(f"{self.name} support_sensors must not be empty")
        self._support_views = tuple(env.scene.bind_sensor_data((str(name),)) for name in sensors)
        head_sensor = cfg.params.get("head_sensor_name", "head_contact")
        self._head_view = env.scene.bind_sensor_data((str(head_sensor),))
        self._head_body_name = str(cfg.params.get("head_body_name", "head_roll_link"))

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name, self._head_body_name)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def _root_view(self, env: ManagerBasedRlEnv) -> Any:
        return env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))

    def _head_view_body(self, env: ManagerBasedRlEnv) -> Any:
        return env.scene.read_plan.body_tensor_view(self._entity_name, (self._head_body_name,))

    def _any_support(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        support = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for view in self._support_views:
            support |= _sensor_bool(view, env)
        return support

    def _head_contact(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        return _sensor_bool(self._head_view, env)

    def _update_accum(self, env: ManagerBasedRlEnv) -> None:
        """Integrate the true continuous rotation about the spawn lateral axis.

        The official MicroDuck task integrates body-frame +y angular velocity
        with support/flatness gates on the increment.  Gating the signed
        increment is exploitable on CyberDuck: supported forward motion and
        airborne/side backward motion integrate asymmetrically, so rocking
        ratchets the frontier to 2*pi without ever inverting the trunk.  Here
        the signed integral is ungated (rocking cancels exactly), and the
        official support/flatness gates are applied only when paying out
        frontier increments; advances made while airborne or on the side are
        forfeited rather than deferred.
        """
        state = _ensure_roll_state(env)
        step = int(env.common_step_counter)
        if state["last_update_step"] == step:
            return
        state["episode_step"] = state["episode_step"] + 1
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        l0 = state["l0_xy"]
        # True sagittal pitch coordinate from the body up-vector projected on
        # the fixed spawn sagittal plane: theta = atan2(z_w . f0, z_w . up),
        # f0 = l0 x up.  Integrating its wrapped step difference is a state
        # function (no SO(3) holonomy), so looping/yawing cannot ratchet it.
        y_w = quat_apply(quat, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=env.device).expand(quat.shape[0], 3))
        z_w = quat_apply(quat, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=env.device).expand(quat.shape[0], 3))
        align = y_w[:, 0] * l0[:, 0] + y_w[:, 1] * l0[:, 1]
        align_gate = _smoothstep(torch.clamp((align - _ALIGN_ZERO) / (_ALIGN_FULL - _ALIGN_ZERO), 0.0, 1.0))
        fwd_coord = z_w[:, 0] * l0[:, 1] - z_w[:, 1] * l0[:, 0]
        theta = torch.nan_to_num(torch.atan2(fwd_coord, z_w[:, 2]), nan=0.0)
        prev = state["prev_theta"]
        delta = torch.atan2(torch.sin(theta - prev), torch.cos(theta - prev))
        state["prev_theta"] = theta
        # Continuous sagittal run: progress accumulates ONLY while alignment
        # stays above threshold on consecutive steps.  The moment the robot
        # leaves the sagittal plane the run resets to zero, so twisted /
        # upside-down yaw detours can never piece together or ratchet credit.
        aligned_now = align > 0.85
        use_delta = aligned_now & state["prev_aligned"]
        state["accum"] = torch.where(
            use_delta, state["accum"] + delta, torch.zeros_like(delta)
        )
        state["prev_aligned"] = aligned_now
        state["max_accum"] = torch.where(
            aligned_now,
            torch.maximum(state["max_accum"], state["accum"]),
            state["max_accum"],
        )
        state["flat_gate"] = _flatness_gate(quat)
        state["support"] = self._any_support(env).to(dtype=torch.float32)
        state["align_gate"] = align_gate

        head_quat = self._head_view_body(env).quat_w[:, 0, :].to(
            dtype=torch.float32, device=env.device
        )
        in_window = (state["accum"] > _HEAD_LATCH_LO) & (state["accum"] < _HEAD_LATCH_HI)
        latch = self._head_contact(env) & in_window & _head_top_down(head_quat) & aligned_now
        state["head_latch"] = state["head_latch"] | latch
        state["last_update_step"] = step

    def _root_quat(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        return self._root_view(env).quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)

    def _root_pos(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        return self._root_view(env).pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)

    def _root_lin_vel(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        return self._root_view(env).lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)

    def _root_ang_vel_b(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        return quat_apply_inverse(quat, ang_w)

    def _forward_rate(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """Signed rotation rate about the fixed spawn lateral (roll) axis."""
        state = _ensure_roll_state(env)
        body = self._root_view(env)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        l0 = state["l0_xy"]
        return torch.nan_to_num(ang_w[:, 0] * l0[:, 0] + ang_w[:, 1] * l0[:, 1], nan=0.0)

    def _joint_default_and_current(
        self, env: ManagerBasedRlEnv, joint_names: tuple[str, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        asset = env.scene[self._entity_name]
        available = list(asset.joint_names)
        missing = [name for name in joint_names if name not in available]
        if missing:
            raise ValueError(f"{self.name} unknown joint(s): {missing}")
        indices = [available.index(name) for name in joint_names]
        cfg = SceneEntityCfg(self._entity_name, joint_names=joint_names)
        cfg.joint_ids = indices
        default = asset.data.default_joint_pos(env.device)[:, indices].clone()
        current = joint_view(env, cfg, self.name).joint_pos[:, indices].to(
            dtype=torch.float32, device=env.device
        )
        return default, current

    def _standing_score(
        self,
        env: ManagerBasedRlEnv,
        *,
        target_height: float,
        height_std: float,
        upright_std: float,
        pose_std: float | None,
        joint_names: tuple[str, ...],
    ) -> torch.Tensor:
        pos = self._root_pos(env)
        quat = self._root_quat(env)
        tilt_sq = 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        upright_g = torch.exp(-tilt_sq / upright_std**2)
        height_g = torch.exp(-((pos[:, 2] - target_height) / height_std) ** 2)
        score = upright_g * height_g
        if pose_std is not None and pose_std > 0.0:
            default, current = self._joint_default_and_current(env, joint_names)
            mean_sq = torch.mean((current - default).square(), dim=1)
            score = score * torch.exp(-mean_sq / pose_std**2)
        return score


class CyberDuckRollProgress(_RollTermBase):
    """Pay increments of the max-so-far forward rotation frontier (capped)."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"target_angle", "max_paid_rate"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._target = require_real(self.name, "target_angle", cfg.params.get("target_angle", 2 * math.pi), minimum=1e-3)
        self._max_rate = require_real(self.name, "max_paid_rate", cfg.params.get("max_paid_rate", 5.0), minimum=0.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        max_accum = state["max_accum"]
        paid = state["paid"]
        new_paid = torch.clamp(max_accum, max=self._target)
        delta = torch.clamp(new_paid - torch.clamp(paid, max=self._target), min=0.0)
        delta = torch.clamp(delta, max=self._max_rate * env.step_dt)
        state["paid"] = torch.maximum(paid, new_paid)
        gate = state["flat_gate"] * state["support"] * state["align_gate"]
        return gate * delta / (env.step_dt * self._target)


class CyberDuckRollProgressBoost(_RollTermBase):
    """Extra potential-based payoff for frontier progress beyond ``boost_lo``.

    Pays only NEW frontier increments above ``boost_lo`` (same paid-pointer
    potential scheme as progress; no static or rocking farm).  Adds gradient
    strength beyond the head-stand plateau (~150-180 deg) without multiplying
    the per-step incentive for early or already-earned progress.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"target_angle", "max_paid_rate", "boost_lo"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._target = require_real(self.name, "target_angle", cfg.params.get("target_angle", 2 * math.pi), minimum=1e-3)
        self._max_rate = require_real(self.name, "max_paid_rate", cfg.params.get("max_paid_rate", 5.0), minimum=0.0)
        self._boost_lo = require_real(self.name, "boost_lo", cfg.params.get("boost_lo", math.radians(120.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        max_accum = state["max_accum"]
        paid = state["paid_boost"]
        new_paid = torch.clamp(max_accum - self._boost_lo, min=0.0, max=self._target - self._boost_lo)
        old_paid = torch.clamp(paid - self._boost_lo, min=0.0, max=self._target - self._boost_lo)
        delta = torch.clamp(new_paid - old_paid, min=0.0)
        delta = torch.clamp(delta, max=self._max_rate * env.step_dt)
        state["paid_boost"] = torch.maximum(paid, max_accum)
        gate = state["flat_gate"] * state["support"] * state["align_gate"]
        return gate * delta / (env.step_dt * self._target)


class CyberDuckRollOverspeedPenalty(_RollTermBase):
    """Quadratic tax on forward pitch-rate magnitude above ``omega_max``."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"omega_max"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._omega_max = require_real(self.name, "omega_max", cfg.params.get("omega_max", 7.0), minimum=0.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        omega = self._root_ang_vel_b(env)[:, 1]
        excess = torch.clamp(omega.abs() - self._omega_max, min=0.0)
        return excess.square()


class CyberDuckRollHeadPivot(_RollTermBase):
    """Head-ground contact while rotating forward through the mid-roll window."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"angle_lo", "angle_hi", "rate_norm"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._angle_lo = require_real(self.name, "angle_lo", cfg.params.get("angle_lo", math.radians(30.0)))
        self._angle_hi = require_real(self.name, "angle_hi", cfg.params.get("angle_hi", math.radians(240.0)))
        self._rate_norm = require_real(self.name, "rate_norm", cfg.params.get("rate_norm", 2.0), minimum=1e-6)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        accum = state["accum"]
        contact = self._head_contact(env).to(dtype=torch.float32)
        in_window = ((accum > self._angle_lo) & (accum < self._angle_hi)).to(dtype=torch.float32)
        omega = self._forward_rate(env)
        rate = torch.clamp(omega / self._rate_norm, 0.0, 1.0)
        head_quat = self._head_view_body(env).quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        top = 0.3 + 0.7 * _head_top_down(head_quat).to(dtype=torch.float32)
        return contact * in_window * rate * top


class CyberDuckRollHeadTuck(_RollTermBase):
    """Pay for pivoting over the flat head top (chin tuck) in the roll window.

    Extra top-down-only companion to the official ``roulade_head_pivot``:
    contact * window * clamp(forward_rate / rate_norm, 0, 1) * top_down.
    The official pivot term gives a 0.3 baseline to any head contact and a
    hard boolean top-down factor.  This companion term uses a smooth
    ``0.5*(1 - top_z)`` top-orientation score (0 top-up, 1 top-down) so the
    head/neck joints get a usable chin-tuck gradient before the boolean latch
    threshold is crossed, while still requiring head contact, roll-window
    progress and forward rotation (no static farm).
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"angle_lo", "angle_hi", "rate_norm"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._angle_lo = require_real(self.name, "angle_lo", cfg.params.get("angle_lo", math.radians(20.0)))
        self._angle_hi = require_real(self.name, "angle_hi", cfg.params.get("angle_hi", math.radians(170.0)))
        self._rate_norm = require_real(self.name, "rate_norm", cfg.params.get("rate_norm", 2.0), minimum=1e-6)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        accum = state["accum"]
        contact = self._head_contact(env).to(dtype=torch.float32)
        in_window = ((accum > self._angle_lo) & (accum < self._angle_hi)).to(dtype=torch.float32)
        rate = torch.clamp(self._forward_rate(env) / self._rate_norm, 0.0, 1.0)
        head_quat = self._head_view_body(env).quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        w = head_quat[:, 0]
        x = head_quat[:, 1]
        y = head_quat[:, 2]
        z = head_quat[:, 3]
        # world-z component of head_roll_link +z (flat top normal): +1 = top
        # up, -1 = top straight down.  Smooth 0..1 score so the term has a
        # usable gradient BEFORE the boolean top-down latch threshold is met.
        top_z = (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0)
        down = torch.clamp(0.5 * (1.0 - top_z), 0.0, 1.0)
        return contact * in_window * rate * down


class CyberDuckRollHeadActionPenalty(_RollTermBase):
    """Quadratic penalty on head/neck action magnitude inside the roll window.

    CyberDuck's HOME head pose keeps the flat top aligned with the trunk, so
    after the trunk pitches past ~110 deg the flat top naturally faces the
    floor and the head-top latch fires.  The local-optimum failure was the
    policy actively throwing the head backward (saturating neck/head actions)
    to keep the top up and avoid the pivot.  This term taxes only the
    backward-extension direction of the neck/head pitch action channels while
    accum is in the roll window; chin-tuck stays nearly free.  Positive
    quantity; use a small negative weight.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"angle_lo", "angle_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._angle_lo = require_real(self.name, "angle_lo", cfg.params.get("angle_lo", math.radians(20.0)))
        self._angle_hi = require_real(self.name, "angle_hi", cfg.params.get("angle_hi", math.radians(200.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        accum = state["accum"]
        in_window = ((accum > self._angle_lo) & (accum < self._angle_hi)).to(dtype=torch.float32)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        # Only the backward-extension direction (negative neck/head action)
        # of the two pitch channels; chin-tuck (positive neck, slight negative
        # head) is left almost free.  Head yaw/roll get a small symmetric tax.
        neg_pitch = torch.clamp(-action[:, 4:6], min=0.0)
        head_sq = neg_pitch.square().sum(dim=1) + 0.25 * action[:, 6:8].square().sum(dim=1)
        return torch.nan_to_num(in_window * head_sq, nan=0.0)


class CyberDuckRollSymmetryPenalty(_RollTermBase):
    """Left-right action mirror penalty for the sagittal forward roll.

    Mirror mapping for CyberDuck's 14-D action contract: hip_yaw/hip_roll
    opposite signs, hip_pitch/calf same sign, two ankle wheel drives same
    sign; head yaw/roll should be near zero.  Keeps the roll and the landing
    from degenerating into one-wheel / twisted-support tripods.  Positive
    quantity; use a small negative weight.
    """

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        a = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        err = (
            (a[:, 0] + a[:, 8]).square()
            + (a[:, 1] + a[:, 9]).square()
            + (a[:, 2] - a[:, 10]).square()
            + (a[:, 3] - a[:, 11]).square()
            + (a[:, 12] - a[:, 13]).square()
            + 0.25 * (a[:, 6].square() + a[:, 7].square())
        )
        return torch.nan_to_num(err, nan=0.0)


class CyberDuckRollWheelAssist(_RollTermBase):
    """Guide the two roller-drive actions to a symmetric forward push.

    On CyberDuck the ankle velocity drives can push the body over the head
    pivot once the trunk is near inverted: both wheels at a moderate forward
    command (~1.5 action -> ~30 rad/s target) carry a 167-degree near-inversion
    through 180+ degrees.  The unconstrained policy instead counter-rotated
    the wheels (left -3, right +3) and stayed stuck at 167 deg.  This term
    returns the squared distance of (left, right) wheel actions from
    ``(target, target)`` inside the late-roll window; use a negative weight.
    The configured reward is a positive Gaussian similarity to that target
    (zero outside the window) so rolling is never worse than standing still;
    its gradient smoothly pulls the wheel actions to the symmetric push.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"angle_lo", "angle_hi", "target_action", "asym_weight", "sigma", "rate_norm"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._angle_lo = require_real(self.name, "angle_lo", cfg.params.get("angle_lo", math.radians(110.0)))
        self._angle_hi = require_real(self.name, "angle_hi", cfg.params.get("angle_hi", math.radians(240.0)))
        self._target = require_real(self.name, "target_action", cfg.params.get("target_action", 1.5))
        self._asym = require_real(self.name, "asym_weight", cfg.params.get("asym_weight", 1.0), minimum=0.0)
        self._sigma = require_real(self.name, "sigma", cfg.params.get("sigma", 2.5), minimum=1e-6)
        self._rate_norm = require_real(self.name, "rate_norm", cfg.params.get("rate_norm", 1.0), minimum=1e-6)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        accum = state["accum"]
        in_window = ((accum > self._angle_lo) & (accum < self._angle_hi)).to(dtype=torch.float32)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        left = action[:, 12]
        right = action[:, 13]
        mean = 0.5 * (left + right)
        err = (mean - self._target).square() + self._asym * (left - right).square()
        score = torch.exp(-err / (2.0 * self._sigma * self._sigma))
        # Only pay while the trunk is actually rotating forward so a parked
        # near-inverted pose cannot farm the wheel-target bonus.
        rate = torch.clamp(self._forward_rate(env) / self._rate_norm, 0.0, 1.0)
        return torch.nan_to_num(in_window * rate * score, nan=0.0)


class CyberDuckRollPoseAfterRoll(_RollTermBase):
    """Completion-gated HOME stance-pose similarity (joints only).

    The product landing composite multiplies pose error by upright * height
    Gaussians, so when the robot finishes a roll parked in a tucked tripod
    (head top + back rollers, tilt ~55 deg) the pose term is multiplied to
    near zero and the legs never get a gradient to unfold.  This term gates a
    pure joint-pose Gaussian on near-completion (300-340 deg) and the head
    latch, giving a direct gradient from the tucked roll posture to HOME.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"gate_lo", "gate_hi", "pose_std", "joint_names"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))
        self._pose_std = require_real(self.name, "pose_std", cfg.params.get("pose_std", 0.40), minimum=1e-6)
        self._joint_names = tuple(str(x) for x in cfg.params.get("joint_names", _STANCE_JOINT_NAMES))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        default, current = self._joint_default_and_current(env, self._joint_names)
        mean_sq = torch.mean((current - default).square(), dim=1)
        score = torch.exp(-mean_sq / self._pose_std**2)
        return score * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollHeadContactAfterRoll(_RollTermBase):
    """Penalise head-ground contact once the roll is near completion.

    A finished forward roll must finish on the wheels, not parked on the flat
    head top.  Once the rotation frontier is in the 300-340 deg completion
    window (and the head latch was earned), head-ground contact is penalised
    so the policy lifts the head and transfers weight onto the roller base.
    Positive quantity; use a negative weight.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        contact = self._head_contact(env).to(dtype=torch.float32)
        return contact * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollWheelContactAfterRoll(_RollTermBase):
    """Reward roller-ground contacts once the roll is near completion."""

    _WHEEL_SENSORS = (
        "l_roller_front_contact",
        "l_roller_back_contact",
        "r_roller_front_contact",
        "r_roller_back_contact",
    )
    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))
        self._wheel_views = tuple(env.scene.bind_sensor_data((name,)) for name in self._WHEEL_SENSORS)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        count = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        for view in self._wheel_views:
            count = count + _sensor_bool(view, env).to(dtype=torch.float32)
        return (count / 4.0) * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollSettleAfterRoll(_RollTermBase):
    """Completion-gated positive settle reward: stationary, aligned stance.

    Gaussian score in planar speed, yaw rate and heading drift (1 when stopped
    and sagittal-aligned, ->0 when sliding/spinning/turned).  Rewards the
    stationary HOME basin instead of penalising all landing attempts.
    """

    _WHEEL_SENSORS = (
        "l_roller_front_contact",
        "l_roller_back_contact",
        "r_roller_front_contact",
        "r_roller_back_contact",
    )
    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))
        self._wheel_views = tuple(env.scene.bind_sensor_data((name,)) for name in self._WHEEL_SENSORS)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        lin_w = body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        lin_b = quat_apply_inverse(quat, lin_w)
        l0 = state["l0_xy"]
        y_w = quat_apply(quat, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=env.device).expand(quat.shape[0], 3))
        align = (y_w[:, 0] * l0[:, 0] + y_w[:, 1] * l0[:, 1]).clamp(-1.0, 1.0)
        align_err = (1.0 - align).clamp(min=0.0, max=2.0)
        speed_sq = torch.nan_to_num(lin_b[:, 0].square() + lin_b[:, 1].square(), nan=0.0)
        yaw_sq = torch.nan_to_num(ang_w[:, 2].square(), nan=0.0)
        wfrac = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        for view in self._wheel_views:
            wfrac = wfrac + _sensor_bool(view, env).to(dtype=torch.float32)
        wfrac = wfrac / 4.0
        score = torch.exp(
            -(
                speed_sq / 1.00
                + yaw_sq / 1.00
                + align_err.square() / 0.40
            )
        ) * wfrac.pow(2)
        return score * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollPlanarSpeedAfterRoll(_RollTermBase):
    """Completion-gated linear planar-speed penalty (dense braking gradient)."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        lin_w = body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        lin_b = quat_apply_inverse(quat, lin_w)
        speed = torch.sqrt(
            torch.nan_to_num(lin_b[:, 0].square() + lin_b[:, 1].square(), nan=0.0) + 1e-8
        )
        return speed * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollLandingComposite(_RollTermBase):
    """Completion-gated standing composite (height * upright * pose)."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {
            "target_height",
            "height_std",
            "upright_std",
            "pose_std",
            "gate_lo",
            "gate_hi",
            "joint_names",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._target_height = require_real(self.name, "target_height", cfg.params.get("target_height", 0.2196))
        self._height_std = require_real(self.name, "height_std", cfg.params.get("height_std", 0.04), minimum=1e-6)
        self._upright_std = require_real(self.name, "upright_std", cfg.params.get("upright_std", 0.40), minimum=1e-6)
        self._pose_std = require_real(self.name, "pose_std", cfg.params.get("pose_std", 0.40), minimum=1e-6)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(260.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))
        self._joint_names = tuple(str(x) for x in cfg.params.get("joint_names", _STANCE_JOINT_NAMES))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        score = self._standing_score(
            env,
            target_height=self._target_height,
            height_std=self._height_std,
            upright_std=self._upright_std,
            pose_std=self._pose_std,
            joint_names=self._joint_names,
        )
        return score * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollUprightAfterRoll(_RollTermBase):
    """Linear cos(tilt) bootstrap pull toward vertical, gated on completion."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(260.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        quat = self._root_quat(env)
        upright = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        return torch.clamp(upright, min=0.0) * _completion_gate(
            env, self._gate_lo, self._gate_hi, require_head=True
        )


class CyberDuckRollHeightAfterRoll(_RollTermBase):
    """Broad height Gaussian bootstrap, gated on completion."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"target_height", "std", "gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._target_height = require_real(self.name, "target_height", cfg.params.get("target_height", 0.2196))
        self._std = require_real(self.name, "std", cfg.params.get("std", 0.04), minimum=1e-6)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(260.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        z = self._root_pos(env)[:, 2]
        g = torch.exp(-((z - self._target_height) / self._std) ** 2)
        return g * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollLandingSharp(_RollTermBase):
    """Tight-std upright * height Gaussian last-mile landing layer."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"target_height", "height_std", "upright_std", "gate_lo", "gate_hi"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._target_height = require_real(self.name, "target_height", cfg.params.get("target_height", 0.2196))
        self._height_std = require_real(self.name, "height_std", cfg.params.get("height_std", 0.015), minimum=1e-6)
        self._upright_std = require_real(self.name, "upright_std", cfg.params.get("upright_std", 0.3), minimum=1e-6)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(260.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        quat = self._root_quat(env)
        z = self._root_pos(env)[:, 2]
        tilt_sq = 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        upright_g = torch.exp(-tilt_sq / self._upright_std**2)
        height_g = torch.exp(-((z - self._target_height) / self._height_std) ** 2)
        return upright_g * height_g * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollStandTax(_RollTermBase):
    """Self-negating height L1 below target, active only after completion."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"target_height", "gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._target_height = require_real(self.name, "target_height", cfg.params.get("target_height", 0.2196))
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(260.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        z = self._root_pos(env)[:, 2]
        shortfall = torch.clamp(self._target_height - z, min=0.0)
        return -shortfall * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollRiseVelocity(_RollTermBase):
    """Upward root velocity bootstrap in the late-roll (supine->up) window."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"max_height", "gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._max_height = require_real(self.name, "max_height", cfg.params.get("max_height", 0.2296))
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(180.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(260.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        pos = self._root_pos(env)
        z = pos[:, 2]
        vz = self._root_lin_vel(env)[:, 2]
        reward = torch.clamp(torch.nan_to_num(vz, nan=0.0), min=0.0) * (z < self._max_height).to(
            dtype=torch.float32
        )
        return reward * _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)


class CyberDuckRollFlatnessPenalty(_RollTermBase):
    """(lateral-axis world-z)^2 — dense gradient toward a sagittal roll."""

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        return torch.nan_to_num(_lateral_axis_z(self._root_quat(env)), nan=0.0).square()


class CyberDuckRollSagittalPenalty(_RollTermBase):
    """Body-frame omega_x^2 + omega_z^2 (out-of-plane rotation)."""

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        omega_b = self._root_ang_vel_b(env)
        return torch.nan_to_num(omega_b[:, 0].square() + omega_b[:, 2].square(), nan=0.0)


class CyberDuckRollLateralVelocityPenalty(_RollTermBase):
    """Body-frame lateral (y) linear velocity squared."""

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        lin_w = body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        lin_b = quat_apply_inverse(quat, lin_w)
        return torch.nan_to_num(lin_b[:, 1].square(), nan=0.0)


class CyberDuckRollArrivalDamping(_RollTermBase):
    """Trunk omega_xy^2 gated on standing height and low tilt."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"height_low", "height_high", "tilt_full_deg", "tilt_zero_deg"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._height_low = require_real(self.name, "height_low", cfg.params.get("height_low", 0.19))
        self._height_high = require_real(self.name, "height_high", cfg.params.get("height_high", 0.21))
        if self._height_high <= self._height_low:
            raise ValueError(f"{self.name} height_high must exceed height_low")
        self._tilt_full = math.radians(
            require_real(self.name, "tilt_full_deg", cfg.params.get("tilt_full_deg", 20.0))
        )
        self._tilt_zero = math.radians(
            require_real(self.name, "tilt_zero_deg", cfg.params.get("tilt_zero_deg", 45.0))
        )
        if self._tilt_zero <= self._tilt_full:
            raise ValueError(f"{self.name} tilt_zero_deg must exceed tilt_full_deg")

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        z = self._root_pos(env)[:, 2]
        quat = self._root_quat(env)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        height_gate = torch.clamp((z - self._height_low) / (self._height_high - self._height_low), 0.0, 1.0)
        tilt_gate = torch.clamp((self._tilt_zero - tilt) / (self._tilt_zero - self._tilt_full), 0.0, 1.0)
        omega_b = self._root_ang_vel_b(env)
        omega_xy_sq = torch.nan_to_num(omega_b[:, 0].square() + omega_b[:, 2].square(), nan=0.0)
        return omega_xy_sq * height_gate * tilt_gate


class CyberDuckRollVerticalAccelPenalty(_RollTermBase):
    """Self-negating |a_z| of the trunk (finite difference of root vz)."""

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        state = _ensure_roll_state(env)
        step = int(env.common_step_counter)
        vz = self._root_lin_vel(env)[:, 2]
        if state["last_accel_step"] != step:
            accel = (vz - state["prev_vz"]) / env.step_dt
            state["prev_vz"] = vz.detach()
            state["last_accel_step"] = step
        else:
            accel = torch.zeros_like(vz)
        return -torch.nan_to_num(accel.abs(), nan=0.0)


class CyberDuckRollReferenceReward(_RollTermBase):
    """Dense tracking reward against a stored reference roll trajectory."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"reference_path", "sigma_g", "sigma_pose", "sigma_gyro", "sigma_action", "w_g", "w_pose", "w_gyro", "w_action", "sigma_progress"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        import numpy as np

        path = str(cfg.params.get("reference_path", ""))
        if not path:
            raise ValueError(f"{self.name} requires reference_path")
        data = np.load(path)
        self._ref_q = torch.tensor(data["root_quat"], dtype=torch.float32, device=env.device)
        self._ref_jp = torch.tensor(data["joint_pos"][:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.float32, device=env.device)
        self._ref_av = torch.tensor(data["root_ang_vel"], dtype=torch.float32, device=env.device)
        self._ref_act = torch.tensor(data["action"], dtype=torch.float32, device=env.device)
        # Reference sagittal rotation angle (unwrapped, about the initial body
        # lateral axis).  Used to gate tracking reward on actual progress so an
        # idle standing policy cannot match the final upright reference rows.
        rq = data["root_quat"].astype(np.float64)
        w, x, y, z = rq[:, 0], rq[:, 1], rq[:, 2], rq[:, 3]
        up = np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=1)
        fwd0 = np.array([1.0 - 2.0 * (y[0] ** 2 + z[0] ** 2), 2.0 * (x[0] * y[0] + w[0] * z[0]), 2.0 * (x[0] * z[0] - w[0] * y[0])])
        up0 = np.array([0.0, 0.0, 1.0])
        theta = np.arctan2(up @ fwd0, up @ up0)
        theta = np.unwrap(theta)
        self._ref_accum = torch.tensor(theta, dtype=torch.float32, device=env.device)
        self._sigma_progress = require_real(self.name, "sigma_progress", cfg.params.get("sigma_progress", 0.6), minimum=1e-3)
        self._sigma_g = require_real(self.name, "sigma_g", cfg.params.get("sigma_g", 0.25), minimum=1e-3)
        self._sigma_pose = require_real(self.name, "sigma_pose", cfg.params.get("sigma_pose", 0.35), minimum=1e-3)
        self._sigma_gyro = require_real(self.name, "sigma_gyro", cfg.params.get("sigma_gyro", 2.0), minimum=1e-3)
        self._sigma_action = require_real(self.name, "sigma_action", cfg.params.get("sigma_action", 0.6), minimum=1e-3)
        self._w_g = require_real(self.name, "w_g", cfg.params.get("w_g", 0.3), minimum=0.0)
        self._w_pose = require_real(self.name, "w_pose", cfg.params.get("w_pose", 0.3), minimum=0.0)
        self._w_gyro = require_real(self.name, "w_gyro", cfg.params.get("w_gyro", 0.2), minimum=0.0)
        self._w_action = require_real(self.name, "w_action", cfg.params.get("w_action", 0.2), minimum=0.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        ref_step = state["episode_step"] - 1
        idx = torch.clamp(ref_step, 0, self._ref_q.shape[0] - 1)
        ref_valid = ((ref_step >= 0) & (ref_step < self._ref_q.shape[0])).to(dtype=torch.float32, device=env.device)
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        gw = env.scene[self._entity_name].data.gravity_vec_w(env.device)[0]
        gw = gw.to(dtype=torch.float32, device=env.device).expand((quat.shape[0], 3))
        g_cur = quat_apply_inverse(quat, gw)
        ref_q = self._ref_q[idx]
        g_ref = quat_apply_inverse(ref_q, gw)
        g_err = torch.mean((g_cur - g_ref).square(), dim=1)
        default_jp, cur_jp = self._joint_default_and_current(env, _STANCE_JOINT_NAMES)
        ref_jp = self._ref_jp[idx] - self._ref_default(env)
        pose_err = torch.mean((cur_jp - default_jp - ref_jp).square(), dim=1)
        av_b = quat_apply_inverse(quat, ang_w)
        ref_av_b = quat_apply_inverse(ref_q, self._ref_av[idx])
        gyro_err = torch.mean((av_b - ref_av_b).square(), dim=1)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        act_err = torch.mean((action - self._ref_act[idx]).square(), dim=1)
        progress_err = (state["accum"] - self._ref_accum[idx]).square()
        progress_gate = torch.exp(-progress_err / self._sigma_progress**2)
        tracking = (
            self._w_g * torch.exp(-g_err / self._sigma_g**2)
            + self._w_pose * torch.exp(-pose_err / self._sigma_pose**2)
            + self._w_gyro * torch.exp(-gyro_err / self._sigma_gyro**2)
            + self._w_action * torch.exp(-act_err / self._sigma_action**2)
        )
        # Reference is finite-horizon: after step 120 the policy holds zero
        # action (HOME).  Zeroing here prevents an idle standing policy from
        # collecting the clipped final reference row for the rest of the episode.
        return tracking * ref_valid * progress_gate

    def _ref_default(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        entity = env.scene[self._entity_name]
        ids, _ = entity.find_joints_by_actuator_names(list(_STANCE_JOINT_NAMES), preserve_order=True)
        return entity.data.default_joint_pos(env.device)[:, ids]


class CyberDuckRollHeadPivotQuality(_RollTermBase):
    """Reward head-top contact in the head-pivot window and penalise prone torso contacts."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"angle_lo", "angle_hi", "min_root_z", "head_bonus"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._angle_lo = require_real(self.name, "angle_lo", cfg.params.get("angle_lo", math.radians(35.0)))
        self._angle_hi = require_real(self.name, "angle_hi", cfg.params.get("angle_hi", math.radians(140.0)))
        self._min_root_z = require_real(self.name, "min_root_z", cfg.params.get("min_root_z", 0.11))
        self._head_bonus = require_real(self.name, "head_bonus", cfg.params.get("head_bonus", 1.0), minimum=0.0)
        forbidden = (
            "base_contact_0", "base_contact_1", "neck_contact", "l_calf_contact", "r_calf_contact",
            "l_hip_yaw_contact", "l_hip_roll_contact", "l_hip_pitch_contact",
            "r_hip_yaw_contact", "r_hip_roll_contact", "r_hip_pitch_contact",
            "head_pitch_contact", "head_yaw_contact",
        )
        self._forbidden_views = tuple(env.scene.bind_sensor_data((name,)) for name in forbidden)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        deg = state["accum"] * (180.0 / math.pi)
        win = ((deg > 35.0) & (deg < 140.0)).to(dtype=torch.float32)
        head_ok = self._head_contact(env) & self._head_top_down(env)
        forbid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for view in self._forbidden_views:
            forbid |= _sensor_bool(view, env)
        z = self._root_view(env).pos_w[:, 0, 2].to(dtype=torch.float32, device=env.device)
        early = ((deg > 20.0) & (deg < 130.0)).to(dtype=torch.float32)
        return self._head_bonus * win * head_ok.to(dtype=torch.float32) - 5.0 * early * forbid.to(dtype=torch.float32) - 5.0 * early * (z < self._min_root_z).to(dtype=torch.float32)

    def _head_top_down(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        hb = self._head_view_body(env)
        q = hb.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        return _head_top_down(q)


class CyberDuckRollTrackReward(_RollTermBase):
    """Phase-clock target tracking reward for a smooth monotonic forward roll.

    Target rotation angle follows a smoothstep from 0 to 2*pi over
    ``roll_steps`` control steps (then holds 2*pi).  Rewards matching both the
    true sagittal rotation angle (state accum) and its rate (finite difference
    of accum).  Use a positive weight; ``rate_weight`` blends angle/rate scores.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"roll_steps", "sigma_deg", "rate_sigma", "rate_weight"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._roll_steps = require_real(self.name, "roll_steps", cfg.params.get("roll_steps", 150.0), minimum=1.0)
        self._sigma_deg = require_real(self.name, "sigma_deg", cfg.params.get("sigma_deg", 35.0), minimum=1.0)
        self._rate_sigma = require_real(self.name, "rate_sigma", cfg.params.get("rate_sigma", 2.0), minimum=1e-3)
        self._rate_weight = require_real(self.name, "rate_weight", cfg.params.get("rate_weight", 0.15), minimum=0.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        step = state["episode_step"].to(dtype=torch.float32)
        u = torch.clamp(step / self._roll_steps, 0.0, 1.0)
        target = 2.0 * math.pi * _smoothstep(u)
        raw_err = state["accum"] - target
        err_deg = raw_err * (180.0 / math.pi)
        gauss = torch.exp(-torch.nan_to_num(err_deg.square() / (self._sigma_deg ** 2), nan=0.0))
        linear = torch.clamp(1.0 - err_deg.abs() / 180.0, 0.0, 1.0)
        angle_score = 0.5 * gauss + 0.5 * linear
        # finite-difference rate of the true aligned rotation angle
        step_key = int(env.common_step_counter)
        prev_step = state.get("_track_prev_step", -1)
        if prev_step != step_key:
            prev_acc = state.get("_track_prev_acc")
            if prev_acc is None:
                delta = torch.zeros_like(state["accum"])
            else:
                delta = state["accum"] - prev_acc
            state["_track_rate"] = delta / float(env.step_dt)
            state["_track_prev_acc"] = state["accum"].detach().clone()
            state["_track_prev_step"] = step_key
        rate = state.get("_track_rate", torch.zeros_like(state["accum"]))
        u_prev = torch.clamp((step - 1.0) / self._roll_steps, 0.0, 1.0)
        target_dot = (
            2.0 * math.pi
            * 6.0 * u_prev * (1.0 - u_prev)
            / (self._roll_steps * float(env.step_dt))
        )
        rate_err = (rate - target_dot) / self._rate_sigma
        rate_score = torch.exp(-torch.nan_to_num(rate_err.square(), nan=0.0))
        return torch.nan_to_num((1.0 - self._rate_weight) * angle_score + self._rate_weight * rate_score, nan=0.0)


class CyberDuckRollBacktrackPenalty(_RollTermBase):
    """Penalise backward rotation rate during the scheduled roll window."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"roll_steps", "stall_threshold"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._roll_steps = require_real(self.name, "roll_steps", cfg.params.get("roll_steps", 150.0), minimum=1.0)
        self._stall = require_real(self.name, "stall_threshold", cfg.params.get("stall_threshold", 0.0), minimum=0.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        step = state["episode_step"].to(dtype=torch.float32)
        in_roll = (step <= self._roll_steps).to(dtype=torch.float32)
        step_key = int(env.common_step_counter)
        if state.get("_bt_prev_step", -1) != step_key:
            prev = state.get("_bt_prev_acc")
            delta = torch.zeros_like(state["accum"]) if prev is None else state["accum"] - prev
            state["_bt_rate"] = delta / float(env.step_dt)
            state["_bt_prev_acc"] = state["accum"].detach().clone()
            state["_bt_prev_step"] = step_key
        rate = state.get("_bt_rate", torch.zeros_like(state["accum"]))
        return torch.nan_to_num(in_roll * torch.clamp(-rate + self._stall, min=0.0), nan=0.0)


class CyberDuckRollSupportReward(_RollTermBase):
    """Reward continuous ground support (any body-ground contact sensor)."""

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        return self._any_support(env).to(dtype=torch.float32)


class CyberDuckRollReset(ManagerTermBase):
    """Standing + tucked mid-roll spawn reset (reverse curriculum).

    Mirrors ``reset_roulade_state`` in the official MicroDuck task:
    standing poses (HOME joints, small tilt, random yaw) and mid-roll poses
    (pitch in ``midroll_pitch_range``, tuck lerp, forward angular momentum) are
    mixed by ``standing_prob`` / ``midroll_prob``; the rotation accumulator and
    head latch are initialised consistently.  Root z is placed by FK so no
    collision geom starts underground.
    """

    _PARAMS = frozenset(
        {
            "asset_cfg",
            "standing_prob",
            "midroll_prob",
            "standing_tilt_max",
            "standing_pitch_forward_max",
            "standing_pitch_back_max",
            "roll_limit",
            "yaw_range",
            "standing_omega_range",
            "standing_tuck_factor_range",
            "midroll_pitch_min",
            "midroll_pitch_max",
            "midroll_omega_range",
            "midroll_forward_vel_range",
            "midroll_ankle_vel_range",
            "forward_vel_range",
            "tuck_overrides",
            "tuck_factor_range",
            "joint_noise_std",
            "ground_clearance",
            "midroll_z_range",
            "standing_z_range",
            "handoff_snapshot_file",
            "handoff_prob",
            "handoff_position_noise",
            "handoff_velocity_noise",
            "handoff_joint_pos_noise",
            "handoff_joint_vel_noise",
        }
    )
    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg")
        entity_name = getattr(asset_cfg, "name", None) or "robot"
        self._entity_name = str(entity_name)
        entity = env.scene[self._entity_name]
        joint_names = tuple(str(name) for name in entity.joint_names)
        self._joint_names = joint_names
        raw_tuck = cfg.params.get("tuck_overrides", {}) or {}
        if not isinstance(raw_tuck, dict):
            raise TypeError(f"{self.name} tuck_overrides must be a mapping")
        self._tuck: list[tuple[int, float]] = []
        for name, value in raw_tuck.items():
            if name not in joint_names:
                raise ValueError(f"{self.name} unknown tuck joint {name!r}")
            self._tuck.append((joint_names.index(name), float(value)))
        self._ground_clearance = float(cfg.params.get("ground_clearance", 0.003))
        self._ankle_idx = [joint_names.index(n) for n in ("l_ankle_joint", "r_ankle_joint") if n in joint_names]
        self._fk_state: tuple[Any, ...] | None = None
        self._ho = None
        ho_path = cfg.params.get("handoff_snapshot_file", None)
        if ho_path:
            import numpy as np
            data = np.load(str(ho_path))
            self._ho = {
                "q": torch.tensor(data["q"], dtype=torch.float32, device=env.device),
                "z": torch.tensor(data["z"], dtype=torch.float32, device=env.device),
                "v": torch.tensor(data["v"], dtype=torch.float32, device=env.device),
                "w": torch.tensor(data["w"], dtype=torch.float32, device=env.device),
                "qpos_j": torch.tensor(data["qpos_joints"], dtype=torch.float32, device=env.device),
                "qvel_j": torch.tensor(data["qvel_joints"], dtype=torch.float32, device=env.device),
                "step": torch.tensor(data["step"], dtype=torch.float32, device=env.device) if "step" in data else None,
                "n": int(data["q"].shape[0]),
                "prob": float(cfg.params.get("handoff_prob", 0.5)),
                "pos_noise": float(cfg.params.get("handoff_position_noise", 0.012)),
                "vel_noise": float(cfg.params.get("handoff_velocity_noise", 0.05)),
                "jpos_noise": float(cfg.params.get("handoff_joint_pos_noise", 0.03)),
                "jvel_noise": float(cfg.params.get("handoff_joint_vel_noise", 1.0)),
            }
            # Map snapshot qpos_joints / qvel_joints (root excluded) to the
            # entity's actuated joint order used by write_joint_state_to_sim_mask.
            try:
                backend = env.backend
                qidx = np.asarray(backend.get_joint_state_qpos_indices(list(joint_names)), dtype=np.int64)
                vidx = np.asarray(backend.get_joint_state_qvel_indices(list(joint_names)), dtype=np.int64)
                # root qpos=7, root qvel=6 in the backend layout
                self._ho_qpos_map = qidx - 7
                self._ho_qvel_map = vidx - 6
            except Exception:
                self._ho_qpos_map = np.array([7,8,9,10,11,14,15,16,17,0,1,2,3,4], dtype=np.int64)
                self._ho_qvel_map = np.array([7,8,9,10,11,14,15,16,17,0,1,2,3,4], dtype=np.int64)

    def _reset_ids(self, env: ManagerBasedRlEnv, env_ids: Any) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(env.num_envs, dtype=torch.int64, device=env.device)
        if hasattr(env_ids, "mask"):
            return torch.nonzero(env_ids.mask, as_tuple=False).flatten()
        return env_ids.to(dtype=torch.int64, device=env.device)

    @staticmethod
    def _pair(raw: Any, default: tuple[float, float], name: str) -> tuple[float, float]:
        if raw is None:
            return default
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise ValueError(f"{name} must be a two-value pair")
        low, high = float(raw[0]), float(raw[1])
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"{name} must satisfy low <= high")
        return low, high

    def _ensure_fk_state(self, env: ManagerBasedRlEnv, entity: Any) -> tuple[Any, ...] | None:
        if self._fk_state is not None:
            return self._fk_state
        backend = getattr(env, "backend", None)
        model = getattr(backend, "model", None)
        if model is None or not hasattr(backend, "get_geom_names"):
            return None
        try:
            import mujoco
            import numpy as np
        except ImportError:
            return None
        try:
            geom_names = tuple(backend.get_geom_names())
            floor_id = int(backend.get_geom_id("floor"))
            qpos_idx = np.asarray(
                backend.get_joint_state_qpos_indices(list(entity.joint_names)), dtype=np.int64
            )
            try:
                base_qpos = np.array(backend.get_keyframe_qpos("home"), dtype=np.float64, copy=True)
            except Exception:
                base_qpos = np.array(backend.get_default_qpos(), dtype=np.float64, copy=True)
        except Exception:
            return None
        robot_geoms = tuple(
            i
            for i, name in enumerate(geom_names)
            if i != floor_id and int(model.geom_contype[i]) != 0
        )
        scratch = mujoco.MjData(model)
        self._fk_state = (mujoco, model, scratch, floor_id, robot_geoms, qpos_idx, base_qpos)
        return self._fk_state

    def _ground_heights(
        self,
        env: ManagerBasedRlEnv,
        entity: Any,
        ids: torch.Tensor,
        root: torch.Tensor,
        position: torch.Tensor,
        origins: torch.Tensor,
        *,
        is_mid: torch.Tensor,
        clearance: float,
        midroll_z: tuple[float, float],
        standing_z: tuple[float, float],
        rng: Any,
    ) -> torch.Tensor:
        device = env.device
        n = ids.numel()
        fk = self._ensure_fk_state(env, entity)
        if fk is None:
            low = torch.where(
                is_mid,
                torch.full((n,), midroll_z[0], device=device),
                torch.full((n,), standing_z[0], device=device),
            )
            high = torch.where(
                is_mid,
                torch.full((n,), midroll_z[1], device=device),
                torch.full((n,), standing_z[1], device=device),
            )
            return origins[ids, 2] + rng.uniform(low, high, (n,))
        mujoco, model, scratch, floor_id, robot_geoms, qpos_idx, base_qpos = fk
        import numpy as np

        ids_np = ids.detach().cpu().numpy()
        root_np = root.detach().cpu().numpy()
        pos_np = position.detach().cpu().numpy()
        origins_np = origins.detach().cpu().numpy()
        lifts = np.empty(n, dtype=np.float64)
        for row in range(n):
            env_id = int(ids_np[row])
            qpos = base_qpos.copy()
            qpos[0] = root_np[env_id, 0] - origins_np[env_id, 0]
            qpos[1] = root_np[env_id, 1] - origins_np[env_id, 1]
            qpos[2] = 0.0
            qpos[3:7] = root_np[env_id, 3:7]
            qpos[qpos_idx] = pos_np[env_id]
            scratch.qpos[:] = qpos
            mujoco.mj_kinematics(model, scratch)
            lowest = min(
                mujoco.mj_geomDistance(model, scratch, gid, floor_id, 2.0, None)
                for gid in robot_geoms
            )
            lifts[row] = clearance - lowest
        return origins[ids, 2] + torch.as_tensor(lifts, dtype=torch.float32, device=device)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: Any, **params: object) -> None:
        ids = self._reset_ids(env, env_ids)
        if ids.numel() == 0:
            return
        device = env.device
        rng = env.rng
        entity = env.scene[self._entity_name]
        n = ids.numel()
        standing_prob = require_real(self.name, "standing_prob", params.get("standing_prob", 0.5), minimum=0.0)
        midroll_prob = require_real(self.name, "midroll_prob", params.get("midroll_prob", 0.5), minimum=0.0)
        total = standing_prob + midroll_prob
        if total <= 0.0:
            raise ValueError(f"{self.name} standing_prob + midroll_prob must be positive")
        is_mid = rng.random((n,)) < (midroll_prob / total)

        standing_tilt_max = float(params.get("standing_tilt_max", math.radians(5.0)))
        mid_pitch_min, mid_pitch_max = self._pair(
            params.get("midroll_pitch_min", math.radians(50.0)),
            (math.radians(50.0), math.radians(50.0)),
            f"{self.name} midroll_pitch_min/max",
        ) if isinstance(params.get("midroll_pitch_min"), (tuple, list)) else (
            float(params.get("midroll_pitch_min", math.radians(50.0))),
            float(params.get("midroll_pitch_max", math.radians(340.0))),
        )
        if mid_pitch_max < mid_pitch_min:
            raise ValueError(f"{self.name} midroll pitch range must satisfy min <= max")
        yaw_raw = params.get("yaw_range", None)
        if yaw_raw is None:
            yaw = rng.uniform(-math.pi, math.pi, (n,))
        else:
            yaw_lo, yaw_hi = self._pair(yaw_raw, (-math.pi, math.pi), f"{self.name} yaw_range")
            yaw = rng.uniform(yaw_lo, yaw_hi, (n,))
        standing_forward_max = float(params.get("standing_pitch_forward_max", 0.0))
        if not math.isfinite(standing_forward_max) or standing_forward_max < 0.0:
            raise ValueError(f"{self.name} standing_pitch_forward_max must be finite and >= 0")
        standing_back_max = float(params.get("standing_pitch_back_max", 0.0))
        if not math.isfinite(standing_back_max) or standing_back_max < 0.0:
            raise ValueError(f"{self.name} standing_pitch_back_max must be finite and >= 0")
        if standing_forward_max > 0.0 or standing_back_max > 0.0:
            # Lean bridge spawns: [-back_max, +forward_max] around upright.  A
            # backward lean is the wind-up from which a tuck swings over the
            # head; a forward lean bridges into the mid-roll phases.
            pitch_stand = rng.uniform(-standing_back_max, standing_forward_max, (n,))
        else:
            pitch_stand = rng.uniform(-standing_tilt_max, standing_tilt_max, (n,))
        mid_pitch = rng.uniform(mid_pitch_min, mid_pitch_max, (n,))
        pitch = torch.where(is_mid, mid_pitch, pitch_stand)
        roll_raw = params.get("roll_limit", None)
        if roll_raw is None:
            roll_limit = max(standing_tilt_max, math.radians(5.0))
        else:
            roll_limit = float(roll_raw)
            if not math.isfinite(roll_limit) or roll_limit < 0.0:
                raise ValueError(f"{self.name} roll_limit must be finite and >= 0")
        roll = rng.uniform(-roll_limit, roll_limit, (n,))
        quat = quat_from_euler_xyz(roll, pitch, yaw).to(dtype=torch.float32, device=device)

        root = entity.data.default_root_state(device).clone()
        origins = env.scene.env_origins(device)
        root[ids, 0:2] = origins[ids, 0:2]
        root[ids, 2] = 0.0
        root[ids, 3:7] = quat
        root[ids, 7:13] = 0.0

        # Élan hook: forward base velocity on standing spawns (body +x -> world).
        fwd_range = params.get("forward_vel_range", cfg_pair := (0.0, 0.0))
        fwd_lo, fwd_hi = self._pair(fwd_range, cfg_pair, f"{self.name} forward_vel_range")
        stand_ids = ids[~is_mid]
        if stand_ids.numel() > 0 and fwd_hi > 0.0:
            vx = rng.uniform(fwd_lo, fwd_hi, (stand_ids.numel(),))
            quat_s = quat[~is_mid]
            body_v = torch.zeros((stand_ids.numel(), 3), dtype=torch.float32, device=device)
            body_v[:, 0] = vx
            root[stand_ids, 7:10] = quat_apply(quat_s, body_v)

        # Optional forward pitch angular momentum for standing/lean spawns.
        st_om_raw = params.get("standing_omega_range", (0.0, 0.0))
        st_om_lo, st_om_hi = self._pair(st_om_raw, (0.0, 0.0), f"{self.name} standing_omega_range")
        if stand_ids.numel() > 0 and st_om_hi > 0.0:
            omega_s = rng.uniform(st_om_lo, st_om_hi, (stand_ids.numel(),))
            quat_st = quat[~is_mid]
            body_w = torch.zeros((stand_ids.numel(), 3), dtype=torch.float32, device=device)
            body_w[:, 1] = _ROLL_FWD_SIGN * omega_s
            root[stand_ids, 10:13] = quat_apply(quat_st, body_w)

        # Mid-roll forward angular momentum about body +y.
        omega_range = params.get("midroll_omega_range", (0.0, 3.0))
        om_lo, om_hi = self._pair(omega_range, (0.0, 0.0), f"{self.name} midroll_omega_range")
        mid_ids = ids[is_mid]
        if mid_ids.numel() > 0 and om_hi > 0.0:
            omega = rng.uniform(om_lo, om_hi, (mid_ids.numel(),))
            quat_m = quat[is_mid]
            body_w = torch.zeros((mid_ids.numel(), 3), dtype=torch.float32, device=device)
            body_w[:, 1] = _ROLL_FWD_SIGN * omega
            root[mid_ids, 10:13] = quat_apply(quat_m, body_w)

        # Optional forward root velocity for mid-roll landing spawns (matches
        # the moving handoff state after the roll prefix).
        mid_vx_raw = params.get("midroll_forward_vel_range", (0.0, 0.0))
        mid_vx_lo, mid_vx_hi = self._pair(mid_vx_raw, (0.0, 0.0), f"{self.name} midroll_forward_vel_range")
        if mid_ids.numel() > 0 and (mid_vx_hi > 0.0 or mid_vx_lo != 0.0):
            vx = rng.uniform(mid_vx_lo, mid_vx_hi, (mid_ids.numel(),))
            quat_m = quat[is_mid]
            body_v = torch.zeros((mid_ids.numel(), 3), dtype=torch.float32, device=device)
            body_v[:, 0] = vx
            root[mid_ids, 7:10] = quat_apply(quat_m, body_v)

        default_q = entity.data.default_joint_pos(device)
        position = default_q.clone()
        width = position.shape[1]
        # Tuck all spawns: full random tuck for mid-roll spawns; for forward-lean
        # standing spawns the tuck factor scales with lean angle (0 at upright,
        # full at standing_pitch_forward_max) so the bridge states already have
        # the chin/legs tucked for the head-top pivot while exact standing
        # spawns stay at HOME.
        u_lo, u_hi = self._pair(
            params.get("tuck_factor_range", (0.3, 1.0)),
            (0.3, 1.0),
            f"{self.name} tuck_factor_range",
        )
        st_u_lo, st_u_hi = self._pair(
            params.get("standing_tuck_factor_range", (0.7, 1.0)),
            (0.7, 1.0),
            f"{self.name} standing_tuck_factor_range",
        )
        u_mid = rng.uniform(u_lo, u_hi, (n,))
        u_stand = rng.uniform(st_u_lo, st_u_hi, (n,))
        fwd_scale = torch.where(
            torch.tensor(standing_forward_max > 1e-6, device=device),
            pitch / max(standing_forward_max, 1e-6),
            torch.zeros_like(pitch),
        )
        back_scale = torch.where(
            torch.tensor(standing_back_max > 1e-6, device=device),
            -pitch / max(standing_back_max, 1e-6),
            torch.zeros_like(pitch),
        )
        lean_scale = torch.clamp(torch.maximum(fwd_scale, back_scale), 0.0, 1.0)
        u = torch.where(is_mid, u_mid, u_stand * lean_scale)
        for joint_idx, target in self._tuck:
            home = default_q[ids, joint_idx]
            position[ids, joint_idx] = home + u * (target - home)
        noise_std = float(params.get("joint_noise_std", 0.08))
        if noise_std > 0.0 and mid_ids.numel() > 0:
            noise = rng.normal(0.0, noise_std, (mid_ids.numel(), width))
            position[mid_ids] = position[mid_ids] + noise

        clearance = float(params.get("ground_clearance", self._ground_clearance))
        mid_z = self._pair(params.get("midroll_z_range", (0.10, 0.24)), (0.10, 0.24), f"{self.name} midroll_z_range")
        stand_z = self._pair(params.get("standing_z_range", (0.20, 0.24)), (0.20, 0.24), f"{self.name} standing_z_range")
        root[ids, 2] = self._ground_heights(
            env,
            entity,
            ids,
            root,
            position,
            origins,
            is_mid=is_mid,
            clearance=clearance,
            midroll_z=mid_z,
            standing_z=stand_z,
            rng=rng,
        )
        joint_velocity = torch.zeros_like(position)
        ankle_raw = params.get("midroll_ankle_vel_range", (0.0, 0.0))
        ankle_lo, ankle_hi = self._pair(ankle_raw, (0.0, 0.0), f"{self.name} midroll_ankle_vel_range")
        if mid_ids.numel() > 0 and self._ankle_idx and (ankle_hi != 0.0 or ankle_lo != 0.0):
            wheel_v = rng.uniform(ankle_lo, ankle_hi, (mid_ids.numel(),))
            for idx in self._ankle_idx:
                joint_velocity[mid_ids, idx] = wheel_v
        is_ho = torch.zeros(n, dtype=torch.bool, device=device)
        ho_step = torch.zeros(n, dtype=torch.float32, device=device)
        if self._ho is not None and self._ho["prob"] > 0.0:
            is_ho = rng.random((n,)) < self._ho["prob"]
            if bool(is_ho.any()):
                ho = self._ho
                nh = int(is_ho.sum().item())
                ii = torch.randint(0, ho["n"], (nh,), device=device)
                # random yaw rotation of snapshot orientation/velocity
                yaw_ho = yaw[is_ho]
                cy = torch.cos(yaw_ho * 0.5); sy = torch.sin(yaw_ho * 0.5)
                qz = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=1)
                qs = ho["q"][ii]
                w1,x1,y1,z1 = qz[:,0],qz[:,1],qz[:,2],qz[:,3]
                w2,x2,y2,z2 = qs[:,0],qs[:,1],qs[:,2],qs[:,3]
                quat_ho = torch.stack([
                    w1*w2 - x1*x2 - y1*y2 - z1*z2,
                    w1*x2 + x1*w2 + y1*z2 - z1*y2,
                    w1*y2 - x1*z2 + y1*w2 + z1*x2,
                    w1*z2 + x1*y2 - y1*x2 + z1*w2,
                ], dim=1)
                cyaw = torch.cos(yaw_ho); syaw = torch.sin(yaw_ho)
                def rotz_ho(v):
                    return torch.stack([cyaw*v[:,0]-syaw*v[:,1], syaw*v[:,0]+cyaw*v[:,1], v[:,2]], dim=1)
                ids_ho = ids[is_ho]
                root[ids_ho, 0:2] = origins[ids_ho, 0:2] + rng.uniform(-ho["pos_noise"], ho["pos_noise"], (nh,2)).to(device=device)
                root[ids_ho, 2] = origins[ids_ho, 2] + ho["z"][ii] + rng.uniform(0.0, 0.005, (nh,)).to(device=device)
                root[ids_ho, 3:7] = quat_ho
                root[ids_ho, 7:10] = rotz_ho(ho["v"][ii]) + rng.normal(0.0, ho["vel_noise"], (nh,3)).to(device=device)
                root[ids_ho, 10:13] = rotz_ho(ho["w"][ii]) + rng.normal(0.0, ho["vel_noise"]*0.5, (nh,3)).to(device=device)
                qmap = torch.as_tensor(self._ho_qpos_map, dtype=torch.long, device=device)
                vmap = torch.as_tensor(self._ho_qvel_map, dtype=torch.long, device=device)
                pos_s = ho["qpos_j"][ii][:, qmap]
                vel_s = ho["qvel_j"][ii][:, vmap]
                position[ids_ho] = pos_s + rng.normal(0.0, ho["jpos_noise"], pos_s.shape).to(device=device)
                joint_velocity[ids_ho] = vel_s + rng.normal(0.0, ho["jvel_noise"], vel_s.shape).to(device=device)
                quat = quat.clone()
                quat[is_ho] = quat_ho
                if ho["step"] is not None:
                    ho_step[is_ho] = ho["step"][ii]
                else:
                    ho_step[is_ho] = 120.0

        reset_mask = env.event_term_mask_buffer.scatter(ids)
        entity.write_root_state_tensor_to_sim(root, reset_mask)
        entity.write_joint_state_to_sim_mask(position, joint_velocity, reset_mask)

        state = _ensure_roll_state(env)
        spawn_angle = torch.where(is_mid, mid_pitch, torch.zeros_like(mid_pitch))
        full = torch.full((n,), 2.0 * math.pi, dtype=torch.float32, device=device)
        spawn_angle = torch.where(is_ho, full, spawn_angle)
        # Fixed horizontal lateral roll axis from the final spawn orientation.
        wq, xq, yq, zq = quat[:,0], quat[:,1], quat[:,2], quat[:,3]
        spawn_yaw = torch.atan2(2.0 * (wq*zq + xq*yq), 1.0 - 2.0 * (yq*yq + zq*zq))
        l0 = torch.stack([-torch.sin(spawn_yaw), torch.cos(spawn_yaw)], dim=1).to(dtype=torch.float32)
        state["l0_xy"][ids] = l0
        z_w = _body_axis_world(quat, 2)
        fwd_coord = z_w[:, 0] * l0[:, 1] - z_w[:, 1] * l0[:, 0]
        theta0 = torch.atan2(fwd_coord, z_w[:, 2])
        state["prev_theta"][ids] = theta0
        state["accum"][ids] = spawn_angle
        state["max_accum"][ids] = spawn_angle
        state["paid"][ids] = spawn_angle
        state["paid_boost"][ids] = spawn_angle
        state["head_latch"][ids] = is_mid | is_ho
        state["flat_gate"][ids] = 1.0
        state["support"][ids] = 1.0
        state["align_gate"][ids] = 1.0
        state["prev_aligned"][ids] = True
        state["prev_vz"][ids] = 0.0
        state["episode_step"][ids] = ho_step.to(dtype=state["episode_step"].dtype)
        state["done_step"][ids] = -1
        state["handoff"][ids] = is_ho
        state["last_update_step"] = -1
        state["last_accel_step"] = -1


class CyberDuckRollHandoffReset(ManagerTermBase):
    """Reset from snapshots of the roll-prefix handoff (landing training).

    Samples stored robot states (root pose/vel + joint pos/vel) recorded while
    the symmetric roll prefix is running, applies a random world yaw and small
    noise, writes them to the sim, and initializes the roll state as completed
    (frontier = 2*pi, head latch = true) so landing/stance rewards are active.
    """

    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        import numpy as np

        entity_cfg = cfg.params.get("asset_cfg")
        entity_name = getattr(entity_cfg, "name", None) or "robot"
        self._entity_name = str(entity_name)
        path = str(cfg.params.get("snapshot_file", "/tmp/cyberduck_eval/handoff_snapshots.npz"))
        data = np.load(path)
        self._q = torch.tensor(data["q"], dtype=torch.float32, device=env.device)
        self._z = torch.tensor(data["z"], dtype=torch.float32, device=env.device)
        self._v = torch.tensor(data["v"], dtype=torch.float32, device=env.device)
        self._w = torch.tensor(data["w"], dtype=torch.float32, device=env.device)
        self._qpos_j_np = np.asarray(data["qpos_joints"], dtype=np.float32)
        self._qvel_j_np = np.asarray(data["qvel_joints"], dtype=np.float32)
        self._step_t = torch.tensor(data["step"], dtype=torch.float32, device=env.device) if "step" in data else None
        self._n = int(self._q.shape[0])
        self._pos_noise = float(cfg.params.get("position_noise", 0.02))
        self._vel_noise = float(cfg.params.get("velocity_noise", 0.15))
        self._jpos_noise = float(cfg.params.get("joint_pos_noise", 0.05))
        self._jvel_noise = float(cfg.params.get("joint_vel_noise", 2.0))
        self._reset_prob = float(cfg.params.get("reset_prob", 1.0))

    def _reset_ids(self, env: ManagerBasedRlEnv, env_ids: Any) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(env.num_envs, dtype=torch.int64, device=env.device)
        if hasattr(env_ids, "mask"):
            return torch.nonzero(env_ids.mask, as_tuple=False).flatten()
        return env_ids.to(dtype=torch.int64, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: Any, **params: object) -> None:
        del params
        ids = self._reset_ids(env, env_ids)
        if ids.numel() == 0:
            return
        device = env.device
        rng = env.rng
        if self._reset_prob < 1.0:
            keep = rng.random((ids.numel(),)).to(device=device) < self._reset_prob
            ids = ids[keep]
            if ids.numel() == 0:
                return
        entity = env.scene[self._entity_name]
        n = ids.numel()
        idx = torch.floor(rng.random((n,)) * self._n).to(device=device, dtype=torch.long).clamp_(0, self._n - 1)
        yaw = rng.uniform(-math.pi, math.pi, (n,)).to(device=device, dtype=torch.float32)
        cy = torch.cos(yaw * 0.5)
        sy = torch.sin(yaw * 0.5)
        zeros = torch.zeros_like(cy)
        qz = torch.stack([cy, zeros, zeros, sy], dim=1)  # wxyz
        qs = self._q[idx]
        # q_new = qz * qs (Hamilton, wxyz)
        w1, x1, y1, z1 = qz[:, 0], qz[:, 1], qz[:, 2], qz[:, 3]
        w2, x2, y2, z2 = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]
        quat = torch.stack(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dim=1,
        )
        cyaw = torch.cos(yaw)
        syaw = torch.sin(yaw)
        def rotz(v: torch.Tensor) -> torch.Tensor:
            return torch.stack(
                [cyaw * v[:, 0] - syaw * v[:, 1], syaw * v[:, 0] + cyaw * v[:, 1], v[:, 2]],
                dim=1,
            )
        lin = rotz(self._v[idx]) + rng.normal(0.0, self._vel_noise, (n, 3)).to(device=device)
        ang = rotz(self._w[idx]) + rng.normal(0.0, self._vel_noise * 0.5, (n, 3)).to(device=device)
        root = entity.data.default_root_state(device).clone()
        origins = env.scene.env_origins(device)
        root[ids, 0:2] = origins[ids, 0:2] + rng.uniform(-self._pos_noise, self._pos_noise, (n, 2)).to(device=device)
        root[ids, 2] = origins[ids, 2] + self._z[idx] + rng.uniform(0.0, 0.005, (n,)).to(device=device)
        root[ids, 3:7] = quat
        root[ids, 7:10] = lin
        root[ids, 10:13] = ang
        reset_mask = env.event_term_mask_buffer.scatter(ids)
        entity.write_root_state_tensor_to_sim(root, reset_mask)
        # Write ALL non-root qpos/qvel columns (including passive roller joints
        # tied by the timing-belt equality) exactly as captured, so no
        # constraint violation occurs; joint angles are unchanged by yaw.
        backend = env.backend
        ids_np = ids.detach().cpu().numpy()
        idx_np = idx.detach().cpu().numpy()
        qpos_view = backend._qpos_view
        qvel_view = backend._qvel_view
        qpos_view[ids_np, 7:] = self._qpos_j_np[idx_np]
        qvel_view[ids_np, 6:] = self._qvel_j_np[idx_np]

        state = _ensure_roll_state(env)
        wq, xq, yq, zq = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        spawn_yaw = torch.atan2(2.0 * (wq * zq + xq * yq), 1.0 - 2.0 * (yq * yq + zq * zq))
        l0 = torch.stack([-torch.sin(spawn_yaw), torch.cos(spawn_yaw)], dim=1).to(dtype=torch.float32)
        state["l0_xy"][ids] = l0
        z_w = _body_axis_world(quat, 2)
        theta0 = torch.atan2(z_w[:, 0] * l0[:, 1] - z_w[:, 1] * l0[:, 0], z_w[:, 2])
        state["prev_theta"][ids] = theta0
        full = torch.full((n,), 2.0 * math.pi, dtype=torch.float32, device=device)
        state["accum"][ids] = full
        state["max_accum"][ids] = full
        state["paid"][ids] = full
        state["paid_boost"][ids] = full
        state["head_latch"][ids] = True
        state["flat_gate"][ids] = 1.0
        state["support"][ids] = 1.0
        state["align_gate"][ids] = 1.0
        state["prev_aligned"][ids] = True
        state["prev_vz"][ids] = 0.0
        if self._step_t is not None:
            state["episode_step"][ids] = self._step_t[idx].to(dtype=state["episode_step"].dtype)
        else:
            state["episode_step"][ids] = 0
        state["done_step"][ids] = -1
        state["handoff"][ids] = True
        state["last_update_step"] = -1
        state["last_accel_step"] = -1


class CyberDuckRollYawSpinPenalty(_RollTermBase):
    """World-z angular velocity squared (yaw spinning while lying on the floor).

    Regression guard for CyberDuck: a policy rolled onto its side can otherwise
    spin about the vertical while supported, projecting yaw rate onto body-y
    and farming the forward-roll accumulator without ever somersaulting.
    A pure sagittal forward roll has ~zero world-z angular velocity.
    """

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        body = self._root_view(env)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        return torch.nan_to_num(ang_w[:, 2].square(), nan=0.0)


class CyberDuckRollReturnUpright(_RollTermBase):
    """Dense completion-gated return-to-upright term with gradient at any tilt.

    Unlike exp(-tilt^2/std^2) (which vanishes when lying) and clamp(cos tilt)
    (zero gradient past 90 deg), ``1 - tilt / pi`` decreases linearly from 1
    upright to 0 fully inverted and keeps a gradient toward vertical from any
    orientation.  Gated on roll completion + head latch so it never opposes
    the roll itself.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(260.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        quat = self._root_quat(env)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(torch.clamp(up_z, -1.0, 1.0))
        return (1.0 - tilt / math.pi) * _completion_gate(
            env, self._gate_lo, self._gate_hi, require_head=True
        )


class CyberDuckRollAlignmentPenalty(_RollTermBase):
    """1 - (body lateral axis . initial lateral axis) — sagittal-plane deviation.

    Zero for a pure forward/backward pitch roll; grows toward 1 when the robot
    yaws or rolls onto its side relative to the initial sagittal plane.
    """

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        state = _ensure_roll_state(env)
        quat = self._root_quat(env)
        y_w = _body_axis_world(quat, 1)
        align = y_w[:, 0] * state["l0_xy"][:, 0] + y_w[:, 1] * state["l0_xy"][:, 1]
        return torch.clamp(1.0 - align, 0.0, 2.0)


class CyberDuckRollBodyGravity(ManagerTermBase):
    """Yaw-invariant projected gravity (world gravity expressed in root body).

    The stock CyberDuck sensor path negates the world-frame ``upvector`` site
    z-axis, which rotates with world yaw and breaks sagittal symmetry for the
    forward-roll teacher/policy.  This term computes the true body-frame
    projected gravity from the root quaternion and ignores inherited sensor
    params so it can be dropped into the shared observation config.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        del cfg

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        entity_name = "robot"
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            root = "base_link"
        read_plan = getattr(env.scene, "read_plan", None)
        if read_plan is None:
            return torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        body = read_plan.body_tensor_view(entity_name, (root,))
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        gravity_w = env.scene[entity_name].data.gravity_vec_w(env.device)[0]
        return quat_apply_inverse(quat, gravity_w.expand((quat.shape[0], 3)))


@dataclass(kw_only=True)
class CyberDuckRollPhaseCommandCfg(CommandTermCfg):
    """13-wide roll phase command: 10-slot one-hot phase + linear time.

    The 13 command slots (= twist 3 + head_pose 4 + body_pose 6) are observed
    unchanged as 59-D policy input, but carry a discrete maneuver phase
    (step//8 capped at 9, one-hot in slots 0..9) plus normalized cycle time in
    slot 10 (slots 11,12 = 1, 0).  A small MLP can then phase-gate taught
    maneuvers essentially exactly while still using proprioception feedback.
    """

    frequency_hz: float = 1.0 / 6.0
    steps_per_cycle: float = 300.0
    resampling_time_range: tuple[float, float] = (1000.0, 1000.0)

    def build(self, env: ManagerBasedRlEnv) -> "CyberDuckRollPhaseCommand":
        return CyberDuckRollPhaseCommand(self, env)


class CyberDuckRollPhaseCommand(CommandTerm):
    """Per-env linear phase clock emitting the 13-slot roll phase command."""

    supports_reset_selection = True
    cfg: CyberDuckRollPhaseCommandCfg

    def __init__(self, cfg: CyberDuckRollPhaseCommandCfg, env: ManagerBasedRlEnv):
        self._frequency_hz = require_real(self.__class__.__name__, "frequency_hz", cfg.frequency_hz, minimum=0.0)
        self._steps_per_cycle = require_real(self.__class__.__name__, "steps_per_cycle", cfg.steps_per_cycle, minimum=1.0)
        super().__init__(cfg, env)
        self._phase = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._command = torch.zeros((env.num_envs, 13), dtype=torch.float32, device=env.device)
        self._current_dt: float | torch.Tensor = 0.0
        self._write_command(None)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    @property
    def phase(self) -> torch.Tensor:
        return self._phase

    def compute(self, dt: float | torch.Tensor) -> None:
        self._current_dt = dt
        super().compute(dt)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        self._phase = torch.where(reset_mask, torch.zeros_like(self._phase), self._phase)
        self._write_command(reset_mask)

    def _update_command(self) -> None:
        dt = self._current_dt
        if isinstance(dt, torch.Tensor):
            delta = dt.to(dtype=torch.float32, device=self._phase.device) * self._frequency_hz
        else:
            delta = torch.full_like(self._phase, float(dt) * self._frequency_hz)
        self._phase.add_(delta)
        self._phase.remainder_(1.0)
        self._write_command(None)

    def _write_command(self, reset_mask: torch.Tensor | None) -> None:
        n = self._phase.shape[0]
        values = torch.zeros_like(self._command)
        step = torch.floor(self._phase * self._steps_per_cycle).to(dtype=torch.int64)
        phase_idx = torch.clamp(step // 8, 0, 9)
        values[torch.arange(n, device=self._phase.device), phase_idx] = 1.0
        values[:, 10] = self._phase
        values[:, 11] = 1.0
        if reset_mask is None:
            self._command.copy_(values)
        else:
            self._command.copy_(torch.where(reset_mask[:, None], values, self._command))

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        self._write_command(reset_mask)

    def post_compute_reset(self) -> None:
        pass


@dataclass(kw_only=True)
class CyberDuckRollFourierCommandCfg(CommandTermCfg):
    """13-slot Fourier time encoding for the fixed 120-step roll reference."""

    total_steps: float = 120.0

    def build(self, env: ManagerBasedRlEnv) -> "CyberDuckRollFourierCommand":
        return CyberDuckRollFourierCommand(self, env)


class CyberDuckRollFourierCommand(CommandTerm):
    """Emit [u, sin(2pi k u), cos(2pi k u) k=1..6], u=clamp(step/120,0,1)."""

    supports_reset_selection = True
    cfg: CyberDuckRollFourierCommandCfg

    def __init__(self, cfg: CyberDuckRollFourierCommandCfg, env: ManagerBasedRlEnv):
        self._total_steps = require_real(self.__class__.__name__, "total_steps", cfg.total_steps, minimum=1.0)
        super().__init__(cfg, env)
        self._step = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._command = torch.zeros((env.num_envs, 13), dtype=torch.float32, device=env.device)
        self._write_command(None)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    @property
    def phase(self) -> torch.Tensor:
        return torch.clamp(self._step / self._total_steps, 0.0, 1.0)

    def compute(self, dt: float | torch.Tensor) -> None:
        super().compute(dt)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        env = getattr(self, "_env", None)
        state = getattr(env, _ROLL_STATE_ATTR, None) if env is not None else None
        if state is not None and "episode_step" in state:
            synced = state["episode_step"].to(dtype=torch.float32, device=self._step.device)
            self._step = torch.where(reset_mask, synced, self._step)
        else:
            self._step = torch.where(reset_mask, torch.zeros_like(self._step), self._step)
        self._write_command(reset_mask)

    def _update_command(self) -> None:
        self._step = self._step + 1.0
        self._write_command(None)

    def _write_command(self, reset_mask: torch.Tensor | None) -> None:
        u = torch.clamp(self._step / self._total_steps, 0.0, 1.0)
        vals = torch.zeros_like(self._command)
        vals[:, 0] = u
        for k in range(1, 7):
            vals[:, 2 * k - 1] = torch.sin(2.0 * math.pi * k * u)
            vals[:, 2 * k] = torch.cos(2.0 * math.pi * k * u)
        if reset_mask is None:
            self._command.copy_(vals)
        else:
            self._command.copy_(torch.where(reset_mask[:, None], vals, self._command))

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        self._write_command(reset_mask)

    def post_compute_reset(self) -> None:
        pass


@dataclass(kw_only=True)
class CyberDuckRollHatCommandCfg(CommandTermCfg):
    """13-slot piecewise-linear hat time basis over the 120-step roll horizon."""

    total_steps: float = 120.0

    def build(self, env: ManagerBasedRlEnv) -> "CyberDuckRollHatCommand":
        return CyberDuckRollHatCommand(self, env)


class CyberDuckRollHatCommand(CommandTerm):
    """Emit 13 hat basis values over u=clamp(step/120,0,1)."""

    supports_reset_selection = True
    cfg: CyberDuckRollHatCommandCfg

    def __init__(self, cfg: CyberDuckRollHatCommandCfg, env: ManagerBasedRlEnv):
        self._total_steps = require_real(self.__class__.__name__, "total_steps", cfg.total_steps, minimum=1.0)
        super().__init__(cfg, env)
        self._step = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._command = torch.zeros((env.num_envs, 13), dtype=torch.float32, device=env.device)
        self._write_command(None)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    @property
    def phase(self) -> torch.Tensor:
        return torch.clamp(self._step / self._total_steps, 0.0, 1.0)

    def compute(self, dt: float | torch.Tensor) -> None:
        super().compute(dt)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        env = getattr(self, "_env", None)
        state = getattr(env, _ROLL_STATE_ATTR, None) if env is not None else None
        if state is not None and "episode_step" in state:
            synced = state["episode_step"].to(dtype=torch.float32, device=self._step.device)
            self._step = torch.where(reset_mask, synced, self._step)
        else:
            self._step = torch.where(reset_mask, torch.zeros_like(self._step), self._step)
        self._write_command(reset_mask)

    def _update_command(self) -> None:
        self._step = self._step + 1.0
        self._write_command(None)

    def _write_command(self, reset_mask: torch.Tensor | None) -> None:
        u = torch.clamp(self._step / self._total_steps, 0.0, 1.0)
        centers = torch.linspace(0.0, 1.0, 13, dtype=torch.float32, device=self._step.device)
        sp = 1.0 / 12.0
        vals = torch.clamp(1.0 - (u[:, None] - centers[None, :]).abs() / sp, 0.0, 1.0)
        if reset_mask is None:
            self._command.copy_(vals)
        else:
            self._command.copy_(torch.where(reset_mask[:, None], vals, self._command))

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        self._write_command(reset_mask)

    def post_compute_reset(self) -> None:
        pass


class CyberDuckRollZeroObs(ManagerTermBase):
    """Return a constant zero block for unused observation slots."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._width = int(cfg.params.get("width", 14))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        return torch.zeros((env.num_envs, self._width), dtype=torch.float32, device=env.device)


class CyberDuckRollPhaseObs(ManagerTermBase):
    """Slice of the 13-wide roll phase command for the fixed command obs slots."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._start = int(cfg.params.get("slice_start", 0))
        self._end = int(cfg.params.get("slice_end", 13))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        manager = getattr(env, "command_manager", None)
        if manager is not None:
            try:
                command = manager.get_command("roll_phase")
                return command[:, self._start:self._end].to(dtype=torch.float32, device=env.device)
            except Exception:
                pass
        return torch.zeros((env.num_envs, self._end - self._start), dtype=torch.float32, device=env.device)


_ROLL_TEACHER_ACTIONS = (
    (1.271969, 0.859092, -0.317992, -2.498947, -1.375136, 0.743217, 0.000000, 0.000000, 1.271969, 0.859092, -0.317992, -2.498947, -3.000000, -3.000000),
    (3.000000, 2.026997, -2.082568, -2.535233, -2.648433, 0.798103, 0.000000, 0.000000, 3.000000, 2.026997, -2.082568, -2.535233, 2.626616, 2.626616),
    (-1.054928, -0.548317, 2.338042, 2.477473, 3.000000, 2.288842, 0.000000, 0.000000, -1.054928, -0.548317, 2.338042, 2.477473, -1.281002, -1.281002),
    (-0.239885, -0.244305, -2.976201, 1.296191, -0.737424, 0.010474, 0.000000, 0.000000, -0.239885, -0.244305, -2.976201, 1.296191, 3.000000, 3.000000),
    (2.768725, -1.289552, 2.301043, 2.348206, 2.620637, 3.000000, 0.000000, 0.000000, 2.768725, -1.289552, 2.301043, 2.348206, -0.058364, -0.058364),
    (0.082950, -2.331913, -2.930363, 0.530818, 0.010474, -0.971823, 0.000000, 0.000000, 0.082950, -2.331913, -2.930363, 0.530818, 2.236549, 2.236549),
    (2.836103, 0.328500, 2.425652, 1.390241, 1.119684, 2.302750, 0.000000, 0.000000, 2.836103, 0.328500, 2.425652, 1.390241, 0.182997, 0.182997),
    (0.087333, -2.098178, -2.478650, -2.169200, -2.897958, -1.863535, 0.000000, 0.000000, 0.087333, -2.098178, -2.478650, -2.169200, 2.632096, 2.632096),
    (-0.722051, 3.000000, -0.468019, 2.498909, 2.608778, 1.277431, 0.000000, 0.000000, -0.722051, 3.000000, -0.468019, 2.498909, -0.616326, -0.616326),
    (-1.052262, 0.208650, 0.426052, -3.000000, 3.000000, 1.219802, 0.000000, 0.000000, -1.052262, 0.208650, 0.426052, -3.000000, 1.962534, 1.962534),
)


class CyberDuckRollTeacherMatch(_RollTermBase):
    """MSE to the CEM roll-teacher action table, gated before roll completion.

    Gives PPO a dense gradient to follow the taught wind-up -> tuck -> roll
    trajectory (phase_idx comes from the linear phase in the roll_phase
    command, one control step behind the reward manager call).  The term shuts
    off once the rotation frontier approaches one full turn so landing rewards
    are free to optimize the exit stance.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"steps_per_cycle", "phase_offset", "complete_angle"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._steps_per_cycle = require_real(self.name, "steps_per_cycle", cfg.params.get("steps_per_cycle", 300.0), minimum=1.0)
        self._phase_offset = float(cfg.params.get("phase_offset", -1.0))
        self._complete_angle = require_real(self.name, "complete_angle", cfg.params.get("complete_angle", 2 * math.pi - 0.3))
        self._table = torch.tensor(_ROLL_TEACHER_ACTIONS, dtype=torch.float32, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        action_step = torch.clamp(state["episode_step"] - 1, min=0)
        phase_idx = torch.clamp(action_step // 8, 0, 9)
        target = self._table[phase_idx]
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        mse = torch.mean((action - target) ** 2, dim=1)
        not_complete = (state["max_accum"] < self._complete_angle).to(dtype=torch.float32)
        return torch.nan_to_num(mse, nan=0.0) * not_complete


class CyberDuckRollActionReferenceReward(_RollTermBase):
    """Negative MSE between current policy action and the reference roll schedule."""

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"action_table_path"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        import numpy as np

        path = str(cfg.params.get("action_table_path", ""))
        if not path:
            raise ValueError(f"{self.name} requires action_table_path")
        table = np.load(path).astype(np.float32)
        self._ref_actions = torch.tensor(table, dtype=torch.float32, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        ref_step = state["episode_step"] - 1
        idx = torch.clamp(ref_step, 0, self._ref_actions.shape[0] - 1)
        target = self._ref_actions[idx]
        valid = (ref_step < self._ref_actions.shape[0]).unsqueeze(1)
        target = torch.where(valid, target, torch.zeros_like(target))
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        return -(action - target).square().mean(dim=1)



class CyberDuckRollStandGoalReward(_RollTermBase):
    """Completion-gated product goal: four wheels + upright + height + HOME pose."""

    _WHEEL_SENSORS = (
        "l_roller_front_contact", "l_roller_back_contact",
        "r_roller_front_contact", "r_roller_back_contact",
    )
    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"gate_lo", "gate_hi", "target_height", "min_height", "pose_std"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(330.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))
        self._target_height = require_real(self.name, "target_height", cfg.params.get("target_height", 0.2196))
        self._min_height = require_real(self.name, "min_height", cfg.params.get("min_height", 0.09))
        self._pose_std = require_real(self.name, "pose_std", cfg.params.get("pose_std", 0.40), minimum=1e-6)
        self._wheel_views = tuple(env.scene.bind_sensor_data((name,)) for name in self._WHEEL_SENSORS)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        gate = _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)
        wfrac = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        for view in self._wheel_views:
            wfrac = wfrac + _sensor_bool(view, env).to(dtype=torch.float32)
        wfrac = wfrac / 4.0
        quat = self._root_quat(env)
        upz = torch.clamp(1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square()), 0.0, 1.0)
        z = self._root_pos(env)[:, 2]
        height = torch.clamp((z - self._min_height) / max(self._target_height - self._min_height, 1e-3), 0.0, 1.0)
        default, current = self._joint_default_and_current(env, _STANCE_JOINT_NAMES)
        pose_mse = torch.mean((current - default).square(), dim=1)
        pose = torch.exp(-pose_mse / self._pose_std**2)
        # Product-ish goal with an explicit crouch/single-wheel penalty:
        # four-wheel upright HOME scores +2.5; tripod/one-wheel poses score <0.
        return gate * wfrac.pow(4) * upz * height * pose


class CyberDuckRollNonWheelContactPenalty(_RollTermBase):
    """Completion-gated indicator of any non-wheel body/head ground contact."""

    _NON_WHEEL_SENSORS = frozenset({
        "base_contact_0", "base_contact_1", "neck_contact",
        "l_calf_contact", "r_calf_contact",
        "l_hip_yaw_contact", "l_hip_roll_contact", "l_hip_pitch_contact",
        "r_hip_yaw_contact", "r_hip_roll_contact", "r_hip_pitch_contact",
        "head_pitch_contact", "head_yaw_contact", "head_contact",
    })
    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi", "sensors"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))
        sensors = tuple(str(x) for x in cfg.params.get("sensors", self._NON_WHEEL_SENSORS))
        self._contact_views = tuple(env.scene.bind_sensor_data((name,)) for name in sensors)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        gate = _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)
        contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for view in self._contact_views:
            contact |= _sensor_bool(view, env)
        return contact.to(dtype=torch.float32) * gate


class CyberDuckRollPostCompletionActionPenalty(_RollTermBase):
    """Completion-delayed squared action magnitude toward the HOME target.

    On CyberDuck the actuator target uses ``use_default_offset`` with HOME as
    the default joint pose and zero wheel speed command, so a zero action holds
    the exact four-wheel HOME drive stance.  Once the forward roll completes
    (330-340 deg plus head latch), this term penalises the root-mean-square
    action norm after a fixed ``delay_steps`` grace window for finishing the
    landing.  The RMS norm keeps a constant-magnitude pull toward zero even for
    small actions (unlike a quadratic penalty whose gradient vanishes near the
    HOME target).  The gate is deliberately state-independent after completion
    (no velocity / height / wheel gates) so the policy cannot escape the
    shaping by rocking, crouching or unloading the rollers.  Positive quantity;
    use a negative weight.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"gate_lo", "gate_hi", "delay_steps"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(330.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(340.0)))
        self._delay_steps = int(require_real(self.name, "delay_steps", cfg.params.get("delay_steps", 0.0), minimum=0.0))

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        state = _ensure_roll_state(env)
        done = _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)
        cur_step = state["episode_step"].to(dtype=torch.long)
        newly_done = (done > 0.5) & (state["done_step"] < 0)
        if bool(newly_done.any()):
            state["done_step"] = torch.where(newly_done, cur_step, state["done_step"])
        elapsed = cur_step - state["done_step"]
        ready = state["handoff"] | (elapsed >= self._delay_steps)
        active = (state["done_step"] >= 0) & ready & (done > 0.0)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        rms = torch.sqrt(torch.mean(action.square(), dim=1) + 1e-8)
        return active.to(dtype=torch.float32) * rms



class CyberDuckRollPolicyAnchorReward(_RollTermBase):
    """Action anchor to a frozen PPO roll teacher until the roll is settled.

    The gate stays active through the entire rotation and landing and releases
    only once the roll is completed AND the robot is upright, low, and slow
    (settled on its wheels).  This protects the complete roll trajectory from
    post-completion recovery gradients while leaving the settled folded state
    free to be shaped toward the HOME drive pose.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {
            "checkpoint_path",
            "gate_lo",
            "gate_hi",
            "settle_min_height",
            "settle_full_height",
            "settle_min_upz",
            "settle_full_upz",
            "settle_max_ang_speed",
            "settle_full_ang_speed",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        path = str(cfg.params.get("checkpoint_path", ""))
        if not path:
            raise ValueError(f"{self.name} requires checkpoint_path")
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))
        self._settle_min_height = require_real(self.name, "settle_min_height", cfg.params.get("settle_min_height", 0.15))
        self._settle_full_height = require_real(self.name, "settle_full_height", cfg.params.get("settle_full_height", 0.175))
        self._settle_min_upz = require_real(self.name, "settle_min_upz", cfg.params.get("settle_min_upz", 0.80))
        self._settle_full_upz = require_real(self.name, "settle_full_upz", cfg.params.get("settle_full_upz", 0.90))
        self._settle_max_ang_speed = require_real(self.name, "settle_max_ang_speed", cfg.params.get("settle_max_ang_speed", 1.5), minimum=1e-3)
        self._settle_full_ang_speed = require_real(self.name, "settle_full_ang_speed", cfg.params.get("settle_full_ang_speed", 0.5), minimum=0.0)
        if self._settle_full_height <= self._settle_min_height:
            raise ValueError(f"{self.name} settle_full_height must exceed settle_min_height")
        if self._settle_full_upz <= self._settle_min_upz:
            raise ValueError(f"{self.name} settle_full_upz must exceed settle_min_upz")
        if self._settle_max_ang_speed <= self._settle_full_ang_speed:
            raise ValueError(f"{self.name} settle_max_ang_speed must exceed settle_full_ang_speed")
        state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
        dev = env.device
        self._mean = state["obs_normalizer._mean"].to(device=dev, dtype=torch.float32)
        self._std = state["obs_normalizer._std"].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
        self._layers = torch.nn.ModuleList()
        idxs = (0, 2, 4, 6)
        for i, idx in enumerate(idxs):
            lin = torch.nn.Linear(state[f"mlp.{idx}.weight"].shape[1], state[f"mlp.{idx}.weight"].shape[0])
            lin.weight.data.copy_(state[f"mlp.{idx}.weight"].float())
            lin.bias.data.copy_(state[f"mlp.{idx}.bias"].float())
            self._layers.append(lin.to(dev))
        self._act = torch.nn.ELU()
        for p in self._layers.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _anchor_action(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self._mean) / (self._std + 1e-2)
        for i, lin in enumerate(self._layers):
            x = lin(x)
            if i < len(self._layers) - 1:
                x = self._act(x)
        return x

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        done = _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)
        body = self._root_view(env)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        pos = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        ang_w = body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        upz = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        height_gate = torch.clamp(
            (pos[:, 2] - self._settle_min_height) / (self._settle_full_height - self._settle_min_height), 0.0, 1.0
        )
        upright_gate = torch.clamp(
            (upz - self._settle_min_upz) / (self._settle_full_upz - self._settle_min_upz), 0.0, 1.0
        )
        ang_speed = torch.sqrt(torch.nan_to_num(ang_w.square().sum(dim=1), nan=0.0) + 1e-8)
        slow_gate = torch.clamp(
            (self._settle_max_ang_speed - ang_speed)
            / max(self._settle_max_ang_speed - self._settle_full_ang_speed, 1e-6),
            0.0,
            1.0,
        )
        settled = height_gate * upright_gate * slow_gate
        gate = torch.clamp(1.0 - done * settled, 0.0, 1.0)
        buf = getattr(env, "obs_buf", None)
        if isinstance(buf, dict) and "obs" in buf and isinstance(buf["obs"], torch.Tensor):
            obs = buf["obs"].to(dtype=torch.float32, device=env.device)
        elif isinstance(buf, dict) and "policy" in buf and isinstance(buf["policy"], torch.Tensor):
            obs = buf["policy"].to(dtype=torch.float32, device=env.device)
        else:
            return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        ref = self._anchor_action(obs)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        rms = torch.sqrt(torch.mean((action - ref).square(), dim=1) + 1e-8)
        return -rms * gate



class CyberDuckRollRecoveryActionReward(_RollTermBase):
    """Post-completion action reward matching the PPO standup recovery policy.

    The recovery policy is queried with command slots zeroed; reward is the
    negative MSE between the roll policy action and the frozen recovery action,
    active only once roll completion is latched.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset({"checkpoint_path", "gate_lo", "gate_hi"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        path = str(cfg.params.get("checkpoint_path", ""))
        if not path:
            raise ValueError(f"{self.name} requires checkpoint_path")
        self._gate_lo = require_real(self.name, "gate_lo", cfg.params.get("gate_lo", math.radians(300.0)))
        self._gate_hi = require_real(self.name, "gate_hi", cfg.params.get("gate_hi", math.radians(330.0)))
        state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
        dev = env.device
        self._mean = state["obs_normalizer._mean"].to(device=dev, dtype=torch.float32)
        self._std = state["obs_normalizer._std"].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
        self._layers = torch.nn.ModuleList()
        for idx in (0, 2, 4, 6):
            lin = torch.nn.Linear(state[f"mlp.{idx}.weight"].shape[1], state[f"mlp.{idx}.weight"].shape[0])
            lin.weight.data.copy_(state[f"mlp.{idx}.weight"].float())
            lin.bias.data.copy_(state[f"mlp.{idx}.bias"].float())
            self._layers.append(lin.to(dev))
        self._act = torch.nn.ELU()
        for p in self._layers.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _recovery_action(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self._mean) / (self._std + 1e-2)
        for i, lin in enumerate(self._layers):
            x = lin(x)
            if i < len(self._layers) - 1:
                x = self._act(x)
        return x.clamp(-6.0, 6.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        self._update_accum(env)
        gate = _completion_gate(env, self._gate_lo, self._gate_hi, require_head=True)
        buf = getattr(env, "obs_buf", None)
        if isinstance(buf, dict) and "obs" in buf and isinstance(buf["obs"], torch.Tensor):
            obs = buf["obs"].to(dtype=torch.float32, device=env.device).clone()
        elif isinstance(buf, dict) and "policy" in buf and isinstance(buf["policy"], torch.Tensor):
            obs = buf["policy"].to(dtype=torch.float32, device=env.device).clone()
        else:
            return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        obs[:, 46:59] = 0.0
        ref = self._recovery_action(obs)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        mse = torch.mean((action - ref).square(), dim=1)
        return -mse * gate



class CyberDuckRollHybridTeacherAnchorReward(_RollTermBase):
    """Dense RMS action anchor to the three-branch PPO reference policy.

    Teacher actions are obtained from three frozen PPO states sharing the
    59-D observation contract: early roll soup, main roll, and recovery.  The
    branch is selected by the episode step decoded from the 13-D hat phase
    command (step = sum(phase * linspace(0,1,13)) * 120).  Reward is the
    negative RMS action error, always active, so PPO distils the phase-gated
    reference behaviour into one standard MLP actor without a supervised loss.
    """

    _PARAMS = _RollTermBase._PREFIX_PARAMS | frozenset(
        {"checkpoint_path_early", "checkpoint_path_main", "checkpoint_path_rec", "t1_steps", "t2_steps", "roll_only"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._t1 = require_real(self.name, "t1_steps", cfg.params.get("t1_steps", 32.0), minimum=0.0)
        self._t2 = require_real(self.name, "t2_steps", cfg.params.get("t2_steps", 82.0), minimum=0.0)
        if self._t2 < self._t1:
            raise ValueError(f"{self.name} t2_steps must be >= t1_steps")
        self._roll_only = bool(cfg.params.get("roll_only", False))
        dev = env.device
        self._nets = []
        for key in ("checkpoint_path_early", "checkpoint_path_main", "checkpoint_path_rec"):
            path = str(cfg.params.get(key, ""))
            if not path:
                raise ValueError(f"{self.name} requires {key}")
            state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
            mean = state["obs_normalizer._mean"].reshape(1, -1).to(device=dev, dtype=torch.float32)
            std = state["obs_normalizer._std"].reshape(1, -1).to(device=dev, dtype=torch.float32).clamp_min(1e-6)
            layers = torch.nn.ModuleList()
            for idx in (0, 2, 4, 6):
                lin = torch.nn.Linear(state[f"mlp.{idx}.weight"].shape[1], state[f"mlp.{idx}.weight"].shape[0])
                lin.weight.data.copy_(state[f"mlp.{idx}.weight"].float())
                lin.bias.data.copy_(state[f"mlp.{idx}.bias"].float())
                layers.append(lin.to(dev))
            for p in layers.parameters():
                p.requires_grad_(False)
            self._nets.append((mean, std, layers))
        self._act = torch.nn.ELU()
        self._centers = torch.linspace(0.0, 1.0, 13, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _branch_action(self, obs: torch.Tensor, net_index: int) -> torch.Tensor:
        mean, std, layers = self._nets[net_index]
        x = (obs - mean) / (std + 1e-2)
        for i, lin in enumerate(layers):
            x = lin(x)
            if i < len(layers) - 1:
                x = self._act(x)
        return x

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        buf = getattr(env, "obs_buf", None)
        if isinstance(buf, dict) and "obs" in buf and isinstance(buf["obs"], torch.Tensor):
            obs = buf["obs"].to(dtype=torch.float32, device=env.device)
        elif isinstance(buf, dict) and "policy" in buf and isinstance(buf["policy"], torch.Tensor):
            obs = buf["policy"].to(dtype=torch.float32, device=env.device)
        else:
            return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        a_early = self._branch_action(obs, 0)
        a_main = self._branch_action(obs, 1)
        a_rec = self._branch_action(obs, 2)
        u = (obs[:, 46:59] * self._centers).sum(dim=1)
        step = u * 120.0
        ref = torch.where((step < self._t2).unsqueeze(1), a_main, a_rec)
        ref = torch.where((step < self._t1).unsqueeze(1), a_early, ref)
        action = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        rms = torch.sqrt(torch.mean((action - ref).square(), dim=1) + 1e-8)
        if self._roll_only:
            rms = rms * (step < self._t2).to(dtype=torch.float32)
        return -rms


__all__ = [
    "CyberDuckRollActionReferenceReward",
    "CyberDuckRollPolicyAnchorReward",
    "CyberDuckRollHybridTeacherAnchorReward",
    "CyberDuckRollRecoveryActionReward",
    "CyberDuckRollStandGoalReward",
    "CyberDuckRollNonWheelContactPenalty",
    "CyberDuckRollPostCompletionActionPenalty",
    "CyberDuckRollAlignmentPenalty",
    "CyberDuckRollBacktrackPenalty",
    "CyberDuckRollHeadPivotQuality",
    "CyberDuckRollReferenceReward",
    "CyberDuckRollSupportReward",
    "CyberDuckRollTrackReward",
    "CyberDuckRollArrivalDamping",
    "CyberDuckRollBodyGravity",
    "CyberDuckRollFlatnessPenalty",
    "CyberDuckRollHeadActionPenalty",
    "CyberDuckRollHeadContactAfterRoll",
    "CyberDuckRollHandoffReset",
    "CyberDuckRollHeadPivot",
    "CyberDuckRollHeadTuck",
    "CyberDuckRollHeightAfterRoll",
    "CyberDuckRollLandingComposite",
    "CyberDuckRollLandingSharp",
    "CyberDuckRollLateralVelocityPenalty",
    "CyberDuckRollOverspeedPenalty",
    "CyberDuckRollHatCommand",
    "CyberDuckRollHatCommandCfg",
    "CyberDuckRollZeroObs",
    "CyberDuckRollFourierCommand",
    "CyberDuckRollFourierCommandCfg",
    "CyberDuckRollPhaseCommand",
    "CyberDuckRollPhaseCommandCfg",
    "CyberDuckRollPhaseObs",
    "CyberDuckRollPlanarSpeedAfterRoll",
    "CyberDuckRollPoseAfterRoll",
    "CyberDuckRollProgress",
    "CyberDuckRollProgressBoost",
    "CyberDuckRollReturnUpright",
    "CyberDuckRollReset",
    "CyberDuckRollRiseVelocity",
    "CyberDuckRollSagittalPenalty",
    "CyberDuckRollSettleAfterRoll",
    "CyberDuckRollStandTax",
    "CyberDuckRollSymmetryPenalty",
    "CyberDuckRollTeacherMatch",
    "CyberDuckRollUprightAfterRoll",
    "CyberDuckRollVerticalAccelPenalty",
    "CyberDuckRollWheelAssist",
    "CyberDuckRollWheelContactAfterRoll",
    "CyberDuckRollYawSpinPenalty",
]

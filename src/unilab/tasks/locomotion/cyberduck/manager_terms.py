"""CyberDuck task-owned Manager terms.

Two gaps in UniLab 1.6.6 are closed here for the duck:

* :class:`CyberDuckPoseCommand` — ``UniformPoseCommand`` predates the
  mask-preserving reset boundary the Manager runtime calls on every reset. A
  pose command is held until the next resampling tick, so both hooks are no-ops;
  the subclass exists so the fixed ``[twist(3), head_pose(4), body_pose(6)]``
  command layout can be part of every CyberDuck task without changing the
  observation width.
* :class:`CyberDuckJointFriction` — the entity facade exposes ``dof_frictionloss``
  / ``dof_damping`` reset capabilities (the MuJoCo backend supports both), but the
  built-in MDP only ships ``dof_armature``. Servo Coulomb friction and viscous
  damping are the dominant unmodelled plant terms on a 3.4 kg duck, so the task
  family randomizes them here.
"""

from __future__ import annotations

import math
import re
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from unilab.base.reset_selection import ResetSelection
from unilab.envs.mdp.actions import (
    JointPositionAction,
    JointPositionActionCfg,
    JointVelocityAction,
    JointVelocityActionCfg,
)
from unilab.envs.mdp.observations import joint_view
from unilab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg
from unilab.managers.command_manager import CommandTerm, CommandTermCfg
from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.tasks.locomotion.common.manager_terms import SensorTermBase, require_real
from unilab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_from_angle_axis,
    quat_from_euler_xyz,
)

from .reference import side_step_reference_action

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers.types import ManagerBasedRlEnv


class CyberDuckPoseCommand(UniformPoseCommand):
    """Pose command with the mask-preserving reset refresh boundary."""

    supports_reset_selection = True

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        """Pose commands are held; nothing depends on the reset mask."""
        del reset_mask

    def post_compute_reset(self) -> None:
        """No cross-term post-compute state to refresh on reset."""


@dataclass(kw_only=True)
class CyberDuckPoseCommandCfg(UniformPoseCommandCfg):
    """Configuration for :class:`CyberDuckPoseCommand`."""

    def build(self, env: ManagerBasedRlEnv) -> CyberDuckPoseCommand:
        """Instantiate the pose command term for ``env``."""
        return CyberDuckPoseCommand(self, env)


@dataclass(kw_only=True)
class CyberDuckSkillClockCommandCfg(CommandTermCfg):
    """Six-wide body command whose last two columns are a periodic skill clock."""

    frequency_hz: float = 1.0
    initial_phase_range: tuple[float, float] = (0.0, 2.0 * math.pi)
    prefix: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # Ignored: the shared body_pose command block declares `ranges` for the pose
    # term, and an in-place task override cannot delete that inherited key.
    ranges: tuple[tuple[float, float], ...] | None = None

    def build(self, env: ManagerBasedRlEnv) -> CyberDuckSkillClockCommand:
        """Instantiate the clock command for ``env``."""
        return CyberDuckSkillClockCommand(self, env)


class CyberDuckSkillClockCommand(CommandTerm):
    """Device-resident periodic command preserving the common six-slot layout."""

    supports_reset_selection = True
    cfg: CyberDuckSkillClockCommandCfg

    def __init__(self, cfg: CyberDuckSkillClockCommandCfg, env: ManagerBasedRlEnv):
        self._frequency_hz = require_real(
            self.__class__.__name__, "frequency_hz", cfg.frequency_hz, minimum=0.0
        )
        if len(cfg.initial_phase_range) != 2:
            raise ValueError("initial_phase_range must contain [low, high]")
        self._phase_low = float(cfg.initial_phase_range[0])
        self._phase_high = float(cfg.initial_phase_range[1])
        if not (
            math.isfinite(self._phase_low)
            and math.isfinite(self._phase_high)
            and self._phase_low <= self._phase_high
        ):
            raise ValueError("initial_phase_range must be finite with low <= high")
        if len(cfg.prefix) != 4 or any(not math.isfinite(float(value)) for value in cfg.prefix):
            raise ValueError("prefix must contain four finite values")
        super().__init__(cfg, env)
        self._prefix = torch.tensor(cfg.prefix, dtype=torch.float32, device=env.device)
        self._phase = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._command = torch.zeros((env.num_envs, 6), dtype=torch.float32, device=env.device)
        self._current_dt: float | torch.Tensor = 0.0

    @property
    def command(self) -> torch.Tensor:
        """Return ``[prefix(4), sin(phase), cos(phase)]``."""
        return self._command

    @property
    def phase(self) -> torch.Tensor:
        """Expose the device phase for diagnostics and focused tests."""
        return self._phase

    def compute(self, dt: float | torch.Tensor) -> None:
        """Capture the manager-owned step width before the base dispatch."""
        self._current_dt = dt
        super().compute(dt)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        samples = self._rng.uniform(
            self._phase_low,
            self._phase_high,
            (self.num_envs,),
            dtype=torch.float32,
        )
        self._phase.copy_(torch.where(reset_mask, samples, self._phase))
        self._write_command(reset_mask)

    def _update_command(self) -> None:
        dt = self._current_dt
        if isinstance(dt, torch.Tensor):
            delta = dt.to(dtype=torch.float32, device=self._phase.device)
        else:
            delta = torch.full_like(self._phase, float(dt))
        self._phase.add_(delta * (2.0 * math.pi * self._frequency_hz))
        self._phase.remainder_(2.0 * math.pi)
        self._write_command(None)

    def _write_command(self, reset_mask: torch.Tensor | None) -> None:
        values = torch.empty_like(self._command)
        values[:, :4] = self._prefix
        values[:, 4] = torch.sin(self._phase)
        values[:, 5] = torch.cos(self._phase)
        if reset_mask is None:
            self._command.copy_(values)
        else:
            self._command.copy_(torch.where(reset_mask[:, None], values, self._command))

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        """Refresh reset rows without advancing their phase."""
        self._write_command(reset_mask)

    def post_compute_reset(self) -> None:
        """The clock has no state dependent on committed simulation writes."""


@dataclass(kw_only=True)
class CyberDuckLinearPhaseCommandCfg(CyberDuckSkillClockCommandCfg):
    """Six-wide body command whose last two columns are a linear normalized phase.

    Output is ``[prefix(4), phase / 2pi in [0,1), 1]``.  A linear ramp lets a
    small MLP phase-gate a taught maneuver accurately without resolving sharp
    transitions from slowly varying sin/cos features.
    """

    def build(self, env: ManagerBasedRlEnv) -> CyberDuckLinearPhaseCommand:
        return CyberDuckLinearPhaseCommand(self, env)


class CyberDuckLinearPhaseCommand(CyberDuckSkillClockCommand):
    """Periodic linear phase preserving the six-slot body_pose layout."""

    cfg: CyberDuckLinearPhaseCommandCfg

    def _write_command(self, reset_mask: torch.Tensor | None) -> None:
        values = torch.empty_like(self._command)
        values[:, :4] = self._prefix
        values[:, 4] = self._phase / (2.0 * math.pi)
        values[:, 5] = 1.0
        if reset_mask is None:
            self._command.copy_(values)
        else:
            self._command.copy_(torch.where(reset_mask[:, None], values, self._command))


def _bounds(value: Any, *, label: str) -> tuple[float, float]:
    """Validate one ``[low, high]`` randomization bound pair."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"{label} must be a two-value [low, high] pair")
    low, high = float(value[0]), float(value[1])
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{label} must be finite")
    if low < 0.0 or high < low:
        raise ValueError(f"{label} must satisfy 0 <= low <= high, got {value}")
    return low, high


class CyberDuckJointFriction(ManagerTermBase):
    """Reset-mode joint Coulomb-friction / viscous-damping randomization.

    ``ranges`` is either one ``[low, high]`` pair for every selected joint or a
    ``{joint-name-regex: [low, high]}`` mapping that must cover the selected
    joints exactly once (full ``re.fullmatch`` semantics, like the built-in
    model-field DR terms). Values are written as absolute model values on every
    reset; ``distribution="log_uniform"`` samples the ratio space instead.
    """

    _FIELDS = ("frictionloss", "damping")
    _PARAMS = frozenset({"ranges", "asset_cfg", "field", "distribution"})

    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Validate the declaration and bind the joint columns on the cold path."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        for required in ("ranges", "asset_cfg"):
            if required not in cfg.params:
                raise ValueError(f"{self.name} requires the '{required}' parameter")

        asset_cfg = cfg.params["asset_cfg"]
        if not hasattr(asset_cfg, "joint_ids") or not hasattr(asset_cfg, "name"):
            raise TypeError(f"{self.name} asset_cfg must be a SceneEntityCfg")
        field = cfg.params.get("field", "frictionloss")
        if field not in self._FIELDS:
            raise ValueError(f"{self.name} field must be one of {self._FIELDS}, got {field!r}")

        entity = cast("Entity", env.scene[asset_cfg.name])
        bind: Callable[..., tuple[Sequence[int], Any]]
        if field == "frictionloss":
            bind = entity.bind_joint_frictionloss_write
            self._write = entity.write_joint_frictionloss_to_sim
        else:
            bind = entity.bind_joint_damping_write
            self._write = entity.write_joint_damping_to_sim
        local_ids, _defaults = bind(asset_cfg.joint_ids, term_name=f"{self.name}:{field}")
        self._joint_ids = local_ids
        names = [entity.joint_names[int(index)] for index in local_ids]
        low, high = self._resolve_bounds(cfg.params["ranges"], names)
        self._low = torch.tensor(low, dtype=torch.float32, device=env.device)
        self._high = torch.tensor(high, dtype=torch.float32, device=env.device)

        distribution = cfg.params.get("distribution", "uniform")
        if distribution not in ("uniform", "log_uniform"):
            raise ValueError(
                f"{self.name} distribution must be 'uniform' or 'log_uniform', "
                f"got {distribution!r}"
            )
        self._log_uniform = distribution == "log_uniform"
        if self._log_uniform and bool((self._low <= 0.0).any()):
            raise ValueError(f"{self.name} log_uniform requires strictly positive bounds")

    def _resolve_bounds(
        self, ranges: Any, names: Sequence[str]
    ) -> tuple[list[float], list[float]]:
        if isinstance(ranges, (tuple, list)):
            low, high = _bounds(ranges, label=f"{self.name} ranges")
            return [low] * len(names), [high] * len(names)
        if not isinstance(ranges, dict) or not ranges:
            raise TypeError(f"{self.name} ranges must be a pair or a non-empty regex mapping")

        assigned: list[tuple[float, float] | None] = [None] * len(names)
        for pattern, value in ranges.items():
            if not isinstance(pattern, str):
                raise TypeError(f"{self.name} ranges keys must be regex strings")
            low_high = _bounds(value, label=f"{self.name} ranges[{pattern!r}]")
            try:
                matched = [i for i, name in enumerate(names) if re.fullmatch(pattern, name)]
            except re.error as exc:
                raise ValueError(f"{self.name} invalid regex {pattern!r}: {exc}") from exc
            if not matched:
                raise ValueError(
                    f"{self.name} ranges pattern {pattern!r} matched no joint; available={list(names)}"
                )
            for index in matched:
                if assigned[index] is not None:
                    raise ValueError(
                        f"{self.name} ranges patterns overlap for joint '{names[index]}'"
                    )
                assigned[index] = low_high
        missing = [names[i] for i, value in enumerate(assigned) if value is None]
        if missing:
            raise ValueError(f"{self.name} ranges must cover every selected joint; missing={missing}")
        bounds = [value for value in assigned if value is not None]
        return [value[0] for value in bounds], [value[1] for value in bounds]

    def _reset_ids(self, env: ManagerBasedRlEnv, env_ids: Any) -> torch.Tensor:
        device = env.device
        if env_ids is None:
            return torch.arange(self.num_envs, dtype=torch.int64, device=device)
        if isinstance(env_ids, ResetSelection):
            return torch.nonzero(env_ids.mask, as_tuple=False).flatten()
        return env_ids.to(dtype=torch.int64, device=device)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | ResetSelection | None,
        ranges: Any,
        asset_cfg: Any,
        field: str = "frictionloss",
        distribution: str = "uniform",
    ) -> None:
        """Sample and stage this reset's friction values for the selected rows."""
        del ranges, asset_cfg, distribution
        ids = self._reset_ids(env, env_ids)
        if ids.numel() == 0:
            return
        shape = (ids.numel(), self._low.numel())
        unit = env.rng.uniform(0.0, 1.0, shape, dtype=torch.float32).to(device=env.device)
        if self._log_uniform:
            span = torch.log(self._high) - torch.log(self._low)
            values = torch.exp(torch.log(self._low) + unit * span)
        else:
            values = self._low + unit * (self._high - self._low)
        self._write(values, self._joint_ids, ids, term_name=f"{self.name}:{field}")



# Per-(env, max-angle) constant mounting quaternion. Both the gyro and the
# gravity term of one task must rotate by the SAME sampled quaternion, so the
# cache is shared across term instances exactly like the built-in terms do.
_IMU_MISALIGNMENT_QUATS: weakref.WeakKeyDictionary[Any, dict[float, torch.Tensor]] = (
    weakref.WeakKeyDictionary()
)


def _imu_misalignment_quat(env: ManagerBasedRlEnv, max_angle_rad: float) -> torch.Tensor:
    """Sample (once per env and angle) the per-env IMU mounting rotation."""
    per_env = _IMU_MISALIGNMENT_QUATS.get(env)
    if per_env is None:
        per_env = {}
        _IMU_MISALIGNMENT_QUATS[env] = per_env
    quat = per_env.get(max_angle_rad)
    if quat is None:
        rng = env.rng
        axis = rng.standard_normal((env.num_envs, 3))
        angle = rng.uniform(0.0, max_angle_rad, (env.num_envs,), dtype=torch.float32)
        quat = quat_from_angle_axis(angle, axis).detach().to(dtype=torch.float32)
        per_env[max_angle_rad] = quat
    return quat


class CyberDuckImuMisaligned(ManagerTermBase):
    """Named-sensor reading rotated by a per-env constant IMU mounting error.

    The built-in ``*_imu_misaligned`` terms read the root body through the packed
    Torch read plan, which does not exist yet when the Manager probes observation
    shapes during construction. This task-owned term reads the backend sensor
    view directly (the same cold path ``builtin_sensor`` uses) and rotates it, so
    it works in construction probes and in the hot path. ``mode`` picks the
    sensor semantics: ``ang_vel`` keeps the gyro reading, ``gravity`` negates the
    up-vector into projected gravity.
    """

    _MODES = ("ang_vel", "gravity")
    _PARAMS = frozenset({"sensor_name", "mode", "max_angle_deg"})

    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the sensor view and the per-env mounting quaternion."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        sensor_name = cfg.params.get("sensor_name")
        if not isinstance(sensor_name, str) or not sensor_name:
            raise ValueError(f"{self.name} requires a non-empty sensor_name")
        mode = cfg.params.get("mode", "ang_vel")
        if mode not in self._MODES:
            raise ValueError(f"{self.name} mode must be one of {self._MODES}, got {mode!r}")
        max_angle_deg = float(cfg.params.get("max_angle_deg", 6.0))
        if not math.isfinite(max_angle_deg) or max_angle_deg < 0.0:
            raise ValueError(f"{self.name} max_angle_deg must be finite and non-negative")
        self._sensor_name = sensor_name
        self._mode = str(mode)
        self._max_angle_deg = max_angle_deg
        self._view = env.scene.bind_sensor_data((sensor_name,))
        self._quat = _imu_misalignment_quat(env, math.radians(max_angle_deg))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """The mounting error is constant for the whole run; reset is a no-op."""
        del env_ids

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        mode: str = "ang_vel",
        max_angle_deg: float = 6.0,
    ) -> torch.Tensor:
        """Return the bound sensor reading rotated by the mounting error."""
        if sensor_name != self._sensor_name or float(max_angle_deg) != self._max_angle_deg:
            raise ValueError(
                f"{self.name} was bound to sensor '{self._sensor_name}' at "
                f"{self._max_angle_deg} deg, received '{sensor_name}' at {max_angle_deg} deg"
            )
        value = torch.tensor(self._view.read(), dtype=torch.float32, device=env.device)
        if self._mode == "gravity":
            value = -value
        return quat_apply(self._quat.to(device=env.device), value)


class CyberDuckLateralAirTime(ManagerTermBase):
    """Reward foot air time only while a lateral command is active.

    ``feet_air_time`` gates on the full command norm, which keeps rewarding
    stepping while the duck rolls forward. The side-step channel needs the
    opposite: stepping counts only when ``|vy_cmd|`` exceeds the threshold, so
    forward wheeled driving stays free of gait noise.
    """

    _PARAMS = frozenset(
        {
            "sensor_groups",
            "command_name",
            "command_threshold",
            "threshold_min",
            "threshold_max",
            "axis",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Validate the declaration and bind one contact view per sensor."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        groups = cfg.params.get("sensor_groups")
        if not isinstance(groups, (tuple, list)) or not groups:
            raise ValueError(f"{self.name} requires non-empty sensor_groups")
        self._views: list[tuple[Any, ...]] = []
        for index, group in enumerate(groups):
            if not isinstance(group, (tuple, list)) or not group:
                raise ValueError(f"{self.name} sensor_groups[{index}] must be a non-empty list")
            self._views.append(tuple(env.scene.bind_sensor_data((name,)) for name in group))
        self._num_feet = len(groups)
        self._threshold_min = float(cfg.params.get("threshold_min", 0.08))
        self._threshold_max = float(cfg.params.get("threshold_max", 0.4))
        if not 0.0 <= self._threshold_min < self._threshold_max:
            raise ValueError(f"{self.name} needs 0 <= threshold_min < threshold_max")
        command_name = cfg.params.get("command_name")
        if not isinstance(command_name, str) or not command_name:
            raise ValueError(f"{self.name} requires a command_name")
        self._command_name = command_name
        self._command_threshold = float(cfg.params.get("command_threshold", 0.05))
        axis = cfg.params.get("axis", 1)
        if axis not in (0, 1, 2):
            raise ValueError(f"{self.name} axis must be 0, 1 or 2")
        self._axis = int(axis)
        self._air_time = torch.zeros(
            (self.num_envs, self._num_feet), dtype=torch.float32, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear the accumulated air time for the reset rows."""
        if env_ids is None:
            self._air_time.zero_()
        else:
            self._air_time[env_ids] = 0.0

    def _contact(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """One bool per foot: any roller of that foot is touching the ground."""
        per_foot = []
        for views in self._views:
            any_contact: torch.Tensor | None = None
            for view in views:
                value = torch.tensor(
                    view.read(), dtype=torch.float32, device=env.device
                ).reshape(env.num_envs)
                any_contact = value if any_contact is None else torch.maximum(any_contact, value)
            assert any_contact is not None
            per_foot.append(any_contact > 0.5)
        return torch.stack(per_foot, dim=1)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the number of feet inside the air-time window, lateral-gated."""
        del params
        contact = self._contact(env)
        self._air_time = torch.where(
            contact, torch.zeros_like(self._air_time), self._air_time + env.step_dt
        )
        inside = (self._air_time > self._threshold_min) & (self._air_time < self._threshold_max)
        reward = inside.to(dtype=torch.float32).sum(dim=1)
        command = env.command_manager.get_command(self._command_name)
        if command is None:
            raise KeyError(f"{self.name} command '{self._command_name}' not found")
        gate = torch.abs(command[:, self._axis]) > self._command_threshold
        return reward * gate.to(dtype=reward.dtype, device=reward.device)


class CyberDuckPhaseSwingLift(ManagerTermBase):
    """Reward the swing leg being off the ground during its clock half-cycle.

    The gait clock lives in the existing ``body_pose`` command slots
    ``[prefix(4), sin(phase), cos(phase)]``, so the 59/62 observation contract
    is unchanged. During the right-swing half (``sin > swing_gate``) the right
    foot must clear the ground; during the left-swing half the left foot must.
    Only short air times count (``max_air_time``), so a foot parked in the air
    earns nothing. The stance reward defaults to zero: paying for a planted
    foot would make standing still the optimum.

    This is a *curriculum* term: stage one only teaches alternating leg lifts
    while balancing; the lateral placement/progress rewards are added in later
    stages as the clock frequency and step targets grow.
    """

    _PARAMS = frozenset(
        {
            "sensor_groups",
            "clock_command_name",
            "swing_gate",
            "min_air_time",
            "max_air_time",
            "stance_reward",
            "stance_penalty",
            "entity_name",
            "yaw_rate_limit",
            "min_height",
            "max_tilt",
            "min_swing_hip_action",
            "command_name",
            "command_scale",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the two foot contact-sensor groups and the clock command."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        groups = cfg.params.get("sensor_groups")
        if not isinstance(groups, (tuple, list)) or len(groups) != 2:
            raise ValueError(f"{self.name} requires two sensor_groups (left, right)")
        self._views: list[tuple[Any, ...]] = []
        for index, group in enumerate(groups):
            if not isinstance(group, (tuple, list)) or not group:
                raise ValueError(f"{self.name} sensor_groups[{index}] must be a non-empty list")
            self._views.append(tuple(env.scene.bind_sensor_data((name,)) for name in group))
        clock = cfg.params.get("clock_command_name")
        if not isinstance(clock, str) or not clock:
            raise ValueError(f"{self.name} requires a clock_command_name")
        self._clock_name = clock
        self._swing_gate = float(cfg.params.get("swing_gate", 0.2))
        if not 0.0 <= self._swing_gate < 1.0:
            raise ValueError(f"{self.name} swing_gate must be in [0, 1)")
        self._min_air = float(cfg.params.get("min_air_time", 0.04))
        self._max_air = float(cfg.params.get("max_air_time", 0.30))
        if not 0.0 <= self._min_air < self._max_air:
            raise ValueError(f"{self.name} needs 0 <= min_air_time < max_air_time")
        self._stance_reward = float(cfg.params.get("stance_reward", 0.0))
        if self._stance_reward < 0.0:
            raise ValueError(f"{self.name} stance_reward must be non-negative")
        self._stance_penalty = float(cfg.params.get("stance_penalty", 0.0))
        if self._stance_penalty < 0.0:
            raise ValueError(f"{self.name} stance_penalty must be non-negative")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._yaw_rate_limit = float(cfg.params.get("yaw_rate_limit", 1.0e3))
        if self._yaw_rate_limit <= 0.0:
            raise ValueError(f"{self.name} yaw_rate_limit must be positive")
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        self._min_swing_hip_action = float(cfg.params.get("min_swing_hip_action", 0.0))
        self._command_name = str(cfg.params.get("command_name", "") or "")
        self._command_scale = float(cfg.params.get("command_scale", 0.02))
        if self._command_scale <= 0.0:
            raise ValueError(f"{self.name} command_scale must be positive")
        self._air_time = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear the accumulated air time for the reset rows."""
        if env_ids is None:
            self._air_time.zero_()
        else:
            self._air_time[env_ids] = 0.0

    def _contact(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """One bool per foot (left, right): any roller touching the ground."""
        per_foot = []
        for views in self._views:
            any_contact: torch.Tensor | None = None
            for view in views:
                value = torch.tensor(
                    view.read(), dtype=torch.float32, device=env.device
                ).reshape(env.num_envs)
                any_contact = value if any_contact is None else torch.maximum(any_contact, value)
            assert any_contact is not None
            per_foot.append(any_contact > 0.5)
        return torch.stack(per_foot, dim=1)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return one point per correctly lifted swing foot (plus optional stance)."""
        del params
        contact = self._contact(env)
        self._air_time = torch.where(
            contact, torch.zeros_like(self._air_time), self._air_time + env.step_dt
        )
        window = (self._air_time > self._min_air) & (self._air_time < self._max_air)
        clock = env.command_manager.get_command(self._clock_name)
        if clock is None:
            raise KeyError(f"{self.name} command '{self._clock_name}' not found")
        sin_phase = clock[:, 4]
        right_swing = sin_phase > self._swing_gate
        left_swing = sin_phase < -self._swing_gate
        lift_right = (right_swing & ~contact[:, 1] & window[:, 1]).to(dtype=torch.float32)
        lift_left = (left_swing & ~contact[:, 0] & window[:, 0]).to(dtype=torch.float32)
        stance = self._stance_reward * (
            (right_swing & contact[:, 0]).to(dtype=torch.float32)
            + (left_swing & contact[:, 1]).to(dtype=torch.float32)
        )
        # Hopping guard: while a swing window is active the OTHER foot must be
        # on the ground. Without it a robot lifts both feet 24% of the time.
        stance_air = (right_swing & ~contact[:, 0]) | (left_swing & ~contact[:, 1])
        positive = lift_left + lift_right + stance
        if self._yaw_rate_limit < 9.0e2:
            # Heading gate: lifting only pays while the base is not turning.
            # S1 runs spun 84 deg / 10 s while stepping, which would corrupt
            # any lateral placement added in the next curriculum stage.
            body = env.scene.read_plan.body_tensor_view(
                self._entity_name, (self._root_body_name,)
            )
            yaw_rate = quat_apply_inverse(
                body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device),
                body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device),
            )[:, 2]
            positive = positive * torch.exp(
                -(yaw_rate / self._yaw_rate_limit).square()
            )
        # Upright gate: a tipping robot loses foot contact, so without this the
        # fall itself earns the lift reward (a run collapsed into 10-step
        # episodes with the right foot airborne 100% of the time).
        body_view = env.scene.read_plan.body_tensor_view(
            self._entity_name, (self._root_body_name,)
        )
        root_pos = body_view.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        root_quat = body_view.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (root_quat[:, 1].square() + root_quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        upright_gate = (root_pos[:, 2] > self._min_height) & (tilt < self._max_tilt)
        positive = positive * upright_gate.to(dtype=positive.dtype)
        if self._command_name:
            command = env.command_manager.get_command(self._command_name)
            if command is None:
                raise KeyError(f"{self.name} command '{self._command_name}' not found")
            command_gate = torch.clamp(command[:, 1].abs() / self._command_scale, 0.0, 1.0)
            positive = positive * command_gate.to(dtype=positive.dtype)
        if self._min_swing_hip_action > 0.0:
            # Knee-up gate: only a swing leg whose hip-pitch target keeps the
            # foot under the body counts. Extending the leg forward (the pose
            # that looked like a kick) earns nothing.
            action = env.action_manager.action
            knee_up_right = (right_swing & (action[:, 6] > self._min_swing_hip_action)).to(
                dtype=positive.dtype
            )
            knee_up_left = (left_swing & (action[:, 2] > self._min_swing_hip_action)).to(
                dtype=positive.dtype
            )
            knee_up = torch.maximum(knee_up_right, knee_up_left)
            positive = positive * knee_up
        return positive - self._stance_penalty * stance_air.to(dtype=torch.float32)


@dataclass(kw_only=True)
class CyberDuckLegPositionActionCfg(JointPositionActionCfg):
    """Leg-only position action that holds the uncommanded head joints.

    A 10-D locomotion policy does not address the neck/head actuators. Without
    an explicit hold their control buffer stays at zero and the position servos
    straighten the head (neck +1.52 rad, head -1.44 rad relative to HOME),
    which shifts the CoM forward and topples the robot even with zero actions.
    This term writes the default joint positions for ``hold_joint_names`` every
    control step.
    """

    hold_joint_names: tuple[str, ...] = ()

    def build(self, env: "ManagerBasedRlEnv") -> "CyberDuckLegPositionAction":
        """Instantiate the leg action with the head hold."""
        return CyberDuckLegPositionAction(self, env)


class CyberDuckLegPositionAction(JointPositionAction):
    """Joint-position action that also commands the held joints to default."""

    cfg: CyberDuckLegPositionActionCfg

    def __init__(self, cfg: CyberDuckLegPositionActionCfg, env: "ManagerBasedRlEnv"):
        """Resolve the held joints and their default targets."""
        super().__init__(cfg, env)
        names = tuple(cfg.hold_joint_names)
        if names:
            ids, _ = self._entity.find_joints_by_actuator_names(names, preserve_order=True)
            self._hold_ids: tuple[int, ...] = tuple(ids)
            self._hold_target = self._entity.data.default_joint_pos(self._device)[
                :, ids
            ].clone()
        else:
            self._hold_ids = ()
            self._hold_target = None

    def apply_actions(self) -> None:
        """Publish the leg targets, then pin the held joints at default."""
        super().apply_actions()
        if not self._hold_ids:
            return
        bias = self._entity.data.encoder_bias_tensor.to(device=self._device)[
            :, list(self._hold_ids)
        ]
        self._entity.set_joint_position_target(
            self._hold_target - bias, joint_ids=self._hold_ids
        )



@dataclass(kw_only=True)
class CyberDuckRollTeacherJointActionCfg(JointPositionActionCfg):
    """Joint-position action with a fixed per-step teacher offset (residual RL)."""

    teacher_table_path: str = ""
    teacher_column_start: int = 0

    def build(self, env: "ManagerBasedRlEnv") -> "CyberDuckRollTeacherJointAction":
        """Instantiate the residual joint-position action."""
        return CyberDuckRollTeacherJointAction(self, env)


class CyberDuckRollTeacherJointAction(JointPositionAction):
    """Joint-position action whose output is policy residual + look-up teacher action."""

    cfg: CyberDuckRollTeacherJointActionCfg

    def __init__(self, cfg: CyberDuckRollTeacherJointActionCfg, env: "ManagerBasedRlEnv"):
        """Load the teacher table and bind the action dimension."""
        super().__init__(cfg, env)
        self._teacher_table: torch.Tensor | None = None
        self._teacher_offset = int(cfg.teacher_column_start)
        if cfg.teacher_table_path:
            import numpy as np

            arr = np.load(cfg.teacher_table_path)
            start = self._teacher_offset
            arr = arr[:, start : start + self.action_dim]
            self._teacher_table = torch.tensor(arr, dtype=torch.float32, device=self._device)

    def _teacher_offset_for(self, actions: torch.Tensor) -> torch.Tensor | None:
        table = getattr(self, "_teacher_table", None)
        state = getattr(self._env, "_cyberduck_roll_state", None)
        if table is None or state is None or "episode_step" not in state:
            return None
        step = state["episode_step"].clamp(0, table.shape[0] - 1)
        return table[step]

    def process_actions(self, actions: torch.Tensor) -> None:
        """Add the teacher look-up action to the policy residual before scaling."""
        offset = self._teacher_offset_for(actions)
        if offset is not None:
            actions = (actions + offset).contiguous()
        super().process_actions(actions)


@dataclass(kw_only=True)
class CyberDuckRollTeacherVelocityActionCfg(JointVelocityActionCfg):
    """Joint-velocity action with a fixed per-step teacher offset (residual RL)."""

    teacher_table_path: str = ""
    teacher_column_start: int = 0

    def build(self, env: "ManagerBasedRlEnv") -> "CyberDuckRollTeacherVelocityAction":
        """Instantiate the residual joint-velocity action."""
        return CyberDuckRollTeacherVelocityAction(self, env)


class CyberDuckRollTeacherVelocityAction(JointVelocityAction):
    """Joint-velocity action whose output is policy residual + look-up teacher action."""

    cfg: CyberDuckRollTeacherVelocityActionCfg

    def __init__(self, cfg: CyberDuckRollTeacherVelocityActionCfg, env: "ManagerBasedRlEnv"):
        """Load the teacher table and bind the action dimension."""
        super().__init__(cfg, env)
        self._teacher_table: torch.Tensor | None = None
        self._teacher_offset = int(cfg.teacher_column_start)
        if cfg.teacher_table_path:
            import numpy as np

            arr = np.load(cfg.teacher_table_path)
            start = self._teacher_offset
            arr = arr[:, start : start + self.action_dim]
            self._teacher_table = torch.tensor(arr, dtype=torch.float32, device=self._device)

    def _teacher_offset_for(self, actions: torch.Tensor) -> torch.Tensor | None:
        table = getattr(self, "_teacher_table", None)
        state = getattr(self._env, "_cyberduck_roll_state", None)
        if table is None or state is None or "episode_step" not in state:
            return None
        step = state["episode_step"].clamp(0, table.shape[0] - 1)
        return table[step]

    def process_actions(self, actions: torch.Tensor) -> None:
        """Add the teacher look-up action to the policy residual before scaling."""
        offset = self._teacher_offset_for(actions)
        if offset is not None:
            actions = (actions + offset).contiguous()
        super().process_actions(actions)

class CyberDuckPaddedAction(ManagerTermBase):
    """Expose the leg-only 10-D action as the shared 14-D ``last_action`` layout.

    Locomotion tasks do not need the four neck/head actuators, so their policy
    outputs ten leg dimensions (four per leg + the two ankle velocity drives).
    The observation contract stays 59 wide: this term re-inserts four zeros
    where the head block used to be, so task switching keeps identical inputs.
    """

    _PARAMS = frozenset()

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Reject unexpected parameters; the term is layout-only."""
        super().__init__(env)
        if set(cfg.params):
            raise TypeError(f"{self.name} takes no parameters; got {sorted(cfg.params)}")

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the action widened to the historical 14-D ordering."""
        del params
        action = env.action_manager.action
        if action.shape[1] == 14:
            return action
        if action.shape[1] != 10:
            raise ValueError(
                f"{self.name} expects 10 or 14 action dims, received {action.shape[1]}"
            )
        zeros = torch.zeros((env.num_envs, 4), dtype=action.dtype, device=action.device)
        # 10-D order is [l-leg(4), r-leg(4), ankle_l, ankle_r]; 14-D is
        # [l-leg(4), head(4), r-leg(4), ankle_l, ankle_r].
        return torch.cat((action[:, :4], zeros, action[:, 4:]), dim=1)


class CyberDuckPhaseFootPlacement(ManagerTermBase):
    """Reward placing the swing foot along the commanded lateral direction.

    The lift term only checks that a foot leaves the ground, which a policy can
    satisfy by splaying both legs outward while barely translating (the S3
    video showed exactly that). This term measures, in the body frame, how far
    the swing foot has moved laterally from where it last touched down, in the
    commanded direction, and caps the credit at ``step_target`` so oversized
    swings gain nothing. A yaw-rate gate keeps a turning body from faking
    lateral foot displacement.
    """

    _PARAMS = frozenset(
        {
            "sensor_groups",
            "clock_command_name",
            "command_name",
            "entity_name",
            "step_target",
            "swing_gate",
            "min_air_time",
            "yaw_rate_limit",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind contacts, the clock, the command and the two ankle bodies."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        groups = cfg.params.get("sensor_groups")
        if not isinstance(groups, (tuple, list)) or len(groups) != 2:
            raise ValueError(f"{self.name} requires two sensor_groups (left, right)")
        self._views: list[tuple[Any, ...]] = []
        for index, group in enumerate(groups):
            if not isinstance(group, (tuple, list)) or not group:
                raise ValueError(f"{self.name} sensor_groups[{index}] must be a non-empty list")
            self._views.append(tuple(env.scene.bind_sensor_data((name,)) for name in group))
        for key in ("clock_command_name", "command_name"):
            value = cfg.params.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{self.name} requires {key}")
        self._clock_name = str(cfg.params["clock_command_name"])
        self._command_name = str(cfg.params["command_name"])
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._step = float(cfg.params.get("step_target", 0.015))
        if self._step <= 0.0:
            raise ValueError(f"{self.name} step_target must be positive")
        self._swing_gate = float(cfg.params.get("swing_gate", 0.2))
        if not 0.0 <= self._swing_gate < 1.0:
            raise ValueError(f"{self.name} swing_gate must be in [0, 1)")
        self._yaw_rate_limit = float(cfg.params.get("yaw_rate_limit", 0.3))
        if self._yaw_rate_limit <= 0.0:
            raise ValueError(f"{self.name} yaw_rate_limit must be positive")
        self._min_air = float(cfg.params.get("min_air_time", 0.06))
        if self._min_air < 0.0:
            raise ValueError(f"{self.name} min_air_time must be non-negative")
        self._ref_y = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self._air = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._prev_contact = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name, "l_ankle_link", "r_ankle_link")

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Re-anchor the liftoff reference on the next call."""
        if env_ids is None:
            self._pending.fill_(True)
        else:
            self._pending[env_ids] = True

    def _contact(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        per_foot = []
        for views in self._views:
            any_contact: torch.Tensor | None = None
            for view in views:
                value = torch.tensor(
                    view.read(), dtype=torch.float32, device=env.device
                ).reshape(env.num_envs)
                any_contact = value if any_contact is None else torch.maximum(any_contact, value)
            assert any_contact is not None
            per_foot.append(any_contact > 0.5)
        return torch.stack(per_foot, dim=1)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return capped lateral placement credit for each swing foot."""
        del params
        body = env.scene.read_plan.body_tensor_view(
            self._entity_name, (self._root_body_name, "l_ankle_link", "r_ankle_link")
        )
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        root_pos = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        feet = body.pos_w[:, 1:3, :].to(dtype=torch.float32, device=env.device)
        offset = (feet - root_pos[:, None, :]).reshape(-1, 3)
        local = quat_apply_inverse(
            quat.repeat_interleave(2, dim=0), offset
        ).reshape(env.num_envs, 2, 3)
        foot_y = local[:, :, 1]
        contact = self._contact(env)
        if self._pending.any():
            self._ref_y = torch.where(self._pending[:, None], foot_y.detach(), self._ref_y)
            self._air = torch.where(
                self._pending[:, None],
                torch.zeros_like(self._air),
                self._air,
            )
            self._prev_contact = torch.where(
                self._pending[:, None], contact.detach(), self._prev_contact
            )
            self._pending.fill_(False)
        clock = env.command_manager.get_command(self._clock_name)
        command = env.command_manager.get_command(self._command_name)
        if clock is None or command is None:
            raise KeyError(
                f"{self.name} requires commands '{self._clock_name}' and '{self._command_name}'"
            )
        direction = torch.sign(command[:, 1].to(dtype=torch.float32, device=env.device))
        landed = contact & ~self._prev_contact
        lifted_long_enough = self._air >= self._min_air
        right_step = torch.clamp(
            direction * (foot_y[:, 1] - self._ref_y[:, 1]) / self._step, 0.0, 1.0
        )
        left_step = torch.clamp(
            direction * (foot_y[:, 0] - self._ref_y[:, 0]) / self._step, 0.0, 1.0
        )
        reward = right_step * (landed[:, 1] & lifted_long_enough[:, 1]).to(
            dtype=torch.float32
        ) + left_step * (landed[:, 0] & lifted_long_enough[:, 0]).to(dtype=torch.float32)
        # Track the planted position and air time after scoring the landing.
        self._ref_y = torch.where(contact, foot_y.detach(), self._ref_y)
        self._air = torch.where(
            contact, torch.zeros_like(self._air), self._air + env.step_dt
        )
        self._prev_contact = contact.detach()
        yaw_rate = quat_apply_inverse(
            quat, body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        )[:, 2]
        return reward * torch.exp(-(yaw_rate / self._yaw_rate_limit).square())


class CyberDuckPhaseStride(ManagerTermBase):
    """Command-scaled stride shaping: lift the swing foot to a target height
    and land it at a target lateral step, both proportional to |vy_cmd|.

    Height and step are *targets*, not minimums, so a fast command asks for a
    higher lift and a longer step while a slow command asks for a small, quiet
    step. The pose stays knee-up (hip-pitch target gate), the body stays
    upright, and heading is held (yaw-rate gate).
    """

    _PARAMS = frozenset(
        {
            "sensor_groups",
            "clock_command_name",
            "command_name",
            "entity_name",
            "swing_gate",
            "min_air_time",
            "clearance_base",
            "clearance_gain",
            "clearance_std",
            "max_clearance",
            "step_gain",
            "step_std",
            "max_step",
            "yaw_rate_limit",
            "min_height",
            "max_tilt",
            "min_swing_hip_action",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind contacts, the clock, the command and the two ankle bodies."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        groups = cfg.params.get("sensor_groups")
        if not isinstance(groups, (tuple, list)) or len(groups) != 2:
            raise ValueError(f"{self.name} requires two sensor_groups (left, right)")
        self._views: list[tuple[Any, ...]] = []
        for index, group in enumerate(groups):
            if not isinstance(group, (tuple, list)) or not group:
                raise ValueError(f"{self.name} sensor_groups[{index}] must be a non-empty list")
            self._views.append(tuple(env.scene.bind_sensor_data((name,)) for name in group))
        for key in ("clock_command_name", "command_name"):
            value = cfg.params.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{self.name} requires {key}")
        self._clock_name = str(cfg.params["clock_command_name"])
        self._command_name = str(cfg.params["command_name"])
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._swing_gate = float(cfg.params.get("swing_gate", 0.2))
        self._min_air = float(cfg.params.get("min_air_time", 0.06))
        self._clearance_base = float(cfg.params.get("clearance_base", 0.012))
        self._clearance_gain = float(cfg.params.get("clearance_gain", 0.5))
        self._clearance_std = float(cfg.params.get("clearance_std", 0.010))
        self._max_clearance = float(cfg.params.get("max_clearance", 0.06))
        self._step_gain = float(cfg.params.get("step_gain", 0.5))
        self._step_std = float(cfg.params.get("step_std", 0.008))
        self._max_step = float(cfg.params.get("max_step", 0.05))
        self._yaw_rate_limit = float(cfg.params.get("yaw_rate_limit", 0.3))
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        self._min_swing_hip_action = float(cfg.params.get("min_swing_hip_action", 0.3))
        for label, value in (
            ("clearance_std", self._clearance_std),
            ("step_std", self._step_std),
            ("yaw_rate_limit", self._yaw_rate_limit),
        ):
            if value <= 0.0:
                raise ValueError(f"{self.name} {label} must be positive")
        self._ref_z = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._ref_y = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._air = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._prev_contact = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name, "l_ankle_link", "r_ankle_link")

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Re-anchor the lift/landing references on the next call."""
        if env_ids is None:
            self._pending.fill_(True)
        else:
            self._pending[env_ids] = True

    def _contact(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        per_foot = []
        for views in self._views:
            any_contact: torch.Tensor | None = None
            for view in views:
                value = torch.tensor(
                    view.read(), dtype=torch.float32, device=env.device
                ).reshape(env.num_envs)
                any_contact = value if any_contact is None else torch.maximum(any_contact, value)
            assert any_contact is not None
            per_foot.append(any_contact > 0.5)
        return torch.stack(per_foot, dim=1)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return command-scaled clearance plus landing-step credit."""
        del params
        body = env.scene.read_plan.body_tensor_view(
            self._entity_name, (self._root_body_name, "l_ankle_link", "r_ankle_link")
        )
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        root_pos = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        feet = body.pos_w[:, 1:3, :].to(dtype=torch.float32, device=env.device)
        offset = (feet - root_pos[:, None, :]).reshape(-1, 3)
        local = quat_apply_inverse(
            quat.repeat_interleave(2, dim=0), offset
        ).reshape(env.num_envs, 2, 3)
        foot_y = local[:, :, 1]
        foot_z = feet[:, :, 2]
        contact = self._contact(env)
        if self._pending.any():
            self._ref_z = torch.where(self._pending[:, None], foot_z.detach(), self._ref_z)
            self._ref_y = torch.where(self._pending[:, None], foot_y.detach(), self._ref_y)
            self._air = torch.where(
                self._pending[:, None], torch.zeros_like(self._air), self._air
            )
            self._prev_contact = torch.where(
                self._pending[:, None], contact.detach(), self._prev_contact
            )
            self._pending.fill_(False)
        clock = env.command_manager.get_command(self._clock_name)
        command = env.command_manager.get_command(self._command_name)
        if clock is None or command is None:
            raise KeyError(
                f"{self.name} requires commands '{self._clock_name}' and '{self._command_name}'"
            )
        sin_phase = clock[:, 4]
        vy = command[:, 1].to(dtype=torch.float32, device=env.device)
        abs_vy = vy.abs()
        direction = torch.sign(vy)
        target_clearance = torch.clamp(
            self._clearance_base + self._clearance_gain * abs_vy,
            0.0,
            self._max_clearance,
        )
        target_step = torch.clamp(self._step_gain * abs_vy, 0.0, self._max_step)
        right_swing = sin_phase > self._swing_gate
        left_swing = sin_phase < -self._swing_gate
        landed = contact & ~self._prev_contact
        lifted_long_enough = self._air >= self._min_air
        clearance = foot_z - self._ref_z
        step = direction[:, None] * (foot_y - self._ref_y)
        tgt_c = target_clearance[:, None]
        tgt_s = target_step[:, None]
        clear_credit = torch.exp(
            -((clearance - tgt_c) / self._clearance_std).square()
        )
        step_credit = torch.exp(-((step - tgt_s) / self._step_std).square())
        clear_r = clear_credit[:, 1] * (right_swing & ~contact[:, 1])
        clear_l = clear_credit[:, 0] * (left_swing & ~contact[:, 0])
        step_r = step_credit[:, 1] * (landed[:, 1] & lifted_long_enough[:, 1])
        step_l = step_credit[:, 0] * (landed[:, 0] & lifted_long_enough[:, 0])
        positive = clear_r + clear_l + step_r + step_l
        # Gate: upright body, held heading and a knee-up swing target.
        root_quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (root_quat[:, 1].square() + root_quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        upright_gate = (root_pos[:, 2] > self._min_height) & (tilt < self._max_tilt)
        yaw_rate = quat_apply_inverse(
            quat, body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        )[:, 2]
        heading_gate = torch.exp(-(yaw_rate / self._yaw_rate_limit).square())
        action = env.action_manager.action
        knee_up = (
            (right_swing & (action[:, 6] > self._min_swing_hip_action))
            | (left_swing & (action[:, 2] > self._min_swing_hip_action))
        )
        positive = positive * upright_gate.to(dtype=positive.dtype)
        positive = positive * heading_gate * knee_up.to(dtype=positive.dtype)
        # Update the references for the next step.
        self._ref_z = torch.where(contact, foot_z.detach(), self._ref_z)
        self._ref_y = torch.where(contact, foot_y.detach(), self._ref_y)
        self._air = torch.where(contact, torch.zeros_like(self._air), self._air + env.step_dt)
        self._prev_contact = contact.detach()
        return positive


class CyberDuckFilteredLateralProgress(ManagerTermBase):
    """Signed body-frame lateral speed after low-pass filtering.

    The per-step displacement reward can be farmed by a body that sways left
    and right while drifting a few millimetres per step: every step looks like
    progress even though the gait never translates. This term low-passes the
    body-frame lateral speed (default time constant 0.6 s) so an oscillation
    cancels itself, and pays ``clamp(direction * v_filtered, 0, max_speed)``.
    The upright/tilt gate and the forward/yaw consistency factors are kept from
    the displacement version.
    """

    _PARAMS = frozenset(
        {
            "command_name",
            "entity_name",
            "time_constant",
            "max_speed",
            "min_height",
            "max_tilt",
            "forward_speed_std",
            "yaw_rate_std",
            "scale_by_command",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the command and root body and size the filter state."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        command_name = cfg.params.get("command_name")
        if not isinstance(command_name, str) or not command_name:
            raise ValueError(f"{self.name} requires a command_name")
        self._command_name = command_name
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._tau = float(cfg.params.get("time_constant", 0.6))
        if self._tau <= 0.0:
            raise ValueError(f"{self.name} time_constant must be positive")
        self._max_speed = float(cfg.params.get("max_speed", 0.20))
        if self._max_speed <= 0.0:
            raise ValueError(f"{self.name} max_speed must be positive")
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        self._forward_speed_std = float(cfg.params.get("forward_speed_std", 0.30))
        self._yaw_rate_std = float(cfg.params.get("yaw_rate_std", 0.30))
        self._scale_by_command = bool(cfg.params.get("scale_by_command", False))
        self._filtered = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._prev_xy: torch.Tensor | None = None
        self._prev_yaw: torch.Tensor | None = None
        self._skip = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Drop the filter history across a reset row."""
        if env_ids is None:
            self._skip.fill_(True)
            self._filtered.zero_()
        else:
            self._skip[env_ids] = True
            self._filtered[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the gated, filtered lateral progress in metres per step."""
        del params
        command = env.command_manager.get_command(self._command_name)
        if command is None:
            raise KeyError(f"{self.name} command '{self._command_name}' not found")
        direction = torch.sign(command[:, 1].to(dtype=torch.float32, device=env.device))
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        position = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = (position[:, 2] > self._min_height) & (tilt < self._max_tilt)
        yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
        )
        if self._prev_xy is None:
            self._prev_xy = position[:, :2].clone()
            self._prev_yaw = yaw.clone()
            self._skip.fill_(False)
            return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        assert self._prev_yaw is not None and self._prev_xy is not None
        delta_world = position[:, :2] - self._prev_xy
        cos_yaw = torch.cos(self._prev_yaw)
        sin_yaw = torch.sin(self._prev_yaw)
        step_velocity = (
            -sin_yaw * delta_world[:, 0] + cos_yaw * delta_world[:, 1]
        ) / env.step_dt
        alpha = math.exp(-env.step_dt / self._tau)
        self._filtered = alpha * self._filtered + (1.0 - alpha) * step_velocity
        self._filtered = torch.where(
            self._skip, torch.zeros_like(self._filtered), self._filtered
        )
        self._prev_xy.copy_(position[:, :2])
        self._prev_yaw.copy_(yaw)
        self._skip.fill_(False)
        lin_vel = body.lin_vel_w
        ang_vel = body.ang_vel_w
        if lin_vel is None or ang_vel is None:
            raise NotImplementedError(
                f"{self.name} requires packed root-body linear/angular velocity"
            )
        lin_b = quat_apply_inverse(
            quat, lin_vel[:, 0, :].to(dtype=torch.float32, device=env.device)
        )
        ang_b = quat_apply_inverse(
            quat, ang_vel[:, 0, :].to(dtype=torch.float32, device=env.device)
        )
        consistency = torch.exp(
            -(
                lin_b[:, 0].square() / self._forward_speed_std**2
                + ang_b[:, 2].square() / self._yaw_rate_std**2
            )
        )
        if self._scale_by_command:
            # Outcome-only tracking: reaching the commanded lateral speed earns
            # full credit; overshooting adds nothing. The lift height and the
            # step length are left to the policy.
            speed = torch.clamp(command[:, 1].abs(), min=1.0e-3)
            tracked = torch.clamp(direction * self._filtered / speed, 0.0, 1.0)
            progress = tracked
        else:
            progress = (
                torch.clamp(direction * self._filtered, 0.0, self._max_speed) * env.step_dt
            )
        return progress * gate.to(dtype=progress.dtype) * consistency


class CyberDuckFallenReset(ManagerTermBase):
    """Reset the robot into a random fallen pose for the stand-up task.

    The root orientation is sampled from roll/pitch within ``tilt_max`` (full
    range once the curriculum is finished) and a uniform yaw; the joints are
    offset from their HOME defaults by ``joint_offset``. The root height is not
    guessed: when the MuJoCo model is reachable through the backend, forward
    kinematics places the lowest collision geom ``ground_clearance`` above the
    floor for the sampled orientation/joint pose. The old fixed 0.05-0.09 m
    height range buried the duck up to 0.16 m underground for most orientations,
    and MuJoCo's penetration correction flung it into the air at t = 0.
    ``height_range`` remains as a fallback for backends without FK access.
    """

    _PARAMS = frozenset(
        {
            "asset_cfg",
            "height_range",
            "joint_offset",
            "linear_velocity_scale",
            "angular_velocity_scale",
            "tilt_max",
            "ground_clearance",
            "fixed_roll",
            "fixed_pitch",
            "orientation_jitter",
        }
    )

    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Validate the ranges and bind the entity."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg")
        entity_name = getattr(asset_cfg, "name", None) or "robot"
        self._entity_name = str(entity_name)
        height = cfg.params.get("height_range", (0.20, 0.26))
        if not isinstance(height, (tuple, list)) or len(height) != 2:
            raise ValueError(f"{self.name} height_range must be a [low, high] pair")
        low, high = float(height[0]), float(height[1])
        if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low < high):
            raise ValueError(f"{self.name} height_range must satisfy 0 <= low < high")
        self._height_low = low
        self._height_high = high
        self._joint_offset = float(cfg.params.get("joint_offset", 0.3))
        if self._joint_offset < 0.0:
            raise ValueError(f"{self.name} joint_offset must be non-negative")
        self._lin_vel_scale = float(cfg.params.get("linear_velocity_scale", 0.10))
        self._ang_vel_scale = float(cfg.params.get("angular_velocity_scale", 0.20))
        self._tilt_max = float(cfg.params.get("tilt_max", math.pi))
        if not (0.0 <= self._tilt_max <= math.pi):
            raise ValueError(f"{self.name} tilt_max must be in [0, pi]")
        self._ground_clearance = float(cfg.params.get("ground_clearance", 0.003))
        if self._ground_clearance < 0.0:
            raise ValueError(f"{self.name} ground_clearance must be non-negative")
        for key in ("fixed_roll", "fixed_pitch"):
            value = cfg.params.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise TypeError(f"{self.name} {key} must be a real number or null")
        self._fixed_roll = cfg.params.get("fixed_roll")
        self._fixed_pitch = cfg.params.get("fixed_pitch")
        self._orientation_jitter = float(cfg.params.get("orientation_jitter", 0.05))
        if self._orientation_jitter < 0.0:
            raise ValueError(f"{self.name} orientation_jitter must be non-negative")
        self._fk_state: tuple[Any, ...] | None = None

    def _reset_ids(self, env: ManagerBasedRlEnv, env_ids: Any) -> torch.Tensor:
        device = env.device
        if env_ids is None:
            return torch.arange(self.num_envs, dtype=torch.int64, device=device)
        if isinstance(env_ids, ResetSelection):
            return torch.nonzero(env_ids.mask, as_tuple=False).flatten()
        return env_ids.to(dtype=torch.int64, device=device)

    def _live_params(self, params: dict[str, object]) -> tuple[float, float, float, float, float, float]:
        """Read engine-neutral tunables so event_curriculum stages take effect live."""
        def number(key: str, default: float) -> float:
            value = params.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{self.name} {key} must be a real number")
            result = float(value)
            if not math.isfinite(result):
                raise ValueError(f"{self.name} {key} must be finite")
            return result

        joint_offset = number("joint_offset", self._joint_offset)
        if joint_offset < 0.0:
            raise ValueError(f"{self.name} joint_offset must be non-negative")
        tilt_max = number("tilt_max", self._tilt_max)
        if not (0.0 <= tilt_max <= math.pi):
            raise ValueError(f"{self.name} tilt_max must be in [0, pi]")
        clearance = number("ground_clearance", self._ground_clearance)
        if clearance < 0.0:
            raise ValueError(f"{self.name} ground_clearance must be non-negative")
        return (
            joint_offset,
            number("linear_velocity_scale", self._lin_vel_scale),
            number("angular_velocity_scale", self._ang_vel_scale),
            tilt_max,
            clearance,
            self._height_low,
        )

    def _ensure_fk_state(self, env: ManagerBasedRlEnv, entity: Any) -> tuple[Any, ...] | None:
        """Cache the MuJoCo FK scratch state when this backend exposes a model."""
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
            joint_names = list(entity.joint_names)
            qpos_idx = np.asarray(
                backend.get_joint_state_qpos_indices(joint_names), dtype=np.int64
            )
            try:
                base_qpos = np.array(
                    backend.get_keyframe_qpos("home"), dtype=np.float64, copy=True
                )
            except Exception:
                base_qpos = np.array(backend.get_default_qpos(), dtype=np.float64, copy=True)
        except Exception:
            return None
        robot_geoms = tuple(i for i, name in enumerate(geom_names) if name != "floor")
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
        clearance: float,
        fallback_low: float,
        fallback_high: float,
        rng: Any,
    ) -> torch.Tensor:
        """Return world root z placing the lowest robot geom at ``clearance``."""
        device = env.device
        n = ids.numel()
        fk = self._ensure_fk_state(env, entity)
        if fk is None:
            return origins[ids, 2] + rng.uniform(
                fallback_low, fallback_high, (n,), dtype=torch.float32
            ).to(device=device)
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
        """Stage a physically valid random fallen root pose and joint configuration."""
        ids = self._reset_ids(env, env_ids)
        if ids.numel() == 0:
            return
        (
            joint_offset,
            lin_vel_scale,
            ang_vel_scale,
            tilt_max,
            clearance,
            fallback_low,
        ) = self._live_params(params)
        fallback_high = self._height_high
        entity = env.scene[self._entity_name]
        device = env.device
        n = ids.numel()
        rng = env.rng
        reset_mask = env.event_term_mask_buffer.scatter(ids)

        root = entity.data.default_root_state(device).clone()
        origins = env.scene.env_origins(device)
        xy = rng.uniform(-0.05, 0.05, (n, 2), dtype=torch.float32).to(device=device)
        root[ids, 0:2] = origins[ids, 0:2] + xy
        fixed_roll = params.get("fixed_roll", self._fixed_roll)
        fixed_pitch = params.get("fixed_pitch", self._fixed_pitch)
        if fixed_roll is not None or fixed_pitch is not None:
            jitter = float(params.get("orientation_jitter", self._orientation_jitter))
            roll_center = 0.0 if fixed_roll is None else float(fixed_roll)
            pitch_center = 0.0 if fixed_pitch is None else float(fixed_pitch)
            roll = (
                torch.full((n,), roll_center, dtype=torch.float32, device=device)
                + rng.uniform(-jitter, jitter, (n,), dtype=torch.float32).to(device=device)
            )
            pitch = (
                torch.full((n,), pitch_center, dtype=torch.float32, device=device)
                + rng.uniform(-jitter, jitter, (n,), dtype=torch.float32).to(device=device)
            )
        else:
            roll = rng.uniform(-tilt_max, tilt_max, (n,), dtype=torch.float32).to(device=device)
            pitch = rng.uniform(-tilt_max, tilt_max, (n,), dtype=torch.float32).to(device=device)
        yaw = rng.uniform(-math.pi, math.pi, (n,), dtype=torch.float32).to(device=device)
        root[ids, 3:7] = quat_from_euler_xyz(roll, pitch, yaw).to(device=device)
        root[ids, 7:10] = (
            rng.uniform(-1.0, 1.0, (n, 3), dtype=torch.float32).to(device=device)
            * lin_vel_scale
        )
        root[ids, 10:13] = (
            rng.uniform(-1.0, 1.0, (n, 3), dtype=torch.float32).to(device=device)
            * ang_vel_scale
        )

        default_q = entity.data.default_joint_pos(device)
        offsets = (
            rng.uniform(-1.0, 1.0, (n, default_q.shape[1]), dtype=torch.float32).to(
                device=device
            )
            * joint_offset
        )
        position = default_q.clone()
        position[ids] = default_q[ids] + offsets
        root[ids, 2] = self._ground_heights(
            env=env,
            entity=entity,
            ids=ids,
            root=root,
            position=position,
            origins=origins,
            clearance=clearance,
            fallback_low=fallback_low,
            fallback_high=fallback_high,
            rng=rng,
        )
        entity.write_root_state_tensor_to_sim(root, reset_mask)
        velocity = torch.zeros_like(position)
        entity.write_joint_state_to_sim_mask(position, velocity, reset_mask)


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


def _bind_posture_gate(
    env: ManagerBasedRlEnv, params: Mapping[str, object], term_name: str
) -> tuple[SceneEntityCfg, torch.Tensor, float] | None:
    """Bind an optional dense HOME-stance posture gate from term params."""
    has_joints = "posture_joint_names" in params
    has_std = "posture_std" in params
    if not (has_joints or has_std):
        return None
    names = params.get("posture_joint_names", _STANCE_JOINT_NAMES)
    if isinstance(names, str):
        names = (names,)
    names = tuple(str(name) for name in names)
    if not names:
        raise ValueError(f"{term_name} posture_joint_names must not be empty")
    raw_std = params.get("posture_std", 0.15)
    if isinstance(raw_std, bool) or not isinstance(raw_std, (int, float)):
        raise TypeError(f"{term_name} posture_std must be a real number")
    std = float(raw_std)
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError(f"{term_name} posture_std must be finite and positive")
    asset = env.scene[str(params.get("entity_name", "robot"))]
    available = list(asset.joint_names)
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"{term_name} unknown posture joint(s): {missing}")
    indices = [available.index(name) for name in names]
    asset_cfg = SceneEntityCfg(str(params.get("entity_name", "robot")), joint_names=names)
    asset_cfg.joint_ids = indices
    default = asset.data.default_joint_pos(env.device)[:, indices].clone()
    return asset_cfg, default, std


def _posture_gate_value(
    env: ManagerBasedRlEnv,
    gate: tuple[SceneEntityCfg, torch.Tensor, float] | None,
    term_name: str,
) -> torch.Tensor:
    """Return exp(-mean_sq_deviation / std^2), or 1 without a bound gate."""
    if gate is None:
        return torch.ones(env.num_envs, dtype=torch.float32, device=env.device)
    asset_cfg, default, std = gate
    current = (
        joint_view(env, asset_cfg, term_name)
        .joint_pos[:, asset_cfg.joint_ids]
        .to(dtype=torch.float32, device=env.device)
    )
    mean_sq = torch.mean((current - default).square(), dim=1)
    return torch.exp(-mean_sq / std**2)


class CyberDuckStandingBonus(ManagerTermBase):
    """One per step while the robot is upright at standing height.

    When ``contact_sensors`` is provided, the reward is multiplied by the
    fraction of listed roller contacts currently touching (0..1): a two-wheel
    wheelie still earns partial credit instead of a zero-reward cliff, while a
    flat four-roller HOME stance earns the full +15. The smooth fraction also
    gives a dense gradient from 1-2 contact wheels toward all four.
    """

    _PARAMS = frozenset(
        {
            "entity_name",
            "min_height",
            "max_tilt",
            "contact_sensors",
            "contact_power",
            "posture_joint_names",
            "posture_std",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the root body, standing thresholds and optional contacts."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._min_height = float(cfg.params.get("min_height", 0.20))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.25))
        sensors = cfg.params.get("contact_sensors", ())
        if isinstance(sensors, str):
            sensors = (sensors,)
        if not isinstance(sensors, (tuple, list)):
            raise TypeError(f"{self.name} contact_sensors must be a sequence of sensor names")
        self._contact_views = tuple(
            env.scene.bind_sensor_data((str(name),)) for name in sensors
        )
        self._contact_power = float(cfg.params.get("contact_power", 1.0))
        if not math.isfinite(self._contact_power) or self._contact_power <= 0.0:
            raise ValueError(f"{self.name} contact_power must be finite and positive")
        self._posture_gate = _bind_posture_gate(env, cfg.params, self.name)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def _contact_fraction(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """Return the fraction of bound roller contact sensors that are touching."""
        touching = []
        for view in self._contact_views:
            value = torch.tensor(
                view.read(), dtype=torch.float32, device=env.device
            ).reshape(env.num_envs)
            touching.append((value > 0.5).to(dtype=torch.float32))
        if not touching:
            return torch.ones(env.num_envs, dtype=torch.float32, device=env.device)
        return torch.stack(touching, dim=1).mean(dim=1)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return 1 (or contact fraction) where the root is tall and upright."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        position = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        standing = ((position[:, 2] > self._min_height) & (tilt < self._max_tilt)).to(
            dtype=torch.float32
        )
        if self._contact_views:
            standing = standing * self._contact_fraction(env).pow(self._contact_power)
        if self._posture_gate is not None:
            standing = standing * _posture_gate_value(env, self._posture_gate, self.name)
        return standing


class CyberDuckFourWheelContact(ManagerTermBase):
    """Upright-gated roller-ground contact fraction (0..1).

    Reads one contact sensor per roller; returns the mean touching fraction
    multiplied by ``exp(-tilt^2 / tilt_std^2)`` so a fallen robot lying on a
    wheel or two earns almost nothing. Together with the four-contact gate on
    ``CyberDuckStandingBonus`` this pulls the policy toward the HOME stance
    where all four rollers are flat on the floor.
    """

    _PARAMS = frozenset(
        {
            "entity_name",
            "contact_sensors",
            "tilt_std",
            "contact_power",
            "posture_joint_names",
            "posture_std",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the root body and roller contact sensors."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        sensors = cfg.params.get("contact_sensors")
        if isinstance(sensors, str):
            sensors = (sensors,)
        if not isinstance(sensors, (tuple, list)) or not sensors:
            raise ValueError(f"{self.name} requires non-empty contact_sensors")
        self._contact_views = tuple(
            env.scene.bind_sensor_data((str(name),)) for name in sensors
        )
        self._tilt_std = float(cfg.params.get("tilt_std", 0.5))
        if self._tilt_std <= 0.0:
            raise ValueError(f"{self.name} tilt_std must be positive")
        self._contact_power = float(cfg.params.get("contact_power", 1.0))
        if not math.isfinite(self._contact_power) or self._contact_power <= 0.0:
            raise ValueError(f"{self.name} contact_power must be finite and positive")
        self._posture_gate = _bind_posture_gate(env, cfg.params, self.name)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return contact fraction in [0, 1] times an upright gate."""
        del params
        fractions = []
        for view in self._contact_views:
            value = torch.tensor(
                view.read(), dtype=torch.float32, device=env.device
            ).reshape(env.num_envs)
            fractions.append((value > 0.5).to(dtype=torch.float32))
        contact = torch.stack(fractions, dim=1).mean(dim=1).pow(self._contact_power)
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = torch.exp(-tilt.square() / self._tilt_std**2)
        result = contact * gate
        if self._posture_gate is not None:
            result = result * _posture_gate_value(env, self._posture_gate, self.name)
        return result


class CyberDuckJointDeviationL2(ManagerTermBase):
    """Dense squared joint deviation from the HOME stance (12 non-wheel joints).

    ``posture`` is a Gaussian kernel that saturates to nearly zero for a
    contorted pose (splayed hips, folded calf, twisted neck/head), so a policy
    can sit in a saturated limit-pose with no gradient back to HOME. This term
    returns ``mean((q - q_home)^2)`` over the 12 joint-position channels
    (ankle wheels excluded because their angle is unbounded) so the gradient
    toward the straight-leg HOME stance never vanishes.
    """

    _DEFAULT_JOINTS = (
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
    _PARAMS = frozenset({"entity_name", "joint_names", "joint_weights"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Resolve the selected joints and cache their HOME defaults."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = str(cfg.params.get("entity_name", "robot"))
        asset = env.scene[entity_name]
        names = cfg.params.get("joint_names", self._DEFAULT_JOINTS)
        if isinstance(names, str):
            names = (names,)
        names = tuple(str(name) for name in names)
        if not names:
            raise ValueError(f"{self.name} joint_names must not be empty")
        available = list(asset.joint_names)
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"{self.name} unknown joint(s): {missing}")
        indices = [available.index(name) for name in names]
        raw_weights = cfg.params.get("joint_weights", {})
        if not isinstance(raw_weights, dict):
            raise TypeError(f"{self.name} joint_weights must be a dict of joint name to weight")
        unknown = [key for key in raw_weights if key not in names]
        if unknown:
            raise ValueError(f"{self.name} joint_weights unknown joint(s): {unknown}")
        weights = []
        for name in names:
            value = raw_weights.get(name, 1.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{self.name} joint_weights[{name!r}] must be a real number")
            weight = float(value)
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(f"{self.name} joint_weights[{name!r}] must be finite and positive")
            weights.append(weight)
        asset_cfg = SceneEntityCfg(entity_name, joint_names=names)
        asset_cfg.joint_ids = indices
        self._asset_cfg = asset_cfg
        self._default = asset.data.default_joint_pos(env.device)[:, indices].clone()
        self._weights = torch.tensor(weights, dtype=torch.float32, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return mean squared deviation from HOME over the selected joints."""
        del params
        current = (
            joint_view(env, self._asset_cfg, self.name)
            .joint_pos[:, self._asset_cfg.joint_ids]
            .to(dtype=torch.float32, device=env.device)
        )
        error = current - self._default
        return torch.mean(self._weights * error.square(), dim=1)


class CyberDuckHeightProgress(ManagerTermBase):
    """Smooth upright-gated height progress toward the standing height.

    The hard ``CyberDuckStandingBonus`` gate pays only once the robot has
    already reached standing height and tilt, which leaves a sitting/crouched
    pose (height ~0.145 m, tilt ~5 deg) as a local optimum. This term returns
    ``clamp((z - min_height) / (target_height - min_height), 0, 1)`` weighted by
    an upright gate ``exp(-tilt^2 / tilt_std^2)`` so that righting up and then
    extending the legs both receive a continuous gradient from a fallen start.
    """

    _PARAMS = frozenset({"entity_name", "min_height", "target_height", "tilt_std"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the root body and progress range."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._min_height = float(cfg.params.get("min_height", 0.10))
        self._target_height = float(cfg.params.get("target_height", 0.2196))
        if not self._target_height > self._min_height:
            raise ValueError(f"{self.name} target_height must exceed min_height")
        self._tilt_std = float(cfg.params.get("tilt_std", 0.50))
        if self._tilt_std <= 0.0:
            raise ValueError(f"{self.name} tilt_std must be positive")

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return upright-gated height progress in [0, 1]."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        position = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        progress = torch.clamp(
            (position[:, 2] - self._min_height) / (self._target_height - self._min_height),
            0.0,
            1.0,
        )
        gate = torch.exp(-tilt.square() / self._tilt_std**2)
        return progress * gate


class CyberDuckHeadingDrift(ManagerTermBase):
    """Penalize yaw drift away from the heading at episode reset.

    The bounded yaw-rate penalty only removes fast spins; a slow residual turn
    (S1 drifted 71 deg per 10 s while stepping) stays cheap because its
    instantaneous rate is below the kernel's saturation. This term accumulates
    nothing but returns the wrapped absolute heading deviation, so the cost
    grows with the drift itself. It is exactly zero for a robot that holds its
    reset heading, including a standing one.
    """

    _PARAMS = frozenset({"entity_name"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the root body whose heading is tracked."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._yaw0 = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Re-anchor the reference heading for the reset rows."""
        if env_ids is None:
            self._pending.fill_(True)
        else:
            self._pending[env_ids] = True

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the absolute wrapped heading deviation in radians."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
        )
        if self._pending.any():
            self._yaw0 = torch.where(self._pending, yaw.detach(), self._yaw0)
            self._pending.fill_(False)
        diff = yaw - self._yaw0
        return torch.atan2(torch.sin(diff), torch.cos(diff)).abs()


class CyberDuckSignedLateralProgress(ManagerTermBase):
    """Signed body-frame lateral speed; standing still receives exactly zero."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._command_name = str(cfg.params.get("command_name", "twist"))
        self._entity_name = str(cfg.params.get("entity_name", "robot"))
        entity_cfg = env.cfg.scene.entities.get(self._entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._root_body_name = root
        self._max_speed = require_real(
            self.name,
            "max_speed",
            cfg.params.get("max_speed", 0.10),
            minimum=0.0,
            strict_minimum=True,
        )

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "twist",
        entity_name: str = "robot",
        max_speed: float = 0.10,
    ) -> torch.Tensor:
        del command_name, entity_name, max_speed
        command = env.command_manager.get_command(self._command_name)
        if command is None:
            raise KeyError(f"{self.name} command '{self._command_name}' not found")
        body = env.scene.read_plan.body_tensor_view(
            self._entity_name, (self._root_body_name,)
        )
        local_velocity = quat_apply_inverse(body.quat_w[:, 0, :], body.lin_vel_w[:, 0, :])
        direction = torch.sign(command[:, 1].to(dtype=torch.float32, device=env.device))
        return torch.clamp(direction * local_velocity[:, 1], -self._max_speed, self._max_speed)


class _CyberDuckFootForceTerm(SensorTermBase):
    """Shared four-roller force binding with left/right normal-force reduction."""

    _allowed_params = frozenset(
        {
            "sensor_groups",
            "command_name",
            "body_command_name",
            "std",
            "amplitude",
            "body_names",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        raw_groups = cfg.params.get("sensor_groups")
        if not isinstance(raw_groups, (tuple, list)) or len(raw_groups) != 2:
            raise ValueError(f"{self.name} sensor_groups must contain left and right groups")
        groups: list[tuple[str, ...]] = []
        for index, group in enumerate(raw_groups):
            if not isinstance(group, (tuple, list)) or not group:
                raise ValueError(f"{self.name} sensor_groups[{index}] must be non-empty")
            names = tuple(str(name) for name in group)
            if any(not name for name in names):
                raise ValueError(f"{self.name} sensor names must be non-empty")
            groups.append(names)
        self._groups = tuple(groups)
        self._sensor_names = tuple(name for group in self._groups for name in group)
        view = self._bind(self._sensor_names)
        if any(width != 3 for width in view.dimensions):
            raise ValueError(
                f"{self.name} requires 3-D contact-force sensors, got {view.dimensions}"
            )

    @property
    def tensor_sensor_names(self) -> tuple[str, ...]:
        return self._sensor_names

    def _normal_load(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        values = env.scene.read_plan.sensor_tensor_views(
            env.scene["robot"], self._sensor_names
        ).values
        per_foot = []
        for group in self._groups:
            normal = torch.stack([values[name][:, 0].abs() for name in group], dim=1)
            per_foot.append(normal.sum(dim=1))
        return torch.stack(per_foot, dim=1).to(dtype=torch.float32, device=env.device)


class CyberDuckSideStepLoadTracking(_CyberDuckFootForceTerm):
    """Track alternating left/right unloading without exposing force to the actor."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._command_name = str(cfg.params.get("command_name", "twist"))
        self._body_command_name = str(cfg.params.get("body_command_name", "body_pose"))
        self._std = require_real(
            self.name, "std", cfg.params.get("std", 0.18), minimum=0.0, strict_minimum=True
        )
        self._amplitude = require_real(
            self.name, "amplitude", cfg.params.get("amplitude", 0.35), minimum=0.0
        )
        if self._amplitude > 0.5:
            raise ValueError(f"{self.name} amplitude must be at most 0.5")

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        twist = env.command_manager.get_command(self._command_name)
        body_pose = env.command_manager.get_command(self._body_command_name)
        if twist is None or body_pose is None:
            raise KeyError(f"{self.name} requires twist and body_pose commands")
        load = self._normal_load(env)
        right_ratio = load[:, 1] / load.sum(dim=1).clamp_min(1.0e-6)
        direction = torch.sign(twist[:, 1].to(dtype=torch.float32, device=env.device))
        target = 0.5 + self._amplitude * direction * body_pose[:, 4]
        return torch.exp(-torch.square(right_ratio - target) / self._std**2)


class CyberDuckLoadedFootSlip(_CyberDuckFootForceTerm):
    """Penalize lateral slip in proportion to the load carried by each ankle."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        raw_names = cfg.params.get("body_names", ("base_link", "l_ankle_link", "r_ankle_link"))
        if not isinstance(raw_names, (tuple, list)) or len(raw_names) != 3:
            raise ValueError(f"{self.name} body_names must be [root, left_ankle, right_ankle]")
        self._body_names = tuple(str(name) for name in raw_names)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return self._body_names

    @property
    def entity_name(self) -> str:
        return "robot"

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        load = self._normal_load(env)
        ratio = load / load.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
        body = env.scene.read_plan.body_tensor_view("robot", self._body_names)
        root_quat = body.quat_w[:, :1, :].expand(-1, 2, -1).reshape(-1, 4)
        foot_velocity = body.lin_vel_w[:, 1:3, :].reshape(-1, 3)
        local_velocity = quat_apply_inverse(root_quat, foot_velocity).reshape(env.num_envs, 2, 3)
        return torch.sum(ratio * torch.square(local_velocity[:, :, 1]), dim=1)


class CyberDuckSideStepReferenceAction(ManagerTermBase):
    """Imitation reward for the analytic side-step teacher action."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._command_name = str(cfg.params.get("command_name", "twist"))
        self._body_command_name = str(cfg.params.get("body_command_name", "body_pose"))
        self._std = require_real(
            self.name, "std", cfg.params.get("std", 0.20), minimum=0.0, strict_minimum=True
        )

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        del params
        twist = env.command_manager.get_command(self._command_name)
        body_pose = env.command_manager.get_command(self._body_command_name)
        if twist is None or body_pose is None:
            raise KeyError(f"{self.name} requires twist and body_pose commands")
        reference = side_step_reference_action(twist, body_pose)
        error = torch.mean(torch.square(env.action_manager.action - reference), dim=1)
        return torch.exp(-error / self._std**2)


class CyberDuckGatedLateralProgress(ManagerTermBase):
    """Per-step lateral displacement earned only while upright and standing tall.

    The velocity-kernel tracking reward saturates: at a 0.08 m/s command with
    std 0.3 a standing robot already keeps 93% of it, so there is no gradient
    toward moving. This term instead pays for the actual world-frame y progress
    of the root body, gated by height and tilt so a fallen robot earns nothing
    (falls are no longer terminal; they only cost time). Together those two
    changes turn "standing on a plateau above a cliff" into a plain slope.

    A second exploit appeared once the policy stopped spinning: it drove
    backwards at ~1 m/s with the hips steered, which gives a body-frame lateral
    component without any side-stepping. The command also fixes forward speed
    and yaw rate at zero, so the progress is scaled by a smooth factor
    ``exp(-(vx/std_x)^2 - (wz/std_w)^2)``: lateral credit is only paid while
    the rest of the commanded velocity is respected. The factor is smooth (no
    hard gate) so a learning policy still sees a gradient when it overshoots.
    """

    _PARAMS = frozenset(
        {
            "command_name",
            "entity_name",
            "min_height",
            "max_tilt",
            "max_step",
            "forward_speed_std",
            "yaw_rate_std",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the command and the root body to track."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        command_name = cfg.params.get("command_name")
        if not isinstance(command_name, str) or not command_name:
            raise ValueError(f"{self.name} requires a command_name")
        self._command_name = command_name
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        self._max_step = float(cfg.params.get("max_step", 0.05))
        self._forward_speed_std = float(cfg.params.get("forward_speed_std", 0.12))
        self._yaw_rate_std = float(cfg.params.get("yaw_rate_std", 0.3))
        if self._forward_speed_std <= 0.0 or self._yaw_rate_std <= 0.0:
            raise ValueError(f"{self.name} requires positive consistency stds")
        self._prev_xy: torch.Tensor | None = None
        self._prev_yaw: torch.Tensor | None = None
        self._skip = torch.zeros(self.num_envs, dtype=torch.bool, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Ignore the displacement across a reset row."""
        if env_ids is None:
            self._skip.fill_(True)
        else:
            self._skip[env_ids] = True

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return signed lateral progress for envs that are upright and tall."""
        del params
        command = env.command_manager.get_command(self._command_name)
        if command is None:
            raise KeyError(f"{self.name} command '{self._command_name}' not found")
        direction = torch.sign(command[:, 1].to(dtype=torch.float32, device=env.device))
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        position = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = (position[:, 2] > self._min_height) & (tilt < self._max_tilt)
        yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2].square() + quat[:, 3].square()),
        )
        if self._prev_xy is None:
            self._prev_xy = position[:, :2].clone()
            self._prev_yaw = yaw.clone()
            self._skip.fill_(False)
            return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        # Express the world-frame step in the PREVIOUS body frame: the command is
        # a body-frame lateral velocity, so a robot that spins must not be
        # rewarded for world-frame y progress.
        assert self._prev_yaw is not None and self._prev_xy is not None
        delta_world = position[:, :2] - self._prev_xy
        cos_yaw = torch.cos(self._prev_yaw)
        sin_yaw = torch.sin(self._prev_yaw)
        delta = -sin_yaw * delta_world[:, 0] + cos_yaw * delta_world[:, 1]
        self._prev_xy.copy_(position[:, :2])
        self._prev_yaw.copy_(yaw)
        progress = torch.clamp(direction * delta, -self._max_step, self._max_step)
        progress = torch.where(self._skip, torch.zeros_like(progress), progress)
        self._skip.fill_(False)
        # Lateral credit only while the rest of the command is respected:
        # driving forwards/backwards or yawing must not pay as side-stepping.
        lin_vel = body.lin_vel_w
        ang_vel = body.ang_vel_w
        if lin_vel is None or ang_vel is None:
            raise NotImplementedError(
                f"{self.name} requires packed root-body linear/angular velocity"
            )
        quat_f32 = quat.to(dtype=torch.float32, device=env.device)
        lin_b = quat_apply_inverse(quat_f32, lin_vel[:, 0, :].to(dtype=torch.float32, device=env.device))
        ang_b = quat_apply_inverse(quat_f32, ang_vel[:, 0, :].to(dtype=torch.float32, device=env.device))
        consistency = torch.exp(
            -(
                lin_b[:, 0].square() / self._forward_speed_std**2
                + ang_b[:, 2].square() / self._yaw_rate_std**2
            )
        )
        return progress * gate.to(dtype=progress.dtype) * consistency


class CyberDuckBodyVelocityPenalty(ManagerTermBase):
    """Bounded penalty on one body-frame velocity component.

    The side-step command fixes forward speed and yaw rate at zero. A positive
    tracking kernel cannot express those targets (it pays the most for standing
    still), and a quadratic penalty is nearly flat at the small rates a drift
    starts with. ``1 - exp(-(value/std)^2)`` is zero when the component is
    respected, saturates at 1, and already carries a real slope at small
    violations. ``axis`` selects the body-frame component: 0 forward, 2 yaw.
    """

    _PARAMS = frozenset({"entity_name", "axis", "std"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the commanded entity, its root body and the penalized axis."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        axis = int(cfg.params.get("axis", 0))
        if axis not in (0, 1, 2):
            raise ValueError(f"{self.name} axis must be 0, 1 or 2")
        self._axis = axis
        self._std = float(cfg.params.get("std", 0.2))
        if self._std <= 0.0:
            raise ValueError(f"{self.name} requires a positive std")
        self._entity_name = str(entity_name)
        self._root_body_name = root

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the bounded body-frame component penalty in [0, 1)."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        if self._axis == 2:
            values = quat_apply_inverse(
                quat,
                body.ang_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device),
            )[:, 2]
        else:
            values = quat_apply_inverse(
                quat,
                body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device),
            )[:, self._axis]
        return 1.0 - torch.exp(-(values / self._std).square())




class CyberDuckPlanarSpeedPenalty(ManagerTermBase):
    """Bounded penalty on horizontal world-frame root speed for stand-up.

    Keeps the recovered stance from rolling away (forward/backward/sideways):
    ``1 - exp(-(||v_xy|| / std)^2)`` is zero when still and saturates at 1.
    """

    _PARAMS = frozenset({"entity_name", "std"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the root body and speed scale."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._std = float(cfg.params.get("std", 0.10))
        if not math.isfinite(self._std) or self._std <= 0.0:
            raise ValueError(f"{self.name} std must be finite and positive")

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the bounded horizontal speed penalty in [0, 1)."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        velocity = body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        speed = torch.linalg.vector_norm(velocity[:, :2], dim=1)
        return 1.0 - torch.exp(-(speed / self._std).square())


class CyberDuckStartDriftPenalty(ManagerTermBase):
    """Bounded penalty on horizontal displacement from the reset position.

    Anchors each env's root xy at the first reward call after reset and returns
    ``1 - exp(-(distance / std)^2)``. Discourages rolling across the floor while
    getting up and wandering after standing up, while staying finite and smooth.
    """

    _PARAMS = frozenset({"entity_name", "std"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind the root body, drift scale and anchor buffers."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._std = float(cfg.params.get("std", 0.10))
        if not math.isfinite(self._std) or self._std <= 0.0:
            raise ValueError(f"{self.name} std must be finite and positive")
        self._anchor_xy = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Mark reset rows so the next call re-anchors their xy position."""
        if env_ids is None:
            self._pending.fill_(True)
        else:
            self._pending[env_ids] = True

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return the bounded xy drift penalty in [0, 1)."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        xy = body.pos_w[:, 0, :2].to(dtype=torch.float32, device=env.device)
        if self._pending.any():
            self._anchor_xy = torch.where(self._pending[:, None], xy.detach(), self._anchor_xy)
            self._pending.fill_(False)
        distance = torch.linalg.vector_norm(xy - self._anchor_xy, dim=1)
        return 1.0 - torch.exp(-(distance / self._std).square())

class CyberDuckFilteredLateralCommandPenalty(ManagerTermBase):
    """Bounded penalty on low-pass filtered lateral speed error vs command.

    Uses the same filtered body-frame lateral velocity idea as
    :class:`CyberDuckFilteredLateralProgress` but penalizes |v_filtered - vy_cmd|
    smoothly, so zero commands are actively stabilized and positive/negative
    side-step speeds are driven symmetrically toward the commanded value.
    """

    _PARAMS = frozenset(
        {"command_name", "entity_name", "time_constant", "std", "min_height", "max_tilt", "loss"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind command, root body, filter, and error scale."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        command_name = cfg.params.get("command_name", "twist")
        if not isinstance(command_name, str) or not command_name:
            raise ValueError(f"{self.name} requires command_name")
        self._command_name = command_name
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._tau = float(cfg.params.get("time_constant", 0.6))
        self._std = float(cfg.params.get("std", 0.04))
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        self._loss = str(cfg.params.get("loss", "bounded"))
        if self._loss not in ("bounded", "huber", "quadratic"):
            raise ValueError(f"{self.name} loss must be bounded, huber or quadratic")
        if self._tau <= 0.0 or self._std <= 0.0:
            raise ValueError(f"{self.name} requires positive time_constant and std")
        self._filtered = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear filter history on reset."""
        if env_ids is None:
            self._filtered.zero_()
        else:
            self._filtered[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return bounded filtered lateral speed error in [0, 1)."""
        del params
        command = env.command_manager.get_command(self._command_name)
        if command is None:
            raise KeyError(f"{self.name} command '{self._command_name}' not found")
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        position = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = (position[:, 2] > self._min_height) & (tilt < self._max_tilt)
        if body.lin_vel_w is None:
            raise NotImplementedError(f"{self.name} requires packed root linear velocity")
        lin_b = quat_apply_inverse(
            quat, body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        )
        alpha = math.exp(-env.step_dt / self._tau)
        self._filtered = alpha * self._filtered + (1.0 - alpha) * lin_b[:, 1]
        target = command[:, 1].to(dtype=torch.float32, device=env.device)
        ratio = (self._filtered - target) / self._std
        if self._loss == "huber":
            penalty = torch.sqrt(1.0 + ratio.square()) - 1.0
        elif self._loss == "quadratic":
            penalty = ratio.square()
        else:
            penalty = 1.0 - torch.exp(-ratio.square())
        return penalty * gate.to(dtype=penalty.dtype)


class CyberDuckActionChannelPenalty(ManagerTermBase):
    """Penalize selected raw action channels (optionally only above a margin).

    When a joint target saturates against its ctrlrange, penalties on the actual
    joint state have zero gradient inside the saturated region.  This term acts
    directly on the raw policy action channels so PPO can pull commands back
    below the saturation threshold.
    """

    _PARAMS = frozenset({"indices", "target", "upper", "lower"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind selected action indices and optional deadband bounds."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        raw_indices = cfg.params.get("indices")
        if not isinstance(raw_indices, (tuple, list)) or not raw_indices:
            raise ValueError(f"{self.name} requires non-empty indices")
        self._indices = tuple(int(i) for i in raw_indices)
        self._target = float(cfg.params.get("target", 0.0))
        self._upper = cfg.params.get("upper")
        self._lower = cfg.params.get("lower")
        if self._upper is not None:
            self._upper = float(self._upper)
        if self._lower is not None:
            self._lower = float(self._lower)
        if self._upper is not None and self._upper < self._target:
            raise ValueError(f"{self.name} upper must be >= target")
        if self._lower is not None and self._lower > self._target:
            raise ValueError(f"{self.name} lower must be <= target")

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return mean squared action excess/deviation over selected channels."""
        del params
        act = env.action_manager.action.to(dtype=torch.float32, device=env.device)
        sel = act[:, self._indices]
        if self._upper is not None or self._lower is not None:
            upper = float("inf") if self._upper is None else self._upper
            lower = float("-inf") if self._lower is None else self._lower
            excess = torch.clamp(sel - upper, min=0.0) + torch.clamp(lower - sel, min=0.0)
            error = excess
        else:
            error = sel - self._target
        return torch.mean(error.square(), dim=1)


class CyberDuckSwingDragPenalty(ManagerTermBase):
    """Penalize a swing-phase leg that stays grounded, low, or without knee-up.

    During the core of each clock swing window the respective swing foot must
    (1) break ground contact, (2) clear a minimum height relative to the root,
    and (3) produce a hip-pitch action above ``min_swing_hip_action``.  Penalty
    is 1 per bad swing leg and 0 otherwise, forcing both legs to alternate
    clean lifts instead of one leg dragging while the other does the stepping.
    """

    _PARAMS = frozenset(
        {
            "sensor_groups",
            "clock_command_name",
            "entity_name",
            "swing_gate",
            "min_swing_hip_action",
            "foot_body_names",
            "min_foot_relative_z",
            "min_height",
            "max_tilt",
            "command_name",
            "command_scale",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind contact sensors, clock, foot bodies and swing thresholds."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        groups = cfg.params.get("sensor_groups")
        if not isinstance(groups, (tuple, list)) or len(groups) != 2:
            raise ValueError(f"{self.name} requires two sensor_groups (left, right)")
        self._views = [tuple(env.scene.bind_sensor_data((name,)) for name in group) for group in groups]
        clock = cfg.params.get("clock_command_name")
        if not isinstance(clock, str) or not clock:
            raise ValueError(f"{self.name} requires clock_command_name")
        self._clock_name = clock
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        feet = cfg.params.get("foot_body_names", ("l_ankle_link", "r_ankle_link"))
        if not isinstance(feet, (tuple, list)) or len(feet) != 2:
            raise ValueError(f"{self.name} requires two foot_body_names")
        self._body_names = (root, str(feet[0]), str(feet[1]))
        self._swing_gate = float(cfg.params.get("swing_gate", 0.5))
        self._min_hip_action = float(cfg.params.get("min_swing_hip_action", 0.3))
        self._min_rel_z = float(cfg.params.get("min_foot_relative_z", -0.118))
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        self._command_name = str(cfg.params.get("command_name", "") or "")
        self._command_scale = float(cfg.params.get("command_scale", 0.02))
        if self._command_scale <= 0.0:
            raise ValueError(f"{self.name} command_scale must be positive")

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return self._body_names

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def _contact(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        per_foot = []
        for views in self._views:
            any_contact: torch.Tensor | None = None
            for view in views:
                value = torch.tensor(view.read(), dtype=torch.float32, device=env.device).reshape(env.num_envs)
                any_contact = value if any_contact is None else torch.maximum(any_contact, value)
            assert any_contact is not None
            per_foot.append(any_contact > 0.5)
        return torch.stack(per_foot, dim=1)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return 1 for each bad core-swing leg, else 0."""
        del params
        contact = self._contact(env)
        clock = env.command_manager.get_command(self._clock_name)
        if clock is None:
            raise KeyError(f"{self.name} command '{self._clock_name}' not found")
        sin_phase = clock[:, 4]
        right_core = sin_phase > self._swing_gate
        left_core = sin_phase < -self._swing_gate
        action = env.action_manager.action
        min_hip = self._min_hip_action
        bad_left = left_core & contact[:, 0]
        bad_right = right_core & contact[:, 1]
        if min_hip > 0.0:
            bad_left = bad_left | (left_core & (action[:, 2] < min_hip))
            bad_right = bad_right | (right_core & (action[:, 6] < min_hip))
        body = env.scene.read_plan.body_tensor_view(self._entity_name, self._body_names)
        pos = body.pos_w.to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = (pos[:, 0, 2] > self._min_height) & (tilt < self._max_tilt)
        rel_z_left = pos[:, 1, 2] - pos[:, 0, 2]
        rel_z_right = pos[:, 2, 2] - pos[:, 0, 2]
        bad_left = bad_left | (left_core & (rel_z_left < self._min_rel_z))
        bad_right = bad_right | (right_core & (rel_z_right < self._min_rel_z))
        penalty = (bad_left | bad_right).to(dtype=torch.float32)
        return penalty * gate.to(dtype=penalty.dtype)


class CyberDuckZeroCommandDriftPenalty(ManagerTermBase):
    """Penalize planar body drift only for zero (or near-zero) side-step commands.

    Standing samples are created by ``rel_standing_envs`` (command exactly 0).
    This term gives them a strong bounded penalty on planar root speed so the
    policy learns to stop and center instead of executing a biased gait.
    """

    _PARAMS = frozenset(
        {"command_name", "entity_name", "command_threshold", "std", "min_height", "max_tilt"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind command, root body, threshold, and speed scale."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        command_name = cfg.params.get("command_name", "twist")
        if not isinstance(command_name, str) or not command_name:
            raise ValueError(f"{self.name} requires command_name")
        self._command_name = command_name
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        self._entity_name = str(entity_name)
        self._root_body_name = root
        self._threshold = float(cfg.params.get("command_threshold", 5.0e-3))
        self._std = float(cfg.params.get("std", 0.03))
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        if self._threshold < 0.0 or self._std <= 0.0:
            raise ValueError(f"{self.name} requires threshold >= 0 and std > 0")

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (self._root_body_name,)

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return bounded planar-speed penalty for near-zero command rows in [0, 1)."""
        del params
        command = env.command_manager.get_command(self._command_name)
        if command is None:
            raise KeyError(f"{self.name} command '{self._command_name}' not found")
        body = env.scene.read_plan.body_tensor_view(self._entity_name, (self._root_body_name,))
        pos = body.pos_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = (pos[:, 2] > self._min_height) & (tilt < self._max_tilt)
        if body.lin_vel_w is None:
            raise NotImplementedError(f"{self.name} requires packed root linear velocity")
        lin_b = quat_apply_inverse(
            quat, body.lin_vel_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        )
        speed_sq = lin_b[:, 0].square() + lin_b[:, 1].square()
        penalty = 1.0 - torch.exp(-speed_sq / (self._std * self._std))
        zero = (command[:, 1].abs() < self._threshold).to(dtype=penalty.dtype)
        return penalty * zero * gate.to(dtype=penalty.dtype)


class CyberDuckBaseCenteredPenalty(ManagerTermBase):
    """Penalize sustained lateral base offset relative to the two ankle links.

    With root body at index 0 and the two foot bodies at indices 1/2, returns a
    bounded penalty on the lateral component of (base - foot midpoint) in the
    body frame. Keeps the torso/CoM from leaning or shifting to one side.
    """

    _PARAMS = frozenset({"entity_name", "foot_body_names", "std", "min_height", "max_tilt"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Bind root and foot bodies and lateral offset scale."""
        super().__init__(env)
        unexpected = set(cfg.params) - self._PARAMS
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        entity_name = cfg.params.get("entity_name", "robot")
        entity_cfg = env.cfg.scene.entities.get(entity_name) if env.cfg.scene else None
        root = getattr(entity_cfg, "root_body_name", None) if entity_cfg is not None else None
        if not isinstance(root, str) or not root:
            raise ValueError(f"{self.name} requires an entity root_body_name")
        feet = cfg.params.get("foot_body_names", ("l_ankle_link", "r_ankle_link"))
        if not isinstance(feet, (tuple, list)) or len(feet) != 2:
            raise ValueError(f"{self.name} requires two foot_body_names")
        self._entity_name = str(entity_name)
        self._body_names = (root, str(feet[0]), str(feet[1]))
        self._std = float(cfg.params.get("std", 0.03))
        self._min_height = float(cfg.params.get("min_height", 0.15))
        self._max_tilt = float(cfg.params.get("max_tilt", 0.5))
        if self._std <= 0.0:
            raise ValueError(f"{self.name} requires positive std")

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return self._body_names

    @property
    def entity_name(self) -> str:
        return self._entity_name

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> torch.Tensor:
        """Return bounded lateral base-offset penalty in [0, 1)."""
        del params
        body = env.scene.read_plan.body_tensor_view(self._entity_name, self._body_names)
        pos = body.pos_w.to(dtype=torch.float32, device=env.device)
        quat = body.quat_w[:, 0, :].to(dtype=torch.float32, device=env.device)
        up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.arccos(up_z.clamp(-1.0, 1.0))
        gate = (pos[:, 0, 2] > self._min_height) & (tilt < self._max_tilt)
        offset_world = pos[:, 0, :] - 0.5 * (pos[:, 1, :] + pos[:, 2, :])
        lateral = quat_apply_inverse(quat, offset_world)[:, 1]
        penalty = 1.0 - torch.exp(-(lateral / self._std).square())
        return penalty * gate.to(dtype=penalty.dtype)


__all__ = [
    "CyberDuckBodyVelocityPenalty",
    "CyberDuckFallenReset",
    "CyberDuckFilteredLateralProgress",
    "CyberDuckGatedLateralProgress",
    "CyberDuckHeadingDrift",
    "CyberDuckHeightProgress",
    "CyberDuckImuMisaligned",
    "CyberDuckLateralAirTime",
    "CyberDuckLoadedFootSlip",
    "CyberDuckJointDeviationL2",
    "CyberDuckFourWheelContact",
    "CyberDuckActionChannelPenalty",
    "CyberDuckBaseCenteredPenalty",
    "CyberDuckFilteredLateralCommandPenalty",
    "CyberDuckJointFriction",
    "CyberDuckLegPositionAction",
    "CyberDuckLegPositionActionCfg",
    "CyberDuckLinearPhaseCommand",
    "CyberDuckLinearPhaseCommandCfg",
    "CyberDuckPaddedAction",
    "CyberDuckPlanarSpeedPenalty",
    "CyberDuckPhaseStride",
    "CyberDuckStandingBonus",
    "CyberDuckPhaseFootPlacement",
    "CyberDuckPhaseSwingLift",
    "CyberDuckPoseCommand",
    "CyberDuckPoseCommandCfg",
    "CyberDuckSideStepLoadTracking",
    "CyberDuckSideStepReferenceAction",
    "CyberDuckSignedLateralProgress",
    "CyberDuckSkillClockCommand",
    "CyberDuckSkillClockCommandCfg",
    "CyberDuckStartDriftPenalty",
    "CyberDuckZeroCommandDriftPenalty",
    "CyberDuckSwingDragPenalty",
    "CyberDuckRollTeacherJointAction",
    "CyberDuckRollTeacherJointActionCfg",
    "CyberDuckRollTeacherVelocityAction",
    "CyberDuckRollTeacherVelocityActionCfg",
]

"""Stateful side-step teacher for CyberDuck.

A purely periodic action pattern marches in place: both feet share one clock, so
the swing and stance motions are symmetric and no net translation accumulates.
This teacher instead keeps per-leg foot-placement targets: at the start of each
swing it sets ``target = stance_foot_y + direction * step`` and servos the swing
foot toward it, while a PD term keeps the body upright. It is a *teacher* used
for behavior cloning and evaluation only; the deployed policy still consumes the
fixed 59-D observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

JOINT_SCALE = 0.5
DT = 0.02


@dataclass(frozen=True)
class SideStepTeacherParams:
    """Tunable shape of the two-beat side-step gait."""

    step: float = 0.04
    lift_p: float = 0.2
    lift_c: float = 0.4
    d_shift: float = 0.2
    d_swing: float = 0.4
    k_place: float = 1.5
    narrow: float = 0.2
    k_roll: float = 1.0
    k_rollrate: float = 0.2
    k_yaw: float = 0.5
    k_yawrate: float = 0.1
    direction: float = 1.0


class SideStepTeacher:
    """Two-beat gait: shift weight, swing one foot to its target, shift, repeat."""

    def __init__(self, params: SideStepTeacherParams, num_envs: int, dt: float = DT):
        self.params = params
        self.num_envs = num_envs
        self.dt = dt
        self._timer = np.zeros(num_envs)
        self._stage = np.zeros(num_envs, dtype=int)  # 0 shift, 1 right swing, 2 shift, 3 left swing
        self._target = np.zeros((num_envs, 2))

    @property
    def stage(self) -> np.ndarray:
        """Current gait stage per environment (0..3)."""
        return self._stage

    def reset(self, mask: np.ndarray) -> None:
        """Restart the gait for the rows that were reset by the environment."""
        self._timer[mask] = 0.0
        self._stage[mask] = 0
        self._target[mask] = 0.0

    def act(
        self,
        foot_y: np.ndarray,
        roll: np.ndarray,
        roll_rate: np.ndarray,
        yaw: np.ndarray,
        yaw_rate: np.ndarray,
    ) -> torch.Tensor:
        """Return the normalized 14-D teacher action for the current tick."""
        p = self.params
        durations = np.where(self._stage % 2 == 0, p.d_shift, p.d_swing)
        self._timer = self._timer + self.dt
        advance = self._timer >= durations
        self._stage = np.where(advance, (self._stage + 1) % 4, self._stage)
        self._timer = np.where(advance, 0.0, self._timer)

        enter_right = advance & (self._stage == 1)
        enter_left = advance & (self._stage == 3)
        self._target[enter_right, 1] = foot_y[enter_right, 0] + p.direction * p.step
        self._target[enter_left, 0] = foot_y[enter_left, 1] + p.direction * p.step

        swing_right = (self._stage == 1).astype(np.float64)
        swing_left = (self._stage == 3).astype(np.float64)

        correction = -p.k_roll * roll - p.k_rollrate * roll_rate
        yaw_correction = -p.k_yaw * yaw - p.k_yawrate * yaw_rate
        left_roll = -p.narrow + correction
        right_roll = p.narrow + correction
        left_roll += swing_left * np.clip(p.k_place * (self._target[:, 0] - foot_y[:, 0]), -0.3, 0.3)
        right_roll += swing_right * np.clip(p.k_place * (self._target[:, 1] - foot_y[:, 1]), -0.3, 0.3)
        left_roll = np.clip(left_roll, -0.384, 0.384)
        right_roll = np.clip(right_roll, -0.384, 0.384)

        action = np.zeros((self.num_envs, 14), dtype=np.float32)
        action[:, 0] = yaw_correction / JOINT_SCALE
        action[:, 1] = left_roll / JOINT_SCALE
        action[:, 2] = -p.lift_p * swing_left / JOINT_SCALE
        action[:, 3] = -p.lift_c * swing_left / JOINT_SCALE
        action[:, 8] = yaw_correction / JOINT_SCALE
        action[:, 9] = right_roll / JOINT_SCALE
        action[:, 10] = -p.lift_p * swing_right / JOINT_SCALE
        action[:, 11] = -p.lift_c * swing_right / JOINT_SCALE
        return torch.from_numpy(action)


__all__ = ["SideStepTeacher", "SideStepTeacherParams"]

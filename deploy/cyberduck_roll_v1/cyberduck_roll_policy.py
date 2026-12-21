"""Reference deployment runner for the CyberDuck V2 forward-roll model.

Self-contained: requires only numpy + onnxruntime. The ONNX graph reads the
59-D roll-task observation and returns the deterministic 14-D raw action.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

DEFAULT_JOINT_POSITION = {
    "l_hip_yaw_joint": 0.0, "l_hip_roll_joint": 0.0, "l_hip_pitch_joint": 1.134464, "l_calf_joint": -1.151917,
    "l_ankle_joint": 0.0, "neck_pitch_joint": -1.521229, "head_pitch_joint": 1.451416, "head_yaw_joint": 0.0,
    "head_roll_joint": 0.0, "r_hip_yaw_joint": 0.0, "r_hip_roll_joint": 0.0, "r_hip_pitch_joint": 1.134464,
    "r_calf_joint": -1.151917, "r_ankle_joint": 0.0,
}
ENTITY_JOINT_ORDER = [
    "l_hip_yaw_joint", "l_hip_roll_joint", "l_hip_pitch_joint", "l_calf_joint", "l_ankle_joint",
    "neck_pitch_joint", "head_pitch_joint", "head_yaw_joint", "head_roll_joint",
    "r_hip_yaw_joint", "r_hip_roll_joint", "r_hip_pitch_joint", "r_calf_joint", "r_ankle_joint",
]
OBS_JOINT_POS_ORDER = [
    "l_hip_yaw_joint", "l_hip_roll_joint", "l_hip_pitch_joint", "l_calf_joint",
    "neck_pitch_joint", "head_pitch_joint", "head_yaw_joint", "head_roll_joint",
    "r_hip_yaw_joint", "r_hip_roll_joint", "r_hip_pitch_joint", "r_calf_joint",
]
ACTION_JOINT_ORDER = [
    "l_hip_yaw_joint", "l_hip_roll_joint", "l_hip_pitch_joint", "l_calf_joint",
    "neck_pitch_joint", "head_pitch_joint", "head_yaw_joint", "head_roll_joint",
    "r_hip_yaw_joint", "r_hip_roll_joint", "r_hip_pitch_joint", "r_calf_joint",
]
CLOCK_PERIOD_S = 6.0
JOINT_POSITION_SCALE = 0.5
WHEEL_VELOCITY_SCALE = 20.0


class CyberDuckRollPolicy:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.session = ort.InferenceSession(str(model_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
        self.phase = 0.0
        self.last_action = np.zeros(14, dtype=np.float32)

    def reset(self, phase: float = 0.0) -> None:
        self.phase = float(phase) % 1.0
        self.last_action = np.zeros(14, dtype=np.float32)

    def _phase_command(self) -> np.ndarray:
        cmd = np.zeros(13, dtype=np.float32)
        step = int(np.floor(self.phase * (CLOCK_PERIOD_S / 0.02)))
        phase_idx = min(step // 8, 9)
        cmd[phase_idx] = 1.0
        cmd[10] = self.phase
        cmd[11] = 1.0
        cmd[12] = 0.0
        return cmd

    def _obs(self, ang_vel, gravity_body, joint_pos, joint_vel) -> np.ndarray:
        jp = np.array([joint_pos.get(n, DEFAULT_JOINT_POSITION[n]) - DEFAULT_JOINT_POSITION[n] for n in OBS_JOINT_POS_ORDER], dtype=np.float32)
        jv = np.array([joint_vel.get(n, 0.0) if isinstance(joint_vel, dict) else joint_vel[i] for i, n in enumerate(ENTITY_JOINT_ORDER)], dtype=np.float32)
        return np.concatenate([
            np.asarray(ang_vel, dtype=np.float32).reshape(3),
            np.asarray(gravity_body, dtype=np.float32).reshape(3),
            jp,
            jv,
            self.last_action,
            self._phase_command(),
        ]).astype(np.float32)

    def step(self, ang_vel, gravity_body, joint_pos, joint_vel, dt: float = 0.02) -> dict:
        obs = self._obs(ang_vel, gravity_body, joint_pos, joint_vel)[None, :]
        raw = self.session.run(None, {"obs": obs})[0][0].astype(np.float32)
        self.last_action = raw.copy()
        self.phase = (self.phase + dt / CLOCK_PERIOD_S) % 1.0
        targets = {
            name: float(DEFAULT_JOINT_POSITION[name] + JOINT_POSITION_SCALE * raw[i])
            for i, name in enumerate(ACTION_JOINT_ORDER)
        }
        return {
            "raw_action": raw,
            "joint_position_targets": targets,
            "wheel_velocity_targets": {
                "l_ankle_joint": float(WHEEL_VELOCITY_SCALE * raw[12]),
                "r_ankle_joint": float(WHEEL_VELOCITY_SCALE * raw[13]),
            },
        }


def _selftest(model_dir: Path) -> None:
    contract = json.loads((model_dir / "contract.json").read_text(encoding="utf-8"))
    assert contract["onnx"]["inputs"]["obs"] == [1, 59]
    policy = CyberDuckRollPolicy(model_dir)
    policy.reset()
    out = policy.step(
        ang_vel=np.zeros(3),
        gravity_body=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_pos=DEFAULT_JOINT_POSITION,
        joint_vel={n: 0.0 for n in ENTITY_JOINT_ORDER},
    )
    assert out["raw_action"].shape == (14,)
    assert np.isfinite(out["raw_action"]).all()
    assert set(out["wheel_velocity_targets"]) == {"l_ankle_joint", "r_ankle_joint"}
    print("selftest ok; raw action shape:", out["raw_action"].shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    _selftest(Path(args.model_dir))

"""Deployment runner for CyberDuck V2 phase-gated PPO forward-roll policy v3.

Self-contained: numpy + onnxruntime only. The ONNX contains the phase-gated
three-branch PPO mixture policy (early roll / main roll / recovery), each with
its own observation normalization, selected from the 13-D hat phase command. Observation contract:
  0:3   base_ang_vel (body frame)
  3:6   projected gravity (body frame, upright=[0,0,-1])
  6:18  joint_pos(12)-HOME
  18:32 joint_vel(14) (entity order including l/r ankle)
  32:46 last_action(14): previous raw action (runner maintains this)
  46:59 13-D hat phase command (u=clamp(step/120,0,1))
Call reset() at episode start and step() at 50 Hz.
"""
from __future__ import annotations
import argparse, json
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
ACTION_JOINT_ORDER = OBS_JOINT_POS_ORDER
CONTROL_DT_S = 0.02
ROLL_STEPS = 120
JOINT_POSITION_SCALE = 0.5
WHEEL_VELOCITY_SCALE = 20.0
_HAT_CENTERS = np.linspace(0.0, 1.0, 13, dtype=np.float32)
_HAT_SPACING = 1.0 / 12.0

class CyberDuckRollPolicy:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.session = ort.InferenceSession(str(model_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
        self.step_index = 0
        self.last_action = np.zeros(14, dtype=np.float32)
    def reset(self) -> None:
        self.step_index = 0
        self.last_action = np.zeros(14, dtype=np.float32)
    def _phase_command(self) -> np.ndarray:
        u = float(np.clip(self.step_index / float(ROLL_STEPS), 0.0, 1.0))
        return np.clip(1.0 - np.abs(u - _HAT_CENTERS) / _HAT_SPACING, 0.0, 1.0).astype(np.float32)
    def _obs(self, ang_vel, gravity_body, joint_pos, joint_vel) -> np.ndarray:
        jp = np.array([joint_pos.get(n, DEFAULT_JOINT_POSITION[n]) - DEFAULT_JOINT_POSITION[n] for n in OBS_JOINT_POS_ORDER], dtype=np.float32)
        if isinstance(joint_vel, dict):
            jv = np.array([joint_vel.get(n, 0.0) for n in ENTITY_JOINT_ORDER], dtype=np.float32)
        else:
            jv = np.asarray(joint_vel, dtype=np.float32).reshape(14).copy()
        return np.concatenate([
            np.asarray(ang_vel, dtype=np.float32).reshape(3),
            np.asarray(gravity_body, dtype=np.float32).reshape(3),
            jp, jv, self.last_action, self._phase_command(),
        ]).astype(np.float32)
    def step(self, ang_vel, gravity_body, joint_pos, joint_vel, dt: float = CONTROL_DT_S) -> dict:
        if abs(dt - CONTROL_DT_S) > 1e-6:
            raise ValueError(f"roll policy expects dt={CONTROL_DT_S}s (50 Hz), got {dt}")
        obs = self._obs(ang_vel, gravity_body, joint_pos, joint_vel)[None, :]
        raw = self.session.run(None, {"obs": obs})[0][0].astype(np.float32)
        raw = np.clip(raw, -10.0, 10.0)
        stage = "roll" if self.step_index < 82 else ("land" if self.step_index < 120 else "stand")
        self.last_action = raw.copy()
        self.step_index += 1
        targets = {name: float(DEFAULT_JOINT_POSITION[name] + JOINT_POSITION_SCALE * raw[i]) for i, name in enumerate(ACTION_JOINT_ORDER)}
        return {
            "raw_action": raw,
            "joint_position_targets": targets,
            "wheel_velocity_targets": {"l_ankle_joint": float(WHEEL_VELOCITY_SCALE * raw[12]), "r_ankle_joint": float(WHEEL_VELOCITY_SCALE * raw[13])},
            "stage": stage,
        }

def _selftest(model_dir: Path) -> None:
    contract = json.loads((model_dir / "contract.json").read_text(encoding="utf-8"))
    assert contract["onnx"]["inputs"]["obs"] == [1, 59]
    policy = CyberDuckRollPolicy(model_dir); policy.reset()
    g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    for step in range(130):
        out = policy.step(ang_vel=np.zeros(3), gravity_body=g, joint_pos=DEFAULT_JOINT_POSITION, joint_vel={n: 0.0 for n in ENTITY_JOINT_ORDER})
        assert out["raw_action"].shape == (14,)
        assert np.isfinite(out["raw_action"]).all()
        assert out["stage"] in ("roll", "land", "stand")
    print("selftest ok; final stage:", out["stage"], "raw action shape:", out["raw_action"].shape)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    _selftest(Path(ap.parse_args().model_dir))

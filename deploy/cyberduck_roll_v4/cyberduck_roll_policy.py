"""Reference deployment runner for the CyberDuck V2 forward-roll v4 model.

Self-contained: requires only numpy + onnxruntime. The ONNX graph reads the
59-D roll-task observation and returns the deterministic 14-D raw action.

The policy is a single 59 -> 14 ONNX produced by time-indexed composition of
three control stages inside the graph:
  * steps   0..139 : smooth sagittal-symmetric forward-roll action table
                     (re-optimized cosine keyframes, 4-step start ramp, 50 Hz)
  * steps 140..153 : linear action crossfade from the previous roll action to
                     the HOME-standing MLP output (smooth handoff)
  * steps >=154    : HOME-standing MLP (head_roll held at HOME, wheel action
                     clamped to +/-0.5 -> +/-10 rad/s)
The runner injects the control-step index (50 Hz) into obs[46]; the ONNX graph
zeros obs[46:59] before feeding the standing MLP. Call reset() at the start of
each episode and step() at 50 Hz.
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
CONTROL_DT_S = 0.02
JOINT_POSITION_SCALE = 0.5
WHEEL_VELOCITY_SCALE = 20.0
ROLL_STEPS = 140
BLEND_END_STEPS = 154


class CyberDuckRollPolicy:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.session = ort.InferenceSession(str(model_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
        self.step_index = 0
        self.last_action = np.zeros(14, dtype=np.float32)

    def reset(self) -> None:
        self.step_index = 0
        self.last_action = np.zeros(14, dtype=np.float32)

    def _time_command(self) -> np.ndarray:
        cmd = np.zeros(13, dtype=np.float32)
        cmd[0] = float(self.step_index)  # obs[46] = control step index since reset
        return cmd

    def _obs(self, ang_vel, gravity_body, joint_pos, joint_vel) -> np.ndarray:
        jp = np.array(
            [joint_pos.get(n, DEFAULT_JOINT_POSITION[n]) - DEFAULT_JOINT_POSITION[n] for n in OBS_JOINT_POS_ORDER],
            dtype=np.float32,
        )
        if isinstance(joint_vel, dict):
            jv = np.array([joint_vel.get(n, 0.0) for n in ENTITY_JOINT_ORDER], dtype=np.float32)
        else:
            jv = np.asarray(joint_vel, dtype=np.float32).reshape(14).copy()
        return np.concatenate([
            np.asarray(ang_vel, dtype=np.float32).reshape(3),
            np.asarray(gravity_body, dtype=np.float32).reshape(3),
            jp,
            jv,
            self.last_action,
            self._time_command(),
        ]).astype(np.float32)

    def step(self, ang_vel, gravity_body, joint_pos, joint_vel, dt: float = CONTROL_DT_S) -> dict:
        if abs(dt - CONTROL_DT_S) > 1e-6:
            raise ValueError(f"roll v4 expects dt={CONTROL_DT_S}s (50 Hz), got {dt}")
        obs = self._obs(ang_vel, gravity_body, joint_pos, joint_vel)[None, :]
        raw = self.session.run(None, {"obs": obs})[0][0].astype(np.float32)
        if self.step_index < ROLL_STEPS:
            stage = "roll"
        elif self.step_index < BLEND_END_STEPS:
            stage = "blend"
        else:
            stage = "stand"
        self.last_action = raw.copy()
        self.step_index += 1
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
            "stage": stage,
        }


def _selftest(model_dir: Path) -> None:
    contract = json.loads((model_dir / "contract.json").read_text(encoding="utf-8"))
    assert contract["onnx"]["inputs"]["obs"] == [1, 59]
    policy = CyberDuckRollPolicy(model_dir)
    policy.reset()
    gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    for step in range(205):
        out = policy.step(
            ang_vel=np.zeros(3),
            gravity_body=gravity,
            joint_pos=DEFAULT_JOINT_POSITION,
            joint_vel={n: 0.0 for n in ENTITY_JOINT_ORDER},
        )
        assert out["raw_action"].shape == (14,)
        assert np.isfinite(out["raw_action"]).all()
        if step < ROLL_STEPS:
            assert out["stage"] == "roll"
        elif step < BLEND_END_STEPS:
            assert out["stage"] == "blend"
        else:
            assert out["stage"] == "stand"
    assert set(out["wheel_velocity_targets"]) == {"l_ankle_joint", "r_ankle_joint"}
    print("selftest ok; final stage:", out["stage"], "raw action shape:", out["raw_action"].shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    _selftest(Path(args.model_dir))

# CyberDuck V2 forward-roll deployment package (v6, smoothed head-pivot roll)

v6 keeps the correct v5 head-top-pivot forward roll and smooths the stage
boundary actions:

| metric | v5 | v6 |
| --- | --- | --- |
| max action step jump (incl. start) | 8.84 | **2.88** |
| start action jump (0 -> first command) | 6.00 | **1.56** |
| action acceleration RMS | 0.720 | **0.266** |
| mean action step | 0.070 | **0.065** |
| peak joint velocity | 34.6 rad/s | 39.1 rad/s |

Correctness is preserved across 32 envs x 4 seeds (ONNX closed loop, nominal
MuJoCo, 295 steps): true head-pivot roll success=1.00; aligned theta=362°;
min align=0.90; inverted min up-z=-1.00; head-top contact 7 steps in the
35-140° window; forbidden torso contacts=0; root<0.11 m steps=0; support 0.92;
final h=0.219 m, upz=1.00, four wheels=1.00, pose MSE=0.0002.

## Files / usage
- `policy.onnx` + `policy.onnx.data`: deterministic `obs[1,59] -> actions[1,14]`.
- `cyberduck_roll_policy.py`: numpy+onnxruntime runner; `reset()` each episode; call at 50 Hz (runner writes step index to `obs[46]`).
- `roll_actions_120x14.npy` / `roll_actions_121x14.npy`: embedded table; steps 0..119 roll, >=120 zero action (HOME).
- `contract.json`: full contract, validation and v5->v6 audit.

Video: `videos/roll/cyberduck_roll_v6.mp4`.

## Remaining limitations
- Stage boundary transitions are smoothed but not fully continuous (max action step 2.88 near the initial tuck, ~2.15 around steps 9-10, ~1.74 at the 47-49 catch handoff); align dropped slightly 0.99->0.90 and peak joint velocity rose 34.6->39.1 rad/s.
- Nominal MuJoCo only; not real-hardware validated. Add joint/wheel safety clamps and calibrate timing-belt scale/latency.

## 预览视频

- [preview.mp4](preview.mp4)

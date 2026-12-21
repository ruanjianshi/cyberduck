# CyberDuck V2 forward-roll deployment package (v5, true head-top-pivot roll)

v5 replaces the rejected v4 (which flopped prone). It implements the correct
forward-roll contact sequence:

- chin/neck/head tuck brings the **flat head top onto the ground** while the
  body stays piked (root z ~0.17–0.20 m);
- during the head-pivot window (pitch 35°–140°) the **head top stays in
  contact** and there are **zero** base / neck / calf / hip torso contacts and
  **zero** steps with root z < 0.11 m;
- the body rolls continuously over the head top through full inversion
  (aligned trunk rotation 363°, min alignment 0.99, min body up-z -1.00);
- it lands directly into the four-wheel HOME stance (h=0.219 m, tilt≈0,
  four-wheel contact 1.00, pose MSE 0.0002, ground support 0.95).

## Files
- `policy.onnx` + `policy.onnx.data`: deterministic `obs[1,59] -> actions[1,14]` ONNX (opset 18, parity 0).
- `cyberduck_roll_policy.py`: numpy + onnxruntime runner and selftest.
- `contract.json`: I/O contract, schedule, validation metrics and limitations.
- `roll_actions_120x14.npy` / `roll_actions_121x14.npy`: embedded roll action table.

## Usage
```python
from cyberduck_roll_policy import CyberDuckRollPolicy
pol = CyberDuckRollPolicy(".")
pol.reset()                    # each roll episode
for tick in range(295):        # 50 Hz; roll 0..119, then zero action (HOME standing)
    out = pol.step(ang_vel, gravity_body, joint_pos, joint_vel)
```
Call at 50 Hz (`dt=0.02`) and `reset()` each episode; the runner writes the step index into `obs[46]`. Action mapping: 14-D order `[l_hip_yaw,l_hip_roll,l_hip_pitch,l_calf,neck_pitch,head_pitch,head_yaw,head_roll,r_hip_yaw,r_hip_roll,r_hip_pitch,r_calf,l_ankle,r_ankle]`; joint targets `HOME+0.5*action`; wheel velocity targets `20*action` rad/s.

## Validation (nominal MuJoCo, exported ONNX closed loop)
32 envs × 4 seeds (1,2,777,20261216), 295 steps, identical metrics across seeds: true head-pivot roll success=1.00, aligned theta=363°, min_align=0.99, inverted (min up-z=-1.00), head-top contact during pitch window=7 steps, forbidden torso contacts=0, low-root steps=0, support=0.95, final h=0.219 m, four wheels=1.00, pose MSE=0.0002.

Video: `videos/roll/cyberduck_roll_v5.mp4` (50 Hz, 5.9 s).

## Remaining limitations
- The 120-step roll table is built from several constant stages: max per-step action jump is 8.84 at stage boundaries; the motion is a correct head-pivot roll, but smoothing the stage transitions is the next iteration.
- Nominal MuJoCo only (DR/delay/obs noise disabled); not validated on real hardware—add joint/wheel safety clamps and calibrate timing-belt scale and latency before deployment.

## 预览视频

- [preview.mp4](preview.mp4)

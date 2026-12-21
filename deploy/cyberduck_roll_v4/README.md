> **REJECTED (2026-12-18):** v4 is NOT a correct forward roll. During steps ~14-32 the robot dives prone/flat onto the ground (root z 0.03-0.075 m, body up-z ~0, no head-top pivot), then hinges over later; it must not be deployed or treated as a head-pivot forward roll. Kept only as an audit artifact while the correct head-top-pivot roll is re-optimized.

# CyberDuck V2 forward-roll deployment package (v4, smoothness iteration)

v4 supersedes v3. It keeps the true over-the-head forward roll, inversion,
head-top contact and four-wheel HOME stand, and substantially improves motion
continuity after the v3 back-and-forth rocking audit:

| roll metric (0..139) | v3 | v4 |
| --- | --- | --- |
| total backward rotation | 259.7 deg | **26.5 deg** |
| backward-progress steps | 58 | **27** |
| worst backward step | -15.3 deg/tick | **-2.5 deg/tick** |
| worst forward step | 25.8 deg/tick | **11.5 deg/tick** |
| stall steps (<1.5 deg/tick) | 62 | **44** |
| ground-support fraction | 0.75 | **0.79** |
| peak joint velocity | 30.9 rad/s | **25.5 rad/s** |
| peak joint jerk | 21.0 rad/s/tick | **11.1 rad/s/tick** |
| action acceleration RMS | 0.123 | **0.085** |
| handoff max action jump | 0.45 | **0.22** |
| max vertical speed | 1.12 m/s | 1.56 m/s (remaining hop) |

The roll table is a re-optimized 20-keyframe cosine-interpolated sagittal
symmetric trajectory (8-step keys, 4-step start ramp) ending already upright;
140 steps (2.8 s) is followed by a 14-step linear crossfade to the HOME
standing MLP (`stand_model_1499`, head_roll forced 0, wheel action clamped
±0.5 = ±10 rad/s). The whole pipeline is a single 59 -> 14 ONNX; the runner
injects the 50 Hz step index into `obs[46]`.

## Files
- `policy.onnx` + `policy.onnx.data`: single deterministic 59->14 ONNX (opset 18, parity <=1e-6).
- `cyberduck_roll_policy.py`: numpy + onnxruntime runner and selftest.
- `contract.json`: full I/O contract, schedule, validation and v3->v4 audit.
- `roll_actions_140x14.npy`, `roll_keys_20x5.npy`: embedded roll table and keyframes.

## Usage
```python
from cyberduck_roll_policy import CyberDuckRollPolicy
pol = CyberDuckRollPolicy(".")
pol.reset()                    # each roll episode
for tick in range(295):        # 50 Hz, 5.9 s
    out = pol.step(ang_vel, gravity_body, joint_pos, joint_vel)
```
Action contract: 14-D order `[l_hip_yaw,l_hip_roll,l_hip_pitch,l_calf,neck_pitch,head_pitch,head_yaw,head_roll,r_hip_yaw,r_hip_roll,r_hip_pitch,r_calf,l_ankle,r_ankle]`; joint targets `HOME + 0.5*action`; wheel velocity targets `20*action` rad/s. Call at 50 Hz and reset each episode.

## Validation (nominal MuJoCo, exported ONNX closed loop)
32 envs x 4 reset seeds (1,2,777,20261216), 295 steps: all seeds success=1.00, roll360=1.00, inverted=1.00, head-top contact=1.00 (8 steps), theta=387 deg, min_align=1.00, stand=1.00, h=0.220 m, tilt=0.2 deg, wheels=1.00, pose MSE=0.001, planar speed=0.02 m/s, drift=0.04 m, falls=0.

Video: `videos/roll/cyberduck_roll_v4.mp4` (50 Hz, 5.9 s; local copy `logs/reference/cyberduck_roll_v4.mp4`).

## Remaining limitations
- Nominal MuJoCo only (DR/action delay/observation noise disabled).
- Roll phase is open-loop; a slow phase near ~90 deg and a small vertical hop component remain (v4 cuts backtracking and jerk ~2x, but is not a force-controlled continuous roll).
- Not validated on real hardware; add joint-target clamping, wheel safety limits and calibrate ankle/timing-belt scale and latency before deployment.

## 预览视频

- [preview.mp4](preview.mp4)

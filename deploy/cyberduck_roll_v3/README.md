# CyberDuck V2 forward-roll deployment package (v3, smooth iteration)

v3 supersedes v2 and keeps everything v2 got right (true over-the-head roll,
genuine inversion, head-top contact, four-wheel HOME recovery, heading
preserved), while fixing the three issues seen in the v2 video:

1. **卡壳 / 不丝滑**: v2 used a staircase 12-phase action table whose phase
   boundaries jumped by up to 9.29 action units in one 50 Hz tick. v3 replaces
   it with a C1 cosine-keyframed sagittal-symmetric trajectory (20 keyframes at
   8-step spacing, optimized by CEM with action-jerk/smoothness penalties plus
   a 4-step cosine start ramp). Max per-step action jump drops 9.29 -> 1.52,
   RMS action acceleration drops 12.0x.
2. **翻滚反复弹跳**: the smooth trajectory is optimized with explicit vertical
   velocity/second-derivative and bounce-event penalties. Roll vertical-velocity
   RMS drops 0.273 -> 0.188, root-height accel RMS drops 0.0049 -> 0.0035,
   ground bounce events drop 4 -> 2, max vertical speed change 1.21 -> 0.73 m/s.
3. **翻滚后坏姿态 + 僵硬矫正**: v2's landing MLP settled into a splayed crouch
   (pose MSE 0.125 at step 140/159) and the stand MLP then snapped it to HOME
   over ~7 ticks. v3's open-loop trajectory finishes the roll already in a
   four-wheel HOME stance (pose MSE 0.0015 at step 140) and hands off to the
   stand MLP through a 14-step linear action crossfade. Handoff max action jump
   drops 1.91 -> 0.45, max joint velocity 7.2 -> 3.0; there is no bad posture
   correction phase.

## Files

| file | purpose |
| --- | --- |
| `policy.onnx` + `policy.onnx.data` | single deterministic `obs[1,59] -> actions[1,14]` ONNX (opset 18) |
| `cyberduck_roll_policy.py` | self-contained numpy + onnxruntime reference runner |
| `contract.json` | full observation/action contract, schedule, validation and v2->v3 smoothness audit |
| `roll_actions_140x14.npy` | embedded roll action table (also copied to `models/roll/`) |

## Policy structure

1. **Roll trajectory** (`step 0..139`, 2.8 s at 50 Hz): smooth 14-D sagittal
   symmetric action table (hip_pitch/calf/neck/head/wheels). 4-step cosine start
   ramp so actuators do not jump from HOME to a big tuck command at t=0. Produces
   the true over-the-head forward roll and comes down already onto four rollers
   in a HOME-like stance.
2. **Handoff crossfade** (`step 140..153`, 0.28 s): linear blend from the
   previous action to the HOME-standing MLP output:
   `a = (1-alpha) * obs[32:46] + alpha * a_stand`, `alpha = (step-139)/14`.
3. **Stand / HOME MLP** (`step >=154`): `stand_model_1499`, with `head_roll`
   action forced to 0 and wheel actions clamped to ±0.5 (±10 rad/s). The
   crossfade means this branch takes over with no visible snap.

The whole pipeline is a single 59 -> 14 ONNX; the runner injects the 50 Hz
control-step index into `obs[46]`.

## Usage

```python
from cyberduck_roll_policy import CyberDuckRollPolicy
pol = CyberDuckRollPolicy(".")
pol.reset()                       # start of each roll episode (step -> 0)
for tick in range(295):           # 50 Hz, 5.9 s (roll 0-2.8s, blend 2.8-3.08s, stand 3.08s+)
    out = pol.step(ang_vel, gravity_body, joint_pos, joint_vel)
    # out["raw_action"], out["joint_position_targets"], out["wheel_velocity_targets"], out["stage"]
```

**Timing is part of the contract**: call at 50 Hz (`dt=0.02`) and call `reset()`
before each roll episode. `last_action` in the observation must be the
postprocessed action sent on the previous tick (the runner does this).

Action mapping (same shared CyberDuck contract as other tasks):

- 14-D action order: `[l_hip_yaw, l_hip_roll, l_hip_pitch, l_calf, neck_pitch,
  head_pitch, head_yaw, head_roll, r_hip_yaw, r_hip_roll, r_hip_pitch, r_calf,
  l_ankle, r_ankle]`.
- Leg/head position targets: `HOME + 0.5 * action` (rad).
- Wheel velocity targets: `20 * action` (rad/s).

## Validation (nominal MuJoCo, exported ONNX closed loop)

Protocol: `CyberDuckRollFlat`, upright HOME start, nominal env (DR/delay/noise
off), 295 steps × 32 envs × 4 reset seeds (`1,2,777,20261216`), step injected in
`obs[46]`.

| metric | v3 (all 4 seeds identical) |
| --- | --- |
| success (all criteria) | **1.00** |
| aligned roll ≥330° | **1.00**, `theta = 378°`, `min_align = 1.00` |
| genuine inversion | **1.00** |
| head-top contact | **1.00** (10 steps mean) |
| final standing (last 50 steps) | **1.00** |
| final height / tilt | **0.219 m / 0.0°** |
| four-wheel contact | **1.00** |
| joint pose MSE / planar speed / drift | **0.001 / 0.01 m/s / 0.26 m** |
| falls | **0** |

Video: `videos/roll/cyberduck_roll_v3.mp4` (50 Hz, 5.9 s; see local
`logs/reference/cyberduck_roll_v3.mp4` and frames).

## Safety and limitations

- Validated only in nominal MuJoCo; test with real 16–30 ms latency,
  timing-belt wheel scale, battery sag and floor friction before free motion.
- The roll trajectory is open-loop by design and commits the robot to a forward
  roll once triggered; keep emergency stop and clear space in front.
- Hardware: clamp joint position targets to URDF limits and add a wheel speed
  safety clamp; verify ankle/timing-belt scale.
- Assumes upright HOME start with arbitrary heading; use the standup package for
  recovery from fallen poses.

## 预览视频

- [preview.mp4](preview.mp4)

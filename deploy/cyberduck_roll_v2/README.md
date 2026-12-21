# CyberDuck V2 forward-roll deployment package (v2)

v2 supersedes the withdrawn `cyberduck_roll_v1` package (v1's roll360 metric was
inflated by an accumulator exploit; its trunk never actually inverted). v2
passes an independent, alignment-gated orientation audit: the trunk rolls over
the head through at least 330° (360° measured), goes genuinely inverted,
touches the head top, and recovers to a stationary four-wheel HOME stance with
the original heading preserved.

## Files

| file | purpose |
| --- | --- |
| `policy.onnx` + `policy.onnx.data` | single deterministic `obs[1,59] -> actions[1,14]` ONNX (opset 18) |
| `cyberduck_roll_policy.py` | self-contained numpy + onnxruntime reference runner |
| `contract.json` | full observation/action contract, schedule, and validation metrics |

## Policy structure

The ONNX is a time-indexed composition of three stages, so the external
interface stays the single 59 -> 14 policy:

1. **Roll prefix** (`step 0..95`): a fixed sagittal-symmetric 12-phase action
   table (`roll_prefix_table_12x14.npy`, each phase held 8 steps = 0.16 s at
   50 Hz). This is the verified true forward roll: hips pitch/calf tuck,
   neck/head tuck, both wheels drive together. It produces the genuine
   head-over roll (aligned trunk rotation > 360°, inverted, head-top contact).
2. **Landing MLP** (`step 96..159`): a PPO policy trained from 184 real roll
   hand-off snapshots to bring the robot down from a wheelie onto all four
   rollers and brake to rest while keeping sagittal alignment.
3. **Stand / HOME MLP** (`step >= 160`): the proven `stand_model_1499` policy
   settles the four-wheel HOME stance; the ONNX sets `head_roll` action to 0
   and clamps the wheel action to ±0.5 (±10 rad/s), matching validation.

## Usage

```python
from cyberduck_roll_policy import CyberDuckRollPolicy
pol = CyberDuckRollPolicy(".")   # directory containing policy.onnx + .data
pol.reset()                      # start of each roll episode (step index -> 0)
for tick in range(295):          # 50 Hz, 5.9 s (roll 0-1.92 s, landing 1.92-3.2 s, stand 3.2 s+)
    ang_vel = ...                # 3-D gyro, body frame
    gravity_body = ...           # 3-D projected gravity, upright = [0, 0, -1]
    joint_pos = {...}            # 14 raw joint positions (dict; ankles ignored here)
    joint_vel = {...}            # 14 raw joint velocities (dict) or array in entity order
    out = pol.step(ang_vel, gravity_body, joint_pos, joint_vel)
    # out["raw_action"]         14-D raw action
    # out["joint_position_targets"]  HOME + 0.5 * action for the 12 leg/head joints
    # out["wheel_velocity_targets"]  l/r ankle wheel targets = 20 * action rad/s
    # out["stage"]               "roll_prefix" | "landing" | "stand"
```

**Timing is part of the contract**: call `step()` at 50 Hz (`dt = 0.02 s`) and
call `reset()` immediately before the roll episode. The runner writes the
control-step index into `obs[46]`; the ONNX internally zeros the command block
`obs[46:59]` before feeding the landing/stand MLPs. `last_action` inside the
59-D observation must be the postprocessed action actually sent to the
actuators on the previous tick (the runner already does this).

Action mapping (same shared CyberDuck contract as other tasks):

- 14-D action order: `[l_hip_yaw, l_hip_roll, l_hip_pitch, l_calf, neck_pitch,
  head_pitch, head_yaw, head_roll, r_hip_yaw, r_hip_roll, r_hip_pitch, r_calf,
  l_ankle, r_ankle]`.
- Leg/head position targets: `HOME + 0.5 * action` (rad).
- Wheel velocity targets: `20 * action` (rad/s).

## Validation (nominal MuJoCo task env, exported ONNX closed loop)

Protocol: `CyberDuckRollFlat` task env, upright HOME start, standard nominal
environment (domain randomization, action delay and observation noise disabled),
295 control steps × 32 envs × 4 reset seeds (`1, 2, 777, 20261216`), injecting
the control-step index into `obs[46]` each tick.

| metric | value (all 4 seeds identical) |
| --- | --- |
| success (all criteria) | **1.00** |
| true aligned roll ≥ 330° | **1.00** (360.0°) |
| genuinely inverted (`min body_up_z < -0.7`) | **1.00** |
| head-top contact | **1.00** (mean 9 steps) |
| min sagittal alignment | **0.98** |
| final standing (last 50 steps) | **1.00** |
| final height / tilt | **0.219 m / 0.3°** |
| final four-wheel contact fraction | **1.00** |
| final joint pose MSE vs HOME | **0.001** |
| final planar speed / drift | **0.03 m/s / 0.53 m** |
| falls | **0** |

Video: `videos/roll/cyberduck_roll_v2.mp4` (50 Hz, 5.9 s). Frames: see the
local `logs/reference/cyberduck_roll_v2_frames/` if you need stills.

## Safety and limitations

- Validated only in nominal MuJoCo; test with your real 16–30 ms latency,
  timing-belt wheel scale, battery sag and floor friction before free motion.
- The roll prefix is open-loop by design; once triggered the robot commits to
  the forward roll. Keep an emergency stop and clear space in front.
- Hardware: add joint position/velocity limits and a wheel velocity safety
  clamp; the stand stage output is already limited to ±10 rad/s wheel command,
  but verify that against your motor driver limits.
- The policy assumes the robot starts upright in the HOME pose with heading
  arbitrary (the roll is sagittal and yaw-invariant); do not start from a
  fallen or arbitrary pose (use the standup package for that).

## 预览视频

- [preview.mp4](preview.mp4)

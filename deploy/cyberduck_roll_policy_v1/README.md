# CyberDuck V2 trained forward-roll policy v1

This package replaces the v6 open-loop 120-step action table with a **trained
closed-loop neural policy** (`obs[1,59] -> action[1,14]` at 50 Hz):

- **Learned linear state-feedback branch** `W (14x32)` over
  `[base_ang_vel, projected_gravity, joint_pos_rel, joint_vel]` — every control
  step reacts to the measured robot state.
- **Fourier-positioned time MLP branch** (`K=48`, 97->512->256->128->14 ELU)
  conditioned on the 13-D hat phase command (`u=step/120`, clamped), providing
  the head-pivot roll schedule.
- Trained by supervised closed-loop behavior distillation from a stabilizing
  high-gain joint-PD state-feedback teacher around the v6 reference trajectory
  (linear gains fit by least squares from 60k synthetic state perturbations;
  time branch fit by gradient descent). No action-table lookup is present in
  the deployed ONNX.

## Validation (nominal MuJoCo, 16 envs x 3 seeds, random spawn yaw, 295 steps)
| metric | value |
| --- | --- |
| true head-pivot roll success | **1.00** |
| aligned theta max | **360°** |
| min sagittal align | 0.90 |
| min body up-z (full inversion) | -1.00 |
| head-top contact steps (35-140°) | 7 |
| forbidden torso contacts (20-130°) | 0 |
| root < 0.11 m steps (20-130°) | 0 |
| support fraction (0-120) | 0.92 |
| final height / up-z | 0.220 m / 1.00 |
| final four-wheel contact | 1.00 |
| final pose MSE | 0.0008 |
| max joint velocity | 39.1 rad/s |
| max action step jump | 2.88 |

256-env closed-loop check: nominal success 1.00; injected action noise 0.001
action RMS -> 0.98, 0.005 -> 0.57. Domain randomization / latency / hardware
are **not** validated yet.

## Files / usage
- `policy.onnx` + `policy.onnx.data`: complete trained deterministic policy.
- `cyberduck_roll_policy.py`: numpy+onnxruntime runner; writes zero
  `last_action`, computes the hat phase command from step index, returns joint
  targets (`HOME + 0.5*action`) and wheel velocity targets (`20*action` rad/s).
  `reset()` each episode; call `step()` at 50 Hz.
- `roll_policy_model.py`: `RollTrainedPolicy` module definition (for loading `policy_state.pt`).
- `policy_state.pt`: trained weights (`RollTrainedPolicy` state dict, K=48).
- `contract.json`: full I/O contract, training provenance, validation, limits.

Video: `logs/reference/cyberduck_roll_policy_v1.mp4`.

## 预览视频

- [preview.mp4](preview.mp4)

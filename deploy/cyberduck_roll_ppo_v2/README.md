# CyberDuck V2 PPO-trained forward-roll policy v2 (landing continuation)

This package contains the **PPO-trained** forward-roll model from a 20,000-iteration from-scratch PPO run plus landing-continuation PPO fine-tuning (`2026-12-19_12-50-20_mujoco/model_7600.pt`). The actor is a randomly-initialized MLP (59->512->256->128->14
ELU) updated only by PPO; no BC/distillation checkpoint was used.

Training used sim2real domain randomization (PD gains, roller friction, mass/CoM,
gravity, encoder bias, joint friction/damping, spawn tilt/velocity/joint noise,
0-2 substep action delay, 3 deg IMU misalignment, observation noise) plus
reference-motion reward shaping (action reference MSE, progress-gated state
tracking, head-pivot constraints, HOME pose/settle/wheel-contact rewards).

## Best checkpoint: `model_7600.pt` (stage10/22 continuation)
Nominal MuJoCo, 16 envs x seeds 1/2/3, random spawn yaw, 295 steps:

| metric | v1 model_7250 | v2 model_7600 |
| --- | --- | --- |
| strict head-pivot roll ok | 1.00 | **1.00** |
| aligned theta max | 335° | **380°** |
| min sagittal align | 0.98 | 0.92 |
| min body up-z | -1.00 | -1.00 |
| head-top contact steps (35-140°) | 10 | 8.7 |
| forbidden torso contacts | 0 | 0 |
| support fraction | 0.96 | 0.92 |
| final height m | 0.111 | **0.185** |
| final up-z | 0.33 | **0.94** |
| final four-wheel contact | 0.50 | **0.78** |
| final pose MSE | 0.046 | 0.063 |

**Still not four-wheel HOME** (target h≈0.220, up-z=1, wheels=1). Further PPO attempts plateaued in two-wheel/head-support local optima.

## Files
- `policy.onnx` + `policy.onnx.data`: ONNX export with observation normalization.
- `policy_ppo.pt`: original PPO checkpoint (`actor_state_dict`).
- `cyberduck_roll_policy.py`: numpy+onnxruntime runner (supports last_action and hat phase).
- `train_run_config.json`: training config snapshot.
- `contract.json`: I/O contract, training details and validation.

## 预览视频

- [preview.mp4](preview.mp4)

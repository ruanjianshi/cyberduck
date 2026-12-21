# CyberDuck V2 PPO-trained forward-roll policy v1

This package contains the **PPO-trained** forward-roll model from a 20,000-iteration
from-scratch RL run (`2026-12-19_01-58-45_mujoco`, 512 envs x 24 steps, 245.76M
environment steps). The actor is a randomly-initialized MLP (59->512->256->128->14
ELU) updated only by PPO; no BC/distillation checkpoint was used.

Training used sim2real domain randomization (PD gains, roller friction, mass/CoM,
gravity, encoder bias, joint friction/damping, spawn tilt/velocity/joint noise,
0-2 substep action delay, 3 deg IMU misalignment, observation noise) plus
reference-motion reward shaping (action reference MSE, progress-gated state
tracking, head-pivot constraints, HOME pose/settle/wheel-contact rewards).

## Best checkpoint: `model_7250.pt` (of 20,000 iters)
Nominal MuJoCo, 16 envs x seeds 1/2/3, random spawn yaw, 295 steps:

| metric | value |
| --- | --- |
| strict head-pivot roll ok | **1.00** |
| aligned theta max | 335° |
| min sagittal align | 0.98 |
| min body up-z | -1.00 |
| head-top contact steps (35-140°) | 10 |
| forbidden torso contacts (20-130°) | 0 |
| root < 0.11 m steps (20-130°) | 0 |
| ground support fraction | 0.96 |
| final height / up-z | 0.112 m / 0.33 |
| final four-wheel contact | 0.50 |
| final pose MSE | 0.0456 |
| max joint velocity | 39.1 rad/s |
| max action step jump | 1.22 |

**Known limitation:** the roll itself passes, but final landing/standing is
incomplete (not four-wheel HOME). Later PPO iterations (8k-20k) collapsed to a
stationary head-down local optimum; a short reward-adjusted continuation degraded
and was stopped. Best PPO checkpoint is `model_7250.pt`.

## Files
- `policy.onnx` + `policy.onnx.data`: ONNX export with observation normalization.
- `policy_ppo.pt`: original PPO checkpoint (`actor_state_dict`).
- `cyberduck_roll_policy.py`: numpy+onnxruntime runner (supports last_action and hat phase).
- `train_run_config.json`: full training config snapshot.
- `contract.json`: I/O contract, DR/reward details and validation.

Video: `logs/reference/cyberduck_roll_ppo_v1.mp4`.

## 预览视频

- [preview.mp4](preview.mp4)

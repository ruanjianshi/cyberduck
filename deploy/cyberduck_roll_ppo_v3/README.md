# CyberDuck V2 forward-roll PPO policy v3 (phase-gated PPO expert mixture)

This package delivers the v3 forward-roll policy that **completes the strict
head-pivot forward roll and settles to the four-wheel HOME drive pose**. It is a
closed-loop, phase-gated mixture of three **PPO-derived** branches (no
supervised distillation and no open-loop action table):

| phase (hat step) | branch | weights |
| --- | --- | --- |
| step < 32 | early roll (alignment-stabilizing) | model soup `0.3 * PPO v1 (model_7250) + 0.7 * PPO v2 (model_7600)` |
| 32 <= step < 82 | main roll and landing transition | PPO v2 `model_7600` |
| step >= 82 (including phase saturation after step 120) | recovery / HOME drive stance | PPO recovery branch `2026-12-19_15-55-19_mujoco/model_100.pt`, trained with PPO action-minimization continuation on soup+v2 post-roll snapshots |

The gate is evaluated inside `policy.onnx` from the 13-D hat phase command in
the 59-D observation (`step_est = sum(obs[46:59] * linspace(0,1,13)) * 120`).
Input/output contract is unchanged: `obs[1,59] -> action[1,14]`.

## Nominal MuJoCo results (16 envs x seeds 1/2/3, 295 steps)

| metric | v1 model_7250 | v2 model_7600 | **v3 hybrid** |
| --- | --- | --- | --- |
| strict head-pivot roll ok | 1.00 | 1.00 | **1.00** |
| aligned theta max | 335° | 380° | **~381°** |
| min sagittal align | 0.98 | 0.92 | **0.96** |
| max lateral yaw drift | ~8° | ~19–20° | **~14–15°** |
| min body up-z | -1.00 | -1.00 | **-1.00** |
| head-top contact steps (35-140°) | 10.0 | 8.7 | **8.9** |
| forbidden torso contacts (20-130°) | 0.0 | 0.0 | **0.0** |
| final height m | 0.111 | 0.185 | **0.217** |
| final up-z | 0.33 | 0.94 | **1.00** |
| final four-wheel contact | 0.50 | 0.78 | **1.00** |
| final pose MSE | 0.046 | 0.063 | **0.0002** |

Compared with v2, the roll is straighter (min align 0.92→0.96, peak lateral yaw
drift 19–20°→14–15°), completes a full turn, and the final state is the
four-wheel HOME drive stance (target h≈0.2196 m, up_z=1, all four rollers in
contact, joint pose at HOME).

## Files
- `policy.onnx` + `policy.onnx.data`: exports the complete gated policy
  (observation normalization included; ONNX parity max abs diff 1.1e-5).
- `policy_ppo.pt`: torch bundle with the three branch actor state dicts and gate thresholds.
- `policy_early_soup_ppo.pt`, `policy_main_roll_ppo.pt`, `policy_recovery_ppo.pt`: component PPO-derived checkpoints.
- `cyberduck_roll_policy.py`: numpy + onnxruntime runner (same 59-D obs contract).
- `train_run_config.json`, `train_run_config_recovery.json`: training config snapshots.
- `contract.json`: I/O contract, provenance, validation details and limitations.

## Limitations (transparent)
- This is a **phase-gated mixture of PPO branches**, not a single monolithic
  end-to-end MLP PPO checkpoint. Joint end-to-end PPO fine-tuning of a single
  MLP struggled because the forward-roll trajectory is highly sensitive to small
  action changes while the post-roll folded equilibrium is a strong local
  optimum. Each branch is PPO-trained/PPO-derived; no supervised distillation or
  open-loop action table was used.
- Validation is nominal MuJoCo only; hardware deployment is not yet validated.
- The runner clips raw outputs to [-10, 10] while roll actions can reach ~8.5;
  evaluation metrics above were computed with the unclipped policy.

## 预览视频

- [preview.mp4](preview.mp4)

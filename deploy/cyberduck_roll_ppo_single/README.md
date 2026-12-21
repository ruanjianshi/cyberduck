# CyberDuck 前滚单 MLP PPO 策略（cyberduck_roll_ppo_single）

## 模型
- **单一标准 4 层 MLP**：输入 `59` → 隐层 `1024 → 512 → 256`（ELU）→ 输出 `14`
- 无相位分支门控、无开环动作表、无监督蒸馏
- `policy.onnx`：ONNX opset 18，`obs[1,59] → action[1,14]`，内部包含 observation normalizer（std + 0.01 eps）
- `policy_ppo.pt`：对应 PPO checkpoint 的 actor state bundle

## 训练策略
在已训练好的 PPO v2 单 MLP (`model_7600`) 基础上扩宽为 `[1024,512,256]`，并采用 **residual-block PPO 微调**：
- 冻结原 PPO v2 子网络（旧隐层块和旧输出块参数逐元素保持不变），初始前向输出与 v2 完全一致
- 仅训练新增的 residual blocks（约 360k 参数）
- PPO reward：
  - `CyberDuckRollHybridTeacherAnchorReward` 权重 200（按 hat phase 选择冻结的 PPO 三分支教师，返回 `-RMS(action - teacher)`）
  - `roulade_post_completion_action` 权重 -100（completion 后 RMS action penalty）
- handoff 快照：`soupv2_snapshots_fixed.npz`，`handoff_prob=0.5`
- PPO：`lr=1e-4 fixed`, `gamma=0`, `lam=0`, `value_loss_coef=1`, `epochs=10`, `minibatches=8`, 动作 std 固定 `0.06`

## 当前交付 checkpoint
- 来源：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_18-16-49_mujoco/model_9999.pt`
- 说明：单 MLP 长训已完整跑完 10,000 iterations（共 8h06m），此包为最终选用的 `model_9999.pt`；`model_300` 起进入稳定区，最终 checkpoint 通过全部指标。

## 验证指标（model_9999，最终）
### Nominal 严格前滚（16 envs，seeds 1/2/3）
- `ok = 1.00`
- `maxth = 383°`
- `align = 0.95`
- `minup = -1.00`，`htopSteps = 9.0`，`forb = 0.0`，`low = 0.0`
- final：`h = 0.217 m`, `upz = 1.00`, `wheels = 1.00`, `pose MSE = 0.0002`

### 矢状面指标（seed1）
- `max_lat_tilt = 7.5°`
- `max_yaw_err = 16.2°`
- `max_lat_disp = 0.042 m`
- `max_fwd_disp = 0.441 m`

### Post-roll 恢复（soupv2 handoff snapshots, 64 envs）
- `home_success = 0.98`
- `h = 0.216 m`, `upz = 0.99`, `wheels = 0.99`, `pose MSE = 0.0002`, `head_contact = 0.02`, `|a| = 0.005`

### ONNX
- parity vs torch：`max_abs_diff = 7.6e-6`
- closed-loop nominal ONNX（seed1）：`ok=1.00, maxth=382°, align=0.95, final h=0.217, upz=1.00, wheels=1.00, pe=0.0002`

## 使用
- runner：`cyberduck_roll_policy.py`（numpy + onnxruntime）
- `raw_action` 裁剪范围：`±10`
- 控制频率：50 Hz（`dt=0.02s`）
- selftest：
```bash
uv run python deploy/cyberduck_roll_ppo_single/cyberduck_roll_policy.py --model-dir deploy/cyberduck_roll_ppo_single
```

## 预览视频

- [preview.mp4](preview.mp4)

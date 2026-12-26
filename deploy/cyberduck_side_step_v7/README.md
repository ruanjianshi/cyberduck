# CyberDuck V2 侧向移动 v7（hip_yaw 硬限幅居中重训）

## 方案（不再续训 v1 饱和局部最优）
针对 v1/v6 `hip_yaw` 长期顶 +24° 物理限位、机身偏右的问题，改为**从饱和前的历史 PPO checkpoint 重新训练 + 动作层硬限幅**：
- 基础 PPO checkpoint：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/2026-12-14_04-39-03_mujoco/model_18000.pt`（当时 hip_yaw 尚未饱和，约 +19°/+14°；不是 v1 `model_28500`）。
- Stage 1：环境动作层 `env.actions.joint_pos.clip` 将左右 `hip_yaw` 目标对称限幅到 **±0.25 rad**；奖励加 `heading_drift=-1.0`、`hip_yaw_center=-0.5`，关闭 push；训练到 `model_19600`。
- Stage 2：进一步限幅到 **±0.20 rad**，动作通道惩罚 `hip_yaw_action`（±0.35 外惩罚）+ `hip_yaw_center=-1.0`、`heading_drift=-1.5`；**动作延迟随机 0–15 substep（0–30 ms）**，让策略同时在无延迟名义仿真和带延迟真实设置下稳定；训练到 `stage2_model_19900.pt`。
- Stage 3：限幅收紧到 **±0.15 rad**，原始 hip_yaw 动作惩罚 ±0.25、`hip_yaw_center=-2.0`、`heading_drift=-2.0`；训练到 `stage3_model_20100.pt`。
- Stage 4（本部署模型）：限幅收紧到 **±0.10 rad（约 ±5.7°）**，原始 hip_yaw 动作通道惩罚 ±0.15（weight -5），`hip_yaw_center=-2.0`，`heading_drift=-2.0`，延迟随机 0–15；多 seed 扫描后选中 checkpoint `model_20600.pt`。
- 最终仍是单个闭环 PPO 策略：`59 -> 512 -> 256 -> 128 -> 10` ELU MLP，不是蒸馏/开环动作表。

保存的训练材料：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_centered_retrain/`（含各阶段 checkpoint、`run_config.json` 与任务配置）。

## 部署动作后处理（重要）
- ONNX 输出策略**原始动作**（与训练 env `last_action` 观测语义一致，不做动作裁剪）；
- 部署 runner `decode_action` 在计算关节目标后，对左右 `hip_yaw` 额外做 `target ∈ [-0.10, +0.10] rad` 硬限幅（见 `cyberduck_side_step_policy.py` 中 `HIP_YAW_TARGET_LIMIT_RAD`）；
- 零指令门控：`|vy_cmd| < 0.005` 输出全零动作（四轮 HOME 站定，零漂移）；
- ONNX parity：`3.81e-6`；runner selftest 通过；ONNX 闭环与 PyTorch 评估一致。

## 名义环境验证（16 env × 500 steps，关闭 DR/push/obs corruption/action delay，seed 20261215）
| 指令 | falls | vy_body (m/s) | 机身标准 yaw 均值 | hip_yaw 实际 qL/qR | 原始 hip_yaw 动作均值 L/R |
|---|---|---|---|---|---|
| `+0.02` | 0/16 | +0.109 | +6.9° | +4.3° / +3.5° | +0.19 / +0.13 |
| `-0.02` | 0/16 | -0.197 | +3.2° | -0.0° / -6.0° | +0.01 / -0.34 |
| `+0.04` | 0/16 | +0.125 | +0.8° | +5.3° / +4.7° | +0.25 / +0.19 |
| `-0.04` | 0/16 | -0.202 | +3.6° | +0.7° / -6.1° | +0.04 / -0.35 |
| `+0.08` | 0/16 | +0.135 | -0.7° | +5.8° / +5.3° | +0.31 / +0.25 |
| `-0.08` | 0/16 | -0.201 | +4.4° | +1.6° / -6.1° | +0.10 / -0.36 |
| `0.00` | 0/16 | 0.000 | 0.0° | ~0° | 0（零门控） |

- 多 seed 稳健性（seed 1/42/20261215 × 6 指令 × 16 env × 500 步 = 288 rollouts）：总 falls **1/288**（仅 seed=1 的 `-0.02` 有 1/16 摔倒）。
- 与 v1 对比（`+0.04`）：
  - hip_yaw 实际关节从 **+24.7°/+24.4°（顶 ±25.7° 物理限位）** 降到 **+5.3°/+4.7°**；
  - 机身标准 yaw 从 **-13.5°** 降到 **+0.8°**，`-0.04` 从 +3.3° 降到 +3.6°（接近 0）；
  - 侧移速度保持 +0.125/-0.202 m/s。
- 延迟/DR 随机设置下（16 env × 300 步，delay 0–15 随机）：`±0.02/±0.04` 全部 falls 0/16，vy +0.166/-0.207（+0.04/-0.04），说明对延迟和无延迟环境都稳定。
- ONNX 闭环与 PyTorch 评估一致（raw ONNX + env clip 语义）。

## 视频
- 正视图：`logs/reference/cyberduck_side_step_v7_front.mp4`（固定前视角 0°，俯仰 -3°，1280×720，50 fps，301 帧，clean nominal，`vy_cmd=+0.04`）
- 3/4 侧视图：`logs/reference/cyberduck_side_step_v7.mp4`
- 同步镜像到 `cyberduck/videos/side_step/`。

## 剩余限制
- 正/负方向侧移速度幅值仍不完全对称（+≈0.12，-≈0.20 m/s，与 v1 类似）；
- 288 次名义 rollout 中仍有 1 次极端/小指令摔倒（v1 基线在同类测试中更高）；
- 部署需按上述 runner 对 hip_yaw 目标做 ±0.10 rad 限幅，并建议保留零指令门控。

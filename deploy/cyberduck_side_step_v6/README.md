# CyberDuck V2 侧向移动 v6（残差块 PPO 微调 hip_yaw/航向偏置）

> 问题记录与后续彻底修复验收标准见 `docs/cyberduck/cyberduck_side_step_hip_yaw_issue_zh.md`。

## 来源
- 基础策略：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/2026-12-14_08-18-29_mujoco/model_28500.pt`（v1，PPO，59→512→256→128→10）。
- 微调方式： widen actor 为 **59→1024→512→256→10** 单 MLP；原 512/256/128 子网络逐元素冻结，新增残差分支（随机新连接，输出新列初始化为 0，初始动作与 v1 完全一致）由 PPO 微调。最终仍为单个闭环 MLP 策略（非蒸馏、非开环动作表）。
- 保存的可复查 checkpoint：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_hipyaw_res_ft/model_360.pt`（2026-12-20_18-22-55_mujoco 微调 run 的 model_360，名义 16 env 扫描筛选）。
- 训练配置与 warmstart 构建脚本：同目录 `task_config.yaml` + `build_warmstart.py`；完整配置快照 `run_config.json`。
- 微调奖励（在 v1 原奖励上叠加）：
  - `hip_yaw_action`：对原始 hip_yaw 动作通道 `[0, 4]` 超出 `[-0.5, 0.5]` 部分做平方惩罚，weight -1.5（避免关节在 ctrlrange 限位内零梯度）；
  - `hip_yaw_center`：左右 `hip_yaw` 实际关节偏差平方惩罚，weight -0.5；
  - `heading_drift`：由 -0.5 加强到 -1.0。
- 零指令门控：`|vy_cmd| < 0.005` 输出全零动作（四轮 HOME 站定，零漂移）。

## 名义环境验证（16 env × 500 steps，关闭 DR/push/观测噪声/动作延迟）
| 指令 | v1 vy / yaw | v6 vy / yaw | v1 hip_yaw qL/qR | v6 hip_yaw qL/qR | falls |
|---|---|---|---|---|---|
| `+0.04` | +0.121 m/s / **-13.5°** | +0.118 m/s / **-0.3°** | +24.7° / +24.4° | +24.6° / +22.8° | v1 0/16，v6 0/16 |
| `-0.04` | -0.207 m/s / +3.3° | -0.211 m/s / +2.4° | +12.2° / -7.7° | +10.4° / -7.3° | v1 0/16，v6 0/16 |
| `0.00` | 漂移非零 | 全零动作，0 漂移 | — | — | 0/16 |

- ONNX vs Torch parity：`3.81e-6`；`cyberduck_side_step_policy.py` runner selftest 通过。
- 步态统计（`+0.04`，300 步）：左/右腾空 0.280/0.643，双脚同时着地 0.083，右足最大 z≈0.097 m，无拖行；与 v1 步态（0.290/0.660，0.053）基本一致。
- 视频：
  - 正视图：`logs/reference/cyberduck_side_step_v6_front.mp4`
  - 3/4 侧视图：`logs/reference/cyberduck_side_step_v6.mp4`

## 结果与剩余限制
- 机身航向偏置（用户视频中看到的“偏右”）在 `±0.04` 下从 v1 的 **-13.5°/+3.3°** 修正为 **-0.3°/+2.4°**，侧移速度与稳定性保持。
- `hip_yaw` 关节并未完全居中：左腿仍接近正限位（~24.6°），右腿略降到 ~22.8°；`+/-0.02`、`+/-0.08` 仍存在与 v1 类似的小/大指令偶发摔倒（1–4/16）。
- 多轮 PPO 实验表明：直接把 hip_yaw 拉离限位会破坏原步态（残差/惩罚过强时 `+0.04` falls 2–5/16）；本 v6 是在保持 v1 步态稳定前提下的折中微调。彻底把左右 hip_yaw 都居中需要更长时间从站姿 warmstart 重训居中对称步态。

## 预览视频

- [preview.mp4](preview.mp4)（3/4 侧视）
- [preview_front.mp4](preview_front.mp4)（正视）

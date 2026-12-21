# 问题记录：CyberDuck 侧向移动 hip_yaw 偏置（2026-12-20）

状态：**部分缓解（v6 修正机身航向，hip_yaw 未完全居中）**  
相关任务：`CyberDuckSideStepFlat`  
基线模型：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/2026-12-14_08-18-29_mujoco/model_28500.pt`（PPO，v1）  
当前交付：`deploy/cyberduck_side_step_v6/`（`model_360.pt` 导出）

## 1. 现象
- 名义环境（16 env × 500 步，关闭 DR/push/观测噪声/动作延迟，seed 20261215），`vy_cmd=+0.04`：
  - 原始动作 `l_hip_yaw ≈ +1.17`、`r_hip_yaw ≈ +0.96`；
  - 动作解码 `q_target = HOME + 0.5·a`，而关节范围为 ±0.436 rad，动作超过 0.872 后关节顶到正限位；
  - 实际关节 `qL/qR ≈ +24.7°/+24.4°`（接近 +25° 正限位，长期饱和）；
  - 机身标准 yaw 均值约 **−13.5°**（向左移时朝右偏），正视图可见机身朝向偏右。
- `vy_cmd=-0.04`：实际 `qL/qR ≈ +12.2°/−7.7°`，机身 yaw 约 **+3.3°**；正/负方向步态明显不对称。
- 零指令：v1 非零输出会导致停机漂移（后续 v4 用零指令门控解决）。

## 2. 已确认的机制/约束
- 对 `hip_yaw` 实际关节加惩罚在饱和区内**梯度为零**：目标超出 ctrlrange 时关节停在限位不动，必须直接作用在原始动作通道上。
- 弱动作惩罚（weight −0.5~−1.5，upper/lower ±0.5）训练 100–700 iter 后动作只能从 ~1.17/0.96 降到 ~0.99/0.95，仍高于 0.872 饱和阈值；PPO 在“降 hip_yaw”和“保持侧移/支撑”之间停在上限边缘。
- 强动作惩罚（weight −4.0）能把动作压到 ~0.78/0.50、关节降到 ~20.6°/14.2°，但 `+0.04` 出现 2–5/16 摔倒；`hip_yaw` 拉离限位与原步态支撑协调强耦合。
- 直接对 hip_yaw 动作做常量偏移/缩放（含仅正指令门控）试验：`+0.04` 在缩放 ≤0.8 时摔倒 5–10/16；少量缩放（如右腿 0.85–0.9）虽可降低关节角度，但机身 yaw 会随时间反向漂移，不是稳定修复。
- 角速度反馈（v5：`l_ankle += 0.4·wz, r_ankle -= 0.4·wz`）不能修复该偏置；同一正视 seed/300 步下，标准 yaw 均值 v1 −7.5° / v5 −9.4°，末帧 −3.4° / −10.0°，部分相位反而略加重。
- 镜像/对称校准（v2/v3）会改变步态幅度或引入抬腿相位残差，出现拖腿或外踢，未采纳。

## 3. 本轮 PPO 微调结果（v6）
方式：widen actor `59→1024→512→256→10` 单 MLP，原 `512/256/128` 子网冻结，新增带随机连接残差分支（输出新列初始为 0，初始动作与 v1 精确一致），由 PPO 训练残差；奖励叠加 `hip_yaw_action`（−1.5，±0.5 死区）、`hip_yaw_center`（−0.5）、`heading_drift`（−0.5→−1.0）。

选中 checkpoint `logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_hipyaw_res_ft/model_360.pt`，名义 16 env × 500 步：
| 指令 | v1 vy / 标准 yaw / falls | v6 vy / 标准 yaw / falls | v1 hip_yaw qL/qR | v6 hip_yaw qL/qR |
|---|---|---|---|---|
| `+0.04` | +0.121 m/s / −13.5° / 0/16 | +0.118 m/s / **−0.3°** / 0/16 | +24.7° / +24.4° | +24.6° / +22.8° |
| `−0.04` | −0.207 m/s / +3.3° / 0/16 | −0.211 m/s / **+2.4°** / 0/16 | +12.2° / −7.7° | +10.4° / −7.3° |
| `0.00` | 非零漂移 | 零门控全零动作 / 0 漂移 / 0/16 | — | — |

- 步态（`+0.04`，300 步）左/右腾空 0.280/0.643、双脚同着地 0.083、右足最大 z≈0.097 m，与 v1（0.290/0.660、0.053）基本一致，无拖行。
- 仍存在：左腿 `hip_yaw` 接近正限位（~24.6°）；`±0.02`、`±0.08` 有 1–4/16 偶发摔倒（v1 本身在这些幅值也脆弱）。

## 4. 产物与复现入口
- 模型/部署：`deploy/cyberduck_side_step_v6/`（ONNX、runner、contract、README）
- checkpoint 与训练材料：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_hipyaw_res_ft/`（`model_360.pt`、`run_config.json`、`task_config.yaml`、`build_warmstart.py`）
- 视频：`logs/reference/cyberduck_side_step_v6_front.mp4`、`logs/reference/cyberduck_side_step_v6.mp4`（镜像在 `cyberduck/videos/side_step/`）
- 详细实验记录：`docs/cyberduck/cyberduck_side_step_training_zh.md` §8–§10
- 早期对照：`deploy/cyberduck_side_step_v1`~`v5`、`logs/reference/cyberduck_side_step_v1_front.mp4`、`cyberduck_side_step_v5_front.mp4`

## 5. 后续若要彻底修复的建议验收标准
1. 从站姿 warmstart 重新训练对称居中步态（而不是只在 v1 局部最优附近短时微调），PPO 单策略；奖励/课程中从早期就约束 `hip_yaw` 动作/关节居中，并加入左右对称性目标。
2. 验收（名义 16 env × 500 步）：
   - `vy_cmd ∈ {0, ±0.02, ±0.04, ±0.08}`：全部 falls 0/16；
   - `±0.04` 及所有指令下，左右 `hip_yaw` 实际关节均明显远离 ±0.436 限位（动作不超过 ~0.7，关节绝对值建议 <15°）；
   - 机身标准 yaw 均值在 ±0.04 下接近 0°（建议 |yaw| < 5°），正/负方向速度与步态幅度基本对称；
   - 保持 PPO 闭环单模型部署，不使用开环动作表或监督蒸馏。

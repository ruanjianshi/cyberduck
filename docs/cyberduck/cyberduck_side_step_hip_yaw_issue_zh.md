# 问题记录：CyberDuck 侧向移动 hip_yaw 偏置（2026-12-20）

状态：**已解决（v7：hip_yaw 对称硬限幅重训，实际关节最大约 ±6°，机身 yaw 近 0，名义 288 rollouts 仅 1 次摔倒）**  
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

## 6. 换方式（2026-12-22）：硬对称 hip_yaw 约束 + 从饱和前 checkpoint 重新训练

不再在 v1/v6 饱和局部最优上续训，改为环境动作层直接硬约束：
- `env.actions.joint_pos.clip` 对 `l_hip_yaw_joint` / `r_hip_yaw_joint` 的目标角度做对称限幅 `[-0.25, 0.25] rad`（约 ±14.3°），策略无法把 hip_yaw 推到 ±0.436 rad 物理限位；
- 从未饱和时期的历史 PPO checkpoint `2026-12-14_04-39-03_mujoco/model_18000.pt`（原 hip_yaw q≈+19°/+14°）重新训练，奖励在原始侧移奖励上加强 `heading_drift=-1.0` 并加 `hip_yaw_center=-0.5`；关闭 push 扰动，lr=1e-4 fixed，1600 iter；
- 配置与 checkpoint 已保存到 `logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_centered_retrain/`（`task_config.yaml`、`run_config.json`、`model_19600.pt`）。

名义 16 env × 500 步验证（model_19600，任务含 hip_yaw clip）：
- `+0.04`: falls **0/16**，`vy=+0.137 m/s`，yaw **+7.7°**，hip_yaw 实际 q ≈ **+12.7°/+11.9°**（不再顶 ±24.7° 物理限位）；
- `-0.04`: falls **1/16**，`vy=-0.208 m/s`，yaw −7.4°，hip_yaw q ≈ +1.2°/−14.5°（右腿到训练 clip 边界，仍在物理限位内）；
- 300 步时 `model_19600`：`+0.04` falls 0、`vy=+0.128`、yaw −5.1°；`-0.04` falls 0、`vy=-0.208`、yaw −3.1°；
- 训练环境 metric 健康：episode length≈980/1000、mean reward≈15–21。

当前仍不满意之处（尚未打包部署）：
- 小/大指令名义 eval 仍有偶发摔倒（`+0.02`: 6/16，`-0.02`: 2/16，`-0.08`: 4/16，500 步）；
- 负指令右腿 hip_yaw 顶到训练 clip 下界（−14.5°），正/负方向 hip_yaw 仍不对称，需后续缩小 clip（如 ±0.15–0.20 rad）、加入对称性惩罚/课程或继续训练；
- 部署时需在 ONNX/runner 中同样烘焙 hip_yaw 原始动作限幅（±0.5 raw → ±0.25 rad）与零指令门控。


## 7. 最终方案（2026-12-22 夜）：分阶段收紧 hip_yaw 硬限幅重训 → v7

- 在 `env.actions.joint_pos.clip` 中对左右 hip_yaw 目标限幅，从 stage1 ±0.25 rad → stage2 ±0.20 → stage3 ±0.15 → stage4 ±0.10 rad（约 ±5.7°）逐级收紧；每阶段从上一阶段 PPO checkpoint 继续训练，延迟随机 0–15 substep。
- 最终选中 `stage4_model_20600.pt`，导出到 `deploy/cyberduck_side_step_v7/`；ONNX 输出原始动作，runner 在 `decode_action` 中对 hip_yaw 目标做 ±0.10 rad 硬限幅，ONNX 内保留零指令门控。
- 名义 16 env × 500 步（seed 20261215）：`±0.02/±0.04/±0.08` 全部 falls **0/16**；`+0.04` 标准 yaw **+0.8°**（v1 −13.5°），hip_yaw 实际 qL/qR **+5.3°/+4.7°**（v1 +24.7°/+24.4° 顶限位）；`-0.04` yaw +3.6°，hip_yaw q +0.7°/−6.1°；零指令门控全零输出零漂移。
- 多 seed（1/42/20261215）288 次 rollout 总 falls **1/288**（仅 seed1 的 `-0.02` 1/16）；delay 0–15 随机验证 ±0.02/±0.04 全部 falls 0/16。
- 视频：`logs/reference/cyberduck_side_step_v7_front.mp4`、`logs/reference/cyberduck_side_step_v7.mp4`；训练材料：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_centered_retrain/`。
- 剩余限制：正/负方向速度幅值仍不对称（+≈0.12 / −≈0.20 m/s，与 v1 类似）；极端/小指令偶发 1/288 摔倒。

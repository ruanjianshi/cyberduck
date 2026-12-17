# CyberDuck 侧向移动（SideStep）开发与训练记录

本文记录 `CyberDuckSideStepFlat` 的开发过程、奖励/观测设计、训练接力链、最终模型来源、一键训练命令、评估结果与已知限制。
方案调研背景见 `docs/cyberduck_lateral_plan_zh.md`；部署包与契约见 `docs/cyberduck_tasks_zh.md` §12 与 `deploy/cyberduck_side_step_v1/README.md`。

---

## 1. 任务定义与契约

- 目标：在 `vy_cmd ∈ [-0.08, +0.08] m/s` 侧向速度指令下，让 CyberDuck 自己学会侧向迈步（允许任意步态，不强制相位/抬腿轨迹）。
- 动作（**10 维**，与官方 14 维不同）：
  - 左腿 4 关节位置 + 右腿 4 关节位置 + 2 个踝轮速度；
  - 头颈 4 关节不输出，动作项每拍保持 HOME：`neck_pitch=-1.521229, head_pitch=1.451416, head_yaw=0, head_roll=0`，mouth=0；
  - `q_target = HOME + 0.5·a`，`ω_target = 20·a`。
- 观测（59 维，policy 59 / critic 62，与站/走任务保持一致）：
  `angvel(3)+gravity(3)+joint_pos(12)+joint_vel(14)+last_action(14)+twist(3)+head_pose(4)+body_pose(6)`。
  - `last_action` 使用 `CyberDuckPaddedAction` 补成 14 维，布局 `[l4, head 0×4, r4, ankles2]`；
  - `joint_vel(14)` 为实体关节顺序 `[l 腿4, l_ankle, 头4, r 腿4, r_ankle]`；
  - `body_pose` 前 4 槽为 0，**末两槽 `[sin, cos]` 为 1 Hz 步态时钟**（`CyberDuckSkillClockCommandCfg`，初始相位随机 0–2π，不改观测维度）。

## 2. 开发历程（为什么这么设计）

### 2.1 早期纯奖励探索失败（v1–v6）
见 `docs/cyberduck_lateral_plan_zh.md` §1：早期用速度跟踪 + 抬脚奖励，best 也侧移极小：
- v1 vy 0.001；v2 vy 0.011；v3 vy 0.03；v4 加 gait_phase 观测后左腿离地 29.9% 但摔 19 次；v5/v6 独立任务甚至确定性离地 0.00。
- 定量根因：完美侧步相对站立的边际收益仅约 +0.045/步，而摔倒结束 episode 损失约 100，每步只要 ~1% 摔倒风险，站着不动就是数学最优；tracking_ang_vel 在零指令下用 exp 核还会奖励站立。

### 2.2 关键设计调整
1. **10 维腿部动作 + 头部保持 HOME**：用户反馈头颈不需要动、腿部控制即可；`CyberDuckLegPositionActionCfg` 的 `hold_joint_names` 保持头颈 4 关节，动作从 14 维变 10 维。
2. **Gait clock 放进既有 `body_pose[4:6]`**：`CyberDuckSkillClockCommandCfg`，1 Hz `[sin, cos]`，不扩观测维度。
3. **真正按位移付钱的 `CyberDuckFilteredLateralProgress`**（权重 500）：
   - 0.6 s 低通滤波后的机体系侧向速度（左右摆动在滤波内抵消，只有持续平移得分），`max_speed=0.20`；
   - 用 `forward_speed_std=0.30`、`yaw_rate_std=0.30` 作平滑一致性因子，抑制转圈/前后漂移；`min_height=0.15, max_tilt=0.5`。
4. **相位条件摆腿 `CyberDuckPhaseSwingLift`**（权重 1.0）：
   - 摆动半周期内对应脚组（前/后 roller 接触传感器）必须离地 60–250 ms 才得分；静止不得分；
   - `stance_penalty=0.25` 惩罚支撑相离地；`yaw_rate_limit=0.3`、`min_swing_hip_action=0.3` 防止原地乱摆/转圈。
5. **去掉可被“作弊”的正奖励**：
   - `tracking_lin_vel=0`、`tracking_ang_vel=0`、`posture=0`、`alive=0`；
   - `upright` 降到 0.02/std 0.30（仅作回正梯度，避免站立比侧移更赚）；
   - `base_height -20 @0.2196`（温和，防止压垮步态）；
   - `wheel_vel -0.02`：抑制“斜着滚轮获得机体系 vy”的滑行局部最优（~0.19 m/s 需约 4.8 rad/s，成本高于正确侧步收益）；
   - `fall_penalty -25`：摔倒直接罚，防止“抬脚得分→摔→reset”刷分；
   - `forward_speed -0.05`、`heading_drift -0.5`、`yaw_rate -0.15`、`flat_orientation -1.0`、`action_rate -0.01`、`joint_vel -0.0005`。
   - `phase_stride`、`phase_placement` 保留实现但最终权重设为 **0.0**（用户明确不要手动卡抬腿高度/步长缩放，让策略自己学自适应步幅）。
6. **终止条件**：`bad_orientation=null`（允许学步期摇晃），`root_height minimum_height=0.12`（只杀真正躺地，避免纯目标奖励下躺平：躺地高度惩罚便宜于学起身）。
7. **探索**：warmstart 站姿策略 σ 重置为 **0.5**（`init_std: 0.5`），`entropy_coef=3.0e-3`，否则 stand 调的 σ 会塌缩回“站着不动”。

## 3. 最终配置一览

`src/unilab/conf/ppo/task/cyberduck_side_step_flat/base.yaml`：

| 参数 | 值 |
|---|---|
| parent | `/task/cyberduck_drive_flat/base` |
| max_iterations | **27000**（与最终模型累计新训练量一致） |
| num_envs / save_interval | 512 / 500 |
| load_run | `warmstart_leg10_stand/model_1499.pt` |
| init_std / entropy_coef | 0.5 / 3.0e-3 |
| 命令 | `lin_vel_y ∈ [-0.08, 0.08]`，`rel_standing_envs=0.1`，其余速度为 0 |
| 时钟 | `body_pose` 1 Hz `[sin, cos]`，prefix 4 个 0 |

主要奖励权重总结：`lateral_progress 500`、`phase_swing 1.0`、`fall_penalty -25`、`base_height -20`、`flat_orientation -1.0`、`upright 0.02`、`wheel_vel -0.02`、`forward_speed -0.05`、`heading_drift -0.5`、`yaw_rate -0.15`、`action_rate -0.01`、`joint_vel -0.0005`；`phase_stride=0`、`phase_placement=0`、`tracking_lin_vel=0`、`tracking_ang_vel=0`、`posture=0`、`alive=0`。

## 4. Warmstart 与训练接力链（最终模型怎么跑出来的）

### 4.1 Warmstart
`logs/rsl_rl_ppo/CyberDuckSideStepFlat/warmstart_leg10_stand/model_1499.pt`：
- 来自 `CyberDuckStandFlat` `model_1499`，适配 10 维腿部动作/头部保持 HOME；
- 观测归一化器中 twist-vy 与时钟 sin/cos 维度（stand 任务从未见过非零指令/时钟）被补成合理宽度；
- σ 重置为 0.5 用于探索。

### 4.2 续训链（最终模型 `model_28500.pt` 的来源）
| run（2026-12-14） | load_run | 产出模型 | 新增 iter |
|---|---|---|---:|
| `00-16-59_mujoco` | `warmstart_leg10_stand/model_1499.pt` | `model_1500 → model_2000` | ~500 |
| `00-28-13_mujoco` | `00-16-59/model_2000.pt` | `model_2000 → model_13999` | 12000 |
| `04-39-03_mujoco` | `00-28-13/model_13999.pt` | `model_14000 → model_25998` | 12000 |
| `08-18-29_mujoco` | `04-39-03/model_25998.pt` | `model_26000 → model_28500` | ~2500 |

合计从 `model_1499` 到 `model_28500` 新增约 **27,000 iter**；最终交付来自 `logs/rsl_rl_ppo/CyberDuckSideStepFlat/2026-12-14_08-18-29_mujoco/model_28500.pt`。之前 `max_iterations=12000` 只是一半，已改回 `27000` 以匹配累计训练量。

## 5. 评估结果与交付

- 侧移部署包 `deploy/cyberduck_side_step_v1/`（zip 同名）来自 `2026-12-14_08-18-29_mujoco/model_28500.pt`：
  - `policy.onnx` + `.data`：输入 `[1,59]` → 输出 `[1,10]`，归一化烘入图；与 checkpoint 手动 MLP 复算最大误差 5.96e-7；
  - `contract.json`、`cyberduck_side_step_policy.py`（numpy+onnxruntime，`build_observation/decode_action/step`，自测通过）、`README.md`。
- 实测效果：`vy_cmd` ±0.02 / ±0.04 / ±0.08 m/s → 机体系侧向速度正向约 **+0.085 / +0.084 / +0.118 m/s**，反向约 **−0.141 / −0.143 / −0.165 m/s**；方向正确，但幅值不随指令线性；偶发摔倒约 1/16 回合。
- 已知特点/限制：
  - 策略利用摆腿 + 滚轮组合，存在方向/幅值不对称；左右步态不完全对称；
  - 不是严格“直线侧移”，有轻微前进/转向分量；指令速度较低时幅值偏大；
  - 真机部署需按 `deploy/cyberduck_side_step_v1/README.md` 做头颈 HOME 保持、踝轮速 ±20 rad/s 安全限幅、同步带 47:36 与 16–30 ms 延迟标定。

## 6. 一键训练命令

### 6.1 启动训练
```bash
cd <path-to-cyberduck-repo>
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
uv run train --algo ppo --task cyberduck_side_step_flat --sim mujoco
```
- 当前默认：`load_run=warmstart_leg10_stand/model_1499.pt`，`max_iterations=27000`，`num_envs=512`，`save_interval=500`，`init_std=0.5`，`entropy_coef=3.0e-3`；512 env CPU 约 1s/iter，预计 ~7–8 小时。
- 训练目录：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/<新 run>_mujoco/`，每 500 iter 保存 `model_*.pt`。
- 跳过自动 play：追加 `training.no_play=true`；想改轮数：追加 `algo.max_iterations=<N>`。
- 推荐做法：不要只看最后 checkpoint；沿路每 500 iter 选点评估侧移速度、摔倒率、离地/步态与前进/转向漂移，挑最优。
- 注意：当前 27000 iter 一轮配置是按历史接力链总量对齐的，单次完整 27000 iter 跑完尚未做最终验证；之前从 warmstart 启动的一次性 run 只到 `model_1500` 就被停止。首次完整跑时建议监控学习曲线与保存点。

### 6.2 复现依赖
| 文件 | 说明 |
|---|---|
| `logs/rsl_rl_ppo/CyberDuckSideStepFlat/warmstart_leg10_stand/model_1499.pt` | 10 维站姿 warmstart（必需） |
| `logs/rsl_rl_ppo/CyberDuckSideStepFlat/2026-12-14_08-18-29_mujoco/model_28500.pt` | 历史最终模型（作为效果参考/对比基线） |

## 7. 关键经验

1. 纯速度跟踪 + 抬脚奖励会奖励“站着”或“滚轮斜滑”，必须先去掉零指令正奖励、压低站立收益，再用持续滤波侧向位移作答。
2. 摔倒必须直接重罚，否则抬脚→刷分→摔倒 reset 是正收益循环。
3. 轮速惩罚 `-0.02` 足以压住滚轮滑行局部最优，同时不影响 <1 rad/s 的平衡动作。
4. 刻度/步幅不要人为按指令缩放（用户要求让策略自学）；`phase_stride/phase_placement` 置 0，保留实现便于未来实验。
5. 探索必须足够：warmstart σ=0.5 + entropy 3e-3，否则策略塌缩回站立。
6. 10 维动作必须和部署/评估一致：头部保持 HOME 不在动作中，`last_action` 补零布局、`body_pose` 时钟 `[sin,cos]`、`joint_vel` 实体顺序都不能错。

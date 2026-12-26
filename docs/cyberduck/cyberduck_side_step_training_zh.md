# CyberDuck 侧向移动（SideStep）开发与训练记录

本文记录 `CyberDuckSideStepFlat` 的开发过程、奖励/观测设计、训练接力链、最终模型来源、一键训练命令、评估结果与已知限制。
方案调研背景见 `docs/cyberduck/cyberduck_lateral_plan_zh.md`；部署包与契约见 `docs/cyberduck/cyberduck_tasks_zh.md` §12 与 `deploy/cyberduck_side_step_v1/README.md`。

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
见 `docs/cyberduck/cyberduck_lateral_plan_zh.md` §1：早期用速度跟踪 + 抬脚奖励，best 也侧移极小：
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
cd "/Users/xiaoq/Library/Mobile Documents/com~apple~CloudDocs/CodeBase/UniLab"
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

---

## 8. 2026-12-20 迭代：左右不对称与零指令偏移修复记录

### 8.1 问题量化（名义环境，16 env × 500 步，关闭 DR/push/观测噪声/动作延迟）
- 最终 v1 模型 `model_28500.pt`：
  - `vy_cmd=0` 时没有站定而是漂移（约 +0.44 m / 10 s，roll +0.35°，机身相对双脚左偏 +1.65 cm）；
  - `+0.04`: `vy_body=+0.121 m/s`，`roll=+0.56°`，机身-双脚横向偏移 `+2.41 cm`；
  - `-0.04`: `vy_body=-0.209 m/s`，`roll=-3.57°`，机身-双脚横向偏移 `-0.63 cm`；
  - 左右速度相差约 1.7×，偏航漂移/前向漂移不对称。
- 根因：奖励中 `lateral_progress` 用 `sign(cmd)` 只对方向给正奖励，未对零指令/反向漂移罚分；且策略在局部最优上形成非对称步态。

### 8.2 PPO 续训尝试（未作为最终方案）
新增组件（保留在代码中供未来实验）：
- `CyberDuckFilteredLateralCommandPenalty`（滤波 lateral speed 与指令误差惩罚，支持 bounded/huber/quadratic）；
- `CyberDuckZeroCommandDriftPenalty`（零指令平面漂移惩罚）；
- `CyberDuckPhaseSwingLift` 增加可选 `command_name/command_scale` 门控（零指令不给抬脚奖励）；
- `CyberDuckBaseCenteredPenalty`（机身相对双脚横向偏移惩罚）；
- `side_step_symmetry.py` 与 rsl_rl `symmetry_cfg` 镜像损失。
迭代实验（均从 `model_28500` 续训，1–600 iter、lr 5e-6~5e-5、保存点扫描）：
- 强命令误差/零指令/heading 奖励或仅训练输出层在 50–100 iter 内使 `+0.04`/零指令回合摔倒率大幅上升；降低 lr 后变化过慢且左右速度仍不对称；
- 镜像对称损失（coeff 1→20，约 350 iter）可把 mean symmetry loss 降至 0.004–0.008，零指令漂移可压到 ~0.03–0.08 m，但 `+/-0.04` 速度仍约 +0.12 vs -0.20 m/s，且负向出现 5–8/16 回合摔倒；
- 结论：直接 PPO 续训在既有局部最优附近不稳定，未得到同时稳定且对称的单 MLP。

### 8.3 最终 v2：PPO 基础策略 + 对称/零指令校准（特殊模型）
在 `deploy/cyberduck_side_step_v2/` 给出单个闭环 ONNX 模型（`59 -> 10`）：
- `vy_cmd <= 0`: `0.72 * policy_28500(obs)`；
- `vy_cmd > 0`: `0.72 * mirror_action(policy_28500(mirror_obs(obs)))`（左右腿/轮交换、yaw/roll 符号翻转、时钟 `sin,cos -> -sin,-cos` 半周期镜像）；
- `|vy_cmd| < 0.005`: 输出全零动作（HOME 站立，实测零漂移）。
名义 16 env × 500 步验证：
- 零指令：漂移 0.000 m，roll +0.02°，无摔倒；
- `±0.02`: `vy=+0.051/-0.047 m/s`，roll `+0.62/-0.59°`，位移 `+0.45/-0.43 m`；
- `±0.04`: `vy=+0.084/-0.068 m/s`，roll `+0.48/-0.80°`，机身-双脚偏移 `+0.59/-0.55 cm`，`+0.04` 0/32 摔倒，`-0.04` 1/32 摔倒；
- `±0.08`: `vy=+0.106/-0.095 m/s`，roll `+1.03/-0.62°`。
ONNX 与 PyTorch 校准包装器 parity `1.67e-6`，ONNX 闭环结果一致；runner selftest 通过。
说明：v2 是围绕 PPO 基础策略的确定性对称/零指令校准特殊模型，不是重新把单个 MLP 权重训练成对称网络；`cyberduck_side_step_flat/base.yaml` 实验后已恢复原始训练配置，侧移/边界测试通过（31 passed）。

## 9. 2026-12-20 v3：同步摆动相抬腿残差（修复右腿拖行）

v2 视频审查发现左移时右腿拖行：名义 300 步统计右足最大 z≈0.089 m（静止 0.08 m，净离地 <1 cm），右 hip_pitch 均值 -0.07，双脚同时着地约 61%。根因：
- 原 PPO 策略本身是左腿高抬/右腿低贴的局部最优；
- v2 的统一 0.72 增益把抬腿动作也缩小，进一步压低离地高度；
- 直接 PPO 续训（含输出层冻结 / 强 drag 惩罚 / 从 stand warmstart 重训）在 50–200 iter 内均不稳定或崩塌。

最终 v3 采用冻结 PPO 基础策略 + 确定性对称/摆动相抬腿残差（`deploy/cyberduck_side_step_v3/`，单 ONNX `59 -> 10`）：
- 基础：+ 指令用 PPO 负指令步态的镜像，- 指令用原 PPO 步态，gain=0.72；
- 摆动相抬腿残差（实际关节坐标）：
  - 右摆窗口 `sin>0.6`：右 `hip_pitch +0.20`, `calf -0.20`；
  - 左摆窗口 `sin<-0.6`：左 `hip_pitch +0.20`, `calf -0.20`；
- 零指令 `|vy_cmd|<0.005`：全零动作（四轮 HOME 站立，实测零漂移）。
ONNX parity 1.67e-6，runner selftest 通过，名义 16 env × 500 步：
- 零指令：漂移 0，roll +0.02°，无摔倒；
- `+0.04`: `vy=+0.115 m/s`，roll +2.30°，air L/R 0.38/0.44，zmax 0.106/0.150 m，both-ground 0.18，falls 0/16；
- `-0.04`: `vy=-0.091 m/s`，roll -1.54°，air L/R 0.43/0.43，zmax 0.134/0.105 m，both-ground 0.15，falls 0/16；
- 机身-双脚横向偏移 ±0.46 cm 对称；yaw 仍有约 11–17° 均值漂移。
视频：`logs/reference/cyberduck_side_step_v3.mp4`（镜像 cyberduck `videos/side_step/`）。

## 10. 2026-12-20 v4/v5 与 v6：hip_yaw 偏置修复记录

> 问题专页（现象、机制、失败实验、v6 结果与后续验收标准）：`docs/cyberduck/cyberduck_side_step_hip_yaw_issue_zh.md`。

### 10.1 v4/v5（v1 步态 + 零指令门控 + 轮差偏航反馈）
- v4：在 v1 非零输出完全不变的前提下加零指令门控 `|vy_cmd|<0.005 -> 全零动作`，修正零指令漂移；非零指令与 v1 一致。
- v5：v4 基础上加轮速差偏航反馈 `l_ankle += 0.4*wz, r_ankle -= 0.4*wz`；正视视频实测同一 seed 300 步下 `+0.04` 标准 yaw 为 v1 -7.5° / v5 -9.4°，末帧 v1 -3.4° / v5 -10.0°；该反馈未能修复 hip_yaw 限位饱和，部分相位反而略加重右偏。
- 正视视频：`logs/reference/cyberduck_side_step_v1_front.mp4`、`cyberduck_side_step_v5_front.mp4`（1280×720, 50 fps, 301 帧, 固定方位角 0°、俯仰 -3°, seed 20261215, clean nominal, `vy_cmd=+0.04`）。

### 10.2 PPO 微调 hip_yaw 的多轮实验结论
- 直接对 v1 续训加 hip_yaw 动作/关节惩罚：弱惩罚（-0.5~-1.5）在 100–700 iter 内只能把动作从约 1.17/0.96 拉到约 0.99/0.95，仍高于限位饱和阈值（joint range 0.436 rad -> 动作 0.872）；同时机身 yaw 在 ±指令下都出现反向偏航，负向出现 1–4/16 摔倒。
- 强惩罚（-4.0）可把动作压到 0.78/0.50、hip_yaw 关节降到约 20.6°/14.2°，但 `+0.04` falls 2–3/16；直接对动作做全局/指令门控缩放也证明降低 hip_yaw 与原步态强耦合（`+0.04` 在缩放 0.8 以下摔倒 5–10/16）。
- 在 v1 动作上加角速度反馈、或只修改部分输出通道，同样无法稳定修复；原因是原 v1 的支撑/摆腿协调依赖左右 hip_yaw 接近正限位的姿态。
- 采用**残差块 PPO**（widen actor `59->1024->512->256->10`；原 `512/256/128` 旧子网逐元素冻结，新增带随机连接的新隐藏单元/输出列，输出新列初始化为 0 保证初始动作与 v1 精确一致；仅由 PPO 训练残差分支）：
  - warmstart 构建：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_hipyaw_res_ft/build_warmstart.py`（从 v1 `model_28500.pt` 构建，warmstart 动作 max diff 0）；
  - 微调配置：同目录 `task_config.yaml` + `run_config.json`（lr 3e-4 fixed, 1200 iter, save_interval 20, `residual_freeze.old_dims=[512,256,128]`，reward 新增 `hip_yaw_action` weight -1.5 upper/lower ±0.5、`hip_yaw_center` weight -0.5、`heading_drift` -0.5→-1.0，warmstart 探索 std hip_yaw 通道设 0.04）；
  - 保存 run 目录：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_hipyaw_res_ft/model_360.pt`。沿保存点按名义 16 env 500 步扫描，选中 `model_360`。
- **v6 交付**（`deploy/cyberduck_side_step_v6/`，ONNX `59->10`，零指令门控）：
  - `+0.04`（500 步）：`vy=+0.118 m/s`，标准 yaw 均值 **-0.3°**（v1 为 -13.5°），falls **0/16**，hip_yaw 实际 qL/qR = +24.6°/+22.8°（v1 +24.7°/+24.4°）；
  - `-0.04`（500 步）：`vy=-0.211 m/s`，标准 yaw **+2.4°**（v1 +3.3°），falls **0/16**，hip_yaw qL/qR = +10.4°/-7.3°（v1 +12.2°/-7.7°）；
  - 零指令门控：输出全零，四轮 HOME 零漂移；
  - ONNX parity `3.81e-6`，runner selftest 通过；步态统计（+0.04 300 步）左/右腾空 0.280/0.643、双脚同着地 0.083、右足最大 z≈0.097 m，与 v1 基本一致，无拖行。
  - 视频：`logs/reference/cyberduck_side_step_v6_front.mp4`（正视图）、`logs/reference/cyberduck_side_step_v6.mp4`（3/4 侧视），均镜像到 `cyberduck/videos/side_step/`。
- **剩余限制**：v6 修正的是机身航向偏置（`±0.04` 下 yaw 接近 0）并略降右腿 hip_yaw；左 leg hip_yaw 仍接近正限位（约 +24.6°），并未完全居中；`±0.02`、`±0.08` 仍有 1–4/16 偶发摔倒，与 v1 的小/大指令脆弱性相近。彻底居中左右 hip_yaw 需要从站姿 warmstart 重新训练一套对称居中步态（当前短时残差微调会在拉离限位时破坏支撑协调）。

---

## 11. 2026-12-22 换方式：hip_yaw 硬对称限幅重训（v7 最终交付）

### 11.1 为什么换方式
- v6 仍是在 v1 局部最优上修补，hip_yaw 实际关节仍接近物理限位；多轮动作惩罚只会在“拉离限位→步态崩”之间权衡。
- 新方案：不再从 v1/v6 续训；在环境动作层用 `env.actions.joint_pos.clip` 对左右 hip_yaw 目标做**对称硬限幅**，从饱和前的历史 PPO checkpoint 重新训练，并对动作延迟做 0–15 substep 随机化，使策略同时适配无延迟名义仿真和真实 16–30 ms 延迟。

### 11.2 分阶段训练链（均为 PPO 单 MLP 59→512→256→128→10）
| 阶段 | 起始 checkpoint | hip_yaw 目标限幅 | 关键奖励/设置 | 选中 checkpoint |
|---|---|---|---|---|
| 1 | `2026-12-14_04-39-03_mujoco/model_18000.pt`（未饱和 PPO） | ±0.25 rad | heading_drift -1.0, hip_yaw_center -0.5, 关闭 push | `model_19600.pt` |
| 2 | stage1 | ±0.20 rad | hip_yaw_action 惩罚(±0.35, -2), center -1.0, heading -1.5, delay 随机 0–15 | `stage2_model_19900.pt` |
| 3 | stage2 | ±0.15 rad | hip_yaw_action(±0.25,-5), center -2.0, heading -2.0, delay 0–15 | `stage3_model_20100.pt` |
| 4 | stage3 | ±0.10 rad（~5.7°） | hip_yaw_action(±0.15,-5), center -2.0, heading -2.0, delay 0–15 | **`stage4_model_20600.pt`** |

- 训练材料目录：`logs/rsl_rl_ppo/CyberDuckSideStepFlat/side_centered_retrain/`（`stage{1..4}_task_config.yaml`、`stage{2..4}_run_config.json`、各阶段 checkpoint）。
- 每一阶段约 1000–1500 iter（512 env，CPU 约 1s/iter）；训练环境 episode length≈990/1000、mean reward≈17–21，健康。

### 11.3 最终 v7（`deploy/cyberduck_side_step_v7/`）
- 最终模型 `stage4_model_20600.pt` 由多 checkpoint、多 seed 扫描选出；ONNX 输出**原始策略动作**，部署 runner `decode_action` 对 hip_yaw 关节目标做 ±0.10 rad 硬限幅，并保留零指令门控（ONNX 内）；ONNX parity `3.81e-6`，runner selftest 通过。
- 名义验证（16 env × 500 步，clean nominal，seed 20261215）：
  - `+0.04`: falls **0/16**，`vy=+0.125 m/s`，标准 yaw **+0.8°**，hip_yaw 实际 qL/qR **+5.3°/+4.7°**（v1 为 +24.7°/+24.4° 顶限位，yaw −13.5°）；
  - `-0.04`: falls **0/16**，`vy=-0.202 m/s`，yaw +3.6°，hip_yaw qL/qR +0.7°/−6.1°；
  - `±0.02`、`±0.08`：全部 falls **0/16**，hip_yaw 最大约 ±6.1°；
  - 零指令：门控输出全零，四轮 HOME 零漂移。
- 多 seed 稳健性（seed 1/42/20261215 × 6 指令 × 16 env × 500 步 = 288 rollouts）：总 falls **1/288**（仅 seed=1 的 `-0.02` 1/16）。
- 延迟/DR 随机验证（16 env × 300 步，delay 0–15）：`±0.02/±0.04` 全部 falls 0/16，vy +0.166/-0.207（+0.04/-0.04）。
- 视频：`logs/reference/cyberduck_side_step_v7_front.mp4`（正视图）、`logs/reference/cyberduck_side_step_v7.mp4`（3/4 侧视），镜像到 `cyberduck/videos/side_step/`。
- 剩余限制：正/负方向侧移速度幅值仍不对称（+≈0.12 / -≈0.20 m/s，与 v1 类似）；多 seed 下极端/小指令仍有 1/288 偶发摔倒。

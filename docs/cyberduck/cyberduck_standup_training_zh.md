# CyberDuck 跌倒自启（StandUp）开发与训练记录

本文详细记录 `CyberDuckStandUpFlat` 是怎么开发、迭代和训练出来的，包括失败分支、关键问题、最终一次性训练方案、评估方法和已知限制。
相关任务总览见 `docs/cyberduck/cyberduck_tasks_zh.md` §11；部署契约见 `deploy/cyberduck_standup_v1/README.md`。

---

## 1. 任务定义与契约

- 机器人：CyberDuck V2（MicroDuck 二次开发，3.4 kg，双轮腿 + 头部 4 伺服）。
- 任务：从任意倒地姿态（roll/pitch/yaw 全翻转、关节随机偏移 ±0.30 rad）起身并恢复到 **drive/stand 同款的四轮 HOME 站姿**。
- 成功标准：四轮 roller 全部贴地（wheels≈1）、高度≈0.2196 m、身体倾角≈0、`head_roll` 不歪、12 个非轮关节接近 HOME（`qe` 小）、轮速低且不持续空转、站立后水平速度≈0、整体 xy 位移尽量小、0 摔。
- 动作（官方 14 维）：
  - 12 个关节位置 + 2 个踝轮速度：`[l_hip_yaw, l_hip_roll, l_hip_pitch, l_calf, neck_pitch, head_pitch, head_yaw, head_roll, r_hip_yaw, r_hip_roll, r_hip_pitch, r_calf] + [l_ankle, r_ankle]`；
  - 关节位置 `q_target = HOME + 0.5·a`，轮速 `ω_target = 20·a`（目标限幅 ±10 rad/s）；`head_roll_joint` 目标每拍强制写回 HOME 0（见 §4.2），但观测 `last_action` 仍回填原始动作 `a[7]`。
- 观测：policy 59 维 / critic 62 维，继承 `CyberDuckStandFlat` 契约。
- Episode：10 s（500 控制步，50 Hz 控制），终止项 `bad_orientation=null`、`root_height=null`，只有超时终止（倒姿是初始条件）。
- 仿真/训练：MuJoCo，PPO（rsl_rl 集成），512 env；单 iter = 512 env × 24 steps。

### 1.1 最终配置的主要参数
`src/unilab/conf/ppo/task/cyberduck_standup_flat/base.yaml`：

| 参数 | 值 |
|---|---|
| warmstart | `load_run: warmstart_single_hybrid/model_0.pt` |
| max_iterations | 2000 |
| num_envs | 512 |
| save_interval | 500 |
| learning_rate | 3.0e-5（显式，必须） |
| init_std / entropy_coef | 0.08 / 1.0e-3 |
| fall_difficulty | 全翻转：tilt_max=π，joint_offset=0.30 |
| fallen_reset | FK 贴地 `ground_clearance=0.003`，初始线速度 0.10、角速度 0.20 |

---

## 2. 环境与动作/奖励组件（开发改动）

所有自定义项在 `src/unilab/tasks/locomotion/cyberduck/manager_terms.py`：

| 组件 | 作用 |
|---|---|
| `CyberDuckFallenReset` | 按 FK 计算最低碰撞 geom 到地面距离，把 root z 抬到离地 0.003 m，随机全翻转姿态/关节偏移，支持 `tilt_max/joint_offset` 课程 |
| `CyberDuckLegPositionAction` | 保留官方 14 维动作布局，同时把 `hold_joint_names`（如 `head_roll_joint`）每拍保持 HOME；`last_action` 回填原始动作 |
| `CyberDuckPaddedAction` | 10→14 动作补齐（侧移任务使用，StandUp 中保留兼容） |
| `CyberDuckStandingBonus` | 直立门控 × 接触比例^power × HOME 姿态门控 `exp(-mean_sq(q-HOME)/posture_std²)` × height 门限 |
| `CyberDuckFourWheelContact` | 四轮接触比例^power × tilt 门控 × 姿态门控 |
| `CyberDuckJointDeviationL2` | 12 关节对 HOME 偏差的加权 L2（解决 exp 姿态门控在远距离饱和无梯度问题） |
| `CyberDuckHeightProgress` | 直立门控下的高度进度（`rise`），帮助爬出“蹲着不动”局部最优 |
| `CyberDuckPlanarSpeedPenalty` | 水平根速度二次惩罚 |
| `CyberDuckStartDriftPenalty` | 相对 reset 位置 xy 位移惩罚（std=0.50 让远距离仍有梯度） |
| `CyberDuckBodyVelocityPenalty` | yaw 角速度等单轴惩罚 |
| `CyberDuckHeadingDrift` | 航向漂移惩罚（侧移任务使用） |

### 2.1 最终奖励（base.yaml）
| term | 权重 | 关键参数/说明 |
|---|---:|---|
| `upright` | 1.0 | std 0.8 |
| `posture` | 1.0 | 基础姿态 |
| `base_height` | -100.0 | target 0.2196 |
| `rise` | 3.0 | min_height 0.10，target 0.2196，tilt_std 0.5 |
| `standing` | 15.0 | min_height 0.20，max_tilt 0.25，四 roller 传感器，contact_power 2，posture_std 0.20 |
| `four_wheel_contact` | 8.0 | 四 roller，tilt_std 0.5，contact_power 2，posture_std 0.20 |
| `joint_deviation_l2` | -20.0 | 权重：head_roll 100、l/r hip_yaw 2、l/r hip_roll 2，其余为 1（默认） |
| `wheel_vel` | -0.02 | l/r ankle 关节速度 L2 |
| `planar_speed` | -3.0 | std 0.30 |
| `yaw_rate` | -0.3 | std 0.20 |
| `position_drift` | -20.0 | std 0.50 |
| `action_rate` | -0.02 | |
| `joint_vel` | -0.0005 | |
| `tracking_lin_vel / tracking_ang_vel / alive` | 0.0 | |

---

## 3. 训练演化史（怎么一步步跑出来的）

> 迭代号是 rsl_rl checkpoint 的累计 `iter`，续训会继承，所以 `model_18000` 等不是单次 run 的训练量，而是多段之和。

### 3.1 初版失败与基础修复（v1–v3）
- **v1**：首次配置发现 `FallenReset` 旧版固定 root z 0.05–0.09 m 会导致碰撞体埋地 0.05–0.16 m，零步时 MuJoCo 把机器人以 ~6 m/s 弹出、z 冲到 0.2–1.9 m；另有 entropy 5e-3 使 σ 从 0.06 涨到 1.32。修复：FK 贴地；σ 重置 0.3、entropy 1e-3；加 `rise` 与 `base_height -100`；3 阶段跌倒课程（tilt 0.5→1.2→π / joint 0.15→0.22→0.30）。
- **v2（run `2026-12-14_21-13-33`，6000 iter，从 `warmstart_stand_s03/model_1499.pt`）**：学会从全翻转倒姿起身，但姿态差：`stand≈0.82, h≈0.20, wheels≈0.40, qe≈0.542`，靠两轮翘立 + `head_roll` 顶限位当配重。
- **v3（`2026-12-14_23-18-23`，3000 iter，从 v2）**：`wheels 0.61, qe 0.306`，仍非四轮 HOME。
- **v4–v8 失败**：强约束/姿态门控/熵过高导致策略躺平（h≈0.10–0.15、stand≈0.02–0.05），σ 塌缩或探索失控；评估当时还未修好固定 seed，后来在确定性评估下确认这些 run 确实没有站起来。
- **v9（`2026-12-15_07-20-19`，从 v3 `model_10497` 续训）**：`stand=0.87, h=0.208, wheels=0.64, qe=0.156`，但仍是三轮局部最优。

### 3.2 `head_roll` 歪头与动作饱和死区
- 现象：v2 系策略把 `head_roll_joint` 顶在 +0.205 rad 限位当配重；原始动作输出 a[7] 漂到 +3.085（远超限位），MuJoCo 对目标做 ctrlrange clamp 后**物理奖励对原始动作无梯度**，即使 `joint_deviation` 里 head_roll 权重 100 也拉不回来。
- 修复：`CyberDuckLegPositionAction` 每拍把 `head_roll_joint` 目标写回 HOME 0；动作维度仍为官方 14 维，`last_action` 仍回填原始 a[7]；轮速目标限幅 ±10 rad/s。后续 v22/v23 中右 hip_yaw/roll 饱和属于同类问题，最终通过混合门控/蒸馏解决（见 §4）。

### 3.3 低学习率精调与约束递增（v21–v26）
关键发现：rsl_rl 的 adaptive learning rate 实际读取 config 的 `algo.algorithm.learning_rate`（默认 3e-4），checkpoint 里保存的 1e-5 不生效；从脆弱平衡策略高 lr 续训两步就会推倒。显式设 `learning_rate: 3.0e-5`、σ=0.08 后：

| 版本 | run（2026-12-16） | 新增 iter | 主要改动 | 结果（固定 seed 20261215） |
|---|---|---:|---|---|
| v21 | `02-15-00` | 2000（从 v2 model_7498） | 加 `wheel_vel -0.005`、`planar_speed -1.0`、`yaw_rate -0.3`、`position_drift -2.0`；head_roll 锁 HOME | 轮速 16.2→1.7、漂移 2.2→0.5、stand≈0.92 |
| v22 | `02-50-36` | 2500 | 四轮接触比例²门控、`four_wheel_contact 5`、`posture_std 0.30`、`joint_deviation_l2 -5`、轮速 ±10 限幅 | wheels≈0.73 |
| v23 | `03-33-42` | 2500 | `joint_deviation_l2 -20`、`posture_std 0.20`、`four_wheel_contact 8`、`position_drift -3` | 姿态改善，但停在三轮 + 右腿外张（右 hip_yaw/roll 饱和） |
| v24 | `04-21-44` | 2000 | `position_drift` std 0.5 / weight -8、`planar_speed -1.5`、`wheel_vel -0.01` | drift≈0.33 |
| v25 | `04-56-27` | 2000 | `position_drift -20`、`planar_speed -3`、`wheel_vel -0.02` | drift≈0.22，得到 v25 `model_17998` |
| v26 | `05-34-06` | 2000 | 同 v25 奖励继续 | **恢复策略 `model_18000`**：`stand 0.92, h 0.225, tilt 7°, wheels 0.73, qe 0.192, ws 0.2, drift 0.21–0.26` |

累计从站姿 warmstart `model_1499` 到 v26 `model_19997`：6000 + 2000 + 2500 + 2500 + 2000 + 2000 + 2000 ≈ **19,000 iter PPO**（不是单次 run）。单策略仍停在三轮 + 右腿外张，因为右 hip 动作已饱和、奖励无法把它拉回 HOME。

### 3.4 评估口径修正（决定结论是否可信）
- 问题 1：`check_standup.py` 用 `env.reset(seed=...)` 不生效；首个 `env.reset()` 走 `init_state` 路径，不受 seed 控制，同一模型跨进程结果漂移。修复：先 `env.reset()` 预热，再 `env.rng.manual_seed(seed)`，再 `env.reset()`，结果逐位复现。
- 问题 2：500 步自动 reset 后才采样 `qe`，会得到 reset 姿态的常数 RMS≈0.171；改为在最后 50 步（reset 前）采样 `qe`、`drift`、轮速、四轮接触。
- 指标定义：
  - `success`：500 步内是否曾达到 `h>0.20 && tilt<0.25 rad`；
  - `stand`：50 步后处于站立状态的时间比例；
  - `wheels`：最后 50 步四个 roller 接触传感器 (front+back per side) 平均接触比例 /4；
  - `qe`：最后 50 步 12 个非 ankle 关节相对 HOME 的 RMS（rad）；
  - `ws`：最后 50 步两踝轮速绝对最大值均值；`vxy`：根部水平速度；`drift`：相对 reset 位置 xy 位移，另记 p95；`falls`：非 timeout 终止次数。

---

## 4. 最终单策略方案（如何得到一键训练起点）

### 4.1 中间桥梁：恢复策略 + 站姿策略 + 倾角门控（混合教师）
- 恢复策略 v26 `logs/rsl_rl_ppo/CyberDuckStandUpFlat/2026-12-16_05-34-06_mujoco/model_18000.pt` 负责起身；
- 站姿策略 `logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_stand_s03/model_1499.pt`（来自 `CyberDuckStandFlat` model_1499）负责四轮 HOME；
- 门控：由 obs 重力方向 `g=obs[3:6]` 计算 `tilt=acos(clamp(-g_z/||g||,-1,1))`，`tilt<0.25 rad 连续 20 帧` 切站姿，`tilt>0.50 rad` 切回恢复。
- 混合教师 4 reset seed × 64 env = 256 个随机全翻转倒姿结果：`success=1.00, h=0.219 m, tilt≈0.45°, wheels≈0.996–0.997, qe=0.025 rad, ws≈0.81, vxy≈0.026, drift mean≈0.29 m (p95≈0.52), falls=0`。
- 视频：`logs/reference/cyberduck_standup_hybrid_{prone,supine,sideL,sideR}.mp4`；部署包 `deploy/cyberduck_standup_v1/`（单 ONNX 含 mode/streak 门控，输入 `obs[1,59],mode,streak`，输出 `actions[1,14],next_mode,next_streak`）。

### 4.2 蒸馏成单 14 维策略（最终任务 warmstart）
目的：去掉运行时门控/额外策略/打包步骤，让 `CyberDuckStandUpFlat` 用普通单 MLP 14 维策略一次训练即可。

蒸馏做法（离线脚本，结果保存在 warmstart）：
1. **教师数据**：用混合教师（v26 恢复 + 站姿 + 门控）在 MuJoCo 跑 4 个 seed × 32 env × 495 步 = **63,360** 条 `(obs59, raw_action14)`；动作保留教师原始 14 维输出（含被环境动作项覆盖的 head_roll 原始值，保证 `last_action` 观测一致）。
2. **网络**：与 PPO actor 同构 `59→512→256→128→14`，ELU；对观测做数据集均值/标准差归一化并写入 checkpoint `obs_normalizer`；MSE 行为克隆，Adam lr 1e-3，batch 4096，25 epochs。
3. **DAgger**：用当前 BC 策略闭环跑 64 env × 495 步（新 seed），沿途用混合教师打标签，追加后重训（20 epochs），共做 3 轮；各轮结果：

| checkpoint | success | stand | h | tilt | wheels | qe | ws | vxy | drift | falls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bc_r0.pt`（纯 BC） | 1.00 | 0.89 | 0.218 | 2° | 0.95 | 0.034 | 0.5 | 0.02 | 0.44 | 0 |
| `bc_r1.pt` | 1.00 | 0.80 | 0.212 | 7° | 0.89 | 0.173 | 1.8 | 0.08 | 0.30 | 0 |
| **`bc_r2.pt`（选用）** | **1.00** | **0.90** | **0.217** | **2°** | **0.98** | **0.035** | **1.1** | **0.03** | **0.29** | **0** |
| `bc_r3.pt`（弃用） | 1.00 | 0.77 | 0.200 | 15° | 0.74 | 0.237 | 3.9 | 0.16 | 0.49 | 0 |

   （BC 结果受 DAgger 数据分布影响会波动，r3 变差；保留各轮 checkpoint，选 r2。）
4. **warmstart 打包**：取 `bc_r2.pt` 权重写入 PPO checkpoint 模板（保留 critic/logger/env 状态，`iter=0`，`std_param` 设为 0.08，optimizer 一阶/二阶矩清零，lr group 设为 3e-5，`obs_normalizer` 各量 reshape 为 `(1,59)`、`count` 为标量以通过 rsl_rl strict load），保存为：
   `logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_single_hybrid/model_0.pt`。

单策略 warmstart 4 seed × 64 env 评估：
| seed | success | stand | h | tilt | wheels | qe | ws | vxy | drift mean | p95 | falls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.00 | 0.89 | 0.217 | 2° | 0.97 | 0.035 | 1.1 | 0.04 | 0.29 | 0.60 | 0 |
| 2 | 1.00 | 0.90 | 0.215 | 3° | 0.96 | 0.075 | 1.2 | 0.04 | 0.28 | 0.56 | 0 |
| 777 | 1.00 | 0.90 | 0.215 | 4° | 0.96 | 0.050 | 1.3 | 0.04 | 0.27 | 0.57 | 0 |
| 20261215 | 1.00 | 0.91 | 0.217 | 2° | 0.98 | 0.035 | 1.1 | 0.03 | 0.26 | 0.51 | 0 |

---

## 5. 一键训练（任务本身，不需要打包/脚本）

### 5.1 命令
```bash
cd "/Users/xiaoq/Library/Mobile Documents/com~apple~CloudDocs/CodeBase/UniLab"
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
uv run train --algo ppo --task cyberduck_standup_flat --sim mujoco
```
- 当前默认：`load_run=warmstart_single_hybrid/model_0.pt`，`max_iterations=2000`，`num_envs=512`，`save_interval=500`，`learning_rate=3.0e-5`，`init_std=0.08`，`entropy_coef=1.0e-3`；预计 ~35 分钟（~1s/iter）。
- 训练输出目录：`logs/rsl_rl_ppo/CyberDuckStandUpFlat/<时间戳>_mujoco/`，checkpoint `model_500.pt / model_1000.pt / model_1500.pt / model_2000.pt`。
- 跳过训练后自动 play：加 `training.no_play=true`。
- 若想多跑：`... algo.max_iterations=...`；建议看 checkpoint 评估选最佳，不要盲取最后。

### 5.2 为什么只需 2000 iter（与之前 ~1.9 万的关系）
之前 ~1.9 万 iter 是 v2 + v21–v26 多段续训的累计（且中间经过混合门控）；现在 `warmstart_single_hybrid/model_0.pt` 已把最终混合能力蒸馏进单策略，4 seed 已达标，后续 PPO 只是低学习率微调（保持/轻微改善）。从零 2 万 iter 直接学单策略在已做实验里会落入三轮/歪头等局部最优，反而不稳定。

### 5.3 复现依赖文件
| 文件 | 作用 |
|---|---|
| `logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_single_hybrid/model_0.pt` | 单策略 warmstart（必需；由 `bc_r2.pt` 改写 iter=0、σ=0.08） |
| `logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_single_hybrid/bc_r0..r3.pt` | 蒸馏各轮备份（可选） |
| `logs/rsl_rl_ppo/CyberDuckStandUpFlat/2026-12-16_05-34-06_mujoco/model_18000.pt` | 混合教师中的恢复策略 v26（蒸馏来源） |
| `logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_stand_s03/model_1499.pt` | 混合教师中的站姿策略（蒸馏来源） |

---

## 6. 关键经验与踩坑记录

1. **FK 贴地是前提**：固定 root z 随机翻转必然穿地/弹飞；`CyberDuckFallenReset` 必须按最低 geom 贴地。
2. **评估先修口径**：先 warm-up `env.reset()`，再 `env.rng.manual_seed(seed)`，再 reset；`qe/drift/wheels` 必须在自动 reset 前采样。否则所有对比结论都不可信。
3. **动作饱和死区**：raw action 超过 ctrlrange 或关节限位后物理奖励无梯度；惩罚权重再大也拉不回。`head_roll` 用动作项锁 HOME 解决；右腿 hip_yaw/roll 饱和用门控/蒸馏绕开。
4. **rsl_rl adaptive LR 读 config**：续训低学习率必须显式写 `algo.algorithm.learning_rate: 3.0e-5`，不能依赖 checkpoint 里的 lr；同时 σ 重置小（0.08）避免高熵打翻平衡。
5. **reward shaping 位置与尺度**：`posture_std` 过小/约束过强会让策略选择躺平；`position_drift` 用 std 0.50 保证远距离有梯度；轮速/垂直速度/漂移惩罚要温柔但持续，从 v21 起是逐步加、低 lr 加，不然后期推倒策略。
6. **蒸馏后必须逐轮评估**：DAgger 轮次不是单调变好（r2 best，r3 变差），选最佳 checkpoint 并保留备份；写入 checkpoint 时注意 `obs_normalizer` 形状必需 `(1,59)`、`count` 标量，否则 rsl_rl strict load 报 size mismatch。
7. **warmstart 来源清楚**：本任务单策略 warmstart 是离线蒸馏 checkpoint，不是“从零随机初始化”；异地复现需连同 `warmstart_single_hybrid/model_0.pt` 一起带。

---

## 7. 已知限制

- 起身翻正过程平均仍产生 ~0.26–0.29 m 水平位移（p95 0.51–0.60 m），站起后基本不动（`vxy≈0.03–0.04 m/s`, `ws≈1.1–1.3 rad/s`）；这是当前单策略与混合教师共同的残差。
- 单策略由混合教师蒸馏而来，四轮接触 `0.96–0.98` 略低于门控教师的 `0.996–0.997`，`qe` 0.035–0.075 略高于 0.025。
- 全部结果在 MuJoCo 仿真验证；真机需标定踝轮速度/同步带/伺服延迟，并保留倾角与轮速保护。
- 任务的 2000 iter 微调结果尚未在本次会话中完整跑完最终评估（按用户要求先出文档、暂不训练）；warmstart 本身 4 seed 已验证达标。正式使用前建议完整跑一次并评估最后 checkpoint。

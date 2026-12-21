# RoboParty Lab 研究体系与 UFO 通用人形控制框架分析报告

> 调研日期：2026-12-21  
> 信息源：`https://lab.roboparty.com/`、UFO 项目页 `https://roboparty.github.io/UFO/`、仓库 `https://github.com/Roboparty/UFO`（本地只读克隆 `/tmp/ufo_ref`，commit `f88ada1`，2026-11-23，57 个 Python 文件约 16,259 行）、UFO 文档 `docs/ARCHITECTURE.md`、`docs/TRAIN_INFERENCE.md`、`docs/ROBOT_ADAPTATION.md`、`README.md`/`README_zh-CN.md` 及源码。

## 0. 执行摘要

1. RoboParty Lab 以 **Party OS** 组织研究栈：System0（动态运动与跟踪）、System1（表征学习/对齐与组合）、Infra（Real2Sim2Real、数据与部署），围绕人形全身控制形成全栈开源体系。
2. **UFO 是其通用无监督强化学习框架**，定位为“Beyond FB”：以 BFM-Zero 的 FB-CPR-Aux 为基线，同时支持自研的 TeCH 表示；基于 mjlab，支持 G1 / RP1.3 / RPO、多卡训练、tracking / reward / goal 三种推理、ONNX 导出和真机遥操作。
3. UFO 的“通用化”包含三层：**算法可插拔**（FB / TeCH 共用训练与推理 runtime）、**机器人适配工程化**（RobotTrainingSpec YAML + 自动检查/数据导入工具）、**单机器人内的多技能/多 prompt 基础模型**（latent `z` 提示）。它**不是**一个权重跨机器人共享的跨形态策略：动作数据、checkpoint 和 ONNX 均绑定具体机器人。
4. UFO 的 FB 基线相对原始 BFM-Zero 的关键改动包括：默认 **1024 宽 × 6 层 residual**、**shared critic trunk**（判别器奖励与 aux 惩罚共享主干、独立输出头）、BF16/多卡分布式、数据 manifest 与多数据集混合、接触力方向/重置边界修复，以及机器人感知的 ONNX/deploy 导出。
5. **TeCH** 通过对比式“时间距离”目标学习 goal encoder：在 latent 空间中，当前状态到目标状态的距离编码时间可达性；用该 latent 距离的进展作为 RL 奖励（`||z_g − z_cur|| − ||z_g − z_next||`），并叠加判别器奖励与 aux 惩罚。TeCH 目前仅支持 tracking / goal 推理，不支持 reward inference；RP1 TeCH 尚未做真机验证，RPO TeCH 未验证。
6. 公开结果（README 2026-10-15）：8×H20、BF16、1024 宽 + shared critic、每 GPU 1024 环境、全局 192M 环境步，G1 约 4 h 45 min（12,440 global env-FPS，EMD 0.6655），RP1 约 4 h 48 min（EMD 0.7139）。这些是跨代码版本的历史实验，README 明确说明不是受控消融；项目页“优于 BFM-Zero”的口径没有给出逐项数值对比。
7. 对我方的直接启示：可在现有 pi_plus BFM/FB-CPR-Aux 移植中借鉴 **shared critic trunk**、**10 s 训练 clips + 完整 motions 用于评估**的数据分层、manifest 权重混合、机器人配置/YAML 抽象与 ONNX/deploy 元数据；TeCH 可作为后续研究对照；本地单机（M4/MPS）无法复现 8 卡 192M 步规模，只能做流程验证与小规模实验。

## 1. 官网研究全景

### 1.1 Party OS 三层结构

- **System0 — 动态 + Tracking**：高动态全身运动与动作跟踪，强调跟踪精度、鲁棒性、接触/力、地形与动作泛化。
- **System1 — 表征学习 / 对齐 + 组合**：学习统一技能表征，使技能与任务对齐，再通过 Primitive & Composition 组合复杂行为。
- **Infra — Real2Sim2Real / Agent Work / 数据与部署**：动作重定向、仿真场景、数据工具与部署。

### 1.2 项目地图

#### System0

| 项目 | 官网定位/要点 |
|---|---|
| **UFO** | 面向人形控制的通用无监督 RL 框架，打造更强的 BFM；开源、打通训练到真机部署，支持 TeCH、数据混合、遥操作 |
| **PartyMimic** | 全开源全身动作跟踪策略；单张 RTX 4090（24 GB）28 分钟学约 41 小时多样化动作；G1/RP1 上对比方法中跟踪误差最低 |
| **MimicLite** | 全开源监督学习框架，高动态运动跟踪与低延迟遥操作；8×RTX 4090、约 3 小时训练 |
| **I-BFM** | 人形–物体交互行为基础模型；同一策略无监督学习搬箱、推箱、踢箱，无需逐任务重训 |
| **P-BFM** | 跨地形全身控制的感知型 BFM；融合深度感知、动作参考与控制指令，单一策略可零样本迁移实机 |
| **PredActor** | 人形扩散控制策略，同时预测全身状态与关节动作，无需独立跟踪器；Jetson Orin NX 50 Hz 运行 |

#### System1

| 项目 | 官网定位/要点 |
|---|---|
| **SADL** | 从几何视角分析表征坍缩的“供需关系”；供需损失仅在编码器能提供的表征差异不足时施加约束；LeWM/INTACT 上 10 个种子表征坍缩率 50% → 0%，不增加参数 |
| **INTACT** | 让世界模型不再“盲搜”，由意图直接生成动作；将离线轨迹转化为可部署的意图–动作接口；4 项 LeWM 任务零候选搜索平均成功率 95.33%，规划延迟约为 CEM 的 1/300 |

#### Infra

| 项目 | 官网定位/要点 |
|---|---|
| **Human-Humanoid Tools** | 约 30 秒完成复杂全身动作重定向；支持不同人形结构、批量处理和机器人间动作迁移 |
| **RoboHome** | 从真实户型图生成保持家具原始尺寸、可交互的全屋 Isaac Sim 场景；60 次尝试保存 55 个场景，物体碰撞率 0.2%，房间可达率 97.7% |

### 1.3 体系观察

- System0 的多个项目共享“人形全身控制 + 动作数据 + latent/策略”的研究基底，分别覆盖无监督技能空间（UFO）、高保真跟踪（PartyMimic/MimicLite）、交互（I-BFM）、感知地形（P-BFM）和生成式控制（PredActor）。
- System1 提供表征学习与组合方法（SADL、INTACT），Infra 提供数据重定向、场景和部署支撑，形成“算法—表征—数据—真机”的闭环。
- UFO 在这个体系中承担“行为基础模型/无监督 RL 底座”的角色。

## 2. UFO 项目概述

### 2.1 定位与产品形态

- 名称：**UFO: A General Unsupervised Reinforcement Learning Framework for Humanoid Control**
- 目标：降低人形无监督 RL 的研究与工程门槛；统一训练基础设施、数据管线、算法研究和推理部署。
- 支持机器人：Unitree G1（29 DoF）、RoboParty RP1.3（24 DoF）、RPO（23 DoF），并支持通过 `--robot-config` 自定义机器人（需已重定向动作数据）。
- 支持算法：FB-CPR-Aux（`--agent fb`）与 TeCH（`--agent tech`）；G1/RP1 同时支持两者，RPO 发布基线使用 FB。
- 生态：mjlab 后端（MuJoCo Warp 体系）、多 GPU 训练、tracking/reward/goal 推理、ONNX 导出、G1 真机部署分支及 `roboparty_deploy`（RP1）。
- 许可：**CC BY-NC 4.0（非商业研究）**；需要 Linux + CUDA 12.8（PyTorch 2.7.1/NCCL 2.26.5），不面向本地 macOS/CPU 训练。
- 与 BFM-Zero 关系：项目页与代码均把 BFM-Zero 的 FB 表示作为经典基线；“Beyond FB”体现为多表示研究框架与自研 TeCH；训练/推理接口覆盖 BFM-Zero 的 tracking/goal/reward 模式并扩展机器人适配与部署。

### 2.2 仓库结构

`ufo/` 约 16k 行，按职责分层：

| 目录 | 职责 |
|---|---|
| `ufo/agents/` | `common/`（网络、输入过滤、obs normalizer、buffer storage、checkpoint、execution）+ `fb_cpr_aux/` + `tech/`；每种算法独立拥有 model/loss/optimizer/update 顺序 |
| `ufo/training/` | `trainer.py`（prepare → save/evaluate → collect → update → log）、`distributed.py`（分桶 all-reduce、同步 buffer）、`evaluation.py`（跨 rank 分片跟踪评估）、`logging.py`、`config.py` |
| `ufo/envs/` | 任务解析、mjlab 场景构建、状态/重置/动作映射、历史与观测 kernel、奖励 kernel、执行器/接触、向量环境封装 |
| `ufo/motion/` | 动作格式读取与校验、manifest/缓存、MotionLib、机器人 FK、参考观测与专家轨迹 |
| `ufo/inference/` | tracking / goal / reward 推理与离线 reward relabel，共用 `runtime.py` |
| `ufo/tools/` | 机器人配置与 XML/URDF 检查、数据 manifest 构建、MAE 评估、ONNX 导出 |
| `configs/` | `env.yaml`、`robots/{g1_29dof,rp1_3,rpo}.yaml`、数据 manifest 示例 |

设计原则强调单一职责与显式契约：唯一 MotionLib、唯一机器人 FK、唯一配置解析、配置未知/废弃字段 fail closed、算法间不互相继承、机器人差异保留在 YAML 中。

## 3. UFO 系统架构与训练基础设施

### 3.1 环境与任务抽象

- **mjlab 后端**：相比原 BFM-Zero 的 HumanoidVerse/Isaac Sim 更轻；支持多卡；UFO 封装 `MJLabEnvConfig`，关闭 mjlab 自带 auto-reset，由单一 `reset_idx` 入口完成 mjlab reset、动作状态写入、动作/历史清零和状态刷新，确保终止 transition 的 reward 在物理 reset 前被采集。
- **机器人配置 RobotTrainingSpec**（`configs/robots/*.yaml`）：
  - 基础：XML 路径、base body、四元数顺序、坐标系；
  - 控制关节/feet/hands/key_bodies、contact/undesired contact 语义、左右踝关节、躯干名称；
  - `training.control`：动作 scale、归一化、clip、PD 增益/阻尼、effort/velocity 限幅；
  - `training.init_state`、`task_overrides`、`motion_extensions`（如 G1 的头部扩展 body）、奖励/DR 覆盖、FB agent 的 aux reward 覆盖；
  - 机器人配置还决定动作维度、观测 dim 与部署元数据。
- **数据管线**：
  - 支持 `robot_state_csv`（root XYZ + 四元数 XYZW + 控制关节）、`robot_state_npz`、`ufo_pkl`；
  - `motion_data inspect/build` 校验形状/有限值/关节名/FPS，生成 manifest、完整推理数据和裁剪后的训练数据；
  - 训练默认使用 10 s clipped 数据，完整 motions 保留给 goal/tracking 推理；
  - G1：40 条动作；RP1：55 条完整动作 + 1166 个训练 clip；RPO：56 条 + 1168 个 clip；均为 50 Hz，机器人布局不同，**数据不能直接跨机器人混用**；
  - 多数据源支持权重混合（`data_mix_weights` / manifest），用于新技能注入同时保持通用行为分布。
- **观测与奖励**：
  - `state`（关节位置/速度、投影重力、局部基座角速度等）+ `privileged_state`（`max_local_self`）+ `last_action` + `history_actor`；字典 key 由 input filter 选择；
  - 历史默认 4 帧，`history_oldest_first` 可由机器人配置区分（G1 newest-first，RP1 oldest-first）；观测噪声与缩放沿用 BFM-Zero 体系；
  - 环境标量奖励与 agent 的 aux 惩罚是两套独立消费者，互不覆盖；
  - 修正接触力方向：统一为“作用在机器人身上的力”（支撑脚地面反力向上），修正 `penalty_feet_ori` 等以正 Z 为 gate 的项。

### 3.2 训练流程与分布式

- 入口 `python -m ufo.train` 或 `./run_train.sh`；默认每 GPU 1024 环境、全局 192M 步、batch 1024、`update_agent_every` 1024、FB 每次 16 次 agent update、seed 10240、`buffer_size` 每 GPU 5.12M；
- 默认 FB 以 1024 环境/GPU 多卡并行；训练按“全局环境步”记账，checkpoint 默认每 3.2M 全局步、rank0 完整 replay 快照每 16M 全局步；`SAVE_AND_STOP` 可在下一个边界协调所有 rank 保存；
- 多卡：各 rank 独立环境与 replay 分片；梯度分桶 all-reduce；buffers 同步；检查点/optimizer/计数器显式恢复，world size 不一致不可恢复；replay 需各 rank 分片匹配才恢复，否则仅恢复权重并重新预热 replay；
- 训练中跟踪评估：每 rank 处理分片 motion ID，rank 0 聚合；评估关闭观测噪声但保留物理和 DR；评估结果还用于 replay 专家采样优先级（prioritization `exp` 等）；
- 训练循环可插拔算法：`agent` 通过 config 构建，不共享继承；TeCH 的 pretrain 阶段在 trainer/agent 内处理。

## 4. 算法分析

### 4.1 FB-CPR-Aux（`--agent fb`）

**基本框架（继承自 BFM-Zero / HumanoidVerse 路线）**：
- 前向表示 `F(s, a, z)`、后向表示 `B(s)`、actor `π(a|s,z)`、判别器 `D(s,z)`、critic 与 aux critic；
- `z` 为 256 维球面投影 latent；
- FB 一致性损失 + 正交损失；判别器 WGAN-GP 奖励指导 critic；aux critic 拟合安全/平滑罚项；actor 结合 Q_FB、Q_disc、Q_aux；
- `z` 混合：20% goal 编码、60% 专家轨迹编码（seq_length=8 平均）、20% 随机球面；relabel 0.8；50% 环境做专家轨迹 rollout；
- 推理支持 tracking / goal / reward（reward inference 由 `reward_inference(next_obs, reward)` 加权 B 特征并投影，且需要 rank-0 replay 数据）。

**UFO 的关键改进**：
1. **Default 网络与共享 critic**
   - 默认 `actor/F/critic` 隐宽 **1024**、6 层 residual；`--network-width` 支持 1024/1536/2048；
   - 默认 `shared_critic=True`：`SharedCritic` 让判别器奖励 Q 与 aux Q 共享 input filter、嵌入层和 residual trunk，仅保留独立输出头；一个 optimizer 更新共享 trunk，必要时可 `--no-shared-critic` 退回独立 critic；
   - 相对独立两份大 critic，参数/计算明显下降，同时保持两类奖励头独立，利于 8 卡和 BF16 扩展。
2. **训练配置默认值**
   - G1/RP1/RPO 默认全局 192M/384M/768M 步（不同机器人预算），G1 seed 4728，RP1/RPO seed 52；
   - `lr_f=3e-4`、`lr_b=1e-5`、`lr_actor/critic=3e-4`、`lr_discriminator=1e-5`、`lr_aux_critic=3e-4`；`ortho_coef=100`、`reg_coeff=0.05`、`reg_coeff_aux=0.02`、`discount=0.98`、`fb_target_tau=0.01`、`critic_target_tau=0.005`；
   - G1 FB 默认 FP32 + TF32，RP1/RPO FB 默认 BF16（参数/损失 FP32）；训练实验还使用 `--smoke` 启动检查。
3. **推理行为**
   - UFO 的 `FBcprAuxModel.tracking_inference` 对每帧独立 `project(B(obs))`（不做时间窗口平均），与旧 BFM-Zero 的滑窗平均不同；goal 推理用 `B(goal)`；reward 推理用 replay 状态和奖励加权求和；
   - ONNX 导出感知 robot config、obs 顺序/缩放、history 顺序、默认关节角、增益与动作缩放，并写 `.meta.json` 与 `.deploy.yaml`。
4. **奖励/DR 工程修正**
   - 扩展域随机：push robots（1–3 s，xy ±0.5 m/s、角速度 ±0.5 rad/s）、base CoM ±0.02、link mass 0.95–1.05、摩擦 0.5–1.25、默认 DOF 偏置 ±0.02；
   - 最新新闻提到新 reward 用“身体冲击惩罚”替代非期望接触惩罚、滑移惩罚权重改为 -4、新增脚部绊倒惩罚 -2（历史实验，非受控消融）；
   - 高动态技能注入（如侧手翻）用 `--cartwheel-aux-safe` 削减不适用的 aux 惩罚并调整 reward scales，避免新技能破坏通用动作分布。

### 4.2 TeCH（`--agent tech`）

**目标**：学习一个 latent 空间，使隐空间距离反映“时间可达性/时间距离”，用统一的时间进度奖励驱动 goal-conditioned policy。

**网络**：
- `goal_encoder`（结构与 backward 类似，输入 state + privileged_state）输出 `z`；
- `actor(obs, z)`、`critic(obs, z, action)`、独立 `aux_critic`、独立 `discriminator`；
- `z_geometry` 支持 `hypersphere`（默认，`sqrt(d)` 归一化）和 `poincare_ball`（`radius·tanh(||z||/radius)·z/||z||`）。

**分阶段训练**：
1. **Temporal embedding 预训练**（默认 `use_tech_pretrain=True`，前 `tech_pretrain_env_steps=200000` 环境步只训练 goal encoder）：
   - 对 `phi_x=φ(s)`、`phi_y=φ(s')`、`phi_g=φ(rolled goal)` 计算；
   - 时间距离项：`softplus(tech_softplus_scale − ||φ_x − φ_g||, beta=tech_softplus_beta)`（默认 scale=500、beta=0.01），推动当前到目标在 latent 中保持大距离/时间区分；
   - 局部一致性约束：`cst_penalty = clamp(1 − mean((φ_y − φ_x)²), max=dual_slack)`（slack=1），配合可学习对偶乘子 `dual_lam`（log 参数化，初值 3000，lr=4e-5），分别更新 encoder 和对偶变量；可选 `freeze_goal_encoder_after_pretrain`；
   - RL 阶段仍可继续做 `tech_te_during_rl`。
2. **RL 阶段**：
   - `z` 混合 20% goal / 60% expert / 20% random，relabel_ratio=0.4，`update_z_every_step=10`（FB 为 100）；
   - 任务奖励：`tech_reward = ||z_goal − z_cur|| − ||z_goal − z_next||`（latent 中朝目标的时间进度），`total_reward = tech_reward + 0.5 × disc_reward`；
   - critic 拟合 total_reward，aux critic 拟合 aux 惩罚；actor 更新 `−Q_critic − 0.03·|Q|·disc_reward − 0.01·|Q|·Q_aux`（`reg_coeff_disc=0.03`、`reg_coeff_aux=0.01`，`scale_reg=True`）；
   - 小学习率：goal encoder `8e-7`、actor/critic `5e-5`、discriminator `2e-6`、aux critic `2e-5`；每次触发 128 次 agent update（FB 为 16）；batch 1024、seq_length 8、discount 0.98；
   - 推理：`goal_inference` / `tracking_inference` 都用 goal encoder 编码；**不支持 reward inference**。

**FB 与 TeCH 对比**：

| 维度 | FB-CPR-Aux | TeCH |
|---|---|---|
| 核心表示 | Forward/Backward 映射，线性奖励分解 `Q_z = F·z` | 对比式时间距离 goal encoder，latent 距离表达时间可达性 |
| 预训练 | 无单独预训练 | 20 万步 temporal embedding 预训练 + 对偶约束 |
| 奖励 | 判别器奖励 + aux 惩罚 + FB 内在 Q | latent 时间进度奖励 + 判别器奖励 + aux 惩罚 |
| 推理能力 | tracking / goal / reward | tracking / goal（无 reward） |
| 实践成熟度 | 主基线，G1 真机 policy 已发布 | 较新；RP1 未做真机验证，RPO 未验证 |
| 适合场景 | 通用 BFM、reward prompt、reward inference | 研究时间距离/目标推进表示、目标条件鲁棒控制 |

### 4.3 公开结果与口径核查

README（2026-10-15）公布的历史实验均是 **8×NVIDIA H20、BF16、1024 宽 + shared critic、每 GPU 1024 环境、batch 1024、6 层 residual、每次 rollout step 16 次 agent update，名义 1.92 亿环境步，实际 191,995,904 步**：

| 实验 | 全局 FPS | 最后 EMD ↓ | 完成 1.92 亿步耗时 |
|---|---:|---:|---:|
| G1：原 DR + 原 reward | 12,440 | 0.6655 | 4 h 45 min |
| G1：扩展 DR + 原 reward | 12,467 | 0.7406 | ≈4 h 51 min |
| G1：扩展 DR + 新 reward | 12,217 | 0.7554 | 4 h 55 min |
| RP1：基准 | 12,485 | 0.7139 | 4 h 48 min |

- EMD 取最后一次周期跟踪评估（G1 在 188,981,248 步评估 862 clips；RP1 在 190,054,400 步评估 902 clips），不是最终 checkpoint 重评；FPS 是最后 20 条 FPS 日志的中位数，不是全程吞吐；
- G1 三组跨代码修改（扩展 DR/新 reward 等），**不是严格受控消融**；原 DR 实验早于 reset 边界修复；
- 项目页还宣称：8×RTX 4090 不到 12 小时完成 BFM-Zero 训练、8×H200 约 6–8 小时且性能优于 BFM-Zero；但页面没有给出与 BFM-Zero 的逐项数值曲线，README 也未提供直接对照；
- 许可/部署限制：UFO 为 CC BY-NC 4.0；G1 真机部署有独立分支，RP1 需使用 `roboparty_deploy`；RP1 TeCH 未真机测试，RPO TeCH 未验证；reward inference 仅 FB 且需要 rank-0 replay。

## 5. “通用化”设计拆解

### 5.1 真正通用的部分

1. **算法层可插拔**：`agents/` 按 `fb_cpr_aux`、`tech` 独立组织，共用环境、训练器、分布式、motion、推理框架；新 behavior representation 可作为独立 agent 接入，不改其他模块。
2. **机器人层框架复用**：RobotTrainingSpec YAML + 自动 XML/URDF 检查 + 数据 manifest/缓存 + ONNX robot-aware 导出，使新机器人迁移主要变成“填配置 + 准备重定向动作数据 + 校验”。
3. **单机器人内任务通用**：无监督 RL 训练 latent `z`，一个策略支持 tracking / goal（FB 还支持 reward）多种 prompt，无需为每个下游任务重新训练；数据混合支持注入新技能。
4. **工程全栈**：mjlab 轻量仿真、多卡训练、checkpoint/replay 恢复、跨 rank 评估与优先级、真机部署/遥操作，强调可复现与可扩展。

### 5.2 通用化的边界

- **不是跨机器人共享策略**：文档明确不同机器人动作数据不能直接混用；ONNX/checkpoint 与机器人动作/观测维度绑定；自定义机器人需要人工审核语义、增益、初始状态与奖励；自动生成工具只生成草稿。
- **不是任意新技能自动涌现**：技能空间仍受训练动作分布与数据混合覆盖影响；注入新技能需要固定比例混采与奖励/aux 调整（侧手翻示例）；TeCH 对目标编码质量和对偶约束、预训练步数敏感。
- **TeCH 能力不完整**：无 reward inference；部分机器人/场景未经真机验证；FB 仍是发布基线和真机验证主力。
- **宣传口径需谨慎**：README 自身提示历史实验跨代码版本、不是受控消融；项目页的“优于 BFM-Zero/2–3 小时”等表述未附数值对照。

## 6. 值得借鉴的工程实践

- **经验/结果驱动**：按全局环境步统一 FPS、checkpoint、eval、buffer 记账；smoke 模式、配置未知字段 fail closed、历史 checkpoint 不静默迁移。
- **数据/配置单一来源**：manifest 校验 SHA/形状/FPS，训练 clips 与推理完整 motions 分离，机器人配置与动作数据绑定，防止数据错配。
- **恢复语义清晰**：checkpoint 与 replay 分片明确一致条件；resume 不覆写原 agent 配置；`SAVE_AND_STOP` 协调所有 rank。
- **接触力/重置边界修复**：说明物理语义（接触力方向）会直接改变奖励行为，而不仅是日志。
- **部署导出**：ONNX 同时写 meta 与 deploy YAML（观测顺序、历史顺序、默认姿态、增益、动作 scale），并校验哈希，避免“导出成功但部署错位”。

## 7. 对 UniLab / pi_plus / BFM 移植的启示

1. **Shared critic trunk**：我们现有 BFM 移植中 critic 与 aux critic 是两个独立网络；采用共享 residual trunk + 双 head 可降低 MPS/GPU 开销，同时保持两类 Q 独立 head；这是最容易落地的结构优化。
2. **数据分层**：UFO/BFM-Zero 训练使用 **10 s clipped motions**，评估/推理用完整 motions；我们最近把 SuperMimic 训练 episode 提到 2000 步（40 s）与这一惯例不同。建议在 pi_plus 上建立 10 s 训练 clip 集（按 manifest 权重混合）与完整动作推理集两套数据，可同时改善训练稳定性与评估口径一致性。
3. **默认网络/超参**：UFO FB 默认 1024 宽 × 6 层 + z256 + shared critic，l 约 3e-4、一次触发 16 updates、batch 1024、buffer 5.12M/GPU；我们本地 BFM/SuperMimic 配置远小于该规模，且 MPS 只能用 Adam、无 BF16/CUDA graph/多卡，因此本机结果不能代表默认配方上限。
4. **多卡与数据集规模**：192M 步 / 8 GPU 级别的完整训练需 Linux + NVIDIA GPU + mjlab/CUDA；本机 2048 envs 10 小时约 50–60M 环境步且网络更小，适合冒烟、稳定性和中小规模效果验证，不适合追求“全 117 段通过”。
5. **TeCH 作为研究对照**：如果论文需要比较不同 behavior representation，可在 UniLab 中将 TeCH 的 goal-encoder + temporal-distance pretraining + latent progress reward 作为独立 agent 接入；但需接受它不支持 reward inference、预训练/对偶约束和调参成本较高。
6. **机器人配置与部署元数据**：可把 pi_plus 的 XML、关节/刚体语义、增益、动作缩放、历史顺序、默认姿态整理成类似 RobotTrainingSpec 的 YAML；导出 ONNX 时同步保存 `.meta.json`/`.deploy.yaml`，为后续真机部署与 ONNX 验证做准备。
7. **奖励/DR 细节**：可参考 UFO 的扩展 DR（push、link mass、CoM、摩擦、默认 DOF 偏置）、接触力方向约定、高动态技能注入时的 aux 安全配置，但要针对 pi_plus 的 22 DoF/质量/力矩限制重新标定。

## 8. 结论

RoboParty Lab 的 UFO 是目前较少见的把“无监督行为基础模型”从算法研究推进到**多机器人、多卡训练、推理、ONNX 与真机部署一体化**的开源工程。它最值得学习的是：
- 用统一 latent 表示支撑多 prompt 的 behavior foundation model 思路（FB 与 TeCH 两条路线）；
- 算法/环境/机器人配置/数据/部署的分层解耦；
- 以 10 s clips 训练、完整动作推理、共享 critic、多卡分布式和严格 checkpoint/数据契约保证工程可复现性。

但它的“通用”应理解为**通用训练框架 + 单机器人内的通用技能表示**，而不是跨形态单策略；同时 TeCH、奖励版本与性能对比仍处于快速迭代阶段，部分宣传口径缺少受控对照。对我方 pi_plus + UniLab 移植而言，短期最值得引入的是 shared critic、10 s 训练 clip/manifest 体系、机器人配置与 ONNX 部署元数据；中长期可在 GPU 服务器上按完整规模训练并用 TeCH 做算法对照。

## 参考链接

- RoboParty Lab：https://lab.roboparty.com/ ；UFO 项目页：https://lab.roboparty.com/zh/projects/ufo
- UFO 项目主页：https://roboparty.github.io/UFO/ ；视频：https://youtu.be/uJPcLdn9sNA ；PDF：https://roboparty.github.io/UFO/assets/UFO.pdf
- UFO GitHub：https://github.com/Roboparty/UFO （本地克隆 commit `f88ada1`）
- UFO 文档：`docs/ARCHITECTURE.md`、`docs/TRAIN_INFERENCE.md`、`docs/ROBOT_ADAPTATION.md`
- UFO 训练数据：https://huggingface.co/datasets/xuewang/UFO-MotionData
- 已发布 G1 policy：https://huggingface.co/xuewang/ufo-g1-policy
- G1 部署分支：https://github.com/Roboparty/UFO/tree/deploy ；RP1 部署：https://github.com/Roboparty/roboparty_deploy

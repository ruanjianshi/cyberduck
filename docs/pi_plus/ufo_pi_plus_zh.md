# pi_plus 的 UFO（RoboParty 多设计）移植说明

本目录（`src/unilab/tasks/UFO/`）把 RoboParty Lab 的 UFO 行为基础模型框架移植到
UniLab 的 pi_plus 22-DOF 人形机器人上，并把原先集中在 BFM-Zero 单体实现里的代码
重构为 **共享环境/观测/训练栈 + 可插拔算法设计** 的结构：

- 共享核心：`robot.py`、`obs.py`、`networks.py`、`expert_data.py`、`buffers.py`、
  `manager_terms.py`、`env.py`、`config_utils.py`、`config.py`、`trainer.py`、
  `evaluate.py`
- 算法设计：`algorithms/`
  - `fb_cpr_aux.py`：UFO 基线 FB-CPR-Aux
  - `tech.py`：UFO TeCH（Temporal Distance）
  - `ibfm.py`：I-BFM（FB-CPR-Aux + LOGO hindsight 目标）
  - `pbfm.py`：P-BFM 感知设计组件（Depth CNN-GRU、DirectDepthActor、ERI/heading/velocity context）
- 任务注册：`registry.py` 注册 `PiPlusUFO`（`mujoco`/`mjwarp`/`motrix`）
- Hydra 配置：`src/unilab/conf/ufo/`
- 训练入口：`src/unilab/scripts/train_ufo.py`（CLI 名称 `ufo`）

上游 BFM-Zero / UFO / I-BFM / P-BFM 均为 CC BY-NC 4.0（仅研究/非商业用途）；本
移植用于论文研究，保留上游算法与配置语义，代码按 UniLab Manager-Based 运行时
和 pi_plus 资产重写。

## 1. 机器人、观测与动作契约

| 项目 | pi_plus UFO |
|---|---|
| 关节 | 22 DOF：20 个四肢关节 + `head_yaw_joint`、`head_pitch_joint`；手腕固定 |
| MuJoCo 刚体 | 25 个（含根 `base_link`，不含 world） |
| 状态 `state` | 50 = `dof_pos_rel(22) + dof_vel(22) + projected_gravity(3) + base_ang_vel(3)` |
| 特权状态 `privileged_state` | 373 = `15 * 25 - 2`（根高度 + 所有刚体 heading-local 位置、tangent/norm 6D 旋转、局部线/角速度） |
| `last_action` | 22，归一化后的上一动作 |
| `history_actor` | 4 帧 × 72 = 288（按 key 排序：actions, base_ang_vel, dof_pos, dof_vel, projected_gravity） |
| 噪声 | dof_pos 0.01、dof_vel 0.5、gravity 0.05、base_ang_vel 0.2（`BASE_ANG_VEL_OBS_SCALE = 1.0`，对齐 UFO 默认；旧 BFM-Zero 代码为 0.25） |
| 动作 | 策略动作 22 维 [-1,1] → normalize 到 [-5,5]（clip 5）→ 关节目标偏移（`action_scale=0.25` 与 effort/kp 缩放） |
| 专家数据 | 117 段 pi_plus 参考动作（35 AMP + 77 GMR LAFAN1 + 5 BeyondMimic） |
| 观测归一化 | 每个 key 独立的 `BatchNorm1d(affine=False, momentum=0.01)`，允许 key 不匹配 |

## 2. 算法设计选择

通过 `algo.algorithm` 选择，默认 `fb`：

| `algo.algorithm` | Agent / Model | 状态 | 关键设计 |
|---|---|---|---|
| `fb`（别名 `fb_cpr_aux`） | `FBcprAuxAgent` / `FBcprAuxModel` | 可在 pi_plus 上完整训练/推理 | UFO FB-CPR-Aux 基线：`B(s)->z`、`F(s,a,z)`、actor、discriminator（WGAN-GP）、critic + aux critic；默认 **shared critic trunk**（共享 input filter/embedding/trunk，独立 `head_disc` / `head_aux`）；默认 1024 宽 × 6 层 residual；tracking 推理逐帧 `project(B(obs))`（不做滑窗平均）；reward 推理仅 FB 支持 |
| `tech` | `TeCHAgent` / `TeCHModel` | 可在 pi_plus 上完整训练，支持 tracking/goal 推理；**不支持 reward 推理** | goal encoder `phi(obs)`（输入 `state + privileged_state`）；训练前 `use_tech_pretrain` 200k env steps 的 temporal-distance softplus 目标 + 局部一致性 dual Lagrange 乘子（初始 3000、lr 4e-5、slack 1.0）；RL 奖励 = `||z_goal-z_cur|| - ||z_goal-z_next||` × `tech_reward_scale` + `0.5 * disc_reward`；z 混合 20% goal / 60% expert / 20% uniform，relabel 0.4，每 10 步更新 z；默认超参与 UFO `--agent tech` 对齐（goal encoder lr 8e-7、actor/critic 5e-5、disc 2e-6、aux critic 2e-5）；actor 目标 `-Q - 0.03 |Q| disc_reward - 0.01 |Q| Q_aux`；`z_geometry` 支持 `hypersphere` 与 `poincare_ball` |
| `ibfm` | `IBFMAgent`（继承 `FBcprAuxAgent`） | 可在 pi_plus 上训练 LOGO 变体（未来观测来自专家动作库） | I-BFM LOGO（Local-Goal Objective Geometry）：对同一轨迹采样 `t`、近未来 `t+1`、远未来 `t+H`（默认 H=8）；`q_local = project(B(s_{t+1}))`、`q_goal = project(B(s_{t+H}))`；分别调用未修改的 BFM native actor objective，按 local 4/7、goal 3/7 组合，并以 `ibfm_residual_coef=0.02` 作为基线目标的残差项加入；`ibfm_logo_enabled` 控制开关。pi_plus 平面任务暂未包含物体/接触交互状态；可通过 `replay_buffer["future_sampler"]` 接入带 object/contact 观测的交互任务 |
| `pbfm` | `PBFMDesign` 组件 | 组件已移植并测试；pi_plus 平面任务暂不能端到端训练 | 移植 P-BFM 的 `DepthEncoder`（8 帧 depth 共享 CNN 3 层卷积 + 2×4 池化 + GRU）、`DirectDepthActor`（残差 actor 融合 depth latent；可选从 proprio+depth latent 估计 yaw 系 3 维速度 `[vx,vy,yaw_rate]`）、heading/velocity context 工具（`heading_observation`、`velocity_observation`、`velocity_reward`、`temporal_reference_velocity`、heading 对齐/旋转）。完整 P-BFM 训练需要提供 `depth_image`（及 ERI heading/velocity command 观测）的感知任务环境；`build_agent("pbfm", ...)` 会给出明确的 `NotImplementedError` |

`algorithms/__init__.py` 提供 `ALGORITHM_NAMES`、`normalize_algorithm`、`build_agent`；
配置类 `UFOConfig`（`config.py`）提供 `model_config()` / `train_config()`，按
`algorithm` 返回 `FBModelConfig` + `FBCTrainConfig` 或 `TeCHTrainConfig`。

## 3. 目录结构

```
src/unilab/tasks/UFO/
├── __init__.py
├── algorithms/
│   ├── __init__.py          # 算法注册表与工厂
│   ├── fb_cpr_aux.py        # UFO FB-CPR-Aux（shared critic）
│   ├── tech.py              # UFO TeCH
│   ├── ibfm.py              # I-BFM LOGO
│   └── pbfm.py              # P-BFM 感知组件与上下文工具
├── robot.py                 # pi_plus 常量、动作缩放、aux reward 名称
├── obs.py                   # 观测构造、history、噪声
├── networks.py              # 网络模块（含 SharedCritic）
├── expert_data.py           # 117 段参考动作 -> expert 观测 + future sampler
├── buffers.py               # OnlineReplayBuffer / ZBuffer
├── manager_terms.py         # UFOCommand / UFOAction / 观测 / 奖励 / DR / timeout
├── env.py                   # make_ufo_env
├── registry.py              # 注册 PiPlusUFO
├── config.py                # UFOConfig 及各算法 train config
├── config_utils.py          # Hydra env override、资产路径解析
├── trainer.py               # UFOLearner（采集/更新/checkpoint/CSV）
└── evaluate.py              # tracking / goal / reward 推理与评估 CLI
```

旧版 `src/unilab/tasks/UFO/BFM-Zero/`、`conf/bfm_zero/`、`scripts/train_bfm_zero.py`、
`tests/tasks/test_bfm_zero_pi_plus.py` 已由本结构取代；任务名由 `PiPlusBFMZero`
改为 `PiPlusUFO`。

## 4. 使用方式

```bash
# 默认 FB-CPR-Aux 基线
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.num_envs=1024 training.device=cuda

# TeCH（自动使用 TeCHTrainConfig 默认超参与 pretrain）
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=tech algo.num_envs=1024 training.device=cuda

# I-BFM LOGO（残差系数可调）
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=ibfm algo.ibfm_residual_coef=0.02 training.device=cuda

# 本地 CPU 小规模 smoke 示例
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.num_envs=2 algo.iterations=4 training.device=cpu \
  algo.batch_size=4 algo.seq_length=2 algo.num_seed_steps=0 \
  algo.update_agent_every=1 algo.num_agent_updates=1
```

训练输出包含 `run_config.json`、`args.json`、`train_log.csv`、checkpoint
（`last.pt` 等）与 `summary.json`。checkpoint 保存 `design` 字段和完整
`config`/`agent` 状态；`unilab.tasks.UFO.trainer.load_ufo_agent` 会按 `design`
重建对应 Agent（FB / TeCH / I-BFM），因此评估与继续训练无需手工指定算法类。

评估/推理沿用 `evaluate.py` 的 tracking、goal、reward 三种模式；TeCH 的
`reward_z` 会显式抛出 `NotImplementedError`（与 UFO 的 TeCH 不提供 reward 推理
一致）。

## 5. 测试

```bash
PYTHONPATH=src uv run python -m pytest tests/tasks/test_ufo_pi_plus.py -q
```

测试覆盖：

- Hydra 配置、117 段动作清单、CLI `ufo` 路由与 `PiPlusUFO` 注册
- 观测维度契约（state 50 / privileged 373 / history 288 / `BASE_ANG_VEL_OBS_SCALE=1.0`）
- 算法配置选择（FB shared critic、TeCH 默认超参、I-BFM LOGO 系数、P-BFM 元数据）
- 合成数据上的 FB（shared/separate critic）更新 + inference + state 往返
- TeCH pretrain + RL 更新、Poincaré 投影、tracking/goal 推理与 reward 限制
- I-BFM LOGO 更新（`intact_local_loss` 等指标）
- P-BFM `DepthEncoder`、`DirectDepthActor`（含速度估计器）及 heading/velocity context 工具
- pi_plus 真实 MuJoCo 环境下 `fb` / `tech` / `ibfm` 的 env + learner 端到端 smoke 与
  checkpoint 重建

## 6. 已知边界与后续扩展

- **P-BFM 端到端训练**：需要带深度图（`depth_image` 8 帧历史）与 ERI 速度/转向
  指令观测的感知任务环境，以及地形/在线交互环境；当前 pi_plus 平面任务只有
  proprioceptive 观测，因此只移植并测试了模型与上下文工具，算法工厂对 `pbfm`
  给出明确提示。
- **I-BFM 交互观测**：完整 I-BFM 的物体交互（carry / push / kick box）还需要
  22D object-context 观测与接触/物体奖励环境；当前 `ibfm` 在 pi_plus 动作库上
  使用未来本体观测执行 LOGO 目标，并预留 `future_sampler` 接口接入物体/接触
  状态与交互回放轨迹。
- **多卡/BF16/ONNX 导出**：UFO 上游的分布式 bucket、BF16、ONNX `.meta.json`/
  `.deploy.yaml` 与真机遥操作未在本次 UniLab 移植中实现；本实现面向单机
  Torch/MuJoCo 训练与论文实验。
- **10 s clipped 训练数据**：UFO 上游训练使用 10 s clipped motions、评估/推理用
  完整 motions；本任务当前沿用 pi_plus 117 段完整参考动作与 `max_episode_steps`
  配置，后续可增加 clip 清单以对齐上游数据分层口径。

# UniLab 研究工作区

<p align="center">简体中文 | <a href="README.md">English</a></p>

本仓库是基于 **UniLab 1.6.6** 的机器人强化学习研究工作区。在保留 UniLab
契约驱动、Manager-Based 运行时的基础上，集成了本项目实际使用的机器人任务、
资产、算法、部署包、测试和文档：

- **CyberDuck V2** 运动/技能任务（站立、驱动、侧移、跌倒起身、前滚），包含
  PPO 训练与 ONNX 部署包；
- **高擎 Mini Pi Plus（pi_plus）** 22-DOF 人形机器人资产与 117 段参考动作库；
- **SuperMimic**（`PiPlusSuperMimic`）世界模型引导的模仿学习训练、评估与渲染；
- **UFO**（`PiPlusUFO`）多设计行为基础模型移植：FB-CPR-Aux、TeCH、
  I-BFM LOGO 以及 P-BFM 组件。

所有本地部署包都在 `deploy/` 下附带对应的预览视频。

## 仓库内容

| 路径 | 内容 |
|---|---|
| `src/unilab/` | UniLab 运行时、RL 栈、Manager-Based 任务实现 |
| `src/unilab/tasks/locomotion/cyberduck/` | CyberDuck V2 任务项、前滚/参考动作/对称性辅助 |
| `src/unilab/tasks/supermimic/` | SuperMimic 模型、learner、评估与渲染 |
| `src/unilab/tasks/UFO/` | UFO 共享核心与 `algorithms/{fb_cpr_aux,tech,ibfm,pbfm}.py` |
| `src/unilab/assets/robots/` | CyberDuck 与 pi_plus 的 XML/URDF 资产（大网格文件本地保存，已 gitignore） |
| `src/unilab/assets/motions/pi_plus/` | 117 段 pi_plus 参考动作清单（CSV/NPZ 本地保存，已 gitignore） |
| `src/unilab/conf/ppo/task/cyberduck_*` | CyberDuck Hydra 任务配置 |
| `src/unilab/conf/supermimic/` | SuperMimic 算法与 `pi_plus_supermimic` 任务配置 |
| `src/unilab/conf/ufo/` | UFO 算法与 `pi_plus_ufo` 任务配置 |
| `src/unilab/scripts/` | `train_supermimic.py`、`train_ufo.py` 等训练入口 |
| `scripts/` | 动作转换与 CyberDuck warmstart 工具 |
| `deploy/` | CyberDuck 部署包（ONNX、权重、runner、contract、预览视频） |
| `docs/` | 专题文档（`guides/`、`pi_plus/`、`cyberduck/`、`research/`）与 Sphinx 站点 |
| `tests/` | 任务、环境、资产与边界测试 |

## 任务与模型扩展

### CyberDuck V2

CyberDuck 是本实验室的轮腿双足机器人平台（踝部通过同步带驱动两个滚轮）。
已注册任务：

- `CyberDuckStandFlat`
- `CyberDuckDriveFlat`
- `CyberDuckSideStepFlat`
- `CyberDuckStandUpFlat`
- `CyberDuckRollFlat`

通过 UniLab CLI 使用 PPO 训练，例如：

```bash
uv run train --algo ppo --task cyberduck_roll_flat --sim mujoco
uv run train --algo ppo --task cyberduck_side_step_flat --sim mujoco
uv run train --algo ppo --task cyberduck_standup_flat --sim mujoco
```

任务契约、奖励设计、训练历程与实机限制见
[docs/cyberduck/cyberduck_tasks_zh.md](docs/cyberduck/cyberduck_tasks_zh.md)
以及 [docs/cyberduck/](docs/cyberduck/) 下的前滚/侧移/起身训练记录。

### pi_plus 与 SuperMimic

`pi_plus` 为高擎 Mini Pi Plus 22-DOF 人形机器人（20 个四肢关节 +
`head_yaw`/`head_pitch`，手腕固定）。参考动作库共 117 段（AMP 35 段、
GMR LAFAN1 77 段、BeyondMimic 5 段）。

- 资产与转换说明：[docs/pi_plus/pi_plus_asset_zh.md](docs/pi_plus/pi_plus_asset_zh.md)
- SuperMimic 任务、训练/评估/渲染：[docs/pi_plus/supermimic_pi_plus_zh.md](docs/pi_plus/supermimic_pi_plus_zh.md)

```bash
# CPU 小规模冒烟训练
uv run train --algo supermimic --task pi_plus_supermimic --sim mujoco \
  training.device=cpu algo.num_envs=2 algo.iterations=1 \
  algo.buffer_steps=64 algo.utd=1.0 algo.horizon=4 algo.z_dim=8 \
  "algo.wm_hidden=[32,32,32]" "algo.policy_hidden=[32,32,32]" \
  "algo.critic_hidden=[16,16]" algo.wm_window=2 algo.wm_batches=1 \
  algo.wm_batch=32 algo.pi_batch=32 algo.critic_epochs=1 \
  algo.critic_minibatches=1 algo.amp=none algo.compile=false \
  algo.critic_update=eager algo.wm_graph=false algo.policy_graph=false \
  algo.optimizer_graph=false algo.collect_graph=false \
  algo.stats_on_device=false algo.log_backend=none \
  env.commands.motion.compile=false

# 对最近一次 run 做全动作库评估
uv run eval --algo supermimic --task pi_plus_supermimic --sim mujoco --load-run -1
```

### UFO 多设计移植

`PiPlusUFO` 复用 pi_plus 的环境、观测契约与专家数据栈，通过
`algo.algorithm` 选择设计：

| 取值 | 设计 | 当前状态 |
|---|---|---|
| `fb`（`fb_cpr_aux`） | UFO FB-CPR-Aux 基线（默认 shared critic） | 可训练；支持 tracking / goal / reward 推理 |
| `tech` | TeCH 时序距离表示与 dual 预训练 | 可训练；支持 tracking / goal 推理，不支持 reward 推理 |
| `ibfm` | I-BFM LOGO hindsight actor 目标 | 可在 pi_plus 上训练；预留物体/接触交互任务扩展接口 |
| `pbfm` | P-BFM 深度编码器与 ERI/heading/velocity 组件 | 组件已移植；完整训练需要带深度观测的任务环境 |

```bash
# FB-CPR-Aux
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=fb algo.num_envs=1024 training.device=cuda

# TeCH
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=tech algo.num_envs=1024 training.device=cuda

# I-BFM LOGO
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=ibfm algo.num_envs=1024 training.device=cuda
```

观测/动作契约、算法细节、checkpoint 加载和当前限制见
[docs/pi_plus/ufo_pi_plus_zh.md](docs/pi_plus/ufo_pi_plus_zh.md)。

## 部署包与预览视频

`deploy/` 下每个部署目录都包含导出策略（`policy.onnx`、权重、runner、
`contract.json`、`README.md`）以及对应的 `preview.mp4` 预览视频：

- 前滚：`cyberduck_roll_policy_v1`、`cyberduck_roll_ppo_single`、
  `cyberduck_roll_ppo_v1/v2/v3`、`cyberduck_roll_v1`–`v6`（推荐 `v6`）
- 侧移：`cyberduck_side_step_v1`–`v6`（推荐 `v6`，含 3/4 侧视与正视）
- 起身：`cyberduck_standup_v1`（含俯卧/仰卧/左右侧卧四个姿态视频）

完整索引与视频直达链接见 [deploy/README.md](deploy/README.md)。
当前验证范围是 nominal MuJoCo，尚未完成真机验证；上机前请阅读各部署包的
`README.md` 与 `contract.json`。

## 文档

本地专题文档按主题分类：

- [docs/guides/](docs/guides/) — 强化学习技术手册、Torch × MuJoCo 接口、奖励审计、FlashSAC DP、RL Panel 需求
- [docs/pi_plus/](docs/pi_plus/) — pi_plus 资产、SuperMimic、UFO
- [docs/cyberduck/](docs/cyberduck/) — CyberDuck 任务总览、前滚/侧移/起身训练记录与问题分析
- [docs/research/](docs/research/) — RoboParty Lab / UFO 分析报告

总索引见 [docs/README.md](docs/README.md)；上游 UniLab 的 Sphinx 站点仍位于
[docs/sphinx/](docs/sphinx/)。

## 测试

```bash
# UFO pi_plus 任务与算法
uv run python -m pytest tests/tasks/test_ufo_pi_plus.py -q

# SuperMimic pi_plus 任务
uv run python -m pytest tests/tasks/test_supermimic_pi_plus.py -q

# CyberDuck 任务配置与运行测试
uv run python -m pytest tests/envs/locomotion/cyberduck/ -q
```

部分测试依赖本地机器人资产和转换后的动作文件，资产未就绪时会自动跳过；
资产来源见 pi_plus 和 CyberDuck 文档。

## 说明与限制

- 机器人网格资产 `assets/` 与 pi_plus 的 CSV/NPZ 动作文件因体积较大不纳入
  Git，训练/评估前需要在本地准备好。
- 本机 macOS 已用 CPU/MPS 做过小规模训练 smoke 验证；完整 SuperMimic/UFO
  实验建议在有 CUDA 的机器上运行。
- P-BFM 端到端训练需要提供 `depth_image` 与 ERI 指令观测的任务；I-BFM 的
  物体交互需要带物体/接触观测的任务扩展。
- UniLab 核心运行时为 Apache-2.0；移植的 BFM-Zero / UFO / I-BFM / P-BFM
  内容遵循上游 CC BY-NC 4.0，仅供研究与非商业用途，详见各文档及上游许可。

## 上游项目

本工作区基于 [UniLab](https://github.com/unilabsim/UniLab)（Apache-2.0，见
[LICENSE](LICENSE)），并包含本项目的 CyberDuck、SuperMimic 与 UFO 研究扩展。
上游文档：<https://unilabsim.github.io/UniLab-doc/>。

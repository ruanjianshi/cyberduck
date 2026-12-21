# UniLab Documentation

本目录分为两类文档：

- **专题文档（Markdown）**：按主题分在 `guides/`、`pi_plus/`、`cyberduck/`、`research/` 下；
- **Sphinx 站点文档**：统一在 [`docs/sphinx/`](sphinx/) 下，通过 Sphinx 构建并部署到
  <https://unilabsim.github.io/UniLab-doc/>。

## 专题文档

### 通用指南（`docs/guides/`）

| 文档 | 内容 |
|------|------|
| [强化学习技术手册](guides/rl_technical_guide_zh.md) | UniLab Manager-Based 运行时、采集/更新、时间模型、课程与 reset |
| [Torch × MuJoCo 接口手册](guides/torch_mujoco_interface_zh.md) | Torch 与 MuJoCo 物理/张量边界的函数级说明 |
| [奖励设计与审计手册](guides/reward_design_audit_zh.md) | 奖励约束、per-term 统计、消融与干涉检测 |
| [FlashSAC DP 执行约定](guides/flashsac_dp.md) | FlashSAC DP / CUDA Graph / 分布式执行约定 |
| [RL Panel 需求汇总](guides/rl_panel_requirements_zh.md) | UniLab 看板/配置编排/监控可视化需求基线 |

### pi_plus / SuperMimic / UFO（`docs/pi_plus/`）

| 文档 | 内容 |
|------|------|
| [pi_plus 资产说明](pi_plus/pi_plus_asset_zh.md) | 高擎 Mini Pi Plus 22-DOF 资产、参考动作库、URDF/MJCF 差异审计 |
| [SuperMimic pi_plus 移植](pi_plus/supermimic_pi_plus_zh.md) | SuperMimic 架构、训练/评估/渲染、配置与限制 |
| [SuperMimic 10h 训练评估与问题记录](pi_plus/supermimic_10h_eval_issues_zh.md) | 2048-env 长训最终评估、失败片段与待排查问题 |
| [UFO 多设计移植](pi_plus/ufo_pi_plus_zh.md) | RoboParty UFO：FB-CPR-Aux、TeCH、I-BFM LOGO、P-BFM 组件与配置 |

### CyberDuck（`docs/cyberduck/`）

| 文档 | 内容 |
|------|------|
| [CyberDuck 任务总览](cyberduck/cyberduck_tasks_zh.md) | 任务矩阵、观测/动作契约、部署包与历史记录 |
| [前滚训练记录](cyberduck/cyberduck_roll_training_zh.md) | Forward-roll 任务、训练演化与部署版本 v1–v6 / PPO |
| [相位门控 PPO v3](cyberduck/cyberduck_phase_gated_ppo_v3_zh.md) | 三阶段权重/分支门控前滚策略 v3 记录 |
| [侧移训练记录](cyberduck/cyberduck_side_step_training_zh.md) | Side-Step 任务、奖励设计、v1–v6 复盘与最终模型 |
| [侧移 hip_yaw 问题专页](cyberduck/cyberduck_side_step_hip_yaw_issue_zh.md) | 侧移航向偏置现象、机制、失败实验与验收标准 |
| [侧移方案调研](cyberduck/cyberduck_lateral_plan_zh.md) | 侧移早期方案与调研记录 |
| [跌倒起身训练记录](cyberduck/cyberduck_standup_training_zh.md) | StandUp 任务、奖励、v1–v26 演化、蒸馏与部署混合策略 |

### 研究分析（`docs/research/`）

| 文档 | 内容 |
|------|------|
| [RoboParty Lab / UFO 分析报告](research/roboparty_lab_ufo_analysis_zh.md) | RoboParty Lab 项目、UFO 框架、编码/奖励/泛化设计与复现实验分析 |

> 部署包的预览视频保存在各 `deploy/<deployment>/preview*.mp4`，索引见 [`deploy/README.md`](../deploy/README.md)。

## Sphinx 站点文档

UniLab 的 Sphinx 站点文档源码统一在 [`docs/sphinx/`](sphinx/) 下，通过 Sphinx 构建，部署到
<https://unilabsim.github.io/UniLab-doc/>。站点按版本子路径发布
(如 `/UniLab-doc/main/en/0-index.html`)，根路径自动重定向到 `main/`。

发布入口:

- Project page: <https://unilabsim.github.io>
- Paper: <https://arxiv.org/abs/2605.30313>
- Documentation: <https://unilabsim.github.io/UniLab-doc/>

文档采用**双语平行结构**:`source/en/` 是英文版,`source/zh_CN/` 是中文版,
`source/adr/`、`source/api_reference/`、`source/glossary.md`、`source/changelog.md` 在两种语言间共享。

### 入口

| 内容 | 路径 |
|------|------|
| 英文用户指南 | [`docs/sphinx/source/en/2-user_guide/`](sphinx/source/en/2-user_guide/) |
| 中文用户指南 | [`docs/sphinx/source/zh_CN/2-user_guide/`](sphinx/source/zh_CN/2-user_guide/) |
| 英文 Developer 指南 | [`docs/sphinx/source/en/4-developer_guide/`](sphinx/source/en/4-developer_guide/) |
| 中文 Developer 指南 | [`docs/sphinx/source/zh_CN/4-developer_guide/`](sphinx/source/zh_CN/4-developer_guide/) |
| How-to 指南(端到端任务演练,中英镜像) | [`docs/sphinx/source/en/6-how_to/`](sphinx/source/en/6-how_to/) |
| 英文 Deployment(sim-to-real / sim-to-sim) | [`docs/sphinx/source/en/3-deployment/`](sphinx/source/en/3-deployment/) |
| 中文 Agent 速查 | [`docs/sphinx/source/zh_CN/4-developer_guide/6-agent_quick_reference.md`](sphinx/source/zh_CN/4-developer_guide/6-agent_quick_reference.md) |
| ADR(共享,中文为主) | [`docs/sphinx/source/adr/`](sphinx/source/adr/) |
| API Reference(autodoc,英文) | [`docs/sphinx/source/api_reference/`](sphinx/source/api_reference/) |
| 术语表 | [`docs/sphinx/source/glossary.md`](sphinx/source/glossary.md) |

## 本地构建

```bash
cd docs/sphinx
# 跳过 autodoc 的散文页构建
UNILAB_DOCS_SKIP_AUTODOC=1 uv run --no-project --with-requirements requirements.txt sphinx-build -b html -n source build/html
# sphinx-autobuild,自动 reload
UNILAB_DOCS_SKIP_AUTODOC=1 uv run --no-project --with-requirements requirements.txt sphinx-autobuild --watch ../../src source build/html -n
```

详细构建与部署流程见 [`docs/sphinx/README.md`](sphinx/README.md)。
Agent 写文档时应遵守的规则见 [`docs/sphinx/AGENTS.md`](sphinx/AGENTS.md)。

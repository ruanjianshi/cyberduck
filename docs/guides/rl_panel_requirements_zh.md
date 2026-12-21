# RL Panel 需求汇总（对话整理）

> 来源：与用户关于 UniLab、RL Panel、模块化、Motion/FSM、真实接入的对话整理。
> 日期：2026-12-05
> 用途：作为产品/架构/实现/交接的需求基线；详细契约仍以 `02`、`04`、`adr/`、`packs/` 为准。
> 状态标记：**已设计** = 规格完整；**已实现** = demo/真实链路可运行；**部分** = 规格或实现只完成一部分；**待做** = 尚未开始。

---

## 0. 背景与目标

用户有一个强化学习项目 **UniLab**，希望：

1. 理解 UniLab 的设计、架构、训练、数据采集、更新、仿真步/物理步、MDP、课程、reset、Manager/term、Torch/MuJoCo 接口；
2. 为 UniLab 做一套 **配置 / 编排 / 监控 / 可视化** 管理面板；
3. 面板可移植到其他 RL 项目，不只服务 UniLab；
4. 能支持探索式开发、奖励调优、动作设计、状态机、Motion Tracking、Reference Guided；
5. 能把探索出来的好模型标记、记录、固化，并在未来一键复现/重训；
6. 能交给其他 AI 继续开发，并有明确约束和扩展接口；
7. 功能可按需裁剪，不必所有项目都启用全部能力。

---

## 1. 产品定位

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-PROD-01 | Panel = 配置编译器 + 任务编排器 + 运行观察器，不是新的 RL 框架 | 已设计/已实现 | `01`、`README` |
| R-PROD-02 | 不成为第二个配置源；最终编译成目标框架原生配置 | 已设计/已实现 | ADR-0001、`05` |
| R-PROD-03 | 监控只读契约数据/事件流，不耦合训练进程内部对象 | 已设计 | `06` |
| R-PROD-04 | 通过 TargetAdapter 适配不同 RL 框架 | 已设计/部分实现 | `04 §4`、`12`、`adapters/` |
| R-PROD-05 | 支持完整 Profile，也支持按需裁剪 | 已设计/已实现 | `22`、`packs/` |
| R-PROD-06 | 新项目复制后可由 AI 按规格适配 | 已设计/部分实现 | `20`、`tickets/PORT-*` |

---

## 2. 配置、任务与编译

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-CFG-01 | 浏览算法/机器人/仿真器/任务/term Catalog | 已实现（真实 UniLab） | `/catalog`、`17` |
| R-CFG-02 | 从模板创建 Composition | 已设计/部分实现 | `02 C`、`templates/composition.yaml` |
| R-CFG-03 | 选择算法、机器人、仿真器、任务 | 已实现（真实 owner） | `/compose`、bridge |
| R-CFG-04 | 配置算法超参与项目参数 | 部分（UniLab 参数由 Hydra 解析，编辑器待做） | `ComposePage`、bridge |
| R-CFG-05 | 兼容性检查与禁用不兼容选项 | 已设计/部分实现 | `05`、Diagnostic |
| R-CFG-06 | 编译成目标原生配置 + 命令 + RevisionLock | 已实现（UniLab Hydra compose） | `unilab_bridge` |
| R-CFG-07 | dry-run / validate | 已实现（UniLab owner 校验） | `POST /validate` |
| R-CFG-08 | 编译产物不可覆盖、可复现 | 已设计/已实现（hash/path） | `05`、ADR-0005 |
| R-CFG-09 | 多 Composition 选择 | 已实现（36 个真实 owner） | `/compose` |
| R-CFG-10 | 参数不足/参数分类可扩展 | 部分（真实 Hydra 参数字段编辑器待做） | `ComposePage` |

---

## 3. 训练、运行与监控

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-RUN-01 | 一键启动/停止/重试训练 | 已设计；真实 launch 待做 | `06`、`bridge /launch` |
| R-RUN-02 | Run 状态机、预检、失败诊断 | 已设计/部分（fixture） | `06`、`02 E` |
| R-RUN-03 | 实时指标曲线（success/reward/fall/loss） | 已实现（fixture） | `/runs/:id`、`LineChart` |
| R-RUN-04 | 日志 tail / 语法高亮 | 已实现 | `LogView` |
| R-RUN-05 | run 对比、配置 diff | 部分（页面有，真实 diff 待接） | `07` |
| R-RUN-06 | 告警：NaN、失败率、无进展 | 已设计（P1） | `06`、`09` |
| R-RUN-07 | 图表拖拽平移、滚轮/按钮缩放 | 已实现 | `LineChart` |
| R-RUN-08 | 断线重连、事件补齐 | 已设计 | `contracts/event-protocol.md` |
| R-RUN-09 | 远程 worker / 队列 / GPU 资源 | 已设计（P1） | `contracts/worker-protocol.md` |

---

## 4. 奖励、DR、课程、维度

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-RWD-01 | 新增/修改/删除奖励 term | 已设计；真实编辑待做 | `08`、`14` |
| R-RWD-02 | 调整权重/参数，不覆盖旧版 | 已设计；RewardRevision | ADR-0001 |
| R-RWD-03 | 奖励冲突检查（sign/magnitude/phase/duplicate/dead/termination/scale） | 已设计；页面有冲突提示 | `08` |
| R-RWD-04 | 奖励变化历史 | 已实现（fixture revision history） | `/rewards` |
| R-RWD-05 | 奖励审计表/消融 | 已设计 | `08` |
| R-RWD-06 | 域随机化 Profile / 范围 / 分布 / 调度 | 已设计 | `14`、P1 |
| R-RWD-07 | 课程阶段、晋级/降级 | 已设计 | `14` |
| R-RWD-08 | SpaceSpec 维度/顺序/历史 | 已设计/部分实现 | `14`、`schemas` |
| R-RWD-09 | 维度变化提示 checkpoint 不兼容 | 已设计 | `14`、`03` |

---

## 5. Checkpoint、续训、评估

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-CKPT-01 | 列出 run 的所有 checkpoint，不只最后一个 | 已实现（fixture） | `/checkpoints` |
| R-CKPT-02 | 最佳模型不一定是最后一个，可选择中间 checkpoint | 已设计/已实现 UI | `14`、`03` |
| R-CKPT-03 | 标记 candidate/best/approved/production alias | 已设计/部分实现 | ADR-0003 |
| R-CKPT-04 | checkpoint provenance（reward/DR/curriculum/space/sim） | 已设计/部分 fixture | `03`、`14` |
| R-CKPT-05 | resume / fine-tune / branch 三选一 | 已设计 | `14` |
| R-CKPT-06 | 续训兼容性门禁（维度/actor/normalizer） | 已设计 | `contracts/normalizer.md` |
| R-CKPT-07 | 从好模型继续训练，不重新探索 | 已设计 | `18` Recipe |
| R-CKPT-08 | 评估独立于训练 reward | 已设计 | `contracts/task-success.md` |
| R-CKPT-09 | EvalSuite / TaskSuccess / sim2sim | 已设计/部分页面 | `14`、`contracts/task-success.md` |
| R-CKPT-10 | 中间 checkpoint 评估、视频/回放 | 已设计/部分 fixture | `18` |

---

## 6. 探索开发、收尾、复现

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-DEV-01 | 探索式调参、改奖励、改 DR/课程、设计动作 | 已设计 | `14`、`15` |
| R-DEV-02 | 找到好模型后标记候选 | 已设计/UI | `18`、`/checkpoints` |
| R-DEV-03 | 记录开发完成，不自动发布 | 已设计 | `18` Release/developmentState |
| R-DEV-04 | 从谱系自动生成 Recipe（多 stage） | 已设计 | `18` |
| R-DEV-05 | Release 绑定模型 + recipe + eval evidence + 发布说明 | 已设计/页面 | `/releases` |
| R-DEV-06 | 一键复现：replay/exact/latest/from_scratch | 已设计 | `18`、`contracts/release-recipe.md` |
| R-DEV-07 | 逐 stage expected vs actual 门禁 | 已设计 | `18` |
| R-DEV-08 | 缺资产/代码/依赖显示 degraded/unavailable | 已设计 | `18` |
| R-DEV-09 | 状态机/动作设计记录 | 已设计/部分页面 | `19`、`/fsm` |

---

## 7. 治理、变体、发布、知识库

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-GOV-01 | 新建任务/算法/机器人/奖励时规整记录 | 已设计 | `15` |
| R-GOV-02 | 命名规范、目录布局、标签词表 | 已设计 | `15` |
| R-GOV-03 | 不覆盖原任务/旧版本 | 已设计/已实现（revision） | ADR-0001 |
| R-GOV-04 | 一个任务多个变体、Fork、baseline/production alias | 已设计/部分 UI | `15`、`/experiments` |
| R-GOV-05 | ChangeSet 提案/diff/影响面/评审/回滚 | 已设计 | `15`、`18` |
| R-GOV-06 | 设计卡说明“该奖励/动作带来什么效果、可能坏什么” | 已设计/部分实现 | `08`、`/designs` |
| R-GOV-07 | 知识库：报告/复盘/决策日志/时间线/检索 | 已设计 | `15`、P1 |
| R-GOV-08 | “什么带来什么效果/问题”的可追溯记录 | 已设计 | `15`、knowledge |
| R-GOV-09 | Release/Recipe 记录模型来源与复现路径 | 已设计/页面 | `18`、`/releases` |
| R-GOV-10 | 删除保护、审计、漂移检测 | 已设计 | `03`、`15` |

---

## 8. Motion Tracking、Reference Guidance、FSM

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-MOT-01 | 除了 locomotion，还支持 motion_tracking | 已设计/真实 UniLab task 可发现 | `21`、UniLab motion_tracking |
| R-MOT-02 | MotionClip 资产：source/fps/frames/contact/phase/retarget/license | 已设计/已实现 fixture | `21`、`/motions` |
| R-MOT-03 | MotionDataset：split/clips/weights | 已设计/已实现 fixture | `/motions` |
| R-MOT-04 | Clip 预览/时间轴/关键帧 | 已实现（stick preview） | `MotionLibraryPage` |
| R-MOT-05 | ReferenceGuidance：task/robot/clip/anchors/weights | 已设计/已实现 fixture | `/guidance` |
| R-MOT-06 | reset/termination/command sampling | 已设计/已实现页面 | `21` |
| R-MOT-07 | Motion tracking 指标（MPJPE/root/contact） | 已设计 | `21`、`contracts/task-success.md` |
| R-MOT-08 | Motion Library / Guidance / Clip 选择管理 | 已实现（fixture） | `/motions`、`/guidance` |
| R-MOT-09 | 任务动作状态机 FSM 设计/校验/可视化 | 已设计/已实现设计页 | `19`、`/fsm` |
| R-MOT-10 | FSM 执行边界：Panel 不执行，term/action 插件执行 | 已设计/已实现说明 | `19` |
| R-MOT-11 | 真实 UniLab MotionClip/phase/retarget 接入 | 待做 | bridge 扩展 |

---

## 9. 模块化与按需裁剪

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-MOD-01 | 不必所有项目都启用全部功能 | 已设计/已实现 Profile | `22`、`packs/` |
| R-MOD-02 | 只做任务/动作设计，不碰算法/训练 | 已实现 `minimal-task-design`/`task-design` | `packs/profiles/` |
| R-MOD-03 | 只做配置/编译，不启动训练 | 已实现 `config-compile` | `packs/profiles/` |
| R-MOD-04 | 只做训练/监控 | 已实现 `train-monitor` | `packs/profiles/` |
| R-MOD-05 | 需要任务/奖励/算法但不做其他 | 已实现 `design-reward`/`config-compile` | `packs/` |
| R-MOD-06 | 不用的功能可以不做，但预留接口 | 已设计/已实现 PackRegistry/API/UI/DB | `22` |
| R-MOD-07 | Profile 依赖闭合、无循环 | 已实现/测试 | `packs/packs.yaml` |
| R-MOD-08 | 禁用 pack API 返回 PACK_DISABLED | 已实现 | middleware |
| R-MOD-09 | DB 按 Profile 选择迁移 | 已实现 0002/0003/0004；0001 base 仍公共 | `db/pack-migrations.yaml` |
| R-MOD-10 | 新项目复制后可裁剪 | 已设计 | `20`、`packs/` |

---

## 10. 真实 UniLab 接入

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-UNI-01 | 真实读取 UniLab 算法/任务/机器人/仿真器/term | 已实现（141 条目，122 term） | `unilab_bridge` |
| R-UNI-02 | term 分类，不全部堆在一起 | 已实现（Observation/Reward/...） | Catalog category |
| R-UNI-03 | 真实 Composition owner 列表 | 已实现（36 个） | `/compositions` |
| R-UNI-04 | 真实 validate | 已实现（owner/task/sim/robot） | bridge `/validate` |
| R-UNI-05 | 真实 Hydra compose 编译 | 已实现 | bridge `/compile` |
| R-UNI-06 | Panel target 切换 `unilab` | 已实现 | `PANEL_TARGET=unilab` |
| R-UNI-07 | 真实训练 launch / metrics / checkpoint | 待做 | bridge `/launch` |
| R-UNI-08 | 真实 motion clip/phase/retarget | 待做 | bridge motion |
| R-UNI-09 | 真实 playback（interactive/viser） | 待做 | UniLab scripts |
| R-UNI-10 | 真实 run 目录/TensorBoard 解析 | 待做 | `06` |

---

## 11. UI / 可视化 / 仿真

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-UI-01 | 左栏改为顶部导航 | 已实现 | `AppShell` |
| R-UI-02 | 页面自适应屏幕 | 已实现 | responsive CSS |
| R-UI-03 | 日志语法高亮 | 已实现 | `LogView` |
| R-UI-04 | 图表可拖动/放大 | 已实现 | `LineChart` |
| R-UI-05 | 参数不能太少、要分类 | 部分（demo 23 参数；UniLab 真实 Hydra 参数编辑器待做） | `ComposePage` |
| R-UI-06 | 奖励变化要展示 | 已实现 revision history | `/rewards` |
| R-UI-07 | MuJoCo 窗口仿真 | 已实现真实 MuJoCo 预览 bridge | `/simulate` |
| R-UI-08 | 仿真键盘控制 | 已实现 Arrow/Space | `SimulationPage` |
| R-UI-09 | 验证/评估要能看仿真 | 部分（MuJoCo 预览；真实 checkpoint policy 待接） | `/simulate` |
| R-UI-10 | Design / Motion / Guidance / FSM 页面 | 已实现 | `/designs`、`/motions`、`/guidance`、`/fsm` |
| R-UI-11 | 视觉打磨（字号/留白/层级/移动端） | 已实现/持续 | `styles.css` |
| R-UI-12 | 设计参考前端 skills | 已使用 `anthropics/skills@frontend-design` | 设计方向 |

---

## 12. AI 开发约束与工程

| ID | 需求 | 状态 | 对应 |
|---|---|---|---|
| R-AI-01 | 换其他 AI 也能按同一规则开发 | 已设计/部分实现 | `AGENTS`、`CONSTITUTION`、`AI-HANDOFF` |
| R-AI-02 | 根级约束、不可协商项 | 已实现文档 | `AGENTS.md`、`CONSTITUTION.md` |
| R-AI-03 | 任务 ticket、停止条件、输出格式 | 已实现 | `TASK-TEMPLATE.md`、`tickets/` |
| R-AI-04 | 质量门禁（schema/API/DB/隔离/安全） | 部分（conformance/backend tests；部分实现层 gate 待做） | `QUALITY-GATES.md` |
| R-AI-05 | 架构边界：Core 不 import 目标框架 | 已设计/已实现（fixture/unilab adapter） | `04`、tests |
| R-AI-06 | 不伪造数据/失败 fail closed | 已设计/部分实现 | `CONSTITUTION` |
| R-AI-07 | 新项目接入 checklist + adapter 模板 | 已实现 | `20`、`adapters/adapter_template` |
| R-AI-08 | PORT tickets | 已实现 | `tickets/PORT-01..03` |
| R-AI-09 | 模块化 pack/profile | 已实现 | `22`、`packs/` |
| R-AI-10 | 不做第二个工作流引擎/IDE | 已设计 | `README` 非目标 |

---

## 13. 非目标

- 不做新的 RL 算法/仿真器；
- 不做通用工作流引擎（不替代 Airflow）；
- 不做模型训练 UI 里的代码编辑器替代 IDE；
- MVP 不做多租户 SaaS、计费、复杂 RBAC；
- 不承诺任意组合都能跑，只承诺经过证据/兼容性校验的组合可跑；
- Panel 不执行 FSM，不热注入训练进程；
- 不伪造指标/checkpoint/评估结果。

---

## 14. 当前实现状态摘要

### 已实现

- 完整 UI：Overview / Catalog / Compose / Runs / Run 详情 / Checkpoints / Rewards / Experiments / Releases / Recipes / Designs / Motions / Guidance / FSM / Simulate；
- 顶栏导航、响应式、日志高亮、图表缩放/拖动；
- 17 个能力包 + 8 个 Profile；
- Pack API/UI/API middleware/DB migration 隔离；
- 真实 UniLab Catalog（141 条目 / 122 term 分类）；
- 真实 UniLab Composition（36 个 owner）；
- 真实 Hydra validate/compile；
- 真实 MuJoCo 预览 + 键盘控制；
- fixture 的 Runs/Metrics/Checkpoints/Releases/Recipes/Motion/Guidance/FSM 演示数据。

### 待做

- 真实 UniLab `/launch`、TensorBoard/日志指标、checkpoint 扫描；
- 真实评估/fine-tune/playback；
- 真实 MotionClip/ReferenceGuidance 接入；
- 参数编辑器（Hydra schema）；
- 完整 0001 base 的按表拆分；
- auth/RBAC/远程 worker/插件市场/sim2real/multi-agent/offline-IL/安全约束；
- 端到端真实训练闭环与回归测试。

---

## 15. 验收基线

- `conformance` 27 项通过；
- backend 35 项通过；
- frontend 5 项通过；
- e2e smoke 通过；
- `npm run build` 通过；
- `PANEL_TARGET=unilab` 时 Catalog/Compose/Compile 真实；
- `PANEL_PROFILE=task-design` 时训练 API 返回 `PACK_DISABLED`；
- 真实 MuJoCo 帧 + 键盘 command 可用；
- 不覆盖旧 revision、不伪造指标、错误有 Diagnostic。

---

## 16. 相关文档索引

| 文档 | 用途 |
|---|---|
| `02-functional-spec.md` | 329+ FR 功能清单 |
| `04-contracts.md` | manifest/composition/run/API/adapter |
| `05-compiler-and-plugins.md` | 编译与插件 |
| `06-runtime-monitoring-viz.md` | 运行与监控 |
| `08-reward-workbench.md` | 奖励工作台 |
| `14-rl-core-workflows.md` | 奖励/DR/课程/checkpoint/续训/维度/评估 |
| `15-governance-and-variants.md` | 治理/变体/ChangeSet/知识库 |
| `18-release-and-reproduction.md` | Release/Recipe/复现 |
| `19-state-machine-design.md` | FSM 设计 |
| `20-new-project-integration.md` | 新项目接入 |
| `21-motion-and-reference.md` | Motion/Reference/FSM |
| `22-modular-capability-packs.md` | 能力包/Profile |
| `packs/` | 机器可读 pack/profile |
| `implementation/unilab_bridge/` | 真实 UniLab bridge |
| `AGENTS.md` / `CONSTITUTION.md` / `AI-HANDOFF.md` | AI 开发约束 |

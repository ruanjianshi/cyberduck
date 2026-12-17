# cyberduck

CyberDuck V2（MicroDuck 二次开发轮足机器人）在 UniLab Manager-Based 运行时上的任务、部署包、最佳模型与参考视频。

> 代码基于 UniLab；运行/训练请使用 `pyproject.toml` + `uv.lock`。本仓库只收录已验证任务的部署产物与最佳 checkpoint，训练过程中的大量日志/中间 checkpoint 不纳入版本库。

## 目录

| 路径 | 内容 |
|---|---|
| `src/`, `tests/`, `scripts/`, `docs/` | UniLab 源码、CyberDuck 任务实现/配置/测试与开发记录 |
| `deploy/cyberduck_side_step_v1/` | 侧向移动部署包（59→10 ONNX、契约、参考 runner）与 `waypoints/` 实机回放导航点 |
| `deploy/cyberduck_standup_v1/` | 跌倒自启站立部署包（59→14 单 ONNX + mode/streak 门控、契约、参考 runner） |
| `models/side_step/model_28500.pt` | 侧移任务最佳策略 checkpoint |
| `models/standup/` | 起身恢复策略 `recovery_model_18000.pt`、站姿策略 `stand_model_1499.pt`、蒸馏单策略 `single_policy_model_0.pt` |
| `videos/side_step/` | 侧移参考视频（单机、最终、早期参考） |
| `videos/standup/` | 起身混合策略四种倒地姿态参考视频（前倒/仰倒/左侧/右侧） |
| `docs/cyberduck_*` | CyberDuck 各任务开发/训练与问题复盘文档 |

## 侧移（SideStep）

- 任务：`CyberDuckSideStepFlat`，指令 `vy_cmd ∈ [-0.08, 0.08] m/s`，10 维动作（8 腿关节位置 + 2 轮速，头颈保持 HOME），59 维观测含 1 Hz 步态时钟。
- 最佳模型：`models/side_step/model_28500.pt`；导出 ONNX：`deploy/cyberduck_side_step_v1/policy.onnx`（输入 `obs[1,59]` → `actions[1,10]`，观测归一化已烘入图）。
- **实机 Waypoint 导航点**：`deploy/cyberduck_side_step_v1/waypoints/` 提供 4 条 50 Hz / 4 s 开环回放序列（`vy=±0.04/±0.08 m/s`，`.json` 与 `.csv`），每点含 8 个腿位置目标、2 个轮速目标（±20 rad/s 限幅）、头颈 HOME 保持与仿真侧移参考。详见 `waypoints/README.md`。
- 注意：实机首次上机务必限幅/保护/标定；开环 waypoint 不依赖反馈，姿态偏移应立即停机；推荐优先使用 `cyberduck_side_step_policy.py` 闭环控制。

## 跌倒自启站立（StandUp）

- 任务：`CyberDuckStandUpFlat`，14 维官方动作，从随机倒地姿态恢复到四轮 HOME 站姿。
- 最终部署：`deploy/cyberduck_standup_v1/`（恢复策略 + 站姿策略 + 倾角门控融合为单 ONNX，`obs[1,59], mode, streak` → `actions[1,14], next_mode, next_streak`）。
- 源模型：`models/standup/recovery_model_18000.pt`（恢复）、`stand_model_1499.pt`（站姿）、`single_policy_model_0.pt`（蒸馏单策略 warmstart）。
- 参考视频：`videos/standup/cyberduck_standup_hybrid_{prone,supine,sideL,sideR}.mp4`。

## 训练命令（在 UniLab 目录结构下）

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
uv run train --algo ppo --task cyberduck_side_step_flat --sim mujoco
uv run train --algo ppo --task cyberduck_standup_flat --sim mujoco
```

## 前滚（Roulade / Forward Roll）状态

前滚任务 `CyberDuckRollFlat` 仍在开发迭代中：旧 `deploy/cyberduck_roll_v1` 交付曾误用可被点头晃动刷高的累加器指标，真实躯干未越过 180°，已撤回且**未包含在本仓库**。当前已改为严格矢状对齐的投影角进度指标，并在对称动作 CEM 中验证了 CyberDuck 可干净翻过头部 >360°；完整“前滚一圈 + 四轮站起”模型尚未达标，待验证后再发布模型、部署包和视频。开发记录见 `docs/cyberduck_roll_training_zh.md`。

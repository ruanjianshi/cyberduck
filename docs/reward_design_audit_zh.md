# UniLab 奖励设计与审计手册

> 基线：UniLab 1.6.4（commit `0b18562b`）。
> 范围：如何判断一组 reward term 是否能约束出目标行为、如何发现 term 之间的干涉、如何在 UniLab 里落地审计。
> 配套文档：[强化学习技术手册](rl_technical_guide_zh.md)（运行时视角）、[Torch × MuJoCo 接口手册](torch_mujoco_interface_zh.md)（物理/张量视角）。
> 这是一份独立技术手册，不进入 Sphinx toctree。

---

## 0. 一句话结论

**奖励无法在训练前被“证明”一定能约束出目标动作；它只能被“证据链”逐步验证。**

你要做的不是找一个保证不跑偏的公式，而是让跑偏在四个层面尽早暴露：

1. **单元层**：term 在已知状态下的值对不对；
2. **项层**：训练时每个 term 的均值/占比/趋势是否异常；
3. **行为层**：独立于奖励的行为指标是否达标；
4. **因果层**：消融、权重扫描、对抗探测是否证明每个 term 真的在起作用。

总 reward 只是其中一条曲线，不是判据。

---

## 1. 奖励的三种角色

很多“跑偏”不是奖励写错了，而是把三种东西混进了一个标量。

| 角色 | 作用 | G1 例子 | 失败模式 |
|---|---|---|---|
| **任务目标** | 定义“要做什么” | `tracking_lin_vel`、`tracking_ang_vel`、`feet_phase` | 目标不可达、权重太弱、被其他项压制 |
| **引导项（shaping）** | 帮助学习，不改变最优策略 | `alive`、`forward_progress`、`feet_air_time` | 变成新的最优目标（奖励黑客） |
| **约束/惩罚** | 定义“不要做什么” | `base_height`、`orientation`、`action_rate`、`joint_limits` | 被策略“交易”掉；罚得太重导致不动 |

### 1.1 硬约束不要只靠软惩罚

“不能摔倒”应该由 termination（tilt、height、time_out）兜底，而不是只靠 `base_height = -500`。

软惩罚是可交易的：策略可以选择“轻微违规 + 高任务奖励”。如果某个约束是**绝对不允许**的，用 termination 或 hard projection，而不是一个可以被抵消的负权重。

### 1.2 引导项优先用 potential-based shaping

如果 shaping 写成：

```
r' = r + γ Φ(s') − Φ(s)
```

其中 `Φ` 是状态函数，那么最优策略不变（Ng, Harada, Russell, 1999）。这是“引导但不改变目标”的正式条件。

`alive`、`forward_progress` 这类项如果不是 potential-based，就可能改变最优行为。典型例子：`alive` 足够大时，“站着不动”成为最优策略。

### 1.3 相对权重比绝对权重重要

把所有奖励项同乘一个正常数，在无熵、无 KL、无自适应学习率的理想情况下不改变 argmax；但真实训练里有：

- entropy bonus；
- adaptive KL；
- AMP / 梯度裁剪；
- 不同 term 的梯度尺度。

所以**相对权重**决定行为，绝对尺度决定训练动力学。

---

## 2. 为什么会跑偏：五个机理

### 2.1 多目标被压成单标量

任务、步态、姿态、平滑、能量本来是多个目标；加权求和后只剩一个标量。权重就是你选择的 Pareto 点，没有“唯一正确”的权重。

### 2.2 奖励黑客（Goodhart's law）

当奖励成为优化目标，它就不再是好的度量。典型：

- `alive` 大 → 站着不动；
- `feet_phase` 大 → 原地抬腿/跳跃；
- `action_rate` 罚得重 → 冻结动作；
- `base_height` 罚得重 → 蹲着走；
- `orientation` 罚得重 → 站直不走。

### 2.3 终止与奖励的交互

如果 termination 阈值很松（例如 tilt 65°），而姿态惩罚很轻，策略会学会“贴着阈值走”，频繁终止但每段都拿高奖励。

### 2.4 初始分布与课程

初始状态、reset 分布、课程阶段会改变“哪些 term 容易被触发”。同一个权重，在不同课程阶段可能表现完全不同。

### 2.5 折扣与 horizon

`γ` 越大，远期惩罚（摔倒、漂移）越重要；`γ` 越小，策略越短视，越容易用短期奖励换长期失败。

---

## 3. 四层证据链

### L1 单元层：term 在已知状态下的值

先不要训练，先用 fake env / 固定状态测每个 term 的**符号、零点、饱和、单位、dt 缩放、shape/device**。

UniLab 的范式：`tests/envs/locomotion/g1/test_manager_terms.py` 用 `_FakeEnv` 构造已知 sensor 值，直接断言 term 输出。

对每个 term 至少测：

| 状态 | 期望 |
|---|---|
| 完美跟踪 | 任务项 = 最大值，惩罚项 ≈ 0 |
| 静止 | 任务项 ≈ 0，`alive` 仍为正 |
| 反向运动 | 任务项应明显低/负 |
| 足端在目标高度 | `feet_phase` ≈ 1 |
| 足端偏高/偏低 | `feet_phase` 单调下降 |
| 超速/低速 | `under_speed` / `forward_progress` 方向正确 |
| 倾角 0° / 25° / 65° | `g1_tilt_exceeded` 在阈值处翻转 |
| 高度 0.75 / 0.55 / 0.3 | `base_height` / termination 在阈值处翻转 |
| 双脚并拢 / 分开 | `penalty_close_feet_xy` 方向正确 |

这一步能排掉大多数“符号写反、单位错、dt 重复缩放、shape 广播错”。

### L2 项层：训练早期的 per-term 统计

UniLab 在 `RewardManager` 层已经提供每个 term 的加权均值，但**是否进入训练日志取决于算法路由**：

- `RewardManager.step_reward_extras()`（`managers/reward_manager.py:301`）返回 `reward/<term>` 字典；
- `ManagerBasedRlEnv.publish_reward_log()`（`envs/manager_based_rl_env.py:1713`）把最新均值转成同样的字典；
- **APPO / SAC / FlashSAC**：off-policy 运行时消费 `info["reward_components"]`（`manager_based_rl_env.py:1730`），由 `rl/runtime/offpolicy/metrics.py` 聚合，最终以 `reward/<term>` 写入 TensorBoard/W&B（`rl/logging/metric_schema.py:600`）；
- **PPO（rsl_rl）**：自 1.5.8 起不再把逐项 `reward/<term>` 写进 `info["log"]`，只保留聚合的 `Train/mean_reward`。逐项值仍在 `info["reward_components"]` 张量里，但 PPO 路由不消费它。

因此，做奖励审计时：

- 如果用 APPO/SAC/FlashSAC，直接看 `reward/<term>`；
- 如果用 PPO，需要额外手段：在自定义评估循环里调 `env.publish_reward_log()`、读 `env.reward_manager.step_reward_means`，或改用同任务的 off-policy 短跑做项级审计。

每轮记录每个 term 的：

```
mean_i, std_i, min_i, max_i
share_i = |mean_i| / Σ_j |mean_j|
trend_i = mean_i 随 iteration 的斜率
```

诊断规则：

| 现象 | 可能原因 |
|---|---|
| `mean_i ≈ 0` 且长期不变 | term 被裁剪 / 未触发 / 权重太小 / 条件门控永远关闭 |
| `share_i > 60–70%` | 该项主导，其他项基本无效 |
| 惩罚项随训练**变大** | 策略在用惩罚换任务奖励，或任务项太弱 |
| 任务项饱和但惩罚项持续增长 | 策略在钻空子（例如用抖动换跟踪） |
| 某项数量级 1e3–1e6 | 权重或单位错了 |
| `alive` 占比接近任务项 | 站立不动就能拿高分 |
| `action_rate` 上升而 tracking 下降 | 策略在“冻结”和“跟踪”之间交易 |

**在训练 50–200 轮内看，不要等 5000 轮。**

### L3 行为层：独立于奖励的指标

**不要用总 reward 判断行为对不对。** 定义一套与奖励无关的行为规范：

| 指标 | 期望 | 怎么得到 |
|---|---|---|
| 前进速度误差 | 小 | `pelvis_local_linvel` vs command |
| 航向误差 | 小 | gyro/heading vs command |
| 足端抬脚高度 | ≈ 9cm | `foot_pos_z` 峰值 |
| 步频 | ≈ 1.5Hz | 足端接触序列的 FFT/过零 |
| 双支撑比例 | 合理 | 左右接触同时为真 |
| 足端滑移 | 小 | 接触期间 foot_pos 的水平位移 |
| 关节限位余量 | > 0 | qpos vs joint range |
| 力矩/能量 | 合理 | actuator force / `|qvel·tau|` |
| 左右对称性 | 接近 | 左右关节/足端统计 |
| 倾角/高度 | 在阈值内 | upvector / root z |
| episode 长度 | 接近上限 | `episode_length_buf` |
| 终止分布 | 以 timeout 为主 | `Episode_Termination/<term>` |

UniLab 里可以：

- 在 `metrics` 里加自定义 `MetricsManager` term（返回 `(N,)` float32）；
- 用 `Episode_Termination/<term>` 看失败原因；
- 用 `eval --render-mode viser` 或 `scripts/play_interactive.py` 做视觉检查；
- 用 held-out 指令（没训练过的 vx/vy/wz）和多种子。

### L4 因果层：消融、扫描、对抗

前两层是相关性，这一层回答“这个 term 是否真的在约束行为”。

#### 1. 消融（ablation）

把某个 term 的 weight 设为 0（或从 YAML 删掉），短跑一段，比较行为指标：

- 行为明显变差 → 该 term 是 load-bearing；
- 行为几乎不变 → 该 term 是 dead weight（可能被其他项覆盖）；
- 行为反而变好 → 该 term 在拖后腿（方向或权重有问题）。

#### 2. 权重扫描

对关键 term 做 `0.1× / 1× / 10×` 三档短跑：

- 单调改善 → 权重方向正确；
- 某档突然翻转 → 与其他项发生干涉；
- 10× 后行为崩 → 该项过强，压制了任务项。

#### 3. 对抗性“作弊”探测

针对每个 term，列出“最大化它但违背意图”的行为，看训练是否真的学会：

| term | 可能的作弊 | 检测指标 |
|---|---|---|
| `alive` | 站着不动 | 前进速度、episode 长度 |
| `feet_phase` | 原地抬腿/跳跃 | 前进速度、双支撑 |
| `feet_air_time` | 一直跳 | 接触序列、高度 |
| `feet_phase_contact` | 拖脚 | 足端滑移 |
| `base_height` | 蹲着走 | 高度、步长 |
| `orientation` | 站直不动 | 前进速度 |
| `action_rate` | 冻结动作 | 跟踪误差 |
| `tracking_ang_vel` | 原地旋转 | 线速度误差 |

#### 4. 梯度冲突（进阶）

如果两项在共享 actor 参数上梯度方向相反：

```
cos(g_i, g_j) < 0  → 两项在“拉扯”同一组参数
```

PPO 可以对每个 term 单独 backward 得到 `g_i`；SAC/FlashSAC 可以按 reward component 分组。这能定量找出“互相干涉”的项对。

---

## 4. 奖励干涉的六种形态

| 形态 | 例子 | 表现 |
|---|---|---|
| **量级干涉** | `base_height=-500` 远大于 `tracking=+2` | 优先保高度，不走 |
| **方向干涉** | `tracking_lin_vel` 要速度，`action_rate` 罚动作 | 冻结，速度上不去 |
| **相位干涉** | `feet_phase` 要抬脚，`feet_phase_contact` 要触地 | 步频/相位不匹配时互相拆台 |
| **目标干涉** | `alive` 正奖励 + 强惩罚 | 站着不动是最优 |
| **重复计数** | `forward_progress` 与 `tracking_lin_vel` 都奖速度 | 速度被隐式加权两次 |
| **终止冲突** | tilt 终止 25°，但 `orientation` 惩罚很轻 | 学会贴着阈值走，频繁终止 |

G1 配置里值得特别检查的组合：

- `base_height`（PPO -500）vs `tracking_lin_vel`（+2）；
- `orientation`（-5 / -10）vs `tracking_ang_vel`；
- `feet_phase`（+1 / +5）vs `feet_air_time`（+0.25）vs `feet_double_stance`；
- `alive`（+10）vs 所有惩罚；
- `action_rate`（-0.01 / -4）vs tracking；
- `penalty_close_feet_xy` 的 threshold 是否与自然步宽冲突。

---

## 5. UniLab 里可用的观测面

| 目的 | 工具 | 日志/字段 |
|---|---|---|
| 每项 reward 均值 | `RewardManager.step_reward_extras` | `reward/<term>`（APPO/SAC/FlashSAC；PPO 不转发） |
| 定宽 reward 分量 | `info["reward_components"]` | off-policy 聚合后仍是 `reward/<term>`；PPO 需自定义读取 |
| 终止原因 | `TerminationManager` | `Episode_Termination/<term>` |
| 自定义行为指标 | `MetricsManager` | `Episode_Metrics/<term>` |
| 命令指标 | `CommandManager` | `Metrics/<command>/<metric>` |
| 课程缩放 | `G1PenaltyCurriculum` | `Curriculum/penalty_scaling/*` |
| 单元测试 | fake env | `tests/envs/locomotion/g1/test_manager_terms.py` |
| 视觉检查 | viser / interactive playback | `eval --render-mode viser` |
| NaN 诊断 | `NanGuard` | dump 文件 |
| 配置审计 | `--cfg job` | 打印组合后的配置 |

### 5.1 `reward/<term>` 的语义

`RewardManager.step_reward_extras()` 返回的是：

```
raw_value * weight     # 还没乘 dt
```

所以它适合比较**相对占比**；累计回报时才乘 `dt`（`scale_rewards_by_dt`）。

注意路由差异：

- APPO/SAC/FlashSAC：这些值由 `reward_components` 进入 `reward/<term>` 日志；
- PPO：这些值不自动进日志。要审计 PPO，可以在自己的评估脚本里：

```python
state = env.step(actions)
means = env.publish_reward_log()          # {"reward/<term>": float}
```

或者直接读 `env.reward_manager.step_reward_means`（顺序由 `step_reward_names` 给出）。

### 5.2 `Episode_Metrics/<term>`

`MetricsTermCfg` 支持：

- `reduce="mean"`（默认）：episode 内逐步平均；
- `reduce="last"`：最后一步的值（适合成功/失败二元指标）；
- `reduce="max"`：episode 内最大值（峰值功率、最大接触力）；
- `reduce="sum"`：episode 内累加（总距离、总 reward）。

metrics 没有 weight、没有 dt 缩放、没有按 episode 长度归一化；日志名是 `Episode_Metrics/<term>`。

### 5.3 `per_substep` 的限制

`per_substep=True` 的 metric 在物理子步循环里执行；此时只有积分状态（qpos/qvel/act）是当前值，**派生量（xpos、xquat、site_xpos、contact 等）是滞后的**。只有确实需要子步信息时才用它。

---

## 6. 可执行的 G1 审计流程

### Step 0：写行为规范

不要先写奖励，先写“什么算走得好”：

```
- 给定 vx∈[-0.6,1.0], vy∈[-0.4,0.4], wz∈[-0.8,0.8]，跟踪误差 < 0.15 m/s
- 步频 1.5Hz ± 20%，抬脚高度 9cm ± 2cm
- 双支撑比例 < 30%，足端滑移 < 2cm/步
- 倾角 < 25°，高度 > 0.55m，20s 内不摔
- 关节不越限，力矩不饱和，左右对称
```

### Step 1：建奖励审计表

| term | 角色 | 单位 | 预期 raw 范围 | 权重 | 目标占比 | 冲突项 | 检测指标 |
|---|---|---|---|---|---|---|---|
| tracking_lin_vel | 任务 | m/s 误差 | 0–1 | 2.0 | 30–50% | action_rate | 速度误差 |
| tracking_ang_vel | 任务 | rad/s | 0–1 | 0.2 | 10–20% | orientation | 航向误差 |
| feet_phase | 任务/步态 | 高度误差 | 0–1 | 1.0 | 10–20% | air_time/contact | 抬脚高度 |
| feet_air_time | 引导 | 计数 | 0–2 | 0.25 | 5–10% | double_stance | 腾空时间 |
| base_height | 约束 | m² | 0–0.1 | -500 | 10–20% | tracking | 高度 |
| orientation | 约束 | g² | 0–1 | -5 | 10–20% | tracking_ang | 倾角 |
| action_rate | 平滑 | Δa² | 0–1 | -0.01 | 5–15% | tracking | 动作变化 |
| alive | 引导 | 1 | 0–1 | 10 | 5–15% | 所有惩罚 | episode 长度 |
| pose | 姿态 | 加权 q² | 0–1 | -0.1 | 5–10% | feet_phase | 关节偏离 |

目标占比不是硬性规定，而是让你发现“某一项吃掉了 90% 的信号”。

### Step 2：单项单元测试

用 fake env 或固定状态测每个 term 的符号/零点/阈值。

### Step 3：任务-only 基线

只留 `tracking_lin_vel` + `tracking_ang_vel` + termination，短跑 50–100 轮。记录：

- 速度误差、终止分布、episode 长度；
- 是否频繁 tilt 终止；
- 是否学会“站着不动”。

这一步是“最小可学习任务”。如果它都学不会，加再多 shaping 也没用。

### Step 4：逐项加入步态

按 `feet_phase → feet_air_time → feet_phase_contact → double_stance` 顺序加，每加一项跑短程，记录：

- 该项 `mean/share`；
- 抬脚高度、步频、双支撑、滑移；
- 速度误差是否变差。

### Step 5：加姿态/平滑/约束

按 `orientation → base_height → pose → action_rate → penalties` 顺序加。重点看：

- 是否出现“冻结”；
- 是否出现“蹲着走”；
- 是否出现“贴着 tilt 阈值走”；
- 任务项占比是否被压到 30% 以下。

### Step 6：消融与扫描

对每个新加项做：

```
weight = 0      → 行为变差？
weight = 0.1×   → 行为？
weight = 10×    → 行为崩？
```

只保留“必要且不伤害”的项；对“可有可无”的项，删掉以减少干涉面。

### Step 7：对抗评估

用 held-out 指令、多个种子、外部扰动（推搡）、不同地形/摩擦，检查：

- 是否出现奖励黑客行为；
- 指标是否在多个 seed 上稳定；
- 视觉回放是否与意图一致。

---

## 7. 什么时候算“够了”

不是“总 reward 高”，而是同时满足：

1. **每个 term 的符号、量级、占比符合设计**，没有异常主导/死项；
2. **行为指标在多个 seed、多个指令、扰动下都达标**；
3. **消融实验显示每个保留项要么必要，要么无害**；
4. **对抗探测没有找到便宜的作弊行为**；
5. **视觉回放看起来就是你要的动作**；
6. **训练曲线稳定**，不是某一次幸运 run。

只要有一条不满足，就还不能说“奖励设计好了”。

---

## 8. 常见误区

| 误区 | 后果 | 修正 |
|---|---|---|
| 直接抄别人任务的权重 | 单位/频率/机器人不同，行为完全不同 | 按单位和行为规范重算 |
| 只看总 reward | 总 reward 高但行为错 | 看 per-term + 行为指标 |
| 用强惩罚代替硬约束 | 策略交易掉约束 | 用 termination / hard bound |
| 一次改很多项 | 无法归因 | 一次一项 + 消融 |
| 只跑一个 seed | 可能只是幸运 | 至少 3 个 seed |
| 忽略终止分布 | 频繁失败但每段 reward 高 | 看 `Episode_Termination` |
| 忽略动作饱和/关节限位 | 仿真里能过，实机不能 | 加 metrics + 限位惩罚/终止 |
| 训练早期就下结论 | 课程/探索还没稳定 | 看趋势 + 多检查点 |

---

## 9. 附录：可直接用的代码骨架

### 9.1 自定义行为 metric

```python
# my_task/metrics.py
import torch

from unilab.managers.manager_base import ManagerTermBase


class speed_error(ManagerTermBase):
    """Per-env forward-speed tracking error, shape (num_envs,)."""

    def __init__(self, cfg, env):
        super().__init__(env)
        # 冷路径绑定；metrics term 目前不会自动进入 packed read plan，
        # 这里用 SensorView 读单个具名 sensor（每步一次 host read）。
        self._linvel = env.scene.bind_sensor_data(("pelvis_local_linvel",))

    def __call__(self, env, command_name: str = "twist") -> torch.Tensor:
        command = env.command_manager.get_command(command_name)
        linvel = torch.as_tensor(
            self._linvel.read(), dtype=torch.float32, device=env.device
        )
        return torch.abs(command[:, 0] - linvel[:, 0]).to(dtype=torch.float32)
```

> 说明：`_manager_term_tensor_read_specs()` 目前只把 reward/termination term
> 的 `tensor_sensor_names` 编进 packed read plan，**不包含 metrics**。
> 因此 metrics term 读 sensor 时有两种做法：
> 1. 用 `bind_sensor_data` 的单 sensor reader（如上，简单但每步一次 host read）；
> 2. 复用 reward/termination 已经编进 read plan 的 sensor，通过
>    `env.scene.read_plan.sensor_tensor_views(...)` 读取（零散 H2D 更少，但依赖别的 term 先声明）。
> 如果要让 metrics 也进入 packed plan，需要在 `_manager_term_tensor_read_specs`
> 里显式加入 metrics manager。

```yaml
metrics:
  speed_error:
    func: my_task.metrics.speed_error
    params: {command_name: twist}
    reduce: mean
```

日志会出现在 `Episode_Metrics/speed_error`。

### 9.2 fake env 单元测试骨架

```python
def test_feet_phase_zero_error_is_one(fake_env):
    term = feet_phase(cfg, fake_env)
    # 构造足端高度 = 目标高度、前进速度 > 阈值
    value = term(fake_env)
    assert torch.allclose(value, torch.ones_like(value), atol=1e-5)
```

参考 `tests/envs/locomotion/g1/test_manager_terms.py` 的 `_FakeEnv`。

### 9.3 从 TensorBoard 读 per-term 占比

```python
# scripts/reward_audit.py
from collections import defaultdict
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_reward_scalars(run_dir: str) -> dict[str, list[tuple[int, float]]]:
    acc = EventAccumulator(run_dir)
    acc.Reload()
    tags = [t for t in acc.Tags().get("scalars", []) if t.startswith("reward/")]
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in tags}


def shares(run_dir: str, step: int) -> dict[str, float]:
    series = load_reward_scalars(run_dir)
    values = {
        tag: min(series[tag], key=lambda item: abs(item[0] - step))[1]
        for tag in series
    }
    total = sum(abs(v) for v in values.values()) or 1.0
    return {tag: abs(v) / total for tag, v in values.items()}
```

把上面的代码保存为 `scripts/reward_audit.py`，用法：

```bash
# APPO / SAC / FlashSAC 的 run（有 reward/<term> 标签）
uv run python scripts/reward_audit.py logs/flash_sac/G1WalkFlat/<run> --step 100
```

注意：PPO 的 TensorBoard 里没有逐项 `reward/<term>`（只有聚合
`Train/mean_reward`），所以这个脚本对 PPO 的 rsl_rl 日志会返回空。
PPO 审计请用 5.1 节的手动读取方式，或跑同任务的 off-policy 短程。

### 9.4 梯度余弦（伪代码）

```python
# 仅示意：对每个 reward term 单独 backward，比较共享参数的梯度方向
grads = {}
for name, term in reward_terms.items():
    optimizer.zero_grad()
    (-term_value.mean()).backward(retain_graph=True)
    grads[name] = torch.cat([p.grad.flatten() for p in actor.parameters()])

for a in grads:
    for b in grads:
        if a < b:
            cos = torch.nn.functional.cosine_similarity(grads[a], grads[b], dim=0)
            if cos < -0.1:
                print(f"conflict: {a} vs {b}: {cos:.3f}")
```

注意：这只衡量“当前 batch 上的局部梯度方向”，不是全局因果；结论要结合消融。

---

## 10. 一页纸总结

1. **奖励是规范，不是保证。** 不能事前证明，只能建立证据链。
2. **分清任务、shaping、约束。** 硬约束用 termination，不用软惩罚。
3. **先单元测试，再训练。** 符号、零点、阈值、单位、dt 缩放先过一遍。
4. **训练早期看 per-term。** `reward/<term>` 的均值、占比、趋势；50–200 轮就能暴露大部分问题。
5. **行为指标独立于奖励。** 速度、步频、抬脚、滑移、限位、终止分布、多种子。
6. **消融是因果证据。** 去掉一项，行为变不变；扫描 0.1×/10×，看是否翻转。
7. **对抗探测奖励黑客。** 每个 term 都问“怎么作弊”，并加指标监测。
8. **够了的标准：** 项级正常 + 行为达标 + 消融必要 + 无便宜作弊 + 视觉正确 + 多种子稳定。

# UniLab 强化学习技术手册

> 基线版本：UniLab 1.6.4（commit `0b18562b`）。
> 范围：`src/unilab/base`、`src/unilab/envs`、`src/unilab/managers`、`src/unilab/rl`、`src/unilab/conf`。
> 定位：解释 UniLab 的 RL 运行时如何把「MDP 定义 → 数据采集 → 策略/网络更新 → reset/课程 → checkpoint」串起来。
> 这是一份独立技术手册，不进入 Sphinx toctree；如需发布到文档站，请移动到
> `docs/sphinx/source/zh_CN/4-developer_guide/` 并补 toctree 条目。
> 配套文档：[Torch × MuJoCo 接口手册](torch_mujoco_interface_zh.md)（物理/张量边界的函数级说明）、[奖励设计与审计手册](reward_design_audit_zh.md)（如何判断奖励是否约束住行为、如何检测干涉）。

---

## 0. 阅读地图

| 目标 | 建议顺序 |
|---|---|
| 第一次理解整体设计 | 1 → 2 → 3 → 4 → 5 → 6 → 7 |
| 只想弄清 PPO 一轮怎么跑 | 4 → 5 → 6.1 → 7.1 → 12.1 |
| 只想弄清 FlashSAC 怎么重叠 | 4 → 6.3 → 7.3 → 12.2 |
| 要改 reset / 课程 | 8 → 9 → 10 |
| 要加新任务 / term / 算法 | 11 → 15 |
| 4090 上调参排障 | 12 → 14 |

## 目录

1. 术语表
2. 架构分层与两种运行时
3. MDP 契约
4. 时间模型：物理步、控制步、horizon
5. Manager-Based runtime
6. 数据采集
7. 策略与网络更新
8. 课程学习
9. Reset 与 episode 生命周期
10. 域随机化（DR）
11. 配置系统
12. 数值实例：4090 / 4096 envs
13. 日志、checkpoint、sim2sim
14. 调参与排障
15. 扩展点
16. 代码索引
- 附录 A：核心公式速查
- 附录 B：一页纸总结

> 约定：本文中的「轮」指一次 training iteration；「控制步」指一次 `env.step`；
> 「物理子步」指一次 backend physics step。代码行号基于 v1.6.4，后续版本可能漂移。

---

## 1. 术语表

### 1.1 MDP 与数据

| 术语 | 在 UniLab 中的含义 |
|---|---|
| **MDP** | 马尔可夫决策过程 `(S, A, P, R, γ)`；UniLab 把它落地为「观测字典 + 动作张量 + 奖励 + 终止/截断」。 |
| **state** | 物理引擎里的完整状态（qpos/qvel 等），不等于策略看到的 observation。 |
| **observation** | 策略输入。`TorchEnvState.obs` 是 `dict[str, Tensor]`，必有 `obs`，可选 `critic`。 |
| **obs group** | 观测分组，例如 `policy`/`actor` 给 actor，`critic` 给 value function；`obs_groups_spec` 记录每组维度。 |
| **action** | 策略输出，形状 `(num_envs, action_dim)`；由 ActionTerm 映射为 backend 控制量。 |
| **reward** | 标量奖励，`(num_envs,)`；默认按 `dt` 缩放（`scale_rewards_by_dt`）。 |
| **episode** | 从 reset 到 termination/truncation 的一段轨迹。 |
| **control step / env step** | 调用一次 `env.step(actions)`；对应一个 `ctrl_dt`。 |
| **physics step / substep** | 后端推进一次物理；对应一个 `sim_dt`。一个 control step 含 `sim_substeps` 个。 |
| **horizon** | 一次采集覆盖多少个 control step；PPO 的 `num_steps_per_env`，例如 24。 |
| **rollout** | 一次采集得到的一段轨迹数据；PPO 的 `[T, N, ...]` 张量。 |
| **transition** | 一条 `(obs, action, reward, done, truncated, next_obs)` 记录。 |
| **batch** | 一次梯度更新使用的样本集合。 |
| **replay buffer** | off-policy 的循环经验池，存历史 transition。 |
| **on-policy** | 只用当前策略刚采的数据更新；PPO/APPO 的基本形态。 |
| **off-policy** | 可以用旧策略产生的数据更新；SAC/FlashSAC。 |

### 1.2 算法

| 术语 | 含义 |
|---|---|
| **PPO** | Proximal Policy Optimization；用 clipped ratio 限制策略更新幅度。 |
| **GAE** | Generalized Advantage Estimation；`A_t = δ_t + γλA_{t+1}`。 |
| **APPO** | Asynchronous PPO；collector 与 learner 异步，使用 V-trace 修正 off-policy 偏差。 |
| **V-trace** | 用截断的重要性采样比 `ρ`、`c` 计算 value target 与 advantage。 |
| **SAC** | Soft Actor-Critic；最大化「回报 + 熵」，使用 Q 网络、target 网络、温度 α。 |
| **FlashSAC** | UniLab 的 SAC 加速实现：categorical critic、CUDA graph、off-policy 采集/更新重叠。 |
| **categorical critic (C51)** | 不直接回归 Q 值，而是回归 101 个 atom 上的分布；`num_atoms=101`。 |
| **target network** | 延迟更新的网络副本，用于稳定 TD target；软更新系数 `tau`。 |
| **temperature α** | SAC 的熵温度；控制探索强度。 |
| **policy_frequency** | 每 N 次 critic 更新做一次 actor 更新。 |
| **target_frequency** | 每 N 次更新做一次 target 网络软更新。 |
| **whole-cycle CUDA graph** | 把整个 `updates_per_step` 更新周期捕获成一张 CUDA graph，稳态直接 replay。 |
| **DP** | Data Parallel；多 rank 各持一份 learner/collector，梯度 all-reduce。 |

### 1.3 运行时与配置

| 术语 | 含义 |
|---|---|
| **Manager** | 负责一类 MDP 逻辑的容器：action/observation/reward/termination/event/command/curriculum/metrics/recorder/reset owner。 |
| **term** | Manager 里的一个具体项，例如一个 reward term、一个 DR event。 |
| **owner YAML** | 一个 `task × backend` 组合的唯一配置入口，路径 `conf/<algo>/task/<task>/<backend>.yaml`。 |
| **registry** | 任务名 → cfg 工厂 + 每个后端的 env 工厂；由 `ensure_registries()` 显式导入。 |
| **capability** | 后端显式声明的可选能力；未声明就 fail closed，不做 `hasattr` 探测。 |
| **HOST_BRIDGE** | 物理在 CPU、在声明边界做 H2D/D2H 的数据平面（MuJoCo 等）。 |
| **DEVICE_RESIDENT** | 物理在 CUDA、状态常驻 device 的数据平面（MJWarp/Newton/Genesis 等）。 |
| **IPC** | 进程间通信：共享内存 ring、Queue、信号量、权重同步。 |
| **inference ring** | off-policy 的 obs/action 共享内存环，collector 与 learner 交换推理请求。 |
| **replay ingress** | collector 写入的有界 host slot；learner 增量拷进 device ring。 |
| **cold path / hot path** | init/materialize/cache vs `step`/`reset`/interval DR。热路径禁止解析 XML 或探测后端私有属性。 |
| **evidence grade** | Registered → Configured → Tested → Benchmarked → Recommended。 |
| **sim2sim** | 跨后端回放契约：DENYLIST 必须一致，WARNING_LIST 只报告，ALLOWLIST 可不同。 |

---

## 2. 架构分层与两种运行时

### 2.1 五层所有权

```
L4  scripts/ + cli.py                       只做装配
L3  rl/{adapters,algos,runtime,logging}     learner / collector / IPC / 权重同步
L2  conf/ + registry + config_adapter       owner YAML → typed cfg → env 实例
L1  base/torch_env.py + envs/ + managers    MDP 语义、step/reset、观测/奖励
L0  unisim.backend.SimBackend               物理状态、step、reset、DR、play 能力
```

依赖只能向下。跨层问题必须在 owner 层修：

- backend 差异 → backend adapter / capability；
- MDP 语义 → env / Manager term；
- task×backend 组合 → owner YAML；
- collector/learner 生命周期 → runner / IPC；
- scripts 只做流程装配。

### 2.2 同步路径 vs 异步路径

**PPO（同步）**

```
单进程：
  OnPolicyRunner
    ├─ VecEnvAdapter → TorchEnv.step
    └─ 采集 24 步 → GAE → 20 个梯度步 → checkpoint
```

**APPO / off-policy（异步）**

```
collector 子进程（spawn）
    env.step ↔ 共享内存 / Queue
        ↑                  ↓
        └── learner（主进程，CUDA/MPS）
             ├─ 更新网络
             └─ 发布新权重或直接提供动作
```

| | PPO | APPO | SAC / FlashSAC |
|---|---|---|---|
| 进程 | 单进程 | learner + collector | learner + collector |
| collector 跑 actor？ | 不适用 | 是，本地 actor 副本 | **否**，动作由 learner 推理 |
| 数据通道 | 进程内张量 | `TensorRolloutRingBuffer` | `ReplayBuffer` + `SharedInferenceRing` |
| 权重同步 | RSL-RL 内部 | `SharedWeightSync` | 不需要；learner 只有一份 actor |

### 2.3 为什么 off-policy 的 collector 不跑 actor

如果 collector 也跑 actor，就需要每次更新后把权重从 learner 拷回 collector，权重版本会漂移。UniLab 的做法是：

- collector 只负责 **环境 + 物理 + reset**；
- 每步把 obs 放进 `SharedInferenceRing`，等 learner 回传 action；
- learner 的 actor 就是唯一策略，推理和训练共用同一实例。

代价是推理往返延迟；收益是权重永远最新，且不需要 `SharedWeightSync`。

---

## 3. MDP 契约

### 3.1 形式化映射

UniLab 没有把 MDP 写成一个 Python 类，而是拆成 Manager term + 配置。形式化对应关系：

| MDP | UniLab |
|---|---|
| 状态 `s_t` | 物理后端状态（qpos/qvel/传感器） |
| 观测 `o_t` | `TorchEnvState.obs["obs"]`（+ 可选 `obs["critic"]`） |
| 动作 `a_t` | `step(actions)` 的输入，经 ActionTerm 映射为控制量 |
| 转移 `P` | `backend.step_tensor(ctrl, sim_substeps)` |
| 奖励 `r_t` | `RewardManager.compute(dt)` |
| 终止 | `TerminationManager.terminated` |
| 截断 | `TerminationManager.time_outs` |
| 折扣 `γ` | 算法配置 `algo.gamma` |
| episode 上限 | `env.max_episode_seconds` / `max_episode_steps` |

### 3.2 `TorchEnvState`

`src/unilab/base/torch_env.py` 定义：

```python
@dataclass
class TorchEnvState:
    obs: dict[str, torch.Tensor]       # 必有 "obs"，可选 "critic"
    reward: torch.Tensor               # (num_envs,)
    terminated: torch.Tensor           # (num_envs,) bool
    truncated: torch.Tensor            # (num_envs,) bool
    info: dict[str, Any]               # "steps"、"timing"、"log" 等
    final_observation: dict[str, torch.Tensor] | None
```

契约要点：

- `obs` 是 **dict**，不是扁平 tensor。
- `obs` 的 key 必须与 `obs_groups_spec` 完全一致。
- 所有公开浮点输出是 `float32`，在 env device 上。
- `reward`/`terminated`/`truncated` 形状 `(num_envs,)`。
- `info["steps"]` 是 `int64` 的 episode 计数器。
- 公开的 `obs/reward/terminated/truncated` 每步都是 **fresh、调用方拥有** 的张量，不与 Manager 内部缓冲别名。
- `final_observation` 只在终止步有意义，存 reset 前的观测。

### 3.3 观测分组

```python
obs_groups_spec = {"obs": 98, "critic": 101}
```

- `obs` 是 actor 唯一输入，必需。
- `critic` 是可选的 privileged 观测；没有时 critic 回退到 `obs`。
- 运行时不承认 `privileged` 作为第三个 key；第三方库的 `privileged_obs` 只在 adapter 边界做名字映射。
- `policy_observation_group` / `critic_observation_group` 把 Manager 的 group 名映射到这两个公共 key。

### 3.4 动作空间

- `action_space` 是 `gym.spaces.Box`，形状 `(total_action_dim,)`，`float32`。
- `step(actions)` 要求动作是 contiguous、`float32`、在 env device。
- `ActionTerm` 负责把策略动作映射为 actuator 控制量，例如：

```yaml
actions:
  joint_pos:
    _target_: unilab.envs.mdp.JointPositionActionCfg
    entity_name: robot
    actuator_names: [".*"]
    scale: 0.25
    use_default_offset: true
```

即 `target = default_joint_pos + 0.25 * action`。

### 3.5 episode、termination、truncation

- **termination**：任务失败（摔倒、越界、nan 等），`TerminationTermCfg.time_out=False`。
- **truncation**：时间上限，`TerminationTermCfg.time_out=True`。
- 两者都让 `done = terminated | truncated`，但语义不同：
  - 真终止：价值 target 不再 bootstrap；
  - 截断：仍用 `V(s_{t+1})` bootstrap。
- `is_finite_horizon=True` 时，`time_outs` 合并进 `terminated`，不再单独区分（见 `_compute_termination_and_reset_flags`）。
- `max_episode_steps = int(max_episode_seconds / ctrl_dt)`；`_compute_truncated` 在 `steps > max_steps - 1` 时置位。

### 3.6 奖励缩放

`RewardManager` 默认 `scale_by_dt=True`：

```
reward_buf = raw_value * weight * dt
```

`step_reward_extras()` 始终发布 **未乘 dt** 的加权 rate，用于日志 `reward/<term>`。这样不同控制频率的任务，累计回报量级可比。

### 3.7 有限性校验

- `finite_validation_mode`：
  - `"strict"`：每个检查点立即 host 同步并报错；
  - `"deferred"`（默认）：把 fail-closed verdict 累积在 device 上，每 `finite_validation_interval` 步在固定边界统一 poll。
- `autoreset_cuda_graph=True` 要求 `deferred`，因为 graph 内不能 host 读。
- NaN/Inf 不会被静默清洗；观测的 `nan_policy` 可单独配置为 `disabled/warn/sanitize/error`，默认 `error`。

### 3.8 一个完整的 MDP 实例：G1 walk（PPO 配置）

以 `conf/ppo/task/g1_walk_flat/base.yaml` 为例：

**观测（policy 98 维）**

| term | 维度 | 来源 |
|---|---|---|
| `base_ang_vel` | 3 | `torso_gyro` sensor |
| `projected_gravity` | 3 | `torso_upvector` sensor |
| `joint_pos` | 29 | 关节相对默认位置 |
| `joint_vel` | 29 | 关节速度 |
| `actions` | 29 | 上一步动作 |
| `command` | 3 | `twist`：vx, vy, wz |
| `gait_phase` | 2 | 步态相位（sin/cos 两足） |

critic 额外加 `base_lin_vel` 3 维（`pelvis_local_linvel`），共 101 维。

**动作（29 维）**

- `JointPositionActionCfg`，`scale=0.25`，`use_default_offset=true`；
- 即 `target = default_joint + 0.25 * action`。

**指令（3 维）**

- `G1VelocityCommandCfg`，每 20s 重采样；
- 范围：`vx ∈ [-0.6, 1.0]`、`vy ∈ [-0.4, 0.4]`、`wz ∈ [-0.8, 0.8]`。

**奖励（节选）**

| term | 权重 | 作用 |
|---|---|---|
| `tracking_lin_vel` | +2.0 | 跟踪线速度 |
| `tracking_ang_vel` | +0.2 | 跟踪角速度 |
| `feet_phase` | +1.0 | 足端相位/摆高 |
| `feet_air_time` | +0.25 | 抬脚时间 |
| `lin_vel_z` | -1.0 | 抑制竖直速度 |
| `ang_vel_xy` | -0.25 | 抑制 roll/pitch 角速度 |
| `base_height` | -500.0 | 高度偏离 0.754m |
| `orientation` | -5.0 | 姿态惩罚 |
| `action_rate` | -0.01 | 动作变化率 |
| `pose` | -0.1 | 关节姿态偏离 |

**终止**

- `time_out`：20s 截断；
- `tilt`：倾角 > 25°；
- `base_height`：高度 < 0.55m。

**episode**

- 最多 1000 个控制步；
- 初始 episode 长度随机错开；
- reset 时机器人位姿在 x/y 平移 ±0.5m、yaw ±π 内随机，速度 ±0.5。

这个实例把所有层都串起来了：owner YAML 声明 term，Manager 构造 term，env 每步计算 98 维观测和标量奖励，PPO 用 24 步 rollout 更新。

---

## 4. 时间模型：物理步、控制步、horizon

### 4.1 三个时间尺度

`src/unilab/base/base.py` 的 `EnvCfg`：

```python
sim_dt: float        # 一个物理子步
ctrl_dt: float       # 一个控制步
max_episode_seconds: float
```

派生量：

```python
sim_substeps      = round(ctrl_dt / sim_dt)
max_episode_steps = int(max_episode_seconds / ctrl_dt)
```

`ManagerBasedRlEnvCfg.validate()` 要求 `ctrl_dt / sim_dt` 是整数倍，否则报错。

以 G1 walk 为例（`conf/ppo/task/g1_walk_flat/base.yaml`）：

| 量 | 值 |
|---|---|
| `sim_dt` | 0.006666666666666667 |
| `ctrl_dt` | 0.02 |
| `sim_substeps` | 3 |
| `max_episode_seconds` | 20.0 |
| `max_episode_steps` | 1000 |
| `action_dim` | 29 |
| policy obs | 98 |
| critic obs | 101 |

所以：

- 一个 `env.step` = 3 个物理子步；
- 一个 episode 最多 1000 个控制步 = 3000 个物理子步；
- PPO 的 horizon 24 = 24 个控制步 = 72 个物理子步。

### 4.2 一个控制步内部

```
policy action (N, 29)
  → ActionManager.process_public_action / apply_action
  → control (N, num_actuators)
  → backend.step_tensor(control, sim_substeps=3)
        ├─ physics step 1
        ├─ physics step 2
        └─ physics step 3
  → update_state:
        termination
        → reward
        → metrics
        → events (step / interval)
        → commands
        → observations
  → autoreset 选中行
  → 发布 TorchEnvState
```

### 4.3 substep 状态反馈

默认 `requires_substep_state_feedback=False`，后端一次性走完 `sim_substeps`。如果动作 term 需要 **每个物理子步都用最新状态重算控制**，则：

- `requires_substep_state_feedback=True`；
- `apply_substep_action()` 在每个子步之间被调用；
- `TorchEnv._step_physics` 会逐子步调用 `backend.step_tensor(ctrl, 1)`，并在子步之间等待 completion receipt。

这条路径比批量 stepping 慢，只用于确实需要状态反馈的控制（例如某些 OSC/阻抗控制）。

### 4.4 时间统计

`info["timing"]` 记录每个相位：

- `action_validate`
- `apply_action`
- `step_core`
- `update_state`（以及 `update_state_termination/reward/command/observation/...`）
- `reset_done`
- `env_step_total_ms`
- `env_step_other_cpu_ms`

`backend_*` 前缀是后端自己的计时。事件驱动的异步后端（Genesis/MJWarp）还会在 `info["completion"]` 发布 completion receipt，供 consumer 插入 stream 依赖。

---

## 5. Manager-Based runtime

### 5.1 为什么用 Manager

任务不是一个巨大的 `Env` 类，而是由可复用 term 拼装：

- observation term：读 sensor / 算特征；
- reward term：算某项奖励；
- termination term：判断失败/超时；
- event term：reset、DR、扰动；
- command term：采样目标；
- curriculum term：按训练进度调难度。

新增变体通常只需要写 owner YAML；需要新逻辑时，才在任务包里加 term。

### 5.2 十个 Manager

| Manager | 职责 | 关键方法 |
|---|---|---|
| `EventManager` | startup/reset/interval/step 事件，DR 与扰动 | `apply(mode, env_ids, dt)` |
| `CommandManager` | 目标采样与重采样 | `compute(dt)`、`reset`、`post_compute` |
| `ActionManager` | 动作切片、映射、应用到 actuator | `process_public_action`、`apply_action` |
| `ObservationManager` | 分组、拼接、noise/clip/scale/delay/history | `compute(update_history=True)` |
| `TerminationManager` | 汇总 terminated / time_outs | `compute()` |
| `RewardManager` | 加权求和、dt 缩放、逐 term 日志 | `compute(dt)` |
| `CurriculumManager` | 按 step 调整 reward/event/command/terrain | `compute(env_ids)` |
| `MetricsManager` | 定宽指标承载与发布 | `compute()`、`compute_substep()` |
| `RecorderManager` | pre-reset/post-reset/post-step 钩子 | `record_*` |
| `ResetOwnerManager` | 任务自有的融合 reset 事务 | `reset_transaction`、`reset_committed` |

空配置用 `Null*Manager` 代替，避免到处判空。

### 5.3 term 的两种写法

**函数式**：

```yaml
rewards:
  tracking_lin_vel:
    func: unilab.envs.mdp.track_linear_velocity
    weight: 1.0
    params: {std: 0.5, command_name: twist}
```

**类式**（需要缓存/状态）：

```yaml
events:
  randomize_mass:
    func: unilab.envs.mdp.RandomizeRigidBodyMass
    mode: reset
    params: {...}
```

类式 term 在冷路径由 Manager 实例化，签名 `(cfg, env)`，可以：

- 在 `__init__` 里解析 `SceneEntityCfg`、绑定 sensor view；
- 在 `__call__` 里返回 tensor；
- 实现 `reset(env_ids)` 做 per-episode 状态。

`SceneEntityCfg` 的解析只发生在构造期；热路径只读已缓存的 ID/view。

### 5.4 构造顺序

`ManagerBasedRlEnv._load_managers()`：

```
Event → Command(|Null) → Action → Observation → Termination → Reward
→ Curriculum(|Null) → Metrics(|Null) → Recorder(|Null) → ResetOwner(|Null)
```

这个顺序是固定的，因为后面的 Manager 可能依赖前面的缓存/绑定。

### 5.5 每个 step 的更新顺序

`_update_state_in_read_phase()`：

1. **termination**：先算 done，因为 reward 可能依赖 `is_terminated`，reset 也可能依赖终局状态。
2. **reward**：按 term 计算、加权、乘 dt。
3. **metrics**：推进 episode 级指标。
4. **events**：`step` 与 `interval` 模式；可能改物理状态，改完要刷新 read plan。
5. **commands**：推进计时，到期重采样；`post_compute` 发布指标。
6. **observations**：最后算，因为观测可能包含 command、`last_action`、终止标志等。

### 5.6 观测流水线

`ObservationTermCfg` 的顺序：

```
compute → noise → clip → scale → delay → history
```

- **noise**：`UniformNoiseCfg` / `GaussianNoiseCfg` / `ConstantNoiseCfg`；`enable_corruption` 控制是否在训练时启用。
- **clip**：裁剪到 `[min, max]`。
- **scale**：逐维或标量缩放。
- **delay**：模拟传感器延迟，`delay_min_lag`/`delay_max_lag`、`delay_per_env`、`delay_hold_prob`、`delay_update_period`。
- **history**：保留过去 `history_length` 步；`flatten_history_dim=True` 时拼进观测维度。

Group 级配置：

- `concatenate_terms=True`：组内 term 拼成一个 tensor；
- `enable_corruption`：是否加噪；
- `nan_policy`：`disabled/warn/sanitize/error`；
- `history_length`：组级历史覆盖。

### 5.7 奖励

`RewardTermCfg`：

- `weight`：权重，可为负；
- `func`：计算函数或类；
- `params`：传给 term 的参数；
- `reward_pack_names`：一个 term 一次读多个输出时的有序名字。

`RewardManager.compute(dt)`：

- 对每个 term 调用，校验返回 `torch.Tensor`、`float32`、`(num_envs,)`、正确 device；
- 累加 `raw * weight`；
- 若 `scale_by_dt`，再乘 `dt`；
- 发布逐 term 均值（未乘 dt）用于日志。

### 5.8 终止

`TerminationTermCfg.time_out`：

- `False`：失败终止，写入 `terminated`；
- `True`：时间截断，写入 `time_outs`。

`TerminationManager.compute()` 汇总所有 term，并发布逐 term 的 episode 计数（用于 `Episode_Termination/<term>` 日志）。

### 5.9 指令

`CommandTermCfg`：

- `resampling_time_range`：`[min, max]` 秒；到期后重采样；
- 每个环境独立计时；
- `reset`/`refresh_reset`/`post_compute_reset` 是 reset 边界的钩子；
- `metrics` 由 term 自己维护，reset 时发布。

G1 walk 的 `twist` 指令是 `UniformVelocityCommandCfg`，范围 `lin_vel_x/lin_vel_y/ang_vel_z`。

### 5.10 事件与 DR

`EventTermCfg.mode`：

| mode | 何时触发 | 典型用途 |
|---|---|---|
| `startup` | 初始化一次 | per-env 固定随机化（质量、摩擦等） |
| `reset` | 每次 episode reset | 初始位姿、每 episode 的 DR |
| `interval` | 周期性，`interval_range_s` | 推搡、外部扰动 |
| `step` | 每个 env step | 力生命周期、逐 step 状态 |

- `is_global_time=True`：所有环境共享定时器；否则每个环境独立。
- `min_step_count_between_reset`：reset 模式的最小间隔，避免频繁 reset 时事件反复触发。
- DR 能力由 backend capability 协商；未声明的 term fail closed。
- reset DR 的写入走 `ResetStateTransaction`，最终由 backend 的 packed reset 一次提交。

### 5.11 Metrics 与 Recorder

- `MetricsManager`：episode 级指标，支持 `per_substep`；reset 时清状态。
- `RecorderManager`：三个钩子 `record_pre_reset`、`record_post_reset`、`record_post_step`，用于记录轨迹/生命周期计数。

---

## 6. 数据采集

### 6.1 PPO：进程内 on-policy rollout

入口：`src/unilab/scripts/train_rsl_rl.py`。

数据流：

```
OnPolicyRunner
  for t in range(num_steps_per_env):
      actions = alg.act(obs, critic_obs)
      obs, rewards, dones, infos = vec_env.step(actions)
      alg.process_env_step(rewards, dones, infos)
      storage.add(obs, actions, rewards, dones, values, log_probs, time_outs)
  alg.compute_returns(last_critic_obs)
  for epoch in range(num_learning_epochs):
      for minibatch in ...:
          alg.update()
```

`RslRlVecEnvAdapter.step()` 的关键语义：

- `dones = terminated | truncated`；
- `infos["time_outs"] = truncated`，用于区分超时 bootstrap；
- `infos["log"] = state.info["log"]`，透传 reward/termination 指标；
- `obs` 被转成 TensorDict：`{"actor", "policy", "critic"?}`；
- `episode_returns/lengths` 在 adapter 内维护，done 行清零。

PPO 的 rollout storage 形状：

```
[T, N, obs_dim]       # policy obs 与 critic obs 分开
[T, N, action_dim]
[T, N]                # log_prob / value / reward / done / time_out
```

以 4096 envs、horizon 24 为例：

- 每轮新样本：`4096 × 24 = 98,304`；
- 每轮物理子步：`98,304 × 3 = 294,912`；
- 存储约 100MB（见 12.1）。

PPO **没有 IPC**：env、storage、learner 在同一进程，数据是进程内张量。

### 6.2 APPO：collector 本地 actor + rollout ring

入口：`src/unilab/scripts/train_appo.py`。

进程模型：

```
learner
  ├─ TensorRolloutRingBuffer（4 个 slot）
  ├─ SharedWeightSync（actor + critic 各一套）
  └─ spawn collector

collector
  ├─ 用 EnvFactory 造 env
  ├─ 本地持有 actor/critic 副本
  ├─ 每步：actor 前向 → env.step → 写 ring
  └─ 定期检查 weight version，必要时 read_weights_into
```

- collector 每轮采 `steps_per_env` 步，写入 `[T, N, ...]` 的 ring slot。
- learner 等待可用 slot，把所有 slot stage 成 time-major `[T, K*N, ...]`，再算 V-trace 目标。
- 更新后 `SharedWeightSync.write_weights(actor/critic.state_dict())`，collector 下一轮读取。
- 超时行用 `truncated & ~terminated` 作为 bootstrap 掩码。

### 6.3 SAC / FlashSAC：collector 不跑 actor

入口：`src/unilab/scripts/train_offpolicy.py`（SAC/FlashSAC 共享）。

进程模型：

```
learner（GPU）
  ├─ actor / critic / target / optimizers
  ├─ DeviceReplayPipeline（device ring + hot/cold slots）
  ├─ SharedInferenceRing（obs/action 共享内存）
  └─ spawn collector

collector（CPU 物理）
  ├─ 用 EnvFactory 造 env
  ├─ 不加载 actor
  └─ 循环：
       发布 obs → 等 action → env.step → ReplayBuffer.add_batch
```

一次同步周期（`env_steps_per_sync=1`）：

1. collector 把 4096 个环境的当前 obs 写进推理环，阻塞等 action。
2. learner 服务推理：`no_grad` 采样动作，发布回环。
3. learner release tick，冻结下一次预取的 `min_snapshot_ptr`。
4. collector 拿到动作后 `env.step`，把 4096 条 transition 写进有界 ingress。
5. learner 后台把 ingress 增量拷进 device ring；下一次 batch 从 cold slot 预取，和当前更新重叠。

关键设计：

- **有界 ingress**：深度默认 2 的共享内存 slot + 信号量；满了会背压/丢弃并计数，不会无限涨内存。
- **device ring**：完整 replay 在 learner device 上，容量 `replay_buffer_n × num_envs`。
- **hot/cold 双缓冲**：当前更新用 hot slot，后台为下一轮 gather cold slot；下个 iteration swap。
- **terminal patching**：timeout 行的 `next_obs` 用 `final_observation` 覆盖，避免把 reset 后的新状态当成 next state。
- **timeout mask**：replay 里存 `truncated & ~terminated`，TD target 用它做 bootstrap。
- **fp16 存储**：`replay_storage_dtype: float16` 只量化 obs/action/critic 列，reward/done/truncated 保 fp32。

### 6.4 IPC 一览

| 数据 | 通道 | 说明 |
|---|---|---|
| off-policy 推理请求/响应 | `Queue(maxsize=1)` + `SharedInferenceRing` | obs/action 共享内存 |
| off-policy 指标 | `Queue(maxsize=100)` | 满时丢最旧 |
| off-policy transitions | `ReplayBuffer` 有界 ingress | 深度 2，信号量控制 |
| APPO rollout | `TensorRolloutRingBuffer` | 每字段一块共享内存，4 个 slot |
| APPO 权重 | `SharedWeightSync` | 一块共享内存 + version + Lock |
| 错误上报 | error pipe | collector 异常回传父进程 |
| 梯度 | NCCL/FileStore | `DpParameterSync` |

### 6.5 collector 生命周期

`AsyncRunner`：

- `mp.get_context("spawn")`；`EnvFactory` 必须按引用可 pickle（顶层函数或 `partial`）。
- `_collector_entry_wrapper` 安装父进程 watchdog；父进程被 SIGKILL 时 collector 不会变孤儿。
- collector 忽略 SIGINT，Ctrl+C 由 learner 统一处理。
- `close()`：set stop_event → join(10s) → terminate → join(5s) → 清理共享资源。
- 错误通过 error pipe 回传，父进程 `collector_error_guard` 统一抛出。

---

## 7. 策略与网络更新

### 7.1 PPO

**目标**：

```
L = L_clip + c_v * L_value - c_e * H
```

- `L_clip = E[min(ρ A, clip(ρ, 1-ε, 1+ε) A)]`
- `ρ = π_new(a|s) / π_old(a|s)`
- `L_value`：clipped value loss（`use_clipped_value_loss`）
- `H`：熵
- `c_v=1.0`、`c_e=0.01`、`ε=0.2`

**GAE**：

```
δ_t = r_t + γ V(s_{t+1}) - V(s_t)
A_t = δ_t + γλ A_{t+1}
return_t = A_t + V(s_t)
```

- `γ=0.99`、`λ=0.95`；
- 截断行用 `time_outs` bootstrap；真终止行 `V(s_{t+1})=0`。

**更新循环**：

```
num_learning_epochs = 5
num_mini_batches = 4
→ 每轮 20 个梯度步
→ 每个 mini-batch 24,576 条样本（98,304/4）
```

**自适应 KL**：

- `desired_kl=0.01`；
- KL 太大 → lr 除以 `adaptive_lr_factor`；
- KL 太小 → lr 乘以 `adaptive_lr_factor`；
- lr 限制在 `[1e-5, 1e-2]`。

**梯度**：

- `max_grad_norm=1.0`；
- Adam，初始 `lr=1e-3`。

### 7.2 APPO

APPO 的核心是 **V-trace**，因为 collector 和 learner 的策略版本不同：

```
ρ_t = π_target(a_t|s_t) / π_behavior(a_t|s_t)
c_t = min(ρ_t, c_bar)
δ_t = ρ_t * (r_t + γ V(s_{t+1}) - V(s_t))
V-target = V(s_t) + Σ γ^{j-t} (Π c) δ_j
advantage = ρ_t * (r_t + γ V(s_{t+1}) - V(s_t)) + ...
```

实现上：

- `compute_vtrace_advantages` 用 behavior log-prob、target log-prob、reward、value、bootstrap value 计算 `vs` 与 `advantages`；
- `ρ` 截断在 `clip_rho`，`c` 截断在 `clip_c`；
- 递推形式：`A_t = ρ_t (r_t + γ V_{t+1} - V_t) + γ c_t A_{t+1}`；
- 反向 scan 在 host 上做有界循环，但 carrier 仍是 Torch tensor。

更新：

- `process_batch` 先算 V-trace targets；
- `update` 做 `num_learning_epochs × num_mini_batches` 的 clipped PPO 更新；
- advantage 在 mini-batch 内标准化；
- 更新后 `write_weights` 回 collector。

### 7.3 SAC / FlashSAC

两者都是 **distributional SAC**：

- critic 输出 101 个 atom 的 logits（`num_atoms=101`）；
- support 是 `linspace(critic_min_v, critic_max_v, 101)`，默认 `[-5, 5]`；
- TD target 在 support 上做投影（`compute_categorical_td_target`）：
  ```
  target_bin_values = r + bootstrap * γ * (support - α * logπ)
  ```
  其中 replay 的 `done = terminated | truncated`，`truncated = timeout & ~terminated`，
  `bootstrap = clamp(1 - done + truncated, 0, 1)`；真终止行不 bootstrap，超时行仍 bootstrap；
- 两个 Q 网络取 min（twin critic）；
- actor loss：
  ```
  L_actor = E[α * logπ(a|s) - min(Q1, Q2)(s,a)]
  ```
- 温度 α：目标熵默认 `action_dim * 0.5 * log(2πeσ²)`，`σ=target_sigma=0.15`；
- `policy_frequency=2`：每 2 次 critic 更新做 1 次 actor；
- `target_frequency=1`：每次更新软更新 target；
- `tau=0.05`。

FlashSAC 额外：

- `actor_config` 支持注入自定义 actor（`builder: pkg.module:callable`），actor 可自带 aux loss；
- `actor_semantics` 写进 checkpoint，加载时 fail-closed 校验；
- 自定义 actor 与 whole-cycle graph 不兼容，请求时报错；
- `n_step=1`；
- reward normalizer：`normalize_reward=true`，`normalized_g_max=5.0`；
- obs normalization 可选（默认 false）；
- AMP 默认开启。

### 7.4 网络更新的执行顺序

每个 update：

1. `optimizer.zero_grad()`
2. forward + loss
3. `loss.backward()`
4. 若非有限：跳过该次更新（`_finite_check_ok`）
5. 若 AMP：`scaler.unscale_` → `clip_grad_norm_` → `scaler.step` → `scaler.update`
6. 否则：`clip_grad_norm_` → `optimizer.step`
7. scheduler 前进（FlashSAC 的 LR scheduler 在 whole-cycle 外/内按配置）
8. 记录指标（`Loss/critic`、`Loss/actor`、`Q/...`、`Alpha` 等）

DDP/DP 路径：

- backward 后、step 前做梯度 all-reduce；
- FlashSAC 把 all-reduce 节点也捕获进 whole-cycle graph；
- 关进程组前必须先 `set_gradient_sync(None)`，再关闭 graph/communicator。

### 7.5 whole-cycle CUDA graph

`WholeCycleLearnerMixin`：

- 首次 `update_cycle`：
  1. 用 `large_batch` 做 dry-run，恢复模型/优化器/scheduler/RNG；
  2. `torch.cuda.graph(graph)` 捕获 `_run_update_cycle_core`；
  3. `_run_update_cycle_core` 内循环 `updates_per_step` 次：
     - 按 `policy_frequency` 决定是否 actor；
     - `update_critic`；
     - `update_actor`；
     - 按 `target_frequency` 软更新 target。
- 稳态：`graph.replay()`，输入 batch 通过静态 buffer `copy_` 进去。
- 捕获失败：
  - DP 路径必须 raise（混合 eager/graph 的 collective 会挂）；
  - 非 DP 可回退 eager。
- 图失效条件：优化器状态、hook、checkpoint 恢复等变化；恢复 checkpoint 后重置 graph。

### 7.6 checkpoint

| 算法 | `model_*.pt` 内容 |
|---|---|
| PPO | 上游 rsl-rl 状态 + `unilab_logger_state` + 可选 `unilab_env_training_state` |
| APPO | `actor` / `critic` / `optimizer` |
| SAC | actor、Q、target、`log_alpha`、三个 optimizer、obs normalizer、`update_count` |
| FlashSAC | SAC 内容 + temperature、三个 scheduler、`actor_semantics`、reward normalizer |

- replay buffer **不进 checkpoint**；resume 后从空 buffer 重新预热。
- `run_config.json` 存配置、git 信息、sim2sim 契约快照；play 时先校验。
- PPO 的 `unilab_logger_state` 是必需的；pre-patch checkpoint 会被拒绝。

---

## 8. 课程学习

### 8.1 CurriculumManager

- 每个 term 在 `compute(env_ids)` 里根据 `env.common_step_counter` 或 episode 统计调整参数；
- 在 **reset 之前** 调用，因此能读到终局 episode 的状态；
- `reset_scoped` 标记的 term 接收 `env_ids`，只更新被 reset 的行；
- term 返回的 state 会以 `Curriculum/<term>/<key>` 写入 reset log。

### 8.2 声明式 stage term

`src/unilab/envs/mdp/curriculums.py` 提供：

| term | 作用 |
|---|---|
| `reward_curriculum` | 按 step 调整 reward term 的 `weight`/`params` |
| `termination_curriculum` | 调整 termination term 的 `params`/`time_out` |
| `command_curriculum` | 调整 command term 的字段（如 `ranges`） |
| `event_curriculum` | 调整 event term 的字段/参数 |
| `terrain_levels_by_progress` | 按训练进度解锁地形行 |

stage 表在构造期校验：

- `step` 必须非递减；
- 未知字段/未知 param key fail closed；
- 目标 term 必须存在。

示例：

```yaml
curriculum:
  action_rate_ramp:
    func: unilab.envs.mdp.reward_curriculum
    params:
      reward_name: action_rate
      stages:
        - {step: 0, weight: -0.1}
        - {step: 12000, weight: -0.4}
        - {step: 24000, weight: -1.0, params: {max_vel: 1.0}}
```

### 8.3 G1 的惩罚课程

`conf/sac/task/g1_walk_flat/base.yaml`：

```yaml
curriculum:
  penalty_scaling:
    func: unilab.tasks.locomotion.g1.manager_terms.G1PenaltyCurriculum
    params:
      initial_scale: 0.0625
      min_scale: 0.0625
      max_scale: 0.125
      level_down_threshold: 150.0
      level_up_threshold: 750.0
      degree: 0.001
```

含义：

- 惩罚项初始乘以 0.0625；
- episode 长度低于 150 步降档（最低 0.0625）；
- 高于 750 步升档（最高 0.125）；
- `degree` 控制每档变化幅度。

这是「先学会走，再加重惩罚」的典型课程。

### 8.4 课程与 reset 的交互

- curriculum 在 reset 前计算，读取的是 **终局** episode 状态；
- reset 后 `episode_length_buf` 和 `info["steps"]` 清零；
- 课程 term 的 state 通过 reset log 发布，训练器按 `Curriculum/...` 记录；
- masked autoreset（固定形状）要求 curriculum 支持 `ResetSelection`；当前 `CurriculumManager` 会报告 blocker，因此默认 eager 路径更兼容。

---

## 9. Reset 与 episode 生命周期

### 9.1 两种选择器

| 选择器 | 形态 | 用途 |
|---|---|---|
| `env_ids` | 一维 int64 行索引 | 公开 `reset(env_ids)`、eager autoreset |
| `ResetSelection` | 固定全宽 bool mask + `arange` | 无 host 同步的 masked autoreset、CUDA graph |

`ResetSelection` 的意义：

- 行数不固定会导致 kernel 形状依赖数据，还要 `nonzero` host 同步；
- 固定 mask 让所有参与者做全宽 masked 更新，形状恒定，可捕获进 CUDA graph；
- 参与者必须显式声明 `supports_reset_selection=True`，否则 env 在 init 时报 blocker。

### 9.2 eager autoreset

`TorchEnv._reset_done_envs`：

1. `done = terminated | truncated`；
2. 若没有 done 行，直接返回（无 host 读时用 `done_active` 跳过）；
3. `done_env_ids = nonzero(done)`；
4. 把当前 obs 拷进 `final_observation`；
5. `reset(done_env_ids)`；
6. 把新 obs 按 done mask scatter 回全宽 obs；
7. reset info 按 mask scatter；
8. 记录 timing。

### 9.3 masked autoreset

`_masked_autoreset_body`：

- 每个 step 都跑，不管有没有 done；
- `done` 来自 `ResetSelection.mask`，由 `terminated | truncated` 原地写入；
- 所有缓冲固定地址；
- 不读 host，所以可以整体捕获成一张 CUDA graph；
- 代价：即使没有 done 行，reset 采样器也会消耗 RNG；同 seed 轨迹与 eager 路径不同。

要求：

- `finite_validation_mode='deferred'`；
- 所有 reset 参与者支持 `ResetSelection`；
- backend 声明 `external_graph_capture`；
- CUDA device。

### 9.4 Manager 的 reset 顺序

`ManagerBasedRlEnv._reset`：

1. `recorder_manager.record_pre_reset(env_ids)`；
2. `curriculum_manager.compute(env_ids)`（读终局状态）；
3. event reset：
   - `event_manager.apply(mode="reset")`；
   - reset owner 或 `command_manager.reset`；
4. 清零 `episode_length_buf`、`info["steps"]`、控制、manual pending；
5. 依次 reset：
   ```
   observation → action → reward → metrics → curriculum → event → termination
   ```
   reset owner 可以接管 observation/action/metric 的 reset；
6. refresh read plan；`command_manager.refresh_reset` / `post_compute_reset`；
7. `observation_manager.compute(update_history=True, env_ids=env_ids)` 产出 reset 后观测；
8. scatter 新 obs 到全宽；发布 log；
9. 清 reset flags；`record_post_reset`。

### 9.5 ResetStateTransaction 与 packed reset

`src/unilab/base/reset_state.py`：

- 把所有 reset 模式的状态/模型写入组合进一个 backend-owned packed 事务；
- 每个 lifecycle 只提交一次；
- 支持：
  - root 位姿/速度；
  - 关节位置/速度；
  - body mass/COM/inertia；
  - geom friction/size/solver；
  - joint damping/armature/friction；
  - actuator gains；
  - gravity；
  - mocap；
- 缺失字段、未选实体、未支持 term 都 fail closed。

`ResetOwner` 允许任务把多个 reset pass 融合成一个事务，但仍然是 Manager-owned，不是第二个环境入口。

### 9.6 final observation 与 timeout bootstrap

- `final_observation` 保存 reset 前的 obs；
- off-policy replay 用 `final_observation` 覆盖 timeout 行的 `next_obs`；
- PPO 通过 `infos["time_outs"]` 让 RSL-RL 对截断行 bootstrap；
- 真终止行不 bootstrap。

### 9.7 manual reset

`auto_reset=False` 时：

- env 不自动 reset；
- 终止行记录在 `_manual_reset_pending`；
- 下一次 `step` 前必须显式 `reset`，否则报错。

### 9.8 常见 reset 陷阱

| 现象 | 原因 |
|---|---|
| masked autoreset 初始化报 blocker | 某个 Manager/term/buffer 未声明 `supports_reset_selection` |
| CUDA graph 捕获失败 | backend 未声明 `external_graph_capture`，或不是 CUDA device |
| reset 后观测是旧值 | reset owner 接管了 observation reset，但没清 delay/history buffer |
| off-policy 的 next_obs 是 reset 后状态 | replay 没有用 `final_observation` patch timeout 行 |
| 课程读到 reset 后的计数 | curriculum 必须在 reset 前计算 |

---

## 10. 域随机化（DR）

- DR 的唯一生命周期是 **Manager event term**，没有独立 DR manager。
- 三种时机：
  - **startup**：初始化一次，per-env 常量；
  - **reset**：每 episode 采样；
  - **interval**：周期扰动。
- 能力协商：
  - `DomainRandomizationCapabilities.supported_reset_terms` / `supported_interval_terms`；
  - 未声明的 term fail closed；
  - `packed_reset` 是 Manager reset 的必需能力，缺失则 env 构造失败。
- reset payload：
  - `TensorResetRandomizationPayload` 是唯一公开 payload；
  - delta 项（如 `base_mass_delta`）由 packed composer 与 baseline 合成；
  - 未写列保留 per-env baseline。
- interval：
  - `IntervalRandomizationPlan.ops` 携带 `IntervalTermOp`；
  - payload 是 torch tensor 或 `TensorIntervalPayload`；
  - 跨 spawn collector 携带采样范围，不携带 device tensor。
- fixed variants：
  - `fixed_model_variants` 在构造期物化最终只读分配；
  - backend 在 first forward / CUDA graph capture 前完成 realization。

---

## 11. 配置系统

### 11.1 Owner YAML

```
conf/<algo>/config.yaml
conf/<algo>/task/<task>/base.yaml
conf/<algo>/task/<task>/<backend>.yaml
```

- `config.yaml`：算法超参、训练默认值、默认 task；
- `base.yaml`：共享任务契约（env + reward）；
- `<backend>.yaml`：后端身份、设备细节、被显式关闭的 term。

`training.task_name` 是 registry 键（PascalCase）；`training.sim_backend` 是身份字段，不是独立开关。

### 11.2 Hydra compose 到 typed cfg

```
Hydra compose
  → EnvConfigAdapter.build_task_env_cfg_override()
      - env 段
      - 根 reward: → cfg.rewards（resolve_reward_dict）
  → registry.make(task, sim_backend, override, num_envs)
      - materialize_env_config() → ManagerBasedRlEnvCfg()
      - apply_cfg_overrides()
          - _target_ → instantiate 具体 dataclass
          - func → hydra.utils.get_object 解析 callable
          - 未知字段报错
      - validate()
      - factory(cfg, num_envs, backend_type)
  → make_manager_based_rl_env
      - create_backend
      - ManagerBasedRlEnv
```

### 11.3 注册

- 生产代码直接调用 `register_env_config()` / `register_env()`；
- 装饰器 `@registry.envcfg` / `@registry.env` 是同一 API 的语法糖；
- `ensure_registries()` 导入：
  - `unilab.tasks` 的 `__unilab_registry_modules__`；
  - 第三方包的 `unilab.tasks` entry point；
  - `UNILAB_EXTRA_REGISTRY_PACKAGES`（测试用）。
- 注册在冷路径；场景物化、资产访问放在 `registry.make()` 之后。

### 11.4 结构化 config 镜像

`src/unilab/structured_configs.py` 是算法默认值的 dataclass 镜像，只给测试做一致性断言；运行时链路不 import 它。

### 11.5 CLI 路由

```
uv run train --algo <algo> --task <task> --sim <backend>
```

`cli.py`：

- 校验 algo/task/sim；
- 拼出 `task=<task>/<backend>` Hydra override；
- 选脚本：`train_<algo>.py`，PPO 特例 `train_rsl_rl.py`，APPO `train_appo.py`；
- eval 支持 fallback owner + `training.sim_backend` override（仍过 sim2sim 校验）。

---

## 12. 数值实例：4090 / 4096 envs

### 12.1 PPO：4096 × 24 × 500

配置：

```bash
uv run train --algo ppo --task g1_walk_flat --sim mujoco \
  algo.num_envs=4096 algo.num_steps_per_env=24 algo.max_iterations=500 \
  training.no_play=true
```

> 注意：`g1_walk_flat/base.yaml` 默认 `num_envs=2048`、`max_iterations=2200`；
> 这里的 4096/500 是命令行覆盖值。

| 量 | 计算 | 结果 |
|---|---|---|
| 每轮新样本 | 4096 × 24 | 98,304 |
| 每轮物理子步 | 98,304 × 3 | 294,912 |
| 500 轮新样本 | 98,304 × 500 | 49,152,000（约 49.2M） |
| 500 轮物理子步 | 294,912 × 500 | 147,456,000 |
| 每轮梯度步 | 5 epoch × 4 mini-batch | 20 |
| 每轮样本经过 | 98,304 × 5 | 491,520 |
| 每个 mini-batch | 98,304 / 4 | 24,576 |
| 每环境 500 轮 | 500 × 24 × 0.02s | 240 秒模拟时间 |

显存：

| 张量 | 大小 |
|---|---|
| policy obs `[24,4096,98]` | ≈ 38.5 MB |
| critic obs `[24,4096,101]` | ≈ 39.7 MB |
| actions `[24,4096,29]` | ≈ 11.4 MB |
| log_prob/value/reward/done/time_out | 各 ≈ 0.4 MB |
| 合计 | ≈ 90–100 MB |

墙钟时间近似：

```
T_轮 ≈ 98,304 / S_collect + T_update
T_总 ≈ 500 × T_轮
```

| 采集吞吐 | 每轮采集 | 500 轮（update 0.5s） |
|---|---|---|
| 5,000 steps/s | 19.7s | ≈ 2.8h |
| 10,000 steps/s | 9.8s | ≈ 1.4h |
| 20,000 steps/s | 4.9s | ≈ 45min |
| 40,000 steps/s | 2.5s | ≈ 25min |

4090 上瓶颈通常在 **CPU 推 4096 个 MuJoCo 场景**，不是 GPU。

### 12.2 FlashSAC：4096 × 500

配置（`conf/flashsac/task/g1_walk_flat/base.yaml` + `conf/flashsac/config.yaml`）：

```yaml
algo:
  num_envs: 4096
  batch_size: 2048
  updates_per_step: 8
  learning_starts: 49
  replay_buffer_n: 256
  policy_frequency: 2
```

| 量 | 计算 | 结果 |
|---|---|---|
| 每轮新样本 | 4096 × 1 | 4,096 |
| 每轮 learner 行 | 2048 × 8 | 16,384 |
| 复用比 | 16,384 / 4,096 | 4× |
| replay 容量 | 256 × 4096 | 1,048,576 行 |
| 学习开始阈值 | max(2048, 49×4096) | 200,704 行 ≈ 第 49 轮 |
| 500 轮新样本 | 4096 × 500 | 2,048,000 |
| 500 轮 learner 行 | 16,384 × 500 | 8,192,000 |
| 500 轮 actor 更新 | (8/2) × 500 | 2,000 |
| 每环境 500 轮 | 500 × 0.02s | 10 秒模拟时间 |

replay 显存：

```
一行宽度 = 2×98 + 29 + 3 + 2×101 = 430 列
fp16 列 = 427，fp32 标量 = 3
≈ 427×2 + 3×4 = 866 B/行
× 1,048,576 ≈ 0.9 GB
```

float32 约 1.8 GB。

墙钟近似：

```
T_轮 ≈ max(4096 / S_collect, T_update_cycle) + 同步开销
```

| 采集吞吐 | 每轮采集 | 500 轮理想时长 |
|---|---|---|
| 5,000 steps/s | 0.82s | ≈ 7min |
| 10,000 steps/s | 0.41s | ≈ 3.5min |
| 20,000 steps/s | 0.20s | ≈ 2min |

注意：500 轮对 off-policy 很短（每环境只有 500 个控制步，不到一个 20s episode）。G1 walk 默认 `max_iterations: 5000`。

### 12.3 对比

| | PPO | FlashSAC |
|---|---|---|
| 每轮新样本 | 98,304 | 4,096 |
| 500 轮新样本 | 49.2M | 2.05M |
| 数据复用 | 无（on-policy） | 每轮 4× |
| 采集/更新 | 串行 | 重叠 |
| 500 轮模拟时间/环境 | 240s | 10s |
| 适用阶段 | 稳定、可复现的基线 | 追求样本/墙钟效率 |

---

## 13. 日志、checkpoint、sim2sim

### 13.1 日志

- `run_config.json`：配置、run 元数据、git 信息、`contract_snapshot`。
- TensorBoard/W&B：
  - `Loss/*`
  - `reward/<term>`
  - `Episode_Termination/<term>`
  - `Curriculum/*`
  - collector/learner timing、replay fill、ingress 指标（off-policy）。
- `info["timing"]`：每步相位耗时，用于定位瓶颈。
- off-policy 还可输出 Perfetto timeline（`trace_event.py`）。

### 13.2 checkpoint 与 resume

- 保存频率：`algo.save_interval`。
- PPO：`model_*.pt` + `unilab_logger_state` + 可选 env training state。
- off-policy：learner state dict；`update_count` 用于 resume 的下一 iteration。
- replay 不保存；resume 后重新预热。
- FlashSAC 恢复 checkpoint 会重置 whole-cycle graph。

### 13.3 sim2sim

`src/unilab/utils/sim2sim.py`：

- DENYLIST：必须一致（策略 I/O、obs/action 定义、网络维度、ctrl_dt 等）；
- WARNING_LIST：差异只报告；
- ALLOWLIST：可不同（sim_backend、scene、play_steps、noise_config）；
- 训练把 `contract_snapshot` 写进 `run_config.json`；
- play 在构造 env 前校验；
- checkpoint 维度不匹配时抛出 `CrossBackendIncompatibleError`。

---

## 14. 调参与排障

### 14.1 吞吐

- 先看 `Steps per second` / `Collection time`。
- 若采集占 95%：
  - CPU 核数/频率、mjbatch 线程、接触数；
  - `env.cpu_ids` 绑核；
  - 降低 `num_envs` 或 `sim_substeps`（减小 `ctrl_dt/sim_dt`）。
- 若 learner 慢：
  - `updates_per_step`、`batch_size`；
  - AMP、`torch.compile`、whole-cycle graph；
  - replay `storage_dtype`（fp16）。

### 14.2 carrier 设备

- `collector_tensor_device=auto`：CUDA learner → CUDA carrier。
- 若 Manager 计算很轻、H2D/D2H 往返贵，可试 `cpu`。
- 用 `info["timing"]` 对比 `env_step_total_ms`。

### 14.3 常见错误

| 错误 | 原因 | 处理 |
|---|---|---|
| `EnvFactory` pickle 失败 | 用了闭包/lambda | 用顶层函数或 `functools.partial` |
| masked autoreset blocker | participant 未声明 `ResetSelection` | 改 eager，或给 term/buffer 加声明 |
| CUDA graph capture 失败 | backend 未声明 `external_graph_capture` 或非 CUDA | 关闭 `autoreset_cuda_graph` |
| NaN/Inf 报错 | 观测/奖励/控制非有限 | 看 `NanGuard` dump 与 term 名 |
| replay 未就绪 | `learning_starts`/`batch_size` 阈值 | 等 collector 填够 |
| off-policy 卡住 | collector 等 action / learner 等 replay | 看 `LearnerCoordinationState` 与 ingress 指标 |
| DP 训练挂起 | 某 rank 的 graph/eager 混用 | DP 捕获失败必须 raise |
| sim2sim 校验失败 | 目标配置改了策略定义字段 | 对齐 DENYLIST 或重新训练 |

### 14.4 验证命令

```bash
# 只看配置组合
uv run train --algo ppo --task g1_walk_flat --sim mujoco --cfg job

# 小规模冒烟
uv run train --algo ppo --task g1_walk_flat --sim mujoco \
  algo.num_envs=64 algo.max_iterations=2 training.no_play=true

# off-policy 冒烟
uv run train --algo flashsac --task g1_walk_flat --sim mujoco \
  algo.num_envs=256 algo.max_iterations=10 training.no_play=true

# 回放
uv run eval --algo ppo --task g1_walk_flat --sim mujoco --load-run -1
```

---

## 15. 扩展点

### 15.1 新 term

- 在 `src/unilab/envs/mdp/`（通用）或 `src/unilab/tasks/<family>/<robot>/manager_terms.py`（任务自有）实现；
- 函数式：签名 `(env, **params) -> Tensor`；
- 类式：继承 `ManagerTermBase`，构造 `(cfg, env)`，实现 `__call__` 与可选 `reset`；
- 冷路径解析 `SceneEntityCfg`，热路径只读 view；
- 在 owner YAML 里声明。

### 15.2 新任务

1. 在任务包 `__init__.py` 注册 cfg 和每个后端的 env 工厂；
2. 加入 `tasks/__init__.py` 的 `__unilab_registry_modules__`；
3. 写 `conf/<algo>/task/<task>/base.yaml` + 每个 backend 叶子；
4. keyframe 放任务 fragment，不放 `robot.xml`；
5. 验证 registry/config/env 测试。

### 15.3 新后端

1. 在 `unisim.backend.<name>` 实现 `SimBackend`；
2. 在 `create_backend()` 接入构造与设备校验；
3. 更新 registry 的受支持列表；
4. 用 capability 声明可选能力；
5. 加 owner YAML 与 support matrix 证据。

### 15.4 新算法

三档：

1. **纯配置**：复用现有算法，改 `conf/<algo>/`；`class_name` 可替换实现类。
2. **runtime_resolver**：在自己的仓库实现 runner/learner，owner YAML 用 dotted path 注入。
3. **改 `rl/algos/`**：只有共享实现需要变时才动；复用 `AsyncRunner`、ring buffer、weight sync。

CLI 只认「`conf/<algo>/config.yaml` + `scripts/train_<algo>.py`」同时存在。

---

## 16. 代码索引

| 主题 | 文件 |
|---|---|
| env 契约 / 生命周期 | `src/unilab/base/torch_env.py` |
| RL 侧 EnvProtocol / EnvFactory | `src/unilab/base/contracts/env.py` |
| Manager runtime | `src/unilab/envs/manager_based_rl_env.py` |
| Manager 基类 | `src/unilab/managers/manager_base.py` |
| 各类 Manager | `src/unilab/managers/*.py` |
| 内置 term | `src/unilab/envs/mdp/` |
| 任务注册与任务 term | `src/unilab/tasks/` |
| 配置树 | `src/unilab/conf/` |
| registry | `src/unilab/base/registry.py` |
| 配置物化 | `src/unilab/base/config_materialization.py` |
| 配置适配 | `src/unilab/base/config_adapter.py` |
| 后端工厂 | `src/unilab/base/backend_factory.py` |
| 场景 | `src/unilab/base/scene.py` |
| reset 事务 | `src/unilab/base/reset_state.py` |
| reset 选择器 | `src/unilab/base/reset_selection.py` |
| PPO 适配 | `src/unilab/rl/adapters/rsl_rl/` |
| APPO | `src/unilab/rl/algos/appo/` |
| SAC | `src/unilab/rl/algos/sac/` |
| FlashSAC | `src/unilab/rl/algos/flash_sac/` |
| whole-cycle graph | `src/unilab/rl/algos/common/learner_base.py` |
| off-policy runner | `src/unilab/rl/runtime/offpolicy/double_buffer_runner.py` |
| replay | `src/unilab/rl/runtime/ipc/replay_buffer.py` |
| 推理环 | `src/unilab/rl/runtime/ipc/inference_ring.py` |
| 权重同步 | `src/unilab/rl/runtime/ipc/weight_sync.py` |
| rollout ring | `src/unilab/rl/runtime/ipc/tensor_rollout_ring_buffer.py` |
| DP 同步 | `src/unilab/rl/runtime/distributed/sync.py` |
| collector 生命周期 | `src/unilab/rl/runtime/async_runner.py` |
| 训练入口 | `src/unilab/scripts/train_*.py` |
| sim2sim | `src/unilab/utils/sim2sim.py` |
| 日志/checkpoint | `src/unilab/training/`、`src/unilab/rl/logging/` |
| 架构决策 | `docs/sphinx/source/adr/` |

---

## 附录 A：核心公式速查

### A.1 PPO

```
δ_t = r_t + γ V(s_{t+1}) - V(s_t)
A_t = δ_t + γλ A_{t+1}
return_t = A_t + V(s_t)
ρ_t = π_new(a_t|s_t) / π_old(a_t|s_t)
L_clip = E[min(ρ A, clip(ρ, 1-ε, 1+ε) A)]
```

### A.2 V-trace

```
ρ_t = π_target(a_t|s_t) / π_behavior(a_t|s_t)
c_t = min(ρ_t, c_bar)
δ_t = ρ_t (r_t + γ V(s_{t+1}) - V(s_t))
V_target = V(s_t) + Σ_{j≥t} γ^{j-t} (Π_{k=t}^{j-1} c_k) δ_j
```

### A.3 SAC / FlashSAC

```
done      = terminated | truncated          # replay 的 done 列
truncated = timeout & ~terminated           # replay 的 timeout-only 掩码
bootstrap = clamp(1 - done + truncated, 0, 1)
target_bin = r + bootstrap * γ * (support - α logπ)
L_critic = -Σ target_probs * log_pred_probs
L_actor = E[α logπ(a|s) - min(Q1, Q2)(s,a)]
L_alpha = -E[α (logπ + target_entropy)]
```

### A.4 时间

```
sim_substeps = round(ctrl_dt / sim_dt)
max_episode_steps = int(max_episode_seconds / ctrl_dt)
PPO 每轮样本 = num_envs × num_steps_per_env
off-policy 每轮新样本 = num_envs × env_steps_per_sync
off-policy 每轮 learner 行 = batch_size × updates_per_step
```

---

## 附录 B：一页纸总结

1. **任务**由 owner YAML 声明，Manager term 拼装；Python 不保留任务配置镜像。
2. **环境**用一个 `TorchEnvState` 表达 MDP；`obs` 是 dict，`obs`/`critic` 两组。
3. **时间**分物理步 `sim_dt` 与控制步 `ctrl_dt`；`sim_substeps = ctrl_dt/sim_dt`。
4. **采集**：PPO 进程内采 24 步；APPO collector 本地跑 actor；off-policy collector 不跑 actor，动作由 learner 推理。
5. **更新**：PPO 用 GAE + clipped loss；APPO 用 V-trace；SAC/FlashSAC 用 categorical critic + 熵温度 + target 网络。
6. **加速**：off-policy 用推理环 + 有界 replay ingress + device ring + hot/cold 预取 + whole-cycle CUDA graph。
7. **reset**：选中行 reset；eager 用 `env_ids`，固定形状用 `ResetSelection`；reset 事务由 backend packed 提交一次。
8. **课程**：CurriculumManager 在 reset 前计算，按 step/episode 调 reward/command/event/terrain。
9. **纪律**：fail closed、冷/热路径分离、能力显式声明、证据分级、一个契约一个 owner。

# UniLab 的 Torch × MuJoCo 接口手册

> 基线：UniLab 1.6.4（commit `0b18562b`），`unisim-core 2.9.0`，`mjbatch-uni 0.3.3`，`mujoco 4.0.1`，Torch ≥ 2.9。
> 范围：UniLab 的 env/manager 如何通过 `SimBackend` 使用 MuJoCo；哪些函数在热路径、哪些在冷路径；Torch 张量与 MuJoCo/mjbatch 数据如何交换。
> 本文中的 `unisim/...` 路径来自安装的 wheel，不在本仓库；`src/unilab/...` 路径在本仓库。
> 配套文档：[UniLab 强化学习技术手册](rl_technical_guide_zh.md)（MDP、采集、更新、课程、reset 的运行时视角）、[奖励设计与审计手册](reward_design_audit_zh.md)（行为规范、per-term 统计、消融与对抗）。

---

## 0. 一句话结论

**UniLab 的环境代码不直接 `import mujoco`。** 所有物理调用都经过 `unisim.backend.base.SimBackend`；MuJoCo 后端是一个 `HOST_BRIDGE`：

- 物理在 CPU 上由 `mjbatch.Batch` 批量推进；
- Torch 是公开载体，控制量 D2H、状态/传感器 H2D 都在**显式、可测量**的边界发生；
- env/term 只读 `Entity` / `SensorView` / `SceneTensorReadPlan` 的 Torch 视图，不接触 `MjModel`、`MjData` 或 backend 私有字段。

这样做的好处是：同一份任务代码可以换 MJWarp / Newton / Genesis，而不需要改一行 MDP 逻辑。

---

## 1. 调用栈

```
┌─────────────────────────────────────────────────────────────┐
│ L1 UniLab Manager term                                     │
│   observation term / reward term / action term / event term│
│   读：Entity 视图、SensorView、SceneTensorReadPlan          │
│   写：EntityData.write_ctrl、ResetStateTransaction          │
└──────────────────────────┬──────────────────────────────────┘
                           │ 公共 API
┌──────────────────────────▼──────────────────────────────────┐
│ L0 unisim.backend.base.SimBackend（抽象契约）               │
│   step_tensor / get_state_views / bind_host_bridge_io /     │
│   set_state_tensor / bind_packed_reset / materialize / ...  │
└──────────────────────────┬──────────────────────────────────┘
                           │ MuJoCo 适配器
┌──────────────────────────▼──────────────────────────────────┐
│ unisim.backend.mujoco.MuJoCoBackend                         │
│   _host_step / _step_native / _bind_views / _host_set_state │
│   tensor_io.MuJoCoHostBridgeTransferPlan                    │
└──────────────────────────┬──────────────────────────────────┘
                           │ 原生批处理
┌──────────────────────────▼──────────────────────────────────┐
│ mjbatch.Batch（mjbatch-uni 0.3.3）                          │
│   bind(field) / step(nstep) / forward(ids) / reset(rows)    │
└──────────────────────────┬──────────────────────────────────┘
                           │ C API
┌──────────────────────────▼──────────────────────────────────┐
│ mujoco 4.0.1（MjModel / MjData / mj_step / mj_forward / ...）│
└─────────────────────────────────────────────────────────────┘
```

关键点：**Torch 不是直接传给 MuJoCo 的。** `step_tensor` 会先做 D2H，把 `torch.Tensor` 变成 NumPy，再交给 `mjbatch`；状态读取则反过来做 H2D。

---

## 2. 对象模型

| 对象 | 归属 | 生命周期 | 作用 |
|---|---|---|---|
| `mujoco.MjModel` | `MuJoCoBackend` | 冷路径编译一次 | 机器人/场景的只读模型 |
| `mjbatch.Batch` | `MuJoCoBackend._pool` | `materialize()` 时创建 | 批量物理：每个字段是 `(num_envs, width)` 的数组 |
| `_qpos_view` / `_qvel_view` / `_ctrl_view` | `MuJoCoBackend` | `materialize()` 时重指向 batch | 物理状态的 NumPy 视图 |
| `_sensor_data` | `MuJoCoBackend` | `materialize()` 后持续刷新 | 传感器镜像，`(num_envs, nsensordata)` |
| `TensorIOSpec` | `EntityScene` | `compile_tensor_reads()` 时构造 | 一次读取请求：state/sensor/body 字段 |
| `HostBridgeTransferPlan` | `MuJoCoBackend` | `bind_host_bridge_io()` 时创建 | 预分配 pinned staging + device packet |
| `SceneTensorReadPlan` | `EntityScene` | `compile_tensor_reads()` 时创建 | Manager 读阶段的唯一 packet |
| `SensorView` | term | 冷路径 `bind_sensor_data()` | 具名传感器的热路径 reader |
| `PackedResetTransaction` | `ResetStateTransaction` | `bind_packed_reset()` 时创建 | reset 的 device 端组合与一次提交 |
| `TorchEnvState` | `TorchEnv` | 每步 | 对 RL 公开的 obs/reward/done |

---

## 3. 生命周期

### 3.1 构造与 materialize

```
create_backend("mujoco", scene, num_envs, sim_dt, ...)
  → MuJoCoBackend.__init__
      → _initialize(...)
          - 解析 SceneCfg / 编译 XML / 加载 MjModel
          - 分配 host 状态数组（qpos/qvel/sensor 等）
          - 计算 nq / nv / nu / sensor layout
  → backend.materialize()
      → _build_pool()
          - mjbatch.Batch(model, num_envs, forward=False, num_threads=..., cpu_ids=...)
      → _bind_views(batch)
          - batch.bind("qpos"/"qvel"/"ctrl"/"sensordata"/...)
          - 把 backend 的 canonical view 重指向 batch
      → batch.forward()          # 让 sensordata/派生量立刻有效
```

`materialize()` 之前，backend 用 host 数组回答 getter（用于观测维度推断）；`materialize()` 之后，canonical 视图就是 batch 的绑定视图。

### 3.2 读取计划的编译

```
ManagerBasedRlEnv.__init__
  → scene.compile_tensor_reads(device, specs)
      → 汇总所有 term 的 SceneTensorReadSpec
          state_fields = ("qpos", "qvel")
          sensor_names = 所有具名传感器
          body_names   = 需要世界系位姿的 body
      → TensorIOSpec(...)
      → backend.bind_host_bridge_io(spec)
          → MuJoCoHostBridgeTransferPlan(...)
              - 按字段宽度计算 packet 偏移
              - 分配 pinned host packet + device packet
      → SceneTensorReadPlan(...)
```

一个 `SceneTensorReadPlan` 就是 Manager 读阶段的**唯一 packet**：不管有多少 term、entity、sensor，一个阶段只做一次 H2D。

### 3.3 每步的读写

```
TorchEnv._step_physics(ctrl, sim_substeps)
  → backend.step_tensor(ctrl, 3)
      - 校验 shape/dtype/device/有限性
      - CUDA 同步 → ctrl.detach().cpu().numpy()      # D2H
      - _host_step → _step_native
          - _ctrl_view[:] = ctrl
          - 写 xfrc_applied
          - pool.step(nstep=3)                        # MuJoCo 物理
          - _sync_sensor_mirror()
  → update_state
      → scene._invalidate_state_reads()
      → scene.read_plan.refresh()
          - host_plan.read_state_sensors()
              - _pack_host_packet()                    # qpos/qvel/sensors/body
              - device_packet.copy_(host_packet)       # H2D
              - 返回切片视图
      → Manager term 读 packet 切片
```

### 3.4 reset

```
ManagerBasedRlEnv._reset
  → ResetStateTransaction
      → backend.bind_packed_reset(device)
          → PackedResetTransaction(...)
      → write_state / write_model_field / write_mocap_pose  # device staging
      → commit(rows)
          → backend.set_state_tensor(rows, qpos, qvel, payload)
              - 校验 dtype/device/contiguous/有限性
              - D2H
              - _host_set_state → _commit_state → pool.reset/forward
          → promote baseline
  → read_plan.refresh_selected()
      → host_plan.read_selected_state_sensors()        # 选中行 H2D
```

### 3.5 close

```
env.close()
  → backend.cleanup_scene_assets()
  → backend.close()
      - 关闭 pool / 释放临时 XML / 清理 scene assets
```

---

## 4. Torch 侧接口（UniLab 与 unisim 的公共面）

### 4.1 后端构造

UniLab 入口：`src/unilab/base/backend_factory.py:299`

```python
create_backend(
    backend_type: str,
    scene: SceneCfg,
    num_envs: int,
    sim_dt: float,
    *,
    body_state_required: bool = False,
    tracked_body_names: Sequence[str] | None = None,
    **kwargs,
) -> SimBackend
```

它负责：

- 加载/预取机器人资产（`ensure_robot_assets_for_paths`）；
- 把 `EnvCfg` 的 backend 旋钮翻译成 `unisim.create_backend` 的参数；
- 校验 CUDA-only 后端平台；
- 调用 `unisim.create_backend(unisim_adapter_name(backend_type), scene, num_envs, sim_dt, **kwargs)`。

### 4.2 `SimBackend` 的 tensor 生命周期

`unisim/backend/base.py:1461` 的 `SimBackend` 是抽象契约。与环境相关的核心方法：

| 方法 | 作用 | UniLab 使用位置 |
|---|---|---|
| `get_tensor_execution()` | `HOST_BRIDGE` / `DEVICE_RESIDENT` / `UNSUPPORTED` | `TorchEnv._bind_tensor_runtime` |
| `get_tensor_capabilities()` | 声明 state/sensor view、stepping、reset、packed reset 等 | `TorchEnv`、`ManagerBasedRlEnv` |
| `step_tensor(ctrl, nsteps)` | 用 Torch 控制量推进物理 | `TorchEnv._step_physics` |
| `get_state_views(fields, device)` | 把 host 状态拷到指定 device | 诊断、初始控制等 |
| `get_sensor_view(name, device)` | 把单个 sensor 块拷到 device | 部分冷/热路径 |
| `bind_sensor_data(names)` | 冷路径绑定具名传感器 reader | 类式 obs/reward term |
| `bind_host_bridge_io(spec)` | 编译 packed 读写 plan | `EntityScene.compile_tensor_reads` |
| `set_state_tensor(env_indices, qpos, qvel, randomization)` | 选中行 reset | `PackedResetTransaction.commit` |
| `set_state_tensor_mask(mask, qpos, qvel, ...)` | 固定 mask reset | masked autoreset |
| `bind_packed_reset(device)` | 创建 device 端 reset 事务 | `ResetStateTransaction` |
| `materialize()` | 创建 batch、绑定视图 | `ManagerBasedRlEnv` 构造末尾 |
| `reset(env_ids)` | 回到模型默认状态 | 基础 reset（Manager 路径主要用 packed reset） |
| `refresh_sensors(rows)` | 不推进时间的 forward | reset 后传感器刷新 |
| `get_dr_capabilities()` | DR 能力声明 | `EventManager`、env 构造 |
| `get_reset_term_default(term)` | reset 默认表 | `ResetStateTransaction` |
| `apply_interval_randomization(plan)` | interval DR | `EventManager` |
| `push_robots(push)` | 外力推搡 | event term |
| `apply_body_force(...)` | 施加 body 力/力矩 | event term |
| `set_mocap_pose_tensor(...)` | mocap 位姿 | 场景/motion 任务 |
| `get_physics_state()` / `run_playback(...)` | 回放 | `TorchEnv.run_playback` |

### 4.3 `step_tensor` 的契约

```python
def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict | None:
    ...
```

MuJoCo 实现（`unisim/backend/mujoco/backend.py:2828`）要求：

- `ctrl` 是 `torch.Tensor`；
- shape `(num_envs, num_actuators)`；
- `dtype == torch.float32`；
- contiguous；
- 所有值有限；
- 返回 `{"timing": {...}}`，**不发布 completion receipt**（同步 host bridge）。

实际动作：

```
t0 = now
if ctrl.is_cuda: torch.cuda.current_stream(ctrl.device).synchronize()
ctrl_host = ctrl.detach().cpu().numpy()          # D2H
result = _host_step(ctrl_host, nsteps)
  → _step_native:
      _ctrl_view[:] = ctrl
      _xfrc_view[...] = pending_xfrc
      pool.step(nstep=nsteps)                     # mj_step × nsteps
      _sync_sensor_mirror()
```

`nsteps` 就是 `sim_substeps`。G1 walk 是 3。

### 4.4 `get_state_views` / `get_sensor_view`

```python
backend.get_state_views(("qpos", "qvel"), device="cuda")
backend.get_sensor_view("torso_gyro", device="cuda")
```

MuJoCo 实现（`backend.py:2528` / `:2547`）：

- 从 `_host_get_state` 或 `_host_read_sensor` 取 NumPy；
- `torch.from_numpy(...).to(device, non_blocking=...)`；
- CUDA 时 `torch.cuda.current_stream(target).synchronize()`；
- **每次调用都会拷贝**，不是零拷贝视图。

因此热路径不逐 term 调 `get_sensor_view`；而是用 `SceneTensorReadPlan` 一次打包读取。

### 4.5 `bind_sensor_data` / `SensorView`

```python
view = scene.bind_sensor_data(("torso_gyro", "torso_upvector"))
values = view.read()      # 热路径
```

`SensorView`（`unisim/backend/base.py:1233`）在冷路径解析 sensor 名和宽度，热路径只调 `read()`。MuJoCo 的 reader 会：

- 检查 backend 健康；
- `_sync_tracked_body_state()`；
- 拼接 `_sensor_views[name]` 的切片；
- 返回 NumPy（由 term 按需转 Torch）。

### 4.6 `bind_host_bridge_io` / `HostBridgeTransferPlan`

```python
plan = backend.bind_host_bridge_io(TensorIOSpec(
    state_fields=("qpos", "qvel"),
    sensor_names=("torso_gyro", "torso_upvector", ...),
    device="cuda",
))
```

`MuJoCoHostBridgeTransferPlan` 预分配：

- `_host_packet`：pinned host `(num_envs, row_width)`；
- `_device_packet`：device `(num_envs, row_width)`；
- `_host_ctrl`：pinned control staging；
- `_reset_device` / `_reset_host`：reset staging。

核心方法：

| 方法 | 作用 |
|---|---|
| `write_control(ctrl)` | 把一个完整 Torch 控制张量拷到 pinned host |
| `step(nsteps)` | 用已 stage 的控制推进 CPU 物理 |
| `read_state_sensors()` | 打包 host 状态/传感器 → 一次 H2D |
| `apply_reset(env_indices, qpos, qvel, randomization)` | 选中行 reset（底层走 `set_state_tensor`） |
| `read_selected_state_sensors()` | reset 后的选中行 H2D |
| `get_body_pose_views()` | 世界系 body pos/quat 视图 |
| `transfer_stats()` | D2H/H2D 次数与字节数 |
| `last_timing` | 各阶段耗时 |

**注意**：UniLab 当前的热路径用 `backend.step_tensor` 做控制/步进，只用 plan 的 `read_state_sensors` / `read_selected_state_sensors` 做观测读取；`write_control` / `step` / `apply_reset` 是 plan 的公共能力，便于自定义 runner 使用。

### 4.7 `set_state_tensor`

```python
backend.set_state_tensor(
    env_indices,          # 1-D int64，选中行
    qpos,                 # (len(env_indices), nq) float32
    qvel,                 # (len(env_indices), nv) float32
    randomization=None,   # TensorResetRandomizationPayload
)
```

MuJoCo 实现（`backend.py:3065`）会：

- 校验 `env_indices` 是 1-D int64、唯一、在范围内；
- 校验 qpos/qvel shape、dtype、device、finite、contiguous；
- CUDA 时同步；
- D2H；
- `_host_set_state`：
  - 校验 DR payload 的能力；
  - 组 `StateCommitPlan`；
  - `_commit_state`：
    - `pool.reset(rows, forward=False)`；
    - 写 qpos/qvel 列；
    - 写 model fields（mass/COM/friction/...）；
    - `pool.set_const(rows)`（需要时）；
    - `pool.forward(rows)`；
  - 刷新 host 缓存。

`set_state_tensor_mask` 是固定宽度 bool mask 版本，语义相同，但不物化 true-row 索引。

### 4.8 `bind_packed_reset`

```python
txn = backend.bind_packed_reset(device="cuda")
txn.set_state_default(qpos_default, qvel_default)
txn.begin_state(rows)
txn.write_state(rows, qpos_values=..., qvel_values=...)
txn.write_model_field("body_mass", values)
result = txn.commit(rows)
```

`PackedResetTransaction`（`unisim/backend/packed_reset.py:43`）在 device 上：

- 维护 full-width qpos/qvel staging；
- 维护每个 DR 字段的 staged 值和 baseline；
- 提交时：
  - `final = baseline + delta`（delta 类字段）；
  - 只把选中行打包成 `TensorResetRandomizationPayload`；
  - 调一次 `backend.set_state_tensor`；
  - 把已提交行 promote 为新的 baseline。

这就是 UniLab reset 路径的「一次提交」边界。

---

## 5. MuJoCo 侧接口（mjbatch + mujoco）

### 5.1 `mjbatch.Batch`

`mjbatch-uni` 是批量 MuJoCo 执行器。MuJoCo backend 的用法：

```python
batch = mjbatch.Batch(
    model,                 # mujoco.MjModel
    num_envs,              # 4096
    forward=False,
    num_threads=...,       # 默认 min(num_envs, 可用 CPU 数)
    cpu_ids=...,           # 可选，把 worker 绑到物理核
)
```

常用方法：

| 方法 | 作用 |
|---|---|
| `bind(field, dtype=None)` | 返回某个字段的 `(num_envs, width)` 视图，并让 batch 管理它 |
| `step(nstep=1)` | 每个 world 执行 `nstep` 次 `mj_step` |
| `forward(ids=None)` | 对选中 world 执行 `mj_forward`（不推进时间） |
| `reset(rows, forward=False)` | 把选中 world 重置到 `qpos0/qvel0` |
| `expand(field)` | 返回模型字段的 per-world 展开视图（如 `body_mass`） |
| `set_const(rows=None)` | 重新计算依赖模型常量的派生量 |
| `refresh_sensor_ranges(rows, ranges)` | 只刷新指定 sensor 范围 |
| `model_field_specs()` | 返回可写模型字段及其 `recompute` 级别 |

backend 绑定的字段：

```
qpos / qvel / ctrl / act / time
sensordata / xpos / xquat
qfrc_applied / xfrc_applied / qacc_warmstart
mocap_pos / mocap_quat
```

### 5.2 直接调用的 `mujoco` 函数

MuJoCo backend 只在必要时直接调 C API：

| 函数 | 场景 |
|---|---|
| `mujoco.mj_name2id` | 冷路径解析 body/sensor/geom 名 |
| `mujoco.mj_kinematics` | tracked-body 传感器刷新 |
| `mujoco.mj_comPos` / `mj_comVel` | 同上 |
| `mujoco.mj_sensorPos` / `mj_sensorVel` | 同上 |
| `mujoco.mj_forward` | 少数冷路径/回放路径 |
| `mujoco.MjSpec` | XML 物化：`from_file` / `from_string` / `attach` / `compile` |

日常 stepping **不**直接调 `mj_step`；它由 `mjbatch.Batch.step()` 在原生层批量执行。

### 5.3 XML / 场景物化（冷路径）

`unisim/backend/mujoco/xml.py`：

| 函数 | 作用 |
|---|---|
| `materialize_scene_fragments` | 合并 robot XML + fragment（sensor/keyframe） |
| `materialize_hfield_attached_scene` | 生成高度场地形并挂到场景 |
| `materialize_scene_visual_override` | 只改视觉（地面纹理/skybox）的播放场景 |
| `create_discardvisual_xml` | 去掉 visual mesh 的物理副本 |
| `bind_tracking_sensors` | 给 tracked body 注入位置/速度 sensor |
| `processed_xml` / `add_sensor` | 工具函数 |
| `get_named_bodies` / `get_named_body_ids` | 冷路径 body 名解析 |

这些函数只在 init / materialization / cache 阶段调用；`step`/`reset` 不解析 XML。

### 5.4 传感器分类

`unisim/backend/mujoco/sensor_metadata.py` 把 MuJoCo 的 `mjtSensor` 映射为公共类别：

- `position`：JOINTPOS、FRAMEPOS、FRAMEZQUAT、...
- `velocity`：VELOCIMETER、GYRO、JOINTVEL、FRAMELINVEL、...
- `acceleration`：ACCELEROMETER、FRAMELINACC、...
- `contact`：TOUCH、CONTACT、TACTILE
- `force`：FORCE、TORQUE、ACTUATORFRC、...
- `other`：PLUGIN、USER

RL 任务里常见的：

| sensor 名 | 类型 | 用途 |
|---|---|---|
| `torso_gyro` | GYRO | base ang vel 观测 |
| `torso_upvector` | FRAMEZAXIS 类 | projected gravity |
| `pelvis_local_linvel` | VELOCIMETER/FRAMELINVEL | critic 线速度 |
| `left_foot_contact_*` | TOUCH/CONTACT | 足端接触奖励 |
| `left_foot_pos/quat` | FRAMEPOS/FRAMEQUAT | 足端姿态奖励 |

---

## 6. 数据布局与拷贝

### 6.1 状态宽度

以 G1（29 个驱动关节 + 浮动基座）为例：

| 量 | 宽度 | 布局 |
|---|---|---|
| `qpos` | 36 | 浮动基座 3 位置 + 4 四元数（wxyz）+ 29 关节 |
| `qvel` | 35 | 浮动基座 6 速度 + 29 关节速度 |
| `ctrl` | 29 | 每关节一个执行器目标 |
| `sensordata` | `nsensordata` | MuJoCo 传感器顺序拼接 |

具体宽度以 `backend.nq` / `backend.nv` / `backend.num_actuators` 为准。

### 6.2 packed packet

`TensorIOSpec` 把一次读取打包成一行：

```
[ qpos (nq) | qvel (nv) | sensor_1 (w1) | sensor_2 (w2) | ... | body_block ]
```

`MuJoCoHostBridgeTransferPlan._pack_host_packet()` 按偏移把 host 数据填进去；一次 `copy_` 到 device；`_views()` 再按偏移切出每个字段的视图。

### 6.3 每步的拷贝次数

一个控制步（`sim_substeps=3`）：

| 方向 | 内容 | 次数 |
|---|---|---|
| D2H | control `(N, nu)` | 1 |
| H2D | state/sensor packet `(N, row_width)` | 1（读阶段） |
| — | `pool.step(3)` | 1 次批调用 |
| D2H/H2D | reset（仅 done 行） | 视 done 行数 |

`info["timing"]` 会记录：

- `tensor_control_d2h_ms`
- `backend_set_ctrl_ms`
- `backend_physics_ms`
- `tensor_state_packed_h2d_ms` / `tensor_control_packed_d2h_ms`
- `host_plan.transfer_stats()` 的 `d2h_count/h2d_count/d2h_bytes/h2d_bytes`
- `reset_done_*`

### 6.4 pinned memory

`MuJoCoHostBridgeTransferPlan` 在 CUDA 目标下：

```python
self._pin = target.type == "cuda"
self._host_packet = torch.empty(..., pin_memory=self._pin)
self._host_ctrl = torch.empty(..., pin_memory=self._pin)
```

pinned host 让 H2D/D2H 走异步 DMA；代价是 host 内存不可换页。

---

## 7. RL 中实际用到了什么

### 7.1 观测

Manager 的 observation term 不直接读 MuJoCo，而是通过三种视图：

1. **Entity 视图**（joint/body 状态）
   - `entity.joint_tensor_view(device)` → `joint_pos/joint_vel`
   - `entity.body_tensor_view(device, names, fields)` → `pos_w/quat_w/lin_vel_w/ang_vel_w`
   - `SceneTensorReadPlan.joint_tensor_view(entity)` / `body_tensor_view(...)`

2. **SensorView**（具名传感器）
   - 类式 term 在构造期 `env.scene.bind_sensor_data(names)`；
   - 热路径 `view.read()` 返回 NumPy，再由 term 转 Torch。

3. **packet 切片**
   - `read_plan.refresh()` 后，term 从 `_packet["qpos"/"qvel"/sensor]` 取切片；
   - 一个阶段只做一次 H2D。

G1 的 98 维 policy obs 就是这些视图拼出来的：

```
base_ang_vel (3) + projected_gravity (3) + joint_pos (29) + joint_vel (29)
+ last_action (29) + command (3) + gait_phase (2) = 98
```

### 7.2 动作

```
policy action (N, 29)
  → JointPositionAction.apply_actions()
      → target = default_joint_pos + 0.25 * action - encoder_bias
      → entity.set_full_width_joint_position_target(target)
      → 写入 env-owned control buffer（Torch）
  → TorchEnv._step_physics
      → backend.step_tensor(control, 3)
```

- 控制 buffer 是 `ManagerBasedRlEnv._control`，构造时传给 `EntityScene`；
- `EntityData.write_ctrl` 只做内存写，不 step、不碰 backend 私有 API；
- 真正的 D2H 发生在 `step_tensor`。

### 7.3 奖励与终止

- reward term 读的是 Entity/Sensor 视图，例如 `track_lin_vel` 读 `pelvis_local_linvel`；
- termination term 读倾角/高度/超时；
- 它们都不调用 MuJoCo；只消费已发布的 packet。

### 7.4 reset

- event term 通过 `ResetStateTransaction` 写 qpos/qvel/model fields；
- `PackedResetTransaction.commit` 调一次 `backend.set_state_tensor`；
- `set_state_tensor` D2H 后由 `_host_set_state` 调 `pool.reset` / `pool.forward`；
- reset 后 `read_plan.refresh_selected()` 做一次选中行 H2D。

### 7.5 DR

- reset DR：`EventManager.apply(mode="reset")` → `ResetStateTransaction.write_*` → packed commit；
- interval DR：`EventManager.apply(mode="interval")` → `backend.apply_interval_randomization(plan)`；
- 能力由 `get_dr_capabilities()` 声明，未支持 term fail closed。

### 7.6 playback

- `backend.get_physics_state()` 返回 `(num_envs, nq+nv)` 的快照；
- `backend.run_playback(...)` 交给 MuJoCo 原生 viewer / 离线渲染；
- `viser` 路径用同一份 physics-state 契约，渲染在 MuJoCo playback shell 中。

---

## 8. 一次 `env.step` 的完整时序（G1 / 4096 envs / 3 substeps）

```
1. ActionManager.process_public_action(actions)
   - actions: (4096, 29) CUDA float32
   - 历史平移，按 term 切片
2. ActionManager.apply_action()
   - JointPositionAction 写 control buffer
   - control: (4096, 29) CUDA float32
3. TorchEnv._step_physics(control, 3)
   a. backend.step_tensor(control, 3)
      - 校验 shape/dtype/contiguous/finite
      - torch.cuda.current_stream().synchronize()
      - control.detach().cpu().numpy()                 # D2H
      - _host_step:
          _ctrl_view[:] = ctrl
          xfrc 写入
          pool.step(nstep=3)                           # mj_step ×3
          _sync_sensor_mirror()
   b. 返回 {"timing": {...}}（无 completion receipt）
4. update_state:
   a. termination_manager.compute()
   b. reward_manager.compute(dt=0.02)
   c. metrics_manager.compute()
   d. event_manager.apply(step/interval)
   e. command_manager.compute(dt)
   f. observation_manager.compute(update_history=True)
      - read_plan.refresh()
          host_plan.read_state_sensors()
              _pack_host_packet(qpos/qvel/sensors/body)
              device_packet.copy_(host_packet)          # H2D
          views = packet 切片
      - 98 维 policy / 101 维 critic
   g. 发布 TorchEnvState
5. 若有 done 行:
   - 写 final_observation
   - ResetStateTransaction → packed commit → set_state_tensor
   - read_plan.refresh_selected()
   - scatter 新 obs
6. info["timing"] 记录各阶段
```

---

## 9. 一次 reset 的完整时序

```
done rows = terminated | truncated
  → final_observation.copy_(obs)
  → ResetStateTransaction:
      packed = backend.bind_packed_reset(device)
      packed.set_state_default(default_qpos, default_qvel)
      packed.begin_state(rows)
      event terms:
          write_state(rows, qpos_values=..., qvel_values=...)
          write_model_field("body_mass", ...)
          ...
      packed.commit(rows)
          → backend.set_state_tensor(rows, qpos, qvel, payload)
              D2H → _host_set_state → pool.reset / set_const / forward
          → baseline.index_copy_(rows, finals)
  → read_plan.refresh_selected()
      → host_plan.read_selected_state_sensors()
          _pack_host_packet(rows)
          device_packet.copy_(host_packet)
  → scatter 选中行 obs
  → info["steps"] 清零
```

关键点：

- **一次提交**：所有 reset 写入组合进一个 payload，只调一次 `set_state_tensor`；
- **只读选中行**：`refresh_selected` 不重读全量；
- **baseline 持久**：packed composer 保留每个字段的 per-env baseline，未写列不会被覆盖。

---

## 10. 示例：在 term 里正确使用接口

### 10.1 读一个具名传感器（观测 term）

```python
class my_sensor_obs:
    def __init__(self, cfg, env):
        self.view = env.scene.bind_sensor_data(("torso_gyro",))
        self.device = env.device

    def __call__(self, env):
        import torch
        value = torch.as_tensor(self.view.read(), device=self.device).float()
        return value
```

- 构造期绑定，热路径只 `read()`；
- 不要在 `__call__` 里按名字查 sensor。

### 10.2 读关节状态（奖励 term）

```python
def my_joint_reward(env, asset_cfg, joint_names):
    entity = env.scene[asset_cfg.name]
    state = entity.joint_tensor_view(env.device)
    ids, _ = entity.data.find_joints(joint_names)   # 冷路径解析一次
    ids_t = torch.as_tensor(ids, device=env.device)
    return state.joint_vel.index_select(1, ids_t).pow(2).sum(dim=1)
```

- `joint_tensor_view` 返回当前 read phase 的 Torch 视图；
- 不要在热路径重新解析 joint 名；在类式 term 的 `__init__` 里缓存 `ids`。

### 10.3 自定义 ActionTerm

```python
class MyAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._target = torch.zeros((env.num_envs, self.action_dim), device=env.device)

    def process_actions(self, actions):
        self._target.copy_(actions)

    def apply_actions(self):
        self._entity.set_full_width_joint_position_target(self._target)

    def reset(self, env_ids=None):
        self._target.zero_()
```

- 写 control buffer，而不是直接调 `backend.step_tensor`；
- `TorchEnv` 会在正确时机把 control 交给 backend。

### 10.4 自定义 reset event

```python
def my_reset_event(env, env_ids, root_state):
    entity = env.scene["robot"]
    # root_state: (len(env_ids), 13) = pos(3) + quat wxyz(4) + lin_vel(3) + ang_vel(3)
    entity.write_root_state_to_sim(root_state, env_ids=env_ids)
```

- 在 `mode="reset"` 的 event 里调用；
- 写入会进入 `ResetStateTransaction`，由 packed commit 一次提交；
- 全宽 mask 版本用 `write_root_state_tensor_to_sim(root_state, reset_mask)`。

### 10.5 读 world-frame body 位姿

```python
views = entity.body_tensor_view(
    env.device,
    body_names=("left_ankle_roll_link",),
    fields=("pos_w", "quat_w"),
)
pos = views.pos_w
```

- 冷路径把 body 名解析成 ID；
- 热路径从 packet 取切片，不重复查模型。

---

## 11. 常见错误与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `MuJoCo tensor ctrl must have shape ...` | 控制量 shape 不是 `(N, nu)` | 检查 action term 的 `action_dim` 与 actuator 数 |
| `... must be contiguous float32` | 动作来自非连续切片或 fp64 | `.contiguous().float()` |
| `... contains NaN or Inf` | 策略/奖励/控制出现非有限值 | 开 `NanGuard`，检查 reward/obs term |
| `Unknown MuJoCo sensor ...` | sensor 名不在模型里 | 检查 robot XML 的 `<sensor>` 或删除绑定 term |
| `step requires a materialized MuJoCo backend` | 没调 `materialize()` | `ManagerBasedRlEnv` 会自动调；自定义路径要手动 |
| reset 后观测仍是旧值 | 读阶段没有 `refresh()` | 在 `update_state` 的 read phase 调 `read_plan.refresh()` |
| reset 后 next_obs 错 | replay 没 patch timeout 行 | 用 `final_observation` 覆盖 `next_obs` |
| 性能差 | 每个 term 都调 `get_sensor_view` | 用 `SceneTensorReadPlan` 一次打包读取 |
| CUDA graph 捕获失败 | MuJoCo 是 HOST_BRIDGE，含 host 读 | 不要对 MuJoCo 开 `autoreset_cuda_graph` |
| 多卡设备不一致 | collector/learner device 不同 | 对齐 `training.device` 与 `collector_tensor_device` |

---

## 12. 性能要点

1. **一次读取**：`SceneTensorReadPlan` 把一个阶段的所有 term 合并成一次 H2D；不要逐 term 调 `get_sensor_view`。
2. **控制 D2H 每步一次**：`step_tensor` 只做一次 `ctrl.detach().cpu().numpy()`；不要让每个 action term 各自 D2H。
3. **pinned memory**：CUDA 目标下 host staging 是 pinned；不要自己再分配未 pinned 的临时数组。
4. **绑核**：`env.cpu_ids` 控制 mjbatch worker 的 CPU 亲和性；4096 envs 时通常比增加线程更有效。
5. **substep**：`sim_substeps = ctrl_dt/sim_dt`；G1 是 3。增大 substeps 提高物理精度，但线性增加 CPU 时间。
6. **传感器刷新**：`_sync_tracked_body_state` 只在 dirty 行刷新；reset 后 `refresh_sensors(rows)` 不推进时间。
7. **避免热路径解析**：sensor/body/joint 名在构造期解析；热路径只读缓存 ID/view。
8. **传输统计**：用 `host_plan.transfer_stats()` 和 `info["timing"]` 定位 D2H/H2D 开销。

---

## 13. 代码索引

### UniLab

| 主题 | 文件 |
|---|---|
| 后端工厂 | `src/unilab/base/backend_factory.py` |
| env 生命周期 / `_step_physics` | `src/unilab/base/torch_env.py` |
| Manager 运行时 / read phase | `src/unilab/envs/manager_based_rl_env.py` |
| Entity / SceneTensorReadPlan | `src/unilab/base/entity.py` |
| reset 事务 | `src/unilab/base/reset_state.py` |
| 动作 term | `src/unilab/envs/mdp/actions/actions.py` |
| 观测/奖励/终止 term | `src/unilab/envs/mdp/{observations,rewards,terminations}.py` |
| 任务自有 term | `src/unilab/tasks/**/manager_terms.py` |

### unisim-core（安装 wheel）

| 主题 | 文件 |
|---|---|
| `SimBackend` 契约 | `unisim/backend/base.py` |
| `TensorExecution` / `TensorIOSpec` / `SensorView` | `unisim/backend/base.py` |
| `PackedResetTransaction` | `unisim/backend/packed_reset.py` |
| MuJoCo backend | `unisim/backend/mujoco/backend.py` |
| MuJoCo host-bridge plan | `unisim/backend/mujoco/tensor_io.py` |
| MuJoCo XML 物化 | `unisim/backend/mujoco/xml.py` |
| MuJoCo 传感器分类 | `unisim/backend/mujoco/sensor_metadata.py` |
| MuJoCo state commit | `unisim/backend/mujoco/state_commit.py` |

### 原生依赖

| 包 | 作用 |
|---|---|
| `mujoco 4.0.1` | `MjModel` / `MjData` / `mj_step` / `mj_forward` / 传感器 |
| `mjbatch-uni 0.3.3` | 批量 `Batch`：bind/step/forward/reset/expand/set_const |
| `torch ≥ 2.9` | 公开张量载体、D2H/H2D、CUDA stream/event |

---

## 附录 A：最短调用链

```
policy action
  → ActionManager.apply_action()
  → control tensor (N, nu)
  → TorchEnv._step_physics()
  → backend.step_tensor(control, sim_substeps)
      → D2H
      → mjbatch.Batch.step(nstep)
      → mj_step × nstep
  → read_plan.refresh()
      → pack qpos/qvel/sensors
      → H2D
      → Manager terms read views
  → TorchEnvState
```

## 附录 B：reset 最短调用链

```
done rows
  → ResetStateTransaction.write_*
  → PackedResetTransaction.commit(rows)
      → backend.set_state_tensor(rows, qpos, qvel, payload)
          → D2H
          → pool.reset / set_const / forward
  → read_plan.refresh_selected()
      → H2D selected rows
  → new obs
```

## 附录 C：三句话总结

1. **UniLab 只认 `SimBackend`，不认 MuJoCo。** MuJoCo 是 `HOST_BRIDGE`：CPU 物理 + 显式 Torch↔host 边界。
2. **控制走 `step_tensor`，观测走 `SceneTensorReadPlan`，reset 走 `PackedResetTransaction`。** 这三条路径就是 RL 与 MuJoCo 的全部接口。
3. **冷路径解析，热路径读视图。** XML/sensor/body/joint 名在构造期解析；`step`/`reset` 只做张量拷贝和批处理。

# CyberDuck 资产入库与任务契约

本文记录 CyberDuck V2（MicroDuck 二次开发样机）在 UniLab 1.6.6 中的资产登记、
URDF 审计结论、观测/动作维度契约，以及后续任务（全向移动、翻滚、倒地自启、侧翻）
的扩展方式。目标是：**所有 CyberDuck 任务共用同一套观测/动作维度，训练好的策略
可以在任务间热切换（warm start / 直接互换）**。

## 1. 资产登记

```text
src/unilab/assets/robots/cyberduck/
├── cyberduck.xml      # 机器人 MJCF（运动学/惯量来自 URDF，碰撞/伺服/传感器是 UniLab 的）
├── scene_flat.xml     # 场景片段：地板 + 4 个滚轮接触传感器 + stand keyframe
├── source.urdf        # SolidWorks 导出原件（审计与追溯用）
└── assets/*.STL       # 20 个网格，27 MB，不进 git（见 .gitignore）
```

命名约定与 g1/go2 一致：`scene_flat.xml` 用 `<include>` 引机器人 XML；
**keyframe 与 contact sensor 只写在场景片段里**（仓库规则，不写进 `robot.xml`）。
网格与纹理不进 git，本地放在 `assets/` 下即可；`hub.ROBOT_ASSET_SPECS` 只服务于
Hugging Face 托管的官方机器人，本地样机不需要登记（也不会触发下载）。

任务登记：

- 任务包 `src/unilab/tasks/locomotion/cyberduck/__init__.py`：
  `registry.register_env_config("CyberDuckStandFlat", ManagerBasedRlEnvCfg)` +
  `registry.register_env(..., sim_backend="mujoco")`；
- 已加入 `src/unilab/tasks/__init__.py` 的 `__unilab_registry_modules__`；
- owner YAML：`conf/ppo/task/cyberduck_stand_flat/{base.yaml, mujoco.yaml}`。

## 2. 从 URDF 到 UniLab MJCF 改了什么

SolidWorks 直出的 MJCF 不能直接训练，做了下面这些改动（全部在 `cyberduck.xml`）：

| 项目 | 导出件 | 入库版本 | 原因 |
|---|---|---|---|
| 碰撞几何 | 8 个 link 直接用整块 mesh | base 2 个 box（沿用 URDF collision）、大腿/小腿/颈用 capsule、滚轮用 **sphere r=0.0299**、头用 box | mesh-mesh 碰撞在 2048 env 下又慢又不稳；滚轮必须是球面才能平滑滚动 |
| 执行器 | 只有左右 ankle 两个 `motor` | 13 个 `position`（腿 8 + 头 5）+ 2 个 `velocity`（ankle 轮驱动） | ankle 是轮轴：速度控制；腿/头是位置伺服 |
| 关节动力学 | 无 | `armature=0.01, damping=0.05, frictionloss=0.02`；滚轮 `armature=0.002, damping=0.002` | 真实舵机的转动惯量/摩擦，也是 sim2real 的抓手 |
| 同步带 | `<equality>` 1.210526 | `<equality>` **1.305556（47:36）** | 见审计第 3 条 |
| 传感器 | 无 | `gyro / accelerometer / local_linvel / upvector`（`imu` site 在 base_link） | 观测与速度指令 metric 依赖；速度传感器必须叫 `local_linvel`（`UniformVelocityCommand` 的别名表只认它和 `gyro`） |
| 求解器 | SolidWorks 默认 | `implicitfast, timestep 0.002, cone=elliptic, impratio=10` | 3.4 kg、3 cm 滚轮的小机器人，2 ms 步长才稳 |
| keyframe | 无 | `stand`（全零关节 + base z=0.252，四轮离地 4 mm） | `default_keyframe_name` 与动作默认偏置都读它 |

### 2.1 驱动构型（与 URDF 语义一致）

- 每条腿 4 个位置伺服：`hip_yaw / hip_roll / hip_pitch / calf`；
- 每条腿 1 个速度伺服：`ankle`。ankle 是脚尖内的同步带主动轮，经 47:36 带动
  `roller_front / roller_back` 两个被动轮（`<equality>` 复现），所以
  **四个 roller 关节没有执行器、也不进策略接口**；
- 头部 4 个位置伺服 `neck_pitch / head_pitch / head_yaw / head_roll`，`mouth` 伺服保留在
  模型里但**暂不进策略动作**（keyframe ctrl=0 闭合保持），留作以后"叼取"类任务。
- 前进方向 +x（头朝 +x）；ankle 正速度 → 向 +x 滚动。地面速度 ≈ `1.3056 × 0.03 × ω_ankle`
  = **0.0392 m/rad**。

## 3. URDF 审计结论

对 URDF、SolidWorks CSV、导出 MJCF 三方逐项比对（质量/CoM/惯量/关节原点/轴/限位）。

**正常的部分**

- 20 个 link 的总质量 **3.4233 kg**，URDF / CSV / MJCF 质量与 CoM 完全一致；
- 所有惯量矩阵正定且满足三角不等式（导出时用的 `balanceinertia=true` 实际没有触发修正）；
  MJCF 的 `diaginertia` 与 URDF 特征值逐个吻合（最大误差 <1e-8）；
- 关节原点、轴向、parent-child 拓扑 URDF 与 MJCF 完全一致；
- 零位站立：四个滚轮中心 z 相同（-0.2181），轮半径 0.03 → **站立高度 0.2481 m**
  （导出件 spawn z=0.252 只高 4 mm，可直接沿用）；
- 支撑多边形 x∈[-0.0271, +0.0529]、y∈[±0.0829]，整机 CoM=(0.0011, 0.0004, -0.0460)：
  **四轮支撑内，静态稳定**。但注意余量不对称：后轮只剩 **2.8 cm**，前轮 5.2 cm，
  侧向 8.3 cm —— 站立任务里机器人最容易向后坐倒，`base_height`/`upright` 奖励和
  push 扰动要按这个方向优先调。

**需要确认/已按判断处理的偏差（"偏"）**

1. **同步带比不一致**：URDF/CSV 写 `mimic ×1.210526`（= 46/38），你给的实物是 **47:36
   = 1.305556**，差 7.9%。我按 47:36 建模。若最终以 46/38 为准，只改
   `cyberduck.xml` 里 4 条 `<equality polycoef>` 的系数即可（地面速度标定会同步变化：
   0.0392 → 0.0363 m/rad）。
2. **关节限位 CSV 与 URDF 不一致**（CSV 是 SolidWorks 原始值，URDF 是被改过的）：
   - `neck_pitch` 上限：CSV **2.92** vs URDF **1.877**
   - `head_roll` 限位：CSV **±0.436** vs URDF **±0.208**

   我沿用了 URDF（更小、更保守）。如果实机是 CSV 的行程，头部的动作要放宽——
   这直接影响 head_pose 命令和头部配重的用途。
3. **roller 关节的限位/力矩是复制粘贴错误**：CSV 里 roller 是 `effort=0, velocity=0`
   （即无限制的被动轮），URDF 却写成 `3.7 Nm / 31.416 rad/s`（和 ankle 一样）。
   入库模型把 roller 当纯被动关节处理，没有加任何执行器/力矩限制。
4. **阻尼来源**：CSV 的 `Dynamics Damping` 全为空，URDF 的 `0.02` 是导出器补的。
   MJCF 用 0.05（腿/头）+ frictionloss 0.02 作为伺服摩擦的一阶近似，并由 DR 覆盖。
5. **左右关节轴不镜像**：`hip_roll` 两侧都是 +x，`hip_yaw` 两侧都是 +z。这是常规做法
   （靠几何镜像而不是符号），但意味着**对称动作/对称奖励要显式给左侧取负**
   （hip_roll、hip_yaw），写镜像损失的 term 时别踩这个坑。
6. 导出件的碰撞体有 5 个 link 直接拿 mesh 当碰撞（hip_roll/hip_pitch/calf/roller/head），
   其中 roller 用 mesh 完全滚不起来；入库版本已全部替换（见第 2 节）。

## 4. 观测 / 动作维度契约（热切换的基础）

**动作 14 维**（两个 action term 依次拼接）：

| 下标 | 0-3 | 4-7 | 8-11 | 12-13 |
|---|---|---|---|---|
| term | `joint_pos` | `joint_pos` | `joint_pos` | `wheel_vel` |
| 关节 | l_hip_yaw, l_hip_roll, l_hip_pitch, l_calf | neck_pitch, head_pitch, head_yaw, head_roll | r_hip_yaw, r_hip_roll, r_hip_pitch, r_calf | l_ankle, r_ankle |
| 语义 | 位置目标 = 默认位 + 0.5·a（rad） | 同左 | 同左 | 速度目标 = 20·a（rad/s） |

**策略观测 59 维**：
`base_ang_vel(3) + projected_gravity(3) + joint_pos(12) + joint_vel(14) + last_action(14)
+ twist(3) + head_pose(4) + body_pose(6)`

**critic 观测 62 维** = 策略观测 + `base_lin_vel(3)`。

（2026-12-13：曾为侧向步态临时加过 `gait_phase` 2 维，已按用户要求回退，契约保持 59/62。）

几个刻意的决定：

- **不观测 ankle 角度**：轮子角度无界累积（20 s 可以转几百 rad），既不可学也不可部署；
  只观测 `joint_vel` 里的两个轮速。
- **actor 的 `joint_pos` 带编码器偏置（`biased: true`）**：真机反馈的是编码器读数
  （真值 + 零位偏置），而位置伺服的目标也在同一编码器系里，所以目标同样减去该偏置。
  critic 保持无偏（特权信息）。这一项和 `encoder_bias` 的 DR 是配套的：只开 DR 不把
  偏置喂给 actor，等于让策略在"真值反馈"上训练、到实机换成"带偏置反馈"。
- **位置动作有 16–30 ms 延迟**（`delay_min_lag/max_lag`，按物理子步计）；`wheel_vel` 没有延迟支持，
  真实时延需要在固件侧对齐（或给 velocity action 加 delay buffer）。
- **命令槽按 MicroDuck 的 `[twist(3), head_pose(4), body_pose(6)]` 固定 13 维**，
  当前任务用不到的槽补零而不是删掉，所以换任务时 actor 输入宽度不变。
- 与官方 MicroDuck 的 61 维相比差 2 维，差的正是 ankle 角度；动作 14 维一致但顺序不同
  （MicroDuck 把腿和头交错排列）。若要复用 MicroDuck 的 ONNX 权重，需要写一层重排
  适配器，而且它的 ankle 是位置伺服、我们的是速度轮，语义也不同——不建议直接套用。

## 5. 域随机化（DR）与 sim2real

`base.yaml` 里默认开着的项（除 `push_robot` 是 interval，其余都是 reset 级，
走 `ManagerBasedRlEnv` 的标准 payload 路径）：

| term | 范围 | 目的 |
|---|---|---|
| `pd_gains` | kp/kd ×[0.8,1.2] | 舵机刚度/阻尼差异（kp 只作用位置舵机，kd 含轮速舵机） |
| `joint_frictionloss` | 腿/头 [0.004,0.04]，ankle [0.0005,0.006] | **伺服库仑摩擦**——小机器人上占比最大的未建模项 |
| `joint_damping` | 腿/头 [0.01,0.09]，ankle [0.001,0.006] | 粘性阻尼 |
| `roller_friction` | 滚轮滑动摩擦 [0.6,1.2] | 地面材质、轮面磨损 |
| `joint_armature` | [0.008,0.012] | 电机+减速器折算惯量 |
| `base_mass` | 质量+惯量 log-uniform ×[0.95,1.05] | 电池/外壳差异（比只加质量更接近真实分布） |
| `base_com` / `head_com` | ±1 cm / ±3 mm | 配重与头部装配差异（头 0.45 kg 且偏前，对 CoM 影响大） |
| `encoder_bias` | ±0.01 rad | 舵机零位标定误差（actor 观测**带**该偏置，见 §4） |
| `gravity` | ±1%（9.711–9.909 m/s²） | 不同场地/标定 |
| `push_robot` | 4–8 s 一次、±0.3 rad/s；线速度按课程 **0.2 → 0.35 → 0.5 → 0.6 m/s**（2000/4000/6000 控制步） | 抗扰，并把扰动逐步拉到初始训练的 3× |
| root reset | yaw ±π、±0.1 m/s 初速 | 起始状态鲁棒 |

**观测侧的传感器误差**（actor 专用，critic 保持干净）：

- gyro / 重力方向带 **per-env 常数 IMU 安装误差**（`CyberDuckImuMisaligned`，
  `max_angle_deg: 6`，与 MicroDuck 一致；GYRO 与 gravity 用同一个采样四元数）——
  比逐帧噪声更接近"每台机器装歪一个固定角度"的真实情况；
- 叠加原有噪声：gyro ±0.03 rad/s、gravity ±0.05、关节角 ±0.01 rad、关节速度 ±0.5；
- **控制延迟**：位置动作 `delay_min_lag: 8, delay_max_lag: 15`（sim_dt=2 ms →
  **16–30 ms**，对齐 MicroDuck 实测的 15–30 ms 指令延迟）。

两个没做成配置项、必须靠标定的量：

1. **同步带比**（47:36 齿数、张紧、背隙）——仿真里是硬约束，实机有弹性。上机先测
   "ankle 转 10 rad 的实际位移"，用它反标 `polycoef` 和 `wheel_vel` 的 scale；
2. **滚轮滚阻/轴承阻力**——当前只有滑动摩擦 DR，球的滚动阻力在 MuJoCo 里不建模
   （`condim=3` 无 torsional/rolling friction），实机轮子会"更沉"。

`CyberDuckJointFriction`（`tasks/locomotion/cyberduck/manager_terms.py`）是为补
UniLab 1.6.6 的空白而写的：entity 层早就有 `dof_frictionloss` / `dof_damping` 的
reset 能力（MuJoCo backend 也声明支持），但 mdp 只暴露了 `dof_armature`。它支持
单个区间或 `{关节名正则: [low, high]}` 分组，两种 reset 选择器（row ids 与
`ResetSelection`）都实现了，所以不会把环境逼回 eager autoreset。

## 6. 任务路线图（全部共用第 4 节契约）

新增任务的正确做法是 **新建 `conf/ppo/task/cyberduck_<name>_flat/base.yaml`，
`defaults: - /task/cyberduck_stand_flat/base` 继承观测/动作/DR，只改
命令、奖励、终止**；`tasks/locomotion/cyberduck/__init__.py` 里加一行注册。

| 任务 | 新增内容 | 关键 term |
|---|---|---|
| `CyberDuckStandFlat`（已交付） | 站立保持 | `track_linear_velocity`(零指令) + `upright` + `posture` + `base_height` |
| `CyberDuckDriveFlat`（轮式） | `vx∈[-0.5,0.7]`、`wz∈[-1,1]`、`vy=0`（横移交给侧步任务）；`upright` 0.6/std 0.3 允许侧倾；`posture` 0.8（hip_roll std 0.35）；`joint_vel` 只罚 12 个腿/头关节 | `track_linear/angular_velocity` + `upright` + `posture` + `base_height` |
| `CyberDuckSideStepFlat`（侧步） | 只 `vy∈±0.08`；`body_pose` 末两槽放教师时钟；奖励=教师动作模仿 1.0 + 左右卸载力跟踪 0.6 + 加载脚滑移 −0.5 + 带号侧向速度 1.0 | `reference_action` + `load_tracking` + `loaded_slip` + `lateral_progress` |
| `CyberDuckRollFlat`（翻滚/前滚，已实现 2026-12-16） | 状态式 roulade（无相位时钟）：站立/中段翻滚 spawn、tuck、FK 贴地 | `roulade_progress`（支持+矢状门控）、head latch/head pivot、落地完成门控系列、`stand_tax`、`rise_velocity`；详见 `docs/cyberduck/cyberduck_roll_training_zh.md` |
| `CyberDuckRecoveryFlat`（倒地自启） | reset 采样仰/俯/侧躺姿；起身里程碑奖励（高度+直立+四轮着地） | `rise` + `recover_complete` + `settle`（可参考 `xqrobotwl` 跌倒恢复的教训） |
| `CyberDuckSideRollFlat`（侧翻） | 侧向 body_pose 相位 + `hip_roll` 目标 | 侧向姿态跟踪 + 关节限位惩罚 |

写新任务时的三条硬约束：

1. **不要改 `env.observations` / `env.actions`**——改了维度就失去热切换；
2. 命令槽只准改 `ranges`（`UniformVelocityCommandCfg.Ranges` 和
   `CyberDuckPoseCommandCfg.ranges`），不准增删 term；
3. 新增 keyframe（蹲伏/坐）放在 `scene_flat.xml` 的 `<keyframe>` 里，并给任务一份
   `default_keyframe_name`；`posture` 奖励的默认位就是 keyframe 的 qpos。

## 7. 运行环境（本机 macOS 特别注意）

- **不要把 venv 放在 iCloud 目录**：`UniLab/.venv` 里的 `.pth` 会被 iCloud 打上
  `UF_HIDDEN`，Python 3.13 的 `site` 会直接跳过它（`Skipping hidden .pth file`），
  表现为 `ModuleNotFoundError: No module named 'unilab'`；而且 torch 的动态库走
  iCloud FUSE 读取会慢到分钟级。本机用一个仓库外 venv：

  ```bash
  export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
  uv sync --frozen --extra mujoco      # 已执行
  ```

- 1.6.6 的 PPO 入口有个现存 bug：`conf/ppo/config.yaml` 仍带 `algo.resume: false`，
  而 `reject_removed_ppo_resume_keys` 对任何非 null 值 fail closed（go2/g1 同样失败）。
  CyberDuck 的任务 YAML 里显式写了 `algo.resume: null` 规避；其他任务需要
  命令行加 `algo.resume=null`，或由仓库维护者从 `conf/ppo/config.yaml` 删掉该键。

- 训练 / 评估：

  ```bash
  export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
  uv run train --algo ppo --task cyberduck_stand_flat --sim mujoco \
    algo.num_envs=1024 algo.max_iterations=1500 training.no_play=true
  # 回放/录像：--render-mode record 会把 play_video.mp4 写进所选 run 目录
  uv run eval --algo ppo --task cyberduck_stand_flat --sim mujoco --load-run -1 \
    --render-mode record

  # 小规模冒烟（本机）
  uv run train --algo ppo --task cyberduck_stand_flat --sim mujoco \
    algo.num_envs=64 algo.max_iterations=2 training.no_play=true
  ```

  注意 `--render-mode none` 会直接跳过回放（`should_run_playback` 对 "none" 返回 False），
  想真正跑一遍策略要用 `record` / `interactive` / `viser`。

- 本机实测：64 env 约 3k steps/s，256 env 约 1 万 steps/s 量级；正式训练（1024+ env）
  仍然建议放 GPU 服务器，把 `cyberduck/assets/*.STL` 一起同步过去（不进 git）。

### 7.1 部署侧必须复现的契约

ONNX（`policy.onnx`，`[1,59] → [1,14]`）已经把观测归一化烘进图里，板端只需要拼**原始**
59 维观测、解码 14 维动作。**59 维里没有特权信息**：唯一的特权量 `base_lin_vel` 只在
critic（62 维）里，不参与部署。逐项对齐：

| 项 | 板端必须做的事 |
|---|---|
| 观测顺序 | 严格按 §4：angvel(3)、gravity(3)、12 个关节角、14 个关节速度、上一步动作(14)、twist(3)、head_pose(4)、body_pose(6) |
| 关节角 | `encoder_reading − keyframe_default`，**保留编码器零位偏置**（不要用 CAD 真值去补），单位 rad |
| 关节速度 | 14 个电机转速（含两个 ankle 轮速），低通后输入 |
| gravity | IMU 四元数把世界重力投到机体系；与 gyro 共同承受安装误差（训练时已随机 6°） |
| 动作 | `target = default + 0.5·a`（12 个位置）、`ω = 20·a`（2 个轮速）、mouth 保持 0；clamp 到关节限位后再下发 |
| 频率 | 策略 50 Hz；内环伺服 ≥200 Hz；命令延迟 16–30 ms（训练已按此建模） |
| 安全 | 首次上机加输出限幅/变化率限制（策略输出本身无界）、倾角 >30° 停止、轮速上限 ±20 rad/s |

上机前的标定三件套：

1. ankle 转 10 rad 量实际位移 → 反标 `wheel_vel` 的 20 rad/s scale 与 `<equality>` 的 47:36；
2. 位置舵机阶跃响应 → 估计真实 kp/kv 与库仑摩擦，对照 DR 区间是否覆盖；
3. 端到端时延（策略 tick → 舵机响应）→ 对照 16–30 ms。

## 8. 测试

`tests/envs/locomotion/cyberduck/test_manager_based_cfg.py`：

- 4 个快速用例锁 owner YAML（任务名、场景、动作布局、命令槽、roller/ankle 不进接口）；
- 1 个 `slow` 用例真正构造 `ManagerBasedRlEnv`，断言
  `action_space=(14,)`、`obs_groups_spec={"obs":59,"critic":62}`、reset 输出形状。

```bash
uv run pytest tests/envs/locomotion/cyberduck/test_manager_based_cfg.py -q          # 快速
uv run pytest tests/envs/locomotion/cyberduck/test_manager_based_cfg.py -q -m slow  # 含构造
```

## 9. 本机验证结果（2026-12-12，M4 Mac mini）

### 9.1 部署级 DR 版本（当前默认配置）

PPO，512 env × 800 iter（9.83M env steps，778 s，12.6k steps/s；延迟导致约 7% 吞吐损失）：

- `Train/mean_reward` 0.5 → 75.8（best 82.2）——比无延迟/无摩擦 DR 的旧版低，
  因为任务变难了，这是预期不是退化；
- `Train/mean_episode_length` 19 → 956.4 / 1000 步；
- 确定性回放（16 env × 600 步，DR 仍按训练分布逐回合重采样）：
  **0 次终止**，base 高度 0.2488 m，倾角 6.4° 均值 / 17.5° p95，
  平均速度 0.055 m/s，12 s 漂移 0.24 m（均值）/ 0.43 m（最大），轮速 |ω| 均值 1.3 rad/s；
- 产物：`model_799.pt`、`policy.onnx`（`[1,59] → [1,14]`，14 KB）、`play_video.mp4`。

### 9.2 同一测试分布下，旧策略 vs 新策略（关键证据）

把**旧配置训出来的 model_799**（无 biased obs、无延迟、无摩擦 DR）放进新配置的环境里回放：

| 指标 | 旧策略 | 新策略 |
|---|---|---|
| 600 步内终止次数 | **174** | **0** |
| 倾角均值 / p95 | 12.4° / 28.1° | 6.4° / 17.5° |
| 平均速度 | 0.286 m/s | 0.055 m/s |
| 轮速峰值 | 23.5 rad/s | 6.9 rad/s |

结论：编码器偏置 + 6° IMU 安装误差 + 伺服摩擦 DR + 16–30 ms 延迟这一组"部署级"扰动，
会让按理想伺服训练出来的策略直接失效；补上这些项后同一预算下的策略稳定站立。
注意回放是在训练分布下做的（DR 每回合重采样），所以两侧不是"无扰动"的绝对成绩。

### 9.3 更早的无延迟版本（对照）

512 env × 800 iter（9.83M steps，731 s，13.5k steps/s）：reward 87.6（best 90.5）、
episode 982.6 步；但在 9.2 的新分布下不可用（174 次终止）。

剩余优化方向：漂移（可加 `wheel_speed`/`stand_still` 奖励或提高
`track_linear_velocity` 权重）、倾角偏置（检查 `upright` std 与 CoM 偏后 2.8 cm 的关系）。

### 9.4 站稳能力评估：push 扫描（64 env × 20 s，单次试验，二项噪声约 ±6%）

| push ±m/s | 零动作 + PD 保持 | model_400 | model_799 |
|---|---|---|---|
| 0.2（训练分布） | 98.4% | 98.4% | **100%** |
| 0.4 | 67.2% | **100%** | 84.4% |
| 0.6 | 31.2% | **76.6%** | 46.9% |
| 0.8 | 14.1% | **35.9%** | 25.0% |

真实姿态（从根四元数算，不用带噪声/安装误差的观测）：model_799 倾角 mean 1.31°、
p95 2.99°、max 7.2°，站高 0.2487 m（σ 0.8 mm）；零动作基线更"死"（0.39° / 0.97°）。
动作抖动：model_799 action-rate RMS 1.38、轮速 p95 3.5 rad/s；零动作是 0 / 0.49 rad/s。
偏航：随机 yaw push（±0.3 rad/s）让 20 s 内 yaw 漂 80–95°，策略自身还会激出
45–110°/s 的 yaw 摆动（零动作 4.5°/s）。

结论与改进方向：

1. **训练分布内"零动作"就够**——四球静态支撑 + 位置伺服 PD 已经把这个任务做完了；
   RL 的价值只在 2–4× 训练扰动上体现（0.4/0.6/0.8 m/s 都显著优于基线）。
2. **model_799 在分布外不如 model_400**，是后期退化/过拟合的典型信号；选 checkpoint
   应该看扰动扫描曲线，不要只看训练 reward（与用户此前 xqrobotwl 项目的教训一致）。
3. 已按此改了一版（`init_std 0.6→0.3`、`entropy_coef 3e-3→1e-3`、`action_rate -0.01→-0.05`、
   push 课程 0.2→0.6），结果见 §9.5。stand 任务还应补 yaw-hold（或把 yaw 纳入 twist），
   否则偏航这个模态没人管；walk 任务必须显式处理 yaw。

### 9.5 压抖动 + push 课程之后（第二版，801 iter）

改动：`init_std 0.6→0.3`、`entropy_coef 3e-3→1e-3`、`action_rate -0.01→-0.05`、
push 课程 0.2→0.35→0.5→0.6（2000/4000/6000 控制步）。512 env × 800 iter，9.83M steps，
12.6k steps/s，reward 0.5→81.9（best 90.1），episode 19→930。

push 存活率（64 env × 20 s，单次试验；课程在评估时关闭、显式设 push 幅度）：

| push ±m/s | 零动作基线 | 第一版 model_400 | 第一版 model_799 | **第二版 model_400** | **第二版 model_799** |
|---|---|---|---|---|---|
| 0.2（初始分布） | 100% | 98.4% | 100% | 100% | **100%** |
| 0.4 | 60.9% | 100% | 84.4% | 93.8% | **100%** |
| 0.6 | 34.4% | 76.6% | 46.9% | 56.2% | **90.6%** |
| 0.8 | 12.5% | 35.9% | 25.0% | 29.7% | **51.6%** |

抖动（0.2 m/s、64 env × 20 s）：

| 指标 | 第一版 model_799 | 第二版 model_799 |
|---|---|---|
| action-rate RMS | 1.38 | **0.316** |
| 轮速 p95 | 3.55 rad/s | **2.9 rad/s** |
| yaw 摆动（|rate| 均值） | 45.5 °/s | **16.2 °/s** |
| 真实倾角 mean / p95 | 1.31° / 2.99° | **0.82° / 1.5°** |
| 站高 mean | 0.2487 m | 0.2495 m |
| 每步 reward | 0.0952 | **0.1034**（零动作基线 0.1096） |

结论：压抖动没有牺牲抗扰，反而把 3–4× 扰动下的存活率几乎翻倍（0.6 m/s：46.9%→90.6%，
0.8 m/s：25%→51.6%），说明第一版的抖动是"把力矩花在噪声上"。同时第二版的
model_799 不再比 model_400 差，之前那个过训练退化在这个预算下消失。

### 9.7 第三版：yaw-hold + 1500 iter

改动：`tracking_ang_vel` 由 `std 0.5 / weight 0.5` 改为 `std 0.2 rad/s / weight 1.5`；
预算 800→1500 iter。训练 18.4M steps、1469 s、12.6k steps/s，reward 0.5→93.9（best 97.5），
episode 979/1000。

站立（0.2 m/s、DR、延迟）：0/128 摔倒，真实倾角 **0.55–0.62°**（p95 1.2°），站高 0.2492 m，
速度 0.028 m/s，轮速 p95 1.9 rad/s，action-rate 0.311，yaw 摆动 11°/s。

push 存活率（同一 checkpoint 多次试验，单次 n=64 噪声 ±6–8%）：

| push ±m/s | 零动作基线 | 第二版 model_799 | **第三版 model_1499** |
|---|---|---|---|
| 0.2 | 98.4% | 100% | **100%** |
| 0.4 | 70.3% | 100% | **100%** |
| 0.6 | 31.2% | 90.6% | **91–98%** |
| 0.8 | 14.1% | 52–61% | **47–61%（持平）** |

yaw 隔离测试（关掉 push 的 yaw 分量，只留 ±0.2 m/s 平移 push，64 env × 20 s）：

| | 20 s yaw 漂移均值 | p95 | yaw rate 均值 |
|---|---|---|---|
| 零动作 + PD | 43.6° | 153.9° | 3.8 °/s |
| 第三版策略 | **9.2°** | **32.6°** | 10.1 °/s |

打开 ±0.3 rad/s 的 yaw kick 后，两者 20 s 都漂 ~80–93°：**策略学会了压慢漂移，但压不住强脉冲**
（球足对 yaw 的约束很弱，0.3 rad/s 的瞬时角速度在 3.4 kg 上只能靠轮子/髋 yaw 慢慢拉回）。

checkpoint 扫描（0.6 / 0.8 两档，各两次试验）：700 iter 之后进入平台
（0.6 档 0.92–0.98，0.8 档 0.47–0.59），1500 iter 既没有继续提升也没有退化
——**这个 stand 任务的预算饱和点在 ~700–1000 iter**。

结论：yaw-hold 有效（隔离测试 43.6°→9.2°），抗扰比第二版再好一档；0.8 m/s 已接近本任务上限，
继续堆 iter 收益递减。下一步应该转向 walk 任务或更强的扰动形态（斜坡、冲击、地面摩擦分区），
而不是继续延长 stand 的训练。

### 9.8 全向移动任务：可行性探针与第一版结果

**平台能力探针（开环、固定 ctrl）**：

| 指令 | 实测 | 结论 |
|---|---|---|
| 两侧 ankle 10 rad/s 直行 | v=(0.303, 0) m/s，z=0.248 | 直行 OK |
| hip_yaw 转 5° / 10° + 直行 | v=(0.302,+0.026) / (0.298,+0.053)，z=0.248 | 蟹行锥 ≤10°，vy/vx≈0.18 |
| hip_yaw 转 15° / 20° / 25° + 直行 | **直接倒地**（z=0.083） | 大角度转向不可行 |
| 左右差速 ±4 / ±6 / ±8 / ±10 rad/s | wz = -2.0 / -1.2 / -2.2 / -2.3 rad/s，z=0.250 | 差速偏航强 |
| 差速 ±12 rad/s | 倒地（z=0.083） | 差速上限 ~10 |

结论：**纯横移（vx=0、vy≠0）在这台机器上物理不可达**——唯一横移手段是 hip_yaw 把轮平面转过去，
开环超过 15° 就倒，±10° 只能给到 vy/vx≈0.18 的蟹行分量；yaw 走左右轮差速，可到 ~2 rad/s。
所以"全向"应理解为 **差速驱动 + 小蟹行**，而不是独立 vx/vy。

**第一版（vx±0.7、vy±0.25、wz±0.8，track_ang std 0.3）**：1500 iter，reward 0.5→90.5（best 99.5），
episode 976/1000。随机指令跟踪（64 env × 20 s）：

| 分量 | RMSE | 成功率 | 零动作基线 RMSE |
|---|---|---|---|
| vx | **0.074** | 98.4%（<0.2） | 0.353 |
| vy | 0.125 | 86.3%（<0.2） | 0.149 |
| wz | 0.884 | 28.9%（<0.3） | 0.445 |

固定指令：前进 0.5 → 实测 0.553 ✓；后退 -0.3 → -0.312 但带 -0.30 rad/s 自旋；
横移 0.2 → 实际 0（并且自旋 -1.05 rad/s）；yaw 0.6 → 实际 -0.04（完全忽略）。
原因两条：**vy 不可达**（上面探针）与 **wz 奖励信号几乎为零**（std 0.3 时 0.8 rad/s 的指令
reward ≈ e^{-7} ，策略学不到），另外 posture 的 hip_yaw std 0.10 也在惩罚转向。

第二版据此改为可行指令空间（vy ±0.1、wz ±1.0、track_ang std 0.5 / weight 2.0、
hip_yaw posture std 0.30），见 §9.9。

### 9.9 全向任务第二版（可行指令空间）

改动：`vy ±0.1`、`wz ±1.0`、`track_ang 2.0 / std 0.5`、`posture` 的 hip_yaw std 0.30、
腿 std 放宽。1500 iter，reward 0.5→104.7（best 113.6），episode 959/1000，0 摔倒。

随机指令（64 env × 20 s）：

| 分量 | v1 RMSE / 成功率 | **v2 RMSE / 成功率** | 零动作 RMSE |
|---|---|---|---|
| vx | 0.074 / 98.4% | **0.058 / 98.6%** | 0.331 |
| vy | 0.125 / 86.3% | **0.059 / 99.7%** | 0.054 |
| wz | 0.884 / 28.9% | **0.306 / 69.6%** | 0.556 |

固定指令（10 s，前 1 s 不计）：

| 指令 | v1 实际 | **v2 实际** |
|---|---|---|
| forward 0.5 | 0.553 | 0.480 |
| backward -0.3 | -0.312（带 -0.30 rad/s 自旋） | -0.318（自旋 0.07） |
| crab 0.5/0.1 | — | (0.479, 0.019) |
| yaw 0.6 | -0.036 | **0.384** |
| yaw -1.0 | — | **-0.68** |
| diag 0.4/0.1/0.5 | — | (0.375, 0.005, 0.206) |

checkpoint 扫描（随机指令）：wz RMSE / 成功率
400→0.777 / 29.7%、800→0.635 / 36.3%、1200→0.475 / 51.5%、1499→0.306 / 69.6%
——**单调改善、远未饱和**，说明 yaw 跟踪主要受训练预算限制。

剩余问题：yaw 只跟到指令的 65–68%；蟹行只到 0.019/0.1（`track_lin` 在小误差处梯度平）；
前进 0.48/0.50 略欠。下一步优先加预算（3000 iter）或提高 `track_ang` 权重后再调 std。

### 9.10 侧向移动：三次尝试与最终方案

**修正**：之前 §9.8 的"纯横移不可达"只对**滚动**成立。机器人有完整髋关节自由度，
侧向移动的正确形式是**抬腿迈步**：

- 髋 roll 到轮底力臂 ≈ 0.150 m，`hip_roll ±0.384 rad` → 单腿侧向可达 **±5.6 cm**；
- 原始轮距半宽 8.3 cm：重心要移到单脚上方需侧移 8.3 cm > 5.6 cm → 原站姿静态抬腿不可行；
- 两腿内收（`hip_roll` 反向 ≈ −0.30 rad）把半轮距收到 **≈3.2 cm**，重心只需侧移 3 cm
  < 5.6 cm → **静态卸载可行**（人式侧步：窄站 → 侧移重心 → 抬腿 → 落步）。

开环探针：窄站稳定；重心侧移 4.1 cm；把轮架"卷起"（hip_pitch→0.05, calf→−1.5）可把单腿抬到
**0.15 m**，但没有闭环平衡 → 翻车。说明机构可行、需要 RL 学平衡。

**三次 RL 尝试**：

| 版本 | 配置 | 侧向结果 |
|---|---|---|
| v1 | vy ±0.2，内置 `feet_air_time` 0.3 | vy 0.001，离地 0.3–0.7%（策略不抬脚） |
| v2 | 侧向专用离地奖励 1.5（仅 |vy|>0.05 门控），vy ±0.15 | vy 0.011，离地 0.4–0.7% |
| v3 | 再放宽 `upright`（2.0/0.15 → 0.6/0.30）与 hip_roll posture std（0.15→0.35） | +0.15: vy 0.031、离地 0.2/0.4%；−0.15: vy −0.030、离地 2.5/4.1% 且开始摔 |

| v4 | 加 `gait_phase(sin,cos)` 观测 + `CyberDuckPhaseGait` 相位接触奖励（契约 61/64） | +0.15: vy 0.034、离地 L2.2%/R4.4%；−0.15: vy −0.039、**左腿离地 29.9%**，但 500 步×16 env 内摔 19 次；且 wz 成功率从 83% 掉到 43%、reward 95.3→63.8 |

结论：**只靠"离地奖励"无法让策略自发发现"重心转移+抬腿"的协调动作**（风险高、探索稀疏）；
相位奖励能让它抬起一条腿，但**一个任务里同时学轮式驱动、差速转向和侧步**，1500 iter 不够且互相打架。
stand 在新契约下无退化（0 摔、倾角 0.65°、action-rate 0.23）。

**已拆分**：侧步独立成 `CyberDuckSideStepFlat`（`conf/ppo/task/cyberduck_side_step_flat/`）：

- 指令只保留 `vy ∈ ±0.08`（vx = wz = 0），`max_iterations: 6000`（MicroDuck 的 swizzle 用 5 万）；
- 相位奖励 `phase_gait` 权重 1.5 迁到这个任务，轮式 `CyberDuckWalkFlat` 恢复为 `vy = 0` 的
  纯 vx/wz 任务（相位奖励在 walk 里曾把 wz 成功率从 83% 拉到 43%）；
- 三个任务共用同一 61/64 契约（stand / walk / side-step 可互相热切换）；
- 观测里的 `gait_phase` 是纯计算量（50 Hz tick），部署无特权信息，见 §7.1。

**v5（拆分后首次 6000 iter）暴露了两个奖励缺陷**：训练 reward 115（best 128），但确定性回放
**离地 0.00、vy 0.001**——策略学会了站着拿分：

1. 指令只有 ±0.08，而 `track_lin` 的 std 是 0.3 → 站着不动的误差 0.08 仍拿到
   `exp(-0.0064/0.09) = 93%` 的跟踪奖励；
2. 相位奖励按"接触匹配率"算 → 站着时站姿脚天然匹配，白拿 ~50%。

修正：① 侧步任务的 `track_lin` std 收紧到 **0.12**（0.08 误差只剩 64%）；
② `CyberDuckPhaseGait` 改为**只奖励"该摆动的那只脚真的离地"**（站着得 0）。
拆分后轮式 walk 已恢复：wz 成功率 **79.7%**、vx RMSE 0.095（相位奖励曾把它打到 43%）。

**v6（修正后 3000 iter）仍不抬脚**（离地 0.00、vy 0.003），奖励分解给出了根因：

| term | 站着时的值（pre-dt） | 满分 |
|---|---|---|
| tracking_lin_vel | 1.27 | 2.0 |
| tracking_ang_vel | 1.84 | 2.0 |
| upright | 0.59 | 0.6 |
| posture | 0.71 | 0.8 |
| alive | 0.50 | 0.5 |
| **phase_gait** | **0.005** | 1.5 |

把"学会侧步"的边际收益和风险算清楚：完美侧步最多再加 `0.73（跟踪）+ 1.5（相位）≈ +2.2`
（乘 dt 后 **+0.045/步**）；而摔一次直接结束 episode，损失约 100。也就是**每步只要有 ~1% 的
摔倒风险，站着不动就是最优策略**。这不是探索不够，是奖励-风险结构本身把侧步压死了。

结论：纯奖励整形在这台小机器人上无法诱发侧步。可行路线只剩两条：
1. **参考步态 + 模仿/motion tracking**（先设计一条侧步轨迹，再用 tracking 奖励或 BC 引导）；
2. 大幅提高相位权重（8–10×）+ 收紧跟踪核，同时接受更高的早期摔倒率，用远大于 3000 的预算训练。

**最终状态（2026-12-13）**：用户要求保持干净契约，以上相位/侧步相关设计已全部回退——
`gait_phase` 观测、`CyberDuckPhaseGait`/`CyberDuckGaitPhase` 任务项、`CyberDuckSideStepFlat`
任务与注册均已删除，观测恢复 **59 / 62**。侧步作为待办保留，调研与方案见
[`docs/cyberduck/cyberduck_lateral_plan_zh.md`](cyberduck_lateral_plan_zh.md)（其中扩维部分已标注暂不执行）。
当前交付：stand（新 HOME，59/62）与 walk（轮式 vx/wz，59/62）。

最终方案是**步态相位**：观测加 `gait_phase(sin, cos)`（1.2 Hz，契约 61/64），
奖励用 `CyberDuckPhaseGait` 按相位检查脚接触是否符合"左脚前半周期摆动、右脚后半周期摆动"
（`duty 0.45`，仅 `|vy_cmd|>0.05` 时计分）。相位与奖励都用 `common_step_counter` 推导，
无共享状态、不会漂移。

### 9.11 干净契约（59/62）最终数据

**stand（新 HOME，`2026-12-12_22-37-42`，59/62）**：0 摔、真实倾角 0.5–0.7°、
站高 0.2197 m、action-rate 0.23；push 0.4/0.6/0.8 → 100% / 95.3% / 57.8%。

**walk（轮式 vx/wz，`2026-12-13_09-23-51`，59/62）**：1500 iter，reward 95.7（best 102.4），
episode 974/1000，0 摔：

| 指标 | 值 |
|---|---|
| vx RMSE / 成功率 | **0.080** / 98.3%（<0.2 m/s） |
| wz RMSE / 成功率 | **0.202** / 88.5%（<0.3 rad/s） |
| 固定指令 | 前进 0.5→0.493；后退 −0.3→−0.322；yaw 0.6→0.483；yaw −1.0→−0.982；斜向 0.4/0.5→0.405/0.394 |

## 10. 侧向移动：目标驱动（2026-12-13，取代教师/相位方案）

**设计原则**：只给"横向移动"这个目标，不规定步态、不给相位、不给教师。早期用教师/相位
的方案（`reference.py`、`CyberDuckSkillClockCommand`、相位奖励）已证明只能原地踏步或扑倒，
作为历史保留但不再用于训练。

三步改造（全部不涉及观测维度，契约仍是 59/62）：

1. **目标改成位移而不是速度**：`track_lin_vel` 的速度核会饱和（0.08 m/s 指令下站着仍拿 93%），
   换成 `CyberDuckGatedLateralProgress`：`50 × clamp(dir·Δy_body, ±2 cm)`，只统计"站直"
   （高 >0.15 m、倾角 <0.5 rad）时的**机体系**位移——任何 1 mm 横移都有梯度。
2. **摔倒不再终止**：`bad_orientation` / `root_height` 置空，摔倒只浪费时间，探索才有容错。
3. **站稳作为前提**（用户强调）：加回极小的 `upright`（0.25 / std 0.30）与 `base_height`
   （−20，目标 0.2196），比位移项小约 50 倍，只用来堵住"侧向扑倒刷分"的捷径。

**已发现的坑（重要）**：第一版把奖励写成**世界系 y 位移**，策略学会"边转边跑"（20 s 世界
+8.6 m、yaw 漂移 −80°）——指令是机体系 vy，世界系会奖励转圈。已改为把位移旋转回上一
步机体系再计分。

**中途数据（模型 2000/3000，修正坐标系后）**：机体系 vy +0.498（+指令）/ −0.652（−指令），
两个方向符号正确；但站直占比只有 16–18%，即策略靠"侧向扑倒"刷分，故补第 3 条站稳激励后重训。

**第二轮发现（模型 1000，站稳激励已开）**：站直占比升到 73–76%、零摔倒，但世界系净横移
≈ 0（−0.088 / +0.013 m），84–88% 的时间底座以约 4.6 rad/s **原地自旋**。原因：奖励用
"上一帧机体系"投影，机器人一边转一边走小圈时，每一帧的"侧向"都被重新定义，机体 vy 看着
有 0.3 m/s，实际在原地打转。这属于任务规范问题——指令本来就写着 `ang_vel_z = 0`。

**第三轮发现（模型 1000，加角速度跟踪后）**：自旋降到 3%（|ω|>1 rad/s）、站直 92–97%，
机体 vy 符号正确（+0.26 / −0.32），但世界系轨迹仍是弧线。逐环境诊断找到真凶：**倒车漂移**
——机体 `vx ≈ −1.0 m/s`（指令要求 0），机器人用髋关节把轮子斜 25°，高速倒车时机体系自然
带出 vy≈0.45，10 s 内世界位移 ±10 m。奖励当时只认 y 位移，完全不约束 vx。

**第四轮的修正（当前训练）**：

- `CyberDuckGatedLateralProgress` 增加**指令一致性因子**：横向位移乘以
  `exp(-(vx/0.12)² - (ωz/0.3)²)`，只在其余指令分量（前向速度 0、角速度 0）基本满足时才
  计分。平滑因子而非硬门控，保留梯度。
- 发现"零指令 exp 核"不能做正奖励：`tracking_ang_vel` weight 2.0 时站着不动就白拿
  2.0（0.04/步），是横移收益（0.0032/步）的 12 倍，策略会直接站死。故该项保持 0，航向
  稳定性改由一致性因子约束。
- 收益平衡：横移权重 50→100、`upright` 0.25→0.15。按指令横移约 0.0062/步，站死约
  0.0030/步，移动有 2 倍收益；倒车漂移被一致性因子归零。

**第五轮发现（一致性因子版 model_1000）**：站直 100%、高度 0.224，但奖励分解显示**横移项
恒为 0**，总收益几乎全部来自站直（0.003/步）——策略卡在"站着不动"的局部最优；同时 +指令
51%、−指令 99% 的时间在自旋（自旋不赚钱，但也没代价）。根因有两条：

1. **探索坍缩**：侧步任务继承了站稳任务的 `init_std 0.3 / entropy_coef 1e-3`，到 1000 iter
   动作 std 只剩 0.11；发现全新步态需要远比这更宽的探索。
2. **一致性因子 σx=0.12 太紧**：早期侧向试探必然带 vx 噪声，被 `exp(-(vx/0.12)²)` 掐掉，
   梯度传不回去。

**第五轮修正（当前训练）**：`init_std 0.3→0.8`、`entropy_coef 1e-3→5e-3`；一致性
`forward_speed_std 0.12→0.30`、`yaw_rate_std 0.3→0.4`（倒车 1 m/s 仍归零，但 0.3 m/s
的早期试探保留 37% 梯度）；新增任务侧 **`CyberDuckYawRatePenalty`**（返回机体 ωz²，
weight −0.1，站立时为 0）：零指令不能用正 exp 核表达（见上），用二次惩罚消除免费自旋；
`upright` 0.15→0.10（站死 0.0020/步，正确横移 0.0052/步，2.6 倍）。

**第六轮发现（高探索版 model_1000）**：机体 vy 符号已正确（+0.12/−0.09）、站直 97–100%、
自旋 1–4%，但逐环境诊断显示机体 **vx≈−0.5 m/s、ωz≈0.3–0.6 rad/s**：策略一边倒车一边持续偏航。
奖励分解：横移项仅 0.0001–0.0003/步（被 vx 一致性因子压掉），yaw 惩罚反而更大，总收益仍靠
站直 0.0017–0.0020。**另修正评估口径**：reset 的底座朝向是 ±180° 随机化的，世界系 dy 均值
会被随机朝向抵消（噪声主导），改用"相对每个环境初始朝向的机体系侧向位移 `lateral_net`"，
并单独报告 yaw 漂移。

**第六轮修正（当前训练）**：把两个零指令分量变成**有界代价**
`CyberDuckBodyVelocityPenalty = 1 − exp(−(v/σ)²)`（站立时为 0，饱和 −0.2·dt）：
前向速度 axis 0 / σ 0.20 / weight −0.2、角速度 axis 2 / σ 0.15 / weight −0.2；横移权重
100→200、`upright` 0.10→0.08（站死 0.0016/步，正确横移 0.0064/步，4 倍）；一致性 σw 0.4→0.3。
此时"倒车+偏航"解的总惩罚（−0.01/步量级）远超其余收益，策略必须用腿重新找解。

**第七轮发现（有界惩罚版 model_1000）**：策略学会**前倾 40° 后静止**（z=0.176，20 步后不再
移动），站直占比 1–3%，横移≈0；训练总奖励为负（−15→−1.66）。根因：`upright` 用 exp 核，
40° 时梯度几乎为零，从任何"死姿态"都拉不回来；且速度惩罚相对过重（σ 0.20/0.15 会把正常
步态的前向/偏航瞬态也罚掉）。

**第七轮修正（当前训练，4000 iter）**：

- 新增 `flat_orientation_l2`（weight −1.0）：返回 `sin²(倾角)`，**任何姿态**都有回正梯度
  （40° 时 −0.0082/步，10° 时 −0.0006/步）；
- `base_height` −20→−100（4 cm 塌陷 −0.0038/步）；
- 速度惩罚放宽：weight −0.2→−0.15、σ→0.25（保留步态瞬态余量，倒车 0.5 m/s 仍 −0.003/步）；
- 预算 3000→4000 iter（MicroDuck 的 swizzle 步态本身用了约 5 万 iter，预算不足是已知风险）。

**第八轮发现（姿态稳定版 model_2000）**：机体 vy 已按指令（±0.05–0.11），站直 100%，
`lateral_net` 两个方向都转正（+0.374 / −0.117），但轨迹来源仍是**轮子斜滚**：机体
vx≈∓0.15、ωz 0.2–0.6；奖励分解 total 为负（横移 +0.0014，yaw 惩罚 −0.0020、前向 −0.0009），
训练 mean reward 停在 −7~−8.7、std 0.6。**可行性探针**：用状态化教师（不参与训练）跑 12 s
只得到 +4.3 cm 横移、零摔倒——抬腿侧移物理上存在但手调效率极低（3.6 mm/s）。

**第八轮修正（当前训练）**：新增 `wheel_vel` 惩罚（`joint_vel_l2` 作用于 l/r_ankle_joint，
weight −0.02）：斜滚所需的 ~4.8 rad/s 罚 0.009/步，超过横移收益上限 0.0064/步；平衡尺度
（<1 rad/s）只罚约 0.0001/步。探索收敛：`init_std 0.8→0.6`、`entropy_coef 5e-3→2e-3`
（上一轮 std 一直停在 0.6，策略无法收敛）。

**第九轮发现（轮子惩罚版 model_1000）**：轮子确实被压住（`wheel_vel`≈0），但策略转而
**边转边蹲**：yaw 惩罚 −0.0026、高度惩罚 −0.0021，合计 −0.0047/步，远超横移收益
（+0.0002）；训练 mean reward −19→−9.9。问题在于**惩罚在惩罚探索本身**：抬腿必然伴随
重心移动、下蹲和短暂偏航，而一致性因子已经负责"不让漂移赚钱"。

**第九轮修正（当前训练）**：前向/偏航惩罚 −0.15→−0.05、`base_height` −100→−20（降到
横移收益以下的量级），只保留 `wheel_vel` −0.02 与 `flat_orientation` −1.0 两条硬约束
（轮子驱动亏损、死姿态有回正梯度）。

**第十轮发现（软惩罚版 model_1000）**：轮子、自旋都被压住，姿态稳（倾角 2–4°），但姿态
是蹲着的站死（vy≈0、高 0.17–0.18、height 无横移）；训练 mean reward −5.3→−3.5，std 0.30
继续下降——**收敛到"站着"**。根因：`upright` 0.08 让站立成为唯一正收益（0.0016/步），
而任何抬腿探索都要先付下蹲/偏航/轮子的代价。

**第十轮修正（当前训练，纯目标 + 长预算）**：`upright` 0.08→**0.02**（站死 0.0004/步，
正确横移 0.0064/步，**16 倍**）；预算 4000→**12000 iter**（MicroDuck swizzle 约 5 万 iter，
此前 1–4 千远低于发现步态所需）；`init_std 0.6→0.8`、`entropy_coef 2e-3→3e-3` 保持探索。
其余奖励项不再改动：横移 200、前向/偏航软惩罚 −0.05、`wheel_vel` −0.02、`flat_orientation`
−1.0、`base_height` −20。这是目前最接近"只给目标"的配置：站着几乎不赚钱，唯一的大收益
来源是"直立状态下的横向位移"。

**第十一轮发现（长预算版 model_2000）**：策略从站立在 2 秒内塌到 **z≈0.097 贴地振动**并
一直保持；训练 mean reward 卡在 −7.1、std 0.30 不再下降。坐地每步亏 0.0058（高度惩罚），
但比"学会站起来"便宜——因为**摔倒不终止**，低姿态可以无限期耗着。

**第十一轮修正（当前训练）**：恢复 `root_height_below_minimum` 终止（最低 0.12 m：低于
任何工作蹲姿、高于坐地 0.099），`bad_orientation` 仍关闭（避免误伤正常侧步倾斜）。
终止会截断未来收益，从而排除"躺平耗时间"的解；同时回合被重置回直立起始，给了策略反复
练习站姿的机会。预算保持 12000 iter。

**第十二轮发现（低姿态终止版 model_1000）**：终止生效但策略**每回合约 12 步（0.25 s）就摔**
（100 步 ×32 env 出现 224 次终止），训练 mean reward 0.03、std 0.16、1000 iter 无改善——
从随机初始化直接学"站稳+横移"太难。

**热启动（当前训练）**：站姿任务与侧移任务契约完全一致（obs 59 / action 14），可用站姿
checkpoint 初始化。但直接喂会爆：站姿/行走任务里 **twist 指令恒为 0**，obs 归一化器在
46–48 维的 std 为 0，归一化后 0.08 变成 ~8e4。修正：把 checkpoint 的
`obs_normalizer._std[47]`（twist vy）设为 0.1 后保存到
`logs/rsl_rl_ppo/CyberDuckSideStepFlat/warmstart_stand/model_1499.pt`，用
`algo.load_run=<该文件>` 续训（`algo.resume` 是已移除的旧键；`load_run` 支持直接路径，
注意 Hydra 不接受含 `~` 的绝对路径，用相对路径）。热启动后策略在侧移环境里 500 步零摔倒、
倾角 0.6–1.2°、站高 0.219、零自旋——站稳这个前提由站姿策略继承，PPO 只在此基础上探索
横向位移。

## 10.1 相位 + 课程方案（2026-12-13 晚，用户指定路线）

**物理可行性探针（开环、脚本相位）**：

- 静态"抬一条腿并保持"：保持时间 0.3–2.4 s（最佳配置离地 3.7 cm、倾角 38°），其余配置
  0.3–0.9 s 即倒，倾角 38–86°——**开环撑不过 2.5 秒**。
- 状态化相位步态（优化参数）扫 step 0–5 cm × 抬腿 0.10–0.25/0.20–0.40 rad：全部
  0.6–1.5 s 内摔倒（此前"0 摔"是尚未加低姿态终止时的假象）。

结论：脚底是四个滚轮，支撑多边形小，**相位必须配 RL 闭环平衡**；起始抬腿/步幅要小，
课程从小振幅开始逐步放大。

**课程设计（当前 S1 训练中）**：

| 阶段 | 目标 | 关键参数 |
|---|---|---|
| S0 | 站稳（已完成） | 站姿策略 `model_1499`，热启动（obs 归一化 twist-vy=0.1、body_pose sin/cos=1.0） |
| **S1（当前）** | 站直 + 按时钟交替抬腿 | 时钟 1.0 Hz 写入 body_pose 末两槽（维度不变 59/62）；`CyberDuckPhaseSwingLift` 奖励摆动相离地 40–300 ms；横移奖励 0；1500 iter |
| S2 | 加入横向落点 | 步幅目标 1 cm、横移奖励 20–50、时钟 1.0 Hz |
| S3 | 放大步幅/速度 | 步幅 2–3 cm、横移奖励 100、指令 ±0.04 |
| S4 | 完整侧移 | 指令 ±0.08、横移奖励 200 |

相位奖励实现：`CyberDuckPhaseSwingLift` 绑定四个 roller 接触传感器，`sin(phase) > 0.2` 时
要求右脚离地、`< -0.2` 时要求左脚离地，离地时长限制在 40–300 ms（脚一直悬空不给分），
站立相不给分（否则站死又成为最优）。S1 只学"站着把脚按节拍抬起来"。

**S1 结果与修正（2026-12-13 18:46 → 19:00）**：热启动还继承了站姿策略的动作 std
（0.06–0.08，几乎零探索），重置 `distribution.std_param=0.5` 后 500 iter 内学会抬腿：
`lift=0.83`（摆动相正确脚离地）、左右脚离地 54%/63%、站直 99%、倾角 5°、几乎不摔。
但细化诊断发现 **24% 时间双脚同时离地（蹦跳）、仅 6% 双脚着地、自旋 66%**——相位项只奖励
摆动脚离地，没要求支撑脚着地。修正：`CyberDuckPhaseSwingLift` 增加 `stance_penalty`
（摆动相内支撑脚离地则扣分，weight 0.5），偏航惩罚 −0.05→−0.15，从 model_2000 继续 S1。

**S1.1 结果（support-penalty 版 model_2500）**：`lift=0.92`、双脚同时离地 24%→**9%**、
单脚交替离地 48%/39%、站直 100%、零摔倒、500 步整回合。但**持续偏航**：10 s 平均漂 84°
（最大 156°），|ωz| 均值 1.92 rad/s——抬腿奖励在驱动它边迈边转。

**S1.2 修正（当前训练）**：`CyberDuckPhaseSwingLift` 增加 `yaw_rate_limit=0.5`：摆动相
离地奖励乘以 `exp(-(ωz/0.5)²)`，**航向不稳时抬腿不计分**；支撑相惩罚不受影响。从
model_2500 继续，先让"抬腿必须保持朝向稳定"成立，再进入 S2 的横向落点。

**S1.2 结果（航向门控版 model_3500）**：`lift=0.91`、spin 0.24（↓ 从 0.50）、站直 100%、
零摔倒、500 步整回合；但实测 10 s 航向仍漂平均 71°（最大 168°），|ωz| 均值 1.53——门控
压掉了高速自旋，**慢速残余偏航仍未被约束**（瞬时角速度低于核的饱和区，代价很小）。

**S1.3 修正（当前训练）**：新增 `CyberDuckHeadingDrift`（提示 = |wrap(yaw − 回合起始 yaw)|，
weight −0.2，站立时为 0，随漂移线性增长），从 model_3500 继续，把"迈腿但不转头"变成硬要求。

**S1 收敛情况（model_4000）**：`lift=0.92`、spin 0.24、站直 100%、零摔倒；但 10 s 航向
仍漂 80°（航向漂移惩罚在此奖励规模下压不动）——S2 的横移奖励用**机体系位移**，不依赖
世界朝向，故先进入 S2，航向留到 S3 再用更大的权重/门控收紧。

**S2（当前训练，2026-12-13 19:38）**：课程进入"抬腿 + 横向落点"：

- 指令速度降到 **±0.02 m/s**（S3 再放大）；
- `lateral_progress` 权重 0→**500**、`max_step` 0.02→**0.005**（每步最多记 0.25 m/s，
  0.02 m/s 横移约 0.004/步，与抬腿收益 0.04/步同量级）；
- 相位抬腿（0.92）、支撑相约束、航向门控、轮子/倾斜约束全部保留；
- 从 S1 的 model_4000 续训。验收：抬手动作保持 ≥0.8，同时出现与指令同号的机体系横移
  （目标 0.02 m/s 量级）。

**S2 结果（model_6000，达标）**：`cmd ±0.02` 下横向速度 **+0.048 / −0.038 m/s**（双向、
符号正确，约 2 倍指令），`lift` 0.88–0.92，站直 100%，倾角 4–6°，最多 1 次摔倒/500 步；
自旋 0.24–0.26 仍待 S3 收紧。**"站着抬腿 + 双向侧移"在同一策略中同时成立**。

**S3（当前训练，2026-12-13 20:15）**：指令 ±0.02 → **±0.04**，横移权重 500 → **800**
（0.04 m/s 横移约 0.013/步，抬腿 0.04/步），`max_step` 仍 0.005（0.25 m/s 截断）；其余
（相位抬腿、支撑相约束、航向门控、航向漂移惩罚、轮子/倾斜约束）不变；从 model_6000 续训。

**视频反馈与修正（2026-12-13 21:00）**：用户看回放后指出四点——幅度过大、脖子/头乱动、
"一直在转圈没有真正侧移"、两腿都向外而不是一内一外、左腿抖动。逐条归因：

1. 幅度：相位项只认离地时长（40–300 ms），抬 2 cm 和 10 cm 同分；横移项按根位移给分，
   也奖励大幅摆动。
2. 头部：14 维动作含脖子+3 头关节，策略自然会用。
3. 转圈：实测航向 10 s 漂 71–84°，"轻微转身+侧倾滑动"就能拿到根位移分；航向门控 0.5、
   漂移惩罚 −0.2 太软。
4. 两腿外张：相位项只检查"摆动脚离地"，**从不检查落点**，所以晃腿也能满足奖励。
5. 抖动：`min_air_time=0.04 s` 窗口太短、硬切换，接触附近奖励闪烁。

**修正（当前训练，10 维动作 + 落点奖励）**：

- **动作 14 → 10**（每腿 4 关节 + 2 轮速），观测保持 59/62：新增 `CyberDuckPaddedAction`
  把 10 维动作补 4 个零回填原 14 维 `last_action` 槽位。
- 新增任务侧动作项 `CyberDuckLegPositionAction`：未被策略寻址的脖子/头关节每步写回默认
  姿态（否则控制缓冲为 0，伺服把头拉直，重心前移直接摔倒；实测 200 步零动作会摔 156 次）。
- 新增 `CyberDuckPhaseFootPlacement`：摆动脚在指令方向的机体系侧向位移 / `step_target`
  截断，航向角速度门控；直接约束"一内一外"的落点，并限制步幅。
- 航向漂移惩罚 −0.2→**−0.5**、相位门控 0.5→**0.3**、抬腿窗口 0.04–0.30→**0.06–0.25 s**。
- 从 S3 的 model_7000 做"手术"续训：最终层与 σ 取旧 14 维的第 [0–3, 8–13] 行（去头部），
  Adam 动量同步切片，σ 重置 0.4。

**"摇摆局部最优"诊断与修正（2026-12-13 21:13）**：用户质疑"侧移速度太低导致左右摇摆
也能拿奖励"。奖励分解证实（cmd +0.04/步）：`phase_swing +0.0065`、`lateral_progress
+0.0061`、`phase_placement` 仅 `+0.0009`、`heading_drift −0.0049`。根因不是指令速度，
而是两个奖励形状：

1. 横移项按**每步位移**给分，左右摇摆只要每步有几毫米净漂移就持续得分；指令大小只进
   观测、不进奖励。
2. 落点项在**摆动过程中**连续给分，脚甩出去再收回来也能拿满。

修正：横移改为 **EMA 滤波后的侧向速度**（τ=0.6 s，摆动在低通内自相抵消，只有持续平移
积累）；落点改为**落地时结算**（离地 ≥60 ms 后触地，按落点相对抬起点的侧向位移计分，
甩出去收回不得分）；权重重配：抬腿 2.0→**0.5**（已学会）、落点 1.0→**3.0**、横移 800。
从 10 维 warm start 重新训练（21-13-16 运行）。

**落地奖励的"扑倒换分"问题（2026-12-13 21:47）**：落地即结算的落点奖励在 3.0/1.5 权重下
被利用——策略"扑出去落地拿分、随后摔倒"，回合缩到 13–20 步、摔倒上千次。结论：落地事件
与摔倒不可分时，落点奖励会奖励扑倒。当前处理：**落点项权重置 0**（代码保留），只保留
"滤波横移（500）+ 相位抬腿（1.0）"；同时放弃继承 S3 手术策略（负向本就不稳），改为从
站姿策略切 10 维（站姿 500 步零摔、零抬腿）从头重建。10 维站姿 warm start：
`warmstart_leg10_stand/model_1499.pt`（最终层/σ/Adam 切片，σ=0.5，观测归一化 vy=0.1、
时钟 sin/cos=1.0）。

**"摔倒也能拿抬腿分"（2026-12-13 21:58）**：从站姿起点重训 500 iter 后出现右脚离地
100%、回合仅 10 步——机器人倾倒是"脚离地"的天然来源，而抬腿奖励没有直立门控，air-time
窗口在摔倒过程中照样给分。修正：`CyberDuckPhaseSwingLift` 增加直立门控
（高 >0.15 m、倾角 <0.5 rad，与横移项一致），摔倒不再产生抬腿奖励；从 10 维站姿起点重训。

**摔倒惩罚（2026-12-13 22:09）**：直立门控后"抬腿→倾倒→重置"仍能拿到摔倒前 ~0.1 s 的
抬腿分，而摔倒只损失后续奖励。新增 `fall_penalty`（`is_terminated`，weight −20，
−20×dt = **−0.4/次摔倒**）：摔倒刷分（每回合约 +0.14）变成净亏损，同时 500 步回合的
正常收益（~0.2+）仍高于摔倒。从 10 维站姿起点重训（22-09-29 运行）。

**探索宽度的两难（2026-12-13 22:30）**：奖励分解显示摔倒惩罚版 model_2000 平均回合
15 步、总回报 −0.5——不是"选择摔倒刷分"，而是 **σ=0.5 的噪声（≈0.25 rad 关节抖动）
把机器人从站姿起点直接推翻**，策略体验不到"站着"的价值。σ 降到 0.2 后回合恢复到 500 步、
零摔，但 **lift=0**（低噪声下不探索抬腿，退回站死）。最终选择：**用已掌握抬腿的 S3 手术
策略作起点 + σ=0.2**（`warmstart_leg10/model_7000.pt`），既保留抬腿技能又避免噪声推翻。

**抬腿姿态修正 + 步幅目标重训（2026-12-14 00:04）**：用户确认参考视频的"提膝"姿态正确，
并要求把**抬腿高度与落点作为目标量约束、随指令速度缩放**，且**不继承旧侧移模型、重新训练**。

- 参考姿态（运动学验证）：`hip_pitch 1.70 / calf −1.75` → 踝关节垂直抬高 2.3–2.8 cm、
  前后位置几乎不变（旧参数 `pitch≈0.05` 会把腿前伸 9 cm，看起来像"前踢"）。
- 新增 `CyberDuckPhaseStride`：摆动相离地高度目标 `0.012 + 0.5·|vy|`（0.04→3.2 cm，
  0.08→5.2 cm），落地时侧向步幅目标 `0.5·|vy|`（0.04→2 cm，0.08→4 cm），都用高斯核
  （太小/太大都扣分）；保留提膝门控（髋俯仰目标 > HOME+0.15）、直立门控、航向门控。
- `phase_swing`/`phase_placement` 权重置 0（代码保留），指令范围 ±0.08（覆盖不同速度），
  滤波横移 250、抬腿/摔倒/航向约束保留。
- 从**站立策略**（10 维切片，σ=0.3）重新训练，不使用此前学出的侧移模型。

**改为结果导向（2026-12-14 00:06，用户质疑后修正）**：按速度缩放"目标抬腿高度/步幅"本质
仍是人工指定步态，且高速时强制 5.2 cm 抬腿反而增加摔倒风险。修正：

- `CyberDuckFilteredLateralProgress` 增加 `scale_by_command`：奖励
  `clamp(dir·v_filtered / |vy_cmd|, 0, 1)`——**达到指令侧向速度即满分，超出不加分**；
  抬腿高度和步幅完全交给策略自己学，摔倒惩罚让它自己权衡安全步幅；
- `phase_stride` 权重置 0（目标量停用），恢复 `phase_swing`（离地 60–250 ms + 提膝门控，
  **不指定高度**）；
- 指令 ±0.08（覆盖不同速度），仍从站立策略重新训练。

## 11. 跌倒自启 StandUp（CyberDuckStandUpFlat，2026-12-14）

**契约**（官方 14 维动作）：
- action 14 = 12 个关节位置（含颈部/头）+ 2 个轮速；obs 59 / critic 62（与 stand 任务
  完全一致，直接继承 `cyberduck_stand_flat/base`）；
- 指令 `twist` 全 0，`head_pose`/`body_pose` 全 0。

**跌倒重置**：任务侧 `CyberDuckFallenReset` 事件（reset 模式，在 `reset_scene_to_default`
之后执行）随机采样根姿态 roll/pitch/yaw ∈ [−π, π]、高度 0.05–0.09 m、根速度小量随机，
腿部关节在 HOME 基础上加 ±0.30 rad 偏移。回合 10 s；`root_height` 与 `bad_orientation`
终止关闭（摔倒本身就是起始状态），仅超时终止。

**奖励**：
- `upright` 1.0 / std 0.8（宽核，覆盖从倒到站的角度范围）
- `base_height` −50（目标 0.2196）
- `standing` +15（`CyberDuckStandingBonus`：高 >0.20 m 且倾角 <0.25 rad 时每步 +0.3）
- `posture` 0.3（收敛到 HOME 姿态）、`action_rate` −0.02、`joint_vel` −0.0005
- 线性/角速度跟踪、alive、push 均关闭

**训练**：从官方站姿策略 `CyberDuckStandFlat/model_1499` 热启动（14 维，无需切片），
PPO 4000 iter（从 1499 到 5499），512 env，σ=0.5、entropy 5e-3，保存间隔 500。
监控脚本 `/tmp/cyberduck_eval/check_standup.py`：每个保存点确定性评估 16 env × 500 步，
报告起身成功率、站直占比、平均起身时间、末段高度/倾角。

### 11.1 第一轮训练复盘与 v2 修正（2026-12-14 晚）

第一轮 4000 iter（19:34–20:45，run `2026-12-14_19-34-55_mujoco`）最终保存点
`model_5498` 的确定性评估：`success=0.25`（只在个别 env 瞬时通过站高/倾角门限，
多为重置弹射经过）、`stand=0.00`、末段高度 0.141 m、倾角 22°。多数 env 收敛到
一个稳定的"直立蹲姿"（基座高度 ~0.14–0.15 m、倾角 5–13°、腿部关节折到限位、
头部扭到极限），`upright`≈0.92，`base_height`≈−0.34，`standing`=0。奖励拆解见下：

| term | 收敛姿态每步值（未乘 dt） |
|---|---|
| upright | 0.92 |
| base_height (−50) | −0.34 |
| standing (+15) | 0 |
| posture | 0（关节远离 HOME，exp 核已饱和为 0） |

三个根因：

1. **跌倒重置穿地**：旧 `height_range 0.05–0.09` 对任意 roll/pitch 姿态不够高。
   FK 实测最低碰撞 geom 在地面下 −0.05～−0.16 m；MuJoCo 解穿地冲量把机器人
   以 6.4 m/s / 根高 0.2–1.9 m 弹飞（零动作也出现 h=1.98 m）。训练/评估都被污染。
2. **σ 爆炸**：`entropy_coef 5e-3` 把 action std 从 0.06 推到 1.32 rad（joint 目标
   噪声 0.66 rad），关节被推到限位，确定性均值停在扭曲姿态。
3. **蹲姿局部最优**：`standing` 是 0.20 m 处的硬门限，`base_height` 二次项在
   0.145 m 的梯度很弱；从倒姿先学会"坐直"后无连续梯度继续伸腿。

v2 配置（`conf/ppo/task/cyberduck_standup_flat/base.yaml`）：

- `CyberDuckFallenReset` 改为用后端 MuJoCo 模型做 FK：按采样姿态/关节位算出
  最低 geom 到地面的有符号距离，把 root z 精确抬到 `ground_clearance=0.003`；
  无 FK 后端回退旧的 `height_range [0.20,0.26]`。参数支持
  `tilt_max` / `joint_offset` 动态更新，供 `event_curriculum` 使用。
- **跌倒难度课程** `fall_difficulty`（`event_curriculum` → `fallen_reset`）：
  step 0 `tilt_max=0.50, joint_offset=0.15`（小倾斜）→ step 6000
  `tilt_max=1.20, joint_offset=0.22`（侧倒）→ step 18000 `tilt_max=π,
  joint_offset=0.30`（任意翻滚倒姿）；24 control steps/iter，约 250 / 750 iter 切换。
- 奖励：新增 `rise`（`CyberDuckHeightProgress`，weight 3.0，高度进度
  `clamp((z−0.10)/(0.2196−0.10),0,1)` × 直立门控 `exp(−tilt²/0.5²)`），
  `base_height` −50→−100，`posture` 0.3→1.0；`standing` +15 / `upright` 1.0 /
  `action_rate` −0.02 / `joint_vel` −0.0005 不变。
- 训练：`warmstart_stand_s03/model_1499.pt`（stand policy 拷贝，`std_param` 重置为
  0.3、Adam 对应矩清零），`entropy_coef 1e-3`，`max_iterations 6000`，512 env，
  保存间隔 500。评估脚本把 `common_step_counter` 置为最终课程阶段（全翻转倒姿）
  后再重置，保证监控数字代表完整难度。

## 12. 侧移部署包（deploy/cyberduck_side_step_v1，2026-12-15）

来源：`CyberDuckSideStepFlat` run `2026-12-14_08-18-29_mujoco` 最终 `model_28500.pt`。
目录 `deploy/cyberduck_side_step_v1/` 及压缩包 `deploy/cyberduck_side_step_v1.zip`：

- `policy.onnx` + `policy.onnx.data`：`[1,59] → [1,10]`，观测归一化烘进图；
  与 checkpoint 手动 MLP 复算最大误差 5.96e-7。
- `contract.json`：观测/动作切片、关节顺序、HOME 默认位、限位、时钟、安全建议。
- `cyberduck_side_step_policy.py`：参考部署封装（numpy + onnxruntime），含
  `build_observation / decode_action / step` 与 `__main__` 自测。
- `README.md`：契约表、上机检查、标定三件套、已知效果与限制。

关键契约（与官方 14 维动作不同，侧移为 **10 维**）：
- 动作 = 左腿 4 关节位置 + 右腿 4 关节位置 + 2 轮速；`q_target = HOME + 0.5·a`，
  `ω_target = 20·a`；头颈 4 关节必须每拍保持 HOME 默认位（不在动作里），mouth=0；
- 观测 59 维：`angvel(3)+gravity(3)+joint_pos(12)+joint_vel(14)+last_action(14 补零)+
  twist(3)+head_pose(4)+body_pose(6)`；`last_action` 补零布局 `[l4, 头零4, r4, 两轮]`；
  `body_pose` 末两槽为 1 Hz 步态时钟 `[sin, cos]`；`joint_vel(14)` 使用实体关节顺序
  (`l 腿4, l_ankle, 头4, r 腿4, r_ankle`)；
- 实测效果：`vy_cmd` ±0.02/±0.04/±0.08 → 机体系速度正向 +0.085/+0.084/+0.118、
  反向 −0.141/−0.143/−0.165 m/s，方向正确但幅值不随指令线性；偶发摔倒（约 1/16 回合）。

### 11.2 夜间迭代（2026-12-15 00:00–08:00）与四轮 HOME 姿态

用户反馈 v2 最终模型“四个轮子没有都接触地面、姿态和 drive 差太多”。诊断确认
v2 `model_7498`：四轮接触比例 `wheels=0.40`、HOME 关节误差 `qe=0.542 rad`
（两轮翘立 + 关节顶限位 + 头颈偏转）。

新增/调整的奖励与工具：
- `CyberDuckFallenReset`：FK 逐 env 计算最低 geom 到地面距离，root z 精确抬到
  `ground_clearance=0.003 m`（消除旧版 0.05–0.09 m 固定高度穿地弹飞）；
  参数 `tilt_max/joint_offset` 支持 `event_curriculum` 实时课程。
- `CyberDuckStandingBonus`：`contact_sensors`（四个 roller 接触传感器）按接触比例
  乘分（四轮满分、两轮部分分），并支持 `posture_std` 稠密 HOME 姿态门控
  `exp(-mean_sq(q-HOME)/posture_std²)`。
- `CyberDuckFourWheelContact`：直立门控 × 接触比例 × 可选 HOME 姿态门控。
- `CyberDuckJointDeviationL2`：12 个非轮关节对 HOME 的均方差（posture 的 exp 核
  在歪姿时饱和为 0，无梯度）。
- 评估脚本新增 `wheels`（后 50 步平均四轮接触比例）与 `qe`（12 关节 RMS 误差）。

**关键教训（评估口径）**：旧 `check_standup.py` 的 `env.reset()` 未固定 seed，
16 env 的随机倒姿每次评估都不同，导致跨 checkpoint 的 `stand/wheels/qe` 噪声
很大（曾误判 v4/v5 好转）。已改为 `env.reset(seed=20261215)` + 64 env 固定评估。

固定 seed 64 env × 500 步真实结果（全翻转倒姿）：

| 模型 | success | stand | h | tilt | wheels | qe |
|---|---|---|---|---|---|---|
| v2 `model_7498` (21-13-33) | 1.00 | 0.80 | 0.200 | 17° | 0.40 | 0.542 |
| v3 `model_10497` (23-18-23) | 1.00 | 0.84 | 0.207 | 16° | 0.61 | 0.306 |
| v4 `model_7498` (00-11-37) | 0.03 | 0.02 | 0.108 | 87° | 0.32 | 0.101 |
| v5 `model_7498` (01-54-46) | 0.05 | 0.03 | 0.150 | 78° | 0.46 | 0.139 |
| v6 `model_3500` (03-38-03) | 0.02 | 0.01 | 0.127 | 83° | 0.21 | 0.106 |
| v7 `model_6998` (05-21-04) | — | — | — | — | — | — |
| v8 `model_7999` (06-53-01) | 0.03 | 0.00 | 0.140 | 81° | 0.45 | 0.102 |
| **v9 `model_11496` (07-20-19)** | **1.00** | **0.87** | **0.208** | **13°** | **0.64** | **0.156** |

v9（从 v3 `model_10497` 热启动，warmstart_v3_s03 σ=0.3，奖�� = 接触比例 standing
15 + `four_wheel_contact` 5 + `joint_deviation_l2` −20 + `posture_std` 0.12 +
rise 3 + base_height −100，全翻转难度 1000 iter）目前最好：64 env 中 54 个末段
高度 >0.20 m 且倾角 <14°，10/64 达到四轮全接触 + 直立 + qe<0.1，37/64 为三轮
接触；仍未达到“任意倒姿 → drive 同款四轮 HOME 站姿”（wheels 0.64 vs 目标 1.0、
qe 0.156 vs 0.03）。视频：`logs/reference/cyberduck_standup_v9_final_single.mp4`。
下一步方向：在 v9 基础上继续训练（当前配置 `base.yaml` 已指向 v9 起点；把
`posture_std` 收至 0.10、接触奖励权重加大，并用固定 seed 评估），或分阶段先固化
四轮 3→4 接触再扩大倒姿难度。

### 11.3 最终落地方案（2026-12-16 凌晨）：恢复策略 + 站姿策略门控混合

夜间在 v21–v25 上解决四个问题后，最终采用**两策略 + 倾角门控**并导出为单个 ONNX：

1. **评估口径修正（重要）**：`check_standup.py` 首个 `env.reset()` 走 `init_state` 路径不受 `seed=` 控制，导致不同进程评估同模型结果漂移；改为先 `env.reset()` 预热再 `env.rng.manual_seed(seed)` 二次 reset，结果可逐位复现。另修正 `qe`（原先在 500 步自动 reset 后采样，恒为 reset 关节偏移 RMS≈0.171）改为采样最后 50 步，`drift` 改为最后 50 步相对 reset 位置。
2. **`head_roll` 歪头根因与修复**：原 v2 系策略用 `head_roll` 顶 +0.205 限位作配重；且原始动作输出漂到 +3.085 进入 MuJoCo ctrlrange 饱和死区（惩罚无梯度）。修复：动作项 `CyberDuckLegPositionAction` 每拍把 `head_roll_joint` 目标写回 HOME 0（仍保留官方 14 维动作接口，`last_action` 回填原始 a[7]）。
3. **低学习率精调**：冻结式验证发现 rsl_rl adaptive LR 用 config 的 `algo.algorithm.learning_rate`（默认 3e-4）而非 checkpoint 保存的 1e-5；高 lr 两步即打翻 v2 平衡。改为显式 `learning_rate: 3.0e-5`、σ=0.08 后，v21 温和加入轮速/速度/漂移惩罚即把 v2 的 `ws=16.2→1.7`、`drift=2.2→0.5`，同时维持 `stand≈0.92, tilt≈6°`。v22 加入四轮接触比例²门控、`four_wheel_contact`、`joint_deviation_l2` 与轮速 ±10 限幅，`wheels` 升到 0.73；v23–v25 加强姿态与 `position_drift`（std 0.5、weight −20、梯度不再在远距离饱和），单策略最终 v25 `model_17998`：`success=1.00 stand=0.93 h=0.225 tilt=7° wheels=0.73 qe=0.196 ws=0.2 vxy=0.01 drift=0.22`（仍停在“三轮 + 右腿外张”局部最优，右 hip_yaw/roll 动作饱和无法靠奖励纠正）。
4. **门控混合解决四轮 HOME 姿态**：恢复策略起身 + 倾角门控切到站姿策略 `warmstart_stand_s03/model_1499.pt`（四轮 HOME、qe 0.028）。门控：`tilt = acos(clamp(-g_z/||g||,-1,1))`（来自 obs[3:6]），`tilt<0.25 rad 连续 20 帧` 切入站姿，`tilt>0.50 rad` 切回恢复。固定 4 个 reset seed × 64 env（256 个随机全翻转倒姿）：
   - `success=1.00`，末段 `h=0.219 m`、`tilt≈0.4°`、四轮接触 `0.99`（per-seed .982–.997）、`qe≈0.025 rad`（1 个 seed .079）、轮速 `0.86 rad/s`、水平速度 `0.03 m/s`、`drift mean≈0.31 m`（0.29–0.33）、`p95≈0.58 m`（0.51–0.64）、0 摔；
   - 残差：起身翻正过程平均平移 ~0.3 m；站起后不再移动（水平速度 ~0.03 m/s、轮速 <1 rad/s）。

**部署包**：`deploy/cyberduck_standup_v1/`（zip 同名）：单 ONNX（两 MLP + 门控；输入 `obs[1,59], mode, streak`，输出 `actions[1,14], next_mode, next_streak`）、`contract.json`、`cyberduck_standup_policy.py`（维护 mode/streak、59 维观测拼装、14 维动作解码、head_roll 目标保持 HOME、轮速 ±10 rad/s 限幅）、`README.md`。闭环 ONNX 验证：`wheels=0.996, qe=0.025, tilt=0.53°, ws=0.78, drift≈0.30 m`。视频：`logs/reference/cyberduck_standup_hybrid_{prone,supine,sideL,sideR}.mp4`（前倒/仰倒/左/右侧倒，末帧四轮 HOME、头水平）。

### 11.4 最终定稿（2026-12-16 06:10）：v26 恢复策略 + 站姿门控

v26 在 v25 基础上增强 `position_drift`（std 0.5、weight −20）、`planar_speed`（−3）、`wheel_vel`（−0.02），低 lr 3e-5 / σ=0.08 续训 2000 iter；最终恢复策略取 `2026-12-16_05-34-06_mujoco/model_18000.pt`（单策略：`success=1.00, stand=0.92, h=0.225, tilt=7°, wheels=0.73, qe=0.192, ws=0.2, drift=0.21 m`）。

混合门控（tilt<0.25 rad 连续 20 帧→站姿 `model_1499`，tilt>0.50 切回）在 4 个 reset seed × 64 env = 256 个随机全翻转倒姿上的结果：
- `success=1.00`，`h=0.219 m`，`tilt≈0.45°`，四轮接触 `0.996–0.997`，`qe=0.025 rad`（4 个 seed 一致），轮速 `ws≈0.81 rad/s`，水平速度 `≈0.026 m/s`，`drift mean≈0.29 m`（0.26–0.31）/ `p95≈0.52 m`（0.47–0.60），0 摔。
- 部署包 `deploy/cyberduck_standup_v1/`（zip `cyberduck_standup_v1.zip`）已更新为 v26 恢复策略：闭环 ONNX 验证 `h=0.219, tilt=0.53°, wheels=0.996, qe=0.025, ws=0.80, drift=0.28 m, p95=0.55`；4 个姿态视频 `logs/reference/cyberduck_standup_hybrid_{prone,supine,sideL,sideR}.mp4` 已用 v26 重渲染。残差仍是起身翻正阶段平均 ~0.29 m 的水平位移（站起后不动）。

### 11.5–11.6 开发/训练文档与最终一键训练（2026-12-16）

详细开发与训练记录：
- StandUp：`docs/cyberduck/cyberduck_standup_training_zh.md`（任务定义、组件、奖励、v1–v26 演化、评估口径修正、混合教师与 BC+DAgger 蒸馏、warmstart 生成、一键命令与结果）；
- SideStep：`docs/cyberduck/cyberduck_side_step_training_zh.md`（10 维动作/时钟观测契约、奖励设计、v1–v6 失败复盘、训练接力链与最终模型、一键命令与限制）。

按反馈去掉打包/辅助训练脚本，StandUp 任务改为单策略一次性训练：
`base.yaml` 默认 `load_run=warmstart_single_hybrid/model_0.pt`（混合教师蒸馏得到的单 14 维 MLP）、`max_iterations=2000`、`num_envs=512`、`lr=3e-5`、`init_std=0.08`、最终奖励/head_roll 锁 HOME/轮速 ±10 限幅/全翻转 reset 全部放进同一配置。
一键运行（无需续训/改配置/打包）：

```bash
UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab" \
  uv run train --algo ppo --task cyberduck_standup_flat --sim mujoco
```

单策略 warmstart 4 seed 评估 `success=1.00, wheels≈0.96–0.98, qe≈0.035–0.075, drift≈0.26–0.29 m, falls=0`。SideStep 当前默认 `max_iterations=27000`，单命令 `uv run train --algo ppo --task cyberduck_side_step_flat --sim mujoco`。

### 11.6 前滚任务（CyberDuckRollFlat）状态（2026-12-18 纠偏）

旧 `deploy/cyberduck_roll_v1` 与 `logs/reference/cyberduck_roll_final.mp4` 对应的是“点头/蹭地 + 门控站姿”策略：真实躯干仅到 ~135°，从未越过 180° 倒立或完成一圈前滚；旧 `roll360=1.00` 来自累加器棘轮缺陷，已标记撤回，**不要用于部署或作为效果基准**。
当前任务已改为严格矢状对齐的连续前滚指标（固定出生侧向轴投影角、离开矢状面即重置进度、`check_roll.py` 独立评估 `min_align/final_align`）。2026-12-18 已交付 **v6** 平滑版头顶支点连续前滚 `deploy/cyberduck_roll_v6/`（单 59→14 ONNX，120 步时间索引动作表，120 步后零动作保持 HOME）。闭环 4 seed/32 env 验证：头顶接触窗口 7 步/禁止躯干 0/低高度 0、`theta=362°`、`min_align=0.90`、`min_up_z=-1.00`、support=0.92、`h=0.219m`、四轮 1.00、pe=0.0002；相对 v5 最大单步动作跳变 8.84→2.88、起始跳变 6.0→1.56、动作二阶差分 RMS 0.720→0.266。视频 `videos/roll/cyberduck_roll_v6.mp4`，详见 `docs/cyberduck/cyberduck_roll_training_zh.md §23`。v4（前扑趴地）已 REJECTED。

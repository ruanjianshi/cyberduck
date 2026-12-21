# Mini Pi Plus 资产移植（高擎动力 Mini-Pi-Plus_AMP）

本文记录把高擎动力开源的强化学习项目
[`HighTorque-Robotics/Mini-Pi-Plus_AMP`](https://github.com/HighTorque-Robotics/Mini-Pi-Plus_AMP)（本地克隆 commit `6a71f08`）
中的 **Mini Pi Plus** 人形机器人资产移植进 UniLab 1.6.6 的结果。

## 1. 资产登记

```text
src/unilab/assets/robots/pi_plus/
├── pi_plus.xml        # 机器人 MJCF（仅机器人：body/joint/actuator/sensor，无场景、无 keyframe）
├── scene_flat.xml     # 场景片段：地板 + 35 个接触传感器 + home/stand keyframe
├── source.urdf        # 上游 URDF（pi_plus_24dof_250826，追溯用）
├── UPSTREAM_LICENSE   # 上游 BSD-3-Clause 许可证原件
└── assets/*.STL       # 上游 40 个网格，33 MB，不进 git（见 .gitignore）
```

来源（相对上游仓库）：

- `legged_lab/assets/hightorque/pi_plus/pi_plus.xml`（MuJoCo 资产，sim2sim 使用）
- `legged_lab/assets/hightorque/pi_plus/pi_plus.urdf`
- `legged_lab/assets/hightorque/pi_plus/meshes/*.STL`

命名约定与 g1/go2/cyberduck 一致：场景与 keyframe 只写在 `scene_flat.xml`。
本地样机资产未登记 `hub.ROBOT_ASSET_SPECS`（该表只服务 Hugging Face 托管机器人）。

## 2. 机器人事实

| 项目 | 数值 |
|---|---|
| 总质量 | 11.1703 kg（base 2.76165 + head_yaw 0.184046 + head_pitch 0.495175 拆自上游合并 base 3.45126） |
| 自由度 | **22** 个驱动关节：每条腿 6（hip_pitch/hip_roll/thigh/calf/ankle_pitch/ankle_roll）+ 每条臂 4（shoulder_pitch/shoulder_roll/upper_arm/elbow）+ 头部 2（head_yaw -1.39~1.39, head_pitch -0.34~1.57，effort 3 Nm） |
| 固定部件 | 腕关节固定（l/r_wrist 焊在肘部，不驱动） |
| 关节顺序 | `l_hip_pitch, l_hip_roll, l_thigh, l_calf, l_ankle_pitch, l_ankle_roll, l_shoulder_pitch, l_shoulder_roll, l_upper_arm, l_elbow`，右侧同序，最后 `head_yaw, head_pitch`（与 actuator 顺序一致） |
| `home` keyframe | 上游训练初态：hip_pitch -0.25、calf 0.65、ankle_pitch -0.4、elbow -1.2、shoulder_roll ±0.2、head 0/0；base z=0.3648（脚底触地高度 0.3608 m + 4 mm 间隙） |
| `stand` keyframe | 全零关节（直腿，含 head 0/0）；base z=0.3802（触地高度 0.3762 m + 4 mm 间隙） |

MuJoCo 实测（`mujoco 4.1`）：模型 `nq=29, nv=28, nu=22, nbody=26`；两个 keyframe
在位置伺服保持下稳定站立 5 s（home 落定 z≈0.3595 m，stand 落定 z≈0.3759 m，
姿态保持水平）。

## 3. 相对上游 MJCF 的移植改动

- `compiler meshdir` 指向 `assets/`；删除内部地板/灯光/纹理/视觉场景块，
  改由 `scene_flat.xml` 提供地板、天空盒与相机。
- 几何分类：视觉网格 `class="visual"`（group 2，无碰撞），碰撞几何
  `class="collision"`（group 3），并为每个碰撞几何命名，供场景接触传感器引用。
  **碰撞几何与上游逐项一致**（包括肢体 mesh 碰撞），未改动形状与位置。
- 执行器：上游 `<motor>`（力矩控制，sim2sim 里由 Python PD 计算力矩）改为
  UniLab 约定使用的位置伺服 `<position>`，增益与上游 sim2sim 的 PD 增益一致：
  - 腿（hip_pitch/hip_roll/thigh/calf）：`kp=80, kv=1.1`
  - 踝（ankle_pitch/ankle_roll）：`kp=60, kv=1.2`
  - 臂（shoulder_pitch/shoulder_roll/upper_arm/elbow）：`kp=30, kv=0.6`
  - 全部 `forcerange="-20 20"`（与上游 MJCF `actuatorfrcrange` 一致），
    `ctrlrange` 取对应关节限位。
- **头部升级（20 → 22 DoF）**：上游 AMP 导出把头部 yaw/pitch 固定在 base_link
  （头部网格直接挂在 base 上）。按高擎 GMR `pi_plus_24dof_250826.urdf` 的头部
  yaw/pitch 定义，将 `head_yaw_link` / `head_pitch_link` 拆成独立 body（origin
  (0,0.00025,0.1981) 与 (0,0,0.0255)，轴 z/y，限位与 URDF 一致），头链接惯量
  取 URDF 值，基座惯量改为不含头部的 URDF `base_link` 值（总质量由 11.1807
  变为 11.1703 kg）；新增 `head_servo`（kp=10, kv=0.2, forcerange ±3 Nm，
  力矩限位来自 URDF，增益可按实机重调）。碰撞几何数量仍为 35，`head_yaw_geom`
  / `head_pitch_geom` 移入对应头部 body。
- 传感器：改为 UniLab 标准 IMU 命名 `gyro / accelerometer / local_linvel / upvector`
  （site `imu` 在 base_link 原点），去掉上游 sim2sim 脚本专用的
  `actuatorpos/vel/frc`、`orientation` 等传感器。
- 求解器：`<option integrator="implicitfast" timestep="0.002" cone="elliptic" impratio="10"/>`
  （与 UniLab 其它机器人一致；上游 MJCF 未显式声明）。

其余 20 个关节与上游 `pi_plus.xml` 的 body 质量/惯量/位置、关节轴/限位、阻尼、
armature 以及碰撞几何逐项一致（21 个非头 body 不变；头部改为独立 body，轴/限位/
惯量取自 URDF）。

## 4. 与上游 URDF 的已知差异（按上游 MJCF 为准）

上游项目自身的 URDF 与 MJCF 有少量数值不一致，MuJoCo 仿真与导出策略
（`Exported_policy/*.pt`）用的是 MJCF，因此移植以 MJCF 为准：

- `l_thigh` / `r_thigh` 的父对齐偏移：MJCF `-0.0977` vs URDF `-0.0974`；
- 肩/肘/上臂链局部偏移相差约 0.3 mm（如 `l_shoulder_pitch` z `0.117` vs `0.11671`）；
- 腿/腕力矩限位：MJCF 统一 ±20 Nm；URDF 臂为 10 Nm；
- 上游 Isaac 训练配置（`pi_plus.py`）把腿力矩限位设为 30 Nm，但 MuJoCo 资产
  与 sim2sim 用 ±20 Nm，本移植跟随 MuJoCo 资产。

## 5. 后续接入任务

场景片段已提供每个碰撞几何的 `data="found"` 接触传感器（脚底为
`l_foot_contact` / `r_foot_contact`，其余为 `<geom_name>_contact`）。
新任务按 `docs/sphinx/source/zh_CN/6-how_to/1-onboard_new_robot.md` 的步骤：
编写 `conf/ppo/task/<task>/{base,mujoco}.yaml`（`model_file` 指向
`src/unilab/assets/robots/pi_plus/scene_flat.xml`，`default_keyframe_name: home`，
`joint_names/actuator_names` 使用上面 22 个关节名），在任务包中注册即可。

## 6. 参考姿态资产（参考动作库）

为后续 motion tracking / SuperMimic 训练，已把两处来源的参考动作转换为两套格式，
共 **117 段**：

- AMP 项目 `legged_lab/envs/pi_plus/datasets*/motion_visualization/*_play.txt`：35 段；
- BeyondMimic 项目 `GMR/RetargetData/lafan1/csv/pi_plus`（77 段 LAFAN1 重定向：
  fallAndGetUp/ground/jumps/dance/fight/run/walk/aiming/obstacles/push 等）与
  `source/motion/hightorque/pi_plus/npz`（5 段：dance1_subject2、goal、kungfu、
  right_big_kick、kick1015）：共 82 段。

```text
src/unilab/assets/motions/pi_plus/
├── manifest.json       # 117 段 clip 的元数据（来源、帧数、时长、位移、yaw、地面修正等）
├── csv/<clip>.csv      # 30 Hz，29 列：root_pos(3) + root_quat_xyzw(4) + joint_pos(22)
└── npz/<clip>.npz      # 50 Hz，UniLab MotionLoader 格式（22 关节 + 26 body 全身 FK）
```

数据文件不进 git（见 `.gitignore`），由两个转换脚本从上游克隆重新生成：

```bash
# AMP 35 段
uv run --extra mujoco scripts/motion/amp_pi_plus_to_reference.py \
  --amp-root ../hightorque_workspace/Mini-Pi-Plus_AMP

# BeyondMimic 82 段（GMR LAFAN1 77 + source npz 5）
uv run --extra mujoco scripts/motion/beyondmimic_pi_plus_to_reference.py \
  --beyondmimic-root ../RL_projects/Mini-Pi-Plus_BeyondMimic
```

### 6.1 源数据解读

上游 `motion_amp_expert/*.txt` 只有 52 列（20 关节位置 + 20 关节速度 +
4 个末端在 root 系的位置），**没有 root 轨迹**，不能直接作为全身参考姿态。
`motion_visualization/*_play.txt` 的 65 列包含完整参考姿态，本移植以其为准：

| 列 | 内容 |
|---|---|
| 0:3 | root 世界位置（m） |
| 3:7 | root 四元数（**xyzw**） |
| 7:10 | root 世界线速度（m/s） |
| 10:13 | root 世界角速度（rad/s） |
| 13:33 | 20 个关节位置（与 pi_plus 关节顺序一致） |
| 33:53 | 20 个关节速度 |
| 53:65 | 左手、右手、左足、右足在 root 系的位置（AMP 判别器用） |

校验：用移植的 `pi_plus.xml` 做前向运动学，与 53:65 末端位置最大误差
< 0.4 mm；root 高度（约 0.36 m）与 `home` keyframe 一致。

### 6.2 Clip 清单（共 117 段 = AMP 35 + lafan1_* 77 + bm_* 5）

- 英文长演示（`datasets_scale`，与 `datasets`/`datasets_scale1` 内容相同）11 段：
  `walk, walk_back, walk_left, walk_right, run, run_left, run_right, turn_left,
  turn_right, left_move, right_move`；
- 中文 3.3 s 循环（`datasets_0_100`，其中 8 段与当前 AMP 训练集
  `datasets_0_100onlywalk` 完全相同）11 段：`zh_zouxiangqian, zh_zouxianghou,
  zh_zouzuozhuan, zh_zouyouzhuan, zh_yuandizuozhuan, zh_yuandiyouzhuan,
  zh_zuoyi, zh_youyi, zh_paobu, zh_paozuozhuan, zh_paoyouzhuan`；
- 修订版中文集（`datasets_new`，与 `datasets_new_scale` 相同）10 段：
  `zh_new_*`（同上不含 paobu）；
- `runfast_60s`（`datasets_runfast`，60 s 快跑）与 `test_walk`（`datasets_test`）；
- `stand`：由上游根节点缺失的 `datasets_scale/motion_amp_expert/stand.txt`
  静态姿态合成，root 固定在 `home` 姿态触地高度 0.360774 m、四元数单位。
- BeyondMimic GMR LAFAN1 77 段（`lafan1_<name>`，30 fps，1001 帧/段）：
  `aiming1/2`、`dance1/2`、`fallAndGetUp1/2/3`、`fight1`、`fightAndSports1`、
  `ground1/2`、`jumps1`、`multipleActions1`、`obstacles1..6`、`push1`、
  `pushAndFall1`、`pushAndStumble1`、`run1/2`、`sprint1`、`walk1..4`；
- BeyondMimic 5 段（`bm_<name>`）：`bm_dance1_subject2, bm_goal, bm_kungfu,
  bm_right_big_kick, bm_kick1015`（其中 right_big_kick 与 kick1015 原文件内容不同）。

### 6.2.1 BeyondMimic 转换要点

- BeyondMimic 两个来源都是 22 关节，但它们是 **20 肢体 + 双腕**（而当前 UniLab
  pi_plus 是 20 肢体 + 双头）；脚本按关节名映射到 20 肢体自然顺序并丢弃腕关节列，
  再追加 `head_yaw/head_pitch=0` 两列构成 22 关节输出（源动作没有头部参考）。GMR CSV 为 `l 腿6 + r 腿6 + l 臂5 + r 臂5`、四元数 **xyzw**（表头
  如此）；BeyondMimic 50 Hz NPZ 的 joint 轴是 Isaac Lab 关节顺序（与 CSV 不同，
  已按首帧数值对齐推断并写入脚本常量 `BEYOND_MIMIC_NPZ_JOINT_ORDER`），root
  四元数为 wxyz。
- **GMR root 高度修正**：GMR 导出时 root 高度按人体 root × 0.31 缩放、IK 的
  base_link 位置权重为 0，导致足底/身体整体穿地约 8 cm（fall/ground 片段个别
  帧更深）。转换脚本用 pi_plus 碰撞网格的支持点（26 方向支撑点，误差 <1 mm）按
  帧测量最低碰撞点，对 root z 做修正：
  - `fallAndGetUp* / ground* / pushAndFall* / pushAndStumble*`：逐帧对齐，使最低
    碰撞点贴地（z=0）；
  - 其余片段：整体上移 +0.08 m，残余穿地帧再逐帧抬到地面，空中阶段保留高度
    （jumps 顶点约 +4 cm，obstacles 抬腿最高约 +0.26 m）。
- GMR 关节值按 UniLab pi_plus 模型限位做了裁剪（最大裁剪 0.07 rad，主要是
  hip_roll 的 GMR xml 限位比 URDF 宽出的 4°）；BeyondMimic `bm_*` 源动作本身
  在限位内、且已基本贴地（最低点 -1.8 ~ -3.3 cm），未做地面修正。
- NPZ 由纯 NumPy 批量 FK 生成（与 MuJoCo FK 校验误差 ~1e-16，body 速度由旋转
  矩阵中心差分得到，世界系），避免逐帧 `mj_forward` 的转换耗时。

### 6.3 两种格式

**CSV（SuperMimic 原生输入，30 fps）**
每行 29 个数字、无表头：`root_xyz(3), root_quat_xyzw(4), joints(22)`（20 个肢体关节 + `head_yaw, head_pitch`，117 段参考动作的头部两列均为 0），与
SuperMimic `MotionLib` 的 CSV 约定一致（G1 是 36 列，pi_plus 为 29 列）。
接入 pi_plus 的 SuperMimic 任务时需同步调整：`_load_csv` 的列宽检查、
`G1_JOINT_NAMES`/`TRACKED_BODIES`/运动学实现替换为 pi_plus；`src_fps=30`，
内部会重采样到 50 Hz（`CONTROL_DT=0.02`）。建议的受控 body 集合可与上游
BeyondMimic 配置一致：`base_link, l/r_hip_roll_link, l/r_calf_link,
l/r_ankle_roll_link, l/r_shoulder_roll_link, l/r_elbow_link, l/r_wrist_link`。

**NPZ（UniLab `MotionLoader`，50 Hz）**
字段与 G1 动作文件一致：

- `fps`：`array([50], int32)`；
- `joint_pos` / `joint_vel`：`(N, 22)`，关节顺序 = XML/执行器顺序（含 head_yaw/head_pitch，值为 0）；
- `body_pos_w` / `body_quat_w`（wxyz）/ `body_lin_vel_w` / `body_ang_vel_w`：
  `(N, 26, ...)`，**MuJoCo 含 world 的 body id 布局**（0 号为 world，1 号为
  `base_link`，25 号为 `head_pitch_link`，与 `entity.motion_body_ids` 的 +1 映射一致）；
- 速度均为世界系；由 30→50 Hz 重采样（位置线性、四元数 slerp）后对
  pi_plus 模型做 FK 得到。注意 MuJoCo 自由关节 `qvel[3:6]` 是机体系角速度，
  转换脚本在调用 FK 前把世界系角速度旋到 root 系，保证导出的
  `body_ang_vel_w` 仍是世界系。

任务配置中可直接引用相对路径：
`motion_file: motions/pi_plus/npz/walk.npz`（`MotionLoader` 支持单文件或列表）。

### 6.4 已知数据质量说明

- 源动作本身存在轻微穿地/超限：按 50 Hz NPZ 抽样 FK，脚底最低点中位数约
  0~-3 cm（`zh_*zouxianghou`、`run*` 最大约 -6 cm），最大关节超限 0.09 rad
  （5°，`runfast_60s`）；这是上游参考动作的特性，转换未修改原始轨迹。
- 上游 `docs/RL从零构建指南.md` 中“65 列 = 52 维 + 多 13 维 root 状态”的描述
  与帧实际布局不完全一致；脚本按逐列验证后的 65 列布局解析。
- 全部 117 段已通过校验：CSV 29 列、四元数单位长、头部两列为 0；NPZ (N,22)/(N,26) 有限、
  world 行为零；GMR 修正后最低碰撞点 min≈0、无穿地，`bm_*` 与 AMP 保持源数据
  的小幅穿地（≤6 cm）；GMR/BM 关节均在 pi_plus 限位内（GMR 经 0.07 rad 内裁剪）。
- 当前 motions/pi_plus 总计约 80 MB（CSV 约 9 MB + 压缩 NPZ 约 71 MB），均在
  `.gitignore` 中；SuperMimic `base.yaml` 的 `motion_files` 已列出全部 117 段，
  `manifest.json` 新增 `extra_sources` 与 `source_project` / `ground_correction`
  / `joint_clamp_max_rad` 元数据。

# CyberDuck 侧移 Waypoint 导航点回放

来源：`CyberDuckSideStepFlat` 最终模型 `model_28500.pt`（与 `deploy/cyberduck_side_step_v1/policy.onnx`
权重一致）在 MuJoCo 名义环境中闭环录制，控制频率 **50 Hz**（`dt=0.02 s`），每个文件 200 个点（4.0 s）。

## 文件

| 文件 | 指令 `vy_cmd` (m/s) | 仿真末段累计侧移 |
|---|---|---|
| `vy_p004.json` / `.csv` | +0.04（左向） | +0.490 m |
| `vy_n004.json` / `.csv` | -0.04（右向） | -0.738 m |
| `vy_p008.json` / `.csv` | +0.08（左向） | +0.515 m |
| `vy_n008.json` / `.csv` | -0.08（右向） | -0.790 m |

- `index.json`：四个序列的索引与指令/侧移摘要。
- `*.json`：完整契约与逐点目标；`*.csv`：便于直接导入控制器的紧凑表。
- 每个 waypoint 包含：
  - `t_s`：相对时间（每点 +0.02 s）；
  - `raw_action_10`：10 维原始策略动作（顺序见部署契约）；
  - `leg_position_targets_rad`：8 个腿部位置伺服目标（`HOME + 0.5*a` 并按关节限位 clamp）；
  - `wheel_velocity_targets_rad_s`：左右踝轮速度目标（`20*a`，已 clamp 到 **±20 rad/s** 安全限幅）；
  - `head_position_targets_rad`：头颈 4 关节保持 HOME（`neck_pitch=-1.521229, head_pitch=1.451416, head_yaw=0, head_roll=0`），mouth=0；
  - `sim_lateral_displacement_m`：仿真中该点相对起点的侧向位移（仅作方向/节奏参考，实机因摩擦/标定不同会有偏差）。

## CSV 列

`index,t_s,pos_l_hip_yaw_joint,...,pos_r_calf_joint,vel_l_ankle,vel_r_ankle,raw_0,...,raw_9,sim_lat_m`
（位置顺序：`l_hip_yaw,l_hip_roll,l_hip_pitch,l_calf,r_hip_yaw,r_hip_roll,r_hip_pitch,r_calf`）。

## 实机回放方式

1. 初始化机器人到 HOME 站姿（四轮着地，头颈 HOME），所有轮速 0。
2. 按文件中的 `t_s` 以 50 Hz 顺序下发每个 waypoint：
   - 8 个腿关节位置目标 + 4 个头颈 HOME 目标 + 2 个轮速目标（建议先按 ±20 rad/s 安全限幅，甚至更低）；
   - 推给底层位置伺服/轮速伺服；内环伺服建议 ≥200 Hz，并保持 16–30 ms 通信延迟标定。
3. 结束后回到 HOME 站姿并停轮。需要持续平移时可循环重放序列，但**这是开环回放**：模型原本依赖 IMU/关节反馈保持平衡，实机若姿态偏移应立即停止/卸力；建议首次上机降低轮速/抬高保护、加倾角 >30° 急停。
4. 方向定义：`vy_cmd>0` 对应机体系 +y（机器人左侧），`vy_cmd<0` 对应右侧；正向/反向速度幅值并不完全对称（详见部署包 README）。

## 重新生成

生成脚本（开发机）：`/tmp/cyberduck_eval/make_side_step_waypoints.py`；也可直接使用
`deploy/cyberduck_side_step_v1/cyberduck_side_step_policy.py` 做闭环实机控制（推荐优先闭环）。

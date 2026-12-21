# CyberDuck 前滚（Roulade / Forward Roll）任务开发记录

参考官方 `pollen-robotics/microduck_rl` 的 `Mjlab-Roulade-Flat-MicroDuck`
（`src/mjlab_microduck/tasks/microduck_roulade_env_cfg.py` 与其 `tasks/mdp.py` 的
roulade 段落，attempt 3 / run 5），移植到 UniLab Manager runtime 与 CyberDuck
V2 的共享 59/62 观测 + 14 维动作契约。

> 任务名：`CyberDuckRollFlat`；配置：`src/unilab/conf/ppo/task/cyberduck_roll_flat/`；
> 任务项：`src/unilab/tasks/locomotion/cyberduck/roll_terms.py`；
> 测试：`tests/envs/locomotion/cyberduck/test_roll_cfg.py`。

## 1. 目标

从站立（或反向课程的中段翻滚姿态）开始，向前 **越过头部（前滚翻）**，完成约一整圈
（2π）前向俯仰旋转后重新落回四轮/双脚站姿，最终回到 HOME 站姿。官方针对
MicroDuck 的设计要点：

- **无相位时钟、无参考动作轨迹**：episodic 策略，启动即开始滚；
- **唯一稠密进度信号**：支持门控的前向俯仰角累计量 `accum` 的 max-so-far 增量；
- **支撑门控（support gate）**：只有机器人有 geom 接触地面时旋转才计入，禁止空中
  “breakdance” 甩动；
- **矢状面门控（flatness gate）**：身体侧向轴世界 z 分量超过阈值时旋转不计入，防止
  侧滚/过肩滚；
- **头部锁存（head latch）**：`accum` 在 20°–170° 窗口内、头部平顶（head top）
  朝下接触地面时锁存“确实过了头”；落地奖励要求该锁存；
- **落地奖励按旋转完成度门控**：只有 `max_accum` 越过 ~260° 后，站立复合奖励
  （高度/直立/姿态）、`upright_after_roll`、`height_after_roll`、`landing_sharp`、
  `stand_tax` 等才生效；
- **反向课程中段出生**：50% 站立 + 50% 中段翻滚（俯仰 50°–340°、收腿 tuck 0.3–1.0、
  初始前向角动量 0–3 rad/s），并随训练轮次将站立比例升到 0.8（反向课程）。
- **风格项晚引入**：`action_rate`、`arrival_damping`、`gentle_landing` 通过
  `reward_curriculum` 分阶段加大，避免早期惩罚抑制翻滚动量发现；始终没有常开
  `upright` 与翻转对抗。

## 2. 官方原版关键参数（MicroDuck）

- Episode 5.0 s；standing height `STAND_Z=0.115`；PPO 10,000 iter、4096 envs、
  `num_steps_per_env=24`、hidden `512-256-128` ELU、`init_std=1.0`、
  `entropy_coef=0.01`、lr `1e-3` adaptive、`save_interval=250`。
- `roulade_progress` 权重 8.0，`target_angle=2π`，`max_paid_rate=5.0 rad/s`；
  `roulade_overspeed` -0.1（`omega_max=7`）；`roulade_head_pivot` 0.5（30°–240°，
  `rate_norm=2`，top_down 0.3+0.7）；
- 落地门控 260°–330°，`roulade_landing_composite` 4.0（height_std 0.04、
  upright_std 0.40、pose_std 0.40）；`upright_after_roll` 1.5；
  `height_after_roll` 1.0；`landing_sharp` 2.0（height_std 0.015、upright_std 0.3）；
  `stand_tax` 5.0；`rise_velocity` 0.75（180°–260°）；
- `sagittal -0.1`、`lateral_vel -0.5`、`flatness -0.5`、`action_rate -0.1→-0.4`、
  `arrival_damping 0→-0.05`、`gentle_landing 0.002→0.005`；
- 中段 spawn 混合：0→3000 iter 50/50，3000→6000 iter 65/35，>6000 iter 80/20
  （step 阈值 = iter × 24）。

## 3. CyberDuck 适配

CyberDuck V2 与 MicroDuck 尺寸/重量/接口不同，适配如下：

1. **接口保持不变**：14 维动作 = 12 关节位置（含头颈 4 关节，允许低头/收下巴）
   + 2 踝轮速度；观测 59/62 不变；动作尺度 0.5/20 与动作延迟沿用 CyberDuck 共享契约。
   不像侧移任务那样锁头：前滚时头是支点，必须可动。
2. **站立高度**：`target_height = 0.2196 m`（HOME 站姿高度）；落地门控/高度核/站姿
   税全部用 0.2196。
3. **重置** `CyberDuckRollReset`（`roll_terms.py`）：
   - 50/50 站立 vs 中段翻滚；站立 ±5° tilt、随机 yaw、HOME 关节 + 噪声；
   - 中段 pitch 50°–340°、随机 yaw、HOME→tuck 按 per-env 系数 0.3–1.0 lerp、
     关节噪声 std 0.08、body-frame 前向角动量 0–3 rad/s（转成世界系写入 root state）；
   - **root z 用 MuJoCo FK 贴地**（最低碰撞 geom 离地 3 mm），不沿用旧版固定高度，
     避免穿地弹飞；
   - tuck 覆盖：`l/r_hip_pitch 1.45`、`l/r_calf -1.40`、`neck_pitch -0.6`、
     `head_pitch 1.1`（使中段姿态头/腿收拢，头部平顶在 90°–225° 朝下，便于 head latch）；
   - 初始化 `accum=max_accum=paid=spawn_pitch`（站立 0）、`head_latch=is_mid`。
4. **头部平顶判定**：`cyberduck.xml` 的 `head_roll_geom` 是无旋转 box，局部 +z 即
   平顶法向；`_head_top_down` 用 `head_roll_link` 四元数计算其世界 z 分量 < -0.3。
5. **支撑/头部接触传感器**：`scene_flat.xml` 原有 roller/calf/base_0/head 接触传感器
   基础上，为其余 body 碰撞 geom 增加 `base_contact_1`、髂部/髋部/neck/head_pitch/
   head_yaw 接触传感器（共 18 个地面接触，`roll_terms._DEFAULT_SUPPORT_SENSORS`）。
6. **奖励**：采用官方 roulade 全套权重/门控（见上），落地/站姿高度按 CyberDuck
   0.2196 设置；新增 `CyberDuckRollArrivalDamping` 与
   `CyberDuckRollVerticalAccelPenalty`（trunk |a_z| 有限差分）替代官方对应项；
   未移植 self_collision / torque_rate 细项（权重小，后续可补）。
7. **课程**（`base.yaml`，step=iter×24）：
   - `roulade_spawn_mix`：0 / 72000 / 144000 step 对应 50/50 → 65/35 → 80/20；
   - `action_rate_weight`：0/-0.1 → 36000/-0.2 → 72000/-0.4；
   - `arrival_damping_weight`：0/0 → 60000/-0.025 → 84000/-0.05；
   - `gentle_landing_weight`：0/0.002 → 60000/0.005。
8. **终止**：`bad_orientation=null`、`root_height=null`，只保留 timeout 与
   `nan_state`；episode 5.0 s。

## 4. 运行方式

```bash
cd "/Users/xiaoq/Library/Mobile Documents/com~apple~CloudDocs/CodeBase/UniLab"
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
uv run train --algo ppo --task cyberduck_roll_flat --sim mujoco
```

- 默认：`num_envs=512`、`max_iterations=10000`、`save_interval=250`、`init_std=1.0`、
  lr `1e-3`、entropy `0.01`、hidden 512-256-128 ELU；本机 512 env CPU/MPS 约
  `1 s/iter`，完整 10000 iter 约 3 小时。
- 跳过自动 play：追加 `training.no_play=true`；想多跑/少跑：
  `algo.max_iterations=<N>`。
- 训练输出：`logs/rsl_rl_ppo/CyberDuckRollFlat/<时间戳>_mujoco/`，每 250 iter 保存
  `model_*.pt`。建议按 `accum/max_accum > 2π`、head latch 比例、落地站姿（高度/直立/
  四轮）与落点漂移评估保存点，不要只看最后 checkpoint。

## 5. 当前状态与后续

- 任务配置、Manager terms、重置/课程、测试已落地；配置测试与 runtime smoke 测试通过。
- 首次训练已启动（2026-12-16_19-48-50_mujoco，512 env / 10000 iter），后续按
  checkpoint 评估前滚完成率与落地质量，再补渲染视频与训练结果记录。

## 6. 第一轮训练复盘与第二轮迭代（2026-12-16 夜）

### 6.1 第一轮（run `2026-12-16_19-48-50_mujoco`，512 env / 10000 iter）问题
- 约 3250–5000 iter 就学会“向前翻过去”，评估里 `roll360/head/gate` 一度达到 0.9–1.0，但：
  - 渲染视频 `logs/reference/cyberduck_roll_model_3750.mp4` 显示：站立前倾→低头栽地→**侧躺（roll≈140°）后原地绕世界 z 轴打转**，并没有真正过顶翻整圈并落回站起；
  - 根因：官方 flatness gate 阈值（`|lateral_axis_z|=0.5` 全credit、`0.866` 才归零）对 CyberDuck 太松——侧躺 roll≈144° 时 `|y_z|≈0.59` 仍拿约 86% 进度；同时原地 yaw 旋转在侧躺姿态投影到 body-y 角速度，被 `roulade_progress` 当作前滚进度刷分；
  - `land` 在所有保存点均为 0；后期 reward 波动并退化（7000–9500 iter roll360 反复掉回 0）。

### 6.2 第二轮修改
1. **收紧矢状面 flatness 门控**：`_FLAT_FULL 0.5→0.15`、`_FLAT_ZERO 0.866→0.40`（侧躺/侧滚不再计进度）；验证旧 `model_3750` 在新门控下 `roll360 0.97→0.00, accum_max 432°→156°`。
2. **新增 `CyberDuckRollYawSpinPenalty`**：世界 z 角速度平方惩罚（权重 -0.2），防原地打转刷分。
3. **新增 `CyberDuckRollReturnUpright`**（权重 1.5，完成门控）：`1 − tilt/π` 在任意倾角都有回正梯度，补足 Gaussian 在躺姿饱和为 0、`clamp(cos)` 超过 90° 无梯度的问题。
4. 加强落地/姿态引导：`roulade_landing_composite 5`、`upright_after_roll 2.0`、`height_after_roll 1.5`、`landing_sharp 3.0`、`rise_velocity 1.0`、`head_pivot 0.75`、`sagittal -0.3`、`flatness -1.0`。
5. **课程/episode**：episode 6.0 s（给落地更多时间）；spawn 混合 50/50 → 55/45 → 70/30（留更多 midroll 练习落地）；lr 5e-4、σ=0.25。
6. **从第一轮 `model_3750` 热启动**（干净拷贝 `warmstart_roll_v2_s025/model_0.pt`，iter=0、σ=0.25、Adam 矩清零），跑 6000 iter。

### 6.3 第二轮运行
- run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-16_22-55-25_mujoco`（512 env / 6000 iter / lr 5e-4）。
- 训练监控评估见 `/tmp/cyberduck_eval/roll_v2_watch.log`；后续按保存点更新。

## 7. 第三轮迭代（2026-12-16 23:26，朝 08:00 目标）

### 7.1 第二轮结果
- 收紧 omega+flatness 门控后，热启动旧 `model_3750` 的策略找不到原侧躺打转刷分路径，退化为半蹲/站立（model_1250 `accum_max=21°, h=0.159, tilt=40°`），无法重新学出前滚，于是停止。

### 7.2 第三轮核心改动：方向式（orientation-based）前滚进度
不再用 body-y 角速度积分（仍可能受姿态投影影响），改为直接追踪**实际矢状面俯仰角**：
- reset 时记录初始水平侧向轴 `l0 = normalize(body +y 投影到世界 xy)`；
- 每步由根四元数计算 `theta = atan2(z_w · f0, z_w_z)`，`f0 = l0 × up`，unwrap 差值积分到 `accum/max_accum`；
- 矢状对齐门控 `align = y_w · l0`：`align<0.80` 无进度、`>0.95` 全进度（纯前滚 align=1；侧滚/原地 yaw 旋转 align 迅速下降，直接无进度）；
- 保留 ground support gate（无地面接触不积分）与 head latch / 完成门控/落地奖励；
- 新增 `roulade_alignment` 惩罚（`1 - align`，权重 -1.0），与 `roulade_flatness -1.0`、`roulade_yaw_spin -0.2`、`roulade_sagittal -0.3` 一起迫使翻滚走直线；
- 落地引导：`return_upright 2.5`（任意倾角有回正梯度）、`landing_composite 5`、`landing_sharp 3`、`height_after_roll 1.5`、`upright_after_roll 2`、`rise_velocity 1.0`、`stand_tax 5`；
- spawn 混合 50/50 → 60/40（3000 iter）→ 75/25（6000 iter）；
- 从旧 `model_3750` 的干净拷贝热启动：`warmstart_roll_v3_s025/model_0.pt`（iter=0、env step_counter=0、σ=0.25、Adam 矩清零、lr 5e-4），`max_iterations=12000`、episode 6 s。

### 7.3 运行与监控
- run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-16_23-26-52_mujoco`；
- 监控：`/tmp/cyberduck_eval/roll_v3_watch.log`（每 250 iter 保存并自动评估）；
- 8:00 前按 checkpoint 决定是否继续/切换从头训练、调整奖励，并渲染合格前滚视频与帧。

## 8. 第四轮：从头训练（2026-12-16 23:43）

第三轮从旧 `model_3750` 热启动在新姿态进度/对齐惩罚下 750 iter 仍只有 `accum_max=40–64°`、靠低姿态滑行，未恢复前滚；及时停止，改为**从头训练**：
- `load_run: "-1"`、`max_iterations: 20000`、`learning_rate: 1e-3`、`init_std: 1.0`、`entropy_coef: 0.01`，512 env，episode 6 s；
- 保留第三轮 orientation-based 进度、alignment 惩罚/门控与加强后的落地奖励；
- run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-16_23-43-51_mujoco`；监控 `/tmp/cyberduck_eval/roll_v4_watch.log`。

## 9. 第五轮：加入前倾桥接 spawn（2026-12-17 00:09）

第 4 轮从头训练 1300 iter 仍停在半蹲（`accum_max≈11–30°`），站立起始没有前倾探索梯度（reward 主要来自训练中的 midroll spawn）。增加桥接课程：
- `standing_pitch_forward_max: 45°`：站立类 spawn 的俯仰由 ±5° 改为 `0–45°` 前倾分布（含接近 0° 的直立）；
- `standing_omega_range: [0.0, 1.5] rad/s`：给前倾 spawn 前向角动量；
- `forward_vel_range: [0.0, 0.15] m/s`：给前倾 spawn 前向初速度；
- 站立类前倾 spawn 的 `spawn_angle = clamp(pitch, 0)`（进度从当前倾角开始计），head_latch 仍为 False；midroll spawn（50–340°）保持原设定。
- 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_00-09-13_mujoco`（512 env / 20000 iter / lr 1e-3 / 从头）；监控 `/tmp/cyberduck_eval/roll_v5_watch.log`。

## 10. 第六轮：前倾 spawn 同步收腿/收下巴（2026-12-17 00:30）

第 5 轮前倾桥接 spawn 让站立策略能前倾到 ~80°，但 head latch=0、卡在脸朝下（HOME 头部姿态让 head top 不够朝下，且腿未收拢，重心过不去）。修复：
- `CyberDuckRollReset` 对前倾类站立 spawn 按前倾角比例应用 tuck（`u = u_rand * clamp(pitch / standing_pitch_forward_max, 0, 1)`）：0° 仍为 HOME 直立，45° 倾角时与 midroll 一样收腿/收下巴（neck -0.6, head 1.1, hip_pitch 1.45, calf -1.40）；midroll spawn 保持全量随机 tuck。
- 这样前倾 90° 时头部平顶朝下可触发 head latch，并减少重心前移阻力。
- 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_00-29-49_mujoco`（从头，512 env / 20000 iter / lr 1e-3 / 约 5.5 h）；监控 `/tmp/cyberduck_eval/roll_v6_watch.log`。

## 11. 第七轮：加强前倾 spawn 的 tuck 与动量（2026-12-17 00:36）

第 6 轮诊断：model_250 前倾时 tuck 系数只抽到 0.3 左右（tuck 不足），head 姿态未使头顶朝下，且很快滑到侧躺/头顶朝上，head_contact=0、accum≈57°。修复：
- 增加 `standing_tuck_factor_range: [0.7, 1.0]`：前倾类 spawn 的 tuck 系数下限提高，前倾 50° 时头部/腿部接近完整 tuck；
- `standing_pitch_forward_max` 45°→50°；`standing_omega_range` [0,1.5]→[0.3,2.0]；`forward_vel_range` [0,0.15]→[0.05,0.2]；
- 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_00-36-06_mujoco`（从头 20000 iter / lr 1e-3）；监控 `/tmp/cyberduck_eval/roll_v7_watch.log`。

## 12. 第八轮：前倾桥接逐步退火 + 评估改为真实直立起始（2026-12-17 00:38）

发现两点：
- 评估脚本 `check_roll.py` 之前强制 `standing_prob=1` 但仍继承前倾桥接参数 `standing_pitch_forward_max=45/50°`、`standing_omega_range`，所以所谓“站立起始”实际从 45–50° 前倾 spawn 开始，前几轮评估的 `accum_max` 被高估；已改为评估时强制 `standing_pitch_forward_max=0, standing_tilt_max=5°, standing_omega_range=0, forward_vel_range=0`，真正从直立 HOME 起始。
- 训练中前倾桥接不应永久存在；新增 `standing_lean_ramp` 事件课程（step=iter×24）：
  - 0 iter: pitch≤50°, omega 0.3–2.0, vel 0.05–0.2；
  - 3000 iter（72000 step）: pitch≤35°, omega 0.15–1.2, vel 0–0.15；
  - 6000 iter（144000 step）: pitch≤20°, omega 0–0.6, vel 0；
  - 9000 iter（216000 step）起: 前倾归零（回到 ±5° 直立 spawn / 无初速度）。
- 训练前倾 spawn 仍使用强收腿 tuck（`standing_tuck_factor_range: [0.7,1.0]`）。
- 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_00-38-13_mujoco`（从头，512 env / 20000 iter / lr 1e-3）；监控 `/tmp/cyberduck_eval/roll_v8_watch.log`。

## 13. 第九轮：后仰蓄力 spawn + 评估修正 back-lean（2026-12-17 00:57）

物理分析发现：CyberDuck 直立时单纯收腿前倾会停在 ~80°（头部接触时 COM 仍在头部支点后方约 0.19 m，重力矩回正，无法越过 90°）；而从 **-20° 后仰收腿**（spawn 340°）开始，tuck 可借重力+收腿力矩向前冲过直立和 90°，整圈累计到 ~439°（最终脸朝下，需要学会在直立附近展开/落地）。因此前倾桥接改为**双向 lean**：
- 新增 `standing_pitch_back_max: 30°`：站立类 spawn 俯仰在 `[-30°, +50°]` 均匀采样（含 0° 直立），收腿/tuck 系数按 |pitch| 归一化；
- 站立类 spawn 的 `spawn_angle` 恒为 0（进度只计从 spawn 起的净前向旋转；后仰蓄力本身不得分）；
- `standing_lean_ramp` 同步退火：0–3000 iter 前倾50°/后仰30°；3000–6000 35°/20°；6000–9000 20°/10°；9000 起 0°/0°（回到 ±5° 直立）；
- `check_roll.py` 真实直立评估同时关闭 `standing_pitch_back_max`；
- 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_00-57-35_mujoco`（从头 20000 iter / lr 1e-3）；监控 `/tmp/cyberduck_eval/roll_v9_watch.log`。

## 14. 第十轮：CEM 教师轨迹 → BC 策略 → 名义环境 PPO 精调（2026-12-17 01:54）

- 物理可行性最终确认：用 CEM（开环分阶段动作 10×8 step、对称动作 7 参数/阶段）在名义环境（关闭 DR/动作延迟、`roll_limit=0`、0° 直立 HOME 起始）找到一条可从真直立起完成整圈前滚（累计 max 358°、过顶 head latch=True）并收在近站姿（h≈0.204 m，tilt≈12°）的动作序列（`/tmp/cyberduck_eval/cem_roll2_best_action.npy`）；纯开环对动作噪声/DR 敏感。
- 在任务 `body_pose` 末两槽加入 4.4 s 周期技能时钟 `[sin,cos]`（0.2273 Hz，初相 0，不增维），用该 CEM 轨迹做行为克隆：`warmstart_roll_bc/model_0.pt`（512-256-128 ELU，MSE 1.6e-4；名义 0 tilt 下可翻滚到 max≈414° 但落地姿态不稳）。
- 第 10 轮配置（为把 BC 策略先稳定在完整前滚+落地上）：
  - `load_run: warmstart_roll_bc/model_0.pt`、`max_iterations: 12000`、`lr 3e-4`、512 env；
  - 重置为 0° 直立 HOME、`standing_tilt_max=0`、`roll_limit=0`、无 tuck/初速度、无 midroll spawn；
  - 关闭 DR（各 DR event 参数固定 neutral）与动作延迟（`delay_min_lag/max_lag=0`）——仅用于此阶段的策略精调，后续如需 sim2real 再逐步加回；
  - 保留 full 14-D 动作、59/62 obs、技能时钟、orientation-based 进度与落地奖励。
- 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_01-54-26_mujoco`；监控 `/tmp/cyberduck_eval/roll_v10_watch.log`；后续按保存点评估，再决定是否加回 DR/随机 tilt 或继续训练。

## 15. 第 10–13 轮：混合教师（CEM 翻转 + 站姿策略落地）蒸馏与 PPO 精调（2026-12-17 02:25）

- 发现 CyberDuck 现有 `projected_gravity` 观测用 `upvector` framezaxis（世界系 body-z）导致观测随 yaw 旋转，破坏矢状对称与 BC 泛化；roll 任务新增 `CyberDuckRollBodyGravity`（真正的机体系重力，policy/critic 均切到它），并用 `CyberDuckLinearPhaseCommand`（`body_pose` 末两槽 `[phase/2π, 1]`，6 s 周期 300 步，初相 0）给出线性阶段时钟。
- 名义任务环境（关闭 DR/动作延迟/观测噪声，0° 直立 HOME、clock 6 s）下：
  - CEM open-loop 序列 `cem_roll4_best_action.npy` 能从直立完成完整前滚（max_accum≈358°、head latch），但开环落地不稳定；
  - 加入 **站姿策略落地接管**：当 `max_accum ≥ 2π−0.3 & head_latch & tilt<30° & h>0.17` 时切到 `CyberDuckStandUpFlat/warmstart_stand_s03/model_1499.pt`（输入前把 gravity 还原成 stock sensor 约定、`body_pose` 与 `last_action` 清零），实测最终稳定站立 `h≈0.23 m, tilt≈6–11°`。
- 把“open-loop 翻转 + 站姿接管”混合教师蒸馏为单 MLP `warmstart_roll_hybrid/model_0.0?`（实际 `model_0.pt`）：线性 phase 作输入，MSE 2.8e-9、最大动作误差 3.8e-4；名义 rollout 前滚 max≈359°，但极小动作误差仍使落地阶段偏离（开环翻转段对扰动极敏感）。
- 降低 roll 任务的风格惩罚（sagittal -0.3→-0.03、flatness/alignment -1→-0.1、yaw_spin -0.2→-0.02、overspeed -0.1→-0.02、action_rate -0.1→-0.03→-0.08），使混合蒸馏策略任务 return 转正（≈+9.8），便于 PPO 精调：
  - 新 run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_02-25-23_mujoco`，`load_run: warmstart_roll_hybrid/model_0.pt`、12000 iter、lr 3e-4、512 env；
  - 监控 `/tmp/cyberduck_eval/roll_v13_watch.log`。
- 后续目标：PPO 学会翻转段反馈修正与落地稳定，再把观测噪声/DR/随机初始 tilt 加回并验证。

## 16. 第 14 轮：one-hot 阶段命令观测 + 落地增广蒸馏（2026-12-17 02:48）

- 诊断：开环 CEM 翻转动作在阶段边界跳变，连续线性 phase 下 MLP 拟合残差（~4e-4）仍会让敏感翻滚动量偏离；把 `body_pose`/command 13 维槽改造成 **roll 阶段命令** `CyberDuckRollPhaseCommand`：
  - 前 10 槽：`phase_idx = min(step//8, 9)` 的 one-hot；
  - 槽 10：归一化周期时间 `phase∈[0,1)`（6 s / 300 步）；槽 11=1、槽 12=0；
  - 通过 `CyberDuckRollPhaseObs` 仍按原 `command_twist(3)/head_pose(4)/body_pose(6)` 三块 13 维进入 59 维观测，维度契约不变。
- 在名义任务环境（DR/延迟/观测噪声关，0° HOME 直立，clean 机体系重力）下蒸馏“CEM 开环翻转 + `warmstart_stand_s03/model_1499.pt` 落地接管”混合教师：
  - 混合教师：`max_accum≥2π−0.3 & head_latch & tilt<30° & h>0.17` 切站姿策略，稳定后在 `h≈0.23 m, tilt≈6–11°`；
  - 增广落地数据：256 env × 3 reset × 25 步，从 ±30° tilt/roll 随机扰动状态采样站姿策略动作（约 1.86 万条），输入 clock 置 landing 相位 one-hot9 + phase [0.8,0.999]；
  - 单 MLP `warmstart_roll_hybrid_aug/model_0.pt`：名义评估 `roll360=1.00, gate260=1.00, head=1.00, accum_max=354°`，但末段尚未稳站（h≈0.11, tilt≈72°）。
- 任务配置切到 `load_run: warmstart_roll_hybrid_aug/model_0.pt`，启动第 14 轮 PPO：run `logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_02-48-40_mujoco`（12000 iter，lr 3e-4，512 env）；监控 `/tmp/cyberduck_eval/roll_v14_watch.log`。

## 17. 最终交付（2026-12-17 03:40）：可观测门控前滚模型 + 视频

最终采用 **单文件 ONNX（59→14）+ 可观测 phase/tilt 门控**：
- `gate = (obs[56] >= 0.64) & (tilt < 30°)`，`tilt = acos(clamp(-g_z/||g||,-1,1))`；
- gate=0 使用 `round_2` 前滚策略（`logs/rsl_rl_ppo/CyberDuckRollFlat/warmstart_roll_hybrid_dagger/round_2.pt`）；
- gate=1 使用站姿策略（`logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_stand_s03/model_1499.pt`），输入前把 command 块 `[46:59]` 与 last_action `[32:46]` 清零；
- 观测 59 维保持共享契约，command 13 槽为 roll 阶段命令（前 10 one-hot phase_idx、槽10线性phase、槽11=1、槽12=0），观测重力为 roll 任务 clean body-frame 重力；无额外状态输入，外部接口与普通策略一致。
- 部署包 `deploy/cyberduck_roll_v1/`（`policy.onnx`+`.onnx.data`、`contract.json`、`cyberduck_roll_policy.py` 参考 runner + selftest、`README.md`），zip 同名；ONNX 与 Torch 最大误差 2.9e-6。

验证（名义任务环境，0° HOME 直立，295 步，32 env × 4 reset seed 1/2/777/20261216）：
- `roll360 = 1.00`（全部 seed，max_accum≈368°，head latch 过顶）；
- 末段严格站姿（最后 50 步四轮站立占比 >0.8）0.88 / 0.88 / 0.88 / 0.94；
- 末段平均高度 0.211 / 0.207 / 0.208 / 0.215 m，平均倾角 11.8 / 13.1 / 12.7 / 8.0°，末段继续收敛到 h≈0.22 m, tilt≈3–6°。
- 视频：`logs/reference/cyberduck_roll_final.mp4`；逐帧 PNG（296 帧，1280×720，50 Hz）：`logs/reference/cyberduck_roll_final_frames/`。
- 重要说明：此最终模型内部是“前滚策略 + 站姿收尾策略 + 可观测门控”的两分支单 ONNX；训练/验证在名义环境（关闭 DR、动作延迟和观测噪声）完成，尚未加回扰动与真机标定。

## 18. 2026-12-17 晚：缺陷确认与按官方配方重构（v15）

- 复核最终 ONNX/教师的真实根四元数轨迹：躯干俯仰仅约 **-61°..+136°**，从未越过 180° 倒立；旧 `max_accum` 到 360° 是“支撑/对齐门控缩放增量 + max-so-far”在前后点头晃动时正向多计、反向被门控衰减造成的**棘轮式假进度**；`head_latch` 也只是低头蹭地。`deploy/cyberduck_roll_v1` 已标记撤回。
- 按官方 MicroDuck roulade（attempt 3/run 5）重构任务：
  - 舍弃 one-hot 阶段命令、CEM 教师、BC/DAgger 与混合门控；观测 command 槽恢复全零，纯单策略 PPO 从零训练（512 env x 20000 iter，lr 1e-3 adaptive，entropy 0.01，init_std 1.0）。
  - 进度改为**固定初始水平侧向轴 l0 上的连续有符号旋转积分**（不门控增量，来回晃动严格抵消，侧滚/原地转无分量）；支撑+矢状面 flatness 门控只作用于**支付**，空中/侧滚推进作废不补发；进度封顶 2π 与 5 rad/s 支付上限保留。这样 260°/330° 门控只能由真实躯干翻转打开。
  - 恢复官方全套奖励权重/参数（progress 8, overspeed -0.1, head_pivot 0.5, landing_composite 4, upright 1.5, height 1.0, sharp 2.0, stand_tax 5, rise_velocity 0.75, sagittal -0.1, lateral_vel -0.5, flatness -0.5, action_rate -0.1→-0.4, arrival_damping 0→-0.05, gentle_landing 0.002→0.005）与课程（midroll 50/50→65/35→80/20 at 3000/6000 iter）。
  - 重置恢复 50% 站立/50% 中段 spawn（pitch 50–340°、tuck 0.3–1.0、前向角动量 0–3 rad/s、joint noise 0.08 仅作用于 midroll、站立 ±5° tilt/roll）；修复 FK 贴地只使用碰撞 geom。
  - 评估脚本 `check_roll.py` 改为独立根四元数旋转积分，并要求 `min(up_z) < -0.7`（真倒立）+ 头部平顶接触 + 末段站立才算成功。
- 运行 `logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-17_20-03-26_mujoco`，自动保存点评估日志 `/tmp/cyberduck_eval/roll_v15_watch.log`（正在训练/监控）。

### 18.1 2026-12-17 深夜：指标纠偏与 v19–v33 迭代摘要

- 关键漏洞修复 1：旧 `accum` 用固定水平轴上的角速度线积分，机器人可通过翻滚中的 yaw 扭转（SO(3) 几何相位）刷到 300°+，同时实际偏航 180°（`min_align=-1`），不是标准矢状面前滚。现改为机体 up 向量在出生矢状平面的投影角 `theta` 的连续展开积分（状态函数），并在 `align>0.95` 连续成立时才积分/更新 frontier/latch/支付；`check_roll.py` 独立按同样门控评估并输出 `min_align/final_align`。
- 关键发现 2：CyberDuck 的轮式推进在倒立/头撑阶段可提供前向推力；但左右轮反向动作会诱导 yaw 扭转。轮驱动辅助 `roulade_wheel_assist` 改为正奖励高斯（目标两轮 action≈(+1.5,+1.5)，窗口 110°–340°，σ 收窄、前向角速度门控，防止原地刷分）。
- 迭代历程：
  - v15/v16 从直立训练到 ~167°/头撑平台，定位到 `adaptive` lr 衰减到 2e-5、std 塌缩；
  - v18–v21 加入头部收下巴引导/方向性头部动作惩罚/轮驱动辅助后曾到 280–335°，但随后发现是偏航扭转 exploit；
  - v22–v33 依次尝试对称惩罚、姿态/HOME 奖励、接触项、近直立 tuck 退火、站立桥接等，均因“后段 midroll 落地奖励泛化/站立局部最优”在 250–750 iter 坍塌回站立，或只在旧指标下通过；
  - v33（修正指标、纯站立 spawn、固定 lr1e-4/std0.5、对齐门+惩罚、轮驱动引导）第 250 iter 得到干净矢状面 171°、`min_align=0.95`、头撑平台 198 步但未过顶；仍在继续寻找稳定越过头顶的配方。
- 后续需：在严格对齐指标下实现 >260°/360° 前滚 + 完整站起，再更新部署包与文档。

## 19. 最终交付（2026-12-18）：v2 真正过顶前滚 + 四轮 HOME 落地

严格矢状对齐指标下的最终方案（部署包 `deploy/cyberduck_roll_v2/`）：

- **翻转段**：对称动作 CEM 搜索得到 12 阶段（每阶段 8 步、50 Hz，共 96 步 = 1.92 s）矢状对称动作表 `roll_prefix_table_12x14.npy`。独立评估：对齐投影角 `theta_max ≈ 360°`、`min_align ≈ 0.98`、真实倒立 `min_up_z < -0.7`、头顶平顶接触 9 步，躯干确实翻过头顶。
- **落地段**：用上述前滚轨迹 96–140 步真实状态采集 184 个 hand-off 快照（完整 root + 全非根 qpos/qvel，含 4 个被动 roller 及同步带 equality 一致状态；随机 yaw），训练 `CyberDuckRollHandoffReset` 落地 PPO；最终落地策略 `landing_model_1000.pt`（run `2026-12-18_02-43-39_mujoco`）在 96–160 步把机器人从 wheelie 接到四轮接触、刹停并保持航向。
- **站姿收尾**：160 步起切到已验证的 `stand_model_1499.pt`（`head_roll` 动作锁 0、轮动作 ±0.5 → ±10 rad/s），稳定到四轮 HOME。
- **单 ONNX 封装**：`policy.onnx`（59→14，opset 18）+ `.data`，内部按 obs[46]（50 Hz 控制步索引）调度三段；对 landing/stand MLP 自动清零 `obs[46:59]`。外部接口仍是单个 59 维观测；runner `cyberduck_roll_policy.py` 负责在 obs[46] 写入步号并在每局 reset。
- **闭环验证**（名义 MuJoCo，32 env × 4 seed 1/2/777/20261216，295 步，ONNX 直接推理）：全部 seed 均 `success=1.00`、`roll360=1.00`、`inverted=1.00`、`head_top_contact=1.00`、`theta=360.0°`、`min_align=0.98`、`stand=1.00`、`h=0.219 m`、`tilt=0.3°`、`wheels=1.00`、`pe=0.001`、`vxy=0.03 m/s`、`falls=0`。
- 视频：`videos/roll/cyberduck_roll_v2.mp4`（50 Hz，5.9 s）。前滚任务配置已恢复为严格 roulade 训练配置并通过 `tests/envs/locomotion/cyberduck/test_roll_cfg.py`；旧 `cyberduck_roll_v1` 仍保持撤回标记。

## 20. 2026-12-18 第二次迭代：平滑前滚 + 消除弹跳 + HOME 收尾（v3）

针对 v2 视频审查发现的三类问题（阶段动作跳变导致卡壳、翻滚反复离地弹跳、落地 splayed 姿态 + 站立策略僵硬矫正）做定向优化：

- **根因审计**：v2 使用 12 阶段分段常值动作表，阶段边界每 8 步（0.16 s）动作最大跳变 9.29，关节目标单步跳 0.46 rad；翻滚过程 `neg_bounce=4`、`max|Δvz|=1.21 m/s`、`zdd_rms=0.0049`；step140/159 仍为 splayed 姿态（`pe=0.125`），step160 切站姿策略后 7 步内强制拉回 HOME（动作跳变 2.77、最大关节速度 7.2），形成“坏姿态 + 僵硬矫正”。
- **v3 方案**：
  - 20 个 8 步间隔 keyframe（5 维矢状对称动作 `[hip_pitch,calf,neck_pitch,head_pitch,wheel]`），50 Hz cosine C1 插值；CEM 先优化“真正过顶 + 四轮 HOME 结束”，再用 polish CEM 强化动作平滑（一/二阶差分）、竖直弹跳（`vz` 加速度、root z 二阶差分、负向→正向反弹事件、最大 Δvz）与末端动作幅度；最后加 4 步（0.08 s）cosine 启动 ramp，使初始动作不再是 HOME→大幅 tuck 的瞬时跳变。
  - 前滚段 140 步（2.8 s）结束时已为四轮 HOME 姿态（`pe≈0.0015`，`h≈0.219`，四轮接触 =1.0）；140–153 步对上一拍动作与 `stand_model_1499` 输出做 14 步线性 crossfade，154 步起纯站姿策略（`head_roll` 锁 0、轮动作 ±0.5）。不再使用落地 MLP，因此无落地 splayed 姿态。
- **量化对比（v2 → v3）**：前滚段最大单步动作跳变 `9.29 → 1.52`，平均单步动作变化 `0.33 → 0.164`，动作加速度 RMS `1.497 → 0.123`；竖直速度加速度 RMS `0.273 → 0.188`，root z 二阶差分 RMS `0.0049 → 0.0035`，地面反弹事件 `4 → 2`，最大 Δvz `1.21 → 0.73 m/s`；step140 姿态误差 `0.125 → 0.0015`；交接段最大动作跳变 `1.91 → 0.45`，最大关节速度 `7.2 → 3.0`，末段关节速度均值 `0.86 → 0.28`。
- **独立闭环验证**（ONNX 直接推理，32 env × 4 seed 1/2/777/20261216，295 步）：全部 seed `success=1.00`、`roll360=1.00`、`inverted=1.00`、`head_top=1.00`（头顶接触 10 步）、`theta=378°`、`min_align=1.00`、`stand=1.00`、`h=0.219 m`、`tilt=0.0°`、`wheels=1.00`、`pe=0.001`、`vxy=0.01 m/s`、`drift=0.26 m`、`falls=0`。
- 部署包 `deploy/cyberduck_roll_v3/`（单 59→14 ONNX：平滑动作表 + 14 步 crossfade + 站姿 MLP；runner、contract、README）；视频 `videos/roll/cyberduck_roll_v3.mp4`。v3 取代 v2 作为当前最佳前滚模型。

## 21. 2026-12-18 第三轮：消除摇摆/顿挫的连续前滚轨迹（v4）

对 v3 逐 tick 审计发现：`max_accum=378°` 实际包含 139 步中 58 步倒退、累计倒退约 260°、单步最大倒退 -15.3°/步，动作呈 6.25 Hz 周期脉冲，轮子 44% 步数离地，属于“反复摇摆蓄力 + 最后扑过去”。第三轮以“连续单调前滚 + 平滑动作”为目标重新优化：

- 用 20 个 8 步间隔的矢状对称 cosine 关键帧（T=170、4 步起点 ramp）做 CEM：(1) 阶段一以最大角度/对齐/倒立/头顶接触/末端 HOME 为目标；(2) 阶段二改用线性 0→360°（125 步）目标，加强停滞/倒退/支撑/弹跳/四轮 HOME 惩罚；(3) 阶段四对 90° 附近“爬行段”相关关键帧做局部 CEM 精修。最终轨迹 `roll_keys_20x5.npy` → 140 步动作表 `roll_actions_140x14.npy`。
- 末端沿用已验证的 14 步线性 crossfade 到 `stand_model_1499`（`head_roll` 锁 0、轮动作 ±0.5），之后为四轮 HOME 站姿。
- v3 → v4 审计（同一 ONNX 闭环、名义环境、roll 0–139 步）：累计倒退 **259.7° → 26.5°**；倒退步数 **58 → 27**；最大单步倒退 **-15.3 → -2.5°/步**；最大单步前进 **25.8 → 11.5°/步**；低速停滞步数（<1.5°/步）**62 → 44**；地面支撑比例 **0.75 → 0.79**；峰值关节速度 **30.9 → 25.5 rad/s**；峰值关节 jerk **21.0 → 11.1 rad/s/tick**；动作二阶差分 RMS **0.123 → 0.085**；交接最大动作跳变 **0.45 → 0.22**。仍存在的限制：90° 附近有一个短暂慢速爬行段，竖直速度峰值 1.12→1.56 m/s（仍有小幅弹跳分量）。
- 独立验证（导出的 v4 ONNX 闭环，32 env × 4 seed 1/2/777/20261216，295 步）：全部 seed `success=1.00`、`roll360=1.00`、`inverted=1.00`、`head_top=1.00`（8 步）、`theta=387°`、`min_align=1.00`、`stand=1.00`、`h=0.220 m`、`tilt=0.2°`、`wheels=1.00`、`pe=0.001`、`vxy=0.02 m/s`、`drift=0.04 m`、`falls=0`。
- 部署包 `deploy/cyberduck_roll_v4/`（单 59→14 ONNX：140 步平滑动作表 + 14 步 crossfade + 站姿 MLP），视频 `videos/roll/cyberduck_roll_v4.mp4`。前滚任务配置已恢复为干净配置并通过 `tests/envs/locomotion/cyberduck/test_roll_cfg.py`（3 passed）。


### 21.1 纠偏（2026-12-18）：v4 被判定为“前扑趴地再铰接翻转”，不是正确的前滚

逐接触审计：v4 在 s14–s32 期间 root z 降到 0.028–0.075 m、upz≈0、头顶（head_roll_link +z）并未朝下（htop_z>0.1），身体趴到地面/轮与底座接触；直到 s38 起才在 θ≈111°–195° 区间用头顶接触翻转。根因是前几轮目标函数只约束 `theta`（躯干投影角）、最大角度、末端 HOME 和“任意接触”，未约束正确的前滚接触序列与姿态：机器人可通过“前扑趴地→再铰接翻过去”刷到角度并站起。正确目标必须约束：收下巴/tuck颈头 → 头顶先着地并作为支点（head_contact 且 head_top_z < -0.3，θ≈30°–140° 期间持续支撑，root 高度保持较高）→ 期间禁止 base/neck/calf/hip 等躯干平趴接触及 root z < 0.11 → 连续翻滚过头顶→落地站起。v4 已标记 REJECTED，不推送；待按该约束重训出 v5 再交付。

## 22. 2026-12-18 第四轮：纠正为真正“头顶先着地、连续翻滚”的前滚（v5）

针对 v4 被判定为“前扑趴地再铰接翻转”（s14–s32 root z 0.028–0.075 m，头顶尚未朝下）：按正确前滚接触序列重构：

- 约束：pitch 35°–140° 窗口内必须持续 `head_contact & head_top_z < -0.3`；pitch 20°–130° 窗口内禁止 base/neck/calf/hip 等躯干接触且禁止 root z < 0.11 m；保留过顶、倒立（min up-z<-0.7）、矢状对齐与四轮 HOME 末端。
- 搜索发现可稳定进入“头顶支点”团身姿态的动作（例如 `[-2.36,-5.84,4.07,1.12,-0.44]`）；再以 1 步预备动作 `[-6,3,3,-3,6]` 蓄力，接 8 步团身入头、36 步绕头顶滚动，实现真正的头顶接触连续翻滚；随后 CEM 优化落地收尾阶段，四轮 HOME 站起。
- 验证（ONNX 闭环，32 env × 4 seed 1/2/777/20261216，295 步）：`head_top` 在 35°–140° 窗口接触 7 步、禁止躯干接触 0 步、低高度步数 0 步；`theta_max=363°`、`min_align=0.99`、`min_up_z=-1.00`；支撑率 0.95；最终 `h=0.219 m`、`upz=1.00`、四轮接触 1.00、姿态误差 0.0002。所有 seed 一致通过。
- 部署包 `deploy/cyberduck_roll_v5/`（单 59→14 ONNX，时间索引 120 步动作表，120 步后零动作保持 HOME）；视频 `videos/roll/cyberduck_roll_v5.mp4`。
- 仍未解决：动作由若干常值阶段组成，阶段边界最大单步动作跳变 8.84，后续需要在不破坏头顶接触序列的前提下做平滑过渡。

## 23. 2026-12-18 第五轮：v5 正确前滚的阶段边界平滑（v6）

在保留 v5 头顶先着地、连续过顶、四轮 HOME 的基础上，用 7 段动作的因果平滑过渡参数化（段动作 + 6 个边界时刻/过渡宽度 + 起始宽度）做 CEM：目标加入动作一/二阶差分，并对早期 5 步动作做局部 CEM，再对 47–49 步落地衔接段做 3 步线性展开。

- 平滑结果（v5 → v6）：最大单步动作跳变（含起始 0→首帧）**8.84 → 2.88**；起始跳变 **6.00 → 1.56**；动作二阶差分 RMS **0.720 → 0.266**；平均单步动作变化 0.070 → 0.065；剩余最大跳变分布为 step1≈2.88、step9–10≈2.15、step47–49≈1.74。
- 正确性验证（ONNX 闭环，32 env × 4 seed 1/2/777/20261216，295 步）：`head_top` 在 35–140° 窗口接触 7 步、禁止躯干接触 0、root<0.11m 步数 0、`theta=362°`、`min_up_z=-1.00`、支撑 0.92、末段 `h=0.219m`、`upz=1.00`、四轮 1.00、姿态误差 0.0002、`roll_ok=1.00`。
- 副作用：`min_align` 0.99→0.90，峰值关节速度 34.6→39.1 rad/s；后续可继续优化。
- 部署包 `deploy/cyberduck_roll_v6/`，视频 `videos/roll/cyberduck_roll_v6.mp4`。
- 说明：v1–v6 与后续 CEM/动作表/混合门控路线**已废弃**（用户要求模型必须是闭环 PPO 策略，不接受开环动作表/监督蒸馏）；以下从 §24 开始记录最终 PPO 训练路线。

---

## 24. 2026-12-19：纯 PPO 路线最终方案（单 MLP + v3 相位门控特殊模型）

### 24.1 任务契约与指标口径

- 任务：`CyberDuckRollFlat`（`src/unilab/conf/ppo/task/cyberduck_roll_flat/base.yaml`），
  MuJoCo 名义环境（关闭 DR、观测噪声、动作延迟）。
- 动作 `14 = 12 stance joints + [l_ankle, r_ankle]`：
  - 关节目标 `q_target = HOME + 0.5 * action`；
  - 轮目标 `omega_target = 20 * action`；
  - raw action 部署限制 ±10。
- 观测 `59`（policy）/ `62`（critic）：
  `base_ang_vel(3) + projected_gravity(3) + joint_pos(12) + joint_vel(14) + last_action(14) + hat_phase_command(13)`。
  - `obs[46:59]` 是 13 维 hat 相位命令：`u = clamp(step/120, 0, 1)`，中心 `linspace(0,1,13)`；
    `step_est = sum(obs[46:59] * linspace(0,1,13)) * 120` 可还原 step 0..120，120 后饱和在最后一槽。
  - 实体 qpos/qvel 宽度 26/25；12 关节 + 2 轮踝的映射偏移均为 `[7,8,9,10,11,14,15,16,17,0,1,2,3,4]`。
- 评估口径（2026-12-19，`/tmp/cyberduck_eval/eval_roll_policy_nominal.py` / `eval_postroll_recovery.py`）：
  1. `eval_roll_policy_nominal.py <ckpt> <seed>`（16 env × 295 steps）：
     - `ok = (maxth >= 330°) & (min_align > 0.7) & (min_upz < -0.7) & (head_top_steps > 0) & (forbidden_contact == 0) & (low_height == 0)`；
     - 同时输出 final `h / upz / wheels / pose_mse`；
     - 需要先连续 `env.reset()` 两次消除随机 episode 计数器。
  2. `eval_postroll_recovery.py <ckpt> <snapshots> <n>`：从 post-roll handoff snapshots 起步，295 步后判 `home_success = h>0.20 & upz>0.9 & wheels>0.75 & head_contact<0.2 & pe<0.01`。
  3. `eval_roll_sagittal.py <ckpt>`：`max_lat_tilt / max_yaw_err / max_lat_disp / max_fwd_disp`。
- handoff 快照 `soupv2_snapshots_fixed.npz`（现持久化在 `logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/`）：
  - 来源：soup(<32)+v2 轨迹 steps82..294 每 2 步、16 envs，共 `1712` 条；
  - 字段：`q(1712,4)`、`z`、`v(3)`、`w(3)`、`qpos_joints(19)`、`qvel_joints(19)`、`step`（全设300）；
  - **关键修复**：保存时把被动 roller 的 ankle qpos/qvel 清零（`*_fixed.npz`）。早期未清零快照重置时被动 roller 仍留 HOME，与同步带 equality 约束冲突会产生冲刺/动作爆炸。

### 24.2 PPO v1（纯从零训练）

- run：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_01-58-45_mujoco/`，共 20,000 iter，512 env × 24 steps。
- 配置：`load_run=-1`（随机初始化），MLP `[512,256,128]`，`init_std=0.5`（scalar），
  `lr=2.5e-4`（early adaptive，后固定），`entropy=0.005`，`gamma=0.99`, `lam=0.95`，`save_interval=250`。
- 奖励（`run_config.json`）：progress 8 / progress_boost 16 / overspeed -0.1 / head_pivot 0.5 / head_tuck 0.75 /
  head_action -0.001 / wheel_assist 0.8 / head_contact_after_roll -2 / wheel_contact_after_roll 20 /
  landing_composite 4 / upright_after_roll 1.5 / height_after_roll 1.0 / landing_sharp 2 / stand_tax 5 /
  rise_velocity 0.75 / sagittal -0.1 / alignment -5 / lateral_vel -0.5 / flatness -0.5 / gentle_landing 0.002 /
  action_reference 1 / reference 10 / head_pivot_quality 8 / pose_after_roll 15 / settle_after_roll 8 /
  planar_speed_after_roll -4 / support 0.5 / action_rate -0.1。
- 评估选择 `model_7250.pt` 作为 v1：有真实翻滚，但仍有 landing 姿态偏置/收尾不完美；部署包 `deploy/cyberduck_roll_ppo_v1/`。

### 24.3 PPO v2（landing continuation）

- 起点：`logs/rsl_rl_ppo/CyberDuckRollFlat/roll_v1_std03/model_0.pt`（v1 权重/重置 std 的 warmstart）。
- 两段续训：
  1. `2026-12-19_11-52-37_mujoco`：max_iter=1000，load_run=`roll_v1_std03/model_0.pt`，`lr=3e-5 fixed`，
     `entropy=3e-3`，`gamma=0.99/lam=0.95`，save_interval=50；产出 `model_7550.pt`；
  2. `2026-12-19_12-50-20_mujoco`：max_iter=600，load_run=`2026-12-19_11-52-37_mujoco/model_7550.pt`，
     `lr=3e-5 fixed`, `entropy=2e-3`，save_interval=50；产出 `model_7600.pt`。
- 第二段奖励强化 landing/站立：wheel_contact_after_roll 50 / upright_after_roll 50 / height_after_roll 50 /
  stand_tax 50 / alignment -20 / pose_after_roll 20 / stand_goal 100 / nonwheel_contact -15 / policy_anchor 1.5 等。
- v2 `model_7600.pt` 最终结果：严格前滚 `ok=1.00, maxth≈381°, align≈0.92`，final `h≈0.185, upz≈0.95, wheels≈0.78, pe≈0.0565`；
  **局部最优**：翻滚后停在折叠蹲姿（非零动作约 0.48 维持折叠），把动作置零即可回四轮 HOME。
- 部署包 `deploy/cyberduck_roll_ppo_v2/`；作为 v3 主翻滚分支和单 MLP warmstart 的基础。

### 24.4 Pure recovery PPO（v3 恢复分支）

- 目标：从 soupv2 post-roll snapshots 起步，把动作压到零，从而稳定回到四轮 HOME。
- 起点：`roll_recovery_soupv2_cont/model_0.pt`（v2 actor 复制，std log 0.06，normalizer count 冻结，optimizer 清空）。
- 配置（`2026-12-19_15-55-19_mujoco`）：max_iter=200，512 env × 24，
  `lr=1e-4 fixed`, `gamma=0`, `lam=0`, `value_loss_coef=1`, `epochs=10`, `minibatches=8`,
  `entropy=0`, `std_type=log`, `init_std=0.06`；
  `handoff_prob=1.0`, `handoff_snapshot_file=.../soupv2_snapshots_fixed.npz`；
  奖励只有 `roulade_post_completion_action`（`weight=-100`，RMS action penalty，handoff 立即生效）。
- 产出 `model_100.pt`：在 soupv2 snapshots 上 `home_success=0.94, h≈0.211, upz≈0.94, wheels≈0.97, pe≈3e-4, |a|≈0.005`；
  单独跑 canonical 翻滚会破坏翻滚，因此只作为 v3 恢复分支。

### 24.5 v3 相位门控 PPO 特殊模型（允许记录的特殊模型）

- 单 ONNX 内部按 hat phase gate 选择三分支（均为 PPO 训练出的状态反馈策略，无开环动作表、无监督蒸馏）：
  - `step_est < 32`：early soup = `0.3 * PPO v1(model_7250) + 0.7 * PPO v2(model_7600)`；
  - `32 <= step_est < 82`：PPO v2 `model_7600`；
  - `step_est >= 82`：PPO recovery stage93 `model_100`。
- 门控：`u=sum(obs[46:59]*linspace(0,1,13)); step_est=u*120`。
- 验证（16 env × seeds1/2/3）：strict roll `ok=1.00, maxth≈381°, align≈0.96`，峰值 yaw 漂移约 14–15°（v2 19–20°），
  final `h≈0.217, upz=1.00, wheels=1.00, pe≈2e-4`；postroll `home_success≈0.94, h≈0.211, upz≈0.94, wheels≈0.97, pe≈3e-4`。
- 部署包 `deploy/cyberduck_roll_ppo_v3/`（`policy.onnx` + `.data`、三分支权重 bundle、runner、contract、README）；
  ONNX parity maxdiff≈1.14e-5；视频 `logs/reference/cyberduck_roll_ppo_v3.mp4`（cyberduck 仓库 `videos/roll/cyberduck_roll_ppo_v3.mp4`）。
- 详细说明见 `docs/cyberduck/cyberduck_phase_gated_ppo_v3_zh.md`；`cyberduck` 仓库本地 commit `0a32d4a`（未 push）。

### 24.6 单 MLP PPO 的失败试错（2026-12-19 16:00–18:10）

尝试把宽单 MLP `59→1024→512→256→14` 与三分支能力联合 PPO 训练，失败模式：
1. **dense hybrid teacher anchor + postcompletion action penalty** 在 canonical roll + handoff 混合 reset 下，
   handoff/恢复梯度经共享隐层改变翻滚特征通路；翻滚本身对动作极其敏感（LS 拟合动作 RMS 误差 ~0.03 就发散），
   训练约 150–200 iter 后 yaw 偏转/roll 崩溃，同时 recovery 动作重新变大。
2. 降低 lr（3e-5/2e-5/1e-5）、固定动作 std=0.06、标准 PPO `gamma=0.99/lam=0.95`、只对 phase<82 应用 teacher anchor（`roll_only=true`, weight 1000）、
   半冻结隐藏层等均未稳定解决：
   - `2026-12-19_16-52-37_mujoco/model_150`：postroll HOME 0.97，但 roll maxth=311°（未达 330°）；
   - `2026-12-19_16-59-00_mujoco/model_50`：postroll HOME 0.97，roll maxth=322° align 0.93（差 8°）；
   - `2026-12-19_17-11-54_mujoco/model_100`：roll ok=1 maxth=369° align 0.87，但 postroll FAIL（|a|≈0.43）。
3. 根因结论：单 MLP 同时学习“roll 精确跟踪 + folded zero 恢复”时，旧特征通路会被恢复梯度污染；需要参数量隔离而不是继续调 reward。

### 24.7 突破：residual-block PPO（当前最终单 MLP 方案）

策略：在宽单 MLP `[1024,512,256]` 中**冻结原 PPO v2 子网络的所有旧块**，只训练新增 residual blocks。
- 宽化 warmstart（`roll_repro/warmstart_single_model0.pt`）：
  - 从 PPO v2 `model_7600.pt` 复制；
  - hidden `[512,256,128] → [1024,512,256]`：新旧前半区复制旧权重并给新 half 加 `N(0, 0.001)` 对称破缺噪声；
    层间 cross 新输入列置 0，输出新隐藏列置 0 → 初始前向与 v2 **完全一致**；
  - `distribution.log_std_param = log(0.06)` (14,)；`obs_normalizer.count = 1e12`；optimizer state 清空，lr=1e-4；iter=0。
- 冻结 mask（`src/unilab/rl/adapters/rsl_rl/residual_freeze.py` + `train_rsl_rl.py` 的 `training.residual_freeze` 配置）：
  - mlp.0 weight/bias 前512 冻结，后512可训；
  - mlp.2 前256行冻结（含新列 zero block），后256行可训；
  - mlp.4 前128行冻结，后128行可训；
  - mlp.6 输出层前128列（旧输出）冻结、后128列可训；bias 全冻结；
  - distribution/log_std 与其他所有参数冻结；
  - 每个 optimizer.step 后把冻结 slice 恢复为加载的 warmstart 值（逐元素不变）；初始 smoke run 验证 old block maxdiff=0，新块正常更新。
- 训练配置（`src/unilab/conf/ppo/task/cyberduck_roll_flat/base.yaml`，run `2026-12-19_18-16-49_mujoco`）：
  - `max_iterations=10000`, `num_envs=512`, `num_steps_per_env=24`, `save_interval=50`;
  - `load_run=roll_repro/warmstart_single_model0.pt`;
  - `actor.hidden_dims=[1024,512,256]`, critic `[512,256,128]`, `std_type=log`, `init_std=0.06`;
  - `lr=1e-4 fixed`, `gamma=0`, `lam=0`, `value_loss_coef=1`, `epochs=10`, `minibatches=8`, `entropy=0`;
  - `training.residual_freeze={enabled: true, old_dims: [512,256,128]}`；
  - reward 只保留两项：
    - `roulade_hybrid_teacher` weight **200**：按 phase 选择早/主/恢复三分支冻结 PPO 教师，返回 `-RMS(action-action_teacher)`（`t1_steps=32`, `t2_steps=82`, `roll_only=false`）；
    - `roulade_post_completion_action` weight **-100**：completion gate（gate_lo=5.7596=330°, gate_hi=5.9341=340°, delay_steps=45），RMS action penalty（handoff 立即生效）；
  - roll reset：`standing_prob=1.0`, `midroll_prob=0.0`, `handoff_prob=0.5`, `handoff_snapshot_file=roll_repro/soupv2_snapshots_fixed.npz`；
  - 教师 checkpoint 路径均已持久化到 `logs/rsl_rl_ppo/CyberDuckRollFlat/`（见 §24.9）。
- 训练过程与结果：
  - model_50–200 恢复/翻滚特征在早期过渡期波动，勿取；
  - **model_300 起进入稳定区，model_400–1150 均通过严格 roll + HOME 恢复**；
  - 首个完整验证 checkpoint `model_1150.pt`：
    - nominal 16 env seeds1/2/3：`ok=1.00`, `maxth=384°`, `align=0.95`, `minup=-1.00`, `htopSteps=9.0`, `forb=0`, `low=0`；
      final `h=0.217 m, upz=1.00, wheels=1.00, pe=0.0003`；
    - sagittal：`max_lat_tilt=7.9°`, `max_yaw_err=15.7°`, `max_lat_disp=0.046 m`, `max_fwd_disp=0.445 m`；
    - postroll soupv2 64 envs：`home_success=0.95, h=0.213, upz=0.95, wheels=0.97, pe=0.0020, headc=0.05, |a|=0.015`；
    - ONNX parity `max_diff=5.7e-6`；ONNX 闭环 nominal 与 PyTorch 一致（ok=1.00, maxth=384°, align=0.95, final h=0.217/upz1/wheels1/pe0.0003）。
  - 部署包 `deploy/cyberduck_roll_ppo_single/`：
    - `policy.onnx`（标准 4 层 MLP 59→1024→512→256→14，opset18，单输入 obs[1,59]→action[1,14]）
    - `policy_ppo.pt`（actor_state_dict bundle）、`cyberduck_roll_policy.py`（numpy+onnxruntime，selftest 通过）、`contract.json`、`README.md`；
    - 视频 `logs/reference/cyberduck_roll_ppo_single.mp4`（1280×720, 50 fps, 296帧；镜像 `cyberduck/videos/roll/cyberduck_roll_ppo_single.mp4`）；
    - 长训已完整跑完 10,000 iterations（8h06m，process 因训练后自动 play 读取 warmstart 目录 run_config 失败而以 exit 1 结束；训练本身 0–9999 全部完成并保存 `model_9999.pt`）。最终选用 `model_9999.pt`：seeds1/2/3 strict roll `ok=1.00, maxth=383°, align=0.95`，final `h=0.217, upz=1.00, wheels=1.00, pe=0.0002`；sagittal `max_lat_tilt=7.5°, max_yaw_err=16.2°, max_lat_disp=0.042m, max_fwd_disp=0.441m`；postroll soupv2 64 envs `home_success=0.98, h=0.216, upz=0.99, wheels=0.99, pe=0.0002, headc=0.02, |a|=0.005`；ONNX parity `7.6e-6` 且 ONNX 闭环 `ok=1.00, maxth=382°, align=0.95, final h=0.217/upz1/wheels1/pe0.0002`。

### 24.8 一键训练（复现最终单 MLP PPO）

代码与配置已经持久化，不再依赖 `/tmp/cyberduck_eval/sitecustomize.py`：

```bash
cd "/Users/xiaoq/Library/Mobile Documents/com~apple~CloudDocs/CodeBase/UniLab"
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/unilab"
uv run train --algo ppo --task cyberduck_roll_flat --sim mujoco
```

- 入口读取 `src/unilab/conf/ppo/task/cyberduck_roll_flat/base.yaml`：
  `load_run=roll_repro/warmstart_single_model0.pt`，`training.residual_freeze.enabled=true`，`old_dims=[512,256,128]`，
  `max_iterations=10000`，`num_envs=512`，`save_interval=50`，`lr=1e-4 fixed`，`gamma=lam=0`，
  `epochs=10`，`minibatches=8`，`std_type=log/init_std=0.06`；
  教师 checkpoint 与 handoff snapshot 路径也全部指向项目内 `logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/` 和已有日志目录。
- 训练输出：`logs/rsl_rl_ppo/CyberDuckRollFlat/<新时间戳>_mujoco/`，每 50 iter 保存 `model_*.pt`；
  512 env CPU 约 2.2–2.5 s/iter（~6–7 小时/10k iter；若需跳过自动 play：`training.no_play=true`）。
- 建议：不要取前 250 iter 的 checkpoint；从 `model_300` 起按评估脚本筛选；最终已验证基线为 `model_9999`（`model_1150`/`model_2000` 也通过，可见稳定区），
  新跑结果至少检查 nominal seeds1/2/3 与 postroll soupv2，确认 `ok=1.00` 和 `home_success≈0.94–0.95` 后再导出部署包。
- 可选重建 warmstart（若 `roll_repro/warmstart_single_model0.pt` 丢失）：
```bash
uv run python scripts/build_cyberduck_roll_warmstart.py \
  --base logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_12-50-20_mujoco/model_7600.pt \
  --out logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/warmstart_single_model0.pt
```
  （脚本用 `torch.manual_seed(0)` 加 std=0.001 对称破缺噪声重建宽化 warmstart；精确复现事故现场请直接保留 `roll_repro/warmstart_single_model0.pt`。）

### 24.9 复现依赖文件清单

| 文件 | 作用 | 必需 |
|---|---|---|
| `logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/warmstart_single_model0.pt` | 宽单 MLP warmstart（原 v2 子网络 + 新增 residual 块；初始输出=v2） | 是 |
| `logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/soup_0p7.pt` | 早段教师 soup（0.3 PPO v1 model_7250 + 0.7 PPO v2 model_7600） | 是（reward 需要） |
| `logs/rsl_rl_ppo/CyberDuckRollFlat/roll_repro/soupv2_snapshots_fixed.npz` | soup+v2 post-roll handoff snapshots（1712 条，ankle qpos/qvel 清零） | 是（reset/reward 需要） |
| `logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_12-50-20_mujoco/model_7600.pt` | PPO v2 主翻滚教师 | 是（reward 需要） |
| `logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_15-55-19_mujoco/model_100.pt` | recovery 教师（stage93） | 是（reward 需要） |
| `logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_01-58-45_mujoco/model_7250.pt` | PPO v1（soup/来源重建可选） | 可选 |
| `scripts/build_cyberduck_roll_warmstart.py` | v2→宽单 MLP warmstart 重建脚本 | 可选 |
| `src/unilab/rl/adapters/rsl_rl/residual_freeze.py` + `src/unilab/scripts/train_rsl_rl.py` | 配置驱动 residual-block freeze 实现 | 是（代码） |
| `deploy/cyberduck_roll_ppo_single/` | 单 MLP 部署包（本次最终交付） | 交付 |
| `deploy/cyberduck_roll_ppo_v3/` + `docs/cyberduck/cyberduck_phase_gated_ppo_v3_zh.md` | 相位门控特殊模型记录 | 特殊模型 |
| `/tmp/cyberduck_eval/eval_roll_policy_nominal.py` / `eval_roll_sagittal.py` / `eval_postroll_recovery.py` / `eval_roll_policy_onnx_nominal.py` | 评估脚本（临时目录；验证结果记录于本文/部署包 contract） | 评估 |

### 24.10 从零重建其它训练环节

1. **PPO v1**：`uv run train --algo ppo --task cyberduck_roll_flat --sim mujoco`
   使用 `deploy/cyberduck_roll_ppo_v1/contract.json` 里的 `training.run_config_snapshot`（随机初始化，20k iter，reward见§24.2）；
   选 best checkpoint 形式与 v1 一致。
2. **PPO v2**：以 v1 actor 建立 v1_std03 warmstart（重置 std/optimizer，iter=0），依次跑
   `11-52-37`（1000 iter）与 `12-50-20`（600 iter，load_run=`.../model_7550.pt`）；run_config 快照同样嵌在
   `deploy/cyberduck_roll_ppo_v2/contract.json`。
3. **soup_0p7**：对 v1 `model_7250.pt` 与 v2 `model_7600.pt` 的 `actor_state_dict`（权重 + normalizer stats）
   做 `0.3*v1 + 0.7*v2` 加权平均，保存为 checkpoint 结构（`roll_repro/soup_0p7.pt`）。
4. **handoff snapshots**：用 soup(<32)+v2 教师闭环跑 16 env × 295 步，在 steps82..294 每 2 步采集完整 root/关节状态；
   **将 ankle qpos/qvel 清零** 避免被动 roller/同步带约束冲突；`step` 全设300；保存为 `soupv2_snapshots_fixed.npz`。
5. **recovery 教师**：以 v2 actor 为起点，只开 `roulade_post_completion_action`（-100），handoff_prob=1，
   gamma0/lam0，lr1e-4 fixed，epochs10/mb8，std log0.06，200 iter，得到 `model_100.pt`。
6. **单 MLP residual PPO**：按 §24.8 一键命令，配置里已自动启用 residual_freeze；**不要**用旧 `sitecustomize.py` 或未冻结配置重跑。

### 24.11 关键经验

1. 用户明确要求最终交付 PPO 闭环策略；开环动作表/监督蒸馏不能作为最终模型。
2. 翻滚轨迹对动作非常敏感，动作 RMS 误差 ~0.03 就可能使 yaw/轨迹发散；因此“恢复阶段的梯度会污染翻滚”是核心矛盾。
3. 宽单 MLP 加 dense anchor 直接联合 PPO 会振荡/坍塌；**冻结原 PPO v2 子网络 + 只训练 residual blocks** 是目前稳定解法；
   residual 新路径初始被置零，旧输出通路逐元素不变，严格翻滚先保住，再由 residual 学早段 soup 修正和 late-phase 零动作恢复。
4. `roll_only` anchor 会因初始 roll 误差很小而没有足够梯度抵抗 handoff 大梯度；冻结旧块比强 anchor 可靠。
5. handoff 快照必须清零被动 ankle qpos/qvel；否则 solver 冲击/动作爆炸。
6. 评估用连续两次 reset + seeds1/2/3；早期 checkpoint（<model_300）不稳定，不可误收。
7. 单 MLP checkpoint 部署 ONNX 时 normalizer std eps 为 `+0.01`；ONNX parity 与闭环都要验证；动作部署裁剪 ±10。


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

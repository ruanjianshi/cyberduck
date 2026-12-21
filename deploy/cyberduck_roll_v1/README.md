> **已撤回 / WITHDRAWN（2026-12-17 20:00）**：本包对应旧版“点头/蹭地 + 门控站姿”策略，真实躯干俯仰仅约 -61°..+136°，从未越过 180° 倒立，也未完成 360° 前滚；旧 `roll360/head latch` 指标来自可被来回晃动刷高的累加器缺陷。请勿使用本包作为前滚模型；以修正后的 `CyberDuckRollFlat` 任务重训练结果为准。

# CyberDuck V2 前滚模型（cyberduck_roll_v1）

从直立 HOME 姿态前倾收头 → 头部平顶/背部过顶翻滚一整圈 → 站姿策略接管回到四轮 HOME 站姿。

## 文件
- `policy.onnx` + `policy.onnx.data`：单文件对外接口 `obs[1,59] → actions[1,14]`；内部由两个 512-256-128 ELU MLP 组成：
  - `roll` 策略（`logs/rsl_rl_ppo/CyberDuckRollFlat/warmstart_roll_hybrid_dagger/round_2.pt`）
  - `stand` 策略（`logs/rsl_rl_ppo/CyberDuckStandUpFlat/warmstart_stand_s03/model_1499.pt`）
  - 可观测门控：`gate = (obs[56] >= 0.64) & (tilt < 30°)`，`tilt = acos(clamp(-gravity_body_z/||gravity_body||,-1,1))`；`gate=0` 用 roll 策略，`gate=1` 用 stand 策略（送入 stand 策略前把 command 块 `[46:59]` 与 `last_action [32:46]` 清零）。
- `contract.json`：完整观测/动作/时钟/门控/限制契约。
- `cyberduck_roll_policy.py`：numpy+onnxruntime 参考封装（维护 phase 时钟、拼装 59 维观测、动作解码），`__main__` 自测通过。

## 关键契约
- 观测 59 维布局：`ang_vel(3) + gravity_body(3, 机体系投影重力, 直立=[0,0,-1]) + joint_pos(12 rel HOME) + joint_vel(14 entity order) + last_action(14) + roll_phase_command(13)`。
- `roll_phase_command`（占 command 13 槽）：前 10 槽为 `phase_idx=min(step//8,9)` one-hot；第 10 槽为 6 s 周期归一化时间 `phase=(t mod 6)/6`；第 11 槽=1，第 12 槽=0；episode 开始 phase=0。
- 动作 14 维：官方顺序 `[l_hip_yaw,l_hip_roll,l_hip_pitch,l_calf,neck_pitch,head_pitch,head_yaw,head_roll,r_hip_yaw,r_hip_roll,r_hip_pitch,r_calf] + [l_ankle,r_ankle]`；`q_target = HOME + 0.5·a`，轮速 `ω_target = 20·a`（建议部署限幅 ±20 rad/s）。
- 任务训练/评估采用名义环境（DR、动作延迟 16–30 ms、观测噪声均关闭），真机需按部署契约重新标定踝速/同步带与时延。

## 验证结果（名义任务环境，直立 0° HOME 起始，295 步）
4 个 reset seed（1 / 2 / 777 / 20261216）× 32 env：
- 前滚完成 `roll360 = 1.00`（全部 seed，max_accum≈368°`，头部平顶过顶 lock）
- 末段站姿（最后 50 步四轮站立占比 >0.8）0.88 / 0.88 / 0.88 / 0.94
- 末段平均高度 0.211 / 0.207 / 0.208 / 0.215 m（HOME 0.2196），平均倾角 11.8 / 13.1 / 12.7 / 8.0°，末段收敛到 h≈0.22 m, tilt≈3–6°
- 参考单机视频：`logs/reference/cyberduck_roll_final.mp4`；逐帧 PNG（296 帧）：`logs/reference/cyberduck_roll_final_frames/`

## 已知限制
- 当前为名义环境模型；尚未加回 DR/动作延迟/观测噪声与真机验证。
- 模型内部是“前滚策略 + 站姿收尾策略 + 可观测门控”，对外仍是标准 59→14 ONNX；前滚段与收尾策略分别来自 `round_2.pt` 与 `model_1499.pt`。
- 轨迹在翻滚段对扰动敏感；建议部署时保留倾角/轮速/急停保护。

## 预览视频

- [preview.mp4](preview.mp4)（对应 `logs/reference/cyberduck_roll_final.mp4`）

# CyberDuck 相位门控 PPO 模型 v3 说明（特殊模型记录）

## 背景
前滚任务有两个难点：
1. 前滚轨迹对动作非常敏感，动作误差约 0.03 就可能导致滚转轴偏航/发散；
2. v2 PPO 模型翻滚结束后会停在一个折叠蹲姿的局部最优（关节偏离 HOME，但持续输出非零保持动作），而把动作置零即可回到四轮 HOME。

单 MLP 端到端 PPO 联合优化在这两个吸引子之间收敛很慢/不稳定，因此在 v3 中先采用一个**相位门控的三分支 PPO 专家混合策略**作为可用的特殊模型，同时继续训练单一宽 MLP PPO。

## 模型结构（v3）
输入/输出仍保持任务统一的 59→14 契约：

| 相位（hat step 解码） | 分支 | 来源 |
| --- | --- | --- |
| step < 32 | 早期翻滚分支 | PPO v1 `model_7250` 与 PPO v2 `model_7600` 的 0.3/0.7 权重 soup |
| 32 ≤ step < 82 | 主翻滚/落地过渡分支 | PPO v2 `model_7600` |
| step ≥ 82（含 step≥120 相位饱和） | 恢复/四轮 HOME 分支 | 在 soup+v2 后翻滚快照上继续 PPO 动作最小化训练的 recovery 分支 |

门控在 ONNX 内部由 13 维 hat phase command 计算：
```
u = sum(obs[46:59] * linspace(0, 1, 13))
step_est = u * 120
action = early(obs)  if step_est < 32
         main(obs)   elif step_est < 82
         rec(obs)    otherwise
```
三个分支分别保留 PPO 训练的 observation normalizer；每个分支都是状态反馈神经网络策略，没有开环动作表，也没有监督蒸馏 loss。

## Nominal MuJoCo 验证（16 envs × seeds 1/2/3，295 steps）
- strict head-pivot roll ok = 1.00
- aligned theta max ≈ 381°
- min sagittal align = 0.96（v2 0.92）
- 峰值 yaw 漂移 ≈ 14–15°（v2 19–20°，左偏改善）
- head-top contact steps ≈ 8.9，forbidden torso contact = 0
- final h ≈ 0.217 m，up_z = 1.00，四轮接触 = 1.00，pose MSE ≈ 2e-4

## 部署包
- `deploy/cyberduck_roll_ppo_v3/`
  - `policy.onnx` + `policy.onnx.data`：单输入单输出 ONNX（内部相位门控）
  - `policy_ppo.pt`：三分支权重 bundle
  - `cyberduck_roll_policy.py`：59 维 obs 构造与 runner
  - `contract.json` / `README.md`：完整契约、来源、指标与限制
- `cyberduck` 仓库已有本地 commit `0a32d4a`（未 push）
- 视频：`logs/reference/cyberduck_roll_ppo_v3.mp4`（cyberduck 仓库 `videos/roll/cyberduck_roll_ppo_v3.mp4`）

## 单 MLP 长训计划
为了最终交付单一标准 MLP PPO 模型，当前进行：
- 单 MLP：59→1024→512→256→14（约 3.7× 参数容量）
- 从 PPO v2 扩宽初始化，初始前向输出与 v2 完全一致
- 10,000 iterations，512 envs × 24 steps，PPO fixed lr，gamma=0/lam=0，value_coef=1，entropy=0.002
- 奖励：`CyberDuckRollHybridTeacherAnchorReward`（权重 200，按 hat phase 选择三分支冻结 PPO 教师动作，返回 -RMS(action_error)）+ `roulade_post_completion_action`（权重 -100）
- handoff 快照混合 0.5，nominal 模式（关闭 DR/观测噪声/动作延迟）
- 训练日志与评估由 `logs/rsl_rl_ppo/CyberDuckRollFlat/` 与 `/tmp/cyberduck_eval/` 下的 watcher 记录；如该单 MLP 达标，将以它替换部署包中的门控模型。

## 单 MLP 长训阶段诊断（2026-12-19）
对宽单 MLP（59→1024→512→256→14，从 PPO v2 扩宽初始化）做了多组 PPO 续训试验：
- 混合重置（canonical + soupv2 handoff）下，dense hybrid-teacher anchor 与 post-completion action penalty 存在共享隐层竞争：handoff/恢复阶段梯度会改变隐层特征，进而扰动对动作高度敏感的翻滚轨迹。
- 观察到多组实验在约 150–200 iteration 出现策略崩塌（roll yaw 偏转、recovery 动作重新变大），降低 lr、固定动作 std、改标准 gamma/lam、仅训练翻滚相位 anchor 均未能稳定满足“严格翻滚 + 四轮 HOME”双目标。
- 中间单 MLP checkpoint 记录：
  - `2026-12-19_16-52-37_mujoco/model_150.pt`：postroll `home_success=0.97`、`h=0.214/upz=0.97/wheels=0.98/pe=3e-4`；canonical roll `maxth=311`（未达 330° 严格门槛）。
  - `2026-12-19_16-59-00_mujoco/model_50.pt`：postroll `home_success=0.97`；canonical roll `maxth=322, align=0.93`（仍差约 8°）。
  - `2026-12-19_17-11-54_mujoco/model_100.pt`：canonical roll `ok=1.00, maxth=369, align=0.87`；但 postroll 未恢复 HOME（动作 RMS 0.427）。
- 因此目前**唯一完整通过严格前滚 + 四轮 HOME 恢复验证的部署模型仍是 v3 相位门控 PPO 模型**；单 MLP 长训尚未收敛到可交付状态，中间 checkpoint 未作为最终模型替换部署包。

## 配置恢复
训练实验临时修改的 `src/unilab/conf/ppo/task/cyberduck_roll_flat/base.yaml` 已恢复为 clean 配置，`tests/envs/locomotion/cyberduck/test_roll_cfg.py` 通过（3 passed, 1 deselected）。

## 单 MLP 突破：residual-block PPO（2026-12-19 18:16 run）
最终采用训练策略调整解决了单 MLP 的共享隐层干扰问题：
- 在 widen 后的单 MLP `[1024,512,256]` 中，**冻结原 PPO v2 子网络的旧隐层/旧输出块**（逐元素保持不变），初始前向与 v2 完全一致；
- 只训练新增 residual blocks；这使恢复阶段梯度不能破坏 v2 翻滚特征通路；
- PPO 仍在环境内通过 `CyberDuckRollHybridTeacherAnchorReward`（weight 200）与 `roulade_post_completion_action`（weight -100）训练，非监督蒸馏。
- 训练任务：`logs/rsl_rl_ppo/CyberDuckRollFlat/2026-12-19_18-16-49_mujoco/`，日志 `/tmp/cyberduck_eval/ppo_mixed_stage109b_residual.log`，10,000 iterations 长跑进行中。

单 MLP 10,000 iter 长训已完成；最终选用 `model_9999.pt`（部署包 `deploy/cyberduck_roll_ppo_single/`）。首个完整通过验证的 checkpoint 为 `model_1150.pt`，最终 `model_9999` 指标：
- 严格前滚 seeds1/2/3：`ok=1.00`, `maxth=383°`, `align=0.95`, `forb=0`, `low=0`
- final 四轮 HOME：`h=0.217 m`, `upz=1.00`, `wheels=1.00`, `pose MSE=0.0002`
- 矢状面：`max_lat_tilt=7.5°`, `max_yaw_err=16.2°`, `max_lat_disp=0.042 m`
- postroll soupv2 64 envs：`home_success=0.98`, `h=0.216`, `upz=0.99`, `wheels=0.99`, `pe=0.0002`, `|a|=0.005`
- ONNX parity `7.6e-6`，ONNX 闭环 nominal 与 PyTorch 一致（ok=1.00, maxth=382°, align=0.95）
- 10,000 iter 已完成（8h06m）；model_300 起进入稳定区，最终 model_9999 通过全部指标；视频已更新为最终模型。

# SuperMimic 10h 大配置训练与评估问题记录（2026-12-21）

本文记录 pi_plus 上 SuperMimic 2048-env 长训（约 9 小时）的最终评估结果、已观察到的
问题和后续排查方向，便于继续训练或调整奖励/课程时对照。

## 1. 运行与产物

- Run 目录：`logs/supermimic/PiPlusSuperMimic/2026-12-21_12-46-46_optimized_big_2048_mujoco/`
- 配置要点：
  - `num_envs=2048`，`iterations=12000`，`horizon=32`，`z_dim=32`
  - world model `1024×3`，policy `2048/1024/512/256`，critic `256/128`
  - `wm_window=16`，`wm_batches=8×512`，`pi_batch=1024`，`critic_epochs=3`，`critic_minibatches=4`
  - `lr=1e-4`，`lr_decay_iters=12000`，`max_episode_steps=2000`，`env.max_episode_seconds=40`
  - 本机 Apple M4 16GB / MPS，`amp=none`，`compile=false`，Adam
- 训练：2026-12-21 12:46:46 启动，21:51:01 正常结束（`train_exit=0`），约 9.07 小时，
  最终 iteration 12000，sim steps 约 61.47M。
- 自动评估：21:51:45 完成（`eval_exit=0`），使用 `last.pt` / `ckpt_012000.pt`；
  评估结果保存在同目录 `eval_after_run.json`，中间 `ckpt_007000.pt` 的手动评估保存在
  `eval_ckpt_007000.json`。

## 2. 最终评估结果

| 指标 | 最终 ckpt_012000 | ckpt_007000 | 旧 512 配置最佳 ckpt_4000 |
|---|---:|---:|---:|
| `norm_return` | **0.5490** | 0.5459 | 0.5420 |
| `norm_return_framew` | **0.5140** | 0.5141 | 0.5031 |
| 失败片段数 | **14 / 117** | 14 / 117 | 19 / 117 |

### 分动作类别（最终检查点）

| 类别 | 平均分 | 相比 7000 步 |
|---|---:|---:|
| turn | 0.751 | +0.031 |
| kick | 0.749 | -0.071 |
| kungfu | 0.709 | +0.034 |
| dance | 0.632 | +0.003 |
| aiming | 0.597 | +0.027 |
| walk | 0.594 | -0.024 |
| push | 0.565 | -0.009 |
| jump | 0.538 | +0.026 |
| fight | 0.497 | +0.036 |
| run/sprint | 0.467 | -0.013 |
| obstacle | 0.457 | +0.020 |
| fall/ground | 0.456 | +0.004 |
| multiAction | 0.312 | -0.006 |

### 失败片段（14 个）

- `runfast_60s`
- `lafan1_walk1_subject1`
- `lafan1_fallAndGetUp1_subject5`
- `lafan1_fallAndGetUp2_subject2`
- `lafan1_fallAndGetUp2_subject3`
- `lafan1_multipleActions1_subject1`
- `lafan1_multipleActions1_subject2`
- `lafan1_multipleActions1_subject3`
- `lafan1_obstacles1_subject1`
- `lafan1_obstacles2_subject5`
- `lafan1_obstacles3_subject4`
- `lafan1_obstacles4_subject2`
- `lafan1_obstacles6_subject1`
- `lafan1_obstacles6_subject4`

最低分片段：`lafan1_multipleActions1_subject3=0.149`、`lafan1_obstacles1_subject1=0.154`、
`lafan1_multipleActions1_subject1=0.176`、`lafan1_fallAndGetUp1_subject5=0.190`、
`lafan1_obstacles3_subject4=0.198`。最高分片段：`bm_goal=0.823`、`stand=0.822`、
`bm_dance1_subject2=0.778`、`turn_right=0.773`、`left_move=0.773`。

## 3. 已记录的问题

### 问题 1：后期进入平台期，继续训练收益很小

7000 步到 12000 步 `norm_return` 仅从 0.5459 升到 0.5490（+0.003），
`norm_return_framew` 从 0.5141 变为 0.5140，基本持平。最终模型相比旧 512 配置
仅提升约 +0.007 norm_return，但失败片段从 19 降到 14。

### 问题 2：后期出现片段回退与失败集合变化

- `runfast_60s`：0.618 → **0.361**，从非失败变为失败
- `lafan1_walk1_subject1`：0.602 → **0.432**，变为失败
- `lafan1_walk3_subject4`：0.598 → **0.435**
- kick 类别均值：0.820 → **0.749**
- 同时 `fightAndSports1_subject4`、`ground2_subject3` 不再失败，说明后期训练在
  不同片段间发生能力权衡，而不是全面提升。

### 问题 3：难点类别长期偏弱

- `multiAction` 均值 0.312，4 段中 3 段失败
- `obstacle` 均值 0.457，17 段中 6 段失败
- `fall/ground` 均值 0.456，11 段中 3 段失败
- `run/sprint` 均值 0.467，且 `runfast_60s` 回退
- `fight` 均值 0.497

这些片段共同特征是动作切换频繁、地形/障碍复杂、跌倒/起身阶段长或对参考跟踪
精度要求高，当前统一采样和奖励权重下容易被简单片段主导。

### 问题 4：`ep_ret_norm` 训练日志与 `sim_rew` 方向不一致，需要审计

训练日志后期 `ep_ret_norm` 变为负值（12000 步约 -0.386），但同一时刻
`sim_rew≈0.50` 保持正值，`term_frac` 从 0.878 降到 0.073、`ep_len` 升到约 369。
目前推测与以下因素有关，但尚未定位为 bug 还是统计口径现象：

1. 训练 episode 会在参考动作片段末尾 clip 边界结束，完成 episode 的平均
   长度和片段组成随时间变化；
2. 奖励包含跟踪奖励与 `action_rate`、`joint_limit` 等负惩罚，长 episode 的累计
   惩罚与短 episode 差异可能导致按 episode 平均和按 step 平均符号不一致；
3. 训练日志对 `ep_ret_norm` 使用 done 样本均值，可能与全环境 step 均值存在选择偏差。

在未完成审计前，不应把 `ep_ret_norm` 单独作为策略质量指标，应以确定性全库评估
`norm_return` / `norm_return_framew` 和失败片段为准。

### 问题 5：缺少训练过程中的定期全库评估

本次训练仅在 7000 步手动评估一次、12000 步结束后自动评估一次，没有按固定间隔
保存最佳评估检查点。由于 7000→12000 存在片段回退，最终 `last.pt` 不一定是在
所有动作上综合最优的检查点；目前看 7000 步和 12000 步整体接近、各有擅长的类别。

### 问题 6：本地硬件限制对实验设计的影响

- 本机为 Apple M4 16GB，无 CUDA，只能使用 MPS/Adam；Muon 在 MPS 上不可用；
- 2048 env × 12000 iter 约需 9 小时，限制了更大网络、更长训练和更多组消融；
- `tests/tasks/test_supermimic_pi_plus.py` 与 `test_ufo_pi_plus.py` 的本地 smoke
  使用 CPU/MPS 小配置，完整性能结论仍需 Linux CUDA 配置验证。

## 4. 后续建议

1. **针对弱片段做课程/采样修正**：提高 `multiAction`、`obstacle`、
   `fallAndGetUp`、`run/sprint` 片段的起始 bin 采样概率，或在失败 bin 上做 frontier
   curriculum；避免简单片段主导训练。
2. **训练中周期性评估**：每 1000–2000 步保存 checkpoint 并跑一次确定性全库评估，
   记录每个 clip 的分数并自动保存最佳检查点，避免后期回退丢失早期能力。
3. **审计 `ep_ret_norm`**：用一个小 episode 集合打印逐 step 奖励、`action_rate`、
   `joint_limit`、episode 结束原因与 `ep_ret_norm`，对齐 step 均值与 episode 均值
   的口径；确认是否存在 done 掩码/长度归一化问题。
4. **奖励/正则复核**：检查长 episode 中 `action_rate`、`joint_limit` 等惩罚项是否
   压制了跟踪奖励；必要时对负惩罚做权重退火或更细的 per-term 诊断。
5. **模型/容量消融**：在 CUDA 上对比更大/更小 world model、不同 `wm_window`/`pi_batch`
   与 world-model 更新比例，确认 2048 配置的平台期是否来自 WM 容量或更新比例。
6. **对比 checkpoint**：目前可优先比较 `ckpt_007000.pt`、`ckpt_010000.pt`、
   `ckpt_012000.pt` 的分 clip 结果，选取在弱类别上更均衡的版本用于下一轮 warmstart。

# CyberDuck 部署包索引

每个部署目录内都带有对应的预览视频，可直接点击查看效果，再进入各目录阅读
`README.md` / `contract.json` 查看接口、限位与安全说明。

## 前滚（Forward Roll）

| 部署包 | 说明 | 预览视频 |
|---|---|---|
| `cyberduck_roll_policy_v1/` | 早期训练的前滚策略 v1 | [preview.mp4](cyberduck_roll_policy_v1/preview.mp4) |
| `cyberduck_roll_ppo_v1/` | PPO 前滚策略 v1 | [preview.mp4](cyberduck_roll_ppo_v1/preview.mp4) |
| `cyberduck_roll_ppo_v2/` | PPO 前滚策略 v2（landing continuation） | [preview.mp4](cyberduck_roll_ppo_v2/preview.mp4) |
| `cyberduck_roll_ppo_v3/` | 三阶段门控 PPO 混合前滚策略 v3 | [preview.mp4](cyberduck_roll_ppo_v3/preview.mp4) |
| `cyberduck_roll_ppo_single/` | 单 MLP PPO 前滚策略 | [preview.mp4](cyberduck_roll_ppo_single/preview.mp4) |
| `cyberduck_roll_v1/` | 早期前滚部署包 v1（历史模型，详见 README 撤回说明） | [preview.mp4](cyberduck_roll_v1/preview.mp4) |
| `cyberduck_roll_v2/` | 平滑前滚部署包 v2 | [preview.mp4](cyberduck_roll_v2/preview.mp4) |
| `cyberduck_roll_v3/` | 平滑前滚部署包 v3 | [preview.mp4](cyberduck_roll_v3/preview.mp4) |
| `cyberduck_roll_v4/` | 平滑前滚部署包 v4 | [preview.mp4](cyberduck_roll_v4/preview.mp4) |
| `cyberduck_roll_v5/` | 头顶支点前滚部署包 v5 | [preview.mp4](cyberduck_roll_v5/preview.mp4) |
| `cyberduck_roll_v6/` | 平滑头顶支点前滚部署包 v6（当前推荐） | [preview.mp4](cyberduck_roll_v6/preview.mp4) |

## 侧向移动（Side-Step）

| 部署包 | 说明 | 预览视频 |
|---|---|---|
| `cyberduck_side_step_v1/` | 侧移基础策略（`vy_cmd=+0.04` 正视） | [preview.mp4](cyberduck_side_step_v1/preview.mp4) |
| `cyberduck_side_step_v2/` | 对称校准模型 | [preview.mp4](cyberduck_side_step_v2/preview.mp4) |
| `cyberduck_side_step_v3/` | 对称抬腿修正模型 | [preview.mp4](cyberduck_side_step_v3/preview.mp4) |
| `cyberduck_side_step_v4/` | v1 合格步态 + 零指令门控（非零指令输出同 v1，预览复用 v1 正视视频） | [preview.mp4](cyberduck_side_step_v4/preview.mp4) |
| `cyberduck_side_step_v5/` | v1 门控 + 轮差偏航修剪 | [preview.mp4](cyberduck_side_step_v5/preview.mp4) / [正视](cyberduck_side_step_v5/preview_front.mp4) |
| `cyberduck_side_step_v6/` | 残差块 PPO 微调 hip_yaw/航向偏置（当前推荐） | [preview.mp4](cyberduck_side_step_v6/preview.mp4) / [正视](cyberduck_side_step_v6/preview_front.mp4) |

## 跌倒自启站立（StandUp）

| 部署包 | 说明 | 预览视频 |
|---|---|---|
| `cyberduck_standup_v1/` | 恢复策略 + 站姿策略 + 倾角门控的混合 ONNX | [preview.mp4](cyberduck_standup_v1/preview.mp4)（俯卧默认） / [仰卧](cyberduck_standup_v1/preview_supine.mp4) / [左侧卧](cyberduck_standup_v1/preview_sideL.mp4) / [右侧卧](cyberduck_standup_v1/preview_sideR.mp4) |

## 归档压缩包

`cyberduck_roll_v1.zip`、`cyberduck_side_step_v1.zip`、`cyberduck_side_step_v1 2.zip`、
`cyberduck_standup_v1.zip` 为对应 v1 部署包的压缩归档，也已包含 `preview.mp4`。

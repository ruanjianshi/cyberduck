# UniLab 看板同步入口

AI 修改本项目时，必须保持以下层级：

`Robot → Task Family → Task → Variant → Revision → Run → Checkpoint → Evaluation/Release`

规则：

1. 代码、Registry 和 Hydra YAML 是行为的唯一事实源；不要把奖励权重或参数复制到 manifest。
2. `manifest.json` 只维护机器人/任务的名称、类型、目标和阶段，并必须通过 `manifest.schema.json`。
3. 新能力建立 Task；同一能力的算法比较、奖励调优、硬件约束和问题修复建立不同 Variant。
4. 每次修改建立不可变 Revision，记录修改路径、理由、预期效果和风险。
5. 每次训练使用新 Run 目录；禁止覆盖历史 Run 和 checkpoint。
6. 续训记录来源 checkpoint 和兼容性；观测、动作或网络维度变化时不得直接续训。
7. 中间 checkpoint 可以成为最佳模型；必须追加 Evaluation 后再标记 Candidate/Approved/Rejected。
8. 探索结束后冻结 Recipe/Release，保证下次能够直接复现。

Variant、Revision、Checkpoint 标记和 Evaluation 必须通过 UniLab Studio API 追加，禁止直接编辑 Studio 的 `state/studio.json`。

完整解释和适配其他项目的规范位于 UniLab Studio 的 `docs/DASHBOARD_SYNC_PROTOCOL.md`。

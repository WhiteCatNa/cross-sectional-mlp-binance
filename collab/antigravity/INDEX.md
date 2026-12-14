# Antigravity 评审归档（只读、怀疑式）

权威原始文件在 `roles/sharpe22_collaboration_20261114/` 与 `roles/forward_oos_20261114/`；
本目录是可直接引用/索引的快照，逐份带 `record.json`（含来源路径、sha256、conversation id）。

| 时间 | 主题 | 结论（一句话） | 目录 |
|---|---|---|---|
| 2026-11-14 20:07 | 优化报告首轮只读审查 | 该次答复只是开工说明（291 字），无实质结论；实质审查见下一行 | `reviews/20261114_2007_report_review/` |
| 2026-11-14 20:11 | 证据追问与下一轮机制候选 | 核对了缓存与账务口径；**1.865 不能直接验收**；给出下一轮"预注册单一机制"候选与验收/失败条件；勘误若干表述 | `reviews/20261114_2011_evidence_followup/` |
| 2026-11-14 20:26 | 截面权重实现评审 | 在只读约束下创建了 `horizon_ic_01/weights.py` 与测试，未改冻结协议 | `reviews/20261114_2026_weights_review/` |
| 2026-11-14 20:47 | `horizon_ic_01/run.py` 代码审查 | **未发现 P1 级前视/账务缺陷**；1 项低风险提醒（冻结源码加载与工作树隔离） | `reviews/20261114_2047_runner_review/` |
| 2026-11-14 21:15 | width16 vs width32 分散度 | 打分相关 0.792 不足以推出 50/50 融合提升净夏普；内验证 IC：width16 0.0176 > blend 0.0145 > width32 0.0047；**证据不足，反对升格** | `reviews/20261114_2115_width_diversity/` |
| 2026-11-14 22:23 | 风险估计器实现审查 | 发现 2 个确定性缺陷（`ex_ante_vol=NaN` 静默绕过 C0 复现门禁；全缺失时 `allow_nan=False` 序列化崩溃），修复后 21 条契约测试通过 | `reviews/20261114_2223_risk_estimator_01/` |
| 2026-11-14 22:40 | 前向 74 天窗口的可采信边界 | 74 天只能发现"管线/信号整体崩坏"，**不能证明** 2.2 达标（年化夏普标准误约 2.2）；Iter7/8 **candidate-only**；最小可辩护下一步＝用冻结预测做一次性全周期配对自举 | `reviews/20261114_2240_admissibility/` |

## 与之配套的决策留档

- `roles/sharpe22_collaboration_20261114/width_diversity_decision.json`：接受/修正了 width_diversity 评审的三条要点，明确"不升格、不调权重"。
- `roles/sharpe22_collaboration_20261114/risk_estimator_01/review_decisions.json`：逐条记录"已接受并修复/澄清/额外修复"，附最终源码哈希与 21 条测试。
- `roles/forward_oos_20261114/COORDINATION.md`：本轮的证据分层裁决（Iter7/8 仅候选、width32 是唯一干净对照、74 天窗口定位）。

## 引用格式

引用 Antigravity 的结论时请带上：`conversation id` + `response sha256`（都在各目录 `record.json` 里），
例如：`44acac97-…` / `1172424d…`。不要改写它的原话后再当作证据。

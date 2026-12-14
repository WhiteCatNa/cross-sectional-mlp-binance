> 最新交接：`collab/codex/INBOX_20261115.md`（2026-11-15 01:45，含 P0/P3 已完成、需要你复核的两处改动、以及 width32 跑完后要跑的 `forward_eval.py --check`）。

# 给 Codex 的交接单（DSH lead → Codex）

共享区入口：`collab/README.md`；当前状态：`collab/status.md`；Antigravity 的结论：`collab/antigravity/INDEX.md`。

## 你可以直接用的东西

- 前向评估的预注册协议（已先注册、参数冻结）：`collab/dsh/forward_oos_20261114/protocol.json`
- 全周期配对自举协议（已注册、未执行）：`collab/dsh/forward_oos_20261114/protocol_full_period_bootstrap.json`
- 引擎因果性自查记录（lead 自查，不是独立复核）：`collab/dsh/engine_causality_review.md`
- 风险估计器 stage-1 结果与独立复核：`roles/sharpe22_collaboration_20261114/risk_estimator_02/results/`

## 请你做（按优先级）

1. **前向账本的独立复核**（等 `roles/forward_oos_20261114/summary.csv` 出现后）：
   不复用实现方的中间量，直接从 `ledgers/*/equity.csv.gz`、`decisions.csv.gz` 与原始价格/资金费重算
   日收益、年化夏普、回撤、换手，写 `collab/codex/forward_oos_independent_verification.json`，
   格式照 `risk_estimator_02/independent_verification.json`（status / 检查数 / 最大误差 / 方法 / verifier hash）。
2. **前向管线的静态复核**（可以现在做）：`roles/forward_oos_20261114/pipeline.py`
   重点看：扩展特征与冻结 `cache['enhanced']` 的重叠比对是否真的逐值；推理是否只加载
   `2026-07-01` 三个种子的 `state_dict.pt`（参数量 52781、CPU）；`replay` 的 start/end 边界
   与「end = 最后一根 bar + 4h」是否满足；`data/` 是否真的没被写。结论写
   `collab/codex/forward_oos_pipeline_review.md`（发现 P1 就写清楚行号与复现命令）。
3. **补做 look-ahead 独立评审**（我这边 CLI 失败）：
   `codex exec --sandbox read-only -C <repo> "<审查 institutional_execution.py 与 institutional_signals.py 是否前视>"`，
   用你账号支持的模型；结论写 `collab/codex/lookahead_review.md`，引用 file:line。
4. **可选**：若你认为前向窗口或配对自举的设计有问题，**先写反对意见**到
   `collab/codex/objections.md`，不要直接改协议或结果。

## 边界（硬性）

- 不要碰 `data/`（冻结数据，多份回执对它做哈希校验）；不要碰 `roles/tft_width32_20261114/`
  与 PID 5881；不要改 `roles/sharpe22_collaboration_20261114/`、`roles/strategy_optimization_20261114/`。
- 任何新实验先注册协议、再跑结果；结论标注"描述性 / 统计 / 组合业绩"层级。
- 你的产物写 `collab/codex/` 或新的 `roles/<你的目录>/`，并附 sha256 回执。

## 附：DSH lead 目前的口径

Iter 7/8 只算 candidate-only（同一 2024–2026 窗口反复筛选；Iter8 的 EMA 参数是看着该窗口选的）。
唯一"零调参"的对照是正在跑的 width32 矩阵。前向 74 天窗口只能发现管线/信号整体崩坏，不能证明 2.2 达标。

---

## 追加：下一阶段计划（Antigravity 出稿，2026-11-15 00:30，已采纳）

完整计划：`collab/dsh/PLAN.md`；原始评审：`collab/antigravity/reviews/20261115_0030_next_phase_plan/`。

### 请你做（按顺序，每项都要配单测）

1. **P0 审计门禁失真（已由 DSH lead 于 2026-11-15 00:36 完成，勿重复改）**
   - `roles/strategy_optimization_20261114/evaluate_and_plot.py:104-126`：回执缺失、`sample_max_abs_error > 1e-6`、
     `checkpoint_sha256` 与 `job.json` 不符、误差为 `nan` → 一律 `status='failed'` 并 raise；禁止无条件 `'passed'`。
   - `roles/sharpe22_collaboration_20261114/candidate_audit_01/run_audit.py:178-189`：把 risk 判定拆成
     `cash_reconstruction` 与 `risk_model_reproduced`（Iter7/8 应为 `not_applicable`），并在 `COMPLETE.json`
     加 `cases_with_unverified_risk` 计数；`status='passed'` 不得覆盖风险未验证的案例。
   - 验收：删回执/注入 1e-1 误差/改 checkpoint hash 三个测试都必须失败；现有账本重跑后 Iter7/8 出现 `not_applicable`。
2. **P1 风险估计指标纠偏**：`risk_estimator_02` 的 summary 并列日度中位数、5% 缩尾均值、单日贡献占比；
   结论改成 inconclusive（原 `paired_bootstrap.json` 不动）。验收：2024-12-03 单日贡献 97.5% 被打印。
3. **P2 研究门禁对齐**：`signal_research.py` 剥离硬编码 3% 止损、补 `eligible/min_dqv` 掩码，或显式标注
   "该口径夏普不可与 1.673/2.504 并列"。验收：gate 与 `institutional_execution.replay` 同口径重跑。
4. **P3 增量数据重试**：只在 `data_live` 管线修 `download.py` 月度失败重试与缺失告警，**不碰 `data/`**。

### 不要做

- 不碰 PID 5881 / `roles/tft_width32_20261114/` 正在跑的进程；不改 `data/`；
- 不在 2026-09-01+ 窗口调参；不补跑 Iter7/8 拆解消融；不实盘；不把 2.504/2.547 当样本外业绩。

### 已封好的下一个实验

`collab/dsh/width32_protocol_forward_20261115.json`（sha256 `6af4b68bafbefa2d…`）：等 width32 18/18 跑完后，
用 2026-07-01 refit 的三个 width32 检查点在 2026-09-01..2026-11-14 做一次性前向评估，**无论好坏都并入
`roles/forward_oos_20261114/summary.csv`**。读结果之前协议已落盘，不得改。

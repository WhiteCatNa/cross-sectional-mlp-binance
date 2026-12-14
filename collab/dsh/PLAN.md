# 下一阶段计划（Antigravity 出稿，DSH lead 采纳并落地）

来源：Antigravity 只读评审，conversation `3938c2b1-b983-4231-bd2f-5b53995c1cdc`，
response sha256 `e9730e084604b5991d3ff7fdd1bcfa4e5c9e4bb1b5117d82b3cdd30a7c2a6fb3`。
请求与原文：`roles/code_audit_20261114/antigravity_plan_{request,response}.txt`；机器可读回执：同目录 `antigravity_plan_record.json`。
本文件只做"采纳 + 落成可执行项"，不改它的结论。

## A. 修复优先级（按"保护研究结论"排序，不按代码美观）

| 序 | 事项 | 具体改动 | 验收 | 负责人 |
|---|---|---|---|---|
| P0 ✅ 已完成 2026-11-15 00:36（`roles/code_audit_20261114/P0_audit_gate_fix.json`，5 条单测通过，真实数据严格模式 18/18 通过） | ① `roles/strategy_optimization_20261114/evaluate_and_plot.py:104-126`：回执缺失/误差>1e-6/checkpoint hash 不符 → 置 `status='failed'` 并 raise，`nan` 视为失败；② `roles/sharpe22_collaboration_20261114/candidate_audit_01/run_audit.py:178-189`：把 risk 判定拆成 `cash_reconstruction` 与 `risk_model_reproduced`（`not_applicable` 对 Iter7/8），禁止全案例无脑 `passed` | 两组新单测：删回执→失败；注入 1e-1 误差→失败；Iter7/8 案例出现 `risk_model_reproduced: not_applicable` | Codex / DSH |
| P1 ✅ 稳健性已补（2026-11-15 00:41，`roles/risk_estimator_robustness_20261115/REPORT.md`；不改原实现，结论 inconclusive） | `risk_estimator_02` 报告并列 **日度中位数、5% 缩尾均值、单日贡献占比**；把结论从"C3 损失更低"改为 inconclusive；保留原 `paired_bootstrap.json` 不动 | 新字段进入 summary；2024-12-03 单日贡献占比明确打印（复算 97.5%） | Codex |
| P2 ✅ 2026-11-15 01:50（止损开关 + 标注；`roles/code_audit_20261114/P2_stop_loss_alignment.json`，13 条测试通过；资格掩码仍缺，标注仍为不可比） | 原：已加“不可比”标注 00:55（`signal_research.annotate_engine`，每个指标带 engine_provenance；未改历史数字，口径对齐留待 width32 后） | `signal_research.py` 剥离硬编码 3% 止损、补 `eligible/min_dqv` 掩码；或明确标注"该口径夏普不可与 1.673/2.504 并列" | 新跑一次 gate，与 `institutional_execution.replay` 同口径（无止损、有资格掩码） | Codex |
| P3 ✅ 已完成 2026-11-15 00:44（`roles/code_audit_20261114/P3_data_retry_fix.json`，5 条单测通过；只改 data_live 管线） | 只在 `data_live` 增量管线修 `download.py` 月度失败重试 + 缺失告警；**不碰 `data/`** | 人为制造 404 的测试：重试 3 次并记录 `missing_months` | Codex |

## B. 只标注、不改代码/数据（保护冻结账本可比性）

1. **窗口重叠**：在报告与 `collab/status.md` 明确写"2024 子窗 = continuous 前 2196 bars"，"全子窗口 ≥2.20" 是 1 段数据切 3 刀；Iter1~8 全部 candidate-only。
2. **归因混杂**：Iter8 同时改 `vol_halflife`(15→None) 与双尺度 EMA；Iter6a 实际改 `neural_fraction` 0.60→0.55。写勘误，不重跑拆解。
3. **`data/` 缺 634 根**：不重下、不回填（主区间只缺 4 根），保持哈希可比；只在文档里记录根因（`download.py:65` 不重试）。
4. **Horizon-IC 权重**：标注近似均匀、跨步极差 0.0029 ≪ 种子 sd 0.0137、功效趋零；不改权重逻辑。

## C. 下一个唯一可辩护实验（已按 Antigravity 意见改成"先封协议、后读结果"）

1. **等 width32 18 任务矩阵跑完**（当前 14/18），全程不干预 PID 5881。
2. **封协议**：在读取 width32 汇总之前，先落盘 `roles/tft_width32_20261114/protocol_forward_20261115.json`，
   写明：只把 width32 冻结模型用于 2026-09-01..2026-11-14 的 74 个决策日；指标口径、成本 1x/2x、
   与现有三条前向结果并列报告；**无论结果好坏都要报告**（防止"只在好看时汇报"）。签发 sha256。
3. **一次性前向评估**，验收条件：
   - (a) 修复后的审计门禁 100% 通过（P0 完成）；
   - (b) 2024-2026 主窗口上 width32 跨种子均值不低于 width16 基线，且剔除单日极值后风险收益不恶化；
   - (c) 74 天窗口 rank IC > 0，且净夏普好于当前冻结组（−2.70 ~ −1.97），无管线崩坏。
4. **失败条件**：主窗口未跑赢基线，或前向 IC ≤ 0 / 分位多空继续倒挂 → 正式记录"扩容到 width32 不能挽救横截面信号衰减"，
   当前架构迭代封存，不再在 2024-2026 上做新变体。

## D. 明确不做

1. 不碰 PID 5881 与 `roles/tft_width32_20261114/` 正在跑的进程/文件。
2. 不改 `data/` 任何字节。
3. 不在 2026-09-01+ 窗口上调参、加特征、补止损、事后筛选（不把 −1.97 调成正值）。
4. 不补跑 Iter7/Iter8 的拆解消融（历史混杂、无样本外价值）。
5. 不重复训练已有基线、不实盘下单、不把 2.504/2.547 写成样本外业绩。

## 与既有计划的关系

- 原"全周期配对自举"协议（`roles/forward_oos_20261114/protocol_full_period_bootstrap.json`）**暂停**：
  Antigravity 认为在 −2.0 的前向结果与已识别的选择偏差下，它只会给一个已知答案加精度；保留协议，不执行。
- 前向 74 天窗口**不再二次使用**于任何新配置，唯一例外是 C 节里预先封好的 width32 一次性评估。

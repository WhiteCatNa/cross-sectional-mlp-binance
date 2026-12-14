# 引擎因果性复核（DSH lead 自己读代码，2026-11-14）

对象：`institutional_execution.py` 中 Iter 6b–8 新增/改动的函数，以及它们在
`roles/strategy_optimization_20261114/evaluate_and_plot.py` 里的调用方式。
目的：确认 2.504/2.547 不是在回测里"看到了未来"得来的。

## 逐函数

| 函数 | 数据来源 | 结论 |
|---|---|---|
| `causal_score_ema(scores, alpha, index, start)` | 只按 00:00Z 决策 bar 递推；`state` 只由过去 bar 更新；起点前不累积 | 无未来数据；窗口起点重置是协议既定语义 |
| `horizon_weighted_scores(path, gamma)` | 模型输出的 7 步预测路径（不是已实现收益），`gamma**h` 加权 | 无未来数据 |
| `const_corr_shrink(cov, shrink, diag_shrink)` | 仅作用在 `context` 用 60 天历史算出的协方差上 | 无未来数据 |
| `context(...)` | `close[t-60D : t+1 : D]`，`vol` 只用末尾 30 天 | 与冻结基线共用同一时间约定 |
| `rank_portfolio` / `target_weights` / `constrain` | 只用当期 `scores[j]`、当期协方差与波动 | 无未来数据 |
| `replay(...)` | 决策取 `j = i-1` 的信号、`i` 开盘成交（4h 延迟）；`index[j] >= start` 才用信号 | 与冻结基线同一约定 |

## 两个需要写明的约定（不是缺陷）

1. **4h 延迟**：决策 bar `j` 的收盘在 `j+4h` 才可见，成交在下一根 bar `i=j+1` 的开盘。
   因此用到 `close[j]` 的协方差/波动在成交时已经可见。这是项目冻结协议的口径，历史与基线一致。
2. **EMA 窗口重置**：`score_ema_alphas` 在每个 `replay` 窗口起点重置状态。历史上 continuous
   窗口从 2024-01-01 重置；前向窗口从 2026-09-01 重置，只影响最初约 2 个决策日。
   实盘连续运行不会重置，报告里要注明这一差异。

## 未能完成的独立评审

`codex exec`（默认模型 `gpt-6.1-sol`）被 400 `model_not_found` 拒绝（ChatGPT 账号不支持该模型），
见 `collab/codex/codex_cli_failure.md`。上面的结论由 lead 自查，**不等于**独立第三方复核；
Codex 侧补做时请用同一条 prompt（`collab/codex/HANDOFF.md` 第 3 项）。

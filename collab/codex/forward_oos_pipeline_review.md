# 前向管线静态复核报告（`roles/forward_oos_20261114/pipeline.py`）

- 审查对象：`roles/forward_oos_20261114/pipeline.py`（共 1,162 行，sha256 `b639a7d5988df7fb3549ef52b8df73b9fb69d334c910a9435d73dbec435e1836`）
- 关联产物：`roles/forward_oos_20261114/protocol.json`、`manifest.json`、`artifacts/features_receipt.json`、`artifacts/inference_receipt.json`、`artifacts/final_checks.json`、`collab/codex/forward_oos_independent_verification.json`
- 总体结论：**通过（0 个 P0/P1 级阻断或数值污染缺陷；2 个低优先级 P2/Low 非污染性细节提醒）**。

---

## 1. 四项核心审查要点的核验结论

### 1.1 门槛 A：扩展特征与冻结 `cache['enhanced']` 的重叠比对是否真正逐值（`pipeline.py:211-304`）
- **实现位置**：`phase_features()`（`pipeline.py:247-276`）。
- **核验事实**：
  1. `pipeline.py:223-232` 使用 `DynamicMarket(symbols, data_dir=DATA_LIVE, extras=True, extras_lag_days=2, end='2026-11-14T00:00:00')` 与 `_load_causal_funding(market, DATA_LIVE)` 构建 60 币面板，生成 14 通道 `base`（`step_features`）与 24 通道 `enhanced`（`enhanced_features`）。
  2. `pipeline.py:248-256` 从冻结基线加载 `cache = runner.read_cache(BASE, bm)`，校验重叠时间戳 `fts`（2,068 行：`2021-01-02 00:00:00` 至 `2026-08-31 00:00:00`）严格对应扩展面板的前缀索引 `np.arange(2068)`。
  3. `pipeline.py:263-265` 对 `mask`、`enhanced`、`base` 分别执行 `bool(np.array_equal(...))` 严格逐元素精确相等检查（无容差放宽），并在 `pipeline.py:272-276` 按 24 个通道逐一统计 `(enh_f[:, :, i] != enh_e[:, :, i]).sum()`。
  4. `artifacts/features_receipt.json` 证实 2,068 行 × 60 币 × 24 通道的 `changed_cells` 全部为 `0`、`enhanced_max_abs_diff = 0.0`。**确认为真正逐值零误差比对。**

### 1.2 门槛 B：推理是否只加载 `2026-07-01` 三个种子的 `state_dict.pt`（参数量 52,781、CPU）（`pipeline.py:148-174, 308-427`）
- **实现位置**：`checkpoint_receipt()`（`pipeline.py:148-174`）与 `phase_infer()`（`pipeline.py:308-427`）。
- **核验事实**：
  1. 固定常量 `ARM = 'tft_rank_cost_state'`、`REFIT = '2026-07-01'`（`pipeline.py:45-46`），仅遍历 `seeds = [0, 1, 2]`（`pipeline.py:314-316, 348`）。
  2. `checkpoint_receipt()`（`pipeline.py:152-165`）先校验 `state_dict.pt` 的 SHA256 与冻结 `job.json` 一致，再实例化 `TFT(24, d=16, n_nodes=60)` 并以 `map_location='cpu', weights_only=True` 加载权重，强制断言参数总数 `params == 52781` 且全部 parameter/buffer 张量 `t.device.type == 'cpu'`。
  3. 线程数在模块顶部（`pipeline.py:32-35`）与 `frozen_cache()`（`pipeline.py:137-138`）均锁死为 `1`。
  4. 设计内复现（`pipeline.py:356-385`）：对 `job['plan']['prediction_rows']`（62 行：`2026-07-01..2026-08-31`）推理 7 日路径并按最后一维求和，与冻结 `scores.npy` 及 `width16_seed_paths.npz` 对比，三个种子的最大绝对误差均为 **`0.0`**。
  5. 前向推理（`pipeline.py:389-397`）：对 `fwd_rows`（74 行：`2026-09-01..2026-11-13`）逐日单行调用 `predict_with(model, enhanced, mask, np.asarray([row]), return_path=True)`，从物理调用方式上杜绝了跨决策日的批处理泄漏。

### 1.3 `replay` 的 `start`/`end` 边界与「`end = 最后一根 bar + 4h`」是否满足（`pipeline.py:55-59, 483-543` & `institutional_execution.py:244-251`）
- **实现位置**：常量定义（`pipeline.py:55-59`）、市场构建（`pipeline.py:483-484`）、回放调用（`pipeline.py:522-528`）及引擎边界断言（`institutional_execution.py:244-251`）。
- **核验事实**：
  1. `DynamicMarket(..., end='2026-11-14T00:00:00')` 构建的 4h 索引包含右端 `2026-11-14 00:00:00` bar（共 12,865 根 4h K 线，末根 `index[-1] = 2026-11-14 00:00:00`）。
  2. `ie.replay(..., start='2026-09-01T00:00:00', end='2026-11-14T00:00:00')` 中，`a = 12420`（`index[a] == 2026-09-01 00:00:00`），`b = 12864 < len(index)`（`index[b] == 2026-11-14 00:00:00`）。
  3. 实际执行切片 `subindex = index[a:b]` 包含 **444 根 4h K 线**（首根执行 bar 为 `2026-09-01 00:00:00`，末根执行 bar 为 `2026-11-13 20:00:00`，对应平仓记账点 `ts + 4h = 2026-11-14 00:00:00 = end`）。
  4. `institutional_execution.py:250` 校验 `index[a-1:b+1]` 连续无缺 bar；首个信号 bar 为 `2026-09-01 00:00:00`（在 `2026-09-01 04:00:00` 开盘成交），末个信号 bar 为 `2026-11-13 00:00:00`（在 `2026-11-13 04:00:00` 开盘成交），共 **74 个决策日**。

### 1.4 `data/` 是否确实未被修改（`pipeline.py:199-207, 1068-1131`）
- **核验事实**：
  1. `artifacts/data_snapshot_before.json`、`artifacts/data_snapshot_after.json` 与本次独立复核脚本 `collab/codex/verify_forward_oos.py` 现场重算结果完全一致：282 个 `.gz` 文件，总字节数与单文件哈希零变化，combined SHA256 恒为 `aaf8fc7f05468e05b14cd0b77f0a59746fdf8e1ae6676c2a6402a3bc7f406b6d`。
  2. 离线阶段（`features`、`infer`、`replay`、`diagnose`）均由 `deny_network`（`pipeline.py:100-113`）拦截 `socket` 与 `requests`，零网络请求。

---

## 2. 发现的非污染性低优先级问题（P2 / Low，不影响任何已产出数值）

### [P2-1] `pipeline.py:508` 结构袖套非空断言使用了面板日索引 `fwd_rows` 而非 4h 市场索引
- **位置**：`roles/forward_oos_20261114/pipeline.py:504-509`
  ```python
  struct_exec = structured_carry_momentum_scores(market)
  ...
  if not np.isfinite(struct_exec[fwd_rows]).any():
      raise ValueError('structural sleeve is empty inside the evaluation window')
  ```
- **原因分析**：`struct_exec` 的形状为 `(len(market.index), 16) = (12865, 16)`（4h K 线网格），而 `fwd_rows`（`pipeline.py:468`）是日频特征面板 `ts` 的行号 `2068..2141`。直接写 `struct_exec[fwd_rows]` 实际检查的是 4h 市场第 `2068..2141` 根 K 线（对应 2021 年 12 月），而非前向窗口 `2026-09-01..2026-11-13` 对应的 4h 索引 `market.index.get_indexer(ts[fwd_rows])`（`12420..12858`）。
- **为何不影响结果**：`score_map['iter7_vhl15']['struct'] = struct_exec` 传入 `ie.replay` 后，`replay` 内部通过 4h bar 索引 `j` 访问 `scores['struct'][j]`（`institutional_execution.py:164, 288-291`），且在 `12420..12858` 的 74 个 `00:00Z` 决策日上 `struct_exec` 共有 874 个有效非空打分（已由独立验证脚本核实）。若后续维护 `pipeline.py`，建议将该断言改为 `market_fwd_bars = market.index.get_indexer(ts[fwd_rows]); if not np.isfinite(struct_exec[market_fwd_bars]).any(): ...`。

### [P2-2] `REPORT.md:15, 84` 与 `summary.json:224` 关于 `equity_stats` 夏普年化频次的文字表述差异
- **位置**：`roles/forward_oos_20261114/pipeline.py:572` vs `pipeline.py:809, 924`
- **原因分析**：`summary.json`（`pipeline.py:572`）准确写出 `"primary": "annualized Sharpe of 4h equity returns (canonical equity_stats)"`（即 `source_final/metrics.py:22-23, 48` 的 `full.pct_change().iloc[1:]` 乘以 $\sqrt{365 \times 6}$，与 `Backtester.calculate_metrics` 完全一致，差值为 `0.0`）；而 `REPORT.md`（`pipeline.py:809, 924`）文字描述为“4h 权益曲线的日收益年化夏普”。
- **定量对照**：在 `collab/codex/forward_oos_independent_verification.json` 中，我们同时给出了两种口径的精确复算值：
  - 规范 4h 权益收益年化夏普（`sqrt(365*6)`）：`baseline_16w = -2.696284`、`iter7_vhl15 = -2.052700`、`iter8_multiscale = -1.972803`（与 `REPORT.md` 表格及 `summary.csv` 误差 $\le 8.76 \times 10^{-13}$）。
  - 按 `1D` 重采样日收益年化夏普（`sqrt(365)`）：`baseline_16w = -1.931868`、`iter7_vhl15 = -1.496024`、`iter8_multiscale = -1.437720`。
  两者符号、相对排序与统计解释完全一致。

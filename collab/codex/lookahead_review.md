# 信号与执行引擎前视偏差（Look-Ahead）独立代码审查报告

- 审查范围：`institutional_execution.py`（1–316 行，sha256 `614585cc69613448c8a2a988cf367385ba6438ee2f2b5a27d2ddfa38424d5c9a`）与 `institutional_signals.py`（1–126 行，sha256 `40bfba118c37a35483673cf7804252dc557cb69c0664702ab6e2983fc3f33769`），以及底层调用的 `xs_features.py` 特征窗口切片。
- 审查目标：响应 `collab/codex/HANDOFF.md` 第 3 项，逐函数、逐行号核查是否存在时间前视（look-ahead leakage）、跨期状态污染或账务时序错位。
- 总体结论：**未发现任何时间前视偏差（0 个 P0/P1 前视漏洞）**。所有特征、协方差、波动率、打分平滑与仓位决策均严格使用成交时刻（次根 4h K 线 `04:00Z` 开盘）之前已收盘/已结算的历史数据。同时记录 2 项协议级/方法论语义说明（窗口重置语义与样本内参数选择暴露）。

---

## 1. 交易时钟与决策-执行延迟基准（`institutional_execution.py:275-309`）

1. **4h K 线时间标签约定**：Binance 4h K 线以 `open_time`（UTC）标记，即时间戳为 `t_j = d 00:00:00` 的 K 线覆盖区间 `[d 00:00:00, d 04:00:00)`，其 `close[j]` 在 `d 04:00:00` 时刻完全确定。
2. **信号与成交延迟（`institutional_execution.py:275-294`）**：
   - 循环遍历执行窗口内的 4h K 线 `p, ts in enumerate(subindex)`（全局索引 `i = a + p`）。
   - 在 K 线 `i`（时间戳 `ts`）开盘时，先按 `opens[p]` 盯市并结算恰好落在 `ts` 整点的旧仓位资金费（`bt.mark_to_market(op)`、`bt._settle_funding(ts, symbols, boundary[p], op)`，`lines 279-280`）。
   - 随后取 `j = i - 1`（`line 285`）。当且仅当 `index[j].hour == 0 and index[j] >= pd.Timestamp(start)`（`line 287`）时触发日度调仓：此时 `index[j]` 为 `d 00:00:00`，而当前成交时刻 `ts = index[i]` 为 `d 04:00:00`（严格滞后 4 小时，`execution_time - signal_time == 4h`）。
   - 调仓在 `ts = d 04:00:00` 按开盘价 `op` 成交（`batch_rebalance(bt, symbols, w, op, ts)`，`line 293`），K 线 `[d 04:00, d 08:00)` 内部资金费与收盘盯市在调仓之后按新仓位结算（`lines 301-302`）。
   - **结论**：在成交时刻 `ts = d 04:00:00`，索引 $\le j$（即 $\le d\text{ 00:00:00}$ bar 收盘）的全部 K 线价格、成交额与资金费均已完全发生并可见，不存在任何同 bar 收盘成交或未来价格前视。

---

## 2. 逐模块、逐函数因果性核查（附精确 `file:line`）

### 2.1 结构与因子信号模块：`institutional_signals.py`
1. **衍生品滞后强制校验（`institutional_signals.py:19-20, 68-69`）**：
   - `structured_carry_momentum_scores`（`line 19`）与 `factor_scores`（`line 68`）入口均强制断言 `getattr(market, 'extras_lag_days', None) == 2`，确保日频衍生品文件（溢价、持仓量等）整体滞后 2 天对齐。
2. **原始特征提取（`institutional_signals.py:21-30, 70-72` & `xs_features.py:34-87`）**：
   - 仅取 `00:00Z` 决策 bar 索引 `bars = np.flatnonzero(np.asarray(market.index.hour) == 0)`（`line 21, 70`）。
   - 调用的 `xs_features.raw_features(market, bars)` 中：
     - 动量与波动率 `r_28d`、`nr_28d`、`vol_28` 仅使用 `close[b - k*D : b + 1 : D]`（即当前决策 bar `b` 及其过去 28 天日度收盘价，在 `b` 收盘即 `04:00Z` 已知）。
     - 资金费特征 `fund_7d`、`fund_28d` 使用 `_window_sum(market.funding, bars, k * D)`，即 `cs[b + 1] - cs[b + 1 - w] = sum(funding[b - w + 1 : b + 1])`，全部落在决策 bar `b` 收盘前。
3. **横截面分位排序（`institutional_signals.py:38-52, 75-80`）**：
   - `xs_rank(values, mask)` 仅在同一决策时刻 `b` 的第 1 维（币种维度 `axis=1`）内做横截面秩归一化，不同时间行之间完全独立（零时间轴递推或全局标准化），因此未来行的数据变化对历史行的输出影响严格为 `0`。

### 2.2 执行与组合构建模块：`institutional_execution.py`
1. **`const_corr_shrink(cov, shrink=0.0, diag_shrink=0.0)`（`institutional_execution.py:12-29`）**：
   - 纯矩阵代数函数，仅对传入的当期历史协方差矩阵 `cov` 计算样本标准差、平均相关系数与对角矩阵并线性组合，不访问任何外部时间序列。
2. **`horizon_weighted_scores(path, gamma=0.80, weights=None)`（`institutional_execution.py:32-42`）**：
   - 仅对神经网络在决策时刻 $t$ 输出的 7 步**预测**路径张量 `path[..., N, 7]` 按 $\gamma^{h-1}$ 加权求和，完全不接触真实未来收益标签 `fwd`。
3. **`causal_score_ema(scores, alpha=1.0, index=None, start=None)`（`institutional_execution.py:45-79`）**：
   - 按升序遍历 `00:00Z` 决策 bar `for t in bars:`（`line 67, 70`）。
   - 当指定评估窗口起点 `start` 时，对 `index[t] < start_ts` 的历史行直接 `continue`（`lines 71-72`），即 `state` 在 `start_ts` 处从全 `NaN` 开始初始化。
   - 在每个决策时刻 `t`，仅用上一决策时刻保存的 `state` 与当期 `cur = arr[t]` 计算 `blended = np.where(has_state, alpha * cur + (1.0 - alpha) * state, cur)`（`line 76`）。
   - 若当期某币种 `cur` 为 `NaN`（`~valid`），则当期输出强制保持 `NaN`（`out[t] = np.where(valid, blended, np.nan)`，`line 77`），且 `state` 不被 `NaN` 覆盖（`line 78`）。**严格单向因果，零未来泄漏，且完美保持公共合格掩码 `E`。**
4. **`context(market, scores, t, ...)`（`institutional_execution.py:82-125`）**：
   - 仅在 `t = j`（决策 bar `d 00:00:00`）被调用（`line 288`）。
   - `market.eligible(t)` 与 `market.daily_quote_volume(t)` 仅读取 $\le t$ 的挂牌历史与过去 6 根 4h K 线成交额。
   - 价格切片 `prices = np.asarray(market.close)[t - 60 * D:t + 1:D]`（`line 95`）精确截取 `[t - 60d, ..., t]` 共 61 个日收盘点（60 个历史日度对数收益 `daily`），右端点为 `close[t]`（在成交时刻 `t + 4h` 已闭合）。
   - 30 日逆波动率 `vol`（`lines 101-110`）与 60 日样本/EWMA 协方差 `cov`（`lines 114-125`）仅对上述 60 行历史日收益 `d = daily[:, idx]` 计算。**无任何未来价格泄漏。**
5. **`rank_portfolio`、`target_weights`、`constrain`、`decide`、`batch_rebalance`（`institutional_execution.py:137-222`）**：
   - 全部只依赖当期 `scores[name][j]`、当期历史风险上下文 `c`、上一期实际持仓 `previous` 与当期开盘前持仓市值占比 `current`，并在当期开盘价 `op` 上求解扣费后净值不动点方程（`lines 199-209`）。

---

## 3. 两项非前视的协议/方法论语义记录（供报告与审计引用）

1. **评估窗口起点的 EMA 状态重置（`institutional_execution.py:71-72, 241`）**：
   - `replay` 每次独立运行 `[start, end)` 时，`causal_score_ema` 会在 `start` 重置平滑状态 `state`。因此单独回放 `2026-09-01..2026-11-14` 时，前 1~2 个决策日（`2026-09-01`、`2026-09-02`）不包含 8 月底的递推余量；而在全周期连续回放 `2024-01-01..2026-11-14` 时，`2026-09-01` 承接 `2026-08-31` 的平滑状态。这是已知的协议设计语义，不构成前视偏差。
2. **代码因果性 $\ne$ 参数选型无窥探（对应 `candidate_audit_01` 的 R2 与 R4）**：
   - 尽管 `institutional_execution.py` 与 `institutional_signals.py` 的运行逻辑在时间轴上 100% 严格因果（无 look-ahead bug），但 `iter7_vhl15` 与 `iter8_multiscale` 的超参数留存经历了 2024–2026 历史窗口的多轮筛选暴露（R2），且在 `cov_halflife=25, cov_shrink=0.25` 下按 5% 缩放的组合若用原始 `C0`（60 日等权样本协方差）衡量，在历史期（159/974 天）与前向期（14~16/74 天）会超出原始 `C0` 的 5% 预算上限（最高约 6.18% / 6.15%，R4）。因此这两套配置在证据层级上必须严格定性为 `candidate-only`。

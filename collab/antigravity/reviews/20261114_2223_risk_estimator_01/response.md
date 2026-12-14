### 一、 可直接修复的确定性缺陷（Actionable Correctness Bugs）

1. **`ex_ante_vol` 含 `NaN` 时会静默绕过 `C0` 复现门禁（`run.py`）**
   - 在 `calculate` 中：
     ```python
     error = abs(np.sqrt(parts['C0']['variance'] * 365) - decision.ex_ante_vol)
     max_error = max(max_error, float(error)); reproduced += 1
     if error > 1e-10:
     ```
   - 若某条记录的 `decision.ex_ante_vol` 为 `NaN`，则 `error` 为 `NaN`。在 Python 中，`max(0.0, float('nan'))` 返回 `0.0`（因 `nan > 0.0` 为 `False`），且 `error > 1e-10` 也为 `False`，同时 `reproduced += 1` 在误差判定前无条件执行。这会导致存在 `NaN` 时仍满足 `reproduced == 5844` 且 `max_error <= 1e-10`，静默通过复现校验（`smoke_check` 同理未校验 `not np.isfinite(error)`）。
   - **修复建议**：判定条件改为 `if not np.isfinite(error) or error > 1e-10:`，且仅在通过时累加 `reproduced += 1`，并用 `np.fmax` 或显式 `NaN` 检查更新 `max_error`。

2. **极端/全缺失情形下 `allow_nan=False` 导致 JSON 序列化崩溃（`run.py`）**
   - `calendar_bootstrap` 特意支持了全 `NaN` 列（返回 `ci_lower: None`），`stats` 也对 `ratio` 做了 `None` 回退；但在汇总 `paired_bootstrap.json` 时：
     - `float(np.nanmean(differences[:, j]))` 在全 `NaN` 时返回 `nan`；
     - `float(x.loc['C0', 'calibration_abs_log_simple'])` 将 `None`/`NaN` 转为 `float('nan')`。
   - 随后 `write(..., allow_nan=False)` 会直接抛出 `ValueError`，破坏了缺失容错设计。

---

### 二、 潜在风险与待核实项（Unproven Concerns）

1. **标签收益率的时间对齐口径（`run.py` / `estimators.py`）**
   - 设计要求 `y_simple` 使用 `next 04-to-04 simple-return` 减去前 60 日简单收益均值；代码中 `shared_labels` 使用的是 `next_prices / prices[-1] - 1`（即 `signal + 1d` 与 `signal` 的源 K 线 `close` 之比），而未读取 `auxiliary` 账本中的 04:00-to-04:00 `price_return`。若源 K 线 `close`（早于 `open_time + 4h`）即为固定设计所指的价格基准则无误，否则需确认是否与 04:00 截面收益存在口径偏差。
2. **`smoke_check` 与 `calculate` 索引方式不一致（`run.py`）**
   - `calculate` 用 `close.reindex([signal + pd.Timedelta(days=1)])` 捕获缺失并转为 `missing_future_label`，而 `smoke_check` 用 `close.loc[...]`，若缺日会抛出未捕获的 `KeyError`。

---

### 三、 已核实无误项

- **数值公式**：`C0`（`ddof=1` 及单资产 `1e-4/365` 回退）、`C1`（半衰期 20 中心化有限窗 EW 及 `1 - a @ a` 无偏修正）、`C2/C3`（向对角阵 25% 收缩）、多空方差分解及 `1e-12` 截断下界、`qlike` 均与规格严格一致。
- **日历与配对**：60 个历史日收益窗口无未来泄露；6 个账户共享资格集 `E`、同一 `2024-01-01` 至 `2026-08-30`（973 天）日历及相同随机数种子（`20261112`）下的块长 14/28 循环 Bootstrap 抽样；`2026-08-31`（最后 20h）状态设为 `partial_interval_excluded` 保留但不计分。

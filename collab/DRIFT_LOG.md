# 代码漂移记录（2026-11-15）

有些冻结回执里 pin 了工作树源码的 sha256。为了修审计问题，我在 2026-11-15 01:00–01:50 改动了三个被 pin 的文件。
**改动发生在相关结果产出之后**，结果本身不受影响；但"现在拿工作树去对回执"会显示哈希不一致——这是真实的，
必须记录，不能当成回执损坏。

| 文件 | 回执里的原始哈希 | 当前哈希 | 改动 | 时间关系 |
|---|---|---|---|---|
| `backtest.py` | `541519677ddd4db4…`（`roles/forward_oos_20261114/manifest.json`、`roles/risk_guards_20261114/baseline.json`） | `0c7cceebcca64c6e…` | 新增 `enable_stop_loss` 开关（默认 True，历史行为不变） | 前向 74 天结果产出于 11-14 23:10，改动在 11-15 01:50 |
| `update_data.py` | `f44caadb9ac0eb52…`（`roles/forward_oos_20261114/manifest.json`） | `b63df319095df2e9…` | 每日文件重试 + 缺失日记录 + `_missing_days.json` | 同上 |
| `signal_research.py` | `4e1948ee0f11e0fd…`（`roles/risk_guards_20261114/baseline.json`；原件见 `roles/sharpe22_collaboration_20261114/candidate_audit_01/snapshot/source/signal_research.py`） | `4cd3e4eaf04c01bd…` | 关闭 3% 止损 + `engine_provenance` 标注 | 风险守卫基线产出于 11-14 下午，改动在 11-15 01:50 |

## 怎么处理

1. **不要**把这三处不一致当成"回执被篡改"或"结果无效"；原始哈希对应的是**结果产出时**的代码。
2. 若要端到端复现前向 74 天结果，用带回执的那一版代码（可用 `roles/code_audit_20261114/patches/*.orig` 还原
   `backtest.py` / `update_data.py`；`signal_research.py` 用上面的 snapshot 拷贝）。
3. 新的改动都有独立收据与单测：
   - `roles/code_audit_20261114/P2_stop_loss_alignment.json`
   - `roles/code_audit_20261114/P3_data_retry_fix.json`
4. 下次再有文件被 pin 之后还要改，先在此表登记，再动代码。

更新（03:05）：`signal_research.py` 又加了一个**可选**的资格掩码（默认不启用），当前哈希 `5401a784efdf4f0d…`；
历史 gate 产物未重跑，数字不变。收据 `P2_eligibility_mask.json`。

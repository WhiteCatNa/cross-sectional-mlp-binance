# 前向协议口径修正（2026-11-15，不重写已注册协议）

## 问题

已注册协议 `protocol.json` 的 `metrics.primary` 写的是
"annualized Sharpe of **daily** portfolio returns"；而管线实际交付的是项目一贯的
**canonical 4h 权益收益**夏普（`equity_stats`，`sqrt(365*6)` 年化）。
两者是不同的统计量，72 天/73 天窗口下数值也不一样（见下表）。这是**我方措辞错误**，
不是管线算错；原始协议文件保持原样不改，用本文件更正。

## 两个口径的实际数值（2026-09-01..11-14）

| 配置 | 成本 | canonical 4h 夏普（交付值） | 日频（00:00Z）重采样夏普 |
|---|---|---|---|
| baseline_16w | 1x | −2.6963 | −2.0457 |
| baseline_16w | 2x | −2.8786 | −2.1791 |
| iter7_vhl15 | 1x | −2.0527 | −1.6148 |
| iter7_vhl15 | 2x | −2.3224 | −1.8305 |
| iter8_multiscale | 1x | −1.9728 | −1.5618 |
| iter8_multiscale | 2x | −2.2332 | −1.7727 |

（日频口径的样本是 73 个 00:00Z 收盘对；4h 口径是 444 根 bar。）

## 结论是否改变

不改变方向：两种口径下三个配置都是负的，排序也一致（iter8 > iter7 > baseline）。
但**量级差 0.5~0.7 个夏普**，所以任何引用都必须写明用的是哪一种口径。
后续所有报告以 **canonical 4h** 为主指标（与 1.673 / 2.504 的历史账本一致），
日频数字只作补充；两者不得混用或互相比较。

## 落实

- `artifacts/daily_sharpe.json`：日频口径的完整数值与复核说明。
- 判定规则 `roles/width32_forward_ready_20261115/DECISION_RULE.md` 里的 F 也统一为 canonical 4h。

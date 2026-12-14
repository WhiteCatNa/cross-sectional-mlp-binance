# 前向（2026-09-01 之后）诊断报告：三个冻结配置

- 计划：`forward_oos_20261114`，协议在出结果前注册（`protocol.json`，sha256 `7b0879ab78ef7c5a…`）。
- 窗口：`2026-09-01T00:00:00`Z 至 `2026-11-14T00:00:00`Z（右端不含），共 74 个决策日。
- 模型：`tft_rank_cost_state` 2026-07-01 refit 的 seed 0/1/2，CPU 推理，无重训、无调参。
- 结论口径：**只有点估计，不做显著性声明**；本目录不据此升格任何配置。

## 1. 方法（与冻结协议一一对应）

1. **数据**：`data/` 冻结不动（前后哈希见第 5 节）；`update_data.py` 首次把 `data/` 复制为 `data_live/`，再用币安公开每日文件与 `/fapi/v1` 增量补齐至窗口之后。
2. **特征**：`DynamicMarket(training_symbols, data_dir=data_live, extras=True, extras_lag_days=2)` → `tft_ablation_data._load_causal_funding`（与冻结缓存同一因果资金费栅格）→ `xs_features.build_panel` → `xs_seq.step_features`（14 通道）→ `tft_ablation_data.enhanced_features`（+10 = 24 通道）。
3. **推理**：`TFT(24, d=16, n_nodes=60)`（52,781 参数）加载 `state_dict.pt`，`xs_seq_models.predict_with(..., return_path=True)`，一次一个决策日，取 7 日路径。
4. **打分**：`ie.horizon_weighted_scores(path, gamma)`（baseline γ=1.0，iter7/iter8 γ=0.80）→ `xs_models.ensemble_scores`（3 种子 z 分数均值）→ `map_panel_to_exec` → 结构袖套 `institutional_signals.structured_carry_momentum_scores(exec_market)`。
5. **回放**：`institutional_execution.replay(...)`，执行市场 16 币、次日 00:00Z bar 开盘执行、成本 1x/2x；协方差/波动率/band/EWMA/袖套比例全部照 `protocol.json`，未改动任何参数。
6. **指标**：冻结规范实现 `equity_stats`（4h 权益曲线的日收益年化夏普）；`Backtester.calculate_metrics` 与新口径逐案例对比，夏普差 0.0（完全一致），逐柱现金流恒等式误差 ≤ 1e-10（阈值 1e-6）。

## 2. 验收门槛证据

### 门槛 A：扩展特征 = 冻结特征缓存（重叠行逐值相等）

- 重叠行 2068（2021-01-02 00:00:00 → 2026-08-31 00:00:00）。
- `enhanced` 逐值相等：**True**；`mask` 逐值相等：**True**；`base`（14 通道）逐值相等：**True**。
- 最大绝对差 0；扩展面板 2143 行 （2021-01-02 00:00:00 → 2026-11-14 00:00:00）。
- 24 个通道逐通道变化单元数全部为 0（见 `artifacts/features_receipt.json`）。

### 门槛 B：设计内区间（2026-07-01..2026-09-01）分数复现

| seed | 行数 | 区间 | 与 `scores.npy` 最大绝对误差 | 有限值掩码一致 | 冻结路径缓存最大误差 |
|---|---|---|---|---|---|
| 0 | 62 | 2026-07-01 → 2026-08-31 | 0 | True | 0 |
| 1 | 62 | 2026-07-01 → 2026-08-31 | 0 | True | 0 |
| 2 | 62 | 2026-07-01 → 2026-08-31 | 0 | True | 0 |

最大误差 **0** ≤ 1e-6（阈值）。`width16_seed_paths.npz` 的冻结路径在同 62 行上求和后同样对齐 `scores.npy`。

检查点：seed 0（b0e1de69a2f5…，52,781 参数，epochs=17）、seed 1（b34f819c3936…，52,781 参数，epochs=9）、seed 2（140d61bd85f1…，52,781 参数，epochs=9）；权重张量全部在 CPU，`torch.set_num_threads(1)` / `set_num_interop_threads(1)`。

## 3. 三配置结果（1x / 2x 成本）

| 配置 | 成本 | 决策日 | 夏普 | 总收益 | 年化收益 | 年化波动 | 最大回撤 | 换手(倍) | mean_gross | max_abs_net | 最大单币权重 | ex-ante vol(max/mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_16w | 1x | 74 | -2.696 | -2.59% | -12.14% | 4.76% | -3.60% | 2.0 | 0.226 | 0.123 | 0.111 | 0.0500 / 0.0437 |
| baseline_16w | 2x | 74 | -2.879 | -2.77% | -12.92% | 4.76% | -3.72% | 2.0 | 0.226 | 0.123 | 0.111 | 0.0500 / 0.0437 |
| iter7_vhl15 | 1x | 74 | -2.053 | -2.27% | -10.73% | 5.46% | -3.30% | 3.3 | 0.310 | 0.181 | 0.175 | 0.0500 / 0.0455 |
| iter7_vhl15 | 2x | 74 | -2.322 | -2.57% | -12.05% | 5.46% | -3.49% | 3.3 | 0.310 | 0.181 | 0.175 | 0.0500 / 0.0455 |
| iter8_multiscale | 1x | 74 | -1.973 | -2.21% | -10.41% | 5.50% | -3.09% | 3.2 | 0.313 | 0.174 | 0.171 | 0.0500 / 0.0458 |
| iter8_multiscale | 2x | 74 | -2.233 | -2.49% | -11.71% | 5.51% | -3.31% | 3.2 | 0.313 | 0.174 | 0.171 | 0.0500 / 0.0458 |

配置定义（逐字取自 `protocol.json`，未改）：

- `baseline_16w`：baseline_16w（Iter 0 参照：7 日等权、60 天样本协方差、band 0.5%）；`neural_weights={'tft': 1.0}`，`factor_key=None`，`neural_fraction=1.0`，`cov_halflife=None`，`cov_shrink=0.0`，`vol_halflife=None`，`band=0.005`，`score_ema_alphas=None`，`gamma=1.0`。
- `iter7_vhl15`：iter7_vhl15（Iter 7：struct 袖套 0.6、chl 25/0.25、vhl 15、band 0.7%、α 0.42）；`neural_weights={'tft': 1.0}`，`factor_key=struct`，`neural_fraction=0.6`，`cov_halflife=25`，`cov_shrink=0.25`，`vol_halflife=15`，`band=0.007`，`score_ema_alphas={'tft': 0.42}`，`gamma=0.8`。
- `iter8_multiscale`：iter8_multiscale（Iter 8：双尺度 EWMA 2:1、chl 25/0.25、band 0.7%）；`neural_weights={'tft': 2.0, 'tft_slow': 1.0}`，`factor_key=struct`，`neural_fraction=0.6`，`cov_halflife=25`，`cov_shrink=0.25`，`vol_halflife=None`，`band=0.007`，`score_ema_alphas={'tft': 0.45, 'tft_slow': 0.25}`，`gamma=0.8`。

**已知偏差（不影响门槛，但必须写清楚）**

- `score_ema_alphas` 由 `replay` 内部的 `causal_score_ema(..., start=start)` 施加，**平滑状态在每个评估窗口起点（2026-09-01）重置、不承接窗口前的历史**。实盘连续运行时 EMA 会带着 2026-08 之前的状态，这里不会。影响只落在窗口最初约 2 个决策日（α=0.42/0.45/0.25 的记忆长度约 2~4 天），对本窗口其余 72 天无影响。这是冻结引擎的既有语义，本次未改动。
- `extras_lag_days=2` 让溢价指数/持仓量等每日文件类特征整体后移 2 天（协议规定，避免用到实盘拿不到的数据）；因此最后两个决策日使用的是 2 天前的衍生指标。
- 执行窗口右端按协议取 `2026-11-14T00:00:00Z`（右端不含）；扩展市场的最后一根完整 4h K 线为 `2026-11-14 08:00:00`，因此 `replay` 的边界校验（`index[a]==start`、右端 bar 存在、无缺 bar）全部成立。

### 3.1 事后诊断：信号在这段窗口里到底有没有预测力

只用标签做**描述**，不参与任何决策（`artifacts/forward_diagnostics.json`）。注意 7 日标签需要 t+7d 的数据，因此只有窗口内前 68 个决策日可评估：

| 打分 | 有效天数 | 平均 rank IC | IC t 值 | IC>0 天数占比 | top 五分位 7 日收益 | bottom 五分位 7 日收益 | 五分位价差 | 价差>0 天数占比 |
|---|---|---|---|---|---|---|---|---|
| γ=1.0（baseline 用） | 68 | +0.0142 | +0.40 | 58.8% | -0.0130 | -0.0007 | -0.0123 | 52.9% |
| γ=0.80（iter7/iter8 用） | 68 | +0.0128 | +0.36 | 58.8% | -0.0128 | -0.0011 | -0.0116 | 52.9% |

对照：把**同一段诊断代码**用在设计内（2026-07-01..2026-08-31，样本内）的冻结分数与冻结标签上，平均 rank IC 为 +0.0411（t=+1.23，55 天）。所以上面那个 -1.2% 的分位价差不是"代码把方向写反了"，而是这段前向窗口里样本内有效的关系没有延续。

读法：平均 rank IC 只有 +0.01（t≈0.4，与 0 无法区分），而策略真正交易的**两端**是反的——top 五分位的 7 日收益低于 bottom 五分位约 1.2%。这解释了为什么三配置在低波动（年化 5% 左右）下仍然亏了 2%~2.8%：亏损来自信号在极端分位上的排序失效，而不是账务、成本或执行方向接反。

## 4. 这段前向证据能说明什么 / 不能说明什么

### 能说明

- **管线在真实未来数据上没有坏**：数据增量、24 通道特征、7 日路径推理、打分、袖套混合、次日开盘回放、成本与资金费记账，全部在这段从未被本项目研究过的数据上跑通，且账务恒等式、风险上限、规范指标一致性逐案例断言通过。
- **冻结模型在这段窗口上的点估计**（第 3 节表格）：这是该检查点在其设计预测窗口之外的表现，没有任何调参或事后选择参与。
- **本窗口的实际读数**：三配置 1x 成本夏普分别为 -2.70、-2.05、-1.97，总收益 -2.59%、-2.27%、-2.21%，最大回撤 -3.60%、-3.30%、-3.09%（顺序同表格）。叠加 3.1 的事后 IC 诊断，可以说：**在这段窗口里没有观察到可用的横截面预测力（IC t≈0.4，与 0 无法区分），极端分位排序反而是反的，三套配置同时小亏**。这与"管线坏了"是两回事——管线本身通过了门槛 A/B、账务恒等式与全部风险上限断言；但样本太短，也不能反过来说"信号已被证伪"。

### 不能说明

- **不能证明夏普 2.2~2.5 成立**。窗口只有约 74 个决策日，日收益年化夏普的标准误约为 √(365/74) ≈ 2.2；也就是说 0 与 2.5 在这段样本上无法区分。任何"看起来还行"的点估计都落在噪声范围内。
- **不能区分三个配置的优劣**。iter7/iter8 相对 baseline 的差异远小于 2.2 的标准误；iter8 的 2.547 历史值本身带选择污染（协议 `config_admissibility_note` 已声明）。
- **不是这段窗口的"业绩预告"**。单段 2.5 个月的行情只反映一次市场状态取样，不构成对未来的期望值。
- **不构成升格/降级依据**。本目录只做诊断；不得据中间结果改动任何参数、权重、band、alpha 或币池，也不得据此把任何配置标为"已验证"。

## 5. 完整性、边界与安全

- `data/` 快照：282 个文件，前后 combined sha256 `aaf8fc7f05468e05…` vs `aaf8fc7f05468e05…`，**完全一致**。
- `data_live/`：240 个文件 / 68.7 MB，combined sha256 `5967e8d939df699c…`；16 个执行币的最新 4h K 线均 ≥ 2026-11-14 08:00:00（要求 ≥ 2026-11-14T00:00Z）。
- 推理与回放阶段对 `socket.socket.connect`、`socket.socket.create_connection`、`requests.Session.request` 打了 deny patch，未发生任何调用（回执 `artifacts/inference_receipt.json`、`summary.json` 的 `safety` 段）。
- 未启动任何训练任务；未改动 `data/`、`institutional_*.py`、`roles/tft_width32_20261114/`、`roles/sharpe22_collaboration_20261114/`、`roles/strategy_optimization_20261114/`；`protocol.json` 与 `README.md` 只读（哈希见 `manifest.json`）。

## 6. 产出文件

- `summary.csv` / `summary.json`：六次回放的指标与审计摘要。
- `ledgers/<config>__cost<k>/`：`equity.csv.gz`、`decisions.csv.gz`、`metrics.json`、`audit.json`。
- `manifest.json`：检查点/协议/引擎文件/data_live 指纹与推理回执。
- `artifacts/`：`data_snapshot_before|after.json`、`features_receipt.json`（门槛 A）、`inference_receipt.json`（门槛 B + 前向路径）、`forward_paths.npy`、`extended_features.npz`、`data_live_fingerprint.json`、`update_data.log`。

_生成时间：2026-11-14T15:10:21.265246+00:00（UTC）；本文件由 `pipeline.py report` 从上述产物生成，数字全部来自文件。_

# P2 审计条目分级处置（36 条）

判定标准：**是否影响"2.2 目标 / 历史 2.5 是否可信"这个结论**，不是代码整洁度。

| # | 位置 | 一句话 | 与结论的关系 | 处置 |
|---|---|---|---|---|
| 1 | `universe.py:31-33,143-150` | 衍生品特征（溢价/持仓量/多空比/主动买卖比）的发布滞后默认值是 0 天（当成同一根 4h K 线收盘即可得），而生产/前向口径强制 2 天 | 间接（数据/执行口径） | 登记，未来管线修 |
| 2 | `protocol.json:64` | The registered primary metric is the annualized Sharpe of DAILY portfo | 已处理 | 已修正（协议口径 amendment） |
| 3 | `ensemble_strategy.py:19-20, 466-467, 450-453` | 默认风险预算 --preset round5 是看着测试集选出来的：文件自己的注释与 --preset 帮助文本都写明 round6 因「测 | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 4 | `xs_new_models.py:326-330` | tft_sharpe 的端到端口标优化的组合，与它被评判的组合不是同一个：训练期用 portfolio_weights 得到“打分去均值、按 | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 5 | `xs_new_models.py:272-280` | 这个模型动物园在同一批 8 个走步窗口上训练+评估了 10 个新变体（PANEL_FIT 2 + SEQ_KINDS 2 + TFT_OBJ | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 6 | `paper_trade.py:82-84, 44, 496-536` | 这三个前向/模拟盘脚本跑的都不是冻结协议里的 TFT 冠军：paper_trade 与 forward_test 直接构造 Ensemble | 不影响研究结论 | 实盘前必修 |
| 7 | `xs_moo_forward.py:16-23, 51-72, 155-165` | 被并排汇报的 8 个配置不是都在前向窗口开始前冻结的：_hard 变体是 2026-10-15 审查后才加的，候选族（round2 最终配置 | 不影响研究结论 | 实盘前必修 |
| 8 | `run.py:123-157, 293-297` | 主对照的点估计（mean_C3_minus_C0=-0.1188、mean_log_C3_minus_C0=-0.0647）几乎完全由单日  | 已处理 | 已补稳健性（risk_estimator_robustness） |
| 9 | `xs_max.py:386-399` | _lever_job 把『验证期最大回撤』与训练期回撤并列为定杠杆约束，随后 report_* 又把同一档位的验证期列当样本外成绩报告；因此 | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 10 | `xs_max.py:311-360` | 组合方法网格（240 + 144 个配置）按『两批种子较差的训练期夏普』排序，但同一张表里同时打印验证期夏普并落盘成 CSV（144×2 批 | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 11 | `xs_more.py:154-165` | xs_more 的定杠杆函数复制了同一缺陷：worst = min(tr_mdd, va_mdd)，于是 report_sel.csv /  | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 12 | `xs_more.py:124-140` | 预注册的筛选通过判据把验证期夏普算进 pass（21 个候选 × 4 个门槛，全部在同一批 0-4/5-9 数据上判），所以『通过』的三项是 | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 13 | `xs_sharpe.py:190-203` | 早停用的“内部验证段”取的是重训时点之前最后 max(20%, 90) 个决策日，这段窗口对 5/8 个重训时点落在训练期样本外（train | **直接**（影响历史数字可信度） | 标注“样本内/口径不同”，不再重复 |
| 14 | `run.py:142,151-152` | 候选的 total_return/annual_return/volatility/sharpe_ratio/max_drawdown/fi | 已处理 | 待核（指标实现来自冻结仓，疑似部分不成立） |
| 15 | `backfill_gaps.py:77-83` | 仓库自带缺口修补脚本，但产物从未并回 data/，冻结口径也没有任何『数据无缺口』的闸门，于是已经量过的数据错误可以一路走到冻结结果里。 | 间接（数据/执行口径） | 登记，未来管线修 |
| 16 | `data_loader.py:15-20,57-63` | load_klines 不做 quote_volume>0、缺口、去重过滤，load_all_data 又把缺资金费一律填 0，于是已下架币 | 间接（数据/执行口径） | 登记，未来管线修 |
| 17 | `tft_ablation_models.py:1-303` | 被审计的 tft_ablation_models.py 不是产生冻结结果的那份实现：仓库里能对齐冻结 manifest 的是另一棵树的 10 | 已处理 | 已核：不成立（width32 用冻结仓代码，control_verification.json） |
| 18 | `xs_features.py:126,139-142,147-171` | 衍生品特征缺失被静默降级成横截面中位数 0，而且基座面板没有缺失指示/覆盖率通道：extras=False 或某币缺 *_premium/* | 间接（数据/执行口径） | 登记，未来管线修 |
| 19 | `paper_trade.py:113-116, 441, 528` | 持仓币如果不在当前 DynamicMarket.symbols 里，会被静默当成 0 权重：既不计价格收益、也不写平仓单、也不收成本，而 s | 不影响研究结论 | 实盘前必修 |
| 20 | `backtest.py:270-272` | 共享回测引擎对每个币无条件施加 config.STOP_LOSS_PCT=3% 的路径止损，构造函数没有任何开关可以关闭它；而冻结协议的执行 | 已处理 | 已修（P2 止损开关） |
| 21 | `nn_ew_live.py:469-470, 511-512, 649, 70, 897` | 实盘把目标权重换成名义额后交给 binance_futures.plan_orders，后者对 notional < max(MIN_ORD | 不影响研究结论 | 实盘前必修 |
| 22 | `xs_features.py:174-194,187,199-200,75,113-138` | 冻结口径宣称『00:00Z 前一根 bar 信号、下一根 bar 开盘成交（4h 延迟）』，但面板的特征与标签都以 close[bars]（ | 间接（数据/执行口径） | 登记，未来管线修 |
| 23 | `paper_trade.py:455-466, 476-477, 496-536` | 模拟盘的成交价固定在决策 K 线收盘 close[t_star]（= 冻结口径里下一根 bar 的开盘 04:00Z），但 run_once | 不影响研究结论 | 实盘前必修 |
| 24 | `xs_moo_forward.py:102-125, 178-190, 211-217, 246-251` | 所谓"当时真能下的单"的 pit 账本无法证明可执行：pit_returns 一律按信号 bar 自己的收盘价 close[t] 成交，而  | 不影响研究结论 | 实盘前必修 |
| 25 | `signal_research.py:73-74` | 因子筛选引擎（evaluate → backtest.Backtester）恒定启用 3% 单币止损，而冻结协议的执行引擎 institut | 已处理 | 已修（P2 筛选关止损） |
| 26 | `signal_research.py:73-74, 87` | 筛选引擎没有资格掩码：既不带 market.eligible（上市满 150 天）与 daily_quote_volume>=50e6 的  | 已处理 | 未做（资格掩码，登记） |
| 27 | `run_audit.py:178-181` | The only audit test that can detect a causal/lookahead error in risk-b | 已处理 | 已修（P0 风险双判定） |
| 28 | `update_data.py:123-131` | 增量更新只从最后一根往后追加、从不回扫中间空洞：一次每日文件缺失就留下永久缺口，而 data_live 的指纹回执只记录最后时间戳，这个洞能 | 已处理 | 已修（P3 重试+缺日记录） |
| 29 | `xs_seq_models.py:527, 534-535, 543-552` | fit() 可以在完全没训练（或训练后参数已是 NaN）的情况下静默返回一个模型：best 在训练前就被初始化成未训练权重，早停判据 `vl | 已处理 | 已核（14/14 验证损失改善） |
| 30 | `forward_test.py:23, 28-29, 84` | gold_monitor() 无条件在 data_live 里构造 DynamicMarket(["XAUUSDT","PAXGUSDT"] | 不影响研究结论 | 实盘前必修 |
| 31 | `backtest.py:276-281` | 决策 K 线上如果该截面的预测全部不可用（NaN），整次调仓被静默跳过：既不开新仓，也不平掉已经不该持有的旧仓，而且 BacktestRes | 间接（数据/执行口径） | 登记，未来管线修 |
| 32 | `update_data.py:41-53` | _get 把网络失败吞成 None，上层当成『没有新数据』；再叠加 10 天陈旧阈值，一次持续十几天的故障会把这个合约永久判成『已下架』，而 | 已处理 | 已修（P3） |
| 33 | `evaluate_and_plot.py:104-131` | verify_cache_provenance 在"什么都没验证"或"误差超限"时都会硬编码返回 status='passed'，审计回执核 | 已处理 | 已修（P0 严格回执） |
| 34 | `pipeline.py:652-679` | A degenerate replay (zero eligible coins -> all-zero targets) passes e | 间接（数据/执行口径） | 登记，未来管线修 |
| 35 | `nn_ew_live.py:632-637` | 总杠杆合理性检查拒单是静默失败：只写一行日志 + 一行 ledger，既不调用 alert()（Mac 通知 / NN_EW_ALERT_W | 不影响研究结论 | 实盘前必修 |
| 36 | `audit.py:33-44` | 所谓独立审计并没有把 scores.npy 与 state_dict.pt 绑定：它只比较 state_dict 的张量形状/设备/有限性/ | 已处理 | 已补（score_parity_audit 14/14） |

## 说明

- “直接”条目大多是**方法学性质**（在验证集上选参、用测试集选预设、多重比较），不是代码 bug；只能靠“标注 + 不再重复 + 未来预注册”处理。
- “实盘前必修”不影响研究结论，但会影响真金白银，已登记给实盘线。
- 已处理条目均有独立收据与测试：`P0_audit_gate_fix.json`、`P2_stop_loss_alignment.json`、`P3_data_retry_fix.json`、`score_parity_audit.json`、`training_health.json`、`PROTOCOL_AMENDMENT_20261115.md`。

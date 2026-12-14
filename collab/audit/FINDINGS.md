# 20 路代码审计汇总

- 覆盖范围：13 个文件组（另有从截断输出里抢救的 findings 计入统计）
- 去重后问题：191 条；严重度 P1=1、P2=36、P3=121、P4=33
- 每条都带 file:line 与触发条件；P1 我已逐条复核，其余为审计代理结论，未逐条复现。

## P1（1）

- **[data-pipeline] download.py:65**（data，sharpe=unknown）  
  冻结数据 data/ 至今仍缺 634 根 4h K 线（23 个币），其中两个缺口落在冻结主区间 2024-01-01..2026-09-01 之内；六次 refit（2024-01-01/2024-07-01/2025-01-01/2025-07-01/2026-01-01/2026-07-01）全部训练在这份残缺数据上，而修补脚本的产物从未并回 data/。
  证据：只读统计 data/*_klines.csv.gz：23 个币共缺 634 根。21 个币（SOL/XRP/LTC/FIL/GRT/KSM/MKR/NEAR/OMG/RSR/SKL/SUSHI/TRB/TRX/VET/WAVES/XLM/YFI/YFII/ZEC/ZIL）在 2022-02-25 20:00→2022-03-01 00:00 缺 18 根、2022-03-31 20:00→2022-04-03 00:00 缺 12 根；另有 CTKUSDT 2025-04-29 20:00→2025-04-30 08:00 缺 2 根、CVCUSDT 2025-05-15 20:00→2025-05-16 08:00 缺 2 根，后两者在冻结主区间内，会被 2025-07/2026-01/2026-07 三次 refit 的训练段覆盖。根因在本文件：_fetch_zip 把 404 和重试耗尽都返回 None（43-51 行），download_symbol 只要有一个月成功就写文件（76-79 行），下一次运行因为『文件已存在就跳过』（65-66 行）永不重试，缺口被永久固化。tft_ablation_data.py:238,249 与 roles/sharpe23_dsh_20261114/evaluate_sleeve.py:57 都读 data/（不是 data_fixed/）。已核对：16 个交易币种在 2024-01-01..2026-09-01 内既无缺口也无 quote_volume==0 的 K 线，open_time 全部 4h 网格对齐，所以 replay 的价格/资金费输入是干净的——这是数据/训练错误，不是 replay 记账错误。同类缺陷在本仓库已量到方向：PROGRESS.md:35『补齐 2022 年缺口后，独立净夏普从 0.70 降到 0.48』。
  修法：区分 404 与请求失败（失败必须 raise）；不要用『文件存在』当完成标记，改成按月 receipt 并校验每月应有行数；把补好的目录作为唯一数据入口，或在训练/评估入口统计缺口>0 直接 fail。

## P2（36）

- **[panel-universe] universe.py:31-33,143-150**（lookahead，sharpe=inflates）  
  衍生品特征（溢价/持仓量/多空比/主动买卖比）的发布滞后默认值是 0 天（当成同一根 4h K 线收盘即可得），而生产/前向口径强制 2 天；任何 extras=True 但没显式传 extras_lag_days 的面板都在 8 个特征上带最多 2 个交易日的发布前视，且 build_panel 无法自证用的是哪个口径。
  证据：universe.py:31-33 自述『每日文件类数据（溢价指数、持仓量、多空比、主动买卖比）的发布滞后…0 = 旧口径…前向跟踪与新研究用 2』，但 __init__ 在 extras_lag_days=None 时取模块常量 EXTRAS_LAG_DAYS=0（33 行），只在 143-150 做整体平移。受影响的 8 个特征：xs_features.py:126-138 的 premium_1d / fund_surprise / oi_chg_1d / oi_chg_7d / oi_to_vol / ls_account / ls_chg_7d / taker_ratio。生产路径恰好相反：institutional_signals.py:19-20 与 68-69 对 extras_lag_days != 2 直接 raise ValueError；xs_moo_forward.py:47,79 用 2；tft_ablation_data.py:238-239 用 2；xs_lag_check.py:19 专门做 lag0-vs-lag2 对照。未传 lag 的研究脚本至少 13 个：xs_sharpe_study.py:247、xs_max.py:110、xs_moo.py:205,317、xs_dyn.py:69、xs_seq_study.py:144、xs_nn_study.py:184、xs_new_study.py:115、xs_rff.py:67、factor_screen.py:28、stec_opt.py:195、xs_nn_forward.py:43、xs_seq_forward.py:75、xs_moo_holdout.py:38,110。量级有仓库自带对照：results/xs_max/lag2_check.csv（同配置只换 lag）显示 5 神经网络组合验证夏普 2.004→1.729（lag2）、训练 1.426→0.810，PR #31 信号训练 1.519→1.068、验证 1.574→1.475。也就是说口径差本身值 0.1
  修法：把 EXTRAS_LAG_DAYS 默认改成 2，或在 build_panel 里断言 market.extras_lag_days == 2（研究要 0 必须显式传参并写进 Panel 的 provenance）；并把凡是用 lag0 面板选出的因子/权重/超参标注成 lag0-口径，不要与 frozen（lag2）的 1.673/2.504/2.547 并列。
- **[forward-pipeline] roles/forward_oos_20261114/protocol.json:64**（statistics，sharpe=deflates）  
  The registered primary metric is the annualized Sharpe of DAILY portfolio returns, but the pipeline reports the annualized Sharpe of 4h equity returns (sqrt(365*6) scaling). The two numbers are materially different on this window, so the headline numbers are not the registered statistic.
  证据：protocol.json:64 'primary: annualized Sharpe of daily portfolio returns (...)'. pipeline.py:681 calls canon.equity_stats(rep.result.equity_curve, START, 10000.), which annualizes std*(365*6)**0.5 on 444 four-hour points (frozen metrics.py:34-40); pipeline.py:572 even documents itself as 'annualized Sharpe of 4h equity returns'. Recomputed from the saved ledgers (read-only): baseline_16w__cost1 4h Sharpe -2.6963 vs daily-resampled -1.9319; iter8_multiscale__cost1 -1.9728 vs -1.4377 (444 4h points, 74 daily points). The 4h convention also makes the reported standard error in protocol.json:13 optimistic, because the -0.77 Sharpe gap between the two conventions proves intra-day serial dependence that the 'iid daily' arithmetic ignores.
  修法：Either amend the registered protocol to state the 4h equity_stats convention explicitly (the one used by all prior ledgers, which preserves comparability with 2.504/2.547), or report the daily-return Sharpe next to it. Do not silently substitute one for the other; a reader of protocol.json would reproduce a different number.
- **[legacy] ensemble_strategy.py:19-20, 466-467, 450-453**（statistics，sharpe=inflates）  
  默认风险预算 --preset round5 是看着测试集选出来的：文件自己的注释与 --preset 帮助文本都写明 round6 因「测试集 0.79 < 第五轮 1.80」而未替换默认。因此本文件产出的任何 test 分担夏普（shipped 的 returns_test.csv / summary test 行）都不是样本外，而 450-453 行的 --evaluate-test 开关只能阻止未来的重复查看，无法撤销已经发生的选择。
  证据：ensemble_strategy.py:20 原文「（第六轮：训练/验证夏普 1.26 / 2.20，但测试集 0.79 < 第五轮 1.80，按新方案须在样本外胜出，未替换默认）」；466-467 行 help 再写一次「round6 在训练/验证更好但测试集更差（信号衰减 + 换手成本），未取代 round5」；450-453 行只在 splits 里写了 test 而没打开开关时 raise，不改写历史选择。README.md:188-196 的「测试集使用记录」也记录组合策略族在测试期被多次比较（第二至第六轮方案比较、僵尸 K 线修复后重跑、固定决策时刻后重测），并明确结论：「测试期（2025-09 ~ 2026-08）在研究中被反复用来比较方案，不能再当作干净的样本外」。results/ensemble/dyn60_tiered_liq50m_band0.005_g3_n0.5_tv0.045/summary_tv0.045_sm0.5.csv 现存 test 行 sharpe=1.6780 / 年化 8.87%，正是被这条选择路径污染的数字。
  修法：把预设决策移到 train/val（round6 已另有预注册前向检验 forward_budgets.py），并在 README 与 summary 里把 test 行标注为 selection-contaminated；若必须保留 test 评估，另开未看过的时间段（如 2026-09 起的前向）作为唯一 OOS，并在代码里把已污染的 test 段改名（例如 selection 段），避免再被当作样本外引用。
- **[models-zoo] xs_new_models.py:326-330**（statistics，sharpe=deflates）  
  tft_sharpe 的端到端口标优化的组合，与它被评判的组合不是同一个：训练期用 portfolio_weights 得到“打分去均值、按 |s| 之和归一（全横截面、多空中性、gross=1、每日完全调仓）”的权重，而评判走 FastBook 生产机制（前 30%/后 30% 截断、1/波动加权、smooth=0.5、band=0.5%、单族缩放到 10% 波动）。同一份打分在两个映射下收益序列完全不同，所以“直接最大化夏普没用”这个结论无法区分“想法无效”与“目标函数与评判口径错配”。
  证据：xs_new_models.py:326-330 先 _day_grid 取 pred.sum(1)（7 期路径和）再用 xs_models.portfolio_weights（xs_models.py:242-247：c 去均值 → 除以 |s| 之和）算 ret/dw/net 并最大化 mean/std；生产口径见 ensemble_strategy.py:340-360（hold 用漂移后仓位算换手）与 xs_new_study.py:131-140（FastBook fracs=(0.3,)、smooth=0.5、band=0.005、max_net=0.5）。证据：results/xs_new/check.csv 中 tft_sharpe 独立（tv=0.045）train_oos 夏普在种子 0-4 为 -0.427、5-9 为 +0.088、10 为 -0.148，而它是唯一在样本内直接最大化夏普的变体——目标与评判不一致的典型症状；同时它的打分是 7 期和、收益只用 r1（次日），打分期限与结算期限也错配。
  修法：若要判断“端到端夏普”这个想法，训练期的打分→权重映射必须复用生产机制（top/bottom 截断 + 1/波动 + 平滑），或至少在结论里写明 tft_sharpe 的负结果只否证了这一种打分→权重映射。
- **[models-zoo] xs_new_models.py:272-280**（statistics，sharpe=inflates）  
  这个模型动物园在同一批 8 个走步窗口上训练+评估了 10 个新变体（PANEL_FIT 2 + SEQ_KINDS 2 + TFT_OBJ 3，另有 xs_nn 的 9 个对照），但 xs_new 的评估只把 12 个 case 的表打印/写进 eval.csv，既没有预注册的选择规则，也没有 xs_nn_study.decide 里那种“零能力策略期望最大夏普”门槛；表里最漂亮的那一行落在种子噪声之内，不能被当成“新模型更好”的证据。
  证据：xs_new_models.py:272-280 的注册表就是搜索空间；xs_new_study.py:161-171 只做 to_csv/print（对比 xs_nn_study.py:144-165 的 expected_max_sharpe + decide 四条件）。证据：results/xs_new/seeds.csv 单种子 train_oos 夏普跨度 master -0.425..+0.549、itrans -0.315..+0.263、lgbm_rank -0.302..+0.320，远大于集成后模型间差距（eval.csv train_oos 0.226..1.182，itrans 0.334）；results/xs_new/check.csv 换种子集后“12 信号等权”train_oos 从 0.686（0-4）到 0.814（10）、“7 个新模型”0.387..0.513，结论随种子集漂移；val 期 itrans 1.88 高于 tft 1.65，而 train_oos 期 itrans 0.33 远低于 tft 1.00——选模型区间与确认区间的排序相反。
  修法：给 xs_new 增补与 xs_nn 同口径的预注册选择规则（固定选模型区间、零能力期望最大夏普门槛、种子集事先登记），并明确禁止“看 eval.csv 挑最高一行”后再声称改进。
- **[paper-forward] paper_trade.py:82-84, 44, 496-536**（statistics，sharpe=unknown）  
  这三个前向/模拟盘脚本跑的都不是冻结协议里的 TFT 冠军：paper_trade 与 forward_test 直接构造 Ensemble 的默认（规则版 trend/xsmom/carry 三族，不含任何神经网络打分），xs_moo_forward 虽接入 NN 打分但走的是 Ensemble 的 60 天样本协方差、无 shrink/无半衰期/无 score EMA/无 horizon-γ/无结构袖套，执行币池是 data_live 里的 60 币而非冻结协议的 16 币。因此它们的权益/夏普不能作为 Iter7/8（2.504/2.547）这一候选的前向或实盘证据。
  证据：paper_trade.py:82-84 用 build_ensemble 直接返回 Ensemble(market)（signals 默认 None），DEFAULT_CONFIG 的 budget=None → ROUND5（ensemble_strategy.py:42、108），families 只有 trend/xsmom/carry（ensemble_strategy.py:96-101）；全文件没有任何加载模型/打分的代码。forward_test.py:49 同样是 Ensemble(market)。冻结协议（roles/forward_oos_20261114/protocol.json，configs.iter7_vhl15）要求 cov_halflife=25、cov_shrink=0.25、vol_halflife=15、score_ema_alphas={tft:0.42}、horizon_gamma=0.8、neural_fraction=0.6、factor_key=struct，模型为 tft_rank_cost_state（24 通道，tft_ablation_models.py:14,192），执行市场 trading_symbols=16 币（tests/test_tft_ablation_validation.py:20）；而 Ensemble 里没有任何 cov_halflife/score_ema 参数，xs_moo_forward 的 H.MODELS 是 xs_seq_models 的 14 通道 tft（xs_seq.py:19-20，xs_seq_models.py:471-472），币池来自 download.SYMBOLS（xs_moo_forward.py:76），data_live 现有 60 币。
  修法：在 README/AGENTS 的证据分层里把这三个脚本产出明确标注为"规则版 ensemble 的前向记录"，不得与 Iter7/8 并列；若要前向跟踪冠军，必须改用 institutional_execution.replay + institutional_signals 的冻结引擎与 16 币执行市场，或把 cov_halflife/shrink/vol_halflife/score_ema/horizon_gamma/neural_fraction 移植进 Ensemble 并做逐位对齐。
- **[paper-forward] xs_moo_forward.py:16-23, 51-72, 155-165**（statistics，sharpe=inflates）  
  被并排汇报的 8 个配置不是都在前向窗口开始前冻结的：_hard 变体是 2026-10-15 审查后才加的，候选族（round2 最终配置、xs_max 双资金费因子、xs_more 20 种子）也是 2026-10-14 才选定，而 evaluate 对所有配置都从 FORWARD_START=2026-08-31 起整段回放并写进 summary.csv。这些配置的"前向"数字里有约 6 周已经被看过，属于在窗口内追加的试验；只有 pit_summary（从第一次看到起记账）是干净的，而它的窗口长度又因配置加入时间不同而互不相同。
  证据：xs_moo_forward.py:16-23 明写"2026-10-15 项目审查后的改动…每个配置再记一份硬线版"（xs_hardline.py:1-8 同样标注 2026-10-15），xs_moo_forward.py:6-9 写明"最终配置（用户 2026-10-14 选定）…同时记录 xs_max 的候选…xs_more 的候选"；而 evaluate（xs_moo_forward.py:155-157）对每个配置调用 ens.latest_decision(FORWARD_START)，窗口起点统一是 2026-08-31 20:00 之后的第一个决策点（2026-09-01 00:00），与配置被定义的时间无关；summary.csv/returns_{name}.csv 因此对后加的 6 个配置给出含 6 周已观测数据的数字。DECIDE_AFTER_DAYS=180（xs_moo_forward.py:44）只控制打印话术，不做任何按加入时间截断。
  修法：给每个配置记录第一次被评估的日期（decisions.csv 已有 logged_at，但 summary 不用它），summary.csv 只从该日起算；或把 2026-10-14/15 之后追加的配置单独标为 post-hoc，不进入"前向"表；同时声明主终点是哪一个配置。
- **[risk-estimator] roles/sharpe22_collaboration_20261114/risk_estimator_02/run.py:123-157, 293-297**（statistics，sharpe=inflates）  
  主对照的点估计（mean_C3_minus_C0=-0.1188、mean_log_C3_minus_C0=-0.0647）几乎完全由单日 2024-12-03 贡献；descriptive_statistics 只输出均值 + 百分位 bootstrap，没有任何 drop-one/截尾/中位数等稳健诊断，因此报告表面上给出"C3 损失更低"，实际是单观测放大。
  证据：用 results/estimates.csv.gz（cost1/tft_rank_cost_state/scored，n=973）复算逐日 qlike_simple 差：mean=-0.11878、median=+0.11784、min=-112.67、max=+20.98。去掉 2024-12-03 一天→mean=-0.0030；去掉 |diff| 最大 5 天→+0.0089（符号翻转）。qlike_log 同样：-0.06465 → 去掉该日 +0.00152。该日 diff 占全部 973 天和的 97.5%（其余 4 天各 ≤16%）。驱动源为 TRXUSDT 24h +73.07%（w_TRX=0.0608，贡献 0.04446 中的 0.0445），y_simple=+0.04586 而 v0=5.9e-6（年化 4.65%），y²/v0=355。该行情为真实数据（data/TRXUSDT_klines.csv.gz 2024-12-03 20:00 4h bar 0.29763→0.43347，成交量 36亿），非脏数据。另两个 arm 去掉该日后仍为负（-0.0509/-0.0811），但三臂 median 全为正（+0.0675/+0.0865/+0.1178），即 C3 在多数交易日更差。我独立重写 bootstrap 得 CI=[-0.39069041,0.05473559]，与 paired_bootstrap.json 一致到 1e-8，说明区间实现正确（上限>0，报告本身的结论应为 inconclusive，这一点未被夸大）。
  修法：在 paired_bootstrap.json / summary.csv 中同时给出逐日差的中位数、截尾均值与 drop-largest-1/5 的敏感性（或改用对尾部不敏感的稳健损失统计量），并在 audit 中明确 "973 天中 1 天解释 97.5% 的均值差"；协议里 log_sensitivity_mean_pair_below 这类均值型 gate 条件同样应加稳健性前提，否则前瞻阶段会被单日极值决定。
- **[screens] xs_max.py:386-399**（statistics，sharpe=neutral）  
  _lever_job 把『验证期最大回撤』与训练期回撤并列为定杠杆约束，随后 report_* 又把同一档位的验证期列当样本外成绩报告；因此『验证期回撤 ≤ 9%』是拟合出来的量，不能用来证明 10% 硬线被守住。
  证据：xs_max.py:394 `worst = min(min(r['tr_mdd'], r['va_mdd']) for r in res.values())`，396-399 在第一个破线档位 break，411-416 把该 tv 直接用于 va_* 行输出。实测 results/xs_max/report_0-9.csv：case=现有最终配置（PR #29）、lever=定杠杆、tv=0.10 的 5-9 段 tr_mdd=-0.0680（距 9% 还有 2.2 个点）而 va_mdd=-0.0899，即部署杠杆正是被验证期回撤压住的；results/xs_max/report_sel.csv 里 B（PR #30 推荐）tv=0.105 同样是 va_mdd=-0.0871 贴住 9% 上限（tr_mdd=-0.0752），B + 溢价 tv=0.125 为 va -0.0898 / tr -0.0792。对照 results/xs_max/lever_20.csv（xs_more.py:255-261 的同一规则）在 tv=0.09 上是由训练期 -0.0847 触发的，说明该缺陷是条件性的（7 个候选里 2 个被验证期定档）。
  修法：杠杆只用训练期（或完全事前）的规则定档，验证期只做一次确认；要么改用 xs_hardline.py 的触线概率规则（不看历史回撤），要么在报告里把『定杠杆用的数据』与『验证数据』分开标注，禁止把 va_mdd 与 9% 门槛当成样本外证据。
- **[screens] xs_max.py:311-360**（statistics，sharpe=inflates）  
  组合方法网格（240 + 144 个配置）按『两批种子较差的训练期夏普』排序，但同一张表里同时打印验证期夏普并落盘成 CSV（144×2 批的 va 列），最终 4 个候选（CANDS，377-382 硬编码）与网格行之间没有任何记录化的选择规则；于是报告出来的验证期夏普是『看过 384 个配置之后』的统计量，既无多重比较校正也无区间。
  证据：xs_max.py:336-360：`ex.map(_grid_job, cfgs)` 后 352-355 只做 min 聚合，360 `df.sort_values('w_tr_sharpe', ascending=False)` 后打印的 cols 里含 w_va_sharpe；`_grid_job`（325-330）把每个批次每个阶段的 annual/sharpe/mdd/turnover/vol 全部写进行，results/xs_max/grid2.csv 有 144 行 × 39 列（含 0-4_va_sharpe 与 5-9_va_sharpe），grid.log/grid2.log 的表头就是按训练期夏普排的前 40 行附带验证期夏普。xs_max.py:377-382 的 CANDS 是手写常量（rec / rec+fund / rec+fund+rff / nn5+fund），与 grid2.csv 的行没有代码或产物级的链接。grid2.log 的 top 行是 rec+rff+fund（w_tr 1.503 / w_va 1.488），而 CANDS 的第三项正是它——选择动作发生在看表之后，无回执。
  修法：把『选择规则』写成代码（例如从 grid.csv 按 w_tr_sharpe 取前 k 并落盘 selected.json 附 sha256），并在报告里给出选择后的验证期夏普的 bootstrap 区间与 384 次试验的 max-statistic 零分布；或者干脆不在同一张表里展示验证期列。
- **[screens] xs_more.py:154-165**（statistics，sharpe=neutral）  
  xs_more 的定杠杆函数复制了同一缺陷：worst = min(tr_mdd, va_mdd)，于是 report_sel.csv / check_*.csv 里被选的杠杆与随后报告的验证期回撤互相绑定（选点批次上验证期回撤已被用到）。
  证据：xs_more.py:161 `worst = min(min(r['tr_mdd'], r['va_mdd']) for r in (evaluate(cfg, b) for b in batches))`，162-164 破线即 break。results/xs_max/report_sel.csv：B（PR #30 推荐）tv=0.105 的 5-9 段 tr_mdd=-0.0752 / va_mdd=-0.0871，B + 溢价 tv=0.125 的 5-9 段 tr=-0.0792 / va=-0.0898——两例的约束都由验证期回撤决定，而这两行的 va_annual（0.2276 / 0.2700）随后被写进 PROGRESS 的『验证期』表。注：lever_20.csv 那一步（255-261）恰好由训练期回撤触发，未受影响。
  修法：同 xs_max：定杠杆只用训练期，或把『验证期回撤』从定档约束里删掉，改为在固定档位上报告验证期回撤作为一次性确认。
- **[screens] xs_more.py:124-140**（statistics，sharpe=inflates）  
  预注册的筛选通过判据把验证期夏普算进 pass（21 个候选 × 4 个门槛，全部在同一批 0-4/5-9 数据上判），所以『通过』的三项是验证期选出来的；随后用这同一批验证期报告的夏普（1.79~2.18）不是样本外，且整体没有多重比较校正。
  证据：xs_more.py:134-136：`sh = [f'{b}_{p}_sharpe' for b in BATCHES for p in ('tr','va')]`；`df['pass'] = (df[sh] > base[sh].values).all(axis=1)`。results/xs_max/screen.csv 共 21 行（4 个构造/权重变体 + 17 个规则因子），pass=True 只有 B 贝塔中性、B + f_idio、B + f_prem 三项，判据里 4 列有 2 列是验证期。三项的验证期夏普（0-4/5-9：1.895/1.843、1.786/1.614、1.875/1.651）随后在 report_sel.csv 里继续以 2.033/1.962、1.852/1.638、1.815/1.633 出现并被当作验证成绩；而换到选点没用的种子批次立刻退化（check_15-19.csv：B 贝塔中性 tr_sharpe 0.972 低于 B 的 1.012，全部候选 tr_mdd 深于 -0.108）。四个文件里 grep 不到任何 bootstrap / 置信区间 / 配对检验（只有 optuna 的 seed）。
  修法：把 pass 判据改成只用训练期夏普（验证期只用于最终一次确认），或对 21 个候选给出族错误率（如 Šidák/最大统计量置换检验）并把通过项的验证期夏普标注为『选择后的』；同时补 10-14/15-19 的配对 bootstrap 区间作为唯一可引用的证据。
- **[sharpe-loss] xs_sharpe.py:190-203**（statistics，sharpe=inflates）  
  早停用的“内部验证段”取的是重训时点之前最后 max(20%, 90) 个决策日，这段窗口对 5/8 个重训时点落在训练期样本外（train_oos）内部、对最后 2 个重训时点落在验证期（val）内部；而 train_oos 的夏普是选变体的唯一依据、val 的夏普是条件 a/b2 的依据。因此报告里称为“训练期样本外 / 验证期”的两个数字都不是模型选择无关的：模型检查点是靠最大化同一评价区间内的模拟部署夏普挑出来的。预注册把 train_oos 写成“走步预测，全部样本外”、把 val 写成“只用于确认，不参与选择”，与实现不符，且“已知近似”清单里没有这一条。
  证据：xs_sharpe.py:194-201 k=max(n-int(n*(1-inner)), min_days), inner=0.2, MIN_INNER_DAYS=90（xs_sharpe.py:28），va 即 refit 之前最后 k 行；xs_sharpe_study.py:29-30 PERIODS 的 train_oos=[2022-01-01, 2024-06-30)、val=[2024-06-30, 2025-08-31)，xs_sharpe_study.py:51-55 每个重训时点都用它做早停。results/xs_sharpe/training.csv 的 n_va 按重训时点依次是 90, 90, 116, 152, 189, 226, 262, 299（2022-01-01 → 2025-07-01），即窗口起点约为 refit−k 天：2022-07-01 折 ≈2022-04~2022-06、2023-01-01 折 ≈2022-09~2022-12、2023-07-01 折 ≈2023-01~2023-06、2024-01-01 折 ≈2023-06~2023-12、2024-07-01 折 ≈2023-11~2024-06（以上全部落在 train_oos 内），2025-01-01 折 ≈2024-04~2024-12（约 180 天落在 val 内），2025-07-01 折 ≈2024-09~2025-06（完全落在 val 内）。val 共 427 个决策日（xs_sharpe_study.py:105 的 years 数据；diagnostics.csv days=427），其中 2025-01-01 与 2025-07-01 两折负责 243 天（≈57%），这 243 天的模型检查点都是在 val 期间的夏普上挑的。选择强度不是无害的：同一张 training.csv 里 2024-01-01 折 20 次训练的 best_step 中位数 = 1.5，即验证夏普在第一个 Adam 步之后 50 步内从未改善（patie
  修法：两种改法择一：(1) 把内部验证段截断到评价区间的起点之前（train_oos 折一律用 ≤2022-01-01 的数据做早停，val 折用 ≤2024-06-30 的数据），代价是早期折训练样本更少；(2) 全研究只在第一个重训时点上选一次 best_step（或按预注册固定步数，不做早停），所有折共用。无论哪种，都应在 PREREGISTRATION.md 的“已知近似”里写明“早停窗口与评价区间重叠”并给出受影响的决策日占比（当前 val 为 57%）。结论本身（不采用）不受影响——污染方向是抬高被选变体，去掉后 0.64 只会更低，与门槛 1.06 的差距更大。
- **[width32-runner] roles/tft_width32_20261114/run.py:142,151-152**（statistics，sharpe=unknown）  
  候选的 total_return/annual_return/volatility/sharpe_ratio/max_drawdown/final_equity 由未冻结的 metrics.py 中 equity_stats 直接覆盖，且不与 write_replay 已算出的 r.metrics 交叉校验；该模块不在 manifest 的 pin 里，也不在 BASE 的 input_manifest 里。一旦它相对生成 16 维基线 metrics.json 的版本发生漂移，32 维与 16 维就会用两套指标定义做配对比较，而全流程没有任何门禁能发现。
  证据：run.py:142 动态加载 ROOT/roles/continuous_account_20261109/run_02/source_final/metrics.py；run.py:151-152 用 equity_stats 覆盖 run.py:149 write_replay 计算出的同名字段（覆盖前没有任何 isclose 断言）；run.py:62-78 的 pins 只含 candidate_models.py/run.py/protocol.json、BASE/manifest.json、features/cache.json、18 个候选 job 文件与 8 个基线目录的 metrics.json/decisions.csv.gz/equity(.csv|.gz)，实测此处 manifest.json 共 83 个 pin，无 metrics.py；BASE 的 input_manifest 由 run_tft_ablation.py:80-86 的 ROOT.glob('*.py') 生成，只覆盖仓库顶层 *.py，不含 roles/ 与 source_final/。参照：旧流程 run_02/source_final/support.py:102-105 对同一对实现做过 rtol=1e-10 的交叉校验，本候选缺这一步。审计时该文件 sha256=9170fb4352887c6422cf020cf19d629619dabfd52eebc6559dfbff5e1e6f9cad，与 run_02/source_final/manifest.json 记录一致，即目前尚未漂移。
  修法：把 metrics.py 及其 import 闭包加入 run.py:62 的 pins（或把 equity_stats 内联为候选目录内被 pin 的源文件），并在 run.py:151 之后断言 equity_stats 的六项与 metric/r.metrics 在 1e-10 内一致。
- **[data-pipeline] backfill_gaps.py:77-83**（data，sharpe=unknown）  
  仓库自带缺口修补脚本，但产物从未并回 data/，冻结口径也没有任何『数据无缺口』的闸门，于是已经量过的数据错误可以一路走到冻结结果里。
  证据：78 行默认 --dst data_fixed，83 行 copytree 到新目录后即返回；实测仓库根目录没有 data_fixed/、没有 backfill_log.csv，PROGRESS.md:15 也承认『data_fixed 不入库、data/ 保持不变』。data/ 因此一直是带 634 根缺口的那份（见 download.py:65 条）。本脚本也从不校验补完后缺口是否归零，backfill_log.csv 只记录补了什么、不记录剩余缺口。
  修法：把缺口统计做成训练/评估的前置闸门（缺口>0 直接 fail，或显式要求 --allow-gaps），并在补数后重新统计缺口=0 写入 receipt。
- **[data-pipeline] data_loader.py:15-20,57-63**（data，sharpe=inflates）  
  load_klines 不做 quote_volume>0、缺口、去重过滤，load_all_data 又把缺资金费一律填 0，于是已下架币的『僵尸 K 线』以 0 收益、0 资金费、0 波动进入 legacy 路径，系统性压低夏普分母与成本。
  证据：data/ 共 33,870 根 quote_volume==0 的 K 线：WAVESUSDT 最后一根真实成交是 2024-06-11 08:00，之后 4,869 根收盘价恒为 1.3355；SRMUSDT 自 2022-11-15 起 3,360 根；REN/OMG/BAL/MKR/ALPHA/DEFI/SXP 同类。universe.py:111 明确把 qv==0 视为无数据，data_loader 却全部保留且不置 NaN。这 8 个币的资金费文件在 2025-06-19~2025-12-05 结束，比 K 线序列早 177~439 天，而 57 行 funding_settle.fillna(0.0) 把『桶内没有结算』与『没有数据』混为一谈，61-63 行只在整份文件缺失时才置 funding_missing。消费方 strategy.py:158-163、features.py:112-117、model.py:310-316 直接把这段 0 收益/0 成本序列当真实样本；calculate_returns:95 的 pct_change 还会把 18 根缺口算成 1 根收益（放大单期收益、缩小样本数）。
  修法：load_klines 复用 universe.py 的口径（qv>0、去重、排序、缺口置 NaN）；资金费缺失保留 NaN 而不是 0，并在 load_all_data 对覆盖率不足的币 fail-closed。
- **[models-seq] tft_ablation_models.py:1-303**（data，sharpe=neutral）  
  被审计的 tft_ablation_models.py 不是产生冻结结果的那份实现：仓库里能对齐冻结 manifest 的是另一棵树的 10,064 字节版本，本文件 15,005 字节；正在跑的 width32 矩阵打的补丁也是那份旧版本。因此"本文件的行为"与"1.673 基线/width16 结果"之间没有任何版本绑定，而本文件新增的路径（预暂存、exec_mask、horizon_gamma、model_kind/weight_decay、若干断言）从未被产出数字的运行执行过。
  证据：local_runs/tft_ablation_20261108_02/manifest.json 的 inputs 写入 tft_ablation_models.py sha256=8c00087c56af23035972dedfe627df5fa5c7ec068c78edc3d091126899713faa size=10064、xs_seq_models.py sha256=bce2308bd82a26ecb4366cbb381eab445a612a84c5025823dd192bac2cec691d size=24618；本工作树实测 shasum -a256 为 6e73ee6a06cfb4d0047c6a3e3607281a67b368d46317f470ed59ec605636e53d（15005 B）与 027b0f3b50765f9528807e42984e46fc61fc19bfb0d35711b7f3ad9fe0011ee9（28822 B）。frozen_source/tft_ablation_models.py 的 diff 显示本文件相对冻结版新增了 _prepare_block/_prestaged_batch_loss 预暂存（71-165）、exec_mask/exec_loss_weight（113-120, 146-154, 197-200）、horizon_gamma（63-68, 289-295）、model_kind/d_model/d_var/weight_decay（167-170, 218-228）、early_stop_metric（181-182, 269-272）；而 scripts/run_tft_ablation.py 的 input_paths 用 ROOT.glob('*.py') 把这两个 .py 都纳入 pin，故在本树上跑 verify_manifest(BASE) 会直接 raise 'frozen input changed'。roles/tft_width32_20261114/run.py:5
  修法：在 findings/报告里明确区分"审计对象版本"与"冻结运行版本"；若要声称审计覆盖了 1.673/width16 数字，需对新旧两版分别复核同一份清单（batching/loss/ES/预暂存语义）。同时把版本绑定写进 artifact：job.json 记录实际 import 的模块 sha256，而不是只依赖顶层 glob 的 pin。
- **[panel-universe] xs_features.py:126,139-142,147-171**（data，sharpe=unknown）  
  衍生品特征缺失被静默降级成横截面中位数 0，而且基座面板没有缺失指示/覆盖率通道：extras=False 或某币缺 *_premium/*_metrics4h 文件时不报错、不告警，模型收到的是『等于中位数』而不是『缺失』。
  证据：xs_features.py:126 `if hasattr(m, 'premium')` 为假时 139-142 直接把 8 个特征整列设 NaN，xs_rank(147-171) 再把这些 NaN 一律映成 0（与『可交易但特征在中位数』不可区分）。universe.py:157-159 缺文件直接 continue。实测 data/：81 个币有 klines+funding，只有 60 个有 premium/metrics4h（XAUUSDT/PAXGUSDT/SPYUSDT/NVDAUSDT 等 21 个完全没有）；59/60 个有 extras 的币，extras 起点 2021-12-01 比各自 klines 起点 2021-01-01 晚 334 天，于是面板起点 2021-01-07 到 2021-11-30 约 328 个决策日里，除 BTCUSDT（metrics 自 2020-12-15）外所有币的这 8/38 个特征恒为 0。TFT 侧只能自己补两个缺失指示通道（tft_ablation_data.py:19-20 的 fund28_missing_indicator / nr28_missing_indicator，176-178 构造），正说明基座面板缺这条信息。
  修法：在 Panel 里输出 coverage（每 (b, 特征) 是否可比），或至少给每个 extras 特征一个 missing 指示通道；extras 覆盖率低于阈值时 raise 而不是静默 0；没有 extras 的 21 个币在协议层面显式排除。
- **[paper-forward] paper_trade.py:113-116, 441, 528**（data，sharpe=unknown）  
  持仓币如果不在当前 DynamicMarket.symbols 里，会被静默当成 0 权重：既不计价格收益、也不写平仓单、也不收成本，而 state 又在 528 行整表重写把这个仓位永久抹掉。DynamicMarket 对缺失的 kline 文件是继续跳过（不报错），所以一个下载失败/改名/被移出的币会让账户"凭空"丢仓，权益与持仓从此与真实账户不一致且没有任何告警。
  证据：paper_trade.py:113-116 confirmed_weights 用 held.get(s, 0.0) 按当前 symbols 取权重；441 symbols = market.symbols；528 "positions": dict(zip(symbols, target.tolist())) 只写当前 symbols。universe.py:89-92 对每个 s 若 kf 不存在就 continue（不抛错），110 self.symbols = list(closes) 只含有文件的币。这不是假想：data_live 现有 60 个币、240 个文件，而冻结的 data/ 里还有 XAUUSDT/PAXGUSDT（data_live 中 0 个匹配），说明文件集合确实会变。
  修法：加载后对 state['positions'] 与 symbols 做集合差：出现消失的币就转入"不可标记持仓"清单，用 settle 最后价格结算并在订单里强制平仓（等价于 _is_delisted 的路径），同时写 WARNING/告警文件；不要在 save_state 时无提示地丢弃这些键。
- **[accounting] backtest.py:270-272**（execution，sharpe=unknown）  
  共享回测引擎对每个币无条件施加 config.STOP_LOSS_PCT=3% 的路径止损，构造函数没有任何开关可以关闭它；而冻结协议的执行引擎 institutional_execution.replay 主循环完全没有止损。因此所有经 Backtester.run 产出的夏普（signal_research 的因子筛选闸门、strategy.py 的 MLP、compare_models、scripts/compare_mlp_turnover）都带了一层协议账本里不存在的路径依赖风控，与协议口径不可比。
  证据：backtest.py:270 `stopped = stop_loss_triggered(self.position_weights(), self.entry_prices, previous_close)` 在每次调仓前无条件执行，271-272 立即以 current_open 强制平仓；`Backtester.__init__`(37-39) 只暴露 initial_capital/trading_fee/slippage/retain_rank/no_trade_band/liquidate_at_end/decision_hour，没有 stop 参数；阈值来自 config.py:44 `STOP_LOSS_PCT = 0.03`。对照 institutional_execution.py:272-305 的 replay 主循环只有 mark_to_market/_settle_funding/decide/batch_rebalance，全文无 stop_loss_triggered 调用；docs/institutional_20261108/protocol.json 的键里也没有止损项（另有 'path_dependent_stops' 说明其被排除）。signal_research.py:22 的 POLICY 只能传 retain_rank/no_trade_band/liquidate_at_end/decision_hour，无法关闭止损。
  修法：给 Backtester 增加 stop_loss: bool|float|None 参数（None=不启用，当前行为改为显式 opt-in），并让协议/筛选路径显式传 None；若必须保留止损，把 stop_loss_pct 写进 metrics 与任何跨引擎对比的口径声明里。
- **[live-path] nn_ew_live.py:469-470, 511-512, 649, 70, 897**（execution，sharpe=unknown）  
  实盘把目标权重换成名义额后交给 binance_futures.plan_orders，后者对 notional < max(MIN_ORDER_USDT=6, min_notional) 的币直接丢弃且不产生任何 order 行；而 reconcile 的"通过"阈值恰好是同一个 6 USDT/币，所以被丢弃的调仓永远算 ok、永远不告警；decide 仍然把目标权重写进 state.positions，cmd_status 因此展示一个账上并不存在的组合。--capital 越小吞掉的越多：capital ≤ 400 USDT 时单币目标名义额（gross≈0.35 摊到 ~24 个币 ≈1.5% 权益）全部 <6 USDT，一笔开仓单都发不出去，账户空仓却显示 24 个币的持仓。
  证据：nn_ew_live.py:469-470 `tn = {s: float(w)*b ...}; orders = self.c.plan_orders(tn, self.held, self.prices)`；plan_orders 的尺寸过滤在 binance_futures.py:250-252（`if not (tgt==0 and cur!=0) and (notional < max(min_order_usdt, f['min_notional']) or abs(delta) < f['min_qty']): continue`），MIN_ORDER_USDT=6.0 在 binance_futures.py:29；这种被过滤掉的单不会出现在 orders df 里，因此 nn_ew_live.py:471-488 的处理链（只有 plan_orders 显式返回 'skip' 键时才告警，474-477）看不到它。nn_ew_live.py:511-512 `"ok": abs(gap) < max(binance_min_order(), flt.get(s,{}).get('min_notional',5.0))` 与过滤阈值是同一个 6 USDT，所以 518-523 的告警对"被过滤造成的差"永不触发，与文件头 31 行"下完对账，有偏差就告警"的承诺相反。band=0.005（:70）意味着回测只交易 ≥0.5% 权益的单币变化：capital=1000 时 0.5%=5 USDT，[5,6) USDT 这一整段被吞；capital≤400 时连通不稳的单币目标名义额都进不去。:649 `positions=as_dict(target, symbols)` 记录的是目标而非成交；:1028 `print(f"持仓 {len(pos)} 个币，总杠杆 ...")` 直接把它当实际持仓打印。:897 只校验 `a.capital and a.capital > 0`，没有任何最小资金门槛。
  修法：把"目标-实际"的差单独按权益比例汇总并告警（阈值远低于 MIN_ORDER_USDT，例如 0.05% 权益，而不是等于过滤阈值）；被尺寸过滤掉的币也写进 orders/<tag>.csv（status=SKIPPED_SIZE），让回执可审计；on 时校验 capital ≥ MIN_ORDER_USDT/band（≈1200 USDT）否则拒绝，或按资金自动下调 band；state 里区分 target 与 achieved（用 live_qty）。
- **[panel-universe] xs_features.py:174-194,187,199-200,75,113-138**（execution，sharpe=inflates）  
  冻结口径宣称『00:00Z 前一根 bar 信号、下一根 bar 开盘成交（4h 延迟）』，但面板的特征与标签都以 close[bars]（00:00 bar 的 04:00 收盘）为观察与成交价：最后一根被当作输入的 4h K 线恰好在成交瞬间才收盘，实际延迟是 0 而不是 4h。
  证据：xs_features.py:187 用 m.settle_close[e]/m.close[bars] 定价，bars 是 hour==0 的 00:00 bar（199 行），其 close 在 04:00 才确定。raw_features 的每个窗口右端点都是同一根 bar：75 行 r_4h = 该 bar 自身收益，113-117 行日成交额/Amihud/dvol 含该 bar 的当期桶，121-124 行资金费含该 bar 的当期桶，126-138 行 OI/溢价/taker 也取当期桶。universe.py:88-135 根本只加载 close/quote_volume/funding/extras，没有 open 列，所以本模块无法按『下一根 bar 开盘』定价。执行引擎确实按 open 成交（institutional_execution.py:252 载入 open、277 op=opens[p]、285-293 用 i=j+1），于是 close[bar j] 与 open[bar j+1] 是同一时刻——『4h 延迟』只成立于 bar 标签层面。collab/codex/lookahead_review.md:15,17 声称『严格滞后 4 小时，execution_time - signal_time == 4h』并把可见数据上界写成『≤ d 00:00 bar 收盘』，与 institutional_signals.py:21 + xs_features 实际使用的 close[bar 04:00] 不符，那份 0-前视结论是建立在这个误读上的。价格水平本身影响很小：我实测 16 个交易币 2024-2026 的 close[t]→open[t+1] 差，中位 0.014 bp、均值 0.52 bp、p99 5.6 bp；真正的问题是『信号与成交同时刻、没有任何计算/下单余量』——所有依赖当期桶的通道都要求在 04:00:00.000 完成信号计算并下单。
  修法：二选一并写进协议：(a) universe 增加 open 列、forward_returns 按 open[bars+1] 定价；(b) 把决策 bar 换成 20:00 bar（信号 00:00 收盘可得、次日 00:00 open 成交），恢复真实的 4h 缓冲。若保留现约定，就把『零延迟』明确写进协议并给出敏感性（延迟 1 根 bar、或按 open 成交后的夏普）。
- **[paper-forward] paper_trade.py:455-466, 476-477, 496-536**（execution，sharpe=neutral）  
  模拟盘的成交价固定在决策 K 线收盘 close[t_star]（= 冻结口径里下一根 bar 的开盘 04:00Z），但 run_once 从不检查这个成交时刻距本次运行有多久：在 00:00–04:00Z 运行（决策 K 线本身的自然时点）时成交价必然滞后 20–24 小时，status 仍返回 ok 并写出订单与权益。结果是账户权益恒等于按冻结口径回放的回测路径，而非可执行记录；任何实盘按运行时刻成交都会得到另一条路径，账本永远看不到执行漂移。
  证据：用 expected_decision_time 的公式复算：now=2026-11-15 00:06 → 决策 K 线 2026-11-14 00:00，成交时刻 2026-11-14 04:00，滞后 20.1h；now=2026-11-15 03:00 → 滞后 23.0h；now=2026-11-15 23:50 → 滞后 19.8h（只有 04:05Z 附近约 0.1h）。两道闸门都放行：paper_trade.py:455 的 risk.check_staleness(market.index[-1], now) 只按最后一根 bar 的开盘时刻算年龄（risk.py:30 阈值 12h，因此 23h 前的成交时刻完全在阈值内），paper_trade.py:464 只比较 decision['timestamp'] < expected（此时两者相等）。paper_trade.py:476-477 把权益漂移到 t_star 收盘，519-524 用 t_star 的成本率写 orders.csv，而 build_orders 的列只有 symbol/side/target_weight/delta_weight（paper_trade.py:381-387），既无决策时刻也无参考价；日志 457-458 打出决策 K 线但不告警滞后。
  修法：在写订单前断言 |now − (t_star 收盘时刻)| <= 容忍度（例如 1–2 小时），超出时返回新状态 late_fill 且不推进 state/权益；或干脆把成交价改为运行时点可观测的价格（最新一根已收盘 bar 的收盘/当前标记价）并另记 fill_time/fill_price；orders.csv 必须带上 decision_time、intended_fill_time 与参考价，让滞后可审计。
- **[paper-forward] xs_moo_forward.py:102-125, 178-190, 211-217, 246-251**（execution，sharpe=unknown）  
  所谓"当时真能下的单"的 pit 账本无法证明可执行：pit_returns 一律按信号 bar 自己的收盘价 close[t] 成交，而 log_decision 是在 train() 之后才写的——每次数据前进都要重新训练全部模型（检查点文件名带 _to<数据末日>），所以决策日志的写入时刻通常比成交时刻晚数小时；日志里记了 logged_at 和 data_end，但 pit_returns 只读 decision 与 weights，这两个能暴露滞后的字段从未被使用，也没有任何新鲜度闸门。构建测试还把"pit 等于回测"当作正确性断言，说明它按设计就是回放。
  证据：xs_moo_forward.py:246-251 main() 先 train()（102-117：jobs 覆盖 5 个模型 × 每个重训时点 × 10 种子 × 2 组）再 evaluate()；155-157 用 latest_decision(FORWARD_START) 取最后一个已收盘的 00:00Z bar 作决策，178-190 log_decision 记录 logged_at/data_end/extras_lag_days，185-188 的 weights 只按当前数据算；pit_returns 199-206 只读 r['decision'] 与 r['weights']，213-217 用 ens.close[t] 作成交价与计价起点。tests/test_forward_pit.py:64-70 直接断言 pit['net'] == 回测 net（atol=1e-12）。对比：paper_trade.py:455-466 与 forward_test.py:78-82 至少还有数据滞后检查，本文件没有。
  修法：在 log_decision 里同时冻结成交价快照（写日志时刻的标记价）与 intended_fill_time，并在 pit_returns 里按该快照成交（或至少断言 logged_at <= 成交时刻 + 容忍度）；对 logged_at 晚于成交时刻的记录单独计数并告警（类似 paper_trade 的 missing_mark 计数器），否则 pit_summary 只是第二次回测。
- **[signals] signal_research.py:73-74**（execution，sharpe=unknown）  
  因子筛选引擎（evaluate → backtest.Backtester）恒定启用 3% 单币止损，而冻结协议的执行引擎 institutional_execution.replay 完全没有止损；因此该文件产出的 training_sharpe / gate 夏普与协议口径的 1.673、2.504、2.547 不可比，选出的因子方向可能由止损几何而非信号本身决定。
  证据：backtest.py:270-272 无条件调用 stop_loss_triggered(...) 并在下一根开盘平仓，阈值取 config.py:44 STOP_LOSS_PCT=0.03；institutional_execution.py 全文 grep 不含 'stop'，replay 主循环（275-311 行）只做 target_weights/decide/batch_rebalance；docs/tft_ablation_20261108/protocol.json 的 execution 块声明 'module: institutional_execution.replay unchanged'，字段仅有 fee/slippage/min_dqv/band/smooth/terminal_liquidation 等，无止损项。该止损并非死代码：同引擎保存的一次运行 results/trades.csv 中 5914 笔成交有 778 笔 reason='stop_loss'（13%）。signal_research.evaluate 的 POLICY 只传 retain_rank/no_trade_band/liquidate_at_end/decision_hour，没有关闭止损的开关。
  修法：在 Backtester 增加 stop_loss_pct=None 的显式开关，evaluate 里传 None；或让筛选/门控直接跑 institutional_execution.replay，保证 selection.json 与 gate.json 的夏普来自协议引擎。并在 gate 说明中禁止把该夏普与协议口径数字并列。
- **[signals] signal_research.py:73-74, 87**（execution，sharpe=inflates）  
  筛选引擎没有资格掩码：既不带 market.eligible（上市满 150 天）与 daily_quote_volume>=50e6 的 min_dqv 过滤，也不按可交易性进入横截面；而 coverage/active_days 用『信号非缺失且>=8 个币』统计，把不可交易币也算成有效宽度，于是 selection 的 coverage>=.9、active_days>=200 门槛判的是信号可用性而不是真实可交易宽度。
  证据：signal_research.evaluate（58-96 行）只拿到 data 字典和 scores 表，全程没有 market 对象；xs_features.build_panel:207 用 mask = m.eligible(t) & (m.daily_quote_volume(t)>=min_dqv) & isfinite(close)，institutional_execution.context:86-91 用 market.eligible(t) & dqv>=min_dqv & isfinite(score)，protocol.json execution.min_dqv=50000000；两者都被 signal_research 绕过。coverage 在 87 行由 decision_scores.notna().sum(axis=1).ge(8) 得到，而 scores 来自 load_inputs 的 rank_scores（16-20 行），其 only-notna 计数不含任何资格判定。触发条件：任一决策日存在上市不足 150 天或日成交额低于 50e6 的币（2021-2022 新上市段、以及部分二线币的清淡期），它仍被排序、被持有，并按 4bp+5bp=9bp 单边成本成交。
  修法：load_inputs 返回 market（或返回与 scores 同轴的 eligible/dqv 掩码），在 evaluate 前把不可交易格子置 NaN 并让 coverage/active_days 用同一掩码计算；顺带把 universe.SLIPPAGE_TIERS 的分档滑点用于这些币。
- **[audit-snapshots] roles/sharpe22_collaboration_20261114/candidate_audit_01/run_audit.py:178-181**（risk，sharpe=unknown）  
  The only audit test that can detect a causal/lookahead error in risk-based sizing (independent 60-day-log-return C0 recomputation compared against the recorded ex_ante_vol) is gated on 2 of the 4 configs, so the 16 opt_pre24_structural_* cases - the Iter7/8 candidates carrying the 2.504/2.547 point estimates - are stamped `status: passed` although their risk reproduction fails by an order of magnitude above the gate threshold, with 32-159 bars above the 5% vol budget. Because those strategies size with a 15d EWMA inverse-vol model rather than the C0 covariance projection, the stored numbers are inapplicable rather than a genuine pass or breach, and nothing in audit.json or COMPLETE.json distinguishes the two readings.
  证据：run_audit.py:179 `if cfg in ('baseline_16w', 'opt_frozen_risk_control')` is the only place `risk` is compared to `row.ex_ante_vol`; line 189 unconditionally writes `'status': 'passed'` for every case (also line 272 for the whole report). Measured in accounting_formal/*/audit.json: baseline_16w and opt_frozen_risk_control all have max_difference_from_reported_risk 1.2e-16..2.2e-16, days_over_original_5pct_budget=0, max_annual_c0_risk=0.0500; opt_pre24_structural_ema_vhl15 / opt_pre24_structural_multiscale_ema (all 8 spans x 2 costs) have max_difference_from_reported_risk 1.008e-02..1.393e-02, days_over_original_5pct_budget 32..159 (continuous: 159/5844 and 158/5844), max_annual_c0_risk 0.0580..0.0618, status 'passed'. The mismatch is by design (snapshot/reported/ledgers/.../metrics.json config_label 'Iter 7 ... + 15d EWMA Inv-Vol (vhl=15, a=0.42)'), i.e. the C0 estimator in risk_under_ori
  修法：Emit two separate verdicts per case: `cash_reconstruction: passed` and `risk_model_reproduced: passed|not_applicable|failed`, and set `risk_original_c0: null` with a reason string for configs whose sizing estimator is not C0 (or record `risk_estimator: 'ewma_invvol_15'` read from the ledger). Add a top-level counter `cases_with_unverified_risk: 16` in COMPLETE.json so `status: passed` cannot be re
- **[data-pipeline] update_data.py:123-131**（crash，sharpe=unknown）  
  增量更新只从最后一根往后追加、从不回扫中间空洞：一次每日文件缺失就留下永久缺口，而 data_live 的指纹回执只记录最后时间戳，这个洞能通过所有闸门。
  证据：实测 data_live/1INCHUSDT_klines.csv.gz 在 2026-10-27 20:00 → 2026-10-29 00:00 缺 6 根（整整 2026-10-28 一天），而 data/1INCHUSDT_klines.csv.gz 同期无缺口——这个洞是 update_data 自己造成的：10-28 的每日文件那次没拿到（125 行 raw is None 就跳过），10-29 拿到了，max(open_time) 前移后下一次 date_range 的起点（123 行 last.normalize()）越过空洞，永不回补；_recent_klines 也只从 max(open_time)+4h 开始（71 行）。data_live 现共 24 个文件带缺口、640 根（含自 data/ 继承的 2022 年洞）。roles/forward_oos_20261114/pipeline.py:177-194 的 data_live_fingerprint 只统计每份文件的 last/rows 与 sha256，不做连续性检查，所以前向 OOS 的『数据回执』对这种洞是假成功。
  修法：每次更新后对每份 K 线做 4h 网格连续性检查（缺口立刻用每日文件/REST 回补），并把 gap_count 写进 fingerprint 且要求为 0。
- **[models-seq] xs_seq_models.py:527, 534-535, 543-552**（crash，sharpe=unknown）  
  fit() 可以在完全没训练（或训练后参数已是 NaN）的情况下静默返回一个模型：best 在训练前就被初始化成未训练权重，早停判据 `vl < best_loss - 1e-6` 对任何非有限 vl 恒为 False，全程没有一条非有限损失/梯度断言，也没有任何"是否真的更新过参数"的检查；调用方只能从 predict.epochs 看到"训练了 N 轮"。
  证据：xs_seq_models.py:527 `best, best_loss, bad, epochs = copy.deepcopy(model.state_dict()), np.inf, 0, 0`（best = 第 0 轮随机初始化权重）；534-535 空批只 `continue`，不计数；543-545 `vl = tot / max(sum(ok), 1.0)`，验证集为空或全部标签无效时恒为 0.0；546-551 `if vl < best_loss - 1e-6` 对 NaN 为 False，于是 bad 递增、5 轮后 break；552 `model.load_state_dict(best)` 装回的是未训练权重。全文件无 `if not torch.isfinite(loss)` / `error_if_nonfinite` / `if not days: raise`（对照 tft_ablation_models.py:252-253 有非有限损失断言、261-262 有 `no inference-eligible observations in split` 断言、209-211 有"训练/验证必须有有效标签"断言，说明作者知道该不变量）。触发条件：(a) F 含 NaN/inf（fit 不校验 F，见下一条）或某步参数变 NaN → loss 变 NaN → 永久 bad → 返回随机权重；(b) va_rows 为空或全部标签 NaN → vl=0.0 立即"最优"，返回第 1 轮模型但仍报 epochs>=1。下游 nn_ew_live.py:262 `xs_seq_models.fit(...).model` 直接 torch.save 并在 predict_scores 里载入交易（nn_ew_live.py:316-326），没有任何指标门槛，因此"假成功"会传导到模拟盘/实盘打分。
  修法：在 fit 里：(1) 断言 x/参数梯度/loss 有限，NaN 时 raise（照抄 tft_ablation_models.py:252-253 的写法，并给 clip_grad_norm_ 加 error_if_nonfinite=True）；(2) 统计实际 optimizer.step 次数，为 0 时 raise；(3) 断言 va_batches 非空且 sum(ok)>0；(4) 把 best_loss/best_epoch/是否早停/是否真的训练过写进 predict 的属性并落盘到 job.json，让 nn_ew_live 的 _train_job 能拒绝保存未训练模型。
- **[paper-forward] forward_test.py:23, 28-29, 84**（crash，sharpe=neutral）  
  gold_monitor() 无条件在 data_live 里构造 DynamicMarket(["XAUUSDT","PAXGUSDT"])，而当前 data_live 已不含这两个币的任何文件；因此 python forward_test.py 每次都会在最后一步抛 ValueError 退出（非 0），而此前 forward_returns.csv / latest_weights.csv 已写出——产物看起来是新的、进程实际失败了。黄金监控这一段（本文件的主要用途之一）从来不会执行。
  证据：forward_test.py:23 LIVE = data_live，28-29 DynamicMarket(["XAUUSDT","PAXGUSDT"], data_dir=LIVE)，84 g = gold_monitor()；实测 ls data_live 共 240 个文件 / 60 个币，grep -ci xau = 0；同样两个文件在 data/ 中存在（data/XAUUSDT_klines.csv.gz、data/PAXGUSDT_klines.csv.gz），说明它们只被放在了冻结目录。两个都缺 → universe.py:107-108 raise ValueError("没有可用的 K 线数据")；只缺一个 → forward_test.py:32 的 lp["PAXGUSDT"] 直接 KeyError。旁证：results/forward/gold_monitor.csv 停在 time=2026-09-27 20:00、forward_returns.csv 停在 2026-09-30，之后没有再产出。
  修法：把 gold_monitor 改为可选（try/except 或 data_dir 里两文件都存在才调用），失败时打印一条 WARNING 并把 gold_monitor.csv 写成 stale，不要让整段前向检验以非 0 退出；或者在 update_data 里把这两个币重新纳入 data_live。
- **[accounting] backtest.py:276-281**（robustness，sharpe=unknown）  
  决策 K 线上如果该截面的预测全部不可用（NaN），整次调仓被静默跳过：既不开新仓，也不平掉已经不该持有的旧仓，而且 BacktestResult 里没有任何计数器/日志暴露“这次调仓被跳过”，形成假成功（净值曲线照常前进）。
  证据：backtest.py:277-278 用 np.isfinite(preds[j,k]) 过滤并剔除 stopped；280 `if pp:` 为空时直接跳过 281 的 self.rebalance(...)，而负责“平掉不在目标里的持仓”的逻辑在 rebalance 内部（189-191 held - set(target_positions)）。BacktestResult(21-29) 的字段里没有 skipped_rebalance/skipped_decision。signal_research.py:68-70 必须额外写 `missing_all`→`prediction_frame.loc[missing_all] = 0.0` 才得到“缺信号即清仓”，证明引擎默认语义是“沿用旧仓”。注意显式的 0 预测是能正确清仓的（position_manager.predictions_to_signals 全 0 → allocate_portfolio 返回 {}），只有“缺失”走静默路径。
  修法：pp 为空时显式用空目标调用 rebalance（清仓）或至少把该次决策从 positions_history/metrics 里计数暴露（如 skipped_rebalance_count），由调用方决定语义。
- **[data-pipeline] update_data.py:41-53**（robustness，sharpe=unknown）  
  _get 把网络失败吞成 None，上层当成『没有新数据』；再叠加 10 天陈旧阈值，一次持续十几天的故障会把这个合约永久判成『已下架』，而脚本退出码为 0、日志里没有错误行。
  证据：41-53 行重试耗尽后 return None；67-68、86-87、106-107、171-172 全部把 None 与 404 同等对待（continue/break）；62-63 与 166-167 只要落后 ref 超过 STALE_DAYS=10 就 return 0（注释写『已下架』）；219-220 行把这类合约与真正下架的合并打印成『无新数据/已下架 {skipped}』。因此『限频/断网』与『确实下架』在产物里不可区分，且一旦跨过 10 天阈值就再也不会重试。
  修法：区分 404 与请求失败：失败必须 raise 或写 error 并使退出码非 0；陈旧判定改成『连续 N 次成功 404』才认定下架，并把判定结果与原因写进回执。
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:104-131**（robustness，sharpe=unknown）  
  verify_cache_provenance 在"什么都没验证"或"误差超限"时都会硬编码返回 status='passed'，审计回执核验形同虚设。
  证据：108 行 `if shared_dir.exists():`、112 行 `if r_path.exists():` 让 H=1..7 回执目录/单个回执缺失时静默跳过；114-121 只把 rec['sample_max_abs_error'] 累加进 max_horizon_err 和列表，从不与任何阈值比较（对比 99-100 行 sum parity 有 1e-6 断言）；124 行 `'status': 'passed'` 是无条件字面量。rec['plan']['checkpoint_sha256'] 也被原样抄进报告，从未与 job.json 的 state_dict.pt 哈希比对。同理 96-100 行：np.nanmax 在全 NaN 数组上只发 RuntimeWarning 返回 nan，`nan > 1e-6` 为 False 且 `max(0.0, nan)` 保持 0.0，于是"两边同为全 NaN"会被记成 0 误差通过。触发条件：roles/sharpe22_collaboration_20261114/horizon_ic_01/shared 被清理/改名（status 仍 passed 且 verified_per_horizon_cpu_receipts=0），或某回执 sample_max_abs_error=1e-1（仍 passed）。当前实测回执 18/18 存在、误差 1.34e-07，故仅削弱审计结论的可信度，不影响已出数字。
  修法：对 rec['sample_max_abs_error'] 设阈值断言（如 1e-6），缺失回执时 raise 或写 status='incomplete'；把 rec['plan']['checkpoint_sha256'] 与 meta['files']['state_dict.pt'] 比对；把 nan 视为失败（np.errstate + if not np.isfinite(err): raise）。
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:652-679**（robustness，sharpe=unknown）  
  A degenerate replay (zero eligible coins -> all-zero targets) passes every audit gate and is reported as status 'passed' with Sharpe 0.00, which is exactly the failure mode this window is supposed to detect. Nothing asserts that the replay actually traded or that eligibility stayed non-degenerate.
  证据：institutional_execution.replay: context() returns an empty idx when fewer than 2 coins are eligible (institutional_execution.py:88-94) or before 60*D bars (:92-94); target_weights returns zeros for len(idx)<2 (:152-155); decide() then returns zeros, but the decision row is still appended (institutional_execution.py:292-300), so len(decisions) stays 74. With zero trades/funding, the audit's cost block (pipeline.py:652-666 'if len(trades)'), funding block (:659) and terminal-inventory block (:665) are skipped entirely; gross/net/max_coin are computed on all-zero weights and pass (:675-679); equity stays exactly 10000, so std=0 and canonical/Backtester Sharpe are both 0.0, giving sharpe_diff=0 (:682-684) and identical annual_return/vol/mdd (:685-687). audit.status is then written as 'passed' (:707). 'min_eligible_count'/'mean_eligible_count' are recorded (:700-702) but never threshold-check
  修法：Add hard gates before writing the audit: assert n_trades > 0 per decision day, assert min_eligible_count >= some floor (e.g. 2*frac*n or the frozen-pool expectation), assert equity_curve.std(diff) > 0, and assert campaign coverage (>= 60*D bars of lookback plus no missing bars) explicitly rather than relying on vacuous 'if len(trades)' branches.
- **[live-path] nn_ew_live.py:632-637**（robustness，sharpe=unknown）  
  总杠杆合理性检查拒单是静默失败：只写一行日志 + 一行 ledger，既不调用 alert()（Mac 通知 / NN_EW_ALERT_WEBHOOK 是唯一的运营告警通道），也不设置 state.risk_error，也不 save_state。后果是策略无限期停止调仓而运营方收不到任何通知；并且因为 last_decision_time 不推进，launchd 每小时都会重新 build_market + 推理 5 模型×10 种子再拒一次。
  证据：nn_ew_live.py:633-637（`san = risk.sanity_check_gross(...)`；`log(...)`；`ledger(paths, "rejected", state, ...)`；`return {"status": "sanity_failed", ...}`，没有 save_state / alert / risk_error）。对照 risk.py:141-144 的文档契约："ok=False means: refuse to submit these orders and raise an alert"。重试放大：cmd_run 的早退闸门在 :808（`state['last_decision_time'] >= expected`），拒单不改它，于是 :811-827 每小时的 download/建面板/推理全部重跑一次；返回路径 :1095-1098 只捕 AccountBusy，main 以 0 退出。现有测试 tests/test_production_kit.py:418-425 只断言 status=='sanity_failed'，不覆盖告警。
  修法：拒单分支加 alert()（带 gross/limit）与 state['risk_error']= 原因，并把 last_decision_time 推进到该决策 bar（或记录 last_reject 时间戳，只允许在数据/配置变化后重试），避免每小时重复推理；ledger 增加 rejected 连续计数。
- **[width32-runner] roles/tft_width32_20261114/audit.py:33-44**（robustness，sharpe=unknown）  
  所谓独立审计并没有把 scores.npy 与 state_dict.pt 绑定：它只比较 state_dict 的张量形状/设备/有限性/元素数，从不 load_state_dict 后用 predict_with 重算分数，也不读 job['history'] 判断训练是否真的发生。唯一的重载一致性检查只在 smoke 阶段执行，因此 scores.npy 与 job.json 内自记哈希自洽的一对文件即可拿到 status=passed —— 未训练或被替换的分数数组也能通过，而宽 32 的全部结论都建立在这些数组上。
  证据：audit.py:38 `state=torch.load(...)`，38-41 仅比较 shapes、device.type、isfinite、numel；audit.py:43-44 用 frozen.validate_job（run_tft_ablation.py:267-279，校验的是 job.json 内 files 自记的 sha）与 cache mask；audit.py:34-37 只读 plan/device_evidence/best_epoch/epochs，全文件无 predict_with/load_state_dict 调用（grep 计数 0）；run.py:175-177 的 checkpoint 重载对比位于 `if smoke:` 分支，formal 不执行。
  修法：在 audit.py 中对每个 job 载入 state_dict 到 TFT(24,d=32,60)，用 predict_with(cache['enhanced'],cache['mask'],plan['prediction_rows']) 复算并要求 allclose(scores.npy)；同时校验 history 的验证损失序列与 best_epoch 一致（训练确实发生过）。

## P3（121）

- **[data-pipeline] update_data.py:123**（lookahead，sharpe=inflates）  
  溢价指数/持仓量补到 today-1，而这类每日文件 D+1 才发布，extras_lag_days=0 的调用方在 00:00Z 决策时会读到当时还不存在的桶。
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:226-237**（lookahead，sharpe=unknown）  
  seed_paths 的第 i 行与 panel.timestamps 的第 i 个日期之间是纯位置对齐，全程没有任何断言；一旦任一侧少/多一行（或起始 warmup 约定变化），整条分数序列会整体移位一天，而不会崩溃。
- **[models-seq] xs_seq_models.py:562-576**（lookahead，sharpe=unknown）  
  predict_with 把"第 i 行输出"与"调用方 rows 的第 i 行"纯位置对齐，对 rows 不做单调性/唯一性/范围校验，重复行会被静默覆盖。任何错序或重复都会让整条打分序列相对决策日平移一天，而不会崩溃——下游（以及 roles/strategy_optimization_20261114/evaluate_and_plot.py 之类的位置对齐读取）不会有任何察觉。
- **[panel-universe] universe.py:63-77,73-74**（lookahead，sharpe=unknown）  
  align_funding 判定『合法空桶=0』要看下一笔结算是否存在、且与上一笔相距 ≤8h，因此同一根已收盘 bar 的资金费取值不是前缀不变的：未来出现的一笔远隔结算会把历史上本来是 0 的桶改判成 NaN。
- **[accounting] accounting.py:29**（accounting，sharpe=unknown）  
  同一个“唯一记账实现”里没有清算/破产分支：当 1+net <= 0 时用 max(1+net, 1e-6) 兜底，把漂移后的仓位放大到 1e6 量级，而不是清零/爆仓；随后 net 变成天文数字、equity 经 cumprod 变负，performance 仍照常输出年化与夏普。这与 backtest.py 的 _liquidate/破产停止（286-287、360-364）行为不一致。
- **[accounting] backtest.py:263-266**（accounting，sharpe=deflates）  
  开盘资金费结算后权益<=0 的爆仓分支在 bar 的“开盘”时刻写一条权益记录，而下一次迭代正常路径是在 bar 的“收盘”时刻记录；由于 248-250 已保证网格连续，两者时刻完全相同，于是 equity_curve 出现重复时间戳（非唯一索引）并多出一根 0 长度的伪 bar。calculate_metrics 把它当成一根真实 4h bar 计入 returns，年化年数与夏普分母被摊薄，同时破坏仓库自身 canonical 校验要求的 index 唯一性。
- **[accounting] backtest.py:342**（accounting，sharpe=inflates）  
  资金费事件的合法区间上界写成 `times < ns[-1] + 4h`，恰好落在窗口最后一根 bar 收盘（=ns[-1]+4h）的那笔结算被整条丢弃；而 run/replay 正是在这个时刻做 terminal 清仓（288-291），该结算发生在清仓前一刻，经济上应由当时的持仓承担。这与模块文档承诺的“2h/4h 结算周期的结算点不会被丢弃”在窗口边界上失效。
- **[accounting] backtest.py:326-334**（accounting，sharpe=unknown）  
  当帧里没有 funding_events、只有 funding_settle 列时，整桶结算被整块写进 boundary（等价于“开盘精确结算”，记在调仓前的旧仓），inside 恒为 0 且无任何告警。对 1h/2h 结算周期的币，落在 bar 内的结算被系统性地错记到旧仓，新开的仓逃掉它本该承担的资金费。
- **[audit-snapshots] roles/sharpe22_collaboration_20261114/candidate_audit_01/reconstruct.py:51-54**（accounting，sharpe=neutral）  
  The exact-open vs intrabar funding classification is an exact-equality test on raw millisecond timestamps, so settlements recorded 1-26 ms after a 4h boundary take the `new_units_intrabar` path and are charged to the post-rebalance book, contradicting the stated rule 'old book at exact open'. On the 32 audited cases this happens to be numerically harmless because every execution is at 04:00 while every settlement is at 00/08/16, but the audit still reports 35% of settlements as 'intrabar', and any candidate that rebalances on a settlement bar would be silently charged funding on the freshly traded book.
- **[core-engine] institutional_execution.py:283**（accounting，sharpe=unknown）  
  On the bankruptcy exit the equity curve records a point at the bar OPEN time, which duplicates the timestamp the previous iteration already wrote for the same instant, so equity_curve gets a non-unique index and calculate_metrics counts one extra zero-length 4h period. Same defect does not exist on the normal intra-bar liquidation path (line 303-309 records at ts+4h).
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:649**（accounting，sharpe=neutral）  
  The 'per-bar cash identity' gate is a tautology: equity is defined as initial + price_pnl + funding_pnl - trading_cost by construction, so the check cannot detect the accounting errors it is presented as ruling out (e.g. a funding sign error, double-counted cost, or missing notional).
- **[legacy] ensemble_strategy.py:421-431**（accounting，sharpe=unknown）  
  夏普/波动的分母口径与冻结协议不一致：本文件用「日频净收益 + 总体标准差 ddof=0 + √365」，协议路径（institutional_execution 的 4h 权益曲线 → calculate_metrics / equity_stats）用「4h 权益点 + ddof=1 + √2190」。同一份 P&L 在两套口径下不是同一个数，跨引擎比较 0.02~0.06 的夏普差会被口径本身吃掉，而这正好与 Iter7/8 的 2.504 vs 2.547（差 0.043）同量级。
- **[models-zoo] xs_models.py:254**（accounting，sharpe=inflates）  
  两个夏普目标函数里的换手都用相邻两天“目标权重”之差 |w_t − w_{t−1}|，忽略了仓位随价格漂移后回补所需的额外换手；仓库的唯一记账实现 accounting.hold 用的是 |w − 漂移后的 pos|。因此训练期看到的成本系统性低于回测/实盘口径。
- **[models-zoo] xs_new_models.py:328**（accounting，sharpe=inflates）  
  tft_sharpe 把每个 32 天连续块第一天的换手整体置 0，而块是对 tr_rows 连续切分的，于是每个 epoch 有 1/32 的决策日不承担建仓/调仓成本，块边界上的仓位跳变被系统性免除；同一实现里 xs_models.sharpe_objective 反而把块首日的满仓建仓算进成本（w[:1]），两处口径互相矛盾。验证期的夏普又是若干 64 天块内夏普的等权平均，块首日同样免成本。
- **[panel-universe] xs_features.py:179,182,187**（accounting，sharpe=inflates）  
  标签里的持有期资金费把 NaN 桶按 0 加总、且没有任何覆盖判定，注释还写成『标签为 NaN 只因为价格缺失』——资金费数据缺失时多头标签会少算成本（单边利好），同一缺失在 PnL 侧也按 0 收付。
- **[paper-forward] paper_trade.py:496-498, 522, 529, 534**（accounting，sharpe=deflates）  
  权益峰值用"扣成本前"的权益取 max 并持久化，而落盘的 equity 是扣成本后的值；于是 peak_equity 永远比任何一次落盘的 equity 高出一个交易成本，回撤被系统性高估（熔断更早触发），且日志里打印的回撤与 state 中的 (equity, peak_equity) 对不上。
- **[paper-forward] paper_trade.py:310-312, 264**（accounting，sharpe=neutral）  
  mark_account_hold 的仓位漂移用 (1+ar)/max(1+net,1e-6) 归一化，其中 net 不含成本；而回测唯一实现 accounting.hold 的 net 含成本。两处对同一持仓的漂移分母不同，导致模拟盘的换手、成本与权益与"同一口径"的回测有微小系统差（随每次调仓的成本率累积），与 264 行"回测同一口径"的说明不符。
- **[risk-estimator] roles/sharpe22_collaboration_20261114/risk_estimator_02/run.py:241, 248-249, 264-274**（accounting，sharpe=neutral）  
  标签窗口（04:00Z→次日04:00Z）与"实际持仓期"的对应关系只由硬编码 +4h/+1d 偏移声明，代码从辅助台账读了 hours 却从不校验其等于 24，也从不比较 interval_start/interval_end 与 information_cutoff/label_maturity；若上游台账整体偏移 4h，本角色任何检查都发现不了，而"标签期=持仓期"正是整个 QLIKE 对比的前提。
- **[screens] xs_max.py:255**（accounting，sharpe=neutral）  
  快速记账器的输出没有任何不变量校验：既没有『权益 = 初始 + 价格 + 资金费 − 成本』的恒等式，也没有对 nets/turnover 的有限性断言；一次记账错误只会表现为夏普变了，不会失败。
- **[sharpe-loss] xs_sharpe.py:163-176**（accounting，sharpe=inflates）  
  cost_mult 只作用于训练损失里的模拟净收益，评价路径完全没有乘子：xs_sharpe_study.ensemble_eval 与 loss_compare.evaluate 都用面板的单边成本率（1×）跑部署回测。于是 (a) 冻结口径要求的“成本 1x/2x”在这两个研究里没有 2× 一档数字，(b) 名为 sharpe_lin_vs_c2 的变体是“按 2× 成本训练、按 1× 成本评价”，它记录的 0.28 夏普容易被误读成 2× 成本下的业绩。
- **[signals] signal_research.py:78-79**（accounting，sharpe=neutral）  
  唯一的现金恒等式校验是裸 assert，且初始资金写死 10000：python -O 下该校验整体消失（账务破坏会静默通过），而一旦 config.INITIAL_CAPITAL 改动，同一条等式会误报失败（把合法运行判成账务错误）。
- **[accounting] backtest.py:384-386**（statistics，sharpe=neutral）  
  引擎夏普用 pandas 默认 ddof=1，而 accounting.performance 明确文档化为总体标准差 ddof=0 并自称是“绩效指标的唯一实现”；两者不是同一个估计量。而且 calculate_metrics 的返回里没有 bar 数/年数/期间起止，下游无法复核年化口径是否与自己的窗口一致。
- **[audit-snapshots] roles/sharpe22_collaboration_20261114/width_diversity_01/analyze.py:140-162**（statistics，sharpe=neutral）  
  The width/blend conclusion rests on mean daily rank-IC point estimates over 188 consecutive validation days whose 7-day forward labels overlap ~7x, i.e. roughly 27 effectively independent blocks, reported with no standard error, confidence interval, or paired block test. The observed spread (width16 0.01762, blend 0.01450, width32 0.00473) is well inside plausible sampling error for that dependence structure, so summary.json's `mean_rank_ic` cannot support even the ordinal ranking it implies.
- **[core-engine] institutional_execution.py:78**（statistics，sharpe=unknown）  
  `causal_score_ema` freezes a symbol's EMA state while that symbol's score is NaN and then blends a possibly very old state back in on the next valid bar, so a returning coin is traded on a score whose weight is mostly stale information (1-alpha = 58% at the champion alpha=0.42).
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:337-348**（statistics，sharpe=neutral）  
  opt_frozen_risk_control（Iter 6a）被当作"只冻结风险参数"的审计对照，但它把 neural_fraction 也从 0.60 改成 0.55，对照不是单变量，无法据此把 Iter5→6b 的提升归因于信号/去噪而非风险模型。
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:32-37**（statistics，sharpe=inflates）  
  10 组配置在这 4 个窗口上既做筛选又做汇报，且 `2024` 窗口与 `continuous` 是同一段 P&L（前者等于后者前 2196 根的逐 bar 复制），"全子窗口一致"被重复计数，文件内没有任何样本外/置信区间/多重比较处理。
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:1007-1032**（statistics，sharpe=neutral）  
  The post-hoc IC diagnosis treats 68 daily observations of OVERLAPPING 7-day labels as independent and reports mean/std*sqrt(n) t-statistics plus an unqualified quintile spread; both are then used to attribute the PnL loss. With 7-day overlap the effective sample is ~68/7, so the reported t values are inflated by roughly a factor sqrt(7)~2.6 and the -1.16% quintile spread has no usable standard error.
- **[horizon-ic] roles/sharpe22_collaboration_20261114/horizon_ic_01/report.py:33-43**（statistics，sharpe=neutral）  
  配对增量只有点估计，没有任何区间/显著性：8 个账户的 delta_sharpe_ratio 与 delta_total_return 直接写入 paired_deltas.csv 和 result_summary.json，既无 bootstrap 也无配对标准误，读者无法判断 -0.022 与 +0.007 是否可与 0 区分。实测该差值仅约 1.2σ，即“无差异”与“小幅差异”都未被排除。
- **[horizon-ic] roles/sharpe22_collaboration_20261114/horizon_ic_01/weights.py:156-169**（statistics，sharpe=unknown）  
  步长权重估计的“信号”小于种子间噪声：先把 3 个种子的逐日 IC 均值等权平均，再对均值取正部归一化，既没有按有效天数/标准误收缩，也不用已经算出的 valid_day_counts；结果权重只是 0.111–0.175（1/7=0.1429）的近似均匀微调，fold 间权重差异主要反映种子离散度而非步长结构。因此该实验对“步长加权是否有用”几乎没有检验效力，负结论不能外推为“IC 步长加权无效”。
- **[legacy] ensemble_strategy.py:131-134, 142-147, 285-290**（statistics，sharpe=neutral）  
  训练集开头约 120 天的「策略」与验证/测试不是同一个：(a) context 的 60 日协方差窗口被 `i = i[i >= 0]` 静默截短（t=180 时只有 30 个日收益），与 116-127 行文档声明的「60 个日收益必须全部有限、否则离开币池」不符；(b) past_ret / mean_log_price 对窗口不足的成员返回 NaN、权重 0，于是 90/120 日趋势与 100/150 日均线成员在数据开头 540~900 根 K 线内缺席，而族内再缩放到 10% 波动会把仅存的成员放大成整族风险。因此本文件 docstring 里用来比较 round5/round6 的训练期夏普（1.26）与验证期（2.20）不是同口径。
- **[legacy] ensemble_strategy.py:52-53**（statistics，sharpe=inflates）  
  生产配置 target_vol=0.045 的注释声称「在训练/验证集上按事先定的规则（两段最大回撤都 <=8%）取最大的目标波动」，但 README 自己的测试集使用记录写明 2026-09-29 的低回撤扫描在测试集上跑过多个目标波动（4% 与 8%）且「参与了选择」。因此 4.5% 不是预注册规则的结果，由它推出的「回撤 10% 以内」承诺含有测试集信息，不能当作样本外保证。
- **[legacy] model_compare.py:89-98**（statistics，sharpe=inflates）  
  15 个模型 × 2 个目标波动 = 60 个夏普点只打印点估计，没有置信区间、没有多重比较校正，而 train_oos 那两列正是 xs_nn_study 用来挑变体的同一段。以 T≈2.5 年（train_oos）/1.17 年（val）估算，夏普的抽样标准误约 0.63 / 0.93，表里 0.1~0.4 的差距在 1σ 以内，不足以支撑「某个模型更好」或「两个时期都稳」的排序结论；文件里现成的 expected_max_sharpe 也没被用上。
- **[legacy] model_compare.py:25, 31, 41, 83**（statistics，sharpe=unknown）  
  标题写「多模型同口径对比」，实际每个模型用的是各自的部署方式：13 个走 rank 30%（两端各 30%、除 1/vol30），mse_twin 与 sharpe_fix 走线性映射（全截面、去均值后按 |w| 归一、不除波动）。于是表格排的是 (模型, 部署) 组合，部署差异（换手、宽度、是否按 vol 加权）与模型能力混在一起，不能据此说「某模型比 round5 好」——round5 自己是纯规则族，连部署方式都不同（规则族不经过 xs_score）。
- **[legacy] strategy.py:168-172**（statistics，sharpe=inflates）  
  MLP 的「样本外」区间是数据长度的后 20%（实测约 2025-07 之后），既不是冻结切分 TRAIN_END/VAL_END，也几乎整段落在 README 称为已被反复使用的测试期（2025-09~2026-08）里。于是 main() 打印的「回测结果（样本外）」既不能与协议数字比较，也不是干净的样本外，而脚本本身没有任何标注提醒。
- **[live-path] nn_ew_live.py:1046-1053, 188-197, 909-915**（statistics，sharpe=unknown）  
  live/paper 唯一的业绩产物（ledger.csv → equity.png）把 paper 权益（≈1，--reset-paper 会重来）、live 权益（=capital）和多次 on 的 peak 重置画在同一条序列上，回撤用 eq/np.maximum.accumulate(eq)-1 直接算，所以切换模式或改 capital 后图上会出现一个从未发生的 −99% 回撤（或一次假新高）；ledger 也只在决策点写一行，无法还原逐日收益，据此算夏普/回撤都不成立。
- **[models-seq] tft_ablation_models.py:259-263（配合 141-156, 76, 101）**（statistics，sharpe=unknown）  
  早停用的验证损失不是"逐格平均 MSE"，而是"按天数加权的一批块内标签均值的平均"，并且没有任何有效标签的块仍会贡献只含换手成本的损失。于是 es_score 是一个混合量：既有不同覆盖度日子的错误权重，也混入了未标注日子的成本项；它决定保留哪一轮权重，方向不可控。
- **[models-zoo] xs_new_models.py:332-336**（statistics，sharpe=deflates）  
  tft_ic / tft_listnet 的标签是“有效各期 z 分数之和”，但没有除以有效期数，而样本进入的条件只是“至少一期有效”（has = b['ok'].any(1)）；标签路径被截断的币（临近样本末尾、下架结算）只得到部分和，标签方差按有效期数缩放，却仍然参与横截面 Pearson IC / ListNet 的分位排序。同一个文件里给单输出模型用的 _seq_loss 是按有效期数取均值，两处口径不一致。
- **[models-zoo] xs_new_models.py:185-190**（statistics，sharpe=deflates）  
  lgbm_rank 用线性 label_gain=[0,1,2,3,4] + metric='ndcg' + ndcg_eval_at=[10]，而这只基金只交易横截面打分两端各 30%（约 60 币里前/后 18 币）。线性 gain 让相邻五分位与极端五分位的成对梯度只差 1:4，LightGBM 默认的指数 gain（2^i−1）才会像 30/30 截断那样把容量压在尾部；同时早停用的 nDCG@10 只覆盖前 10 名，与后 30% 的做空腿无关。结果是“树模型基准很弱”（eval.csv lgbm_rank train_oos 0.248、val 0.443，全场垫底）这个结论里，混入了一个与交易口径不匹配的标签/gain 设定。
- **[panel-universe] xs_features.py:212-213,44-45**（statistics，sharpe=inflates）  
  build_panel 无条件为全部面板行计算 1/7 天标签（末尾持有期未结束的行给 NaN），模块本身没有任何隔离/禁运守卫，唯一可用的 label_end 是可选输出且只对 HORIZONS 里的 h 生成；下游不检查就会用跨过重训/切分边界的 7 天标签。
- **[paper-forward] forward_test.py:25, 57, 65, 74**（statistics，sharpe=unknown）  
  前向结果没有只追加的 PIT 记录：forward_returns.csv 与 latest_weights.csv 每次运行整体覆盖，输出里没有运行时刻、没有数据末日、没有决策日志。data_live 一旦被修订或延长，报告过的"前向"数字会静默改变且无法追溯；第 65 行打印的"从未参与任何参数选择"是断言，产物本身无法验证。
- **[screens] xs_max.py:273-280**（statistics，sharpe=unknown）  
  网格里的『打分平滑 hl』一档同时改了两件事：hl=0 直接喂原始打分，hl>0 先做逐行横截面 z 分数再沿时间做 EMA。因此 hl=0 与 hl∈{2,4,8} 的对比不是单变量对比，网格给出的『平滑无害/换手下降』结论混入了 z 空间的尺度归一化。
- **[screens] xs_moo2.py:132-142**（statistics，sharpe=neutral）  
  PROGRESS 用『前沿上较差批训练夏普 vs 10 种子验证夏普的秩相关 -0.56 → +0.34』当作过拟合减轻的证据，但这个相关系数是在已经按约束筛过、又按 w_pos≥4 过滤后的 Pareto 前沿上算的，没有区间；而且验证侧用的是 0-9 种子，正是选点用的两批种子，不是独立数据。
- **[screens] xs_more.py:194-209**（statistics，sharpe=neutral）  
  RankIC 的 t 值用 `mean/std*sqrt(n)`，把每个决策日当成独立观测；h=7 的标签是 7 天重叠收益（相邻行重叠 6/7），t 值被放大约 √7，且没有自相关/Newey-West 修正。
- **[sharpe-loss] loss_compare.py:147-178**（statistics，sharpe=unknown）  
  损失对比只输出点估计的点估计表：3 组种子 × 5 个集成、两个目标波动、两个时期，全部是独立跑一遍得到的夏普，没有任何配对比较（同一批决策日上的逐日净收益差）、没有 bootstrap 区间、也没有用种子组之间的离散度作为噪声尺度。而实测种子组之间的离散度远大于两种损失的差异（验证期夏普 sharpe 损失为 +0.46 / −1.33 / +0.17，MSE 为 −0.27 / +0.01 / +0.04），因此打印出来的“行：损失 × 种子组”无法支持任何关于损失优劣的判断；唯一给出区间的地方是 results/xs_sharpe/verification.md 引用的未入库存根脚本。
- **[sharpe-loss] loss_compare.py:38-76**（statistics，sharpe=unknown）  
  这条对比的两臂并不是“只换损失”：早停判据也随之换了——MSE 臂按内部验证段 MSE 早停（预测精度判据，较稳定），夏普损失臂按内部验证段上的模拟部署夏普早停（90 天年化夏普标准误约 2.0 的噪声判据）。结果是夏普臂 43% 的训练在 20 步内停下（模型接近初始化），MSE 臂只有 17%，所以两臂的差异里混入了“损失所诱导的选择噪声”这一项，无法归因于损失函数本身。
- **[sharpe-loss] xs_sharpe_study.py:36-37, 117, 125**（statistics，sharpe=unknown）  
  条件 c 的多重检验门槛 expected_max_sharpe(N_TESTS=13) 把 13 次尝试当成相互独立且穷尽了全部尝试：这 4 个候选的部署净收益彼此近乎同一条序列（预注册自己写它们与部署的相关 0.998~0.999），有效独立尝试数远小于 13（门槛因此偏高、偏保守）；而同一项目的 README 记录训练/验证上比较过上百个配置、并另外测过 9 个学习变体之外的精简对照，累计次数明显大于 13（门槛偏低、偏激进）。两个方向都不成立“13”这个数，而 verification.md 明确写“不采用只靠条件 c 稳住”，所以这个门槛是唯一支撑结论的量，却没有任何校准说明。
- **[signals] institutional_signals.py:119**（statistics，sharpe=inflates）  
  扩展臂 tft_plus_structured_carry_momentum 的 neural_fraction=0.6 没有预注册来源，而同一文件对因子权重（9-17 行）认真标注了 pre-2024 证据；0.6 是在 2024-01-01..2026-09-01 评估区间上迭代出来的，因此用该 spec 得到的任何夏普对这几段历史都是样本内。
- **[width32-runner] roles/tft_width32_20261114/report.py:24-31,94-99**（statistics，sharpe=unknown）  
  决定性比较只有单条账户路径上的点估计：8 组配对差（4 窗口 x 2 成本 x 7 指标）没有任何区间、配对 bootstrap、p 值或多重比较说明；三个种子被 ensemble_scores 合成一条分数，收益/夏普层面的种子离散度从未计算。历史已被反复筛选（report.py:98 与 protocol 已承认），在这种数据上单路径点差不足以支撑『32 维更好』。
- **[accounting] accounting.py:52-56**（data，sharpe=inflates）  
  funding_buckets 不校验输入：calc_time 为 NaN/NaT 的结算整条消失（NaT 被 groupby 静默丢弃、不进入任何桶），费率为 NaN 的结算被 groupby.sum 静默跳过。两者都让资金费成本被少记，而下游的有限性校验看到的是“已经丢弃后的有限值”，绕过了 fail-closed。
- **[accounting] backtest.py:227-231, 248-250**（data，sharpe=unknown）  
  common_index 取所有标的索引的交集，且不校验覆盖：任一标的历史更短就会静默把整段评估窗口缩短（年化/夏普随之改变且没有任何提示）；而缺口守卫只看 [start_i-1:]，落在 start_i 之前的缺口被静默接受，于是“4h 连续”只在一个局部被保证。
- **[cache] institutional_cache.py:168-170 (with 54-63)**（data，sharpe=neutral）  
  The recorded sha256/size do not certify the bytes that were actually parsed: the digest and stat are taken first (168-169) and the content is then read twice more, once for the duplicate/missing-column guard (56-59) and again for parsing (63). Under a concurrent rewrite the guard can be bypassed and the digest can describe different content than the frame that was audited.
- **[cache] institutional_cache.py:106-118, 186**（data，sharpe=unknown）  
  Score-coverage shortfall is measured but never gated, so the frozen protocol's 'common-16' universe silently degrades in the 2025-09..2026-09 window: NaN scores become excluded symbols in E, and neither audit_cache nor the runner's `if not audit['ok']` reacts. Effective breadth drops from ~14.8-15.7 symbols/day in windows 1-2 to 13.25/day (min 9, 35/365 days with <12 symbols) in window 3, with ATOMUSDT finite on only 18/365 days.
- **[core-engine] institutional_execution.py:95**（data，sharpe=unknown）  
  `context` builds the 60-day returns from `market.close`, which is forward-filled for gaps up to 6 bars, so the 'complete returns' eligibility test at line 98 can never reject a short data gap: the coin keeps ~24 zero log-returns, its 30-day vol is understated (floored at 5%), and its inverse-vol weight is multiplied up to ~20x while its covariance row is shrunk toward zero.
- **[data-pipeline] data_loader.py:76-88**（data，sharpe=unknown）  
  align_dataframes 取所有币索引交集且不校验覆盖，任一币历史更短就把整段样本静默截短，无 warning。
- **[data-pipeline] data_loader.py:48**（data，sharpe=unknown）  
  load_all_data 迭代的是 config.SYMBOLS（16 个交易币种），不是冻结协议的 60 个训练币种，legacy 入口的『横截面宇宙』与文档描述不一致且无提示。
- **[data-pipeline] download_extra.py:59-60,97-98,104-105**（data，sharpe=unknown）  
  premium/metrics 同样『文件存在就永远跳过』+ 404 静默 continue，且完全没有覆盖率校验；缺口只在下游表现为 NaN 或被降级成横截面中位数 0。
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:73-78**（data，sharpe=neutral）  
  map_panel_to_exec 用 get_indexer 的 -1 直接做花式赋值，缺失时间戳不会报错，而是静默写到 exec 索引的最后一行（回绕），同时该日的分数被丢弃。
- **[features-data] tft_ablation_data.py:52**（data，sharpe=inflates）  
  The 8h zero-fill rule fabricates a legitimate-looking 0 for the first 4h bucket after any funding hole longer than 8h, and the coverage guard cannot tell that 0 from a genuine empty bucket, so a label whose horizon crosses such a hole is accepted as 'complete coverage' while funding cost is understated.
- **[features-data] tft_ablation_data.py:94-99**（data，sharpe=neutral）  
  On a decision day with no eligible finite observation, all four market-state channels collapse to 0 (`mean_nr28`=0, `mean_vol`=0, `dispersion_nr1`=0, `breadth`=0), which is indistinguishable from a real 'flat, calm, balanced' market state rather than a missing state.
- **[live-path] nn_ew_live.py:289-294, 560-565, 582-586**（data，sharpe=unknown）  
  改 CONFIG['extras_lag_days'] 之后 run 不会重训模型：models_ready 只比较 symbols 与 50 个 .pt 是否存在，而"数据滞后设置变了就搬走旧模型重训"的分支只写在 ensure_models 里，ensure_models 又只在 models_ready 为假时才被调用 —— 结果是特征按新 lag 生成、模型仍是旧 lag 训练的，训练/推理分布静默错配。
- **[live-path] nn_ew_live.py:609-610, 615, 627-628, 340-343, 912**（data，sharpe=unknown）  
  state.config 在 on 时快照了整份 CONFIG，但决策只从 state 里读 weights，其余全部旋钮（smooth / band / target_vol / max_net / frac / kill_drawdown / sanity_multiple / 单币上限）都直接读模块常量。升级代码或改 CONFIG 后，同一段"在线"记录里会混进不同协议，而 state 仍宣称是旧配置，ledger 也没有任何标记 —— 模拟盘/实盘记录不可复现，也无法证明它跑的是冻结协议。
- **[panel-universe] universe.py:16,129**（data，sharpe=inflates）  
  下架结算用 raw.ffill() 无上限前向填充，标签对持有期内下架的币按最后成交价结算，于是最后一笔成交到清算价之间的缺口（清算拍卖/滑点）在标签里恒为 0，且这些币在样本末段仍按『可持有到最后』处理，没有任何下架风险项。
- **[panel-universe] xs_features.py:51-60,121-124,130**（data，sharpe=unknown）  
  资金费/成交额窗口对 NaN 直接跳过求和（只要 n>0 就返回值），fund_7d/28d 用 min_periods=5/20，fund_surprise 分母固定 7*D——数据有缺口时『7/28 天』的和会退化成更短窗口的和，系统性低估 carry，且没有覆盖判定。
- **[paper-forward] xs_moo_forward.py:213**（data，sharpe=unknown）  
  pit_returns 用 np.nan_to_num(ens.settle[t+HB]/ens.close[t]-1) 把缺失价格静默换成 0 收益（同时把 inf 换成 1.8e308），并把该仓位按 (1+0) 继续留在账上；这与同一仓库里 paper_trade 明确禁止的做法（"拒绝把缺失记为 0 收益"）相反，一旦 data_live 被修订出 >6 根的价格缺口，pit 账本会静默给出一个既不平仓也不计成本的假收益。
- **[paper-forward] xs_moo_forward.py:60-72, 185-188**（data，sharpe=neutral）  
  配置本身来自运行时可变的产物 results/xs_moo/round2/recommended.json（无哈希、无版本、无回执），而 decisions.csv 只记录权重、不记录 config 参数：一旦该文件被重新生成，正在跟踪的"配置"会静默变化，历史 pit 序列会把两套参数拼在一起且无法从日志里发现。文件缺失时 _configs() 直接抛异常，把已经跑完的数小时训练一起作废。
- **[risk-estimator] roles/sharpe22_collaboration_20261114/risk_estimator_02/run.py:22, 125-130**（data，sharpe=neutral）  
  ACCOUNTS 把 cost1/cost2 当作 6 个独立账户报告，但两套 cost 的仓位在 974 天上数值等价，cost 维度对风险口径零信息；coverage_rows=5844(=974×6) 与 summary.csv 24 行会让人把重复输出当成 6 份敏感性证据。
- **[screens] xs_max.py:85-102**（data，sharpe=unknown）  
  funding_scores 用 nancumsum 累计资金费，缺失的 4h 结算桶被当成 0 费率；由于 xs_carry 取负号排序，『没有数据』会被读成『资金费最低』，从而被排到做多一侧——这与 ensemble_strategy 里 carry 族的规则（回看窗口里有 NaN 的币排除，不把缺失当 0）正好相反。
- **[signals] institutional_signals.py:75**（data，sharpe=unknown）  
  冻结因子分数的横截面秩是在『全部有限值』上算的（mask=全 True），且缺值直接被剔成 NaN；而支撑权重与阈值（rank>0.1/>0.2/>0.0）的 pre-2024 IC/分位证据以及 TFT 面板特征，都是在『可交易且 min_dqv 过滤后的币池』上排名、缺值按中位数 0 填补的。同一 rank 刻度被两种口径混用，阈值含义与权重标定时的刻度不一致。
- **[width32-runner] roles/tft_width32_20261114/report.py:58-66**（data，sharpe=neutral）  
  16 维基线只冻结了 metrics.json/decisions.csv.gz/equity，未冻结 report.py 实际读取的 monthly.csv；月度对照（monthly_comparison.csv 与图的月度序列）可以混入被改动过的基线月度数据而不触发任何 pin。
- **[live-path] nn_ew_live.py:602, 813-819, 846-851**（execution，sharpe=unknown）  
  决策 K 线固定取数据里最后一根 00:00 bar，而两道新鲜度闸门（决策 bar == expected_decision_time、数据末 bar 年龄 <12h）都不检查"现在离该 bar 收盘过去了多久"，所以一次错过的定时（Mac 睡眠、launchd 未触发）可以在决策 bar 收盘后十几小时才成交，并被记成一次普通 decision —— 冻结协议的"下一根 bar 开盘成交（4h 延迟）"被静默破坏，ledger 无法区分。
- **[models-seq] xs_seq_models.py:503 vs 569（配合 183-186, 374-377）**（execution，sharpe=unknown）  
  训练与推理对"哪些币进入当天横截面图"用了不同的集合：训练批只保留至少有一期有效标签的币，推理批保留当期全部可交易币；而 STECLayer/SemiAdaptiveGraph 的图行 softmax 恰好在这个被保留集合上归一化。于是 stec_tft/stecformer 在推理时对每个币混合的是另一组邻居（分母不同、混合权重不同），属于训练/推理分布偏移。
- **[paper-forward] forward_test.py:75-82**（execution，sharpe=neutral）  
  打印的调仓指令（"决策 K 线开盘 {ts}，于 {ts + BAR} UTC 收盘时调仓"）在脚本真正跑完时往往已经是过去时刻，而唯一的告警只比较决策 K 线与墙上时钟应有时刻（数据是否落后），不检查成交时刻是否已过——4h 的成交窗口在"数据不落后"的情况下也可能已经错过 20 小时。
- **[screens] xs_max.py:159-165**（execution，sharpe=unknown）  
  这四个文件只产出单一成本口径（tiered 分档滑点 + 4bp 手续费的一次实现），没有冻结协议要求的 1x/2x 成本维度，也没有把成本倍率当参数传下去；因此本文件报告的夏普与协议口径的 1x/2x 结果不可比。
- **[width32-runner] roles/tft_width32_20261114/run.py:136-138,157**（execution，sharpe=unknown）  
  『候选不改变推理资格』的检查是单向的：只在候选至少有一个有限值的行上比较有限掩码，候选整行全 NaN 的交易日被完全跳过；而且 smoke 阶段完全没有与已存 16 维 decisions 的 E 对比。真正兜住资格一致的是非 smoke 下的 E/signal_time 逐行相等检查——更窄的候选掩码会缩小执行池，此时只有那一步能发现。
- **[accounting] backtest.py:279**（risk，sharpe=inflates）  
  波动率向量原样取自 data[s]['volatility'] 的 reindex 结果，NaN 不做过滤；position_manager.calculate_dynamic_position 在 volatility 非有限时直接跳过波动率目标（fail-open），于是“波动率缺失”的币拿到的是满档 MAX_POSITION_SIZE 仓位，而不是被剔除或收缩——缺失数据反而放大仓位。
- **[live-path] nn_ew_live.py:627**（risk，sharpe=neutral）  
  决策路径在平滑 + 不调仓区间之后额外加了"单币 20%"上限，而被验证的回测没有这项约束，且触发时 ledger / state 里没有任何标记 —— 一旦生效，实盘组合就不再是被验证的那一个组合。
- **[live-path] position_manager.py:126-129, 157-172**（risk，sharpe=neutral）  
  allocate_portfolio 在返回前把总杠杆归一到 ≤100%，而 check_risk_limits 的"杠杆超限"阈值是 MAX_LEVERAGE=3，因此这条风控在任何调用点都不可能触发（恒通过）；calculate_leverage 的 docstring 写"总名义仓位 / 权益"（暗示可 >1），实际返回的就是已归一的权重绝对值之和，两个函数共同给调用方一个"杠杆已被检查过"的错觉。
- **[models-zoo] xs_models.py:255**（risk，sharpe=unknown）  
  两个夏普目标函数把成本直接乘 p.cost（1x 单边成本率：手续费 + 分档滑点），没有 2x（或成本倍数）入口；冻结口径要求成本 1x/2x 两档都要报。做成本感知训练（sharpe_net / tft_sharpe）时，2x 只能靠外部改动 p.cost，训练目标本身无法体现成本敏感性，因此“成本感知”的稳健性结论无法从这两个文件得到。
- **[width32-runner] roles/tft_width32_20261114/resource_governor.py:47-58**（risk，sharpe=neutral）  
  占空比控制器把训练进程 SIGSTOP 之后，只有在 identity(pid)==target 时才会在 finally 里 SIGCONT：若 governor 被 SIGKILL/SIGHUP，或 /bin/ps 瞬时失败（identity 返回 None），训练进程会永久停在 T 状态；finish_when_ready.py 的等待循环没有超时，实验会无声挂住（不写 COMPLETE、不报错）。另外身份轮询失败还会让 50% 时间片策略静默失效（训练全速运行），与 latest_status.json 宣称的资源策略不符。
- **[accounting] accounting.py:33-40**（crash，sharpe=neutral）  
  performance 对空收益序列没有保护，equity[-1] 抛 IndexError，而不是返回空指标或明确报错；当窗口内没有任何决策点时调用方会走到这里。
- **[accounting] backtest.py:371-372**（crash，sharpe=neutral）  
  权益点少于 2 时 calculate_metrics 返回空字典 {}，但所有调用方紧接着就索引 m['final_equity']/m['sharpe_ratio']，于是“窗口太短/没有可评估的 bar”表现为 KeyError 或 NaN 落盘，而不是明确的失败原因；signal_research 的空值断言在空 dict 上恒真，进一步掩盖了这件事。
- **[data-pipeline] backfill_gaps.py:83-94**（crash，sharpe=neutral）  
  补数脚本中途失败会留下半成品目录且不写日志，而且不允许复用该目录——最需要审计证据的时候恰好没有证据。
- **[legacy] model_compare.py:48-52, 79-80**（crash，sharpe=inflates）  
  load_scores 用 reindex 静默对齐，索引或列对不上就整片变 NaN；随后的覆盖检查只看「有没有任何一天的任一币是有限值」。(a) 完全对不上时 cover 为空，`cover[0]` 抛 IndexError 而不是可读错误；(b) 只有首尾对得上时断言通过，可是全表大部分日子空仓，夏普仍按「每天都全额承担风险」年化（ensemble 的 ppy=365 固定），与一直满仓的模型不可比。两种情况都会让模型比较得到假结论。
- **[paper-forward] paper_trade.py:371-378, 472**（crash，sharpe=neutral）  
  _decision_bar 用 market.index.get_loc(state['last_decision_time']) 定位记账检查点，时间戳不在当前网格上时抛 KeyError（get_loc 返回切片/布尔数组时也一样），且不被捕获：data_live 被重建/截短、或 state.json 里的时刻早于当前数据起点时，后续每次运行都会在写任何 state 之前崩溃，既不下单也无法自愈。
- **[screens] xs_max.py:326**（crash，sharpe=neutral）  
  grid2 的开关是父进程里赋值的模块全局 GRID，工作进程读的是自己重新导入模块后的默认值 'grid'，于是在 spawn 启动方式下 grid2 会漏载 rff / xs_carry / xs_fsurp 三个信号并以 KeyError 崩掉（或在不检查的地方静默换掉配置集合）。
- **[screens] xs_max.py:390-400**（crash，sharpe=neutral）  
  定杠杆的 best 初值为 None，如果最低档 tv=0.05 就已经破 9% 约束（或 lever() 的 4 批都破），`best` 保持 None，cmd_report 随后把它当 tv 传入，None 会在 Ensemble.scale 里做除法抛 TypeError——错误信息与真实原因（回撤规则无法满足）无关。
- **[screens] xs_more.py:113**（crash，sharpe=neutral）  
  screen 的批次集合 BATCHES 也是父进程赋值的模块全局，子进程 `_job` 读不到（spawn 下取默认 0-4,5-9），于是 `screen --batches 10-14,15-19` 会先算错批次、再在父进程拼 sh 列时 KeyError。
- **[sharpe-loss] loss_compare.py:166-168**（crash，sharpe=neutral）  
  净值曲线对比按位置对齐：eq 用 curves['mse'].index 作索引，但每条曲线的值来自 `v.values`，完全丢弃了 sharpe 曲线自己的时间索引；两条序列长度相同而日期错位（例如某一臂少一个决策日、或起始对齐不同）时会静默画出一条错误的对比曲线，而不是报错。
- **[sharpe-loss] xs_sharpe_study.py:52, 222**（crash，sharpe=unknown）  
  防未来信息的唯一运行时守卫、以及“部署决策日必须是连续面板行”的对齐守卫都是裸 assert；用 python -O 或 PYTHONOPTIMIZE=1 运行时它们整体消失，走步切分即使把 refit 之后的标签放进训练集、或部署与面板行错位一天，也会被静默算成正常结果。loss_compare.py 的复现检查同样只有 assert。
- **[width32-runner] roles/tft_width32_20261114/audit.py:56,60,63-64**（crash，sharpe=neutral）  
  审计对『无成交/无期末清仓』的回放没有防御：空 trades 表会让第 60 行的 groupby().max() 得 NaN，`nan < 1e-7` 变成假失败；第 63-64 行 terminal=trades[reason=='fold_end'] 为空时 .iloc[0] 直接 IndexError 崩溃，而不是给出明确诊断。空帧正是 write_replay 在无成交时写出的形态。
- **[accounting] backtest.py:212-218**（robustness，sharpe=neutral）  
  run() 完全不复位实例账本状态（capital/units/last_price/entry_prices/trades/equity_curve/positions_history/peak_equity/bankrupt_at/price_pnl/trading_cost/funding_pnl 只在 __init__ 初始化）。同一个 Backtester 上第二次 run 会从上次的期末权益接续、把新曲线追加到旧曲线后面并合并 trades；若上次以 bankrupt_at 结束，第二次会立刻在 293 处 break，只返回一个点的“结果”而不报错。
- **[audit-snapshots] roles/sharpe22_collaboration_20261114/candidate_audit_01/run_audit.py:94-108**（robustness，sharpe=neutral）  
  `identity` is computed once in freeze() but never re-derived in verify(), and accounting_manifest.json is not itself pinned, so the receipt identity does not bind the pins it is supposed to describe: an edited manifest (a pin replaced or dropped, or a changed `cost_rate`/`evaluation_cases` string) still passes verify(), and the stale identity is then used as the smoke->formal gate and copied into both COMPLETE.json files as the audit's identity.
- **[cache] institutional_cache.py:158-160, 186**（robustness，sharpe=neutral）  
  Provenance of the eight evidence files is recorded but never gated, and an existing-but-unreadable evidence file aborts the whole audit instead of being reported. `report['ok'] = not report['errors']` only ever receives errors from the ten score files, so a deleted/renamed evidence file yields ok=True while the hard-coded aggregation_evidence / training_context prose (lines 147-152) is left unverifiable.
- **[cache] institutional_cache.py:121-134, 143, 175**（robustness，sharpe=neutral）  
  The 60-symbol universe check fails open. `_configured_universe` swallows OSError/SyntaxError/ValueError and returns None, and only top-level `ast.Assign` is recognised, so any change in how download.py defines SYMBOLS silently turns `configured_universe_count` into None and `columns_match_configured_universe_in_order` into None while ok stays True and the hard-coded sentence 'that source lists 60 symbols' (line 152) is still emitted.
- **[core-engine] institutional_execution.py:208**（robustness，sharpe=neutral）  
  The post-cost solvability check is NaN-blind and `w` is never validated for finiteness before orders are sent, so a NaN target silently passes the root-finding check and corrupts the ledger before failing at the allclose assertion with a misleading message.
- **[data-pipeline] download.py:76-83**（robustness，sharpe=inflates）  
  资金费所有月份都失败时仍然写 K 线文件，该符号从此被判为『已下载』，永久没有资金费文件，legacy 路径静默按 0 成本跑。
- **[data-pipeline] download.py:81-83**（robustness，sharpe=unknown）  
  资金费文件写出前不排序、不去重，而下游 funding_rate 特征用 groupby(...).last()，取值依赖行序；列名按 shape[1] 切片硬套，列数不符时错位而不报错。
- **[data-pipeline] update_data.py:76,132,186**（robustness，sharpe=neutral）  
  data_live 是唯一副本，但三处 to_csv 都是就地覆盖写，中途失败会留下截断的 gz；data/ 被冻结后增量区间无法重建。
- **[features-data] tft_ablation_data.py:61-68**（robustness，sharpe=neutral）  
  A missing or empty funding file silently degrades to an all-NaN column instead of failing, and `prepare()` never asserts per-symbol funding/label coverage, so a renamed or absent raw file yields a coin that is silently untrainable and never scorable while the run reports success.
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:211-304**（robustness，sharpe=neutral）  
  The 'no network' acceptance criterion is only partially enforced, and final_checks records it as satisfied for phases that were never gated. phase_features installs no network denial at all, and phase_replay builds the market, loads every kline/funding file and computes the structural sleeve before the deny_network context starts.
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:682-687**（robustness，sharpe=unknown）  
  NaN can pass the audit's comparison-based gates silently: every check is of the form 'if abs(diff) > tol: raise', and 'NaN > tol' is False. A NaN metric (or NaN decision column) would therefore be accepted as consistent and then written to metrics.json as null by jsonable(), instead of failing the run.
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:495-502**（robustness，sharpe=unknown）  
  The horizon gamma actually applied to the scores is selected by a hardcoded config->grid map, while the gamma recorded in metrics/summary comes from the protocol. Nothing ties the two together, so a protocol edit (or a new config) would be recorded as if applied while the replay silently used the old grid.
- **[horizon-ic] roles/sharpe22_collaboration_20261114/horizon_ic_01/run.py:80-82**（robustness，sharpe=neutral）  
  结论产出代码与结论产物都不在冻结链内：freeze() 的 pin 列表包含 protocol.json/run.py/weights.py/两个测试/输入与基线产物，但不包含 report.py；而 report.py 才是计算 paired_deltas.csv、result_summary.json、historical_primary_target_met 和两张主图的代码，它的产物也全部在 COMPLETE.json 之后生成、因此不进入任何回执。结果是 8 份账本受回执保护，但“目标是否达成”的最终数字由未被哈希的代码产生，report.py 被重跑/改写不会被任何校验发现。
- **[legacy] ensemble_strategy.py:380-397, 504**（robustness，sharpe=neutral）  
  result_dir 的目录名不含 smooth，而 main 用固定文件名写 returns_{split}.csv：只改 --smooth 再跑一次会静默覆盖上一次的逐日净收益。汇总文件反而按 smooth 分了名（summary_tv{tv}_sm{smooth}.csv），于是同一目录里的 summary 与 returns 不再对应，违反仓库「产物不要互相覆盖」的约定。
- **[live-path] nn_ew_live.py:639-653, 723-729**（robustness，sharpe=unknown）  
  实盘决策的"下单"与"状态落盘"不是原子的：先发单（:639），再写 orders.csv（:641）、再校验 post-trade equity（:642-643），最后才 save_state（:653）。中间任何异常（磁盘、网络、非有限权益）都会让已经成交的单没有任何 state/ledger 记录，异常直接冒泡到 main（只捕 AccountBusy）只剩 traceback；下一次运行会认为这一天没决策过，用两天前的 prev_target 做平滑，平滑器记忆出现一天空洞（w=0.3·T_new+0.7·T_old2 而非 0.7·T_old1），之后按 0.7 衰减传播。清仓路径已经刻意先落意图，普通决策路径没有。
- **[models-seq] xs_seq_models.py:519-526**（robustness，sharpe=unknown）  
  这个被研究脚本与成品共用的训练入口对输入不做任何校验：不查 F 有限、不查 mask/Yz 形状与 dtype、不查训练/验证行是否有序且不重叠标签窗口、不查验证段是否有有效标签。任何一条被破坏时都不会报错，只会静默训练/静默早停在一个错误的切分上。
- **[models-seq] xs_seq_models.py:489, 495, 510-511**（robustness，sharpe=neutral）  
  masked_mse 用 `torch.nan_to_num(y)` 把无效标签替换成 ±3.4e38，平方后溢出为 inf，再乘 okf=0 得到 NaN（inf*0），于是只要标签里有一个 ±inf，整批损失就是 NaN，ok 掩码根本挡不住。make_batch 又把原始 y 直接交给 loss_fn，没有像消融分支那样先按 ok 清零。
- **[models-seq] xs_seq_models.py:256, 276-292, 473-474**（robustness，sharpe=neutral）  
  ContextConditionedTFT 在 n_in<22 时把 context_indices 静默置空，于是同一个 build('tft_ctx_bn', ...) 调用在 14 通道基础面板上会退化成"无宏观上下文"的瓶颈 VSN TFT，不报错也不告警；宏观通道还按硬编码下标 18..21 绑定，通道顺序一变就静默绑错。任何"上下文条件化没有帮助"的结论都可能是在测一个从未生效的机制。
- **[models-zoo] xs_models.py:158,179**（robustness，sharpe=deflates）  
  所有训练循环都不检查损失是否有限：一旦某轮验证损失变成 NaN（输入含 NaN、学习率发散、损失里有除零），`vl < best_loss - 1e-6` 恒为 False，耐心耗尽后直接返回 `best` 里的旧权重，不抛错、不打 warning、也不记录 best_loss 与“是否真的改善过”。six 处训练函数共用这个模式；fit_nn3 更糟：best 初值是 None，首轮 vl 为 NaN 时会在 load_state_dict(None) 处抛 TypeError（崩溃而非静默），而其它五处把 best 初始化为初始权重/第 1 轮权重，于是静默返回一个未训练或仅训练 1 轮的模型，产出的打分看起来完全正常。
- **[models-zoo] xs_models.py:84**（robustness，sharpe=deflates）  
  ensemble_scores 最终用“第 0 个种子的有限位置”做掩码：某个种子在某 (日,币) 输出 NaN/inf 时，该位置在集成结果里直接变 NaN——即使其余 4 个种子都正常。而所有 predict 闭包都是 np.where(mask, s, nan)，不做有限性净化，所以一个发散的种子会把它自己的 NaN 通过这条路径静默清掉整个集成在该币上的打分（丢币），NaN 也会原样写进 scores_*.csv.gz 送进 FastBook。
- **[panel-universe] universe.py:90-92,97-99,110,122-127,133-134**（robustness，sharpe=unknown）  
  某币数据完全落在 [start,end] 之外时 first[s]/last[s] 为 None，126-127 行的 DatetimeIndex 比较会抛 TypeError（直接崩）而不是剔掉该币；而缺文件/全零成交时又是静默 continue，symbols 与宽度悄悄变成『文件存在的那部分』，币序与列对齐没有守卫。
- **[paper-forward] paper_trade.py:523-532**（robustness，sharpe=neutral）  
  orders.csv 先写、state.json 后写，两个文件之间没有原子性：如果中间崩溃（磁盘满、进程被杀），订单已经在盘上而记账检查点没推进，下一次运行会用同一笔旧持仓重新计算并再次写出订单，造成重复下单；反过来也没有任何回执把"订单已确认"和"状态已推进"绑在一起。
- **[risk-estimator] roles/sharpe22_collaboration_20261114/risk_estimator_02/run.py:76**（robustness，sharpe=neutral）  
  冻结清单 pins 只含 protocol.json/run.py/estimators.py/test_contract.py，不含 verify.py；independent_verification.json 又写在 results/ 之外、不在 COMPLETE.json 的哈希集合中，因此"独立验证通过"这份产物没有绑定到冻结代码：改 verify.py 重跑即可得到另一份 status=passed，而 manifest identity 完全不变。
- **[risk-estimator] roles/sharpe22_collaboration_20261114/risk_estimator_02/run.py:346-352, 360**（robustness，sharpe=neutral）  
  out.mkdir(exist_ok=False) 之后任何异常（例如 run.py:274 的单条台账恒等式失败、run.py:264 的 auxiliary.loc 缺行 KeyError）都会留下"有部分 CSV、无 COMPLETE.json"的 results/ 目录，之后每次重跑都在 run.py:360 因 FileExistsError 直接失败；只有 C0 门禁失败路径（run.py:286）会写 failure.json，其余失败没有任何失败标记。
- **[screens] xs_max.py:297-308**（robustness，sharpe=neutral）  
  verify 子命令声称与 xs_moo.FastBook 逐期对账，但只 print 最大逐期差异，没有任何断言或阈值；快速记账器一旦漂移，verify 仍然『成功』，而下游所有网格/报告数字都建立在未校验的记账器上（xs_moo.py:327 同样的对账是 assert）。
- **[screens] xs_moo.py:235-238**（robustness，sharpe=unknown）  
  cmd_search 的候选池直接来自『此刻还在 results/xs_moo/screen_train.csv 的那份文件』，没有任何新鲜度/身份校验（不比对数据末端、universe 版本、信号名单或代码哈希），于是一份过时的筛选会静默定义 12000 次搜索的候选池，并把结果写进 pool.json。
- **[sharpe-loss] xs_sharpe.py:179-180**（robustness，sharpe=inflates）  
  sharpe_loss 在模拟净收益序列恒为 0 时返回 0（=完美夏普），而这恰好是模型打分在横截面上退化成常数（portfolio_weights 全 0）或可交易集合为空时的取值；fit_deploy_sharpe 的早停把“验证损失最小”当作最好的一步，于是退化模型会被记为 best_val=0.0 并载入，整条链上没有任何守卫或告警。目标函数的最优解就是“不开仓（夏普 0）”，这解释了为什么会出现大量 best_step=1~20 的近似初始化模型，但代码无法把这种情况和真实改善区分开。
- **[signals] fixed_signal_combinations.py:14-27**（robustness，sharpe=neutral）  
  combination_scores 只在字面上假设输入是 [-1,1] 的秩（模块 docstring 称 'signed-rank combinations'），却只校验轴一致与权重有限，从不校验各 frame 的量纲。若传入 raw_features 的原始值（fund_28d 量级 ~1e-2，nr_28d 量级 ~1），等权混合会静默退化成『几乎只跟动量走』，而不报任何错。
- **[signals] signal_research.py:110-113**（robustness，sharpe=inflates）  
  passes_gate 对空输入恒返回 True：all() 在空序列上为真，且夏普那一条还会被 'if r[cost_multiplier]==1' 过滤成空集，于是只要所有行的净收益>0 且 coverage>=.9 就通过，夏普>=0.5 的门槛形同不存在。
- **[width32-runner] roles/tft_width32_20261114/run.py:181-187,199-203**（robustness，sharpe=neutral）  
  正式运行的 artifacts.json/COMPLETE.json 摘要在写完后从不复核：formal 启动时只复核 smoke 的 artifacts，audit.py 与 report.py 都不读取 COMPLETE['artifacts_sha256']，report.py:100 只是重新生成一份新的哈希文件。因此评估产物（metrics.json/decisions/equity/monthly.csv 以及派生的 paired_deltas.csv）在跑完后被改动不会被任何门禁发现；同时 audit.py/report.py/finish_when_ready.py 自身不在 pins 里，作为最终证据的审计与报告代码可以在冻结后被改而不触发身份校验。
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:373-384**（doc，sharpe=unknown）  
  Iter 8 被标注为 Iter 7 [...] csv/optimization_summary.json 并被 OPTIMIZATION_REPORT.md 引用为"该机制将全周期 1x Sharpe 推升至 2.547"。

## P4（33）

- **[accounting] backtest.py:112, 184-186**（accounting，sharpe=neutral）  
  开仓按“扣费前权益”定量（112），成本随后才扣（119-120），所以成交后实际 gross 会比目标多出约一个单边成本率；更实质的是 rebalance 在 184-186 把 gross 硬压到 1.0，与 config.MAX_LEVERAGE=3 和协议 max_gross=3.0 不一致——经 Backtester 的口径永远 ≤1x，与协议账本（batch_rebalance 完全不经过 rebalance）不可比。
- **[eval-harness] roles/strategy_optimization_20261114/evaluate_and_plot.py:411**（accounting，sharpe=neutral）  
  turnover 用固定的初始资金 10000 作分母，而成交名义额是按当期货权益放大的，不同配置的累计换手因此不完全可比（报告里"换手从 40.16x 降至 39.58x"这类 1~2% 级差异落在该口径偏差内）。
- **[models-seq] tft_ablation_models.py:141-155**（accounting，sharpe=unknown）  
  训练期的换手成本代理按"总杠杆=1"的 L1 归一权重逐日收费（COST_RATE=0.0009 即单边 fee 4bp+slippage 5bp），而冻结协议的真实账本是 target_vol=5%、带 band/smooth 的账户，平均总敞口只有约 0.30。因此模型在训练中被扣的成本约为实际账户的 3 倍，且假设每天都换仓（replay 只在越带时换），成本惩罚的量纲与真实执行不对齐。
- **[models-zoo] xs_new_models.py:371**（statistics，sharpe=neutral）  
  fit_tft_obj 的验证损失是各 va 批损失的等权平均，而每个批内损失已经按该批有效样本数归一；最后一个不满 64 行的批因此被高估权重。同一仓库既有的 xs_seq_models.fit 是按 ok 数加权的全局平均，两者口径不一致（只影响早停轮次，量级很小）。
- **[core-engine] institutional_execution.py:71**（robustness，sharpe=neutral）  
  The documented independent-window start reset of `causal_score_ema` is silently skipped when `index` is not supplied, so the EMA state is carried across the window boundary instead of being reset (window independence is lost without any error).
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:243-245**（robustness，sharpe=neutral）  
  np.savez_compressed(..., allow_pickle=True) does not set the pickle flag on numpy 1.26; it is stored as an extra data array named 'allow_pickle'. The archive contents are therefore not what the code says, and the pipeline never asserts the archive's key set.
- **[live-path] risk.py:77, 93-103, 155-164**（robustness，sharpe=neutral）  
  cap_gross 用 `gross > max_gross > 0` 作条件，max_gross=0（"清仓"的直觉写法）会变成 no-op 而不是清仓，而 cap_per_coin 的 0 却真的清零 —— 同一个"0"在 apply_position_caps 的两条规则里含义相反；另外 check_drawdown_kill_switch 在 peak_equity<=0 时把回撤定义成 0（不触发），即"峰值坏掉"时唯一的硬止损是静默放行而不是 fail-closed。
- **[panel-universe] xs_features.py:143,35-45**（robustness，sharpe=neutral）  
  唯一的结构校验是裸 assert（python -O 下消失，且只校验键名集合、不校验列顺序/长度），而 Panel 不记录 min_dqv / decision_hour / extras_lag_days / 数据指纹，落盘的 Panel 无法自证用的是哪个冻结口径。
- **[accounting] backtest.py:207-208**（doc，sharpe=neutral）  
  _record 的逐币权重列来自全局 config.SYMBOLS，而不是本次实际交易的 symbols；在 universe ≠ config.SYMBOLS 的运行里，这些列会静默为 0，而 leverage/net_exposure 聚合列仍正确，恰好掩盖了错误，并让下游的逐币上限检查静默跳过或直接 KeyError。
- **[audit-snapshots] roles/sharpe22_collaboration_20261114/candidate_audit_01/run_audit.py:172-177**（doc，sharpe=neutral）  
  Two of the three checks presented as verification are algebraic identities of the reconstruction and can never fail, so the reported evidence overstates the audit's independent coverage; only max_saved_equity_error is a real cross-check.
- **[core-engine] institutional_execution.py:9**（doc，sharpe=neutral）  
  `D = 6` duplicates `accounting.BARS_PER_DAY` (which universe.py imports as `D`), so every daily window in this file silently changes length for any 4h->other bar change while the hard-coded `pd.Timedelta(hours=4)` assumptions elsewhere stay put.
- **[data-pipeline] data_loader.py:24-26**（doc，sharpe=neutral）  
  注释声称与 universe.DynamicMarket 是『同一实现』，但两者缺失语义不同；README 的『缺资金费会报错』只对 replay 路径成立。
- **[features-data] tft_ablation_data.py:306**（doc，sharpe=neutral）  
  The audit's headline data-correctness claim is empirically empty on the frozen data: the causal grid is byte-identical to the legacy `align_funding` grid for all 60 symbols over the whole sample, so the 'pre-result data clarification' changed no label and no feature, contrary to lines 285-286 and 305-306 which state that this changes the data underlying all three arms.
- **[features-data] tft_ablation_data.py:140-178**（doc，sharpe=unknown）  
  `enhanced_features_v2` / `ADDED_CHANNELS_V2` are a second, non-protocol channel set living in the frozen data module: `prepare()` builds and labels only the V1 list, so a bundle produced from V2 would be shipped with wrong channel names, and V2 silently drops the two missing-data indicators the protocol requires.
- **[features-data] tft_ablation_data.py:239**（doc，sharpe=unknown）  
  The sample end is hardcoded as `end='2026-09-01'` while every other experiment parameter is read from protocol.json, and nothing cross-checks it against `protocol['windows']`, so a protocol window change silently truncates the sample (and silently drops the last HORIZON decision days of labels) with no error.
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:807**（doc，sharpe=neutral）  
  The generated report misstates the execution timing as 'next day 00:00Z bar open', while the engine executes on the next 4h bar of the same UTC day (04:00Z). A reader would infer a 24h delay instead of the frozen 4h convention.
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:864-868**（doc，sharpe=neutral）  
  The disclosed bound on the score-EMA restart ('affects only the first ~2 decision days') understates the memory of the specified alphas: (1-alpha)^2 of the window-start seed still sits in the state after two decisions (0.56 at alpha=0.25, 0.34 at alpha=0.42), so the forward-vs-live deviation persists roughly 4-6 days.
- **[forward-pipeline] roles/forward_oos_20261114/pipeline.py:706-722**（doc，sharpe=neutral）  
  Several audit fields are hardcoded literals rather than measured results: the composite 'passed' string, 'network_attempts': 0, and 'new_training_jobs': 0 are written regardless of what the phase actually observed.
- **[horizon-ic] roles/sharpe22_collaboration_20261114/horizon_ic_01/report.py:46-47**（doc，sharpe=neutral）  
  报告门槛里的目标夏普被写成字面量 2.2，而同一函数已经从 manifest['protocol'] 读取 validation_caveat，协议里也有 primary.target_sharpe。当前协议值同为 2.2，无数字影响；但“是否达标”的布尔量与其阈值不同源，阈值改动后报告会继续按 2.2 判定。
- **[horizon-ic] roles/sharpe22_collaboration_20261114/horizon_ic_01/run.py:344**（doc，sharpe=neutral）  
  成本口径与协议脱钩（当前数值一致，故无数字影响）：成本倍数循环硬编码 [1, 2]，不读 protocol.json 的 cost.multipliers；audit_replay 的手续费/滑点断言硬编码 0.0009，不读协议的 fee_one_way+slippage_one_way。若协议口径被改，这两处断言仍会按旧值“通过”（协议 hash 虽会先拦下，但断言本身失去意义）。
- **[live-path] nn_ew_live.py:920-926, 1071-1076**（doc，sharpe=neutral）  
  --dry-run 只在 mode=live 时生效（:920），而 --mode 默认是 paper（:1071），所以 `python nn_ew_live.py on --dry-run` 会真的上线模拟盘、立刻下单并写 state，与帮助文本"实盘演练：读账户、算订单，不下单"（:1074）给人的预期不符。
- **[live-path] nn_ew_live.py:76-77, 632-633**（doc，sharpe=neutral）  
  risk.sanity_check_gross 的 docstring 明确要求 typical_gross 用回测自己的历史平均（"not a hardcoded constant, so the check tracks whatever configuration actually produced the reference numbers"），而 live 传的是常量 7.0×0.05=0.35：换 preset / 目标波动后这个阈值不会跟着基准变，一旦某个配置的真实 gross 与 0.35 差得远，合理性检查要么变成永不触发、要么把正常决策全部拒掉。
- **[live-path] position_manager.py:15-28, 60-80**（doc，sharpe=neutral）  
  calculate_volatility_target_position 的 docstring 说"仓位 = 目标年化波动 / 历史年化波动"，但它把结果 clip 到 MAX_POSITION_SIZE，随后 calculate_dynamic_position 用 min(|signal|×MAX, vol_cap) 当上限 —— 它从来不是"目标"而是夹在同一个常量上的额外单币上限；对年化波动 ≤133% 的币（本策略交易的绝大多数币）该上限恒等于 MAX_POSITION_SIZE，完全无效，而对更波的币才生效，并且把 20% 的"目标波动"定义在单币上也不可能得到 20% 的组合波动。
- **[models-seq] tft_ablation_models.py:167-170, 181-182, 197-200, 218-228, 269-272, 289-295, 298**（doc，sharpe=neutral）  
  本文件新增了 8 个从未被冻结 runner 使用的开关（model_kind/d_model/d_var/weight_decay/exec_mask/exec_loss_weight/early_stop_metric/horizon_gamma），读代码的人会以为共享路径已被这些机制检验过；其中两条一旦启用还会改变语义：early_stop_metric='rank_cost' 让 predict.best_validation_loss 保存的不再是损失（298 行写的是 es_score），horizon_gamma!=1 让打分不再是协议规定的"七期预测求和"（289-295）。
- **[models-zoo] xs_new_models.py:343-346**（doc，sharpe=neutral）  
  fit_tft_obj 里 `if kind == 'tft_sharpe': va_batches = [...] else: va_batches = [...]` 两个分支逐字相同，是死代码；看上去原本打算给 tft_sharpe 用不同的验证批（例如带跨批仓位连续性），实际没有发生，读者会误以为验证口径已按目标类型特化。另外 xs_new_models.py（10 个变体、含全部端到端目标）没有任何测试，而 xs_models.py 有 tests/test_xs_nn.py 覆盖。
- **[panel-universe] universe.py:31-33**（doc，sharpe=neutral）  
  注释把 lag0 说成『已存研究结果都是这个口径』，但冻结口径的 2.504/2.547 走的是 lag2 的 TFT + institutional_execution 路径；xs_features 的自述（缺失=中位数、标签只因价格缺失）也与实现的两处实际行为（extras 整列缺失、资金费 NaN 记 0）不一致，容易被后续审计读成『已对齐』。
- **[paper-forward] paper_trade.py:417-428**（doc，sharpe=neutral）  
  paper_equity() 名字看起来像"模拟盘权益"，实际是用回测 full_df 的 net 累乘出回测权益，且当前无任何调用点；其文档字符串已声明 run_once 不用它，但函数仍保留在模块级。一旦有人把它接回 run_once，模拟盘权益会静默变成回测权益（正是本次审计在其它条目里指出的失效模式），因此属于会误导维护者的死代码。
- **[risk-estimator] roles/sharpe22_collaboration_20261114/risk_estimator_02/verify.py:79**（doc，sharpe=neutral）  
  该断言（generated_at > information_cutoff）对回溯重建恒真，却在独立验证报告里承担"forecast_generated_after_cutoff"的证明作用：generated_at 是本次 2026-11-14 的墙钟时间，cutoff 在 2024-2026，任何回溯重建都会通过；协议要求的 300 秒生成时限与 input_asof_after_cutoff 拒绝逻辑均未被检查。
- **[screens] xs_max.py:99**（doc，sharpe=neutral）  
  xs_fsurp 的溢价窗口用 np.nanmean 直接求均值，窗口内全缺失时只发 RuntimeWarning 并返回 NaN，于是那些决策行上该因子静默消失（币被排除），日志里也只剩警告。
- **[sharpe-loss] loss_compare.py:8, 34, 171-175**（doc，sharpe=inflates）  
  docstring 与输出表把“目标波动 4.5%（生产）”和“20%（研究口径）”写成同一数量的两次测量，但 0.5% 不调仓区间是绝对权重、不随目标波动缩放，仓位越小挡掉的调仓越多，夏普在这个维度上并不齐次：同一信号在 4.5% 下比 20% 下高出 0.18（训练期）到 0.47（验证期）。README.md:492 解释过这个机制，但本文件没有任何提示，而 summary.csv/打印表把两档并列。
- **[sharpe-loss] xs_sharpe.py:26-29**（doc，sharpe=neutral）  
  训练损失把部署的两个关键常量硬编码成字面量（UNIT_VOL=0.10、SMOOTH=0.5），注释声称“与 DEFAULT_CONFIG 相同”，但只有 MAX_NET 真的从 DEFAULT_CONFIG 读取。一旦生产配置的 smooth/unit_vol 被改（target_vol 就在 2026-10-01 改过），训练目标会静默地与部署脱钩，而“部署一致”正是本研究唯一的立论前提。同一类问题：_sharpe 硬编码 sqrt(365)，而 metrics 的 ppy 是 365*D/H 推出来的。
- **[width32-runner] roles/tft_width32_20261114/report.py:38,96**（doc，sharpe=neutral）  
  result_summary.candidate_training_minutes 把 job['seconds'] 求和，而该秒数是 fit 前后的 wall clock，含 governor 每 2 秒停 1 秒的暂停（约 2 倍），因此发布出来的『候选训练分钟数』系统性偏高。
- **[width32-runner] roles/tft_width32_20261114/run.py:140-141**（doc，sharpe=neutral）  
  分段窗口清单有两个真相来源：实际重放用冻结 protocol 的 p['windows']（run.py:141），第二张分段图用候选 protocol.json 的 secondary_comparisons.reset_windows（report.py:33,72），freeze()/verify() 从不校验二者一致。当前两者数值相同，但候选配置一旦写错，图的标题/区间会与实际重放的窗口不符（或指向不存在的目录而崩溃），且没有任何门禁发现。

## 按文件组

- `screens`：16 条（verdict: major）
- `paper-forward`：15 条（verdict: major）
- `accounting`：15 条（verdict: minor）
- `data-pipeline`：14 条（verdict: major）
- `live-path`：13 条（verdict: minor）
- `panel-universe`：11 条（verdict: major）
- `forward-pipeline`：11 条（verdict: minor）
- `models-zoo`：11 条（verdict: minor）
- `sharpe-loss`：10 条（verdict: minor）
- `width32-runner`：10 条（verdict: minor）
- `models-seq`：10 条（verdict: major）
- `legacy`：9 条（verdict: major）
- `signals`：7 条（verdict: partial）
- `eval-harness`：7 条（verdict: partial）
- `risk-estimator`：6 条（verdict: partial）
- `core-engine`：6 条（verdict: partial）
- `features-data`：6 条（verdict: minor）
- `audit-snapshots`：5 条（verdict: partial）
- `horizon-ic`：5 条（verdict: partial）
- `cache`：4 条（verdict: partial）

## 说明

- 本审计只做静态阅读，不跑回测、不改代码；所有结论以 `findings.json` 为准。
- `partial_from_truncated.json` 里是第一次 20 路运行被截断后抢救出的完整条目，可能与后续重跑重复（已去重）。

# 量化研究团队统一实验合同

代码根目录：`/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance`。应用内所有角色聊天归属当前 `New project 2` 项目，实际文件操作以此代码根目录为准。

用户要求：统一 TFT、STEC+TFT、TFT 权重2的现有五模型组合的币池、风险预算、资金费与延迟成交，再以固定权重加入低资金费及资金费/动量组合，尽量复用缓存；不得根据后段结果调参。详细常量与66组矩阵以同目录 `protocol.json` 为准。本轮为共同16币的信号重放，不声称复刻原生60币策略或实盘系统。

## 文件所有权

- 主对话：protocol.json、CONTRACT.md、team.json、最终冻结清单和结果汇总。总目标由主对话追踪。
- 研究负责人：只写 roles/institutional_20261108/research/，审查假设、矩阵和边界，不能自行改冻结权重。
- 数据与预测审计：institutional_cache.py、tests/test_institutional_cache.py、roles/institutional_20261108/data/。审核10份缓存、拼接点、种子聚合、覆盖与哈希。
- 因子与组合研究：institutional_signals.py、tests/test_institutional_signals.py、roles/institutional_20261108/signals/。构造固定因子及11个实验组。
- 回测工程：institutional_execution.py、scripts/run_institutional_comparison.py、tests/test_institutional_execution.py、roles/institutional_20261108/execution/。统一风险权重、执行与账务，不改旧回测模块。
- 风险分析：scripts/report_institutional_comparison.py、roles/institutional_20261108/risk/。报告所有组的收益、费用、资金费、风险与持仓，保留失败结果。
- 独立验证：tests/test_institutional_validation.py、roles/institutional_20261108/validation/。独立检查时间因果、组合权重、缓存复用、记账恒等式和约束。

所有人共用一个工作目录，不是独自在代码库中工作；不得回滚或覆盖其他角色及用户已有修改，不提交、不推送、不下单。只改本人文件。发现合同矛盾先写问题清单供主对话裁决；不能用观察到的后段收益作为改权重的理由。

## 模块接口

`institutional_cache.load_cached_scores(root: Path, symbols: list[str], index: DatetimeIndex) -> dict[str, ndarray]`，按index全4h网格、symbols顺序，返回五模型 [T,N] 数组，仅00:00源K线有分数，其他时点NaN。<=2025-08-31用lag2研究缓存，>=2025-09-01用lag2 holdout；验证唯一/有序索引，不隐式填充，不输出虚构种子。附 `audit_cache(root, symbols) -> dict` 返回文件哈希/覆盖/种子聚合证据和限制。

`institutional_signals.factor_scores(market) -> dict[str, ndarray]` 返回 low_funding 和 funding_momentum 两种[T,N]，复用 xs_features.raw_features 与横截面rank定义，market使用extras_lag_days=2，保持缺失。`variant_specs() -> dict[str,dict]` 返回11组；每组字段 neural_weights(dict)、factor_key(None或上述名字)、neural_fraction(1/.5/0)。组合组内部神经网络先归一化，再以两个袖套50:50分配，不能把五模型总权重6直接与因子1相加。

回测工程自行选择清晰接口并在自己的 README 中写明。可继承 Backtester 复用 raw funding/next-open/ledger，但必须统一禁用旧MLP的单币3%止损，以免混入不同路径风控；不要改全局源码，可进程内配置后恢复。风险预算用 Ensemble.context/xs_score/scale 或等价因果实现，执行时目标只来自前一根已完成K线。runner用唯一新输出目录，先冻结协议、源码、数据、预测哈希再看结果，严格输出66组。最大发起2个回测CPU进程，其他角色不得另开重训练。

## 验收

缓存不能满足复用时明确报告，不静默重训或伪造分数。相关回归测试通过；每次 final equity =10000+price_pnl+funding_pnl-cost。每个组同一E掩码、费率、风险和时间约定。最终报告相对改善与绝对盈利，展示两种成本、三个区间全部固定组、实际敞口/波动和组合增量；说明历史已查看及缓存训练先后无法仅凭分数文件独立证明。无论好坏都完成并保存结果。

## 结果前协调澄清

因子横截面排名固定在输入的16币有限值上先计算，不在执行共同E内重新排名；共同E只限定所有组可交易标的。模型缓存保留原60币上下文，均为显式限制。两个袖套合并后必须再按同一协方差归一到5%目标风险，再施加约束；不能把两个10%风险袖套平均后简单乘0.5代替归一。此处在任何正式绩效输出前确认，不依据收益改变规则。

# 量化研究团队与目标

应用项目：New project 2。实际代码：`/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance`。

总目标：统一 TFT、STEC+TFT 与五模型组合的执行和风险口径，固定加入低资金费及资金费/动量，复用缓存完成66组净回测和独立验证。完成不以盈利为条件。

总协调由本主对话负责；细则见 CONTRACT.md 与 protocol.json。六个角色对话已在当前应用项目中实际创建。本轮66组回放、绩效报告、独立账务审计与预先选定的单组重跑均已完成；完成状态针对本地研究，不表示实盘上线或盈利保证。

- 研究负责人｜统一实验与预设审查：`01a1b78d-e57d-7122-ab4d-1891e65d7561`；产物目录 `roles/institutional_20261108/research/`。
- 数据工程师｜预测缓存与数据审计：`01a1b78d-eb85-7803-a1a1-1da0608ff01b`；产物目录 `roles/institutional_20261108/data/`。
- 量化研究员｜固定因子与组合构造：`01a1b78d-f0db-7530-b02c-242a750b4636`；产物目录 `roles/institutional_20261108/signals/`。
- 回测工程师｜统一风险与延迟成交：`01a1b78d-f692-79c2-b590-8c0a5e0e7ee6`；产物目录 `roles/institutional_20261108/execution/`。
- 风险分析师｜净绩效与增量归因：`01a1b78e-0a22-7230-ba75-72a98cff6e56`；产物目录 `roles/institutional_20261108/risk/`。
- 独立验证员｜防泄漏与复现检查：`01a1b78e-17b1-7703-9c25-fd71e50b48a2`；产物目录 `roles/institutional_20261108/validation/`。

共同完成条件：冻结预设与执行哈希一致；10份缓存可追溯；所有11组在三窗口两成本完整；账务恒等式与风险约束测试通过；报告实际敞口及历史复用限制。

## 各角色目标和本轮交付

- 研究负责人：在查看本轮结果前审查实验矩阵与权重，登记边界和阻断项。已交付 `roles/institutional_20261108/research/review.json`；原条件审查保持冻结，技术条件的后续闭环见本目录 `acceptance.json`，不回写历史审查结论。
- 数据工程师：核对10份预测缓存的结构、时点、拼接与来源限制。已交付 `roles/institutional_20261108/data/cache_audit.json` 和缓存加载模块；保留无法独立证明历史训练先后的限制。
- 量化研究员：按预设生成低资金费、资金费/动量及11个固定组合。已交付 `institutional_signals.py` 和相关测试；未基于后段表现改参数。
- 回测工程师：实现共同币池、风险预算、下一开盘成交和资金费账务，完成66个唯一实验。已交付 `institutional_execution.py`、`scripts/run_institutional_comparison.py` 与完整结果目录。
- 风险分析师：保留所有组，核对净绩效、成本、资金费、风险和固定因子增量。已交付24页报告及36行配对增量，报告脚本6项测试通过。
- 独立验证员：复核共同E、时点、原始资金费、账务和风险，并按预先顺序选择一组重跑。已交付 `roles/institutional_20261108/validation/FINAL_REPORT.md`，66组审计和该单组重跑通过；不声称另用独立回测引擎重跑全部66组。

## 交付入口

- 固定预设：`protocol.json` 与 `CONTRACT.md`。两者在正式结果前冻结，结果后未修改。
- 完整输出：`../../local_runs/institutional_20261108_01/`，含 `COMPLETE`、输入哈希、冻结源码及逐组成交/持仓/资金费/权益明细。
- 风险报告：`../../local_runs/institutional_20261108_01/report/comparison.pdf`；完整汇总 `comparison.csv`，增量 `report/paired_increment.csv`。
- 验收证据：本目录 `acceptance.json`，风险角色 `acceptance.json`，独立验证角色 `deep_audit.json`、`reproduction.json`。联合相关测试98项通过；这是指定模块测试范围，不代表全仓所有测试均执行。

后续仍由上述角色按既有所有权工作。冻结本轮规则；新的研究问题使用新的预设与输出目录，不能覆写本轮结果或据后段收益反复选参。

所有人只写自己负责的文件，不覆盖其他角色或前几轮的未提交改动。模型和策略都只做本地研究回放。

### 独立研究审查与下一轮单一机制候选方案

> **审查范围声明**：本轮审查基于已直接读取的工作树文件（[OPTIMIZATION_REPORT.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/OPTIMIZATION_REPORT.md)、[optimization_summary.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/optimization_summary.json)、[evaluate_and_plot.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/evaluate_and_plot.py)、[institutional_execution.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/institutional_execution.py)、[xs_seq_models.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/xs_seq_models.py)、[tft_ablation_models.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_models.py)、[tft_ablation_data.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_data.py)）、原冻结基准仓库文件（[institutional_execution.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/institutional_execution.py)、[protocol.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/docs/tft_ablation_20261108/protocol.json)）以及 Codex 提供的只读校验摘要完成。**本人未独立运行终端命令，未启动任何计算或修改文件，亦未触碰正在运行的 `PID 51689`（`roles/tft_width32_20261114`）。**

---

### 1. 现有优化实现、缓存来源与结果一致性核查

- **代码实现与评估入口确认**：
  - 执行与风险层改动位于工作树 [institutional_execution.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/institutional_execution.py#L12-L88) 与 [`decide`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/institutional_execution.py#L145-L151)；模型与训练层改动位于 [xs_seq_models.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/xs_seq_models.py#L81-L101)、[`ContextConditionedTFT`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/xs_seq_models.py#L244-L293)、[tft_ablation_models.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_models.py#L63-L170) 及 [tft_ablation_data.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_data.py#L22-L27)（[`enhanced_features_v2`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_data.py#L140-L178)）。
  - 评估脚本 [evaluate_and_plot.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/evaluate_and_plot.py#L65-L76) 直接读取 `roles/strategy_optimization_20261114/width16_seed_paths.npz` 中的 `seed_paths`（形状 `(3, 2068, 60, 7)`），并未调用第二层新模型或新特征重新训练。
- **缓存来源与等权 7 日聚合核查**：
  - 根据 Codex 只读校验（`CODEX_VERIFIED_CACHE_PARITY`），`width16_seed_paths.npz` 在 7 日等权求和下与原 18 个冻结 `scores.npy` 的最大绝对误差为 `1.937e-07`（float32 精度内一致）。
  - **关键缺失**：该目录仅有 6 个产物文件，**缺少生成 `width16_seed_paths.npz` 的提取脚本、源 checkpoint 的 SHA256 清单及各折（refit）拼接边界元数据**。等权和相等只能证明 `sum(axis=-1)` 一致，**不能单独证明 $h=1\dots 7$ 单步子路径未发生排列或缩放改动**。
  - **非全量重推补证方法**：无需重跑 2068 天全量推理，只需编写只读校验脚本，在 6 个 refit 窗口各抽样 2~3 个决策日（共约 15 行），用 CPU 单线程加载原冻结仓库的 18 个 `model.pt` 调用 [`predict_with(..., return_path=True)`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/xs_seq_models.py#L494-L508)，逐步比对 `seed_paths` 的 $H=1\dots 7$ 数值及 `model.pt` 的 SHA256。
- **报告与 JSON 数据矛盾（不可作为正式成果验收）**：
  - [OPTIMIZATION_REPORT.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/OPTIMIZATION_REPORT.md#L50-L58) 与 [optimization_summary.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/optimization_summary.json#L148-L367) 存在多处不一致：`opt_horizon_only` 全周期累计收益/Sharpe/换手在 MD 中为 `+28.18% / 1.797 / 23.81x`，而在 JSON 中为 `+27.86% / 1.784 / 22.88x`（[L152-L158](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/optimization_summary.json#L152-L158)）；`opt_high_return` 的 `2025_JanAug` 在 MD 中为 `+8.36% / Sharpe 2.806`（[L57](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/OPTIMIZATION_REPORT.md#L57)），在 JSON 中为 `+7.84% / Sharpe 2.532`（[L356-L359](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/optimization_summary.json#L356-L359)）；`opt_low_turnover` 的 `2025_JanAug` 在 MD 为 `+7.75% / 2.714`，在 JSON 为 `+7.68% / 2.703`（[L492-L495](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/optimization_summary.json#L492-L495)）。说明文档混杂了不同批次或未同步的手工记录。

---

### 2. 账务、掩码与风险预算口径对比及 1.865 不可直接验收的原因

1. **共同资格掩码 vs 仅 `tft` 掩码**：
   - 原冻结协议 [protocol.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/docs/tft_ablation_20261108/protocol.json#L167) 要求 `scores` 字典同时传入三个消融分支（`tft_original`、`tft_rank_cost`、`tft_rank_cost_state`），[`context`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/institutional_execution.py#L17-L20) 遍历 `scores.values()` 求交集 `e &= np.isfinite(arr[t])`。
   - 现 [evaluate_and_plot.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/evaluate_and_plot.py#L119) 仅传入 `sc_map = {'tft': cfg['scores']}`。虽然三分支在同一 `panel.mask` 上推理，但因未保存逐 bar 的 `decisions.csv`（含 `eligible_count` 和 `E_*`），**未经逐时点掩码一致性核验**。
2. **原始资金费、4h 延迟与交易成本**：
   - 保持一致：[`replay`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/institutional_execution.py#L218-L267) 未改动资金费核查、00:00 信号在 04:00 开盘成交延迟（`j = i - 1`）及单边 4 bps 手续费 + 5 bps 滑点（1x/2x 倍率，资金费不翻倍）。
3. **Sharpe 口径差异与账本缺失**：
   - [evaluate_and_plot.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/evaluate_and_plot.py#L129) 读取 `rep.result.metrics`（由 `Backtester.calculate_metrics` 生成），并四舍五入到小数点后 3 位，而非直接调用冻结协议的 [`source_final/metrics.py:equity_stats`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/roles/continuous_account_20261109/run_02/source_final/metrics.py#L17-L54)，且**未落盘各候选的 `equity.csv`、`trades.csv`、`funding.csv`、`decisions.csv` 账本文件**。
4. **事前风险预算口径发生实质改变**：
   - 在 [`target_weights`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/institutional_execution.py#L112-L131) 与 [`constrain`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/institutional_execution.py#L134-L142) 中，组合杠杆缩放 $w \cdot \text{target\_vol} / \sqrt{w^\top \hat{\Sigma} w}$ 直接取决于协方差估计器 $\hat{\Sigma}$。将 60 日等权协方差改为 `cov_halflife=30, cov_shrink=0.25` 改变了分母 $\sqrt{w^\top \hat{\Sigma} w}$，从而改变了事后实际总敞口（Gross Exposure）与换手路径；且这三个超参数（`gamma=0.80, halflife=30, shrink=0.25`）直接在 2024–2026 全样本回测中被挑选并报告，违反“不能根据 2024–2026 后段回测反复调参”的约束。

---

### 3. 已有改动的证据定性与不当表述勘误

- **仅靠后段回测结果支持、缺乏训练/内验证证据的改动**：
  - `gamma=0.80`、`cov_halflife=30`、`cov_shrink=0.25`、`band=0.008` 均无任何训练集或内验证集（inner validation）的选择记录，完全由 2024–2026 历史回测指标支撑。
- **有结构或代码逻辑依据、但无实证泛化证据的改动**：
  - [`BottleneckVariableSelection`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/xs_seq_models.py#L81-L101) 与 [`ContextConditionedTFT`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/xs_seq_models.py#L244-L293) 确实将 `d=32` 参数量从 `183,009` 降至 `73,629`，[`enhanced_features_v2`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_data.py#L140-L178) 与 [`_prepare_block`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/tft_ablation_models.py#L71-L121) 具备工程合理性；但**它们从未在本次评估中被训练或验证，没有任何预测产出**。
- **对报告中不严谨表述的批驳**：
  1. **“严重过拟合”无据**：报告称 `d=32` 参数量增加 3.47 倍“引发严重小样本过拟合”（[OPTIMIZATION_REPORT.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/strategy_optimization_20261114/OPTIMIZATION_REPORT.md#L24)），但当前 `roles/tft_width32_20261114` 才运行至 10/18（仅最早阶段局部样本），必须严格区分**“参数量增加的先验风险”**与**“已证实的样本外泛化退化”**。
  2. **“实盘级回测”夸大**：2024-01 至 2026-09 历史数据已被反复查看和用于挑选参数，只能称为**“已查看的历史对照（Historical Diagnostic Comparison）”**，绝非纯净样本外（OOS）或“实盘级验证”。

---

### 4. 下一轮单一预先固定机制候选（复用已有预测、仅凭各折训练期内信息确定）

- **历史数据的样本外限制声明**：由于 2024-01 至 2026-09 的保存预测与行情均已被查看，在该窗口上复用已有预测的任何机制调整**只能构造“历史对照（Historical Control/Diagnostic）”**，不可能构造出全新的纯净样本外检验；真正的样本外检验必须留待未来新封存窗口或未查看过的独立任务。
- **唯一机制候选：基于各折再拟合日前历史内验证集 IC 的预先固定步长加权（Pre-fit Inner-Validation IC Horizon Weighting）**
  - **核心思想**：TFT 输出 $H=1\dots 7$ 日逐日预测 $\hat{y}_{t,i,h}$，不同预测步长 $h$ 的预测能力随步长递减，但绝不能用 2024–2026 测试期回测反推衰减系数 $\gamma$。
  - **严格仅用各折训练/内验证信息确定权重的固定规则**：
    1. 对 6 个再拟合日 $r_k \in \{\text{2024-01-01}, \dots, \text{2026-07-01}\}$ 中的每一折 $k$，严格取 $r_k$ 之前的**历史内验证行 `va_rows`**（由 [`nn_core.split_rows`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/docs/tft_ablation_20261108/protocol.json#L134) 定义，标签在 $r_k$ 前已完全可知，绝不读取 $r_k$ 及之后的任何收益或预测）。
    2. 利用该折已保存的 3 个种子模型在 `va_rows` 上的 7 步预测与真实横截面标签 $Yz[\text{va\_rows}, :, h]$（或在无验证集预测缓存时，直接统计 $r_k$ 前训练集标签与滞后特征的各步理论信噪比，或仅在各折 `va_rows` 上对冻结 `model.pt` 做一次前向提取），计算每一天的横截面秩相关系数均值 $\overline{\text{IC}}_{k,h}$（$h=1\dots 7$）。
    3. 预先固定无超参映射：$w_{k,h} = \frac{\max(\overline{\text{IC}}_{k,h}, 0)}{\sum_{j=1}^7 \max(\overline{\text{IC}}_{k,j}, 0)}$（若全非正则退化为 $1/7$ 等权），将该权重冻结用于 $[r_k, r_{k+1})$ 预测期。
    4. **风险模型与交易执行层保持 100% 原始冻结参数**（`cov_halflife=None, cov_shrink=0.0, band=0.005, smooth=0.3`），并恢复**原三分支共同资格掩码**，杜绝多处同时改动带来的归因混淆。
  - **必要对照**：
    - `Control-0`：原 16 维等权 7 日基准（共同资格掩码，已核实 Sharpe `1.6734357`）。
    - `Candidate-1`：上述仅由各折 $r_k$ 前内验证信息决定的步长加权（共同资格掩码，无人工自由超参）。

---

### 5. 验收条件、失败条件与文件责任范围

- **验收条件**：
  1. 补齐 `width16_seed_paths.npz` 的单步抽样溯源校验与 SHA256 清单；
  2. 严格使用原共同资格掩码与 [`source_final/metrics.py:equity_stats`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/roles/continuous_account_20261109/run_02/source_final/metrics.py#L17-L54) 口径，输出全周期连续账户（1x 与 2x 成本）及 3 个独立重置阶段（`2024`、`2025_JanAug`、`2025Sep_2026Aug`）的完整账本（`equity.csv`、`metrics.json`、`decisions.csv`）；
  3. 连续账户 1x 与 2x 成本 Sharpe 均严格高于 `1.6734357` / `1.5427939`，最大回撤不劣于 `-4.50%`，且不得通过扩大风险预算实现。
- **失败条件**：
  - 若 `Candidate-1` 在 1x 或 2x 成本下 Sharpe 未超越基准，或任一子阶段出现显著回撤恶化，即判定该单点机制失败并归档，**绝不在测试期事后微调步长权重**。
- **文件责任范围**：
  - 严禁修改 `/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance`、正在运行的 `roles/tft_width32_20261114/` 及工作树公共核心模块；所有审查与候选验证脚本必须隔离在独立子目录中，由你负责执行与账务核验，我负责代码与账本独立复核。

---

### 核查状态汇总表

| 审查项 | 状态 | 依据说明 |
| :--- | :---: | :--- |
| 16 维主账户基准（1x Sharpe `1.6734357` / 2x `1.5427939`） | **已由 Codex 核实** | 见 `CODEX_VERIFIED_BASELINE`，与冻结账本精确一致 |
| `width16_seed_paths.npz` 等权 7 日和等于 18 个冻结 `scores.npy` | **已核实等权和** | 最大误差 `1.94e-07`；但**单步 $h=1\dots 7$ 溯源与生成脚本未经验证** |
| `OPTIMIZATION_REPORT.md` 与 `optimization_summary.json` 一致性 | **已核实存在冲突** | `opt_horizon_only` 与 `opt_high_return` 多项指标在 MD 与 JSON 中不一致 |
| 优化候选（Sharpe `1.865` 等）的共同掩码与逐 bar 账本 | **未经验证 / 不可验收** | 仅用单模型掩码、缺逐 bar 账本、改动了协方差缩放且系后段调参 |
| `d=32` “严重过拟合”及第二层新模型（`tft_ctx_bn`）效果 | **未经验证** | `PID 51689` 仅运行至 10/18；新模型与 V2 特征未参与本次训练与评估 |

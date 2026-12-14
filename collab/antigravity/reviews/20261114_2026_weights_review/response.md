已经严格遵循只读与协作安全约束（不调用终端/RunCommand，不启动计算、训练或网络请求，不触碰正在运行的 `roles/tft_width32_20261114` 与任何公共核心模块，未修改已冻结的 `protocol.json`），仅使用文件写入工具在指定目录下创建了两个新文件。

### 1. 已创建的文件路径
- [`roles/sharpe22_collaboration_20261114/horizon_ic_01/weights.py`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/sharpe22_collaboration_20261114/horizon_ic_01/weights.py)
- [`roles/sharpe22_collaboration_20261114/horizon_ic_01/test_weights.py`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/sharpe22_collaboration_20261114/horizon_ic_01/test_weights.py)

---

### 2. 实现的 API 接口细节

#### `fit_horizon_weights(paths_by_seed, labels, inference_mask, timestamps, label_end, refit) -> dict`
- **时间与维度严格性校验**：
  - `timestamps` 与 `label_end` 必须可解析为 DatetimeIndex，严禁含有 NaT 或时区；
  - `timestamps` 必须严格单调递增且唯一；
  - `timestamps` 与 `label_end` 的所有元素必须**严格早于 `refit`**（若任一日期的 `label_end >= refit`，即使 `timestamps < refit` 也立即抛出 `ValueError`）；
  - `paths_by_seed` 形状必须为 `(3, D, N, 7)`，`labels` 为 `(D, N, 7)`，`inference_mask` 为 `(D, N)`，拒绝 `inf`（允许 `NaN` 作为缺失值）。
- **Spearman IC 计算与平均秩**：
  - 对每个 `seed`（0..2）、有效日 `d`、预测步长 `h`（0..6），取 `mask[d] & isfinite(path) & isfinite(label)` 的有效资产；
  - 仅在有效币数 $\ge 5$ 且预测值与真实标签的平均秩标准差均 $> 10^{-12}$（非常数向量）时，使用 `scipy.stats.rankdata(..., method='average')` 计算并列平均秩相关系数；
  - 先按各 `seed` 对有效日求均值（若无有效日则记为 `0.0`），再对 3 个 seed 的 IC 求等权平均 `mean_ic`。
- **权重映射与保底逻辑**：
  - 正部截断 `pos_ic = max(mean_ic, 0.0)`；若 $\sum \text{pos\_ic} > 10^{-12}$ 则归一化为非负且和为 1 的 7 维权重（`fallback=False`）；否则回退到 $[1/7, \dots, 1/7]$（`fallback=True`）。
  - 返回符合 JSON 序列化规范的字典，包含键：`weights`（list7）、`per_seed_ic`（list3x7）、`mean_ic`（list7）、`valid_day_counts`（list3x7）、`fallback`（bool）、`validation_days`（int）。

#### `score_paths(paths, weights, inference_mask) -> np.ndarray`
- 接收 `paths=(D, N, 7)`，`weights`（长度 7、非负有限且和为 1.0），`inference_mask=(D, N)`；
- 不接收任何未来标签；
- 检查 `inference_mask` 为 True 的位置，其 7 步预测必须全部有限，若有任何一步为 NaN/inf 则抛出 `ValueError`；
- `inference_mask` 为 False 的位置不论数值如何，输出严格置为 `NaN`；
- 输出得分为 $7 \times \sum_{h=0}^6 w_h \cdot \text{path}_h$。

---

### 3. 未执行的测试内容声明

按指令要求，**本人未在终端或环境中执行测试**，请你在你的环境中使用 CPU 1 线程运行：
```bash
python3 roles/sharpe22_collaboration_20261114/horizon_ic_01/test_weights.py
```
该测试套件包含以下 6 个具备针对性反例的独立单元测试：
1. `test_refit_boundary_and_nat_violations`：反例断言（`label_end` 晚于或等于 `refit`、`timestamps` 晚于 `refit`、存在 NaT）；
2. `test_dimension_and_inf_checks`：反例断言（seed 数不为 3、horizon 不为 7、输入含 $\pm\infty$ 均报错）；
3. `test_analytical_positive_vs_negative_or_constant_horizons`：解析可知解验证（第 0 步完全正相关、第 1 步完全负相关、第 2 步常数预测，权重严格落于第 0 步为 1.0，其余为 0.0）；
4. `test_fallback_to_equal_weights_when_all_nonpositive`：退化测试（当所有步长 IC 均 $\le 0$ 时，触发 `fallback=True` 并输出严格等权 $1/7$）；
5. `test_masked_outliers_do_not_affect_ic`：资格防护反例（被 mask 排除的异常币无论出现极端异常值还是缺失，对拟合权重无任何数值影响）；
6. `test_score_paths_qualification_and_mask_protection`：评分资格测试（非法权重校验、mask 内存在 NaN 步长报错、mask 外资产安全置 NaN 且不干扰 mask 内资产得分）。

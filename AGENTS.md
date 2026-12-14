# AGENTS.md

本仓库是币安永续合约横截面 TFT 选币的研究工作树。多个代理（DSH、Codex、Antigravity）在同一份代码与数据上协作。

## 先读

- 共享区约定：`collab/README.md`
- 当前状态与证据链接：`collab/status.md`
- Antigravity 评审索引：`collab/antigravity/INDEX.md`
- 给 Codex 的交接单：`collab/codex/HANDOFF.md`

## 硬约束

1. **`data/` 是冻结数据，任何代理都不要写它**；增量数据写 `data_live/`。
2. **不要碰 `roles/tft_width32_20261114/` 与 PID 5881**（正在跑预注册的 width32 18 任务矩阵）。
3. **先注册、后跑结果**：会产生"结果"的评估，协议要先落盘且时间戳早于结果；不许在已看过的保留期上调参。
4. **证据分层**：每条结论标注"描述性证据 / 统计证据 / 组合业绩证明"，历史点估计不得写成样本外业绩。
5. 产物写自己的目录（`collab/<agent>/` 或新的 `roles/<dir>/`），附 sha256 回执；不要覆盖别人的原始产物。

## 当前判断（DSH lead）

- Iter 7/8 的 2.504/2.547 只算 candidate-only；唯一零调参对照是正在跑的 width32 矩阵。
- 前向 2026-09-01..2026-11-14（约 74 个决策日）只能发现管线/信号崩坏，不能证明夏普 2.2 达标。

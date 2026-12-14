# collab —— 三个代理的共享工作区

这个目录是给人、给 DSH、给 Codex、给 Antigravity 看的**同一份协作记录**。
谁产出的东西、谁能引用、放在哪、怎么校验，都写在这里。

## 目录约定

| 路径 | 谁写 | 内容 |
|---|---|---|
| `collab/antigravity/` | DSH lead（转发/归档 Antigravity 的答复） | 每次评审的 `request.txt`、`response.md`、`response.raw.json`、`record.json`（含 sha256 与 conversation id）；`INDEX.md` 是索引 |
| `collab/dsh/` | DSH lead | 预注册协议、裁决、状态汇总 |
| `collab/codex/` | Codex（也可以由 lead 代写交接） | 独立复核回执、实现说明、待办与结论；`HANDOFF.md` 是当前交接单 |
| `collab/status.md` | 任何一方都可以追加 | 一句话状态 + 证据链接；不写结论性大段分析 |
| `roles/` | 各条研究线自己 | 原始工作目录与账本；**collab 里只放拷贝/索引，不替代原始产物** |

## 规则

1. **原始产物不动**：collab 里的文件是从 `roles/...` 拷来的快照，`record.json` 记录来源路径与 sha256；有冲突以原始产物为准。
2. **先注册后跑**：任何会产生"结果"的评估，先把协议放进 `collab/dsh/`（或对应 roles 目录），时间戳早于结果。
3. **证据分层**：每个结论必须标注是"描述性证据 / 统计证据 / 组合业绩证明"，禁止把历史点估计写成样本外业绩。
4. **Antigravity 只读**：它的答复只基于我们给的材料，不跑工具；引用时必须写清 conversation id 与 response sha256。
5. **Codex 独立复核**：对关键账本/回执另写一份 `independent_verification.json` 式的复核，不复用被测代码的中间量。

## 快速入口

- 现在各条线在哪：见 [`status.md`](status.md)
- Antigravity 历次评审与结论：见 [`antigravity/INDEX.md`](antigravity/INDEX.md)
- 给 Codex 的交接单：见 [`codex/HANDOFF.md`](codex/HANDOFF.md)
- 前向评估协议：`dsh/forward_oos_20261114/protocol.json`

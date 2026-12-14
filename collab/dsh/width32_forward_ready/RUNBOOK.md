# width32 收尾运行手册（18/18 之后照做）

前提：不要提前读比较结果；`DECISION_RULE.md` 已定义怎么判。

## 1. 等训练 + 后处理完成

```
python3 - <<'PY'
import json, pathlib
p = pathlib.Path('roles/tft_width32_20261114/runs/formal_01/COMPLETE.json')
print(json.loads(p.read_text()) if p.exists() else 'not yet')
PY
```

期望 `COMPLETE.json` 里 `mode: formal`、`jobs: 18`、`candidate_replays: 8`、`checkpoint_roundtrip: smoke verified`。
若只有 `TRAINING_COMPLETE.json` 而没有 `COMPLETE.json`，说明 5884 的后处理还没跑完或已失败——先看 `postprocess.log`。

**完成链（已核对代码）**：
`run.py formal` 跑完 18 个训练 → 自己调 `assess()` 做 8 次回放并写 `COMPLETE.json` → 训练进程退出 →
等待器 5884 发现 `COMPLETE.json` → 依次跑 `audit.py`、`report.py` → 产出
`result_summary.json`、`paired_deltas.csv`、`independent_audit.json`、`result_brief.txt`、两张对比图。
所以看到 `COMPLETE.json` 后还要再等 `result_summary.json` 出现，才算后处理完成。

## 2. 独立验收（Codex 的交付脚本）

```
nice -n 10 python3 roles/width32_delivery_20261115_01/verify.py formal
```
不过就停，按 `readiness.json` 的 missing 清单处理；**不要**跳过门槛出数。

## 3. 前向评估（已封协议，先 check 再 run）

```
python3 roles/width32_forward_ready_20261115/forward_eval.py --check
# ready=true 后：
python3 roles/width32_forward_ready_20261115/forward_eval.py --run
```
产出 `roles/width32_forward_ready_20261115/results/summary.{json,csv}` 与 1x/2x 账本。

## 4. 必须并入统一摘要（无论好坏）

把 width32 那一行追加进 `roles/forward_oos_20261114/summary.csv`，并在 `collab/status.md` 记录；
禁止只报 M 或只报 F，禁止因为结果不好而延迟或隐藏。

## 5. 按判定规则落判

对照 `DECISION_RULE.md` 的 A–E：
- A：进候选 + 12 个月纸面跟踪；
- B：标"未通过前向验证"并冻结架构；
- C：封存宽度方向，写负结果；
- D：无结论，保留基线；
- E：仅限看净值前的崩溃，修一次重跑。

## 6. 收尾核对

- `data/` 哈希不变；无新训练任务、无实盘；
- 三个受管进程退出、governor 释放；
- 更新 `collab/STATUS_REPORT.md` 与 `collab/manifest.json`。

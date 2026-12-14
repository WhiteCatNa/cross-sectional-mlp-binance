# 冻结 55% 对照配置纠正回执

核验时间：2026-11-15T00:23:45.531407+08:00

原 `candidate_audit_01/snapshot/reported/evaluate_and_plot.py` 的 `opt_frozen_risk_control` 神经占比为 0.55，后续 `paired_bootstrap_full_period_20261114/run_paired_bootstrap.py` 错写为 0.60。后者正常成本夏普 1.904 不是原冻结配置的延长结果。原产物全部保留，不再将其标为原 55% 对照。

已在 `roles/frozen_control_repair_20261115_01/` 先登记修复协议，随后 smoke + 正常/双倍成本各一次正式回放。复用冻结预测与已有数据，无训练、新推理、下载或下单。两档成本历史 974 日资格/仓位/风险/末次清算前净值均复现；其余六条未受影响曲线历史前缀一致。

全期 2024-01-01 至 2026-11-14：55% 修复版正常成本净收益 34.0412%、最大回撤 3.2563%、夏普 1.9390；双倍成本净收益 28.8323%、夏普 1.6794。具体回撤以 summary.csv 原值为准。

独立原始现金流重建 12,576 根柱通过，最大权益误差 3.51e-10；4 组配对区间独立复算通过；674 个既有输入文件哈希前后不变。选择偏差限制仍在，未升格为独立样本外或目标达标证明。32 维任务继续原方案与资源限制，13/18 完成，第14任务（2026-01-01 seed1）运行中。

权威报告：`roles/frozen_control_repair_20261115_01/REPORT.md`
报告 sha256：`ecb90ed7784f58b602ff94326b8562f520dcbff12aaab6af26938331ee27329a`
独立复核：`roles/frozen_control_repair_20261115_01/independent_verification.json`
复核 sha256：`456b3c2f813563779006559ca0c09aee88cdf1ee29ed33cd7b01ae7fc11f0188`
验收：`roles/frozen_control_repair_20261115_01/acceptance.json`
验收 sha256：`7519b3cec01312addfb269a50d26e9b3f416fc24ba58158de2cd6ce7c4afff08`

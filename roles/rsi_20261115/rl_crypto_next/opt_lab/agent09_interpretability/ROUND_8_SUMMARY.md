# Opt-09 Round 8: Zero-Shot `u60 -> u16` Transfer Feature-Mask & Horizon Proof-of-Concept (Strictly Causal)

> Zero OOS peeking: tests pre-registered `Micro4` mask (`mom_1, mom_2, mom_6, rk_m6`), strictly Pre-OOS (`2021–2023`) detected domain-flip mask, and strictly per-fold causal `[train_start..train_end)` automatic mask in double-purged walk-forward `u60 -> u16` zero-shot transfer!

## 1. Strictly Pre-OOS (`2021–2023`) & Per-Fold Causal Domain-Flip Channels Detected (ZERO 2024–2026 Peeking!)

- **Pre-OOS `2021–2023` 24h flips**: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'semi_asym']` (`ch=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 37]`).
- **Pre-OOS `2021–2023` 7d flips**: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'ls_top_pos', 'rk_ls_top', 'semi_asym']` (`ch=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 32, 34, 37]`).
- **Pre-OOS `2021–2023` Union**: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'ls_top_pos', 'rk_ls_top', 'semi_asym']` (`ch=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 32, 34, 37]`).
- **Per-Fold Causal Flips (Fold 0 `2024-01` -> Fold 5 `2026-07`)**:
  - `2024-01-01`: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'ls_global', 'acc_2', 'semi_asym']`
  - `2024-07-01`: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'f_acc_odd', 'semi_asym']`
  - `2025-01-01`: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'f_168_odd', 'f_acc_odd', 'acc_2', 'semi_asym']`
  - `2025-07-01`: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'macd_3', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'f_168_odd', 'f_acc_odd', 'acc_2', 'semi_asym']`
  - `2026-01-01`: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_126', 'mom_252', 'macd_1', 'macd_2', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'f_168_odd', 'f_acc_odd', 'acc_2', 'semi_asym']`
  - `2026-07-01`: `['mom_1', 'mom_2', 'mom_6', 'mom_18', 'mom_42', 'mom_252', 'macd_1', 'idio_6', 'idio_18', 'idio_42', 'idio_126', 'rk_m6', 'rk_m18', 'rk_m42', 'rk_m126', 'rk_id42', 'f_168_odd', 'f_acc_odd', 'semi_asym']`

## 2. Zero-Shot `u60 -> u16` Transfer Results — Raw `CorrSqueeze` Execution

| Arm | Horizon | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | Rev24h β(t) | 9F α t_NW |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| H24h_U16_Native_All40_RawExec | H24h | 1.54 | 1.25 | 0.96 | 5.33 | -9.95 | 1.51 | 76.4 | 0.88 | -11.0 | 2.07 | -0.15 | -1.56 | +0.105(+4.9) | -1.00 |
| H24h_U60_Transfer_All40_RawExec | H24h | 1.44 | 1.20 | 0.95 | 5.84 | -10.07 | 1.39 | 64.3 | 0.89 | -11.9 | 0.98 | -3.34 | -0.98 | +0.069(+2.4) | -0.33 |
| H24h_U60_Transfer_PreRegMicro4_RawExec | H24h | 1.50 | 1.25 | 1.00 | 6.04 | -10.00 | 1.46 | 64.3 | 0.96 | -11.4 | 1.02 | -3.31 | -0.84 | +0.069(+2.4) | -0.21 |
| H24h_U60_Transfer_PreOOS2123Mask_RawExec | H24h | 1.44 | 1.21 | 0.98 | 6.24 | -9.53 | 1.49 | 60.2 | 0.94 | -11.1 | 0.89 | -4.49 | -0.03 | +0.046(+2.0) | -0.56 |
| H24h_U60_Transfer_PerFoldCausalMask_RawExec | H24h | 1.54 | 1.31 | 1.08 | 6.73 | -9.66 | 1.62 | 60.2 | 1.05 | -12.3 | 1.29 | -2.59 | -0.70 | +0.060(+2.6) | -0.21 |
| H24h_U60_Transfer_Diag7ChMask_RawExec | H24h | 1.50 | 1.25 | 1.01 | 6.05 | -10.07 | 1.46 | 64.4 | 0.95 | -11.0 | 1.00 | -3.12 | -0.90 | +0.068(+2.3) | -0.27 |
| H7d_U16_Native_All40_RawExec | H7d | 1.44 | 1.27 | 1.10 | 8.32 | -9.92 | 1.78 | 53.5 | 0.87 | -12.9 | 2.03 | -1.03 | -1.70 | +0.089(+3.5) | -0.59 |
| H7d_U60_Transfer_All40_RawExec | H7d | 1.63 | 1.46 | 1.28 | 9.25 | -9.54 | 2.10 | 52.9 | 1.04 | -14.4 | 1.85 | -2.01 | -1.01 | +0.077(+2.1) | -0.10 |
| H7d_U60_Transfer_PreRegMicro4_RawExec | H7d | 1.65 | 1.47 | 1.30 | 9.37 | -9.66 | 2.10 | 52.7 | 1.06 | -14.3 | 1.84 | -2.13 | -0.93 | +0.079(+2.2) | -0.05 |
| H7d_U60_Transfer_PreOOS2123Mask_RawExec | H7d | 1.41 | 1.24 | 1.07 | 8.21 | -9.94 | 1.60 | 49.1 | 0.82 | -12.1 | 1.09 | -4.60 | +0.40 | +0.015(+0.5) | -0.79 |
| H7d_U60_Transfer_PerFoldCausalMask_RawExec | H7d | 1.52 | 1.35 | 1.18 | 9.03 | -9.87 | 1.80 | 48.6 | 0.92 | -14.1 | 1.57 | -2.14 | -0.40 | +0.030(+1.0) | -0.42 |
| H7d_U60_Transfer_Diag7ChMask_RawExec | H7d | 1.76 | 1.58 | 1.40 | 9.71 | -9.45 | 2.31 | 53.8 | 1.19 | -14.0 | 1.85 | -1.80 | -0.93 | +0.088(+2.4) | +0.26 |

## 3. Zero-Shot `u60 -> u16` Transfer Results — `PreStagV6_VolCeil(8.5%)` Execution

| Arm | Horizon | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | Rev24h β(t) | 9F α t_NW |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| H24h_U16_Native_All40_PreStag8p5 | H24h | 1.73 | 1.41 | 1.09 | 5.42 | -6.92 | 1.50 | 53.2 | 1.09 | -6.4 | 1.88 | +0.14 | -1.20 | +0.072(+7.4) | -0.13 |
| H24h_U60_Transfer_All40_PreStag8p5 | H24h | 1.68 | 1.41 | 1.14 | 6.19 | -6.20 | 1.55 | 42.2 | 1.13 | -5.4 | 0.97 | -3.16 | -0.23 | +0.034(+2.0) | +0.17 |
| H24h_U60_Transfer_PreRegMicro4_PreStag8p5 | H24h | 1.70 | 1.43 | 1.16 | 6.31 | -6.11 | 1.61 | 42.2 | 1.17 | -5.3 | 0.87 | -3.26 | -0.21 | +0.033(+2.0) | +0.22 |
| H24h_U60_Transfer_PreOOS2123Mask_PreStag8p5 | H24h | 1.37 | 1.12 | 0.87 | 5.49 | -5.81 | 1.29 | 38.7 | 0.92 | -5.7 | 0.62 | -4.60 | +0.32 | +0.020(+1.5) | -0.65 |
| H24h_U60_Transfer_PerFoldCausalMask_PreStag8p5 | H24h | 1.46 | 1.21 | 0.96 | 5.86 | -6.00 | 1.37 | 38.9 | 1.00 | -6.4 | 1.13 | -2.58 | -0.29 | +0.029(+2.1) | -0.40 |
| H24h_U60_Transfer_Diag7ChMask_PreStag8p5 | H24h | 1.75 | 1.48 | 1.21 | 6.50 | -6.11 | 1.68 | 42.2 | 1.19 | -5.0 | 0.92 | -3.07 | -0.16 | +0.032(+1.9) | +0.35 |
| H7d_U16_Native_All40_PreStag8p5 | H7d | 1.63 | 1.44 | 1.25 | 8.62 | -6.05 | 1.87 | 33.7 | 1.11 | -7.4 | 2.13 | -0.77 | -1.67 | +0.061(+4.9) | +0.16 |
| H7d_U60_Transfer_All40_PreStag8p5 | H7d | 1.78 | 1.58 | 1.39 | 9.27 | -5.38 | 2.23 | 32.8 | 1.25 | -6.0 | 1.71 | -2.11 | -0.83 | +0.041(+2.3) | +0.21 |
| H7d_U60_Transfer_PreRegMicro4_PreStag8p5 | H7d | 1.77 | 1.58 | 1.39 | 9.23 | -5.33 | 2.25 | 32.8 | 1.24 | -6.5 | 1.69 | -2.08 | -0.55 | +0.040(+2.3) | +0.21 |
| H7d_U60_Transfer_PreOOS2123Mask_PreStag8p5 | H7d | 1.44 | 1.25 | 1.05 | 7.47 | -6.22 | 1.41 | 31.1 | 0.90 | -5.2 | 0.87 | -4.76 | +0.63 | +0.006(+0.3) | -0.66 |
| H7d_U60_Transfer_PerFoldCausalMask_PreStag8p5 | H7d | 1.46 | 1.27 | 1.09 | 7.76 | -5.93 | 1.54 | 31.0 | 0.93 | -6.2 | 1.20 | -2.50 | -0.38 | +0.017(+1.0) | -0.50 |
| H7d_U60_Transfer_Diag7ChMask_PreStag8p5 | H7d | 1.88 | 1.69 | 1.49 | 9.45 | -5.25 | 2.42 | 33.8 | 1.36 | -6.2 | 1.77 | -1.78 | -0.63 | +0.046(+2.5) | +0.54 |

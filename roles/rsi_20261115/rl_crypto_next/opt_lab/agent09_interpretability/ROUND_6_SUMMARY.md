# Opt-09 Round 6: End-to-End Fragility, LOMO Ablation, LOGO Stress & 1h-Clock Audit of Strict-C0 Mechanistic Champion

> Champion Artifact: `V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz` (strictly frozen `<= 2026-09-01`, `0.00e+00` end-to-end causal prefix & sign-odd invariance verified in `test_mech_audit_r6.py`).

## 1. Leave-One-Mechanism-Out (LOMO) Ablation Matrix (Every Component Verified!)

| Variant | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | MaxNet | 9F α t_NW | DSR(132/266) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FULL_V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5 | 2.88 | 2.70 | 2.52 | 2.34 | 15.89 | +15.7 | -2.82 | 5.58 | 23.1 | 2.27 | -2.0 | 2.75 | +0.83 | +1.71 | 0.0500 | +2.50 | 0.963/0.939 |
| DROP_Shrink50_UseVG | 2.74 | 2.56 | 2.37 | 2.19 | 14.96 | +15.2 | -2.83 | 5.39 | 24.0 | 2.16 | -2.5 | 2.67 | +1.13 | +1.30 | 0.0500 | +2.06 | 0.932/0.895 |
| DROP_EMA25_Basis | 2.71 | 2.52 | 2.33 | 2.15 | 14.43 | +14.5 | -2.95 | 4.92 | 23.8 | 2.09 | -2.1 | 2.37 | +0.65 | +1.50 | 0.0500 | +2.06 | 0.927/0.887 |
| DROP_NoClone_KeepV16Fam4 | 2.84 | 2.67 | 2.49 | 2.31 | 16.00 | +15.5 | -2.75 | 5.64 | 22.8 | 2.24 | -2.4 | 2.63 | +0.31 | +1.80 | 0.0500 | +2.41 | 0.955/0.926 |
| SWAP_HeavySide_To_AdditiveC0 | 2.79 | 2.62 | 2.45 | 2.27 | 16.02 | +15.4 | -3.06 | 5.03 | 22.5 | 2.19 | -2.2 | 2.64 | +0.60 | +1.32 | 0.0500 | +2.13 | 0.947/0.915 |
| ALL40_ZeroExcl_PreReg40F_HeavySideC0_Shrink50 | 2.16 | 2.01 | 1.85 | 1.70 | 14.17 | +6.7 | -1.76 | 3.82 | 11.9 | 1.65 | -0.9 | 1.93 | -1.40 | +0.39 | 0.0500 | +1.24 | 0.729/0.646 |

## 2. Leave-One-Generation-Out (LOGO) Fragility Audit (Drop Each Gen `V7..V16` Individually)

| Dropped Gen | 1x SR | 2x SR | 3x SR | BE x | MDD% | Calmar | TO/yr | Ex-TRX | Bear SR | JulAug26 | MaxNet | 9F α t_NW | DSR(132/266) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LOGO_Drop_V7 | 2.43 | 2.26 | 2.08 | 14.93 | -2.80 | 4.94 | 22.0 | 2.03 | 2.62 | +0.71 | 0.0500 | +1.93 | 0.906/0.860 |
| LOGO_Drop_V9 | 2.50 | 2.31 | 2.13 | 14.33 | -3.15 | 4.68 | 24.4 | 2.06 | 2.49 | +0.60 | 0.0500 | +2.07 | 0.922/0.880 |
| LOGO_Drop_V11 | 2.65 | 2.48 | 2.31 | 16.57 | -2.89 | 5.37 | 21.9 | 2.24 | 2.62 | +0.91 | 0.0500 | +2.34 | 0.954/0.926 |
| LOGO_Drop_V12 | 2.66 | 2.47 | 2.28 | 14.93 | -2.70 | 5.73 | 24.4 | 2.25 | 2.66 | +1.28 | 0.0500 | +2.33 | 0.953/0.924 |
| LOGO_Drop_V13 | 2.33 | 2.17 | 2.00 | 14.89 | -3.04 | 4.40 | 21.3 | 1.93 | 2.55 | +0.77 | 0.0500 | +1.61 | 0.864/0.804 |
| LOGO_Drop_V14 | 2.49 | 2.30 | 2.12 | 14.73 | -3.31 | 4.38 | 23.3 | 2.08 | 2.34 | +0.16 | 0.0500 | +1.97 | 0.930/0.891 |
| LOGO_Drop_V15 | 2.79 | 2.61 | 2.43 | 16.41 | -2.78 | 5.90 | 23.2 | 2.36 | 2.84 | +1.09 | 0.0500 | +2.63 | 0.971/0.951 |
| LOGO_Drop_V16 | 2.48 | 2.29 | 2.10 | 14.08 | -3.13 | 4.68 | 24.7 | 2.06 | 2.53 | +0.74 | 0.0500 | +1.99 | 0.920/0.877 |

- **LOGO Floor (Worst Single-Generation Removal)**: `min 1x SR = 2.33`, `min 2x SR = 2.17`, ALL 8/8 LOGO runs keep `MaxNet <= 0.0500` and `pos_folds = 6/6`!

## 3. Extreme Cost Stress (`0x .. 5x`), Latency Decay, Smoothness & 1h-Clock Realism

| Cost Mult | 4h Sharpe | AnnRet% | MDD% | Calmar |
|---|---:|---:|---:|---:|
| 0x | 2.88 | +16.9 | -2.75 | 6.12 |
| 1x | 2.70 | +15.7 | -2.82 | 5.58 |
| 2x | 2.52 | +14.6 | -2.88 | 5.06 |
| 3x | 2.34 | +13.4 | -2.94 | 4.57 |
| 4x | 2.16 | +12.3 | -3.00 | 4.11 |
| 5x | 1.97 | +11.2 | -3.06 | 3.66 |

- **6-Fold Walk-Forward Consistency**: `6/6` positive folds: `{'2024-01-01': 2.9306, '2024-07-01': 3.2175, '2025-01-01': 2.2977, '2025-07-01': 1.5635, '2026-01-01': 4.1487, '2026-07-01': 0.8314}`.
- **Tail Smoothness & Concentration**: `PosCoins = 14/16`, `EffN(PnL) = 8.92`, `PosMonths = 75.0%`, `ExTop3d SR = 2.44`, `ExTop10d SR = 2.02`, `Boot 95% CI = [1.5672, 3.8199]`, `Skew = 0.917`, `Hold = 297h`, `Ret@4h = 96%`, `Ret@24h = 83%`.
- **1h-Clock Realism (`u16_binance_1h_bundle.npz`)**: `0x/1x/2x/3x SR = 2.89/2.71/2.53/2.34`, `BE = 15.80x`, `AnnRet = +15.7%`, `MDD = -2.83%`, `Calmar = 5.54`, `Bear SR = 2.62`, `JulAug26 = +0.85`, `MaxNet = 0.0500`.

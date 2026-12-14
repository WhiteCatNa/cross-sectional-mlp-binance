# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round 6 Summary

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  
> **Gate Version**: `opt10_promotion_gate_v1.7` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  
> **Cumulative Trials Ledger**: `N_nominal_total = 547` (V1–V6: `34`, V7–V16 live 4h: `118`, 1h Mode A: `18`, 1h Mode B: `16`, opt_lab siblings: `361` across `96` reports, `114` `.npz` arrays) | `N_eff_corr_adjusted = 305`

## 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (`S=16`, Exact `C(16,8)=12,870`)

| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_live_118` | `1x` | `0` | 118 | **0.3347** | +1.226 | +2.76 | +1.80 | -0.830 | 0.0229 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (31.1% / 0.00) |
| `all_live_118` | `1x` | `42` | 118 | **0.3765** | +1.324 | +2.83 | +1.86 | -0.919 | 0.0350 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (30.9% / 0.00) |
| `all_live_118` | `2x` | `0` | 118 | **0.2807** | +2.503 | +2.53 | +1.71 | -0.713 | 0.0461 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (44.0% / 0.00) |
| `all_live_118` | `2x` | `42` | 118 | **0.3076** | +2.503 | +2.60 | +1.77 | -0.795 | 0.0596 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (40.6% / 0.00) |
| `all_live_118` | `3x` | `0` | 118 | **0.2257** | +3.127 | +2.32 | +1.63 | -0.673 | 0.0636 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (52.6% / 0.00) |
| `all_live_118` | `3x` | `42` | 118 | **0.2432** | +2.773 | +2.40 | +1.69 | -0.710 | 0.0667 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (46.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `0` | 189 | **0.0374** | +3.264 | +3.25 | +2.88 | -0.928 | 0.0072 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (55.1% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `42` | 189 | **0.0397** | +2.890 | +3.33 | +2.90 | -0.811 | 0.0073 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (46.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `0` | 189 | **0.0242** | +3.423 | +3.07 | +2.73 | -0.958 | 0.0096 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (56.0% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `42` | 189 | **0.0198** | +3.125 | +3.14 | +2.77 | -0.812 | 0.0068 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (47.8% / 0.00) |
| `ensembles_78` | `1x` | `0` | 78 | **0.1451** | +2.695 | +2.67 | +2.22 | -0.818 | 0.0068 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (51.4% / 0.00) |
| `ensembles_78` | `1x` | `42` | 78 | **0.2047** | +2.499 | +2.75 | +2.24 | -0.787 | 0.0043 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (45.0% / 0.00) |
| `ensembles_78` | `2x` | `0` | 78 | **0.1367** | +3.232 | +2.46 | +2.09 | -0.809 | 0.0109 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (62.3% / 0.00) |
| `ensembles_78` | `2x` | `42` | 78 | **0.1622** | +2.931 | +2.55 | +2.13 | -0.758 | 0.0082 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (53.6% / 0.00) |
| `families_40` | `1x` | `0` | 40 | **0.4242** | +0.550 | +2.65 | +1.45 | -0.901 | 0.0288 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (36.6% / 0.01) |
| `families_40` | `1x` | `42` | 40 | **0.4967** | +0.049 | +2.69 | +1.39 | -0.811 | 0.0476 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (34.6% / 0.05) |
| `families_40` | `2x` | `0` | 40 | **0.4355** | +0.657 | +2.37 | +1.19 | -0.840 | 0.0723 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (39.2% / 0.00) |
| `families_40` | `2x` | `42` | 40 | **0.4873** | +0.049 | +2.42 | +1.13 | -0.775 | 0.0945 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (36.2% / 0.04) |
| `families_40` | `3x` | `0` | 40 | **0.4257** | +0.657 | +2.11 | +0.93 | -0.748 | 0.1350 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (40.6% / 0.00) |
| `families_40` | `3x` | `42` | 40 | **0.4365** | +0.245 | +2.17 | +0.90 | -0.704 | 0.1442 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (36.3% / 0.02) |
| `hourly_1h_universe` | `1x` | `0` | 72 | **0.0258** | +3.570 | +3.43 | +3.21 | -0.918 | 0.0000 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (70.1% / 0.00) |
| `hourly_1h_universe` | `1x` | `168` | 72 | **0.0333** | +3.150 | +3.51 | +3.25 | -0.766 | 0.0000 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (62.1% / 0.00) |
| `hourly_1h_universe` | `2x` | `0` | 72 | **0.0269** | +3.150 | +3.21 | +2.97 | -0.927 | 0.0000 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (63.0% / 0.00) |
| `hourly_1h_universe` | `2x` | `168` | 72 | **0.0339** | +3.150 | +3.30 | +3.02 | -0.787 | 0.0000 | `Opt07_R3_PreReg40F_RP50_Bal_LowKurt_` (55.8% / 0.00) |
| `modern_v13_v16_families_16` | `1x` | `0` | 16 | **0.3692** | +0.606 | +2.58 | +1.66 | -0.956 | 0.0246 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (43.7% / 0.05) |
| `modern_v13_v16_families_16` | `1x` | `42` | 16 | **0.3658** | +0.606 | +2.58 | +1.63 | -0.771 | 0.0436 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (46.5% / 0.06) |
| `modern_v13_v16_families_16` | `2x` | `0` | 16 | **0.3408** | +0.875 | +2.32 | +1.42 | -0.904 | 0.0518 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (47.0% / 0.03) |
| `modern_v13_v16_families_16` | `2x` | `42` | 16 | **0.3346** | +0.875 | +2.32 | +1.39 | -0.700 | 0.0782 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (49.9% / 0.04) |

## 2. Multiple-Hypothesis Control: Hansen SPA & Romano-Wolf (2005) StepM (`B=5,000`, `block=42` 4h / 7d)

- **Unified Cross-Timeframe Pool (4h Live + 4h Siblings + 1h Models on UTC 4h Clock, `K=261`)**:
  - `1x`: Hansen `p_SPA_c = 0.00000` (`t_SPA = 5.216`), Romano-Wolf StepM survivors: **`168/261`** at `FWER<=0.05` (`142` at `0.01`); Sharpe-RW: `181/261` at `0.05`.
  - `2x`: Hansen `p_SPA_c = 0.00000` (`t_SPA = 4.876`), Romano-Wolf StepM survivors: **`151/261`** at `FWER<=0.05` (`126` at `0.01`).
- **1h Universe (`K=72`, Opt-02 Mode A v2 + Mode A v1 + Mode B 1h)**: `1x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `62/72`; `2x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `59/72`.
- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = 0.00140`, RW-StepM `<=0.05`: `12/40`; `2x` `p_SPA_c = 0.00460`, RW-StepM `<=0.05`: `3/40`.

## 3. Verified 8-Point Promotion Gate Leaderboard

- **Total Evaluated**: `248` (`PASS`: **52**, `CONDITIONAL`: **49**, `REJECT`: **147**)
- **Live Sibling & 1h Mode B Candidates Independently Verified**: `114` sibling + `16` Mode B 1h

### Strict `PASS` Survivors (All 8 Gates Clean)

| Rank | Model | Source | TF | 1x SR | 2x SR | 3x SR | BE | Calmar | MDD% | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR(N_nom) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `agent08_execution_stress::Opt07_R3_PreReg40F_RP50_Bal_LowKurt__Opt08_R7_Uniform4h` | `agent08_execution_stress` | 4h | +3.20 | +3.03 | +2.85 | 18.9x | 6.17 | -2.0 | +2.74 | 14/16 | 6/6 | +1.87 | +3.02 | 24.7 | 0.0500 | 0.0002 | 0.982 |
| 2 | `agent08_execution_stress::Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__Opt08_R7_Uniform4h` | `agent08_execution_stress` | 4h | +3.06 | +2.92 | +2.79 | 23.4x | 6.19 | -2.0 | +2.60 | 13/16 | 6/6 | +1.49 | +2.88 | 48.5 | 0.0500 | 0.0002 | 0.973 |
| 3 | `agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0_oos` | `agent07_ensemble_risk` | 4h | +3.05 | +2.87 | +2.69 | 17.8x | 6.28 | -2.1 | +2.60 | 13/16 | 6/6 | +1.00 | +2.88 | 44.1 | 0.0500 | 0.0002 | 0.972 |
| 4 | `agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +3.03 | +2.80 | +2.57 | 14.1x | 5.40 | -2.3 | +2.59 | 14/16 | 6/6 | +0.91 | +2.89 | 22.2 | 0.0500 | 0.0002 | 0.965 |
| 5 | `agent08_execution_stress::OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Opt08_R7_Uniform4h` | `agent08_execution_stress` | 4h | +2.93 | +2.80 | +2.67 | 23.3x | 6.24 | -2.0 | +2.45 | 13/16 | 6/6 | +1.26 | +2.80 | 38.8 | 0.0500 | 0.0004 | 0.956 |
| 6 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_1hBrakePreFund_NoDT` | `agent08_execution_stress` | 1h | +2.91 | +2.68 | +2.46 | 13.8x | 4.88 | -3.0 | +2.54 | 13/16 | 6/6 | +0.64 | +2.79 | 37.5 | 0.0500 | 0.0006 | 0.944 |
| 7 | `agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_LowKurt16_C0_oos` | `agent07_ensemble_risk` | 4h | +2.93 | +2.67 | +2.41 | 12.5x | 4.75 | -2.6 | +2.52 | 13/16 | 6/6 | +0.99 | +2.82 | 19.5 | 0.0500 | 0.0004 | 0.947 |
| 8 | `agent07_ensemble_risk::Opt07_R3_Hier2L_RP75_GARCH_Apex_C0_oos` | `agent07_ensemble_risk` | 4h | +2.81 | +2.59 | +2.37 | 13.7x | 6.14 | -2.5 | +2.38 | 14/16 | 6/6 | +0.25 | +2.70 | 23.9 | 0.0500 | 0.0004 | 0.931 |
| 9 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.75 | +2.54 | +2.32 | 13.8x | 6.00 | -3.5 | +2.35 | 14/16 | 6/6 | +0.70 | +2.70 | 20.3 | 0.0500 | 0.0010 | 0.909 |
| 10 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.75 | +2.55 | +2.34 | 14.4x | 5.95 | -2.5 | +2.36 | 14/16 | 6/6 | +0.73 | +2.69 | 22.6 | 0.0500 | 0.0012 | 0.908 |
| 11 | `agent08_execution_stress::Opt09_V17_HeavySideC0_Bal8p5__Opt08_R6_Uniform4h` | `agent08_execution_stress` | 4h | +2.74 | +2.61 | +2.49 | 22.9x | 5.51 | -2.6 | +2.31 | 14/16 | 6/6 | +0.77 | +2.63 | 40.4 | 0.0500 | 0.0004 | 0.918 |
| 12 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0_oos` | `agent07_ensemble_risk` | 4h | +2.81 | +2.61 | +2.41 | 14.9x | 4.95 | -3.0 | +2.44 | 12/16 | 6/6 | +0.64 | +2.56 | 28.0 | 0.0500 | 0.0006 | 0.928 |
| 13 | `agent07_ensemble_risk::Opt07_R3_Hier2L_RP75_GARCH_Calmar6_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.74 | +2.48 | +2.23 | 11.7x | 6.02 | -2.3 | +2.34 | 14/16 | 6/6 | +0.20 | +2.62 | 17.8 | 0.0500 | 0.0010 | 0.913 |
| 14 | `agent08_execution_stress::Opt07_Hier2L_UltraLowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.76 | +2.55 | +2.33 | 13.7x | 4.51 | -3.1 | +2.39 | 14/16 | 6/6 | +0.60 | +2.72 | 29.7 | 0.0500 | 0.0010 | 0.916 |
| 15 | `agent08_execution_stress::Opt07_Hier2L_LowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.74 | +2.54 | +2.34 | 14.8x | 4.71 | -2.9 | +2.36 | 14/16 | 6/6 | +0.34 | +2.68 | 37.2 | 0.0500 | 0.0010 | 0.911 |
| 16 | `agent08_execution_stress::Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.71 | +2.52 | +2.34 | 15.5x | 4.96 | -2.8 | +2.34 | 14/16 | 6/6 | +0.13 | +2.67 | 41.8 | 0.0500 | 0.0010 | 0.905 |
| 17 | `agent09_interpretability::V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos` | `agent09_interpretability` | 4h | +2.70 | +2.52 | +2.34 | 15.9x | 5.58 | -2.8 | +2.27 | 14/16 | 6/6 | +0.83 | +2.59 | 31.8 | 0.0500 | 0.0004 | 0.907 |
| 18 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.77 | +2.57 | +2.37 | 14.7x | 4.04 | -3.1 | +2.38 | 13/16 | 6/6 | +0.99 | +2.66 | 31.7 | 0.0500 | 0.0018 | 0.913 |
| 19 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.74 | +2.50 | +2.26 | 12.5x | 4.91 | -2.8 | +2.36 | 13/16 | 6/6 | +0.57 | +2.55 | 19.1 | 0.0500 | 0.0010 | 0.907 |
| 20 | `agent09_interpretability::V17_PlateauAvg6_StrictC0_Bal8p5_oos` | `agent09_interpretability` | 4h | +2.70 | +2.52 | +2.35 | 16.4x | 5.30 | -3.0 | +2.26 | 14/16 | 6/6 | +0.90 | +2.57 | 32.3 | 0.0500 | 0.0008 | 0.905 |
| 21 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.76 | +2.59 | +2.41 | 16.8x | 3.83 | -3.3 | +2.37 | 12/16 | 6/6 | +1.04 | +2.64 | 37.3 | 0.0500 | 0.0016 | 0.910 |
| 22 | `agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_UltraLowKurt14_C0_oos` | `agent07_ensemble_risk` | 4h | +2.75 | +2.48 | +2.22 | 11.4x | 4.36 | -2.7 | +2.33 | 12/16 | 6/6 | +0.81 | +2.66 | 16.9 | 0.0500 | 0.0004 | 0.911 |
| 23 | `agent07_ensemble_risk::Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.64 | +2.44 | +2.24 | 14.4x | 5.48 | -2.9 | +2.23 | 14/16 | 6/6 | +0.53 | +2.49 | 25.8 | 0.0500 | 0.0010 | 0.887 |
| 24 | `agent07_ensemble_risk::Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.65 | +2.41 | +2.18 | 12.3x | 5.12 | -3.0 | +2.29 | 14/16 | 6/6 | +0.33 | +2.54 | 21.3 | 0.0500 | 0.0010 | 0.889 |
| 25 | `agent08_execution_stress::Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.66 | +2.46 | +2.27 | 14.5x | 4.47 | -3.0 | +2.28 | 14/16 | 6/6 | +0.53 | +2.56 | 22.1 | 0.0500 | 0.0010 | 0.892 |

### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)

| Rank | Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `agent08_execution_stress::Opt07_R3_PreReg40F_RP50_Bal_LowKurt__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +3.40 | +3.18 | 6.90 | +2.95 | 14/16 | 6/6 | +1.92 | +3.31 | 20.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 2 | `agent08_execution_stress::Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +3.26 | +3.08 | 6.83 | +2.82 | 14/16 | 6/6 | +1.73 | +3.17 | 34.9 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 3 | `agent08_execution_stress::Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__NoDT__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +3.24 | +3.01 | 7.04 | +2.81 | 13/16 | 6/6 | +1.14 | +3.16 | 32.4 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 4 | `agent08_execution_stress::OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +3.14 | +2.97 | 6.27 | +2.69 | 14/16 | 6/6 | +1.67 | +3.06 | 26.6 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 5 | `agent08_execution_stress::Opt07_R3_PreReg40F_RP50_ExactZC_Apex__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +3.07 | +2.89 | 6.49 | +2.64 | 13/16 | 6/6 | +2.25 | +2.97 | 45.4 | 0.0416 | `gate1_causality,gate2_odd_symmetry` |
| 6 | `agent07_ensemble_risk::Opt07_R4_PreReg40F_RP50_CvxGARCH_Calmar66_C0_oos` | `agent07_ensemble_risk` | 4h | +3.06 | +2.86 | 6.66 | +2.60 | 14/16 | 6/6 | +0.07 | +2.94 | 28.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 7 | `agent07_ensemble_risk::Opt07_R4_PreReg40F_RP50_CvxGARCH_Growth_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +3.07 | +2.85 | 6.28 | +2.62 | 14/16 | 6/6 | +0.42 | +2.94 | 22.6 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 8 | `agent07_ensemble_risk::Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0_oos` | `agent07_ensemble_risk` | 4h | +3.03 | +2.80 | 6.14 | +2.58 | 14/16 | 6/6 | +0.05 | +3.01 | 17.7 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 9 | `agent08_execution_stress::Opt07_R3_Hier2L_RP75_Apex__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +3.04 | +2.83 | 5.85 | +2.60 | 14/16 | 6/6 | +0.29 | +3.00 | 21.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 10 | `agent07_ensemble_risk::Opt07_R4_PreReg40F_RP50_CvxGARCH_LowTO_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.99 | +2.79 | 6.38 | +2.54 | 14/16 | 6/6 | +0.49 | +2.90 | 21.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 11 | `agent08_execution_stress::Opt09_V17_HeavySideC0_Bal8p5__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +2.94 | +2.77 | 5.48 | +2.52 | 14/16 | 6/6 | +1.25 | +2.86 | 27.6 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 12 | `agent08_execution_stress::Opt09_V17_HeavySideC0_Bal8p5__QuadStack_v22_1h` | `agent08_execution_stress` | 1h | +2.93 | +2.76 | 5.55 | +2.51 | 14/16 | 6/6 | +1.15 | +2.86 | 27.4 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 13 | `agent07_ensemble_risk::Opt07_R4_PreReg40F_RP50_CvxGARCH_LowK15_Sqz_C0_oos` | `agent07_ensemble_risk` | 4h | +2.93 | +2.70 | 5.61 | +2.50 | 14/16 | 6/6 | +0.37 | +2.90 | 18.2 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 14 | `agent08_execution_stress::Opt07_R2_PreReg40F_LowTO_Apex__NoDT__QuadStack_v22_1h` | `agent08_execution_stress` | 1h | +2.93 | +2.68 | 5.31 | +2.57 | 13/16 | 6/6 | +0.57 | +2.83 | 22.6 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 15 | `agent08_execution_stress::Opt07_R2_PreReg40F_LowTO_Apex__NoDT__Inst_v22_AdapTWAP_POV100` | `agent08_execution_stress` | 1h | +2.90 | +2.65 | 5.24 | +2.53 | 13/16 | 6/6 | +0.54 | +2.82 | 22.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |

### Notable `REJECT` Diagnostics (High-Sharpe Legacy, Sibling, and 1h Mode B)

| Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_LowTO_Apex__1hNoDT__AdaptiveTWAP_Port50M` | `agent08_execution_stress` | 1h | +2.88 | +2.66 | 4.81 | +2.52 | 13/16 | 6/6 | +0.62 | 0.0500 | 37.8 | `gate2_odd_symmetry` |
| `agent08_execution_stress::Opt07_R1_Hier2L_UltraLowKurt_Bal__Tri1h__AdaptiveTWAP_Port50M` | `agent08_execution_stress` | 1h | +2.79 | +2.57 | 4.57 | +2.41 | 14/16 | 6/6 | +0.62 | 0.0500 | 30.0 | `gate2_odd_symmetry` |
| `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h__AdaptiveTWAP_Port50M` | `agent08_execution_stress` | 1h | +2.74 | +2.54 | 3.96 | +2.36 | 13/16 | 6/6 | +0.97 | 0.0500 | 31.8 | `gate2_odd_symmetry` |
| `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.66 | +2.42 | 4.81 | +2.35 | 13/16 | 5/6 | -1.06 | 0.0319 | 32.0 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.66 | +2.53 | 4.54 | +2.21 | 13/16 | 5/6 | -0.04 | 0.0500 | 44.4 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.65 | +2.53 | 4.18 | +2.23 | 13/16 | 5/6 | -0.11 | 0.0500 | 46.2 | `gate6_subperiod_consistency` |
| `ModeA_4h_Baseline_1hEval` | `1h_mode_b_v1` | 1h | +2.63 | +2.45 | 5.54 | +2.23 | 14/16 | 6/6 | +0.47 | 0.1267 | 30.5 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` | `V16_ensemble` | 4h | +2.61 | +2.43 | 5.71 | +2.21 | 14/16 | 6/6 | +0.47 | 0.1267 | 32.4 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0` | `V16_ensemble` | 4h | +2.58 | +2.39 | 5.78 | +2.18 | 14/16 | 6/6 | +0.35 | 0.1786 | 32.2 | `gate3_hard_c0` |
| `agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_Unscaled_C0_oos` | `agent07_ensemble_risk` | 4h | +2.55 | +2.41 | 4.93 | +1.93 | 13/16 | 5/6 | -0.32 | 0.0500 | 44.1 | `gate6_subperiod_consistency` |
| `agent09_interpretability::V17_PlateauAvg6_ExactZeroNet_Bal8p5_oos` | `agent09_interpretability` | 4h | +2.50 | +2.30 | 5.43 | +2.07 | 12/16 | 5/6 | -0.27 | 0.0000 | 33.4 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam1__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.42 | +2.28 | 4.55 | +2.07 | 13/16 | 5/6 | -1.72 | 0.0439 | 67.8 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam1_HS_FirmBlend_t035_g075_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.39 | +2.27 | 4.37 | +2.05 | 13/16 | 5/6 | -1.80 | 0.0456 | 64.5 | `gate6_subperiod_consistency` |
| `MTF_4hModeA_1hModeBV2_Eq50_50` | `1h_mode_b_v2` | 1h | +2.36 | +2.13 | 3.74 | +1.95 | 13/16 | 5/6 | -1.07 | 0.0000 | 28.9 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Stag12_Grow_12p2_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.31 | +2.21 | 5.31 | +1.89 | 12/16 | 5/6 | -0.15 | 0.0500 | 64.0 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Stag12_Grow_12p2__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.28 | +2.17 | 5.29 | +1.86 | 12/16 | 5/6 | -0.15 | 0.0500 | 65.3 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Opt07_PreReg40F_AutoHier3_Unscaled_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.24 | +2.12 | 4.12 | +1.79 | 12/16 | 5/6 | -0.25 | 0.0500 | 58.8 | `gate6_subperiod_consistency` |
| `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_ExactZC_oos` | `agent07_ensemble_risk` | 4h | +2.23 | +1.95 | 4.42 | +1.87 | 14/16 | 5/6 | -0.09 | 0.0000 | 32.7 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam4_HS_SlowInertia_t050_g050_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.10 | +2.00 | 3.19 | +1.80 | 11/16 | 5/6 | -1.90 | 0.0456 | 51.2 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_PreReg_40F_Opt08_R2` | `agent08_execution_stress` | 4h | +2.10 | +1.95 | 4.22 | +1.72 | 11/16 | 5/6 | -0.99 | 0.0500 | 49.9 | `gate6_subperiod_consistency` |

## 4. Sibling Scientific Hygiene Audit

- **[INFO] `agent01_1h_lowto` (1h_mode_b_postproc_ceiling_and_plateau)**: Tested 26 1h post-proc configs on H1_Fam1; best=L1Prox_0.015_6h (1x=+0.606, 2x=+0.491, TO=8.4x); plateau>=85%=0.04 (sharp peak!). Still far below promotion bar (requires Mode B v2 retrain).
- **[INFO] `agent03_v17_features` (train_locked_6law_composite_and_trial_accounting)**: Screened 35 odd feature candidates (10 passed <=2023-12-31 train-locked filter). Round 1 locked 6 odd laws + 3 even gates: standalone 6-law composite 1x=+1.72/2x=+1.54/JA26=+4.36 (80/20 V16_Fam1 blend: 1x=+2.57, Calmar=5.91, JA26=-0.29 — still <0 on JA26, recommend exporting .npz & testing 70/30 with V16_WtEns). All hypotheses counted in Opt-10 cumulative N_nominal_total=547 ledger.
- **[INFO] `agent02_mode_a_v2` (mode_a_v2_parameter_plateau_verified)**: Opt-02 Round 1 threshold sweep (4 thresholds): 4/4 win on all 6/6 champions with mean dSR_1x in [+0.137, +0.168] (broad flat plateau = 1.00).
- **[P2_METHOD_RISK] `agent09_interpretability` (soft_dsr_trial_count)**: Opt-09 Round 1 comparison_table reports `dsr_n40` (N=40), understating true cumulative trials (N_nominal_total=547, N_eff_corr=305). Use Opt-10 HAC-DSR(N_nominal=547) as canonical promotion DSR.

## 5. Actionable Gatekeeper Flags for Coordinator & Sibling Agents

- [OVERFIT_RISK] Pure 40-family universe has CSCV PBO = 0.424 (purged 42-bar: 0.497); ensemble diversification cuts 2x PBO to 0.281.
- [POST_SIBLING_CSCV] Including 71 new 4h sibling candidates (K=189), 2x CSCV PBO = 0.0242 (purged 42-bar: 0.0198), med logit = +3.423.
- [VERIFIED_SIBLING_PASS] 50 sibling candidates PASSED ALL 8 GATES with live callable `0.00e+00` causality/odd-symmetry & strict `mn<=0.05` C0: agent08_execution_stress::Opt07_R3_PreReg40F_RP50_Bal_LowKurt__Opt08_R7_Uniform4h (1x=+3.20/2x=+3.03/Calm=6.17/mn=0.0500), agent08_execution_stress::Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__Opt08_R7_Uniform4h (1x=+3.06/2x=+2.92/Calm=6.19/mn=0.0500), agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0_oos (1x=+3.05/2x=+2.87/Calm=6.28/mn=0.0500), agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0_oos (1x=+3.03/2x=+2.80/Calm=5.40/mn=0.0500)
- [SIBLING_REJECT] `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_ExactZC_oos` (agent07_ensemble_risk) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.23, 2x=+1.95, mn=0.0000).
- [SIBLING_REJECT] `agent07_ensemble_risk::Opt07_PreReg40F_AutoHier3_Unscaled_C0_oos` (agent07_ensemble_risk) REJECTED on ['gate5_breadth_concentration', 'gate6_subperiod_consistency'] (1x=+2.10, 2x=+1.95, mn=0.0500).
- [SIBLING_REJECT] `agent07_ensemble_risk::Opt07_R3_PreReg40F_RP50_Unscaled_C0_oos` (agent07_ensemble_risk) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.55, 2x=+2.41, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::PreZC_Hier2L_Balanced_8p5_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.65, 2x=+2.53, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::PreZC_Hier2L_Growth_12p0_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.66, 2x=+2.53, mn=0.0500).
- [CLAIM_MISMATCH] `agent08_execution_stress::PreZC_PreReg_40F_Opt08_R2` (agent08_execution_stress) had claim discrepancies: [{'metric': 'pos_coins', 'claimed': 10.0, 'verified': 11.0, 'abs_diff': 1.0, 'tolerance': 0.5}]
- [SIBLING_REJECT] `agent08_execution_stress::PreZC_PreReg_40F_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.10, 2x=+1.95, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::Stag12_Grow_12p2_HS_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.31, 2x=+2.21, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::V16_Fam1_HS_FirmBlend_t035_g075_P10_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.39, 2x=+2.27, mn=0.0456).
- [SIBLING_REJECT] `agent08_execution_stress::V16_Fam2_HS_SlowInertia_t050_g050_P10_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate5_breadth_concentration'] (1x=+1.76, 2x=+1.55, mn=0.0471).
- [SIBLING_REJECT] `agent08_execution_stress::V16_Fam3_HS_SlowInertia_t050_g050_P10_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate5_breadth_concentration'] (1x=+1.74, 2x=+1.56, mn=0.0442).
- [SIBLING_REJECT] `agent08_execution_stress::V16_Fam4_HS_SlowInertia_t050_g050_P10_Opt08_R2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.10, 2x=+2.00, mn=0.0456).
- [SIBLING_REJECT] `agent08_execution_stress::Opt07_PreReg40F_AutoHier3_Unscaled_C0__Opt08_R3_Uniform` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.24, 2x=+2.12, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::Stag12_Grow_12p2__Opt08_R3_Uniform` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.28, 2x=+2.17, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::V16_Fam1__Opt08_R3_Uniform` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.42, 2x=+2.28, mn=0.0439).
- [SIBLING_REJECT] `agent09_interpretability::V17_PlateauAvg6_ExactZeroNet_Bal8p5_oos` (agent09_interpretability) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.50, 2x=+2.30, mn=0.0000).
- [SIBLING_REJECT] `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.66, 2x=+2.42, mn=0.0319).
- [SIBLING_REJECT] `agent08_execution_stress::Opt07_R1_Hier2L_UltraLowKurt_Bal__Tri1h__AdaptiveTWAP_Port50M` (agent08_execution_stress) REJECTED on ['gate2_odd_symmetry'] (1x=+2.79, 2x=+2.57, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h__AdaptiveTWAP_Port50M` (agent08_execution_stress) REJECTED on ['gate2_odd_symmetry'] (1x=+2.74, 2x=+2.54, mn=0.0500).
- [SIBLING_REJECT] `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_LowTO_Apex__1hNoDT__AdaptiveTWAP_Port50M` (agent08_execution_stress) REJECTED on ['gate2_odd_symmetry'] (1x=+2.88, 2x=+2.66, mn=0.0500).

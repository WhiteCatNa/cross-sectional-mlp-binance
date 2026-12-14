# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round 4 Summary

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  
> **Gate Version**: `opt10_promotion_gate_v1.5` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  
> **Cumulative Trials Ledger**: `N_nominal_total = 348` (V1–V6: `34`, V7–V16 live 4h: `118`, 1h Mode A: `18`, 1h Mode B: `8`, opt_lab siblings: `170` across `60` reports, `53` `.npz` arrays) | `N_eff_corr_adjusted = 191`

## 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (`S=16`, Exact `C(16,8)=12,870`)

| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_live_118` | `1x` | `0` | 118 | **0.3347** | +1.226 | +2.76 | +1.80 | -0.830 | 0.0229 | `V7toV16_GrandApex_Hier2L_PreSt` (31.1% / 0.00) |
| `all_live_118` | `1x` | `42` | 118 | **0.3765** | +1.324 | +2.83 | +1.86 | -0.919 | 0.0350 | `V7toV16_GrandApex_Hier2L_PreSt` (30.9% / 0.00) |
| `all_live_118` | `2x` | `0` | 118 | **0.2807** | +2.503 | +2.53 | +1.71 | -0.713 | 0.0461 | `V7toV16_GrandApex_Hier2L_PreSt` (44.0% / 0.00) |
| `all_live_118` | `2x` | `42` | 118 | **0.3076** | +2.503 | +2.60 | +1.77 | -0.795 | 0.0596 | `V7toV16_GrandApex_Hier2L_PreSt` (40.6% / 0.00) |
| `all_live_118` | `3x` | `0` | 118 | **0.2257** | +3.127 | +2.32 | +1.63 | -0.673 | 0.0636 | `V7toV16_GrandApex_Hier2L_PreSt` (52.6% / 0.00) |
| `all_live_118` | `3x` | `42` | 118 | **0.2432** | +2.773 | +2.40 | +1.69 | -0.710 | 0.0667 | `V7toV16_GrandApex_Hier2L_PreSt` (46.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `0` | 159 | **0.1799** | +1.310 | +2.96 | +2.13 | -0.793 | 0.0141 | `agent07_ensemble_risk::Opt07_R` (24.9% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `42` | 159 | **0.1677** | +1.508 | +3.06 | +2.28 | -0.764 | 0.0200 | `agent07_ensemble_risk::Opt07_R` (24.1% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `0` | 159 | **0.1243** | +1.386 | +2.77 | +2.01 | -0.799 | 0.0231 | `agent07_ensemble_risk::Opt07_R` (23.1% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `42` | 159 | **0.1215** | +1.640 | +2.87 | +2.17 | -0.730 | 0.0291 | `agent07_ensemble_risk::Opt07_R` (22.7% / 0.00) |
| `ensembles_78` | `1x` | `0` | 78 | **0.1451** | +2.695 | +2.67 | +2.22 | -0.818 | 0.0068 | `V7toV16_GrandApex_Hier2L_PreSt` (51.4% / 0.00) |
| `ensembles_78` | `1x` | `42` | 78 | **0.2047** | +2.499 | +2.75 | +2.24 | -0.787 | 0.0043 | `V7toV16_GrandApex_Hier2L_PreSt` (45.0% / 0.00) |
| `ensembles_78` | `2x` | `0` | 78 | **0.1367** | +3.232 | +2.46 | +2.09 | -0.809 | 0.0109 | `V7toV16_GrandApex_Hier2L_PreSt` (62.3% / 0.00) |
| `ensembles_78` | `2x` | `42` | 78 | **0.1622** | +2.931 | +2.55 | +2.13 | -0.758 | 0.0082 | `V7toV16_GrandApex_Hier2L_PreSt` (53.6% / 0.00) |
| `families_40` | `1x` | `0` | 40 | **0.4242** | +0.550 | +2.65 | +1.45 | -0.901 | 0.0288 | `V16_Fam1_GrandApex_StreamNorm_` (36.6% / 0.01) |
| `families_40` | `1x` | `42` | 40 | **0.4967** | +0.049 | +2.69 | +1.39 | -0.811 | 0.0476 | `V16_Fam1_GrandApex_StreamNorm_` (34.6% / 0.05) |
| `families_40` | `2x` | `0` | 40 | **0.4355** | +0.657 | +2.37 | +1.19 | -0.840 | 0.0723 | `V16_Fam1_GrandApex_StreamNorm_` (39.2% / 0.00) |
| `families_40` | `2x` | `42` | 40 | **0.4873** | +0.049 | +2.42 | +1.13 | -0.775 | 0.0945 | `V16_Fam1_GrandApex_StreamNorm_` (36.2% / 0.04) |
| `families_40` | `3x` | `0` | 40 | **0.4257** | +0.657 | +2.11 | +0.93 | -0.748 | 0.1350 | `V16_Fam1_GrandApex_StreamNorm_` (40.6% / 0.00) |
| `families_40` | `3x` | `42` | 40 | **0.4365** | +0.245 | +2.17 | +0.90 | -0.704 | 0.1442 | `V16_Fam1_GrandApex_StreamNorm_` (36.3% / 0.02) |
| `hourly_1h_universe` | `1x` | `0` | 33 | **0.3278** | +0.480 | +2.89 | +2.42 | -0.963 | 0.0000 | `agent08_execution_stress::Opt0` (27.8% / 0.00) |
| `hourly_1h_universe` | `1x` | `168` | 33 | **0.3209** | +0.357 | +2.97 | +2.46 | -0.893 | 0.0000 | `agent08_execution_stress::Opt0` (25.5% / 0.54) |
| `hourly_1h_universe` | `2x` | `0` | 33 | **0.3130** | +0.480 | +2.69 | +2.23 | -0.965 | 0.0000 | `agent08_execution_stress::Opt0` (22.1% / 0.02) |
| `hourly_1h_universe` | `2x` | `168` | 33 | **0.3361** | +0.357 | +2.77 | +2.26 | -0.918 | 0.0000 | `agent08_execution_stress::Opt0` (22.7% / 0.68) |
| `modern_v13_v16_families_16` | `1x` | `0` | 16 | **0.3692** | +0.606 | +2.58 | +1.66 | -0.956 | 0.0246 | `V16_Fam1_GrandApex_StreamNorm_` (43.7% / 0.05) |
| `modern_v13_v16_families_16` | `1x` | `42` | 16 | **0.3658** | +0.606 | +2.58 | +1.63 | -0.771 | 0.0436 | `V16_Fam1_GrandApex_StreamNorm_` (46.5% / 0.06) |
| `modern_v13_v16_families_16` | `2x` | `0` | 16 | **0.3408** | +0.875 | +2.32 | +1.42 | -0.904 | 0.0518 | `V16_Fam1_GrandApex_StreamNorm_` (47.0% / 0.03) |
| `modern_v13_v16_families_16` | `2x` | `42` | 16 | **0.3346** | +0.875 | +2.32 | +1.39 | -0.700 | 0.0782 | `V16_Fam1_GrandApex_StreamNorm_` (49.9% / 0.04) |

## 2. Multiple-Hypothesis Control: Hansen SPA & Romano-Wolf (2005) StepM (`B=5,000`, `block=42` 4h / 7d)

- **Unified Cross-Timeframe Pool (4h Live + 4h Siblings + 1h Models on UTC 4h Clock, `K=192`)**:
  - `1x`: Hansen `p_SPA_c = 0.00020` (`t_SPA = 4.533`), Romano-Wolf StepM survivors: **`108/192`** at `FWER<=0.05` (`80` at `0.01`); Sharpe-RW: `120/192` at `0.05`.
  - `2x`: Hansen `p_SPA_c = 0.00080` (`t_SPA = 4.237`), Romano-Wolf StepM survivors: **`89/192`** at `FWER<=0.05` (`69` at `0.01`).
- **1h Universe (`K=33`, Opt-02 Mode A v2 + Mode A v1 + Mode B 1h)**: `1x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `28/33`; `2x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `26/33`.
- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = 0.00140`, RW-StepM `<=0.05`: `12/40`; `2x` `p_SPA_c = 0.00460`, RW-StepM `<=0.05`: `3/40`.

## 3. Verified 8-Point Promotion Gate Leaderboard

- **Total Evaluated**: `179` (`PASS`: **12**, `CONDITIONAL`: **31**, `REJECT`: **136**)
- **Live Sibling & 1h Mode B Candidates Independently Verified**: `53` sibling + `8` Mode B 1h

### Strict `PASS` Survivors (All 8 Gates Clean)

| Rank | Model | Source | TF | 1x SR | 2x SR | 3x SR | BE | Calmar | MDD% | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR(N_nom) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.67 | +2.48 | +2.29 | 15.0x | 5.90 | -3.7 | +2.28 | 14/16 | 6/6 | +0.31 | +2.58 | 47.0 | 0.0500 | 0.0016 | 0.962 |
| 2 | `agent08_execution_stress::Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.66 | +2.46 | +2.27 | 14.5x | 4.47 | -3.0 | +2.28 | 14/16 | 6/6 | +0.53 | +2.56 | 22.1 | 0.0500 | 0.0010 | 0.962 |
| 3 | `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.66 | +2.40 | +2.14 | 11.4x | 4.97 | -3.1 | +2.31 | 14/16 | 6/6 | +0.42 | +2.49 | 22.3 | 0.0500 | 0.0010 | 0.961 |
| 4 | `agent08_execution_stress::Opt07_Hier2L_GARCH_LowKurt_Bal_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.62 | +2.45 | +2.27 | 15.8x | 4.55 | -2.9 | +2.25 | 14/16 | 6/6 | +0.21 | +2.51 | 25.8 | 0.0500 | 0.0010 | 0.956 |
| 5 | `agent08_execution_stress::Hier2L_Growth_12p0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.55 | +2.41 | +2.28 | 19.6x | 5.40 | -3.5 | +2.13 | 13/16 | 6/6 | +0.33 | +2.48 | 33.1 | 0.0500 | 0.0018 | 0.945 |
| 6 | `agent08_execution_stress::Hier2L_Balanced_8p5__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.54 | +2.41 | +2.28 | 20.6x | 5.09 | -2.7 | +2.13 | 13/16 | 6/6 | +0.34 | +2.44 | 35.5 | 0.0500 | 0.0018 | 0.944 |
| 7 | `agent08_execution_stress::Opt07_Hier2L_GARCH_LowKurt_ExactZC__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.44 | +2.24 | +2.04 | 13.4x | 4.96 | -2.2 | +2.07 | 14/16 | 6/6 | +0.32 | +2.33 | 35.9 | 0.0500 | 0.0020 | 0.918 |
| 8 | `agent08_execution_stress::Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.45 | +2.25 | +2.04 | 12.9x | 3.50 | -3.4 | +2.03 | 13/16 | 6/6 | +0.75 | +2.27 | 19.5 | 0.0500 | 0.0026 | 0.914 |
| 9 | `V16_WtEns_48S_ValGated_Raw` | `V16_ensemble` | 4h | +2.33 | +2.03 | +1.73 | 8.7x | 4.56 | -1.7 | +2.01 | 12/16 | 6/6 | +0.79 | +2.13 | 44.4 | 0.0000 | 0.0018 | 0.897 |
| 10 | `V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake` | `V16_ensemble` | 4h | +2.33 | +1.97 | +1.62 | 7.6x | 4.86 | -1.5 | +2.01 | 12/16 | 6/6 | +1.20 | +2.13 | 43.0 | 0.0000 | 0.0018 | 0.899 |
| 11 | `agent08_execution_stress::Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_ExactZC__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.30 | +2.08 | +1.85 | 11.4x | 3.05 | -3.5 | +1.87 | 11/16 | 6/6 | +1.39 | +2.20 | 23.9 | 0.0500 | 0.0052 | 0.870 |
| 12 | `V7toV15_Hier2L_PreStagV6_CBG_Growth` | `V15_ensemble` | 4h | +2.13 | +1.84 | +1.55 | 8.4x | 4.56 | -3.2 | +1.72 | 13/16 | 6/6 | +0.27 | +1.96 | 45.3 | 0.0199 | 0.0104 | 0.816 |

### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)

| Rank | Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0_oos` | `agent07_ensemble_risk` | 4h | +2.81 | +2.61 | 4.95 | +2.44 | 12/16 | 6/6 | +0.64 | +2.56 | 28.0 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 2 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.71 | +2.53 | 5.67 | +2.32 | 14/16 | 6/6 | +0.46 | +2.63 | 50.2 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 3 | `agent08_execution_stress::Opt07_Hier2L_UltraLowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.76 | +2.55 | 4.51 | +2.39 | 14/16 | 6/6 | +0.60 | +2.72 | 29.7 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 4 | `agent08_execution_stress::Opt07_Hier2L_LowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.74 | +2.54 | 4.71 | +2.36 | 14/16 | 6/6 | +0.34 | +2.68 | 37.2 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 5 | `agent09_interpretability::V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos` | `agent09_interpretability` | 4h | +2.70 | +2.52 | 5.58 | +2.27 | 14/16 | 6/6 | +0.83 | +2.59 | 31.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 6 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.74 | +2.50 | 4.91 | +2.36 | 13/16 | 6/6 | +0.57 | +2.55 | 19.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 7 | `agent08_execution_stress::V16_Hier2L_Growth_12p0__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.67 | +2.50 | 5.41 | +2.26 | 14/16 | 6/6 | +0.51 | +2.58 | 54.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry,gate8_tail_and_plateau_stability` |
| 8 | `agent08_execution_stress::V16_Hier2L_Balanced_8p5__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.66 | +2.51 | 5.37 | +2.26 | 14/16 | 6/6 | +0.50 | +2.57 | 55.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry,gate8_tail_and_plateau_stability` |
| 9 | `agent07_ensemble_risk::Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.64 | +2.44 | 5.48 | +2.23 | 14/16 | 6/6 | +0.53 | +2.49 | 25.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 10 | `agent07_ensemble_risk::Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.65 | +2.41 | 5.12 | +2.29 | 14/16 | 6/6 | +0.33 | +2.54 | 21.3 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 11 | `agent08_execution_stress::Hier2L_Growth_12p0_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.55 | +2.41 | 5.40 | +2.13 | 13/16 | 6/6 | +0.33 | +2.48 | 33.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 12 | `agent08_execution_stress::Hier2L_Balanced_8p5_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.54 | +2.41 | 5.09 | +2.13 | 13/16 | 6/6 | +0.34 | +2.44 | 35.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 13 | `agent08_execution_stress::PreHS05_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.57 | +2.45 | 4.46 | +2.15 | 13/16 | 6/6 | +0.06 | +2.46 | 48.7 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 14 | `agent08_execution_stress::PreHS05_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.51 | +2.38 | 4.97 | +2.09 | 13/16 | 6/6 | +0.14 | +2.44 | 46.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 15 | `agent08_execution_stress::Opt07_Hier2L_LowKurt_ExactZC__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.51 | +2.29 | 4.78 | +2.14 | 14/16 | 6/6 | +0.47 | +2.49 | 59.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry,gate8_tail_and_plateau_stability` |

### Notable `REJECT` Diagnostics (High-Sharpe Legacy, Sibling, and 1h Mode B)

| Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `agent08_execution_stress::PreZC_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.66 | +2.53 | 4.54 | +2.21 | 13/16 | 5/6 | -0.04 | 0.0500 | 44.4 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.65 | +2.53 | 4.18 | +2.23 | 13/16 | 5/6 | -0.11 | 0.0500 | 46.2 | `gate6_subperiod_consistency` |
| `ModeA_4h_Baseline_1hEval` | `1h_mode_b` | 1h | +2.63 | +2.45 | 5.54 | +2.23 | 14/16 | 6/6 | +0.47 | 0.1267 | 30.5 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` | `V16_ensemble` | 4h | +2.61 | +2.43 | 5.71 | +2.21 | 14/16 | 6/6 | +0.47 | 0.1267 | 32.4 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0` | `V16_ensemble` | 4h | +2.58 | +2.39 | 5.78 | +2.18 | 14/16 | 6/6 | +0.35 | 0.1786 | 32.2 | `gate3_hard_c0` |
| `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.55 | +2.33 | 4.86 | +2.27 | 13/16 | 5/6 | -1.09 | 0.0314 | 93.0 | `gate6_subperiod_consistency` |
| `agent02_mode_a_v2::V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.52 | +2.36 | 6.36 | +2.13 | 13/16 | 5/6 | -0.01 | 0.0500 | 112.1 | `gate6_subperiod_consistency, gate8_tail_and_plateau_stability` |
| `agent08_execution_stress::V16_Fam1__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.42 | +2.28 | 4.55 | +2.07 | 13/16 | 5/6 | -1.72 | 0.0439 | 67.8 | `gate6_subperiod_consistency` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Cons_5p2` | `V16_ensemble` | 4h | +2.40 | +2.25 | 5.83 | +1.99 | 12/16 | 6/6 | +0.04 | 0.0614 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5` | `V16_ensemble` | 4h | +2.40 | +2.25 | 5.98 | +1.99 | 12/16 | 6/6 | +0.04 | 0.1004 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2` | `V16_ensemble` | 4h | +2.40 | +2.25 | 6.15 | +1.99 | 12/16 | 6/6 | +0.03 | 0.1441 | 61.0 | `gate3_hard_c0` |
| `agent08_execution_stress::V16_Fam1_HS_FirmBlend_t035_g075_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.39 | +2.27 | 4.37 | +2.05 | 13/16 | 5/6 | -1.80 | 0.0456 | 64.5 | `gate6_subperiod_consistency` |
| `agent02_mode_a_v2::V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.31 | +2.07 | 4.28 | +1.97 | 14/16 | 6/6 | +0.50 | 0.0276 | 136.9 | `gate8_tail_and_plateau_stability` |
| `agent08_execution_stress::Stag12_Grow_12p2_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.31 | +2.21 | 5.31 | +1.89 | 12/16 | 5/6 | -0.15 | 0.0500 | 64.0 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Stag12_Grow_12p2__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.28 | +2.17 | 5.29 | +1.86 | 12/16 | 5/6 | -0.15 | 0.0500 | 65.3 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Opt07_PreReg40F_AutoHier3_Unscaled_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.24 | +2.12 | 4.12 | +1.79 | 12/16 | 5/6 | -0.25 | 0.0500 | 58.8 | `gate6_subperiod_consistency` |
| `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_ExactZC_oos` | `agent07_ensemble_risk` | 4h | +2.23 | +1.95 | 4.42 | +1.87 | 14/16 | 5/6 | -0.09 | 0.0000 | 32.7 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam4_HS_SlowInertia_t050_g050_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.10 | +2.00 | 3.19 | +1.80 | 11/16 | 5/6 | -1.90 | 0.0456 | 51.2 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_PreReg_40F_Opt08_R2` | `agent08_execution_stress` | 4h | +2.10 | +1.95 | 4.22 | +1.72 | 11/16 | 5/6 | -0.99 | 0.0500 | 49.9 | `gate6_subperiod_consistency` |
| `agent07_ensemble_risk::Opt07_PreReg40F_AutoHier3_Unscaled_C0_oos` | `agent07_ensemble_risk` | 4h | +2.10 | +1.95 | 3.71 | +1.67 | 10/16 | 5/6 | -0.72 | 0.0500 | 46.1 | `gate5_breadth_concentration, gate6_subperiod_consistency` |

## 4. Sibling Scientific Hygiene Audit

- **[INFO] `agent01_1h_lowto` (1h_mode_b_postproc_ceiling_and_plateau)**: Tested 26 1h post-proc configs on H1_Fam1; best=L1Prox_0.015_6h (1x=+0.606, 2x=+0.491, TO=8.4x); plateau>=85%=0.04 (sharp peak!). Still far below promotion bar (requires Mode B v2 retrain).
- **[INFO] `agent03_v17_features` (train_locked_6law_composite_and_trial_accounting)**: Screened 35 odd feature candidates (10 passed <=2023-12-31 train-locked filter). Round 1 locked 6 odd laws + 3 even gates: standalone 6-law composite 1x=+1.72/2x=+1.54/JA26=+4.36 (80/20 V16_Fam1 blend: 1x=+2.57, Calmar=5.91, JA26=-0.29 — still <0 on JA26, recommend exporting .npz & testing 70/30 with V16_WtEns). All hypotheses counted in Opt-10 cumulative N_nominal_total=348 ledger.
- **[INFO] `agent02_mode_a_v2` (mode_a_v2_parameter_plateau_verified)**: Opt-02 Round 1 threshold sweep (4 thresholds): 4/4 win on all 6/6 champions with mean dSR_1x in [+0.137, +0.168] (broad flat plateau = 1.00).
- **[P2_METHOD_RISK] `agent09_interpretability` (soft_dsr_trial_count)**: Opt-09 Round 1 comparison_table reports `dsr_n40` (N=40), understating true cumulative trials (N_nominal_total=348, N_eff_corr=191). Use Opt-10 HAC-DSR(N_nominal=348) as canonical promotion DSR.

## 5. Actionable Gatekeeper Flags for Coordinator & Sibling Agents

- [OVERFIT_RISK] Pure 40-family universe has CSCV PBO = 0.424 (purged 42-bar: 0.497); ensemble diversification cuts 2x PBO to 0.281.
- [POST_SIBLING_CSCV] Including 41 new 4h sibling candidates (K=159), 2x CSCV PBO = 0.1243 (purged 42-bar: 0.1215), med logit = +1.386.
- [VERIFIED_SIBLING_PASS] 9 sibling candidates PASSED ALL 8 GATES with live callable `0.00e+00` causality/odd-symmetry & strict `mn<=0.05` C0: agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos (1x=+2.67/2x=+2.48/Calm=5.90/mn=0.0500), agent08_execution_stress::Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0__Opt08_R3_Uniform (1x=+2.66/2x=+2.46/Calm=4.47/mn=0.0500), agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos (1x=+2.66/2x=+2.40/Calm=4.97/mn=0.0500), agent08_execution_stress::Opt07_Hier2L_GARCH_LowKurt_Bal_C0__Opt08_R3_Uniform (1x=+2.62/2x=+2.45/Calm=4.55/mn=0.0500)
- [SIBLING_REJECT] `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_ExactZC_oos` (agent07_ensemble_risk) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.23, 2x=+1.95, mn=0.0000).
- [SIBLING_REJECT] `agent07_ensemble_risk::Opt07_PreReg40F_AutoHier3_Unscaled_C0_oos` (agent07_ensemble_risk) REJECTED on ['gate5_breadth_concentration', 'gate6_subperiod_consistency'] (1x=+2.10, 2x=+1.95, mn=0.0500).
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
- [SIBLING_REJECT] `agent02_mode_a_v2::V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate8_tail_and_plateau_stability'] (1x=+2.31, 2x=+2.07, mn=0.0276).
- [SIBLING_REJECT] `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.55, 2x=+2.33, mn=0.0314).
- [SIBLING_REJECT] `agent02_mode_a_v2::V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency', 'gate8_tail_and_plateau_stability'] (1x=+2.52, 2x=+2.36, mn=0.0500).

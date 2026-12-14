# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round 3 Summary

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  
> **Gate Version**: `opt10_promotion_gate_v1.4` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  
> **Cumulative Trials Ledger**: `N_nominal_total = 321` (V1–V6: `34`, V7–V16 live 4h: `118`, 1h Mode A: `18`, 1h Mode B: `8`, opt_lab siblings: `143` across `38` reports, `26` `.npz` arrays) | `N_eff_corr_adjusted = 175`

## 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (`S=16`, Exact `C(16,8)=12,870`)

| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_live_118` | `1x` | `0` | 118 | **0.3347** | +1.226 | +2.76 | +1.80 | -0.830 | 0.0229 | `V7toV16_GrandApex_Hier2L_PreSt` (31.1% / 0.00) |
| `all_live_118` | `1x` | `42` | 118 | **0.3765** | +1.324 | +2.83 | +1.86 | -0.919 | 0.0350 | `V7toV16_GrandApex_Hier2L_PreSt` (30.9% / 0.00) |
| `all_live_118` | `2x` | `0` | 118 | **0.2807** | +2.503 | +2.53 | +1.71 | -0.713 | 0.0461 | `V7toV16_GrandApex_Hier2L_PreSt` (44.0% / 0.00) |
| `all_live_118` | `2x` | `42` | 118 | **0.3076** | +2.503 | +2.60 | +1.77 | -0.795 | 0.0596 | `V7toV16_GrandApex_Hier2L_PreSt` (40.6% / 0.00) |
| `all_live_118` | `3x` | `0` | 118 | **0.2257** | +3.127 | +2.32 | +1.63 | -0.673 | 0.0636 | `V7toV16_GrandApex_Hier2L_PreSt` (52.6% / 0.00) |
| `all_live_118` | `3x` | `42` | 118 | **0.2432** | +2.773 | +2.40 | +1.69 | -0.710 | 0.0667 | `V7toV16_GrandApex_Hier2L_PreSt` (46.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `0` | 148 | **0.2436** | +1.072 | +2.89 | +1.95 | -0.853 | 0.0163 | `agent07_ensemble_risk::Opt07_H` (13.9% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `42` | 148 | **0.2458** | +1.296 | +2.99 | +2.09 | -0.837 | 0.0236 | `agent08_execution_stress::PreZ` (16.6% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `0` | 148 | **0.1695** | +1.420 | +2.71 | +1.91 | -0.781 | 0.0254 | `agent08_execution_stress::PreZ` (18.8% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `42` | 148 | **0.1791** | +1.753 | +2.81 | +2.06 | -0.693 | 0.0339 | `agent08_execution_stress::PreZ` (25.0% / 0.00) |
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
| `hourly_1h_universe` | `1x` | `0` | 33 | **0.4085** | +0.357 | +2.83 | +2.37 | -0.904 | 0.0000 | `agent02::ModeAv2__Hier2L_Balan` (35.5% / 0.00) |
| `hourly_1h_universe` | `1x` | `168` | 33 | **0.3630** | +0.671 | +2.86 | +2.44 | -0.891 | 0.0000 | `agent02::ModeAv2__Hier2L_Balan` (29.5% / 0.00) |
| `hourly_1h_universe` | `2x` | `0` | 33 | **0.4015** | +0.671 | +2.62 | +2.20 | -0.894 | 0.0000 | `agent02::ModeAv2__Hier2L_Balan` (40.9% / 0.00) |
| `hourly_1h_universe` | `2x` | `168` | 33 | **0.3188** | +0.806 | +2.66 | +2.28 | -0.888 | 0.0000 | `agent02::ModeAv2__Hier2L_Balan` (33.1% / 0.00) |
| `modern_v13_v16_families_16` | `1x` | `0` | 16 | **0.3692** | +0.606 | +2.58 | +1.66 | -0.956 | 0.0246 | `V16_Fam1_GrandApex_StreamNorm_` (43.7% / 0.05) |
| `modern_v13_v16_families_16` | `1x` | `42` | 16 | **0.3658** | +0.606 | +2.58 | +1.63 | -0.771 | 0.0436 | `V16_Fam1_GrandApex_StreamNorm_` (46.5% / 0.06) |
| `modern_v13_v16_families_16` | `2x` | `0` | 16 | **0.3408** | +0.875 | +2.32 | +1.42 | -0.904 | 0.0518 | `V16_Fam1_GrandApex_StreamNorm_` (47.0% / 0.03) |
| `modern_v13_v16_families_16` | `2x` | `42` | 16 | **0.3346** | +0.875 | +2.32 | +1.39 | -0.700 | 0.0782 | `V16_Fam1_GrandApex_StreamNorm_` (49.9% / 0.04) |

## 2. Multiple-Hypothesis Control: Hansen SPA & Romano-Wolf (2005) StepM (`B=5,000`, `block=42` 4h / 7d)

- **Unified Cross-Timeframe Pool (4h Live + 4h Siblings + 1h Models on UTC 4h Clock, `K=181`)**:
  - `1x`: Hansen `p_SPA_c = 0.00020` (`t_SPA = 4.522`), Romano-Wolf StepM survivors: **`97/181`** at `FWER<=0.05` (`67` at `0.01`); Sharpe-RW: `109/181` at `0.05`.
  - `2x`: Hansen `p_SPA_c = 0.00140` (`t_SPA = 4.115`), Romano-Wolf StepM survivors: **`78/181`** at `FWER<=0.05` (`57` at `0.01`).
- **1h Universe (`K=33`, Opt-02 Mode A v2 + Mode A v1 + Mode B 1h)**: `1x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `28/33`; `2x` `p_SPA_c = 0.00020`, RW-StepM `<=0.05`: `26/33`.
- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = 0.00140`, RW-StepM `<=0.05`: `12/40`; `2x` `p_SPA_c = 0.00460`, RW-StepM `<=0.05`: `3/40`.

## 3. Verified 8-Point Promotion Gate Leaderboard

- **Total Evaluated**: `168` (`PASS`: **3**, `CONDITIONAL`: **20**, `REJECT`: **145**)
- **Live Sibling & 1h Mode B Candidates Independently Verified**: `42` sibling + `8` Mode B 1h

### Strict `PASS` Survivors (All 8 Gates Clean)

| Rank | Model | Source | TF | 1x SR | 2x SR | 3x SR | BE | Calmar | MDD% | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR(N_nom) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `V16_WtEns_48S_ValGated_Raw` | `V16_ensemble` | 4h | +2.33 | +2.03 | +1.73 | 8.7x | 4.56 | -1.7 | +2.01 | 12/16 | 6/6 | +0.79 | +2.13 | 44.4 | 0.0000 | 0.0016 | 0.925 |
| 2 | `V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake` | `V16_ensemble` | 4h | +2.33 | +1.97 | +1.62 | 7.6x | 4.86 | -1.5 | +2.01 | 12/16 | 6/6 | +1.20 | +2.13 | 43.0 | 0.0000 | 0.0016 | 0.926 |
| 3 | `V7toV15_Hier2L_PreStagV6_CBG_Growth` | `V15_ensemble` | 4h | +2.13 | +1.84 | +1.55 | 8.4x | 4.56 | -3.2 | +1.72 | 13/16 | 6/6 | +0.27 | +1.96 | 45.3 | 0.0199 | 0.0104 | 0.858 |

### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)

| Rank | Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.71 | +2.53 | 5.67 | +2.32 | 14/16 | 6/6 | +0.46 | +2.63 | 50.2 | 0.0500 | `gate1_causality,gate2_odd_symmetry,gate8_tail_and_plateau_stability` |
| 2 | `agent02::ModeAv2__Hier2L_Balanced_8p5` | `agent02_mode_a_v2` | 1h | +2.71 | +2.53 | 5.67 | +2.32 | 14/16 | 6/6 | +0.46 | +2.63 | 50.2 | 0.0500 | `gate8_tail_and_plateau_stability,claim_discrepancy` |
| 3 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.67 | +2.48 | 5.90 | +2.28 | 14/16 | 6/6 | +0.31 | +2.58 | 47.0 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 4 | `agent02::ModeAv2__Hier2L_Growth_12p0` | `agent02_mode_a_v2` | 1h | +2.67 | +2.48 | 5.90 | +2.28 | 14/16 | 6/6 | +0.31 | +2.58 | 47.0 | 0.0500 | `claim_discrepancy` |
| 5 | `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.66 | +2.40 | 4.97 | +2.31 | 14/16 | 6/6 | +0.42 | +2.49 | 22.3 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 6 | `agent08_execution_stress::Hier2L_Growth_12p0_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.55 | +2.41 | 5.40 | +2.13 | 13/16 | 6/6 | +0.33 | +2.48 | 33.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 7 | `agent08_execution_stress::Hier2L_Balanced_8p5_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.54 | +2.41 | 5.09 | +2.13 | 13/16 | 6/6 | +0.34 | +2.44 | 35.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 8 | `agent08_execution_stress::PreHS05_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.57 | +2.45 | 4.46 | +2.15 | 13/16 | 6/6 | +0.06 | +2.46 | 48.7 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 9 | `agent08_execution_stress::PreHS05_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.51 | +2.38 | 4.97 | +2.09 | 13/16 | 6/6 | +0.14 | +2.44 | 46.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 10 | `agent07_ensemble_risk::Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.54 | +2.26 | 4.52 | +2.20 | 14/16 | 6/6 | +0.54 | +2.38 | 18.9 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 11 | `agent08::FirmBlend_DR_t035_g075__V16_WtEns` | `agent08_execution_stress` | 4h | +2.46 | +2.28 | 4.57 | +2.12 | 12/16 | 6/6 | +1.49 | +2.31 | 84.3 | 0.0249 | `gate8_tail_and_plateau_stability` |
| 12 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.41 | +2.27 | 4.84 | +2.07 | 13/16 | 6/6 | +0.15 | +2.29 | 53.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry,gate8_tail_and_plateau_stability` |
| 13 | `agent02::ModeAv2__Hier2L_Unscaled` | `agent02_mode_a_v2` | 1h | +2.41 | +2.27 | 4.84 | +2.07 | 13/16 | 6/6 | +0.15 | +2.29 | 53.1 | 0.0500 | `gate8_tail_and_plateau_stability,claim_discrepancy` |
| 14 | `agent08_execution_stress::V16_WtEns_HS_VolNorm4_Opt08_R2` | `agent08_execution_stress` | 4h | +2.48 | +2.27 | 4.30 | +2.04 | 11/16 | 6/6 | +1.55 | +2.24 | 32.1 | 0.0303 | `gate1_causality,gate2_odd_symmetry` |
| 15 | `agent07_ensemble_risk::Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.44 | +2.16 | 3.53 | +2.05 | 13/16 | 6/6 | +0.09 | +2.26 | 14.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |

### Notable `REJECT` Diagnostics (High-Sharpe Legacy, Sibling, and 1h Mode B)

| Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `agent08_execution_stress::PreZC_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.66 | +2.53 | 4.54 | +2.21 | 13/16 | 5/6 | -0.04 | 0.0500 | 44.4 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.65 | +2.53 | 4.18 | +2.23 | 13/16 | 5/6 | -0.11 | 0.0500 | 46.2 | `gate6_subperiod_consistency` |
| `ModeA_4h_Baseline_1hEval` | `1h_mode_b` | 1h | +2.63 | +2.45 | 5.54 | +2.23 | 14/16 | 6/6 | +0.47 | 0.1267 | 30.5 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` | `V16_ensemble` | 4h | +2.61 | +2.43 | 5.71 | +2.21 | 14/16 | 6/6 | +0.47 | 0.1267 | 32.4 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0` | `V16_ensemble` | 4h | +2.58 | +2.39 | 5.78 | +2.18 | 14/16 | 6/6 | +0.35 | 0.1786 | 32.2 | `gate3_hard_c0` |
| `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.55 | +2.33 | 4.86 | +2.27 | 13/16 | 5/6 | -1.09 | 0.0314 | 93.0 | `gate6_subperiod_consistency` |
| `agent02::ModeAv2__V16_Fam1` | `agent02_mode_a_v2` | 1h | +2.55 | +2.33 | 4.86 | +2.27 | 13/16 | 5/6 | -1.09 | 0.0314 | 93.0 | `gate6_subperiod_consistency` |
| `agent02::ModeAv2__V16_WtEns` | `agent02_mode_a_v2` | 1h | +2.54 | +2.25 | 4.95 | +2.25 | 11/16 | 6/6 | +1.47 | 0.0210 | 110.0 | `gate8_tail_and_plateau_stability` |
| `agent08::FirmBlend_DR_t035_g075__Hier2L_Growth_12p0` | `agent08_execution_stress` | 4h | +2.53 | +2.39 | 4.67 | +2.09 | 13/16 | 5/6 | -0.25 | 0.0500 | 50.2 | `gate6_subperiod_consistency` |
| `agent02_mode_a_v2::V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.52 | +2.36 | 6.36 | +2.13 | 13/16 | 5/6 | -0.01 | 0.0500 | 112.1 | `gate6_subperiod_consistency, gate8_tail_and_plateau_stability` |
| `agent02::ModeAv2__Stag12_Grow_12p2` | `agent02_mode_a_v2` | 1h | +2.52 | +2.36 | 6.36 | +2.13 | 13/16 | 5/6 | -0.01 | 0.0500 | 112.1 | `gate6_subperiod_consistency, gate8_tail_and_plateau_stability` |
| `agent08::FirmBlend_DR_t035_g075__Hier2L_Balanced_8p5` | `agent08_execution_stress` | 4h | +2.48 | +2.35 | 4.75 | +2.04 | 13/16 | 5/6 | -0.36 | 0.0500 | 50.3 | `gate6_subperiod_consistency` |
| `agent08::C0_ZeroCenter_Only__Hier2L_Balanced_8p5` | `agent08_execution_stress` | 4h | +2.48 | +2.25 | 4.53 | +2.06 | 14/16 | 5/6 | -0.35 | 0.0000 | 34.4 | `gate6_subperiod_consistency` |
| `agent08::C0_ZeroCenter_Only__Hier2L_Growth_12p0` | `agent08_execution_stress` | 4h | +2.46 | +2.22 | 4.51 | +2.04 | 13/16 | 5/6 | -0.37 | 0.0000 | 34.1 | `gate6_subperiod_consistency` |
| `agent08::FirmBlend_DR_t035_g075__Stag12_Grow_12p2` | `agent08_execution_stress` | 4h | +2.42 | +2.31 | 4.28 | +1.98 | 12/16 | 5/6 | -0.39 | 0.0500 | 84.5 | `gate6_subperiod_consistency` |
| `agent08::FirmBlend_DR_t035_g075__V16_Fam1` | `agent08_execution_stress` | 4h | +2.40 | +2.27 | 4.42 | +2.05 | 13/16 | 5/6 | -1.76 | 0.0438 | 64.5 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam1_HS_FirmBlend_t035_g075_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.39 | +2.27 | 4.37 | +2.05 | 13/16 | 5/6 | -1.80 | 0.0456 | 64.5 | `gate6_subperiod_consistency` |
| `agent08::C0_ZeroCenter_Only__Stag12_Grow_12p2` | `agent08_execution_stress` | 4h | +2.36 | +2.18 | 4.77 | +1.94 | 12/16 | 5/6 | -0.38 | 0.0000 | 63.8 | `gate6_subperiod_consistency` |
| `agent02_mode_a_v2::V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.31 | +2.07 | 4.28 | +1.97 | 14/16 | 6/6 | +0.50 | 0.0276 | 136.9 | `gate8_tail_and_plateau_stability` |
| `agent08_execution_stress::Stag12_Grow_12p2_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.31 | +2.21 | 5.31 | +1.89 | 12/16 | 5/6 | -0.15 | 0.0500 | 64.0 | `gate6_subperiod_consistency` |

## 4. Sibling Scientific Hygiene Audit

- **[INFO] `agent01_1h_lowto` (1h_mode_b_postproc_ceiling_and_plateau)**: Tested 26 1h post-proc configs on H1_Fam1; best=L1Prox_0.015_6h (1x=+0.606, 2x=+0.491, TO=8.4x); plateau>=85%=0.04 (sharp peak!). Still far below promotion bar (requires Mode B v2 retrain).
- **[INFO] `agent03_v17_features` (train_locked_6law_composite_and_trial_accounting)**: Screened 35 odd feature candidates (10 passed <=2023-12-31 train-locked filter). Round 1 locked 6 odd laws + 3 even gates: standalone 6-law composite 1x=+1.72/2x=+1.54/JA26=+4.36 (80/20 V16_Fam1 blend: 1x=+2.57, Calmar=5.91, JA26=-0.29 — still <0 on JA26, recommend exporting .npz & testing 70/30 with V16_WtEns). All hypotheses counted in Opt-10 cumulative N_nominal_total=321 ledger.
- **[INFO] `agent02_mode_a_v2` (mode_a_v2_parameter_plateau_verified)**: Opt-02 Round 1 threshold sweep (4 thresholds): 4/4 win on all 6/6 champions with mean dSR_1x in [+0.137, +0.168] (broad flat plateau = 1.00).
- **[P2_METHOD_RISK] `agent09_interpretability` (soft_dsr_trial_count)**: Opt-09 Round 1 comparison_table reports `dsr_n40` (N=40), understating true cumulative trials (N_nominal_total=321, N_eff_corr=175). Use Opt-10 HAC-DSR(N_nominal=321) as canonical promotion DSR.

## 5. Actionable Gatekeeper Flags for Coordinator & Sibling Agents

- [OVERFIT_RISK] Pure 40-family universe has CSCV PBO = 0.424 (purged 42-bar: 0.497); ensemble diversification cuts 2x PBO to 0.281.
- [POST_SIBLING_CSCV] Including 30 new 4h sibling candidates (K=148), 2x CSCV PBO = 0.1695 (purged 42-bar: 0.1791), med logit = +1.420.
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
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__V16_Fam1` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.40, 2x=+2.27, mn=0.0438).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__PreReg_40F` (agent08_execution_stress) REJECTED on ['gate5_breadth_concentration', 'gate6_subperiod_consistency'] (1x=+2.07, 2x=+1.97, mn=0.0330).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Hier2L_Unscaled` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.09, 2x=+1.99, mn=0.0289).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Hier2L_Balanced_8p5` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.48, 2x=+2.35, mn=0.0500).
- [SIBLING_REJECT] `agent08::C0_ZeroCenter_Only__Hier2L_Balanced_8p5` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.48, 2x=+2.25, mn=0.0000).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Hier2L_Growth_12p0` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.53, 2x=+2.39, mn=0.0500).
- [SIBLING_REJECT] `agent08::C0_ZeroCenter_Only__Hier2L_Growth_12p0` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.46, 2x=+2.22, mn=0.0000).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Stag12_Grow_12p2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.42, 2x=+2.31, mn=0.0500).
- [SIBLING_REJECT] `agent08::C0_ZeroCenter_Only__Stag12_Grow_12p2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.36, 2x=+2.18, mn=0.0000).
- [SIBLING_REJECT] `agent02_mode_a_v2::V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate8_tail_and_plateau_stability'] (1x=+2.31, 2x=+2.07, mn=0.0276).
- [SIBLING_REJECT] `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.55, 2x=+2.33, mn=0.0314).
- [SIBLING_REJECT] `agent02_mode_a_v2::V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency', 'gate8_tail_and_plateau_stability'] (1x=+2.52, 2x=+2.36, mn=0.0500).
- [CLAIM_MISMATCH] `agent02::ModeAv2__Hier2L_Balanced_8p5` (agent02_mode_a_v2) had claim discrepancies: [{'metric': 'sr_2x', 'claimed': 2.4807, 'verified': 2.5261, 'abs_diff': 0.0454, 'tolerance': 0.025}, {'metric': 'sr_3x', 'claimed': 2.2714, 'verified': 2.3449, 'abs_diff': 0.0735, 'tolerance': 0.03}, {'metric': 'calmar', 'claimed': 5.809, 'verified': 5.668, 'abs_diff': 0.141, 'tolerance': 0.1}]
- [CLAIM_MISMATCH] `agent02::ModeAv2__Hier2L_Growth_12p0` (agent02_mode_a_v2) had claim discrepancies: [{'metric': 'sr_1x', 'claimed': 2.6088, 'verified': 2.6703, 'abs_diff': 0.0615, 'tolerance': 0.025}, {'metric': 'sr_2x', 'claimed': 2.3855, 'verified': 2.4793, 'abs_diff': 0.0938, 'tolerance': 0.025}, {'metric': 'sr_3x', 'claimed': 2.1622, 'verified': 2.2882, 'abs_diff': 0.126, 'tolerance': 0.03}, {'metric': 'ex_trx_1x_sr', 'claimed': 2.2267, 'verified': 2.2805, 'abs_diff': 0.0538, 'tolerance': 0.03}]
- [CLAIM_MISMATCH] `agent02::ModeAv2__Stag12_Grow_12p2` (agent02_mode_a_v2) had claim discrepancies: [{'metric': 'sr_1x', 'claimed': 2.5868, 'verified': 2.5176, 'abs_diff': 0.0692, 'tolerance': 0.025}, {'metric': 'sr_2x', 'claimed': 2.4066, 'verified': 2.3552, 'abs_diff': 0.0514, 'tolerance': 0.025}, {'metric': 'sr_3x', 'claimed': 2.2265, 'verified': 2.1927, 'abs_diff': 0.0338, 'tolerance': 0.03}, {'metric': 'ex_trx_1x_sr', 'claimed': 2.1992, 'verified': 2.1332, 'abs_diff': 0.066, 'tolerance': 0.03}]
- [SIBLING_REJECT] `agent02::ModeAv2__Stag12_Grow_12p2` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency', 'gate8_tail_and_plateau_stability'] (1x=+2.52, 2x=+2.36, mn=0.0500).
- [SIBLING_REJECT] `agent02::ModeAv2__V16_WtEns` (agent02_mode_a_v2) REJECTED on ['gate8_tail_and_plateau_stability'] (1x=+2.54, 2x=+2.25, mn=0.0210).
- [CLAIM_MISMATCH] `agent02::ModeAv2__Hier2L_Unscaled` (agent02_mode_a_v2) had claim discrepancies: [{'metric': 'sr_1x', 'claimed': 2.3481, 'verified': 2.4093, 'abs_diff': 0.0612, 'tolerance': 0.025}, {'metric': 'sr_2x', 'claimed': 2.1988, 'verified': 2.2687, 'abs_diff': 0.0699, 'tolerance': 0.025}, {'metric': 'sr_3x', 'claimed': 2.0495, 'verified': 2.128, 'abs_diff': 0.0785, 'tolerance': 0.03}, {'metric': 'ex_trx_1x_sr', 'claimed': 2.0154, 'verified': 2.067, 'abs_diff': 0.0516, 'tolerance': 0.03}]
- [CLAIM_MISMATCH] `agent02::ModeAv2__V16_Fam1` (agent02_mode_a_v2) had claim discrepancies: [{'metric': 'sr_2x', 'claimed': 2.2873, 'verified': 2.3332, 'abs_diff': 0.0459, 'tolerance': 0.025}, {'metric': 'sr_3x', 'claimed': 2.0357, 'verified': 2.1142, 'abs_diff': 0.0785, 'tolerance': 0.03}, {'metric': 'calmar', 'claimed': 5.237, 'verified': 4.863, 'abs_diff': 0.374, 'tolerance': 0.1}, {'metric': 'mdd_pct', 'claimed': -2.09, 'verified': -2.29, 'abs_diff': 0.2, 'tolerance': 0.15}]
- [SIBLING_REJECT] `agent02::ModeAv2__V16_Fam1` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.55, 2x=+2.33, mn=0.0314).

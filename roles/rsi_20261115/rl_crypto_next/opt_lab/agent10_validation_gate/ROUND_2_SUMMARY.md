# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round 2 Summary

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  
> **Gate Version**: `opt10_promotion_gate_v1.3` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  
> **Cumulative Trials Ledger**: `N_nominal_total = 266` (V1–V6: `34`, V7–V16 live 4h: `118`, 1h Mode A: `18`, 1h Mode B: `8`, opt_lab siblings: `88` across `22` reports, `0` `.npz` arrays) | `N_eff_corr_adjusted = 132`

## 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (`S=16`, Exact `C(16,8)=12,870`)

| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_live_118` | `1x` | `0` | 118 | **0.3347** | +1.226 | +2.76 | +1.80 | -0.830 | 0.0229 | `V7toV16_GrandApex_Hier2L_PreSt` (31.1% / 0.00) |
| `all_live_118` | `1x` | `42` | 118 | **0.3765** | +1.324 | +2.83 | +1.86 | -0.919 | 0.0350 | `V7toV16_GrandApex_Hier2L_PreSt` (30.9% / 0.00) |
| `all_live_118` | `2x` | `0` | 118 | **0.2807** | +2.503 | +2.53 | +1.71 | -0.713 | 0.0461 | `V7toV16_GrandApex_Hier2L_PreSt` (44.0% / 0.00) |
| `all_live_118` | `2x` | `42` | 118 | **0.3076** | +2.503 | +2.60 | +1.77 | -0.795 | 0.0596 | `V7toV16_GrandApex_Hier2L_PreSt` (40.6% / 0.00) |
| `all_live_118` | `3x` | `0` | 118 | **0.2257** | +3.127 | +2.32 | +1.63 | -0.673 | 0.0636 | `V7toV16_GrandApex_Hier2L_PreSt` (52.6% / 0.00) |
| `all_live_118` | `3x` | `42` | 118 | **0.2432** | +2.773 | +2.40 | +1.69 | -0.710 | 0.0667 | `V7toV16_GrandApex_Hier2L_PreSt` (46.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `0` | 128 | **0.2927** | +1.151 | +2.82 | +1.83 | -0.847 | 0.0196 | `agent08::FirmBlend_DR_t035_g07` (15.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `42` | 128 | **0.3209** | +1.238 | +2.89 | +1.90 | -0.906 | 0.0290 | `V7toV16_GrandApex_Hier2L_PreSt` (17.3% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `0` | 128 | **0.1923** | +1.582 | +2.62 | +1.78 | -0.816 | 0.0323 | `agent08::FirmBlend_DR_t035_g07` (23.2% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `42` | 128 | **0.2141** | +1.638 | +2.70 | +1.86 | -0.834 | 0.0451 | `agent08::FirmBlend_DR_t035_g07` (22.4% / 0.00) |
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
| `modern_v13_v16_families_16` | `1x` | `0` | 16 | **0.3692** | +0.606 | +2.58 | +1.66 | -0.956 | 0.0246 | `V16_Fam1_GrandApex_StreamNorm_` (43.7% / 0.05) |
| `modern_v13_v16_families_16` | `1x` | `42` | 16 | **0.3658** | +0.606 | +2.58 | +1.63 | -0.771 | 0.0436 | `V16_Fam1_GrandApex_StreamNorm_` (46.5% / 0.06) |
| `modern_v13_v16_families_16` | `2x` | `0` | 16 | **0.3408** | +0.875 | +2.32 | +1.42 | -0.904 | 0.0518 | `V16_Fam1_GrandApex_StreamNorm_` (47.0% / 0.03) |
| `modern_v13_v16_families_16` | `2x` | `42` | 16 | **0.3346** | +0.875 | +2.32 | +1.39 | -0.700 | 0.0782 | `V16_Fam1_GrandApex_StreamNorm_` (49.9% / 0.04) |

## 2. Multiple-Hypothesis Control: Hansen SPA & Romano-Wolf (2005) StepM (`B=5,000`, `block=42`)

- **All Live + 4h Sibling Candidates (`K=128`)**:
  - `1x`: Hansen `p_SPA_c = 0.00060` (`t_SPA = 4.348`), Romano-Wolf StepM survivors: **`55/128`** at `FWER<=0.05` (`30` at `0.01`); Sharpe-RW: `70/128` at `0.05`.
  - `2x`: Hansen `p_SPA_c = 0.00160` (`t_SPA = 4.018`), Romano-Wolf StepM survivors: **`33/128`** at `FWER<=0.05` (`23` at `0.01`).
- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = 0.00140`, RW-StepM `<=0.05`: `12/40`; `2x` `p_SPA_c = 0.00460`, RW-StepM `<=0.05`: `3/40`.

## 3. Verified 8-Point Promotion Gate Leaderboard

- **Total Evaluated**: `142` (`PASS`: **6**, `CONDITIONAL`: **5**, `REJECT`: **131**)
- **Live Sibling & 1h Mode B Candidates Independently Verified**: `16` sibling + `8` Mode B 1h

### Strict `PASS` Survivors (All 8 Gates Clean)

| Rank | Model | Source | TF | 1x SR | 2x SR | 3x SR | BE | Calmar | MDD% | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR(N_nom) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `agent02::ModeAv2__Hier2L_Balanced_8p5` | `agent02_mode_a_v2` | 1h | +2.69 | +2.48 | +2.27 | 13.9x | 5.81 | -2.6 | +2.30 | 14/16 | 6/6 | +0.67 | +2.61 | 34.2 | 0.0500 | — | 0.985 |
| 2 | `agent02::ModeAv2__Hier2L_Growth_12p0` | `agent02_mode_a_v2` | 1h | +2.61 | +2.39 | +2.16 | 12.7x | 5.82 | -3.6 | +2.23 | 14/16 | 6/6 | +0.61 | +2.53 | 32.6 | 0.0500 | — | 0.980 |
| 3 | `agent02::ModeAv2__Hier2L_Unscaled` | `agent02_mode_a_v2` | 1h | +2.35 | +2.20 | +2.05 | 16.7x | 4.83 | -1.5 | +2.02 | 13/16 | 6/6 | +0.15 | +2.22 | 49.2 | 0.0500 | — | 0.951 |
| 4 | `V16_WtEns_48S_ValGated_Raw` | `V16_ensemble` | 4h | +2.33 | +2.03 | +1.73 | 8.7x | 4.56 | -1.7 | +2.01 | 12/16 | 6/6 | +0.79 | +2.13 | 44.4 | 0.0000 | 0.0016 | 0.953 |
| 5 | `V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake` | `V16_ensemble` | 4h | +2.33 | +1.97 | +1.62 | 7.6x | 4.86 | -1.5 | +2.01 | 12/16 | 6/6 | +1.20 | +2.13 | 43.0 | 0.0000 | 0.0014 | 0.954 |
| 6 | `V7toV15_Hier2L_PreStagV6_CBG_Growth` | `V15_ensemble` | 4h | +2.13 | +1.84 | +1.55 | 8.4x | 4.56 | -3.2 | +1.72 | 13/16 | 6/6 | +0.27 | +1.96 | 45.3 | 0.0199 | 0.0096 | 0.904 |

### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)

| Rank | Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `agent02::ModeAv2__Stag12_Grow_12p2` | `agent02_mode_a_v2` | 1h | +2.59 | +2.41 | 6.41 | +2.20 | 13/16 | 6/6 | +0.13 | +2.45 | 98.9 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 2 | `agent08::FirmBlend_DR_t035_g075__V16_WtEns` | `agent08_execution_stress` | 4h | +2.46 | +2.28 | 4.57 | +2.12 | 12/16 | 6/6 | +1.49 | +2.31 | 84.3 | 0.0249 | `gate8_tail_and_plateau_stability` |
| 3 | `V15_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake` | `V15_ensemble` | 4h | +2.19 | +1.86 | 4.62 | +1.85 | 13/16 | 6/6 | +0.15 | +2.04 | 70.6 | 0.0000 | `gate8_tail_and_plateau_stability` |
| 4 | `V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h` | `V15_family` | 4h | +2.22 | +1.94 | 3.61 | +1.86 | 12/16 | 6/6 | +0.43 | +2.04 | 76.1 | 0.0000 | `gate8_tail_and_plateau_stability` |
| 5 | `V15_WtEns_48S_ValGated_Raw` | `V15_ensemble` | 4h | +2.05 | +1.81 | 4.25 | +1.76 | 11/16 | 6/6 | +0.27 | +1.89 | 84.0 | 0.0000 | `gate8_tail_and_plateau_stability` |

### Notable `REJECT` Diagnostics (High-Sharpe Legacy, Sibling, and 1h Mode B)

| Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ModeA_4h_Baseline_1hEval` | `1h_mode_b` | 1h | +2.63 | +2.45 | 5.54 | +2.23 | 14/16 | 6/6 | +0.47 | 0.1267 | 30.5 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` | `V16_ensemble` | 4h | +2.61 | +2.43 | 5.71 | +2.21 | 14/16 | 6/6 | +0.47 | 0.1267 | 32.4 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0` | `V16_ensemble` | 4h | +2.58 | +2.39 | 5.78 | +2.18 | 14/16 | 6/6 | +0.35 | 0.1786 | 32.2 | `gate3_hard_c0` |
| `agent02::ModeAv2__V16_Fam1` | `agent02_mode_a_v2` | 1h | +2.54 | +2.29 | 5.24 | +2.25 | 13/16 | 5/6 | -1.32 | 0.0289 | 72.2 | `gate6_subperiod_consistency` |
| `agent08::FirmBlend_DR_t035_g075__Hier2L_Growth_12p0` | `agent08_execution_stress` | 4h | +2.53 | +2.40 | 4.69 | +2.09 | 13/16 | 5/6 | -0.25 | 0.0500 | 50.2 | `gate6_subperiod_consistency` |
| `agent02::ModeAv2__V16_WtEns` | `agent02_mode_a_v2` | 1h | +2.50 | +2.17 | 5.55 | +2.20 | 11/16 | 6/6 | +1.46 | 0.0144 | 105.5 | `gate8_tail_and_plateau_stability` |
| `agent08::FirmBlend_DR_t035_g075__Hier2L_Balanced_8p5` | `agent08_execution_stress` | 4h | +2.48 | +2.35 | 4.75 | +2.04 | 13/16 | 5/6 | -0.36 | 0.0500 | 50.3 | `gate6_subperiod_consistency` |
| `agent08::C0_ZeroCenter_Only__Hier2L_Balanced_8p5` | `agent08_execution_stress` | 4h | +2.48 | +2.25 | 4.53 | +2.06 | 14/16 | 5/6 | -0.35 | 0.0000 | 34.4 | `gate6_subperiod_consistency` |
| `agent08::C0_ZeroCenter_Only__Hier2L_Growth_12p0` | `agent08_execution_stress` | 4h | +2.46 | +2.22 | 4.51 | +2.04 | 13/16 | 5/6 | -0.37 | 0.0000 | 34.1 | `gate6_subperiod_consistency` |
| `agent08::FirmBlend_DR_t035_g075__Stag12_Grow_12p2` | `agent08_execution_stress` | 4h | +2.42 | +2.32 | 4.29 | +1.99 | 12/16 | 5/6 | -0.39 | 0.0500 | 84.4 | `gate6_subperiod_consistency` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Cons_5p2` | `V16_ensemble` | 4h | +2.40 | +2.25 | 5.83 | +1.99 | 12/16 | 6/6 | +0.04 | 0.0614 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5` | `V16_ensemble` | 4h | +2.40 | +2.25 | 5.98 | +1.99 | 12/16 | 6/6 | +0.04 | 0.1004 | 60.9 | `gate3_hard_c0` |
| `agent08::FirmBlend_DR_t035_g075__V16_Fam1` | `agent08_execution_stress` | 4h | +2.40 | +2.27 | 4.42 | +2.05 | 13/16 | 5/6 | -1.76 | 0.0438 | 64.5 | `gate6_subperiod_consistency` |
| `agent08::C0_ZeroCenter_Only__Stag12_Grow_12p2` | `agent08_execution_stress` | 4h | +2.36 | +2.18 | 4.77 | +1.94 | 12/16 | 5/6 | -0.38 | 0.0000 | 63.8 | `gate6_subperiod_consistency` |
| `agent08::FirmBlend_DR_t035_g075__Hier2L_Unscaled` | `agent08_execution_stress` | 4h | +2.09 | +1.99 | 3.29 | +1.69 | 13/16 | 5/6 | -1.10 | 0.0289 | 41.8 | `gate6_subperiod_consistency` |
| `agent08::FirmBlend_DR_t035_g075__PreReg_40F` | `agent08_execution_stress` | 4h | +2.07 | +1.97 | 3.55 | +1.67 | 10/16 | 5/6 | -1.48 | 0.0330 | 60.8 | `gate5_breadth_concentration, gate6_subperiod_consistency` |
| `MTF_4hModeA_1hModeB_Eq50_50` | `1h_mode_b` | 1h | +1.62 | +1.00 | 2.26 | +1.31 | 12/16 | 5/6 | -1.06 | 0.0000 | 25.8 | `gate4_statistical_significance, gate5_breadth_concentration, gate6_subperiod_consistency, gate8_tail_and_plateau_stability` |
| `MTF_4hModeA_1hModeB_CausalInvCorrDD` | `1h_mode_b` | 1h | +1.58 | +0.97 | 2.17 | +1.29 | 12/16 | 5/6 | -0.85 | 0.0000 | 22.9 | `gate4_statistical_significance, gate5_breadth_concentration, gate6_subperiod_consistency, gate8_tail_and_plateau_stability` |
| `H1_Fam3_PurePriceTaker_Slow12h` | `1h_mode_b` | 1h | -0.28 | -1.17 | -0.12 | -0.22 | 8/16 | 3/6 | +1.12 | 0.0000 | 12.8 | `gate4_statistical_significance, gate5_breadth_concentration, gate6_subperiod_consistency, gate7_latency_survival, gate8_tail_and_plateau_stability` |
| `H1_Fam1_StreamNorm_Micro6h_LowTO` | `1h_mode_b` | 1h | -0.46 | -1.40 | -0.24 | -0.46 | 9/16 | 1/6 | -4.04 | 0.0000 | 13.0 | `gate4_statistical_significance, gate5_breadth_concentration, gate6_subperiod_consistency, gate7_latency_survival, gate8_tail_and_plateau_stability` |

## 4. Sibling Scientific Hygiene Audit

- **[INFO] `agent01_1h_lowto` (1h_mode_b_postproc_ceiling_and_plateau)**: Tested 26 1h post-proc configs on H1_Fam1; best=L1Prox_0.015_6h (1x=+0.606, 2x=+0.491, TO=8.4x); plateau>=85%=0.04 (sharp peak!). Still far below promotion bar (requires Mode B v2 retrain).
- **[INFO] `agent03_v17_features` (train_locked_feature_screen_accounting)**: Screened 35 odd feature candidates (10 passed <=2023-12-31 train-locked filter). All 35 hypotheses added to Opt-10 cumulative N_nominal_total=266 ledger.
- **[P2_METHOD_RISK] `agent09_interpretability` (soft_dsr_trial_count)**: Opt-09 Round 1 comparison_table reports `dsr_n40` (N=40), understating true cumulative trials (N_nominal_total=266, N_eff_corr=132). Use Opt-10 HAC-DSR(N_nominal=266) as canonical promotion DSR.

## 5. Actionable Gatekeeper Flags for Coordinator & Sibling Agents

- [OVERFIT_RISK] Pure 40-family universe has CSCV PBO = 0.424 (purged 42-bar: 0.497); ensemble diversification cuts 2x PBO to 0.281.
- [POST_SIBLING_CSCV] Including 10 new 4h sibling candidates (K=128), 2x CSCV PBO = 0.1923 (purged 42-bar: 0.2141), med logit = +1.582.
- [VERIFIED_SIBLING_PASS] 3 sibling candidates PASSED ALL 8 GATES with live callable `0.00e+00` causality/odd-symmetry & strict `mn<=0.05` C0: agent02::ModeAv2__Hier2L_Balanced_8p5 (1x=+2.69/2x=+2.48/Calm=5.81/mn=0.0500), agent02::ModeAv2__Hier2L_Growth_12p0 (1x=+2.61/2x=+2.39/Calm=5.82/mn=0.0500), agent02::ModeAv2__Hier2L_Unscaled (1x=+2.35/2x=+2.20/Calm=4.83/mn=0.0500)
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__V16_Fam1` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.40, 2x=+2.27, mn=0.0438).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__PreReg_40F` (agent08_execution_stress) REJECTED on ['gate5_breadth_concentration', 'gate6_subperiod_consistency'] (1x=+2.07, 2x=+1.97, mn=0.0330).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Hier2L_Unscaled` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.09, 2x=+1.99, mn=0.0289).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Hier2L_Balanced_8p5` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.48, 2x=+2.35, mn=0.0500).
- [SIBLING_REJECT] `agent08::C0_ZeroCenter_Only__Hier2L_Balanced_8p5` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.48, 2x=+2.25, mn=0.0000).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Hier2L_Growth_12p0` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.53, 2x=+2.40, mn=0.0500).
- [SIBLING_REJECT] `agent08::C0_ZeroCenter_Only__Hier2L_Growth_12p0` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.46, 2x=+2.22, mn=0.0000).
- [SIBLING_REJECT] `agent08::FirmBlend_DR_t035_g075__Stag12_Grow_12p2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.42, 2x=+2.32, mn=0.0500).
- [SIBLING_REJECT] `agent08::C0_ZeroCenter_Only__Stag12_Grow_12p2` (agent08_execution_stress) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.36, 2x=+2.18, mn=0.0000).
- [SIBLING_REJECT] `agent02::ModeAv2__V16_WtEns` (agent02_mode_a_v2) REJECTED on ['gate8_tail_and_plateau_stability'] (1x=+2.50, 2x=+2.17, mn=0.0144).
- [SIBLING_REJECT] `agent02::ModeAv2__V16_Fam1` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.54, 2x=+2.29, mn=0.0289).

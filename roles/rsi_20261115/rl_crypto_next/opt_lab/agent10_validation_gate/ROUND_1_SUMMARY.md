# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round 1 Summary

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  
> **Gate Version**: `opt10_promotion_gate_v1.0` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  
> **Cumulative Trials Ledger**: `N_nominal_total = 158` (V1–V6: `34`, V7–V16 live: `118`, 1h: `1`, opt_lab siblings: `5` across `5` reports, `0` candidate `.npz` arrays) | `N_eff_corr_adjusted = 76`

## 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (`S=16`, Exact `C(16,8)=12,870`)

| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_live_118` | `1x` | `0` | 118 | **0.3347** | +1.226 | +2.76 | +1.80 | -0.830 | 0.0229 | `V7toV16_GrandApex_Hier2L_Pre` (31.1% / 0.00) |
| `all_live_118` | `1x` | `42` | 118 | **0.3765** | +1.324 | +2.83 | +1.86 | -0.919 | 0.0350 | `V7toV16_GrandApex_Hier2L_Pre` (30.9% / 0.00) |
| `all_live_118` | `2x` | `0` | 118 | **0.2807** | +2.503 | +2.53 | +1.71 | -0.713 | 0.0461 | `V7toV16_GrandApex_Hier2L_Pre` (44.0% / 0.00) |
| `all_live_118` | `2x` | `42` | 118 | **0.3076** | +2.503 | +2.60 | +1.77 | -0.795 | 0.0596 | `V7toV16_GrandApex_Hier2L_Pre` (40.6% / 0.00) |
| `all_live_118` | `3x` | `0` | 118 | **0.2257** | +3.127 | +2.32 | +1.63 | -0.673 | 0.0636 | `V7toV16_GrandApex_Hier2L_Pre` (52.6% / 0.00) |
| `all_live_118` | `3x` | `42` | 118 | **0.2432** | +2.773 | +2.40 | +1.69 | -0.710 | 0.0667 | `V7toV16_GrandApex_Hier2L_Pre` (46.5% / 0.00) |
| `ensembles_78` | `1x` | `0` | 78 | **0.1451** | +2.695 | +2.67 | +2.22 | -0.818 | 0.0068 | `V7toV16_GrandApex_Hier2L_Pre` (51.4% / 0.00) |
| `ensembles_78` | `1x` | `42` | 78 | **0.2047** | +2.499 | +2.75 | +2.24 | -0.787 | 0.0043 | `V7toV16_GrandApex_Hier2L_Pre` (45.0% / 0.00) |
| `ensembles_78` | `2x` | `0` | 78 | **0.1367** | +3.232 | +2.46 | +2.09 | -0.809 | 0.0109 | `V7toV16_GrandApex_Hier2L_Pre` (62.3% / 0.00) |
| `ensembles_78` | `2x` | `42` | 78 | **0.1622** | +2.931 | +2.55 | +2.13 | -0.758 | 0.0082 | `V7toV16_GrandApex_Hier2L_Pre` (53.6% / 0.00) |
| `families_40` | `1x` | `0` | 40 | **0.4242** | +0.550 | +2.65 | +1.45 | -0.901 | 0.0288 | `V16_Fam1_GrandApex_StreamNor` (36.6% / 0.01) |
| `families_40` | `1x` | `42` | 40 | **0.4967** | +0.049 | +2.69 | +1.39 | -0.811 | 0.0476 | `V16_Fam1_GrandApex_StreamNor` (34.6% / 0.05) |
| `families_40` | `2x` | `0` | 40 | **0.4355** | +0.657 | +2.37 | +1.19 | -0.840 | 0.0723 | `V16_Fam1_GrandApex_StreamNor` (39.2% / 0.00) |
| `families_40` | `2x` | `42` | 40 | **0.4873** | +0.049 | +2.42 | +1.13 | -0.775 | 0.0945 | `V16_Fam1_GrandApex_StreamNor` (36.2% / 0.04) |
| `families_40` | `3x` | `0` | 40 | **0.4257** | +0.657 | +2.11 | +0.93 | -0.748 | 0.1350 | `V16_Fam1_GrandApex_StreamNor` (40.6% / 0.00) |
| `families_40` | `3x` | `42` | 40 | **0.4365** | +0.245 | +2.17 | +0.90 | -0.704 | 0.1442 | `V16_Fam1_GrandApex_StreamNor` (36.3% / 0.02) |
| `modern_v13_v16_families_16` | `1x` | `0` | 16 | **0.3692** | +0.606 | +2.58 | +1.66 | -0.956 | 0.0246 | `V16_Fam1_GrandApex_StreamNor` (43.7% / 0.05) |
| `modern_v13_v16_families_16` | `1x` | `42` | 16 | **0.3658** | +0.606 | +2.58 | +1.63 | -0.771 | 0.0436 | `V16_Fam1_GrandApex_StreamNor` (46.5% / 0.06) |
| `modern_v13_v16_families_16` | `2x` | `0` | 16 | **0.3408** | +0.875 | +2.32 | +1.42 | -0.904 | 0.0518 | `V16_Fam1_GrandApex_StreamNor` (47.0% / 0.03) |
| `modern_v13_v16_families_16` | `2x` | `42` | 16 | **0.3346** | +0.875 | +2.32 | +1.39 | -0.700 | 0.0782 | `V16_Fam1_GrandApex_StreamNor` (49.9% / 0.04) |

## 2. Multiple-Hypothesis Control: Hansen SPA & Romano-Wolf (2005) StepM (`B=5,000`, `block=42`)

- **All Live + Candidates (`K=118`)**:
  - `1x`: Hansen `p_SPA_c = 0.00060` (`t_SPA = 4.238`), Romano-Wolf StepM survivors: **`45/118`** at `FWER<=0.05` (`20` at `0.01`); Sharpe-RW: `60/118` at `0.05`.
  - `2x`: Hansen `p_SPA_c = 0.00200` (`t_SPA = 3.951`), Romano-Wolf StepM survivors: **`23/118`** at `FWER<=0.05` (`15` at `0.01`).
- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = 0.00140`, RW-StepM `<=0.05`: `12/40`; `2x` `p_SPA_c = 0.00460`, RW-StepM `<=0.05`: `3/40`.

## 3. Verified 8-Point Promotion Gate Leaderboard

- **Total Evaluated**: `118` (`PASS`: **3**, `CONDITIONAL`: **3**, `REJECT`: **112**)
- **Sibling `opt_lab` `.npz` Candidates Verified**: `0`

### Strict `PASS` Survivors (All 8 Gates Clean)

| Rank | Model | Source | TF | 1x SR | 2x SR | 3x SR | BE | Calmar | MDD% | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR(N_nom) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `V16_WtEns_48S_ValGated_Raw` | `V16_ensemble` | 4h | +2.33 | +2.03 | +1.73 | 8.7x | 4.56 | -1.7 | +2.01 | 12/16 | 6/6 | +0.79 | +2.13 | 44.4 | 0.0000 | 0.0016 | 0.976 |
| 2 | `V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake` | `V16_ensemble` | 4h | +2.33 | +1.97 | +1.62 | 7.6x | 4.86 | -1.5 | +2.01 | 12/16 | 6/6 | +1.20 | +2.13 | 43.0 | 0.0000 | 0.0014 | 0.977 |
| 3 | `V7toV15_Hier2L_PreStagV6_CBG_Growth` | `V15_ensemble` | 4h | +2.13 | +1.84 | +1.55 | 8.4x | 4.56 | -3.2 | +1.72 | 13/16 | 6/6 | +0.27 | +1.96 | 45.3 | 0.0199 | 0.0096 | 0.946 |

### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)

| Rank | Model | Source | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `V15_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake` | `V15_ensemble` | +2.19 | +1.86 | 4.62 | +1.85 | 13/16 | 6/6 | +0.15 | +2.04 | 70.6 | 0.0000 | `gate8_tail_and_plateau_stability` |
| 2 | `V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h` | `V15_family` | +2.22 | +1.94 | 3.61 | +1.86 | 12/16 | 6/6 | +0.43 | +2.04 | 76.1 | 0.0000 | `gate8_tail_and_plateau_stability` |
| 3 | `V15_WtEns_48S_ValGated_Raw` | `V15_ensemble` | +2.05 | +1.81 | 4.25 | +1.76 | 11/16 | 6/6 | +0.27 | +1.89 | 84.0 | 0.0000 | `gate8_tail_and_plateau_stability` |

### High-Sharpe `REJECT` Diagnostics (Why Headline Champions Failed Strict 8-Point Gate)

| Model | Source | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` | `V16_ensemble` | +2.61 | +2.43 | 5.71 | +2.21 | 14/16 | 6/6 | +0.47 | 0.1267 | 32.4 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0` | `V16_ensemble` | +2.58 | +2.39 | 5.78 | +2.18 | 14/16 | 6/6 | +0.35 | 0.1786 | 32.2 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Cons_5p2` | `V16_ensemble` | +2.40 | +2.25 | 5.83 | +1.99 | 12/16 | 6/6 | +0.04 | 0.0614 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5` | `V16_ensemble` | +2.40 | +2.25 | 5.98 | +1.99 | 12/16 | 6/6 | +0.04 | 0.1004 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2` | `V16_ensemble` | +2.40 | +2.25 | 6.15 | +1.99 | 12/16 | 6/6 | +0.03 | 0.1441 | 61.0 | `gate3_hard_c0` |
| `V7toV15_Hier2L_PreStagV6_Balanced_8p5` | `V15_ensemble` | +2.39 | +2.21 | 5.10 | +1.96 | 14/16 | 6/6 | +0.94 | 0.1453 | 38.5 | `gate3_hard_c0` |
| `V7toV15_Hier2L_PreStagV6_Growth_12p0` | `V15_ensemble` | +2.36 | +2.17 | 5.06 | +1.94 | 14/16 | 6/6 | +0.96 | 0.2034 | 34.1 | `gate3_hard_c0` |
| `V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h` | `V16_family` | +2.34 | +2.10 | 4.57 | +2.05 | 12/16 | 5/6 | -1.45 | 0.0000 | 44.7 | `gate6_subperiod_consistency` |
| `V7toV15_Stag12_DVolCorr_Balanced_8p5` | `V15_ensemble` | +2.29 | +2.14 | 5.45 | +1.88 | 13/16 | 5/6 | -0.46 | 0.0994 | 56.4 | `gate3_hard_c0, gate6_subperiod_consistency` |
| `V7toV15_Stag12_DVolCorr_Growth_12p2` | `V15_ensemble` | +2.28 | +2.13 | 5.59 | +1.88 | 13/16 | 5/6 | -0.47 | 0.1426 | 56.4 | `gate3_hard_c0, gate6_subperiod_consistency` |
| `V13toV16_PureNext_OrthoPhysics_Apex` | `V16_ensemble` | +2.21 | +1.90 | 4.11 | +1.83 | 11/16 | 6/6 | +2.08 | 0.0863 | 43.8 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD` | `V16_ensemble` | +2.16 | +2.05 | 4.30 | +1.81 | 13/16 | 6/6 | +0.02 | 0.0862 | 34.5 | `gate3_hard_c0` |
| `V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h` | `V16_family` | +2.06 | +1.81 | 4.02 | +1.84 | 11/16 | 5/6 | -1.04 | 0.0000 | 32.6 | `gate6_subperiod_consistency` |
| `V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD` | `V16_ensemble` | +2.00 | +1.85 | 3.86 | +1.65 | 10/16 | 5/6 | -1.45 | 0.1338 | 36.9 | `gate3_hard_c0, gate5_breadth_concentration, gate6_subperiod_consistency, gate8_tail_and_plateau_stability` |
| `V7toV15_Hier2L_Unscaled_UltraLowMDD` | `V15_ensemble` | +1.99 | +1.87 | 3.98 | +1.60 | 12/16 | 6/6 | +0.51 | 0.0954 | 28.9 | `gate3_hard_c0, gate8_tail_and_plateau_stability` |

## 4. Actionable Gatekeeper Flags for Coordinator & Sibling Agents

- [OVERFIT_RISK] Pure 40-family universe has CSCV PBO = 0.424 (purged 42-bar: 0.497) with degradation slope -0.901: selecting a single peak family carries >40% chance of below-median OOS rank; ensemble diversification cuts 2x PBO to 0.281.
- [CHARTER_C0_GAP] 9 high-Sharpe cross-gen ensembles (incl. V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5, V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0, V7toV16_GrandApex_Stag12_DVolCorr_Cons_5p2, V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5) pass Gates 1,2,4,5,6,7,8 cleanly EXCEPT Gate 3 strict `max_abs_net <= 0.05` (actual 0.061..0.203 from legacy rel_net_cap/max_net=0.50). Opt-07 / Opt-08 MUST enforce strict post-brake zero-centering `max_abs_net <= 0.05`!
- [SQUEEZE_GATE6_FAIL] 5 >=2.0 SR models (incl. V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h, V7toV15_Stag12_DVolCorr_Balanced_8p5, V7toV15_Stag12_DVolCorr_Growth_12p2, V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h) failed Gate 6 due to negative `26JulAug` squeeze SR (`< 0` with `5/6` positive subperiods).

# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round 5 Summary

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  
> **Gate Version**: `opt10_promotion_gate_v1.6` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  
> **Cumulative Trials Ledger**: `N_nominal_total = 427` (V1–V6: `34`, V7–V16 live 4h: `118`, 1h Mode A: `18`, 1h Mode B: `8`, opt_lab siblings: `249` across `74` reports, `68` `.npz` arrays) | `N_eff_corr_adjusted = 233`

## 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (`S=16`, Exact `C(16,8)=12,870`)

| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `all_live_118` | `1x` | `0` | 118 | **0.3347** | +1.226 | +2.76 | +1.80 | -0.830 | 0.0229 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (31.1% / 0.00) |
| `all_live_118` | `1x` | `42` | 118 | **0.3765** | +1.324 | +2.83 | +1.86 | -0.919 | 0.0350 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (30.9% / 0.00) |
| `all_live_118` | `2x` | `0` | 118 | **0.2807** | +2.503 | +2.53 | +1.71 | -0.713 | 0.0461 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (44.0% / 0.00) |
| `all_live_118` | `2x` | `42` | 118 | **0.3076** | +2.503 | +2.60 | +1.77 | -0.795 | 0.0596 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (40.6% / 0.00) |
| `all_live_118` | `3x` | `0` | 118 | **0.2257** | +3.127 | +2.32 | +1.63 | -0.673 | 0.0636 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (52.6% / 0.00) |
| `all_live_118` | `3x` | `42` | 118 | **0.2432** | +2.773 | +2.40 | +1.69 | -0.710 | 0.0667 | `V7toV16_GrandApex_Hier2L_PreStagV6_B` (46.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `0` | 165 | **0.1817** | +1.115 | +2.96 | +2.12 | -0.798 | 0.0141 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (22.1% / 0.00) |
| `all_live_plus_opt_lab_4h` | `1x` | `42` | 165 | **0.1697** | +1.284 | +3.06 | +2.27 | -0.780 | 0.0197 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (20.7% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `0` | 165 | **0.1269** | +1.147 | +2.77 | +2.00 | -0.807 | 0.0227 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (17.5% / 0.00) |
| `all_live_plus_opt_lab_4h` | `2x` | `42` | 165 | **0.1234** | +1.394 | +2.88 | +2.15 | -0.750 | 0.0277 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (16.9% / 0.00) |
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
| `hourly_1h_universe` | `1x` | `0` | 42 | **0.2786** | +0.523 | +3.00 | +2.56 | -0.878 | 0.0000 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (34.4% / 0.01) |
| `hourly_1h_universe` | `1x` | `168` | 42 | **0.3327** | +0.425 | +3.09 | +2.64 | -0.805 | 0.0000 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (35.9% / 0.00) |
| `hourly_1h_universe` | `2x` | `0` | 42 | **0.3100** | +0.329 | +2.79 | +2.33 | -0.905 | 0.0000 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (27.2% / 0.02) |
| `hourly_1h_universe` | `2x` | `168` | 42 | **0.3615** | +0.234 | +2.87 | +2.40 | -0.815 | 0.0000 | `Opt07_R2_PreReg40F_EqSeed_StrongDD_L` (28.6% / 0.01) |
| `modern_v13_v16_families_16` | `1x` | `0` | 16 | **0.3692** | +0.606 | +2.58 | +1.66 | -0.956 | 0.0246 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (43.7% / 0.05) |
| `modern_v13_v16_families_16` | `1x` | `42` | 16 | **0.3658** | +0.606 | +2.58 | +1.63 | -0.771 | 0.0436 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (46.5% / 0.06) |
| `modern_v13_v16_families_16` | `2x` | `0` | 16 | **0.3408** | +0.875 | +2.32 | +1.42 | -0.904 | 0.0518 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (47.0% / 0.03) |
| `modern_v13_v16_families_16` | `2x` | `42` | 16 | **0.3346** | +0.875 | +2.32 | +1.39 | -0.700 | 0.0782 | `V16_Fam1_GrandApex_StreamNorm_W4Laws` (49.9% / 0.04) |

## 2. Multiple-Hypothesis Control: Hansen SPA & Romano-Wolf (2005) StepM (`B=5,000`, `block=42` 4h / 7d)

- **Unified Cross-Timeframe Pool (4h Live + 4h Siblings + 1h Models on UTC 4h Clock, `K=207`)**:
  - `1x`: Hansen `p_SPA_c = 0.00020` (`t_SPA = 4.533`), Romano-Wolf StepM survivors: **`123/207`** at `FWER<=0.05` (`95` at `0.01`); Sharpe-RW: `135/207` at `0.05`.
  - `2x`: Hansen `p_SPA_c = 0.00080` (`t_SPA = 4.237`), Romano-Wolf StepM survivors: **`104/207`** at `FWER<=0.05` (`84` at `0.01`).
- **1h Universe (`K=42`, Opt-02 Mode A v2 + Mode A v1 + Mode B 1h)**: `1x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `37/42`; `2x` `p_SPA_c = 0.00000`, RW-StepM `<=0.05`: `35/42`.
- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = 0.00140`, RW-StepM `<=0.05`: `12/40`; `2x` `p_SPA_c = 0.00460`, RW-StepM `<=0.05`: `3/40`.

## 3. Verified 8-Point Promotion Gate Leaderboard

- **Total Evaluated**: `194` (`PASS`: **35**, `CONDITIONAL`: **25**, `REJECT`: **134**)
- **Live Sibling & 1h Mode B Candidates Independently Verified**: `68` sibling + `8` Mode B 1h

### Strict `PASS` Survivors (All 8 Gates Clean)

| Rank | Model | Source | TF | 1x SR | 2x SR | 3x SR | BE | Calmar | MDD% | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR(N_nom) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_1hBrakePreFund_NoDT` | `agent08_execution_stress` | 1h | +2.91 | +2.68 | +2.46 | 13.8x | 4.88 | -3.0 | +2.54 | 13/16 | 6/6 | +0.64 | +2.79 | 37.5 | 0.0500 | 0.0006 | 0.976 |
| 2 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.76 | +2.55 | +2.34 | 14.3x | 6.01 | -2.5 | +2.37 | 14/16 | 6/6 | +0.58 | +2.70 | 23.9 | 0.0500 | 0.0010 | 0.960 |
| 3 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.74 | +2.52 | +2.30 | 13.6x | 5.93 | -3.6 | +2.34 | 14/16 | 6/6 | +0.44 | +2.67 | 21.5 | 0.0500 | 0.0010 | 0.957 |
| 4 | `agent08_execution_stress::Opt07_Hier2L_UltraLowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.76 | +2.55 | +2.33 | 13.7x | 4.51 | -3.1 | +2.39 | 14/16 | 6/6 | +0.60 | +2.72 | 29.7 | 0.0500 | 0.0010 | 0.963 |
| 5 | `agent08_execution_stress::Opt07_Hier2L_LowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.74 | +2.54 | +2.34 | 14.8x | 4.71 | -2.9 | +2.36 | 14/16 | 6/6 | +0.34 | +2.68 | 37.2 | 0.0500 | 0.0010 | 0.961 |
| 6 | `agent08_execution_stress::Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.71 | +2.52 | +2.34 | 15.5x | 4.96 | -2.8 | +2.34 | 14/16 | 6/6 | +0.13 | +2.67 | 41.8 | 0.0500 | 0.0010 | 0.958 |
| 7 | `agent09_interpretability::V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos` | `agent09_interpretability` | 4h | +2.70 | +2.52 | +2.34 | 15.9x | 5.58 | -2.8 | +2.27 | 14/16 | 6/6 | +0.83 | +2.59 | 31.8 | 0.0500 | 0.0004 | 0.960 |
| 8 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.77 | +2.57 | +2.37 | 14.7x | 4.04 | -3.1 | +2.38 | 13/16 | 6/6 | +0.99 | +2.66 | 31.7 | 0.0500 | 0.0018 | 0.960 |
| 9 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.76 | +2.59 | +2.41 | 16.8x | 3.83 | -3.3 | +2.37 | 12/16 | 6/6 | +1.04 | +2.64 | 37.3 | 0.0500 | 0.0014 | 0.959 |
| 10 | `agent02_mode_a_v2::V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.59 | +2.40 | +2.21 | 14.6x | 6.05 | -3.5 | +2.21 | 13/16 | 6/6 | +0.17 | +2.47 | 42.8 | 0.0500 | 0.0024 | 0.932 |
| 11 | `agent08_execution_stress::Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.66 | +2.46 | +2.27 | 14.5x | 4.47 | -3.0 | +2.28 | 14/16 | 6/6 | +0.53 | +2.56 | 22.1 | 0.0500 | 0.0010 | 0.951 |
| 12 | `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.66 | +2.40 | +2.14 | 11.4x | 4.97 | -3.1 | +2.31 | 14/16 | 6/6 | +0.42 | +2.49 | 22.3 | 0.0500 | 0.0010 | 0.950 |
| 13 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0__Opt08_R5_Uniform4h` | `agent08_execution_stress` | 4h | +2.69 | +2.51 | +2.33 | 16.0x | 4.09 | -3.0 | +2.30 | 12/16 | 6/6 | +0.91 | +2.53 | 23.6 | 0.0500 | 0.0018 | 0.951 |
| 14 | `agent08_execution_stress::Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0__Opt08_R5_Uniform4h` | `agent08_execution_stress` | 4h | +2.61 | +2.47 | +2.34 | 20.4x | 5.11 | -2.8 | +2.18 | 13/16 | 6/6 | +0.50 | +2.49 | 39.7 | 0.0500 | 0.0010 | 0.944 |
| 15 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_UltraLowKurt_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.70 | +2.47 | +2.25 | 13.0x | 3.89 | -3.0 | +2.31 | 13/16 | 6/6 | +0.74 | +2.59 | 26.1 | 0.0500 | 0.0020 | 0.947 |
| 16 | `agent08_execution_stress::Opt07_Hier2L_GARCH_LowKurt_Bal_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.62 | +2.45 | +2.27 | 15.8x | 4.55 | -2.9 | +2.25 | 14/16 | 6/6 | +0.21 | +2.51 | 25.8 | 0.0500 | 0.0010 | 0.944 |
| 17 | `agent08_execution_stress::Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0__Opt08_R5_Uniform4h` | `agent08_execution_stress` | 4h | +2.59 | +2.43 | +2.26 | 16.7x | 4.75 | -2.9 | +2.22 | 14/16 | 6/6 | +0.01 | +2.52 | 26.8 | 0.0500 | 0.0010 | 0.940 |
| 18 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_Uniform4h` | `agent08_execution_stress` | 4h | +2.67 | +2.52 | +2.37 | 18.9x | 3.90 | -3.2 | +2.27 | 12/16 | 6/6 | +1.03 | +2.46 | 28.0 | 0.0500 | 0.0014 | 0.949 |
| 19 | `agent08_execution_stress::Hier2L_Growth_12p0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.55 | +2.41 | +2.28 | 19.6x | 5.40 | -3.5 | +2.13 | 13/16 | 6/6 | +0.33 | +2.48 | 33.1 | 0.0500 | 0.0018 | 0.931 |
| 20 | `agent08_execution_stress::Opt07_R2_PreReg40F_Canon_StrongDD_Bal_LowKurt_C0__Opt08_R5_Triple1h` | `agent08_execution_stress` | 1h | +2.65 | +2.43 | +2.22 | 13.2x | 3.95 | -3.1 | +2.23 | 14/16 | 6/6 | +0.58 | +2.58 | 24.8 | 0.0500 | 0.0016 | 0.942 |
| 21 | `agent08_execution_stress::Hier2L_Balanced_8p5__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.54 | +2.41 | +2.28 | 20.6x | 5.09 | -2.7 | +2.13 | 13/16 | 6/6 | +0.34 | +2.44 | 35.5 | 0.0500 | 0.0018 | 0.929 |
| 22 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_UltraLowKurt_C0__Opt08_R5_Uniform4h` | `agent08_execution_stress` | 4h | +2.61 | +2.40 | +2.20 | 14.0x | 3.90 | -2.9 | +2.22 | 13/16 | 6/6 | +0.69 | +2.46 | 20.4 | 0.0500 | 0.0020 | 0.934 |
| 23 | `agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.49 | +2.32 | +2.16 | 16.2x | 5.15 | -1.5 | +2.14 | 14/16 | 6/6 | +0.09 | +2.40 | 26.6 | 0.0500 | 0.0030 | 0.909 |
| 24 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_UltraLowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.55 | +2.29 | +2.02 | 10.5x | 4.60 | -2.7 | +2.19 | 13/16 | 6/6 | +0.24 | +2.43 | 16.6 | 0.0500 | 0.0018 | 0.924 |
| 25 | `agent08_execution_stress::Opt07_R2_PreReg40F_Canon_StrongDD_Bal_LowKurt_C0__Opt08_R5_Uniform4h` | `agent08_execution_stress` | 4h | +2.58 | +2.38 | +2.19 | 14.3x | 3.88 | -3.1 | +2.15 | 14/16 | 6/6 | +0.52 | +2.36 | 19.2 | 0.0500 | 0.0018 | 0.930 |

### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)

| Rank | Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_LowTO_Apex__1hNoDT__AdaptiveTWAP_Port50M` | `agent08_execution_stress` | 1h | +2.88 | +2.66 | 4.81 | +2.52 | 13/16 | 6/6 | +0.62 | +2.76 | 37.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 2 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0_oos` | `agent07_ensemble_risk` | 4h | +2.81 | +2.61 | 4.95 | +2.44 | 12/16 | 6/6 | +0.64 | +2.56 | 28.0 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 3 | `agent08_execution_stress::Opt07_R1_Hier2L_UltraLowKurt_Bal__Tri1h__AdaptiveTWAP_Port50M` | `agent08_execution_stress` | 1h | +2.79 | +2.57 | 4.57 | +2.41 | 14/16 | 6/6 | +0.62 | +2.72 | 30.0 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 4 | `agent07_ensemble_risk::Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.74 | +2.50 | 4.91 | +2.36 | 13/16 | 6/6 | +0.57 | +2.55 | 19.1 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 5 | `agent08_execution_stress::V16_Hier2L_Growth_12p0__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.67 | +2.50 | 5.41 | +2.26 | 14/16 | 6/6 | +0.51 | +2.58 | 54.5 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 6 | `agent08_execution_stress::V16_Hier2L_Balanced_8p5__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.66 | +2.51 | 5.37 | +2.26 | 14/16 | 6/6 | +0.50 | +2.57 | 55.5 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 7 | `agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h__AdaptiveTWAP_Port50M` | `agent08_execution_stress` | 1h | +2.74 | +2.54 | 3.96 | +2.36 | 13/16 | 6/6 | +0.97 | +2.65 | 31.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 8 | `agent07_ensemble_risk::Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.64 | +2.44 | 5.48 | +2.23 | 14/16 | 6/6 | +0.53 | +2.49 | 25.8 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 9 | `agent07_ensemble_risk::Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0_oos` | `agent07_ensemble_risk` | 4h | +2.65 | +2.41 | 5.12 | +2.29 | 14/16 | 6/6 | +0.33 | +2.54 | 21.3 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 10 | `agent08_execution_stress::Hier2L_Growth_12p0_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.55 | +2.41 | 5.40 | +2.13 | 13/16 | 6/6 | +0.33 | +2.48 | 33.1 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 11 | `agent08_execution_stress::Hier2L_Balanced_8p5_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.54 | +2.41 | 5.09 | +2.13 | 13/16 | 6/6 | +0.34 | +2.44 | 35.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 12 | `agent08_execution_stress::PreHS05_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.57 | +2.45 | 4.46 | +2.15 | 13/16 | 6/6 | +0.06 | +2.46 | 48.7 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 13 | `agent08_execution_stress::PreHS05_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.51 | +2.38 | 4.97 | +2.09 | 13/16 | 6/6 | +0.14 | +2.44 | 46.5 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |
| 14 | `agent08_execution_stress::Opt07_Hier2L_LowKurt_ExactZC__TripleStack_Opt07_Opt08_Opt02_1h` | `agent08_execution_stress` | 1h | +2.51 | +2.29 | 4.78 | +2.14 | 14/16 | 6/6 | +0.47 | +2.49 | 59.1 | 0.0500 | `gate8_tail_and_plateau_stability` |
| 15 | `agent07_ensemble_risk::Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos` | `agent07_ensemble_risk` | 4h | +2.54 | +2.26 | 4.52 | +2.20 | 14/16 | 6/6 | +0.54 | +2.38 | 18.9 | 0.0500 | `gate1_causality,gate2_odd_symmetry` |

### Notable `REJECT` Diagnostics (High-Sharpe Legacy, Sibling, and 1h Mode B)

| Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `agent08_execution_stress::PreZC_Hier2L_Growth_12p0_Opt08_R2` | `agent08_execution_stress` | 4h | +2.66 | +2.53 | 4.54 | +2.21 | 13/16 | 5/6 | -0.04 | 0.0500 | 44.4 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_Hier2L_Balanced_8p5_Opt08_R2` | `agent08_execution_stress` | 4h | +2.65 | +2.53 | 4.18 | +2.23 | 13/16 | 5/6 | -0.11 | 0.0500 | 46.2 | `gate6_subperiod_consistency` |
| `ModeA_4h_Baseline_1hEval` | `1h_mode_b` | 1h | +2.63 | +2.45 | 5.54 | +2.23 | 14/16 | 6/6 | +0.47 | 0.1267 | 30.5 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` | `V16_ensemble` | 4h | +2.61 | +2.43 | 5.71 | +2.21 | 14/16 | 6/6 | +0.47 | 0.1267 | 32.4 | `gate3_hard_c0` |
| `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` | `agent02_mode_a_v2` | 1h | +2.61 | +2.36 | 4.72 | +2.31 | 12/16 | 5/6 | -1.07 | 0.0261 | 31.1 | `gate6_subperiod_consistency` |
| `V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0` | `V16_ensemble` | 4h | +2.58 | +2.39 | 5.78 | +2.18 | 14/16 | 6/6 | +0.35 | 0.1786 | 32.2 | `gate3_hard_c0` |
| `agent08_execution_stress::V16_Fam1__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.42 | +2.28 | 4.55 | +2.07 | 13/16 | 5/6 | -1.72 | 0.0439 | 67.8 | `gate6_subperiod_consistency` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Cons_5p2` | `V16_ensemble` | 4h | +2.40 | +2.25 | 5.83 | +1.99 | 12/16 | 6/6 | +0.04 | 0.0614 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5` | `V16_ensemble` | 4h | +2.40 | +2.25 | 5.98 | +1.99 | 12/16 | 6/6 | +0.04 | 0.1004 | 60.9 | `gate3_hard_c0` |
| `V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2` | `V16_ensemble` | 4h | +2.40 | +2.25 | 6.15 | +1.99 | 12/16 | 6/6 | +0.03 | 0.1441 | 61.0 | `gate3_hard_c0` |
| `agent08_execution_stress::V16_Fam1_HS_FirmBlend_t035_g075_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.39 | +2.27 | 4.37 | +2.05 | 13/16 | 5/6 | -1.80 | 0.0456 | 64.5 | `gate6_subperiod_consistency` |
| `V7toV15_Hier2L_PreStagV6_Balanced_8p5` | `V15_ensemble` | 4h | +2.39 | +2.21 | 5.10 | +1.96 | 14/16 | 6/6 | +0.94 | 0.1453 | 38.5 | `gate3_hard_c0` |
| `agent08_execution_stress::Stag12_Grow_12p2_HS_Opt08_R2` | `agent08_execution_stress` | 4h | +2.31 | +2.21 | 5.31 | +1.89 | 12/16 | 5/6 | -0.15 | 0.0500 | 64.0 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Stag12_Grow_12p2__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.28 | +2.17 | 5.29 | +1.86 | 12/16 | 5/6 | -0.15 | 0.0500 | 65.3 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::Opt07_PreReg40F_AutoHier3_Unscaled_C0__Opt08_R3_Uniform` | `agent08_execution_stress` | 4h | +2.24 | +2.12 | 4.12 | +1.79 | 12/16 | 5/6 | -0.25 | 0.0500 | 58.8 | `gate6_subperiod_consistency` |
| `agent07_ensemble_risk::Opt07_Hier2L_GARCH_LowKurt_ExactZC_oos` | `agent07_ensemble_risk` | 4h | +2.23 | +1.95 | 4.42 | +1.87 | 14/16 | 5/6 | -0.09 | 0.0000 | 32.7 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam4_HS_SlowInertia_t050_g050_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +2.10 | +2.00 | 3.19 | +1.80 | 11/16 | 5/6 | -1.90 | 0.0456 | 51.2 | `gate6_subperiod_consistency` |
| `agent08_execution_stress::PreZC_PreReg_40F_Opt08_R2` | `agent08_execution_stress` | 4h | +2.10 | +1.95 | 4.22 | +1.72 | 11/16 | 5/6 | -0.99 | 0.0500 | 49.9 | `gate6_subperiod_consistency` |
| `agent07_ensemble_risk::Opt07_PreReg40F_AutoHier3_Unscaled_C0_oos` | `agent07_ensemble_risk` | 4h | +2.10 | +1.95 | 3.71 | +1.67 | 10/16 | 5/6 | -0.72 | 0.0500 | 46.1 | `gate5_breadth_concentration, gate6_subperiod_consistency` |
| `agent08_execution_stress::V16_Fam2_HS_SlowInertia_t050_g050_P10_Opt08_R2` | `agent08_execution_stress` | 4h | +1.76 | +1.55 | 2.08 | +1.47 | 9/16 | 6/6 | +0.49 | 0.0471 | 23.8 | `gate5_breadth_concentration` |

## 4. Sibling Scientific Hygiene Audit

- **[INFO] `agent01_1h_lowto` (1h_mode_b_postproc_ceiling_and_plateau)**: Tested 26 1h post-proc configs on H1_Fam1; best=L1Prox_0.015_6h (1x=+0.606, 2x=+0.491, TO=8.4x); plateau>=85%=0.04 (sharp peak!). Still far below promotion bar (requires Mode B v2 retrain).
- **[INFO] `agent03_v17_features` (train_locked_6law_composite_and_trial_accounting)**: Screened 35 odd feature candidates (10 passed <=2023-12-31 train-locked filter). Round 1 locked 6 odd laws + 3 even gates: standalone 6-law composite 1x=+1.72/2x=+1.54/JA26=+4.36 (80/20 V16_Fam1 blend: 1x=+2.57, Calmar=5.91, JA26=-0.29 — still <0 on JA26, recommend exporting .npz & testing 70/30 with V16_WtEns). All hypotheses counted in Opt-10 cumulative N_nominal_total=427 ledger.
- **[INFO] `agent02_mode_a_v2` (mode_a_v2_parameter_plateau_verified)**: Opt-02 Round 1 threshold sweep (4 thresholds): 4/4 win on all 6/6 champions with mean dSR_1x in [+0.137, +0.168] (broad flat plateau = 1.00).
- **[P2_METHOD_RISK] `agent09_interpretability` (soft_dsr_trial_count)**: Opt-09 Round 1 comparison_table reports `dsr_n40` (N=40), understating true cumulative trials (N_nominal_total=427, N_eff_corr=233). Use Opt-10 HAC-DSR(N_nominal=427) as canonical promotion DSR.

## 5. Actionable Gatekeeper Flags for Coordinator & Sibling Agents

- [OVERFIT_RISK] Pure 40-family universe has CSCV PBO = 0.424 (purged 42-bar: 0.497); ensemble diversification cuts 2x PBO to 0.281.
- [POST_SIBLING_CSCV] Including 47 new 4h sibling candidates (K=165), 2x CSCV PBO = 0.1269 (purged 42-bar: 0.1234), med logit = +1.147.
- [VERIFIED_SIBLING_PASS] 32 sibling candidates PASSED ALL 8 GATES with live callable `0.00e+00` causality/odd-symmetry & strict `mn<=0.05` C0: agent08_execution_stress::Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_1hBrakePreFund_NoDT (1x=+2.91/2x=+2.68/Calm=4.88/mn=0.0500), agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos (1x=+2.76/2x=+2.55/Calm=6.01/mn=0.0500), agent02_mode_a_v2::V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos (1x=+2.74/2x=+2.52/Calm=5.93/mn=0.0500), agent08_execution_stress::Opt07_Hier2L_UltraLowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h (1x=+2.76/2x=+2.55/Calm=4.51/mn=0.0500)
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
- [SIBLING_REJECT] `agent02_mode_a_v2::V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_v2_strict_c0_1h_oos` (agent02_mode_a_v2) REJECTED on ['gate6_subperiod_consistency'] (1x=+2.61, 2x=+2.36, mn=0.0261).

# Opt-09 Round 2: 40-Family Orthogonality Geometry, V14–V16 Structural Diff, 1h Mode A/B & Causal V17 Counterfactuals

> Strictly frozen `<= 2026-09-01` bundles & checkpoints ONLY. All counterfactuals verified `0.00e+00` causal prefix invariance & exact sign-odd equivariance.

## 1. 40-Family PCA / Effective Rank & Redundancy Geometry (`V7..V16`)

- **Raw 40-Family 1x Daily Returns**: Participation Ratio Effective Rank = **`2.62`** / 40, Shannon Effective Rank = **`5.36`** / 40; PC1 explains **`59.76%`**, PC1–3 **`79.08%`**, PC1–5 **`85.16%`** (`4` PCs for 80%, `8` PCs for 90%). Mean pairwise corr = `0.551`, pairs with `corr >= 0.90`: **`43`**.
- **9-Factor-Orthogonalized Nonlinear Residuals**: Participation Ratio Effective Rank = **`4.12`** / 40, Shannon Effective Rank = **`8.77`** / 40; PC1 explains **`46.17%`**, PC1–5 **`75.27%`** (`7` PCs for 80%). Mean pairwise residual corr = `0.405`.
- **Pruning Verdict Breakdown (40 Families)**: `CORE_ALPHA_PILLAR=3`, `ORTHO_SQUEEZE_SPECIALIST=6`, `LEGACY_LOW_MARGINAL_CLONE=19`, `PRUNE_WEAK_OR_DRAG=12`.

### Top 10 Orthogonal Contributors Over `V16_Fam1` (Ranked by Marginal HAC `t_NW`)

| Family | 1x SR | Corr(V16F1) | Marg α%/yr | Marg t_NW | JulAug26 SR | SqzTop10% SR | V17 Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| V14_Fam3_u16Native_BasisOnly_BetaNeut_24h | 1.74 | 0.27 | +4.65 | +1.67 | +4.27 | +5.12 | ORTHO_SQUEEZE_SPECIALIST |
| V15_Fam3_u16Native_BasisOnly_Slow36h | 1.82 | 0.53 | +2.46 | +1.02 | +1.16 | +4.20 | ORTHO_SQUEEZE_SPECIALIST |
| V7_Fam2_CorrSG_DualStream_12h_Carry | 1.88 | 0.51 | +2.63 | +0.96 | -0.15 | +0.76 | CORE_ALPHA_PILLAR |
| V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h | 2.22 | 0.82 | +1.35 | +0.96 | +0.43 | +0.35 | CORE_ALPHA_PILLAR |
| V16_Fam2_GrandApex_u16_BasisOnly_24h | 1.76 | 0.53 | +1.70 | +0.86 | +1.32 | +3.48 | ORTHO_SQUEEZE_SPECIALIST |
| V7_Fam4_CrowdLed_SoftCarry_24h | 1.76 | 0.58 | +1.55 | +0.65 | -0.67 | -0.18 | LEGACY_LOW_MARGINAL_CLONE |
| V9_Fam4_DualStream_SoftCorr35_24h | 1.78 | 0.59 | +1.08 | +0.54 | -0.23 | +1.51 | ORTHO_SQUEEZE_SPECIALIST |
| V13_Fam3_BasisSharpe_BetaNeut_24h | 1.60 | 0.65 | +1.03 | +0.45 | +2.69 | +1.87 | ORTHO_SQUEEZE_SPECIALIST |
| V11_Fam2_Bagged_DualStream_12h_Carry | 1.65 | 0.61 | +0.73 | +0.33 | -2.76 | +1.20 | LEGACY_LOW_MARGINAL_CLONE |
| V7_Fam1_CorrSG_DualStream_24h | 1.62 | 0.60 | +0.72 | +0.24 | -1.30 | +0.08 | LEGACY_LOW_MARGINAL_CLONE |

### Generation Evolution (`V7 -> V16`)

| Gen | N | Mean 1x SR | Max 1x SR | Mean BE x | Mean 9F α t_NW | Mean MaxNet |
|---|---:|---:|---:|---:|---:|---:|
| V7 | 4 | 1.59 | 1.88 | 7.15 | +0.31 | 0.0214 |
| V8 | 4 | 1.03 | 1.07 | 4.38 | -0.36 | 0.0662 |
| V9 | 4 | 1.33 | 1.78 | 5.67 | +0.21 | 0.0447 |
| V10 | 4 | 1.02 | 1.12 | 4.25 | -0.64 | 0.0362 |
| V11 | 4 | 1.50 | 1.65 | 8.06 | -0.10 | 0.0191 |
| V12 | 4 | 1.16 | 1.43 | 10.48 | +0.04 | 0.0063 |
| V13 | 4 | 1.35 | 1.81 | 6.12 | +0.32 | 0.2575 |
| V14 | 4 | 1.17 | 1.74 | 6.14 | +0.37 | 0.1821 |
| V15 | 4 | 1.52 | 2.22 | 7.42 | +0.85 | 0.0000 |
| V16 | 4 | 1.89 | 2.34 | 7.67 | +1.39 | 0.0000 |

## 2. Structural Dissection: WHY `V16_Fam1` Beats `V14_Fam1` and `V15_Fam1`

| Model | 1x VG SR | 1x EqWt SR | ValGate Δ | Seed Mean±Std | Seed Corr | 2x SR | BE x | MDD% | Calmar | TO/yr | Hold(h) | Bear SR | 9F α%/yr (t) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V14_Fam1 | 1.72 | 1.75 | -0.031 | 1.06±0.60 | 0.359 | 1.49 | 8.60 | -3.6 | 2.45 | 26.5 | 214 | 2.14 | +1.49% (+0.66) |
| V15_Fam1 | 2.22 | 2.26 | -0.039 | 1.23±0.30 | 0.256 | 1.94 | 9.06 | -2.8 | 3.61 | 28.3 | 197 | 1.76 | +3.30% (+1.70) |
| V16_Fam1 | 2.34 | 2.46 | -0.121 | 1.34±0.56 | 0.292 | 2.10 | 10.62 | -2.2 | 4.57 | 24.2 | 228 | 2.20 | +4.06% (+2.05) |

### Incremental Trade Diff (`V16_Fam1 - Base`)

- **`V16_minus_V14_Fam1`**: Weight corr=`0.753`, Ret corr=`0.753`, `Δ1x SR=+0.623`, `Δ2x SR=+0.605`, `ΔTO=-2.3x`, `ΔMDD=+1.34%`, `ΔBear SR=+0.059`, `IR(Δret)=+0.41`, Residual `α(Δret)=+2.57%/yr (t=+1.49)`, Block shifts={'Carry_Basis_Crowd': -0.61, 'Trend_Momentum': -0.86, 'ShortTerm_Rev24h': 0.12, 'Market_LowVolBeta': 0.07, 'Residual_Nonlinear_Alpha': 2.57}.
- **`V16_minus_V15_Fam1`**: Weight corr=`0.773`, Ret corr=`0.818`, `Δ1x SR=+0.124`, `Δ2x SR=+0.156`, `ΔTO=-4.1x`, `ΔMDD=+0.55%`, `ΔBear SR=+0.438`, `IR(Δret)=+0.06`, Residual `α(Δret)=+0.76%/yr (t=+0.55)`, Block shifts={'Carry_Basis_Crowd': -0.53, 'Trend_Momentum': 0.54, 'ShortTerm_Rev24h': -0.17, 'Market_LowVolBeta': -0.43, 'Residual_Nonlinear_Alpha': 0.76}.

## 3. 4h vs 1h Mode A vs 1h Mode B Signal-Structure Comparison (1h Accounting)

| Group | Variant | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Hold(h) | Cost%Gr | Bear SR | JulAug26 | Sqz10% | 9F α%/yr (t) | LV β(t) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| V16_Fam1_ModeA | w_step_1h | 2.54 | 2.30 | 2.06 | 10.57 | -2.5 | 4.15 | 24 | 228 | 9.4% | 2.08 | -1.51 | +1.25 | +4.0% (+2.03) | -0.01(-0.5) |
| V16_Fam1_ModeA | w_a1_staggered_volceil | 2.74 | 2.38 | 2.02 | 7.59 | -2.9 | 3.82 | 39 | 167 | 13.2% | 1.69 | -2.50 | +2.42 | +4.6% (+1.94) | +0.00(+0.4) |
| V16_Fam1_ModeA | w_a2_fast_squeezebrake | 2.58 | 2.33 | 2.07 | 10.10 | -2.3 | 4.47 | 25 | 217 | 9.9% | 2.11 | -1.52 | +1.22 | +4.0% (+2.02) | -0.01(-0.6) |
| V16_Fam1_ModeA | w_a3_full_hybrid | 2.78 | 2.37 | 1.95 | 6.71 | -2.6 | 4.17 | 44 | 147 | 14.9% | 1.72 | -2.16 | +2.40 | +4.4% (+1.88) | +0.00(+0.4) |
| Hier2L_Unscaled_ModeA | w_step_1h | 2.25 | 2.14 | 2.03 | 20.17 | -1.8 | 3.99 | 8 | 446 | 5.0% | 2.27 | +0.02 | +0.30 | +2.1% (+1.48) | -0.00(-0.3) |
| Hier2L_Unscaled_ModeA | w_a1_staggered_volceil | 2.75 | 2.46 | 2.17 | 9.47 | -2.6 | 4.18 | 29 | 200 | 10.6% | 2.24 | +0.14 | +1.65 | +4.2% (+1.84) | +0.01(+0.8) |
| Hier2L_Unscaled_ModeA | w_a2_fast_squeezebrake | 2.40 | 2.19 | 1.98 | 11.56 | -1.9 | 3.40 | 14 | 257 | 8.7% | 2.44 | -1.43 | -0.70 | +1.8% (+1.37) | +0.00(+0.0) |
| Hier2L_Unscaled_ModeA | w_a3_full_hybrid | 2.70 | 2.33 | 1.96 | 7.26 | -3.0 | 3.40 | 37 | 158 | 13.8% | 2.33 | -0.35 | +0.84 | +3.4% (+1.56) | +0.01(+0.8) |
| Hier2L_Bal8p5_ModeA | w_step_1h | 2.81 | 2.63 | 2.45 | 15.48 | -2.8 | 5.54 | 24 | 298 | 6.5% | 2.33 | +0.47 | +1.34 | +6.5% (+2.35) | +0.01(+0.6) |
| Hier2L_Bal8p5_ModeA | w_a2_fast_squeezebrake | 2.81 | 2.54 | 2.27 | 10.39 | -3.4 | 4.23 | 34 | 208 | 9.6% | 2.51 | -0.22 | +0.52 | +5.4% (+2.07) | +0.01(+0.8) |
| H1_Fam1_ModeB | weights_1h | 0.49 | -0.46 | -1.40 | 0.52 | -6.2 | -0.24 | 73 | 63 | 193.7% | -1.35 | -4.04 | -2.84 | -5.4% (-3.05) | -0.02(-3.4) |

## 4. Strictly-Causal Sign-Odd Counterfactual Validation of V17 Prescriptions

### CF-1: Exact Alive-Coin Zero-Centering C0 Fix (`MaxNet -> 0.0000`)

| Variant | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | MaxNet | 9F α t_NW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PreReg_40F_ORIG | 2.15 | 2.00 | 1.85 | 1.71 | 14.66 | +7.0 | -1.81 | 3.86 | 11.8 | 1.84 | -1.45 | 0.1338 | +1.20 |
| PreReg_40F_ExactZeroCenter | 2.18 | 1.99 | 1.81 | 1.63 | 11.85 | +6.3 | -1.90 | 3.34 | 13.7 | 2.03 | -1.09 | 0.0000 | +1.12 |
| Hier2L_Unscaled_ORIG | 2.28 | 2.16 | 2.05 | 1.94 | 20.28 | +7.0 | -1.63 | 4.30 | 8.3 | 2.38 | +0.02 | 0.0862 | +1.50 |
| Hier2L_Unscaled_ExactZeroCenter | 2.36 | 2.19 | 2.02 | 1.85 | 13.87 | +6.3 | -1.79 | 3.55 | 11.5 | 2.42 | -1.14 | 0.0000 | +1.39 |
| Hier2L_Balanced_8p5_ORIG | 2.79 | 2.61 | 2.43 | 2.25 | 15.57 | +15.7 | -2.75 | 5.71 | 23.6 | 2.46 | +0.47 | 0.1267 | +2.37 |
| Hier2L_Balanced_8p5_ExactZeroCenter | 2.71 | 2.48 | 2.25 | 2.01 | 11.61 | +13.5 | -2.98 | 4.53 | 28.4 | 2.51 | -0.35 | 0.0000 | +2.02 |

### CF-2: Sign-Odd Anti-`F_REV_24H` Breakout Veto (`exp(-1.5 * max(0, -sign(w)*mom_6 - tau))`)

| Variant | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | Sqz10% | MaxNet | Rev24h β(t) | 9F α t_NW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| V16_Fam1_ORIG | 2.59 | 2.34 | 2.10 | 10.62 | -2.24 | 4.57 | 24.2 | 2.20 | -1.45 | +1.20 | 0.0000 | +0.026(+3.3) | +2.05 |
| V16_Fam1_BreakoutVeto_tau40 | 2.63 | 2.16 | 1.68 | 5.51 | -2.38 | 3.68 | 44.8 | 1.97 | -1.69 | +1.47 | 0.0000 | +0.016(+2.5) | +1.54 |
| V16_Fam1_BreakoutVeto_tau55 | 2.63 | 2.28 | 1.93 | 7.54 | -2.37 | 4.04 | 33.6 | 2.11 | -1.65 | +1.41 | 0.0000 | +0.021(+3.0) | +1.84 |
| V16_Fam1_BreakoutVeto_tau70 | 2.61 | 2.34 | 2.06 | 9.56 | -2.26 | 4.46 | 26.9 | 2.20 | -1.50 | +1.30 | 0.0000 | +0.024(+3.2) | +2.01 |
| Hier2L_Balanced_8p5_ORIG | 2.79 | 2.61 | 2.43 | 15.57 | -2.75 | 5.71 | 23.6 | 2.46 | +0.47 | +1.29 | 0.1267 | +0.024(+1.8) | +2.37 |
| Hier2L_Balanced_8p5_BreakoutVeto_tau40 | 2.82 | 2.33 | 1.85 | 5.82 | -2.92 | 4.06 | 55.7 | 2.30 | -0.29 | +0.65 | 0.0000 | +0.011(+1.0) | +1.57 |
| Hier2L_Balanced_8p5_BreakoutVeto_tau55 | 2.78 | 2.43 | 2.09 | 8.03 | -3.00 | 4.26 | 40.9 | 2.43 | -0.32 | +0.62 | 0.0000 | +0.017(+1.5) | +1.83 |
| Hier2L_Balanced_8p5_BreakoutVeto_tau70 | 2.73 | 2.47 | 2.20 | 10.24 | -3.03 | 4.38 | 32.2 | 2.49 | -0.29 | +0.54 | 0.0000 | +0.021(+1.8) | +1.96 |

### CF-3: Causal EMA Turnover Compression on Over-Trading `V16_Fam2` & `V16_Fam3`

| Variant | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | Sqz10% | 9F α t_NW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V16_Fam2_BasisOnly_ORIG | 2.17 | 1.76 | 1.35 | 0.94 | 5.31 | +6.5 | -3.73 | 1.74 | 34.6 | 1.29 | +1.32 | +3.48 | +1.08 |
| V16_Fam2_BasisOnly_EMA_50 | 2.06 | 1.70 | 1.35 | 1.00 | 5.84 | +6.3 | -3.68 | 1.71 | 30.6 | 1.27 | +1.27 | +3.44 | +1.00 |
| V16_Fam2_BasisOnly_EMA_35 | 2.03 | 1.71 | 1.38 | 1.05 | 6.21 | +6.3 | -3.63 | 1.73 | 28.6 | 1.30 | +1.29 | +3.49 | +1.01 |
| V16_Fam2_BasisOnly_EMA_25 | 2.04 | 1.74 | 1.44 | 1.14 | 6.79 | +6.4 | -3.54 | 1.82 | 26.4 | 1.35 | +1.29 | +3.59 | +1.10 |
| V16_Fam3_PriceBasis_ORIG | 1.72 | 1.40 | 1.07 | 0.75 | 5.34 | +5.0 | -4.31 | 1.17 | 26.8 | 1.99 | +2.63 | -0.07 | +0.87 |
| V16_Fam3_PriceBasis_EMA_50 | 1.66 | 1.37 | 1.08 | 0.79 | 5.73 | +5.0 | -4.46 | 1.11 | 24.9 | 1.81 | +2.37 | -0.16 | +0.89 |
| V16_Fam3_PriceBasis_EMA_35 | 1.64 | 1.36 | 1.09 | 0.81 | 5.94 | +5.0 | -4.52 | 1.09 | 23.9 | 1.71 | +2.13 | -0.25 | +0.92 |
| V16_Fam3_PriceBasis_EMA_25 | 1.62 | 1.36 | 1.10 | 0.84 | 6.27 | +5.0 | -4.56 | 1.09 | 22.6 | 1.61 | +1.87 | -0.38 | +0.98 |

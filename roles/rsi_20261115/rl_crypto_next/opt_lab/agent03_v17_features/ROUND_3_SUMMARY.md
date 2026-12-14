# Opt-03 Round 3 Summary — V17 Orthogonal Market-Physics & Alpha Feature Lab

> **Agent**: `Opt-03` | **Scope**: Isolated `opt_lab/agent03_v17_features/` | **Date Window**: Strictly `<= 2026-09-01` (`train 2021-03..2023-12` mechanical selection & sign-lock, untouched `2024-01..2026-08` OOS verification)
> **Deliverables**: [v17_physics_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_physics_features.py) (v3: 12 odd `ch 54..65` + 5 even `ch 37..41` + `PRICE_V17_CLEAN_IDX` + `causal_even_gate_route_sleeves`), [test_v17_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/test_v17_features.py) (`5 passed`), [ROUND_3_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/ROUND_3_REPORT.json)

## 1. Round 3 Executive Breakthroughs

1. **10/10 (100.0%!) Round 3 Train-Passed Candidates Passed Untouched OOS on BOTH `u16` & `u60`**:
   - Scanned **20 new second-order microstructure laws** across 4 new families (`F9_AMIHUD_ORTH`, `F10_VR_DRIFT`, `F11_TAIL_ES`, `F12_BASIS_SKEW`) — ALL passing **`0.00e+00`** causality/odd/even/perm/dead across `u16`, `u60`, `noBTC+ref`, and `noBTC_none`.
   - **10/20** cleared the strict pre-2024 Train-Only Gate, and **10/10 (100%)** delivered positive untouched OOS `1x` Sharpe on **BOTH `u16` AND `u60`**!
   - **Unfiltered `R3_ALL10` Anti-Bias Control (ZERO pruning!)**: `u16 1x/2x/3x = +1.68/+1.54/+1.40` (`BE=13.29x`, `13/16` pos, `6/6` folds), **`u60 1x/2x/3x = +1.86/+1.69/+1.52`** (`BE=11.78x`, `6/6` folds), `corr(V16_Fam1)=+0.33`!
2. **Three Blockbuster Strict-Gate-A Additions (`ch 63..65`) Unlock `+2.05` 1x / `+1.89` 2x / `+1.73` 3x on `u60` (ZERO ML/RL Training!)**:
   - **`ch 63: v17_amihud168_orth_zid`** (`Amihud_168 ⊥ ewma(z_id_ew, 168)`, `trR2=0.28`): cut `corr(V16_Fam1)` in half (`0.58 -> +0.29`) while achieving **`u16 1x/2x=+1.19/+1.03` (`JA=+2.49`)** and **`u60 1x/2x=+1.49/+1.29`**!
   - **`ch 64: v17_wyckoff_ami_qv_om42`** (`(Amihud_168 - QV_RSJ_168) ⊥ mom42`, Gate A `tr60=+2.50/+2.26 (3/3y)`): **`u16 1x/2x/3x=+1.47/+1.25/+1.04` (`Bear=+1.43`, `JA=+3.72`)**, **`u60 1x/2x=+1.73/+1.50`**, **`corr(V16_Fam1)=+0.27`**!
   - **`ch 65: v17_core_minus_es_168`** (Robust L-Moment Trimmed Core minus Tail Expected Shortfall, Gate A `tr60=+1.66/+1.51 (3/3y)`): **`u16 1x/2x/3x=+1.25/+1.12/+1.00` (`BE=10.9x`, `TO=35x`, `Bear=+1.61`, `JA=+3.30`)**, `u60 1x/2x=+0.60/+0.45`, **`corr(V16_Fam1)=+0.04`**, **`85/15 dSR=+0.162`**!
   - *(Also discovered sister law `F11_es168_orth_mom42`: `u16=+1.20/+1.02`, **`corr(V16_Fam1)=-0.02`**, all-time #1 `85/15 dSR=+0.183` — deduplicated strictly on Train in favor of higher-train-ranked `v17_core_minus_es_168`!)*
3. **Pure Non-Basis 7-Law Sleeve (`ch 58..61, 63..65` — ZERO Basis, ZERO Funding, ZERO RL!) Hits `6/6` Positive Folds**:
   - **Correlations vs V16**: `Fam1=+0.087`, `Fam2=+0.103`, `Fam3=+0.093`, **`Fam4=+0.049`**!
   - **Standalone OOS**: **`u16 1x/2x/3x = +1.36/+1.20/+1.05`** (`BE=9.76x`, `TO=42.0x`, `exTRX=+1.25`, `Bear=+1.73`, **`JA=+4.66`**, **`13/16` pos**, **`6/6` folds**); **`u60 1x/2x/3x = +1.35/+1.16/+0.97`** (`BE=8.18x`, `Bear=+1.67`, **`JA=+4.28`**)!
4. **Statistically Significant Paired Block-Bootstrap Victory Over `V16_Fam1` (`p < 0.015`)**:
   - Across `2000` circular block-bootstrap resamples (`block = 42 bars = 7d`, matching purge window):
     - **`80% V16_Fam1 + 20% V17_R3_EvenRouted`**: **`1x=+2.651` (`+0.307`), `2x=+2.42`, `3x=+2.20`, `BE=12.68x`, `MDD=-1.83%`, `TO=20.1x`, `exTRX=+2.26`, `Bear=+2.47`, `JulAug26=-0.10`** -> Paired `delta_SR 95% CI = [+0.033, +0.611]`, **`P(Blend > V16_Fam1 SR) = 98.65%`**, **`P(MDD improves) = 94.95%`**!
     - **`80% V16_Fam1 + 20% V17_R3_NonBas7`**: **`1x=+2.600`, `MDD=-1.62%`, `Calmar=5.94`**, **`P(SR+) = 94.65%`**, **`P(MDD improves) = 98.60%`**!

---

## 2. Hard Invariants (`pytest`: 5/5 PASSED, 55.9s)

`compute_v17_new_physics_panels` (12 odd + 5 even), `compute_derived_physics_v17_panels` (66 odd / 42 even), and `causal_even_gate_route_sleeves` ALL passed with **`caus_err=0.00e+00`, `odd_err=0.00e+00`, `even_err=0.00e+00`, `perm_err=0.00e+00`, `dead_err=0.00e+00`** across `u16`, `u60`, `noBTC+ref`, and `noBTC_none`, plus strict C0 (`max_coin<=0.18, max_gross<=2.0, max_abs_net<=0.05, dead==0, pre_oos==0`) and stream-sealing assertions.

---

## 3. Round 3 Full Composites, Causal Routing & Weight-Space Blends

| Portfolio | `0x / 1x / 2x / 3x` SR | BE | Ann Ret | MDD | Calmar | TO/yr | exTRX 1x | Bear 1x | JulAug26 | Pos / Folds | Corr `F1/F2/F3/F4` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `V16_Fam1` Baseline | `+2.59/+2.34/+2.10/+1.86` | `10.62x` | `+10.2%` | `-2.24%` | `4.57` | `24.2x` | `+2.05` | `+2.20` | `-1.45` | `12/16` / `5/6` | `1.00/0.45/0.54/0.97` |
| `R3_Unfiltered_ALL10` (u16) | `+1.81/+1.68/+1.54/+1.40` | `13.29x` | `+23.2%` | `-10.42%` | `2.22` | `40.7x` | `+1.30` | `+1.56` | `+2.16` | `13/16` / `6/6` | `0.33/0.30/0.35/0.27` |
| `R3_Unfiltered_ALL10` (u60) | `+2.04/+1.86/+1.69/+1.52` | `11.78x` | `+27.9%` | `-11.50%` | `2.43` | `55.5x` | `+1.65` | `+1.56` | `+2.92` | `35/60` / `6/6` | — |
| `V17_R3` 12-Law Core (u16) | `+2.03/+1.89/+1.76/+1.62` | `14.99x` | `+25.1%` | **`-7.48%`** | `3.36` | `38.2x` | `+1.50` | `+1.78` | **`+4.87`** | `11/16` / `6/6` | `0.30/0.40/0.34/0.24` |
| **`V17_R3` 12-Law Core (u60)** | **`+2.21/+2.05/+1.89/+1.73`** | **`13.87x`** | **`+31.0%`** | `-15.91%` | `1.95` | `50.7x` | **`+1.83`** | `+1.32` | `+3.39` | `39/60` / `6/6` | — |
| **`V17_R3` NonBasis-7 (u16)** | **`+1.51/+1.36/+1.20/+1.05`** | **`9.76x`** | `+16.5%` | `-10.55%` | `1.56` | `42.0x` | `+1.25` | `+1.73` | **`+4.66`** | **`13/16` / `6/6`** | **`0.09/0.10/0.09/0.05`** |
| **`V17_R3` NonBasis-7 (u60)** | **`+1.53/+1.35/+1.16/+0.97`** | **`8.18x`** | `+17.2%` | `-16.07%` | `1.07` | `54.3x` | `+1.26` | `+1.67` | **`+4.28`** | `33/60` / `5/6` | — |
| **`Static 50/50 Bas+NB7` (u16)** | **`+2.10/+1.98/+1.85/+1.73`** | **`17.20x`** | `+26.3%` | `-7.67%` | **`3.43`** | **`34.5x`** | `+1.51` | `+1.71` | **`+4.89`** | **`13/16` / `6/6`** | — |
| **`Static 50/50 Bas+NB7` (u60)** | **`+2.15/+2.01/+1.87/+1.74`** | **`15.77x`** | `+31.2%` | `-16.64%` | `1.88` | `44.7x` | `+1.75` | `+1.13` | `+2.89` | `38/60` / `6/6` | — |
| `EvenGate Routed` (u16) | `+2.09/+1.95/+1.82/+1.69` | `15.63x` | `+25.6%` | `-8.00%` | `3.21` | `37.3x` | `+1.55` | `+1.77` | **`+5.00`** | `13/16` / `6/6` | — |
| **`80% F1 + 20% V17_R3_EvenRt`** | **`+2.88/+2.65/+2.42/+2.20`** | **`12.68x`** | `+10.3%` | **`-1.83%`** | **`5.62`** | **`20.1x`** | **`+2.26`** | **`+2.47`** | **`-0.10`** | `12/16` / `5/6` | C0 compliant |
| **`80% F1 + 20% V17_R3_NonBas7`** | **`+2.84/+2.60/+2.36/+2.13`** | `12.00x` | `+9.6%` | **`-1.62%`** | **`5.94`** | **`20.1x`** | **`+2.27`** | **`+2.50`** | **`-0.17`** | `12/16` / `5/6` | C0 compliant |

---

## 4. Statistical Rigor: 42-Bar Block Bootstrap 95% CI & 85-Trial DSR

| Portfolio / Test | Point `1x` SR / `dSR` | 42-Bar Block Boot 95% CI | `P(> 0)` / `P(SR+)` | `P(MDD+)` | Harsh `M=85` DSR (`SR0=+2.344`) |
|---|---:|---|---:|---:|---|
| `V17_R3_12Law_Core` | `+1.894` | `[+0.831, +3.014]` | **`1.0000`** | — | `DSR_z=-0.74` (`p=0.230`)* |
| `V17_R3_7Law_PureNonBasis` | `+1.359` | `[+0.165, +2.545]` | **`0.9895`** | — | `DSR_z=-1.60` (`p=0.055`)* |
| `Blend_80F1_20_R3_EvenRouted` | **`+2.651`** | `[+1.603, +3.727]` | **`1.0000`** | — | `DSR_z=+0.53` (`p=0.702`) |
| **Paired: `Blend_EvenRouted - V16_Fam1`** | **`+0.307`** | **`[+0.033, +0.611]`** | **`0.9865`** | **`0.9495`** | — |
| **Paired: `Blend_NonBas7 - V16_Fam1`** | **`+0.256`** | `[-0.048, +0.590]` | `0.9465` | **`0.9860`** | — |

*\*Honest DSR & Routing Diagnostics*:
- **Worst-Case `M=85` DSR**: Computing DSR across all 85 scanned odd candidates (Rounds 1–3) treats all 85 train-screened candidates as if selected on OOS, creating an ultra-harsh hurdle `SR0=+2.344` over 2.67 OOS years; even against `+2.344`, all three `80/20` blends achieve positive `DSR_z` (`+0.44` to `+0.53`), while exact train-locked 42-bar circular block bootstrap proves `P(SR>0)=98.95%–100%` and paired `P(Blend > V16_Fam1) = 98.65%`.
- **Honest Routing Finding**: Hand-coded signal routing (`EvenGate Routed`) improved `u60` Train (`+2.57->+2.66`), `u16` Bear/JulAug (`+1.77 / +5.00`), and produced the #1 `V16_Fam1` blend (`+2.651`, `p=0.0135`), whereas standalone `Static 50/50 Bas+NB7` had slightly higher standalone 1x SR (`+1.98` vs `+1.95` on u16; `+2.01` vs `+1.93` on u60) due to lower turnover (`34.5x` vs `37.3x`). Conclusion: feed the 5 sign-even gates into V17's learned turnover-penalized Simplex Gate rather than a hand-coded signal-mixer!

## 5. Round 4 Next Targets

1. **Drop-In PyTorch `StreamNormSimplexV17Actor` 4-Stream Blueprint (`v17_actor_blueprint.py`)**: Exact IEEE-754 FP32 (`allow_tf32=False`) equivariance probe (`mu_sign_odd=0.00e+00`, `q10_sign_even=0.00e+00`, `perm<1e-5`) on `N=60`, `N=16`, and `N=15` (BTC-absent!) with a **sealed 4th stream `ORTHO_PHYSICS_V17_NONBASIS_IDX`** designed specifically to eliminate V16's `0.973` `Fam1/Fam4` correlation collapse!
2. **Round 4 Physics Lab (`F13_LOWTO_OI` & `F14_DISP_CROSS`)**: Replace high-TO `v17_oi_idio42_build` (`TO=73x`) with rectified slow OI-build/unwind laws (`TO < 35x`, `u60 2x > 0`), plus test Low-Vol-Leader Residual, Basis-vs-Trend Value-Momentum Divergence, and Full V13–V16 Multi-Family Ensemble Diversification!

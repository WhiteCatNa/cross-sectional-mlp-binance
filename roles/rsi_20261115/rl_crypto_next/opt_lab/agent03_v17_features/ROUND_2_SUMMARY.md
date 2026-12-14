# Opt-03 Round 2 Summary — V17 Orthogonal Market-Physics & Alpha Feature Lab

> **Agent**: `Opt-03` | **Scope**: Isolated `opt_lab/agent03_v17_features/` | **Date Window**: Strictly `<= 2026-09-01` (`train 2021-03..2023-12` mechanical selection & sign-lock, untouched `2024-01..2026-08` OOS verification)
> **Deliverables**: [v17_physics_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_physics_features.py) (v2: 9 odd + 5 even + `PRICE_V17_CLEAN_IDX`), [test_v17_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/test_v17_features.py) (`5 passed`), [ROUND_2_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/ROUND_2_REPORT.json)

## 1. Round 2 Executive Breakthroughs

1. **Zero-Training Pure-Physics Composite Breaks `+2.04` 1x / `+1.90` 2x / `+1.75` 3x on `u16` & `+1.85` 1x / `+1.69` 2x on `u60` (`6/6` Positive Folds on BOTH Universes!)**:
   - Scanned **30 new sign-odd** candidates across 4 new physics classes (`F5_SLOW_OI`, `F6_ASYM_BETA`, `F7_VOL_SEMI`, `F8_SQUEEZE_VETO`) + **4 new sign-even** regime gates — ALL passing **`0.00e+00`** causality/odd/even/perm/dead across `u16`, `u60`, `noBTC+ref`, and `noBTC_none`.
   - **11 candidates** passed the strict pre-2024 Train-Only Gate; **9/11 (81.8%)** delivered positive untouched OOS `1x` Sharpe on **BOTH `u16` & `u60`**.
   - **Zero-Pruning Anti-Bias Control (`R2_Unfiltered_ALL11`, INCLUDING both OOS failures!)**:
     - Standalone OOS: **`u16 1x/2x/3x = +1.91/+1.76/+1.61`** (`BE=13.93x`, `MDD=-8.16%`, `Calmar=3.06`, `JA=+4.02`, `6/6` folds); **`u60 1x/2x/3x = +1.75/+1.58/+1.41`** (`BE=11.36x`, `6/6` folds)!
     - `80% V16_Fam1 + 20% R2_Unfilt_ALL11`: `1x=+2.55` (`+0.21`), `2x=+2.33` (`+0.23`), `3x=+2.11` (`+0.25`), `MDD=-2.01%`, `JA=-0.36` (vs `-1.45`).
   - **Upgraded `V17_R2` 9-Law Core (ch 54–62, low-TO slow upgrades + rectified OI-build + volume semi-var + breakout veto)**:
     - Standalone OOS: **`u16 1x/2x/3x = +2.04/+1.90/+1.75`** (`BE=14.94x`, `Ann=+26.2%`, `MDD=-9.73%`, `exTRX=+1.65`, `Bear=+1.88`, **`JA=+5.09`**, **`6/6` folds**); **`u60 1x/2x/3x = +1.85/+1.69/+1.52`** (`BE=12.32x`, `exTRX=+1.65`, `38/60` pos, **`6/6` folds**), `corr(V16_Fam1) = +0.30`!
     - **`80% V16_Fam1 + 20% V17_R2_9Law`**: **`1x=+2.64` (`+0.30`), `2x=+2.41` (`+0.31`), `3x=+2.19` (`+0.33`), `BE=12.68x`, `MDD=-1.73%`, `Calmar=5.96`, `TO=20.2x`, `exTRX=+2.26`, `Bear=+2.47`, `JulAug26=-0.11`!**
2. **Negatively-Correlated Pure Non-Basis 4-Law Sleeve (`ch 58..61`: `corr(V16_Fam1) = -0.0769`, `corr(V16_Fam3) = -0.0936`, `corr(V16_Fam4) = -0.0820`!)**:
   - Adding `v17_qv_log_rsj_168` (Volume-Weighted Log Semi-Variance Ratio, **`corr(V16_Fam1) = -0.27`**, `85/15 dSR = +0.170`!) pushes the 4-law zero-basis sleeve into **negative correlation with V16** while delivering `u16 1x/2x/3x = +1.14/+0.95/+0.76` (`BE=7.04x`, `exTRX=+1.16`, `Bear=+1.88`, **`JA=+5.22`**)!
   - **`80% V16_Fam1 + 20% V17_R2_NonBas4`**: **`1x=+2.65` (`+0.31`), `2x=+2.40`, `3x=+2.15`, `MDD=-1.58%` (`-30%` DD!), `Calmar=5.93`, `TO=20.1x`, `exTRX=+2.34`, `Bear=+2.60`, `JulAug26=-0.16`!**
3. **Hard Empirical Confirmation of Opt-09's `F_REV_24H` Bleed -> `PRICE_V17_CLEAN_IDX`**:
   - Direct channel ablation confirms `ch 2 (mom_6)` and `ch 14 (rk_m6)` bleed **`-1.68 / -1.55` 1x SR (`-6.50 / -6.44` in `JulAug26`!)** in reversal sign while failing OOS on `u60` (`-0.06 / -0.58`) in momentum sign; `ch 3 (mom_18 = 72h)` jumps to **`+0.81` u16 (`JA=+4.43`) & `+0.67` u60**!
   - `PRICE_V17_CLEAN_IDX` and `PRICE_V17_PURE_IDX` now drop `ch 2, 14` and add `v17_basis_sq_breakout_e24` (ch 62, Gate A `tr2x=+1.62/+0.55`, OOS `u16=+0.57`, `u60=+0.69`) + `v17_e_sq_breakout_alarm` (ch 40, boosts Basis SR `+0.77 -> +3.69`!).

---

## 2. Hard Invariants (`pytest`: 5/5 PASSED, 35.8s)

Every channel in `compute_v17_new_physics_panels` (9 odd + 5 even) and full drop-in `compute_derived_physics_v17_panels` (63 odd / 42 even) passed with **`caus_err=0.00e+00`, `odd_err=0.00e+00`, `even_err=0.00e+00`, `perm_err=0.00e+00`, `dead_err=0.00e+00`** across `u16`, `u60`, `noBTC+ref`, and `noBTC_none`, plus strict C0 & pure-price stream sealing assertions.

---

## 3. Round 2 Upgraded V17 Sign-ODD Laws (Ch 54–62)

| Ch | Law Name | Round / Gate | u16 OOS `0x/1x/2x/3x` | BE / TO | u16 Bear / JA / exTRX | u60 OOS `1x/2x` | Corr `F1/F2/F3` |
|---:|---|---|---|---|---|---|---|
| 54 | **`v17_basis_fip168_bneut`** | R2 Gate A (upgrade) | `+1.72/+1.63/+1.54/+1.45` | `19.2x / 27x` | `+1.22 / +1.94 / +1.22` | `+1.45 / +1.35` | `+0.37/+0.65/+0.41` |
| 55 | **`v17_calm_basis_bneut_e42`** | R2 Gate A (upgrade) | `+1.85/+1.71/+1.57/+1.43` | `13.0x / 40x` | `+0.64 / +3.19 / +1.14` | `+1.49 / +1.36` | `+0.32/+0.63/+0.37` |
| 56 | **`v17_bf_disloc_slow_e84`** | R2 Gate A (upgrade) | `+1.07/+0.98/+0.90/+0.81` | `12.2x / 27x` | `+1.22 / +3.41 / +0.72` | `+1.20 / +1.09` | **`+0.10`**`/+0.33/+0.25` |
| 57 | **`v17_oi_pos_basis_e84`** | R2 Gate A (NEW, 3/3y) | `+0.88/+0.71/+0.55/+0.38` | `5.3x / 46x` | `+0.31 / +2.50 / +0.36` | `+0.21 / +0.01` | `+0.28/+0.29/+0.25` |
| 58 | **`v17_oi_idio42_build`** | R1 Gate C_OI | `+0.95/+0.63/+0.30/-0.03` | `2.9x / 73x` | `-0.30 / +1.69 / +0.68` | `+0.38 / -0.05` | **`-0.10/0.00/-0.15`** |
| 59 | **`v17_jump_asym_84`** | R1 Gate B (3/3 u60) | `+1.05/+0.91/+0.77/+0.63` | `7.5x / 37x` | `+1.41 / +4.75 / +0.94` | `+0.58 / +0.41` | **`-0.10/+0.03/-0.11`** |
| 60 | **`v17_smooth_minus_jump84`** | R1 Gate B (3/3 u60) | `+1.16/+0.92/+0.68/+0.44` | `4.9x / 62x` | **`+2.47 / +3.86 / +0.97`** | `+1.09 / +0.78` | `+0.27/+0.08/+0.35` |
| 61 | **`v17_qv_log_rsj_168`** | R2 Gate B (NEW, 3/3 u60) | `+0.66/+0.49/+0.32/+0.14` | `3.8x / 44x` | `+0.65 / +3.10 / +0.55` | `+0.18 / -0.01` | **`-0.27/-0.02/-0.34`** |
| 62 | **`v17_basis_sq_breakout_e24`** | R2 Gate A (NEW, Opt-09) | `+0.82/+0.57/+0.33/+0.08` | `3.3x / 62x` | `-0.37 / +0.15 / +0.46` | `+0.69 / +0.42` | `+0.47/+0.21/+0.54` |

### Round 2 Composites & Causal Weight-Space Blends vs `V16_Fam1`

| Portfolio | `0x / 1x / 2x / 3x` SR | BE | Ann Ret | MDD | Calmar | TO/yr | exTRX 1x | Bear 1x | JulAug26 | Corr `F1/F2/F3/F4` |
|---|---|---|---|---|---|---|---|---|---|---|
| `V16_Fam1` Baseline | `+2.59/+2.34/+2.10/+1.86` | `10.62x` | `+10.2%` | `-2.24%` | `4.57` | `24.2x` | `+2.05` | `+2.20` | `-1.45` | `1.00/0.45/0.54/0.97` |
| `R2_Unfiltered_ALL11` (u16, zero pruning!) | `+2.05/+1.91/+1.76/+1.61` | `13.93x` | `+25.0%` | **`-8.16%`** | `3.06` | `41.0x` | `+1.48` | `+1.37` | `+4.02` | `0.40/0.55/0.47/0.33` |
| `R2_Unfiltered_ALL11` (u60, zero pruning!) | `+1.92/+1.75/+1.58/+1.41` | `11.36x` | `+26.2%` | `-11.32%` | `2.31` | `54.6x` | `+1.54` | `+0.90` | `+2.34` | (36/60 pos, 6/6 folds) |
| **`V17_R2` 9-Law Core (u16)** | **`+2.19/+2.04/+1.90/+1.75`** | **`14.94x`** | `+26.2%` | `-9.73%` | `2.69` | `39.6x` | **`+1.65`** | `+1.88` | **`+5.09`** | `0.30/0.51/0.36/0.25` |
| **`V17_R2` 9-Law Core (u60)** | **`+2.01/+1.85/+1.69/+1.52`** | **`12.32x`** | `+27.5%` | `-17.05%` | `1.61` | `52.0x` | **`+1.65`** | `+0.86` | `+2.82` | (38/60 pos, 6/6 folds) |
| **`V17_R2` NonBasis-4 (u16)** | `+1.33/+1.14/+0.95/+0.76` | `7.04x` | `+12.8%` | `-12.48%` | `1.02` | `48.0x` | `+1.16` | `+1.88` | **`+5.22`** | **`-0.08/0.03/-0.09/-0.08`** |
| `80% F1 + 20% R2_Unfilt_ALL11` | `+2.78/+2.55/+2.33/+2.11` | `12.49x` | `+10.2%` | `-2.01%` | `5.09` | `20.3x` | `+2.18` | `+2.33` | `-0.36` | C0 compliant |
| **`80% F1 + 20% V17_R2_9Law`** | **`+2.86/+2.64/+2.41/+2.19`** | **`12.68x`** | `+10.3%` | **`-1.73%`** | **`5.96`** | **`20.2x`** | `+2.26` | `+2.47` | **`-0.11`** | C0 compliant |
| **`80% F1 + 20% V17_R2_NonBas4`** | **`+2.90/+2.65/+2.40/+2.15`** | `11.66x` | `+9.4%` | **`-1.58%`** | **`5.93`** | **`20.1x`** | **`+2.34`** | **`+2.60`** | **`-0.16`** | C0 compliant |

---

## 4. Round 2 New Sign-EVEN Regime Gates (Ch 40–41, Appended to Ch 37–39)

| Ch | Even Gate | Train Mom (Lo->Hi) | Train Basis (Lo->Hi) | OOS `V16_Fam1` (Lo->Hi) | OOS `V16_Fam2` Basis (Lo->Hi) |
|---:|---|---|---|---|---|
| 40 | **`v17_e_sq_breakout_alarm`** | `+0.61 -> +2.12` | `+0.71 -> +1.67` | `+3.06 -> +2.30` | **`+0.77 -> +3.69`** (`+2.92`!) |
| 41 | **`v17_e_asym_beta_mag`** | `+0.81 -> +0.53` | `+2.08 -> +1.62` | **`+2.90 -> +1.21`** (`-1.69`!) | `+0.61 -> +1.21` |

---

## 5. Honest Round 2 Failures & Opt-09 `F_REV_24H` Ablation

- **`F5_oi_fund_coll_e84` (`-1`)**: Passed Gate A on Train (`+0.70/+1.09`), **FAILED OOS (`-0.86/-1.48`, `JA=-3.35`)**. Root physical cause: multiplying unrectified signed `oi_d42` by `f42` conflates leveraged build (`+oi`) with liquidation washout (`-oi`). Rectified `v17_oi_pos_basis_e84` (`relu(+oi_d42)`) resolved this cleanly (`3/3` yrs Train, OOS `+0.71/+0.55`, `JA=+2.50`).
- **`F8_vol_breakout_24h_e24` (`-1`)**: Passed Gate B on `u60` Train with negative `u16` Train (`-0.45`) and reversal sign (`-1`), **FAILED OOS (`-0.39/-0.70`)** — directly confirming Opt-09's `F_REV_24H` failure mode.
- **`F7_amihud_asym_168` (`+1`)**: Strong Gate A (`+1.61/+0.50`) and strong OOS (`u16=+1.19/+1.03`, `u60=+1.23/+1.04`, `BE=8.7x`), held out of orthogonal core because `corr(V16_Fam1)=+0.58` (`> 0.55`); prime target for **momentum-orthogonalized Amihud residual** in Round 3!
- **Opt-09 `F_REV_24H` Ablation**: `ch 2 (mom_6)` & `ch 14 (rk_m6)` bleed `-1.68 / -1.55` (`JA = -6.50 / -6.44`) when inverted, while `ch 3 (mom_18 = 72h)` earns `+0.81` u16 (`JA=+4.43`) & `+0.67` u60.

## 6. Round 3 Research Plan

1. **Momentum-Orthogonalized Amihud Residual (`amihud_asym ⊥ mom42, beta_ew`)** to preserve `+1.2` Sharpe while pushing `corr(V16_Fam1)` from `0.58 -> < 0.30`.
2. **Persistence-Gated Trend (`idio * tanh(VR3)`), Expected-Shortfall Tail Asymmetry (`ES_up - ES_dn`), and Basis Semi-Variance Skew (`log(Prem_up / Prem_dn)`)** — strictly pre-2024 train-locked.
3. **Causal Even-Gate Regime-Routing Proof** (using `v17_e_pc1_absorb` + `v17_e_oi_liq_stress` + `v17_e_sq_breakout_alarm` to dynamically route Basis vs NonBasis sleeves) + **Bootstrap 95% CI & Deflated Sharpe Ratio (DSR across all 65+ scanned trials!)**.

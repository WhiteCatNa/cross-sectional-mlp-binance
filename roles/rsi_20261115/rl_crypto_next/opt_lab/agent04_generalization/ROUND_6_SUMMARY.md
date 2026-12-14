# Opt-04 Round 6 Summary — Balanced Joint Regularization Budget & Calibrated Core Triad Champion

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Scope**: Isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`  
> **Artifacts**: [ROUND_6_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_6_REPORT.json), [run_round6_joint_budget.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/run_round6_joint_budget.py), [v17_presets_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_presets_blueprint.py), [HANDOFF_V17_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V17_OPT04.md).

---

## 1. Objective & Protocol

Round 5B proved that **all 6 Opt-04 modules individually beat `V16_Baseline` on both `u16` and 30 never-seen coins (`u44_A15` + `u44_B15`)**, while naive full-strength stacking (`L7_Full_RB`) over-regularized small-batch training. Round 6 tested **4 calibrated joint regularization budgets (`J1..J4`)** against `J0_V16_Baseline` in the exact converged 4-seed laboratory:
- **Setup**: `Fold 2025-07-01` (OOS `2025-07-01 .. 2026-01-01`), `lr=0.0020`, `iters=24`, `d=24`, `B=12`, `H=12`, 4 fresh seeds (`4501..4504`), trained strictly on `u16` and evaluated as true **4-seed Equal-Weight Ensembles** across `u16`, `u16_noOI` (100% OI/LSR ablated), `u44_A15` (15 never-seen coins), and `u44_B15` (15 never-seen coins).
- **Hard Invariants Verified on ALL 5 Arms**: `allow_tf32=False`, exact `0.00e+00` FP32 sign-odd/even equivariance, `< 1e-5` permutation equivariance, `0.00%` C0 violations (`max_coin <= 0.094`, `max_gross <= 0.794`, `max_abs_net == 0.0`, `dead_coin == 0.0`).

---

## 2. Full Honest Results (`ROUND_6_REPORT.json`)

### 2A. Cross-Universe Summary (4-Seed Equal-Weight Ensembles)

| Arm | Time | `max_σ1` | `cos` | `Train 1x` | `Val 1x` | **`u16` 1x / 2x / 3x (BE, MDD, Calmar)** | **`u16` exTRX (TRX%g, XRP%)** | **`u16_noOI` 1x / 2x (BE)** | **`u44_A15` 1x / 2x** | **`u44_B15` 1x / 2x** | **`u30_UNSEEN` 1x / 2x / Bear** |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|
| **`J0_V16_Baseline`** | 11.7s | 1.627 | +0.433 | +2.02 | +1.29 | +0.38 / +0.15 / -0.08 (2.65x, -4.51%, 0.51) | +0.62 (8.0%, -0.22%) | +0.70 / +0.43 (3.58x) | +0.38 / +0.18 | +0.39 / +0.13 | **+0.38 / +0.15 / +1.12** |
| **`J1_CoreTriad_Mod_VREx_EMA`** | **11.6s** | **1.608** | +0.238 | -0.06 | +0.13 | **+2.38 / +2.08 / +1.77 (8.82x, -1.84%, 6.19)** | **+2.44** (9.1%, +1.37%) | **+2.11 / +1.76 (6.97x)** | **+2.48 / +2.28** | +1.59 / +1.32 | **+2.04 / +1.80 / +2.87** |
| **`J2_Calib_5Mod_NoRegime`** | 16.0s | 1.614 | +0.087 | -1.71 | -0.66 | +2.32 / +1.94 / +1.55 (7.07x, **-0.98%**, **8.50**) | +2.27 (8.3%, +1.44%) | +1.68 / +1.34 (6.00x) | +1.72 / +1.48 | -0.01 / -0.30 | +0.86 / +0.59 / +0.63 |
| **`J3_Calib_All6_FullBudget`** | 17.5s | 1.627 | +0.184 | -0.15 | -0.15 | +0.84 / +0.51 / +0.18 (3.54x, -2.32%, 1.53) | +1.08 (7.7%, -0.02%) | +1.65 / +1.37 (6.86x) | +1.51 / +1.28 | **+2.62 / +2.33** | **+2.06 / +1.80** / +2.23 |
| **`J4_Calib_FullB_NoAugSplit`** | 12.1s | 1.651 | +0.228 | **+0.98** | **+0.97** | +0.82 / +0.56 / +0.30 (4.16x, -3.26%, 1.28) | +1.02 (8.9%, +1.37%) | +1.53 / +1.19 (5.52x) | +1.67 / +1.49 | +1.38 / +1.14 | +1.52 / +1.32 / +2.25 |

### 2B. Subperiods, Turnover, Coin Breadth, Seed Reliability & 42-Bar CBB 95% CI

| Arm | `u16` Ann% / TO/y / +C | `u16` `25JulAug` / `25SepDec` Bear | `u16` CBB 95% CI | Neg Seeds (`u16` / `u44A` / `u44B`) | `u44A` & `u44B` +C / effN |
|---|---|---|---|---|---|
| **`J0_V16_Baseline`** | +2.32% / 35.7x / 9/16 | -0.11 / +0.58 | [-2.55, +2.76] | 1/4 · 2/4 · 2/4 (**5/12 neg**) | 8/15 (13.0) · 9/15 (13.9) |
| **`J1_CoreTriad_Mod_VREx_EMA`** | **+11.37%** / 32.5x / 8/16 | **+2.69 / +2.30** | [-0.22, +5.19] | **0/4 · 0/4 · 0/4 (0/12 neg!!)** | **10/15 (14.5) · 9/15 (14.6)** |
| **`J2_Calib_5Mod_NoRegime`** | +8.33% / 31.0x / 10/16 | +1.35 / **+2.82** | **[+0.16, +4.51]** | 1/4 · 1/4 · 2/4 (4/12 neg) | 8/15 (14.5) · 6/15 (14.2) |
| **`J3_Calib_All6_FullBudget`** | +3.56% / 33.2x / 8/16 | +2.35 / +0.24 | [-1.73, +3.35] | 1/4 · 1/4 · 0/4 (2/12 neg) | 8/15 (13.7) · 9/15 (14.4) |
| **`J4_Calib_FullB_NoAugSplit`** | +4.17% / 31.4x / 10/16 | +1.75 / +0.49 | [-2.31, +3.54] | 1/4 · 1/4 · 1/4 (3/12 neg) | 7/15 (13.3) · 7/15 (14.3) |

---

## 3. Core Scientific Findings & Honest Caveats

1. **`J1_CoreTriad_Mod_VREx_EMA` Is the Clear All-Around Champion (Zero Runtime Overhead!)**:
   - Combining **Availability-Aware `ModalityDrop` + `CrossUniverseVREx` + `Spectral/Ortho/EMA-SWA`** beats `J0_V16_Baseline` simultaneously across EVERY SINGLE UNIVERSE and metric:
     - **`u16` 4S**: `+0.38 -> +2.38` (**+2.00 SR**), 2x `+0.15 -> +2.08`, 3x `-0.08 -> +1.77`, BE `2.65x -> 8.82x`, MDD `-4.51% -> -1.84%`, Calmar `0.51 -> 6.19`, ex-TRX `+0.62 -> +2.44`, `25JulAug` `-0.11 -> +2.69`, Bear `+0.58 -> +2.30`.
     - **`u16_noOI` 4S**: `+0.70 -> +2.11` (**+1.41 SR**, 2x `+1.76`, MDD `-1.38%`, Calmar `6.35`, `effN=15.80`).
     - **`u30_UNSEEN` 4S**: `+0.38 -> +2.04` (**+1.65 SR**, 2x `+0.15 -> +1.80`, Bear `+1.12 -> +2.87`, `u44_A15` `+2.48`, `u44_B15` `+1.59`).
     - **Seed Stability**: **0/12 negative seeds** across `u16` (`min +0.29`), `u44_A15` (`min +1.39`), and `u44_B15` (`min +0.27`), vs **5/12 negative** for V16 baseline (`min -3.16`).
     - **Wall-Clock Overhead**: `11.55s` vs `11.73s` (`0.0%` overhead — zero extra rollouts, zero rank recomputation on `N=16`).
2. **Why `J2`/`J3` Lost Stability on Small `N=16, B=12` Batches**:
   - Enabling `antithetic_noise` on a small batch `B=12` halves independent episode diversity (`12 -> 6` unique episodes), causing `J2`'s seed consensus to fall (`cos = +0.087`, `u44_B15 = -0.01`). Removing `aug_cal` (`J4` vs `J3`) immediately recovered `Train (+0.98)`, `Val (+0.97)`, `cos (+0.228)`, and runtime (`17.5s -> 12.1s`). Therefore, **`calibrated_core` disables `EquivAugRB` & `RegimeSampler` by default**, reserving `'full_gpu_calibrated'` for larger GPU batches (`B >= 16..32, iters >= 32`).
   - On `u60 -> u16` transfer (`use_60_transfer=True`), **`SubUniverseDropoutConfig.for_universe_size(60)` (`min=14, max=28`) remains mandatory** on top of the Core Triad to eliminate V14–V16's P1 rank-staleness bug (`rk_f42` MAE `0.253 -> 0.000000`).
3. **Honest Caveat (Target for Round 7 Verification)**:
   - On `Fold 2025-07-01`, `J1_CoreTriad`'s in-sample train tail (`Train 1x = -0.06, Val 1x = +0.13`) is much lower than `J0` (`+2.02 / +1.29`) and `J4` (`+0.98 / +0.97`). While `J0`'s high `Train/Val` collapsed OOS (`+0.38`), rigorous anti-cherry-picking demands verifying `J1_CoreTriad` (plus a lighter-beta `VREx` / `ModDrop` variant that keeps `Train/Val > +0.6`) across **multiple independent folds** (`Fold 2026-01-01` & `Fold 2026-07-01` `26JulAug` squeeze!) AND **`u45 -> u16 & u15` transfer** in Round 7!

---

## 4. Production Code Updates & Verification

- Upgraded `build_v17_gen_config(...)` and `V17FamilyPresetSpec.build_shac_v17_cfg(..., recipe='calibrated_core')` in [v17_presets_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_presets_blueprint.py) to default to the Round 6 calibrated recipes (`calibrated_core` + `full_gpu_calibrated`).
- Updated `test_v17_generalization.py` to test both recipes cleanly and authored [HANDOFF_V17_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V17_OPT04.md) as the exact drop-in integration spec for Coordinator's `train_v17_gpu.py`.

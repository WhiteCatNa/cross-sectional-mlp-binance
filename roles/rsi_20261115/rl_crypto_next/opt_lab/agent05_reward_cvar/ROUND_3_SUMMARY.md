# Opt-05 Round 3 Summary: V17.5 Scale-Free / Vol-Normalized TO Geometry, 1h SqueezeBrake v2 & Causal Val-Gating

## Executive Takeaways
1. **Discovered & Cured `conv_gate` Exposure-Collapse Reward Hack under FULL Production Projection** (`project_weights_v15_torch` / `project_weights_1h_torch`):
   - Raw unnormalized `|w_ex - w_pr|` in `to_quad`/`to_budget` created a radial shrinkage pull (`w · (w - w_prev) = ||w||^2 (1 - cos theta) > 0`), causing nonlinear actors to hack `conv_gate -> 0.45` (catastrophically collapsing 1h FullProj to `1x = -0.62`, `1/3` folds).
   - Naive gross normalization `w / ||w||_1` fixed `conv_gate` **but introduced a `6.25x` crash-freeze bug**: because vol-targeted portfolios scale `gross ~ 1 / sigma_mkt`, dividing `dw` by `gross` multiplied quadratic TO penalties up to `6x` during market crashes!
   - **Exact Cure (V17.5)** — two mathematically proven, bit-exact `0.00e+00` FP32 sign-even geometries selectable via `V17RewardConfig.to_norm_mode`:
     - **4h Default (`det_vol_util`)**: `|w_ex - w_pr| / max(vol_util, vol_util_pr).detach().clamp(min=0.35)` — 0-homogeneous in `conv_gate` value, **covariant with `1 / sigma_mkt`** (`vol_util == 1.0` in calm AND crash markets -> zero crash-freeze bug!), and crisp diagonal per-coin smoothing gradients!
     - **1h Default (`l2_cs_tan`)**: $C^\infty$ smooth L2-Cauchy-Schwarz tangent rotation `w / sqrt(n_alive * sum(w^2))` — exact `0.0000` Euler radial `conv_gate` gradient (`test_scale_free_to_guard_immune_to_conv_gate_shrinkage`), zero L1 `sign(w_j)` kinks!
2. **Tightened 1h SqueezeBrake v2 (`compute_1h_squeeze_trigger_v2_torch`)**: raised thresholds to `vr_gate_lo=1.72, vr_crash_lo=1.85, mom6_thresh=0.65, sq_thresh=0.45`, slashing off-rebalance any-coin false firing from **`28.3% -> 9.3%` (-67%)** with `0.00e+00` FP32 sign-even invariance.
3. **Audited & Fixed 4 Defects in R6 Validation Seed-Gating (`v17_val_gating.py`)**:
   - Proved on REAL frozen GPU checkpoints that R6's negative-Sharpe risk-seeking bug (`d(mu/sigma)/dsigma > 0` when `mu < 0`) was exposed on **13/20 V15 folds, 19/20 V16 folds, and 15/15 1h Mode B folds**, AND caught a hidden **hardcoded 4h `BARS_PER_YEAR=2190` bug** inside `models_v14_gpu.compute_eb_condrg_fold_weights` that caused 1h Mode B (`L~4380`) to overestimate window length as `2.0 yr` instead of `0.5 yr` (4x overconfident EB weights!).

---

## Quantitative Results (Strictly Purged `<= 2026-09-01`, ZERO Lockbox Access)

### 1. 4h ALL-6-Fold Full Production Projection (`project_weights_v15_torch`, Nonlinear Odd-MLP)
| Config | Pos 1x / 2x | Odd Err | 1x SR | 2x SR | 3x SR | BE | Ann Ret | Raw / VM MDD | VM Calmar | TO | ExKurt (L4 / R4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V15_FullProj_OddMLP` | 6/6, 5/6 | `0.0e+00` | `+1.27` | `+0.94` | `+0.62` | `5.4x` | `+11.4%` | `-4.21% / -4.21%` | `2.71` | `58.8x` | `15.9 (4.8 / 14.1)` |
| **`V17.5_4h_Default`** | **5/6, 5/6** | **`0.0e+00`** | **`+1.75`** | **`+1.57`** | **`+1.39`** | **`10.4x`** | **`+18.2%`** | `-5.37% / -4.83%` | **`3.65`** | **`38.0x`** | **`10.4 (4.2 / 9.2)`** |

- **4h Wins 5/6 folds** (`2024-01: +3.49 vs +2.19`, `2025-01: +1.98 vs +1.63`, `2025-07: +0.87 vs +0.20`, `2026-01: +2.07 vs +1.84`, `2026-07: +2.12 vs +0.58`; single flat fold `2024-07: -0.06 vs +1.17`, where `ExK` still dropped `46.0 -> 27.1`).
- **4h 3-Fold Constant-Vol Linear Val (`verify_v17p4_locked_defaults.py`)**: **`V17.5_4h_Default`** (`t4=2.26 > 1.0`) strictly dominates V15 Baseline: `1x +1.51->+1.56`, `2x +1.28->+1.42`, `3x +1.05->+1.28`, `BE 9.0x->12.8x`, `Ret +21.3%->+23.3%`, **`vmMDD -6.76%->-6.40%`**, **`vmCalmar 3.06->3.38`**, **`vmUlcer 2.84%->2.74%`**, `TO 63.7x->45.0x`, `ExK 17.5->16.9`!

### 2. 1h 3-Fold Full Production Projection (`project_weights_1h_torch` + SqueezeBrake v2)
| Config | Pos 1x / 2x | Brake Fire | 1x SR | 2x SR | 3x SR | BE | Ann Ret | Raw / VM MDD | VM Calmar | VM Ulcer | TO | L4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ModeB_1h_BrakeV1` | 3/3, 1/3 | `28.3%` | `+0.81` | `-0.19` | `-1.19` | `2.2x` | `+6.9%` | `-5.00% / -5.00%` | `1.88` | `2.85%` | `154.3x` | `14.0` |
| **`V17.5_1h_BrakeV2`** | **3/3, 3/3** | **`9.3%`** | **`+1.72`** | **`+1.19`** | **`+0.66`** | **`4.4x`** | **`+16.4%`** | **`-4.67% / -3.61%`** | **`3.91`** | **`1.93%`** | **`107.9x`** | **`12.0`** |

- **3/3 Clean Sweep** on every fold (`2024-01: +1.60/+1.06 vs +0.22/-1.35`, `2024-07: +2.35/+1.91 vs +1.91/+1.28`, `2025-01: +1.21/+0.60 vs +0.31/-0.49`)!

### 3. Strictly Causal Prior-Fold Val-Gating on 11 REAL Frozen GPU Checkpoints (`Folds 1..5`, `<= 2026-09-01`)
| Group (Folds 1..5 OOS) | Neg-SR2 Bug Folds | `R6_J` (1x / 2x / vmMDD / N_eff) | **`V17_J` (1x / 2x / vmMDD / N_eff)** | Delta (`V17 - R6`) |
|---|---:|---:|---:|---:|
| `V15_4h_48S` (4x12S) | `13/20` | `+1.957 / +1.711 / -1.93% / 11.53` | `+1.948 / +1.702 / -1.93% / 11.76` | `-0.009` (parity) |
| **`V16_4h_48S` (4x12S)** | **`19/20`** | `+2.161 / +1.868 / -1.80% / 10.87` | **`+2.180 / +1.885 / -1.79% / 11.41`** | **`+0.019 / +0.017`, beats R6 on 4/4 fams** |
| **`ModeB_1h_18S` (3x6S)** | **`15/15`** | `-1.044 / -2.625 / -6.05% / 5.65` | **`-0.941 / -2.539 / -5.67% / 5.95`** | **`+0.103 / +0.086`, `-38 bps` vmMDD** |
| `H1_Fam1` (6S subset) | `5/5` | `-0.54 / -1.65 / -6.58% / TO 71.1x` | **`-0.36 / -1.44 / -5.81% / TO 68.0x`** | **`+0.18 / +0.21`, `-77 bps` vmMDD** |

---

## Verification, Hygiene & Honest Residual Risks for Round 4
- **Pytest**: **`23/23` PASSED** (including STRICT unrelaxed `tail4_single = 2.26 > 1.0`, `0.00e+00` FP32 sign-even loss on both 4h & 1h actors+critics, `< 1e-6` relative Bellman identity, `0.0000` Euler radial `conv_gate` gradient on 1h, MRAR negative-Sharpe monotonicity, unclamped `-14 sigma` left-tail sensitivity, and 1h EB time-scale fix).
- **Hygiene & Isolation**: `0` forbidden lockbox tokens across all files in `agent05_reward_cvar/`; `0` repo files outside `agent05_reward_cvar/` modified.
- **Residual Risks (Next Round 4 Targets)**:
  1. Single-seed 4h FullProj Fold `2024-07-01` (`-0.06` vs V15 `+1.17`) pushed 6-fold mean `vmMDD` to `-4.83%` vs `-4.21%` — Round 4 will run multi-seed ensemble & diagnose `2024-07-01` + calibrate `for_4h_high_be()` under `det_vol_util`.
  2. Round 4 will run an end-to-end production-architecture (`StreamNormSimplexV15Actor` + `EvenQuantileCritic10V15` and `StreamNorm1HActor` + `CVaR1HCritic`) training micro-benchmark through `v17_shac_adapter.py` verifying post-training `probe_v15_equivariance == 0.00e+00`, critic quantile calibration, and exact wall-clock overhead vs V15.

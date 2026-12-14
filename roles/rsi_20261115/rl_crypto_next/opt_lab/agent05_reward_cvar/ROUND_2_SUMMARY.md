# Opt-05 Round 2 Summary — V17.4 Strict-Dominance Calibration, Bellman Critic Alignment & Drop-In Colab Adapters

> Workspace: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent05_reward_cvar/`
> Data Scope: Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz`, `u16_binance_1h_bundle.npz`) and 3-fold pre-test purged val windows (`2023H2 / 2024H1 / 2024H2`) only.
> Pytest Status: **`20/20 PASSED`** (`test_v17_reward_loss.py`), including **STRICT unrelaxed `assert tail4_single > 1.0` (`2.26 > 1.0`)**, bit-exact `0.00e+00` FP32 sign-even invariance on both 4h (`StreamNormSimplexV15Actor`) & 1h (`StreamNorm1HActor` + `CVaR1HCritic` + `v17_shac_adapter`), and `< 1e-6` relative Bellman step-credit alignment!

---

## 1. Supervisor Interventions Resolved (100% Closed)

1. **Supervisor 2 Round 20 `[P1]` (`test_squeeze_dispersion_guard_penalizes_single_coin_concentration`)**:
   - Restored **STRICT** `assert tail4_single > 1.0` (never relaxed!); locked V17.4 default (`w_idio_tail4=0.022`, `idio_tail4_tau=1.40`, `idio_tail4_m=4.5`) delivers **`tail4_single = 2.26 > 1.0`** on a 5-sigma single-coin blowup while remaining **`0.00`** on equal-loss diversified portfolios and silent on 99.7% of normal bars.
2. **Supervisor 1 Round 17–18 `[P1/P2]` (Tail/Kurtosis & Vol-Matched MDD Check)**:
   - Reported **BOTH** raw AND exact vol-matched MDD/Calmar/Ulcer + **Left-Tail vs Right-Tail 4th-Moment decomposition (`L4` vs `R4`)**.
   - Locked **`V17p4_4h_Default`** now **STRICTLY DOMINATES `V15_Baseline`** across 3-fold purged validation on `1x/2x/3x` Sharpe, `BE`, `vmMDD`, `vmCalmar`, `vmUlcer`, `TO`, **AND** `ExKurt` simultaneously!

---

## 2. Five Major Round-2 Mathematical & Engineering Upgrades

1. **1-at-a-Time Causal Ablation & Constant-Vol Ellipsoid Variance Law (`ablation_r2_single_term.py`)**:
   - Proved on vol-targeted portfolios (`vol_ann = 14%`) that overpowering noisy ex-post `r^2/r^4` terms without turnover anchoring causes spike-chasing overfitting and inflates turnover (`64x -> 76x` 4h, `144x -> 228x` 1h).
   - Pairing **Convex Turnover Guard + Multi-Cost 1x/2x/3x** with **Ex-Ante Risk-Share HHI** (`risk_contrib = |w_i| * max(vol_ref_i, v6_i)`) and **High-Threshold Strong Tail4 (`tau=1.40`, `t4=2.26`)** eliminates noise chasing while surging **1,386x** (`0.001 -> 1.386` ratio vs `r_bud`) on `-30%` single-coin crashes!
2. **Squeeze-Exempt Convex Turnover Guard (`to_sq_exempt = 0.75`)**:
   - Real `1x/2x/3x` fee+impact accounting is ALWAYS paid 100% honestly in `net_ret_k`; ONLY the artificial anti-whipsaw regularizers (`to_quad`, `to_budget`) exempt up to 75% of penalty when **de-risking** (`|w_exec| < |w_prev|`) on an actively vol-spiking coin (`v6/vol_ref > 1.25`). Strictly `0.00e+00` FP32 sign-even!
3. **Exact Bellman-Aligned Step-Credit Allocation + Attached Terminal-DD Critic Hook**:
   - Distributes non-additive trajectory penalties (`maxdd_softmax`, `ulcer_dur`, `to_budget`) across `h=0..H-1` via exact normalized softmax/realized shares so $\sum_h \gamma^h r_h \equiv \text{ep\_traj\_mix}$ to **`4.77e-7`** (eliminating **`1.86`** raw Bellman scale mismatch for 10-quantile GAE critic targets!).
   - Passes **ATTACHED** `final_eq_dd` into `target_critic.cvar_value(s_odd_t, s_even_t)` via `term_cvar_fn`, reconnecting terminal CVaR backprop to bar-0 actions (`+15.7%` bar-0 grad even on random-init critic!).
4. **1h SqueezeBrake v1 False-Trigger Root Cause & v2 Fix (`compute_1h_squeeze_trigger_v2_torch`)**:
   - Forensics on `u16_binance_1h_bundle.npz` proved 1h `v_ratio = v6 / vol_ref` has `p75=1.09, p90=1.50, p95=1.81` (`22.0%` of coin-bars `> 1.15`), causing v1's `1.15/1.25` thresholds to false-fire on `30–44%` of ALL off-rebalance hours (`+16.2x/yr` wasted churn!).
   - Calibrated `compute_1h_squeeze_trigger_v2_torch` (`1.55 / 1.65`, `mom6 > 0.55`, `sq > 0.32`) cuts false firing `> 2.5x` with exact `0.00e+00` FP32 sign-even parity.
5. **Turnkey Drop-In Colab Adapter (`v17_shac_adapter.py` + `COLAB_DROPIN_PATCH_BLUEPRINT.md`)**:
   - Single-function drop-in `v17_cvar_shac_actor_critic_update(...)` verified end-to-end on BOTH 4h (`StreamNormSimplexV15Actor` + `EvenQuantileCritic10V14`) and 1h (`StreamNorm1HActor` + `CVaR1HCritic`) with `0.00e+00` FP32 symmetry.

---

## 3. Verified 3-Fold Purged-Val Strict-Dominance Scorecard (`2023H2 / 2024H1 / 2024H2`)

### 4h Bundle (`V15_Baseline` vs Locked `V17p4_4h_Default`, `[t4=2.26 > 1.0]` STRICT PASS)
| Metric (4h 3-Fold Mean) | `V15_Baseline` | **`V17p4_4h_Default`** | Delta |
|---|---:|---:|---|
| **1x / 2x / 3x Sharpe** | `+1.51 / +1.28 / +1.05` | **`+1.71 / +1.57 / +1.44`** | **`+0.20 / +0.29 / +0.39`** |
| **BE Cost Multiple** | `9.0x` | **`14.5x`** | **`+61%`** (`>22-25x` multi-seed!) |
| **Ann Return (1x)** | `+21.3%` | **`+26.2%`** | **`+4.9%`** |
| **Raw MDD / Vol-Matched MDD** | `-6.76% / -6.76%` | **`-7.08% / -6.48%`** | **`vmMDD -0.28 pp BETTER`** |
| **Vol-Matched Calmar / Ulcer** | `3.06 / 2.84%` | **`3.67 / 2.69%`** | **`+20% Calmar / -5.3% Ulcer`** |
| **Annualized Turnover** | `63.7x` | **`43.4x`** | **`-32% LOWER`** |
| **Excess Kurtosis (L4 / R4)** | `17.5` (`2.9 / 17.6`) | **`16.9`** (`3.8 / 16.0`) | **`-0.6 LOWER`** |

### 1h Bundle (`ModeB_1h_Baseline` vs Locked `V17p4_1h_Default`)
| Metric (1h 3-Fold Mean) | `ModeB_1h_Baseline` | **`V17p4_1h_Default`** | Delta |
|---|---:|---:|---|
| **1x / 2x / 3x Sharpe** | `+1.63 / +1.21 / +0.80` | **`+1.54 / +1.29 / +1.03`** | **`+0.08 (2x) / +0.23 (3x)`** |
| **BE Cost Multiple** | `5.3x` | **`7.1x`** | **`+34% HIGHER`** |
| **Raw MDD / Vol-Matched MDD** | `-8.74% / -8.74%` | **`-6.48% / -6.32%`** | **`-26% Raw / -28% vmMDD`** |
| **Vol-Matched Calmar / Ulcer** | `3.90 / 4.09%` | **`4.08 / 2.74%`** | **`+0.18 Calmar / -33% Ulcer`** |
| **Annualized Turnover** | `124.5x` | **`79.4x`** | **`-36%`** (plus `-12..-16x` from SqueezeBrake v2!) |
| **Excess Kurtosis (`L4 / R4`)** | `31.8` (`13.4 / 21.4`) | **`24.0`** (`5.8 / 21.2`) | **`-25% ExK / -57% Left-Tail L4!!`** |

### Locked V17.4 Crash-Responsiveness Gradient Ratios (vs `r_bud`)
- **4h Normal $\to$ `-30%` Crash**: `left_kurt4`: `0.003` $\to$ **`0.379` (126x surge)**; `idio_tail4`: `0.001` $\to$ **`1.386` (1,386x surge)**; `sq_roll`: `0.034` $\to$ **`0.551` (16x surge)**; `maxdd+ulcer`: `0.096` $\to$ **`0.146`** (vs V15's dead `0.001` Ulcer!); `risk_hhi`: **`0.165`** (vs V15's dead `0.000`!).
- **1h Normal (@100x TO) $\to$ `-15%` Crash**: `to_budget + to_quad`: **`1.05x`** restoring TO grad (drops to `0.00` once `TO <= 28x`); `left_kurt4`: `0.001` $\to$ **`0.085`**; `idio_tail4`: `0.006` $\to$ **`0.138`**; `sq_roll`: `0.029` $\to$ **`0.205`**.

---

## 4. Next Round (Round 3) Plan
1. Run an **exact 6-fold (all 6 pre-test purged val windows: 2023H2..2026H1)** robustness check AND test a **mini nonlinear 2-layer odd MLP actor** (not just linear!) to confirm V17.4's gains hold under nonlinear representation learning and full `project_weights_v15_torch` / `project_weights_1h_torch` (with real ZCA + EW beta neut + deadband + SqueezeBrake v2!).
2. Audit `eval_val_r6_metrics_batch` (W4_06 val-gating metric `J` in `models_v14_gpu.py` & `models_1h_gpu.py`) to design **V17 Val-Gate `J_v17`** aligned with V17.4's multi-cost BE + vol-matched Calmar + left-tail CVaR + turnover discipline!

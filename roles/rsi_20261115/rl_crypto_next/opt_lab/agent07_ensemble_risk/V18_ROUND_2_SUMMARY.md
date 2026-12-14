# Opt-07 V18 Round 2 Summary — Empirical-Bayes Vol Shrinkage, 3-State Dual-EMA Anti-Whipsaw Shield, Multi-Horizon Clustering & Full Institutional Colab Audit Suite

**Execution Mode**: Cloud Rule V4 strictly enforced (`mac_synthetic_only`, `T <= 96, N <= 8`, ZERO local `u16`/`u44`/`u60` historical bundle loads).
**Pytest**: **`9/9 PASS`** (`test_v18_anti_whipsaw_meta.py`).

---

## 1. Key Scientific Discovery & Round 2 Architectural Upgrades

### A. 20-Seed Monte Carlo Catch -> Empirical-Bayes Fast-Vol Shrinkage (Slashed Calm Noise Drag 5x!)
Running our new 20-seed 4-regime synthetic Monte Carlo audit exposed a subtle false-positive drag in V18 Round 1: taking the 4-way maximum `max(sig42, sig_v6, 1.15 * sig_garch, dvol_18)` amplified $\chi^2$ finite-sample spikes from 5-bar GARCH and 9-bar negative semivol, causing `-0.21` SR drag on homoskedastic noise and `-0.72` SR drag on normal `±25%` vol jitter!
- **V18 R2 Fix**:
  - Empirical-Bayes variance shrinkage of demeaned GARCH (`v_garch_eb = (n_eff * v_garch + 3 * sig42^2) / (n_eff + 3)`) and 18-bar downside semivol (`dvol_eb = sqrt((12 * dvol_18^2 + 6 * sig42^2) / 18)`), strictly `0.00e+00` sign-even!
  - Unbiased `garch_mult = 1.00`, flat calm allowance `vol_allowance = 1.35`, acute tail-jump threshold `shock_ratio_th = 1.65`, `shock_slope = 0.70`.
- **Measured 20-Seed Monte Carlo Impact (`T = 84, N = 6`, `max_mult = 1.00`)**:
  - **Homoskedastic Constant Drift**: `mean_sr_delta`: `-0.2122 -> +0.0089` (**`median = 0.0000`**), `max_abs_sr_delta`: `1.5026 -> 0.2253` (**6.7x tighter!**), `mean_mult = 0.9928`, `max_realized_mult = 1.0000`.
  - **Mild ±25% Vol Jitter (No Crisis)**: `mean_v18_sr_delta`: `-0.7184 -> -0.1343` (**5.3x less drag**, `mean_mult = 0.9717`, ZERO positive drift inflation vs naive `2.5x` `+0.1213`).
  - **Calm-to-Surprise-Gap Crash (`-7%` unannounced jump out of quiet vol)**: Raw MDD `-4.689%`, Naive `2.5x` MDD **`-7.708%`** (catastrophic `+64%` leverage blowup!), **V18 R2 MDD `-3.836%`** (`-18%` better than raw, **`+3.87%` better than `2.5x`**).
  - **3x Crisis Vol + Acute Tail Jump**: Raw MDD `-4.639%` (`exK4h = 14.12`) -> **V18 R2 MDD `-2.223%`** (**`-52%` MDD cut**, `exK4h = 11.69`).

### B. 3-State Exogenous Base-Equity Dual-EMA + Multi-Bar Confirmation Anti-Whipsaw Shield
Upgraded single-bar `eq_base < ema_eq_base` to a strictly causal, exact `0.00e+00` sign-even 3-state machine (`dd_eq_fast_hl=4.0`, `dd_eq_ema_hl=18.0`, `dd_confirm_bars=3`, `dd_strict_bear_freeze=True`):
- **State 2 (Active Bear / Dead-Cat Lull)**: strict zero-expansion freeze (`cap_up = m_prev`) — ZERO buying into falling knives or calm bear lulls.
- **State 1 (Early Stabilization: `0 < recov_streak < 3`)**: cautious cap at `max(m_prev, dd_recovery_floor)` — blocks 1–2 bar short-covering fakeouts from triggering full re-risking.
- **State 0 (Normal or `>= 3`-Bar Confirmed Recovery)**: full smooth unlock to `max_mult` (ZERO cash-lock ratchet!).
- **Double-Fakeout Choppy-Bear Stress (`T = 96, N = 8`)**:
  - Raw MDD `-14.371%`, Naive `2.5x` MDD `-10.169%`, V18 R1 Single-EMA `-6.054%` (`fakeout_peak_mult = 0.3932`), **V18 R2 Dual-EMA `-5.915%`** (**`fakeout_peak_mult = 0.3500`**, ZERO fakeout whipsaw, cleanly recovers to **`m = 0.9237` in State 0**!).

### C. Multi-Horizon Clustering (`cov_windows=(252, 336, 448)`) + Causal L1 Meta-Inertia (`alloc_l1_db=0.04`)
- Averages Ledoit-Wolf Ward clusters across 42d / 56d / 75d horizons to eliminate single-window cluster jumps across `u16` & `u44`.
- Causal L1 allocation inertia deadband suppresses micro-churn (`mean_bar_meta_l1_to: 0.00548 -> 0.004992` on tiny test, exact `0.00e+00` sign-odd & family-order invariant).
- Fixed `_precomputed_eff` cache key in `run_colab_v18_benchmark` to `(use_canon, eff_lag, lim_net_brake)` -> **verified `0.00e+00` standalone-vs-cached bit-parity** for `ExactZC_0000` (`MaxNet = 1.86e-09`) and `Lag3`!

### D. Institutional Colab Audit Suite Ready for `Opt-16` (`colab_bench_spec.json`, `v18_round2_eb_dualema`)
- **11 pre-registered candidates** (incl. direct R1-compat A/B control, `ExactZC_0000`, `Lag3`, `ZeroSRPrior`, `Canon`, `NoSoftRP`, `NoChopFreeze`) + **10-point Flat-Plateau Sensitivity Grid** (all folded into 252-split CSCV/PBO!) + **Institutional Stress Suite** (6HY + 3 ChopBear windows + `+4h/+8h` Latency + full N-coin LOCO + 10-gen LOGO) on top 4 models across both `u16` and `u44`.

---

## 2. Exact Verified Invariants (`V18_ROUND_2_REPORT.json`)
- Multi-Horizon Causal Prefix Error (`< t0`): **`0.00e+00`**
- Shield Causal Prefix Error (`< t0`): **`0.00e+00`**
- Multi-Horizon FP32 Sign-Odd Error: **`0.00e+00`**
- Shield FP32 Sign-Odd Error: **`0.00e+00`**
- `ExactZC_0000` Standalone vs Cached Parity: **`0.00e+00`** (`MaxNet = 1.86e-09`)

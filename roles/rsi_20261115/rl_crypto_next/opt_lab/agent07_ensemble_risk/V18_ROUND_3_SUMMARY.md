# Opt-07 V18 Round 3 Summary — Closed-Form Effective-N Diversification Floor, Crowding Squeeze Dampener & End-to-End Smoke-Verified Colab CPU Runner

**Execution Mode**: Cloud Rule V4 strictly enforced (`mac_synthetic_only`, `T <= 96, N <= 8`, ZERO local `u16`/`u44`/`u60` historical bundle loads).
**Pytest**: **`12/12 PASS`** (`test_v18_anti_whipsaw_meta.py`, `10.32s`).

---

## 1. Round 3 Anti-Overfit Innovations

### A. Closed-Form Orthogonal Effective-N Family Diversification Floor (`min_eff_fam_ratio`)
Prevents single-family concentration collapse on unseen regimes (`u16` & `u44`) without iterative solver drift:
- Exploits exact orthogonality $(a - u_{\text{act}}) \perp u_{\text{act}}$ on the active family simplex:
  $$1 - \lambda = \sqrt{\frac{\frac{1}{N_{\min}} - \frac{1}{M_{\text{act}}}}{\|a\|_2^2 - \frac{1}{M_{\text{act}}}}}, \qquad a^* = u_{\text{act}} + (1 - \lambda)(a - u_{\text{act}})$$
- **Verified Exact Properties**:
  - Skewed 6-family stress (`50%` floor -> target `N_eff >= 3.0`): unconstrained `1.88` -> floored mean `4.17`, **`min_bar_eff_n = 3.0000` exact**.
  - Exact `0.00e+00` causal prefix, `< t-1` lag, FP32 sign-odd, and family-key-order invariance.
  - Inactive (`lambda = 0`) whenever allocation is already well-diversified.

### B. Causal Portfolio-vs-Diagonal Crowding / Squeeze-Divergence Dampener (`crowd_th=1.35, crowd_slope=0.45`)
Detects anti-hedged short-squeeze / liquidation crowding where realized portfolio volatility (`sig_garch_raw`) surges far above diagonal idiosyncratic coin volatility $\sqrt{\sum_i w_{t,i}^2 v_{6,t,i}^2} \cdot \sqrt{2190}$:
- Smooth $C^1$ rational scale-down factor $d_{\text{crowd}} = 1 / (1 + \text{crowd\_slope} \cdot \max(0, \text{crowd}_t - \text{crowd\_th})) \in (0, 1]$.
- **Verified Metrics (`V18_ROUND_3_REPORT.json`)**:
  - Exact `0.00e+00` causal prefix, `0.00e+00` FP32 sign-odd, `0.00e+00` coin-permutation error.
  - **Zero calm drag**: `calm_mean_d_crowd = 1.0000`; activates immediately (`squeeze_min_d_crowd = 0.4331`) on synchronous anti-hedged squeezes.
  - **20-Seed Monte Carlo Zero Static-Drift Audit (`T=84, N=6`)**:
    - Homoskedastic: `mean_sr_delta = +0.0103`, **`median = 0.0000`**, `mean_mult = 0.9928`, `max_realized_mult = 1.0000`.
    - Calm-to-Surprise-Gap Crash: Raw `-4.689%`, Naive `2.5x` `-7.708%`, **V18 R3 `-3.816%`**.
    - 3x Crisis + Tail Jump: Raw `-4.639%` (`exK=14.12`) -> **V18 R3 `-2.210%` (`-52%` MDD, `exK=11.93`)**.

### C. End-to-End Dry-Run Smoke Verification of `run_colab_v18_benchmark` (Caught & Fixed 3 Real Runner Bugs Before Colab Launch!)
Built `test_v18_r3_colab_runner_end_to_end_tiny_smoke` running the actual `run_colab_v18_benchmark` entrypoint on a tiny synthetic `T=64, N=8` bundle (`< 1s`), catching and fixing **3 critical Colab runner bugs** before `Opt-16` runs:
1. Fixed canonical metric key extraction from `eval_crypto_weight_matrix` (`cost1.sharpe_4h`, `cost2.sharpe_4h`, `stress_and_breadth.sharpe_4h_3x`, `cost1.mdd_pct`, `cost1.calmar`, `subperiods_6.26JulAug.sharpe_4h_1x`).
2. Replaced `eval_crypto_weight_matrix` calls on short subwindows (`24H1..26JulAug` & 3 ChopBear windows — which would throw `IndexError` on `REFITS`) with direct canonical 1x/2x net-return-series slicing (`_compute_net_return_series`).
3. Added adaptive CSCV block guard (`10` blocks / `252` exact splits on real `u16` & `u44` bundles; `4` blocks on short synthetic smoke bundles).

---

## 2. Final Smoke-Verified Colab CPU Spec (`colab_bench_spec.json`, `v18_round3_crowddef_effn`)
- **12 pre-registered candidates** (incl. `V18_PreReg_MultiHorizon_EffN25_CrowdDef_ScaleDown1p00_C0`, `V18_PreReg_MultiHorizon_SoftRP_ScaleDown1p00_DualEMA_C0`, `V18_R1_Compat`, `Bounded1p15`, `ExactZC_0000`, `Lag3`, `ZeroSRPrior`, `Canon`, `NoSoftRP`, `NoChopFreeze`) + **10-point Flat-Plateau Grid** + **5 Institutional Stress Audits** (`6HY + 3 ChopBear + +4h/+8h Latency + full N-coin LOCO + 10-gen LOGO`) + **252-split CSCV/PBO** + **Real-Bundle Static-Drift Audit** across both `u16` and `u44`.

# Opt-07 V18 Round 1 Summary — Anti-Overfit Pivot: Strictly Scale-Down-Only Anti-Whipsaw Meta-Allocation & Smooth Multi-Gamma Soft-RP

**Execution Mode**: Cloud Rule V4 strictly enforced (`mac_synthetic_only`, `T <= 96, N <= 8`, `0.226s` runtime, ZERO local `u16`/`u44`/`u60` historical bundle loads).
**Backward Compatibility**: `prereg_meta_opt.py` & `test_prereg_meta_opt.py` (Rounds 1–4) kept 100% untouched. All V18 code lives in `v18_anti_whipsaw_meta.py`, `test_v18_anti_whipsaw_meta.py`, and `colab_bench_spec.json`.

---

## 1. Anti-Overfit Architectural Pivot (What Was Eliminated vs. Built)

| Legacy Anti-Pattern (Eliminated) | V18 Replacement (`v18_anti_whipsaw_meta.py`) |
|---|---|
| Pro-cyclical `2.0x–2.5x` leverage chasing during calm vol | **Strictly Scale-Down-Only (`max_mult = 1.00`, hard guardrail raising `ValueError` if `> 1.15`)** |
| Sharp `u16`-tuned nonlinear polynomial exponent (`k = 1.8`) | **Smooth $C^1$ rational tail-shock brake** `1 / (1 + shock_slope * max(0, g_ratio - shock_ratio_th))` |
| Single-gamma Soft-RP peak fragility (`gamma = 0.50`) | **Smooth Multi-Gamma Soft-RP** averaged across `vol_gammas = (0.35, 0.50, 0.65)` with `rp_clip = (0.40, 2.50)` |
| Hardcoded `u16` absolute deadband (`0.005`) | **`n_alive`-portable relative deadband** `db_t = deadband_rel * g_ref / n_alive` + relative share cap `2.0 / n_alive` (seamless `u16` & `u44`) |
| Naive drawdown freeze ratchets / dead-cat-bounce scale-up | **Exogenous Base-Equity (`eq_base`) Anti-Whipsaw Drawdown Shield**: demeaned GARCH + 18-bar downside semivol + self-calibrated baseline vol + choppy-bear gate blocking upward scaling while `dd_norm > th` and `eq_base < ema(eq_base)` (non-ratcheting `dd_recovery_floor`) |
| Single-beta Sharpe selection (`sr_beta = 0.30`) | **Plateau-averaged gentle Sharpe prior** `sr_betas = (0.15, 0.30)` + strict `< t - 1` (`lag >= 2`) Ledoit-Wolf Ward clustering + zero-SR control (`sr_betas = (0.0,)`) |

---

## 2. Verified Mathematical Invariants & Synthetic Stress Results (`T <= 96, N <= 8`)

Pytest: **`6/6 PASS`** (`test_v18_anti_whipsaw_meta.py`, `2.35s` total).

### A. Exact Invariants
- Causal Prefix Invariance (`< t0`): **`0.00e+00`** (both meta and shield across `max_mult=1.00`, `1.15`, `ExactZC=0.0000`)
- Strict Meta-Return Lag Invariance (`lag=2`: `< t - 1`, `lag=3`: `< t - 2`): **`0.00e+00`**
- Exact FP32 Sign-Odd Equivariance (`w(-X) == -w(X)`): **`0.00e+00`**
- Coin-Permutation Equivariance: **`0.00e+00`** (`< 1e-5` gate)
- Family-Key-Order Invariance: **`0.00e+00`**
- Hard C0 Compliance: `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05` (and exact `0.0000` tier), `dead_coin == 0.0`, `pre_oos == 0.0`

### B. Synthetic 5-Phase Choppy-Bear Dead-Cat-Bounce Stress (`T = 96, N = 8`)
- Raw Unshielded MDD: **`-18.950%`**
- Naive `2.5x` Vol-Chasing Overlay MDD: **`-13.471%`** (`dead_cat_turnover = 0.1029` whipping up into crash leg 2)
- **V18 Anti-Whipsaw Shield MDD**: **`-7.445%`** (`dead_cat_max_mult = 0.35`, **`dead_cat_turnover = 0.0000`**)
- True Recovery Unlock (Phase 5): cleanly recovers to **`m = 0.6474`** (zero cash-lock ratchet!)

### C. Zero Static-Drift Amplification Audit (`verify_zero_static_drift_amplification`)
- **Homoskedastic Constant-Drift**: `raw_sr = 5.8838 -> shield_sr = 5.8838`, **`sr_amplification_delta = 0.0000`**, `mean_mult = 0.9413`, `max_realized_mult = 0.9495`, MDD `-1.21% -> -1.10%`.
- **Stochastic-Vol + Tail-Jump Constant-Drift**: `raw_mdd = -7.71% -> shield_mdd = -3.31%` (**`-57%` MDD cut**), `raw_exk4h = 41.44 -> shield_exk4h = 22.67` (**`-45%` kurtosis cut**), `max_realized_mult = 1.0000`.

---

## 3. Colab CPU Handoff Ready for `Opt-16` (`colab_bench_spec.json`)

- **Spec**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/colab_bench_spec.json`
- **Universes**: `u16` (all 40 V7–V16 checkpoints) and `u44` (generic `**/*_oos.npz` loader)
- **Pre-Registered Candidates (10 total, including ablations)**:
  1. `V18_PreReg_StrongDD_SoftRP_Unscaled_C0` (`1.0x` unscaled baseline)
  2. `V18_PreReg_StrongDD_SoftRP_ScaleDown1p00_AntiWhipsaw_C0` (flagship `max_mult=1.00`)
  3. `V18_PreReg_StrongDD_SoftRP_ScaleDown1p00_StrictTail_C0` (tighter rational tail brake)
  4. `V18_PreReg_StrongDD_SoftRP_Bounded1p15_AntiWhipsaw_C0` (ultra-bounded `1.15x`)
  5. `V18_PreReg_StrongDD_SoftRP_ScaleDown1p00_ExactZC_0000` (exact `MaxNet = 0.0000`)
  6. `V18_PreReg_StrongDD_SoftRP_ScaleDown1p00_Lag3_C0` (`lag = 3`, `< t - 2` robustness)
  7. `V18_PreReg_ZeroSRPrior_SoftRP_ScaleDown1p00_C0` (`sr_betas = [0.0]`, zero Sharpe selection control)
  8. `V18_PreReg_Canon_SoftRP_ScaleDown1p00_C0` (canonical val-gated loader)
  9. `V18_Ablation_NoSoftRP_ScaleDown1p00_C0` (isolates Soft-RP contribution)
  10. `V18_Ablation_NoChopFreeze_ScaleDown1p00_C0` (isolates Anti-Whipsaw DD gate)
- **Colab Commands**:
  - `u16`: `PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.v18_anti_whipsaw_meta --spec roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/colab_bench_spec.json --universe u16`
  - `u44`: `PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.v18_anti_whipsaw_meta --spec roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/colab_bench_spec.json --universe u44`

---

## 4. Planned V18 Round 2 Upgrades (Starting Immediately)

1. **Multi-Stage Recovery Confirmation (`ema_fast >= ema_slow` + `confirm_bars`)** to defeat **double-fakeout dead-cat bounces** where a brief 2-bar spike transiently pierces `ema_eq_base`.
2. **Multi-Horizon Family-Allocation Ensemble (`cov_windows=(252, 336, 448)`) + Causal Meta-Allocation L1 Inertia Deadband** to kill single-window clustering fragility and reduce family-churn drag on `u44`.
3. **Institutional Colab Audit Extensions in `colab_bench_spec.json`**: flat-plateau sensitivity sweep, 10-gen LOGO, coin-LOCO, `+4h/+8h` execution latency stress, choppy-bear subperiod diagnostics, and exact standalone-vs-cached bit-parity for `ExactZC_0000`.
4. **20-Seed Synthetic Monte Carlo Static-Drift Audit** (`T <= 96, N <= 8`, `< 1.5s` on Mac) verifying zero systematic drift Sharpe inflation across homoskedastic, GARCH-vol, and jump-diffusion markets.

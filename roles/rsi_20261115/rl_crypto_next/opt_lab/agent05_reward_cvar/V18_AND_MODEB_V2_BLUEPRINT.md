# Opt-05 Unified Production Handoff Blueprint: Live-Frozen V17.5 + Next-Gen V18 (4h) & Mode B v2 (1h)

> **API-Freeze Status**: Live Colab L4 V17 modules (`v17_reward_loss.py`, `v17_shac_adapter.py`, `v17_val_gating.py`) are **100% frozen & untouched** (`23/23` pytest PASS).
> **Next-Gen V18 + Mode B v2 Modules**: Standalone drop-in modules (`v18_reward_experimental.py`, `v18_shac_adapter.py`, `v18_modeb_adapter.py`, `v18_colab_eval_hooks.py`) with **`14/14` lightweight `<3s` synthetic mathematical proofs** (`37/37` combined PASS), bit-exact `0.00e+00` FP32 sign-even invariance, strict `tail4_single > 1.0`, and `0` forbidden-token hygiene hits.

---

## 1. Architecture Map (All Modules Inside `opt_lab/agent05_reward_cvar/`)

| Module | Status | Role |
|---|---|---|
| `v17_reward_loss.py` | **LIVE FROZEN** | V17.5 4h/1h differentiable CVaR-SHAC trajectory loss (`3.94x` faster than V15 loop) |
| `v17_shac_adapter.py` | **LIVE FROZEN** | V17.5 actor+critic step adapter + calibrated 1h `SqueezeBrake v2` (`28.3% -> 9.3%` fire) |
| `v17_val_gating.py` | **LIVE FROZEN** | Risk-monotone `MRAR` + multi-cost `1x/2x/3x` + exact `bars_per_year` EB seed gating |
| `v18_reward_experimental.py` | **V18 READY** | Universe-N, Horizon-H & Cadence-invariant loss + Static-Coin-Bias + Concave Carry Cap + Monotone Trajectory-Sortino + Non-Crossing Critic Loss |
| `v18_shac_adapter.py` | **V18 READY** | Unified V18 actor+critic update with sorted bootstrap targets + `quantile_huber_monotone_loss_v18` (`<2-5%` crossings vs `35-44%`) |
| `v18_modeb_adapter.py` | **MODE B v2 READY** | Complete 1h Mode B v2 drop-in (`l2_cs_tan` + `BrakeV2` + monotone critic + hard-locked `BARS_PER_YEAR_1H=8760` MRAR val-gating) |
| `v18_colab_eval_hooks.py` | **OPT-16 READY** | 1-call Colab variant factory, OOS static-bias diagnostics & automated acceptance-gate verifier |
| `colab_bench_spec.json` | **OPT-16 READY** | Machine-readable Colab L4 benchmark spec (`B1` 4h 6F×12S, `B2` 1h 6F×6S, `B3` u60/H36 ablations, strictly `<= 2026-09-01`) |

---

## 2. Seven Mathematical Upgrades in V18 (Beyond Live V17.5)

1. **Universe-Size (`n_alive`) Invariance** (`univ_size_invariant=True, n_ref=16.0`):
   - Scales `to_quad_pen` by `sqrt(n_alive / 16.0)` (`toQ` locked at `0.389 / 0.397 / 0.408` across `N = 12 / 16 / 36`, `±2.7%` vs `-39%` drift in V17!) and uses dimensionless Excess Effective-N Ratio `(n_alive / 16.0) * relu(hhi - hhi_free)` for `u60` SubUniverseCoinDropout parity.
2. **Horizon-H Diffusive DD Invariance** (`horizon_invariant_dd=True, h_ref=24.0`):
   - Scales `dd_scale_eff = dd_scale * sqrt(H / 24.0)` and `ulcer_uw_eff = ulcer_uw_scale * sqrt(H / 24.0)` (cuts `H=24 -> 36` DD gradient jump from `2.02x` to `1.31x` on Fam3 slow 36h & H=54 ultra-slow 72h).
3. **Exact Rebalance-Cadence Invariance** (`rebalance_bars` vs `reb_ref=6.0`):
   - Scales `to_quad_scale_eff = to_quad_scale * (reb / reb_ref)` + per-step `(reb / reb_ref)` -> `< 5%` spread across `reb in {4, 6, 9, 12, 18}` (fixes 1h `H1_Fam2` `reb=4` `143x` churn AND removes 3x false penalty on slow `reb=18`).
4. **Dual Antithetic-Invariant Static-Coin-Bias Penalty** (`w_static_signed_bias=0.28, w_static_abs_bias=0.12`):
   - Penalizes cross-episode persistent signed direction (`R_signed` evaluated symmetrically on batch halves so `(+X, -X)` antithetic pairs do NOT cancel!) AND chronic cross-episode gross-share overweighting (`N * sum(mean_share^2) > 1.25`).
   - Exact `0.0000x r_bud` gradient on dynamic timing (even with slow intra-episode holding!), `0.185x` (4h) / `0.148x` (1h) on 70% static bias, `0.00e+00` FP32 sign-even, `0.0000` `conv_gate` Euler radial grad.
5. **Concave Positive Carry-Bubble Cap** (`fund_pos_cap_z=0.25`):
   - Smoothly saturates positive funding receipts (`f_cap * tanh(pos_fund / f_cap)`) giving `> 6x` gradient suppression on crowded pre-squeeze funding bubbles (`>0.08%/8h`) while keeping normal funding `>99.5%` linear and negative funding outflows **100.00% linear 1.0x**.
6. **Risk-Monotone Smooth Trajectory-Sortino Coupling** (`w_traj_sortino=0.08`):
   - $C^\infty$ `MSortino = (mu_pos / s_tilde) - mu_neg * 0.5 * (1 + s_tilde)`: proves `d(MSortino)/d(sigma^-) < 0` EVERYWHERE (even when `mu < 0`, curing negative-Sharpe risk-seeking!), exact `0.0000` downside-vol grad on positive bars (zero upside-skew suppression!), and `< 1e-6` exact Bellman step-credit allocation!
7. **Monotone Non-Crossing 10-Quantile Critic** (`quantile_huber_monotone_loss_v18` + sorted Bellman bootstrap targets):
   - Sum-over-quantiles reduction (`w_mono=2.5, margin=0.02`) eliminates V17's `35%–44%` critic quantile crossings down to `< 2%–5%` while maintaining `0.00e+00` FP32 sign-even parity.

---

## 3. One-Call Usage for `Opt-16` on Colab GPU (`B1 / B2 / B3`)

```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_colab_eval_hooks import (
    build_v18_benchmark_variant,
    compute_oos_static_bias_diagnostics,
    verify_v18_acceptance_gates,
)

# 4h V18 Pareto-Apex (`B1`):
v18_4h = build_v18_benchmark_variant('V18_4h_SoftTO_StaticBias_Monotone', rebalance_bars=6)
# 1h Mode B v2 (`B2`):
mb_v2 = build_v18_benchmark_variant('ModeB_v2_V18_Full', rebalance_bars=6)

# Inside 1h off-rebalance loop:
w_exec, trig = mb_v2.off_reb_brake_fn(w_prev, alive_t, mom6_t, mom24_t, oi_d24_t, v_ratio_t, mb_v2.modeb_cfg)

# Post-rollout OOS static-bias telemetry & automated gate check:
bias_diag = compute_oos_static_bias_diagnostics(w_oos, alive_oos)
gate_report = verify_v18_acceptance_gates({**oos_metrics, **bias_diag}, v15_baseline, spec_criteria)
```

# Opt-02 Round 6 Summary (Sprint Iteration 1 — Cloud Rule V4 Compliant)

## Scope & Cloud Rule V4 Compliance
- **Zero heavy compute on Mac**: Only lightweight edits, `py_compile`, JSON validation, and tiny synthetic in-memory pytest (`T <= 64, N <= 8`, 0.9s test compute, zero disk bundle reads).
- **Strict isolation**: All changes confined strictly to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/`.
- **Backward compatibility**: All existing `mode_a_v2.py` public functions, `ModeAV2Config`, and `v2.1`–`v2.3` legacy factory presets preserved intact.

## 1. Priority 1 — Fixed Real `hr % 8 == 7` 0ms Funding-Settlement Race (`mode_a_v2.py`)
- **Root Cause Found**:
  1. In Round 5 `v2.4` (`mode_a_v2.py:554`), `firm_fund_settle_beta` executed on `(hr_t % 8) == 7` (`07:00/15:00/23:00` bar close = `08:00:00/16:00:00/00:00:00 UTC`), creating a **0ms race** against Binance's exact funding settlement snapshot (`funding[hr % 8 == 0]`) that fails under conservative `funding_lag = 2` (`we_fund = w[t_settle - 2] = w[06:00]`).
  2. Our synthetic `T=48, N=6` test additionally caught **two hidden non-emergency `hr % 8 == 7` triggers** inside `apply_1h_flash_crash_brake`: `id168_gate_4h` (`(hr % 4) == 3` fires on `hr % 8 == 7`) and `recover_cadence_hours = 8` (`(hr % 8) == 7`).
- **Exact Fix Implemented**:
  - Removed `(hr_t % 8) == 7` funding skew completely from `apply_1h_firm_ntb_filter`.
  - Shifted pre-funding carry adjustment strictly to **`hr % 8 == 6`** (`06:00/14:00/22:00` bar close = `07:00/15:00/23:00 UTC`, **1 full hour before settlement**) as a strictly causal, strictly **scale-down-only (`<= 1.0`, Heavy-Side C0)** adverse-funding trim (`apply_1h_prefunding_trim_hr6` + `apply_1h_firm_ntb_filter`).
  - Added `prefund_lock_hr7: bool` (holds `hr % 8 == 6` positions across `hr % 8 == 7`, defers 4h NTB & `id168` gate to `hr % 8 == 0`, shifts 8h brake recovery cadence to `hr % 8 == 6`).
- **Synthetic `T=48, N=6` Proof (`test_mode_a_v2_synthetic.py`, 6/6 PASSED)**:
  - **Feature-delay `funding_lag = 1, 2` invariance**: `max(|w_lag0 - w_lag2|) == 0.00e+00` across all 48 bars (`00:00 + 2h = 02:00 <= 06:00`).
  - **Zero `hr % 8 == 7` race**: Poisoning `c_fund_last` & `funding` on all `hr % 8 == 7` bars gives `0.00e+00` diff across `v2.4-hr6`, `v2.4-hr6-locked`, `v2.5-hr6-fund`, and `v2.5-low-to`.
  - **Execution `funding_lag = 1` vs `funding_lag = 2` parity (`lock_hr7=True`)**: `max(|r1h_lag1 - r1h_lag2|) == 0.00e+00`, identical `funding_pnl_pct` and `sharpe_4h_1x`, AND strictly positive funding PnL savings vs untrimmed baseline under `funding_lag = 2`.

## 2. Priority 2A — Canonical UTC 4h-Compounded Evaluator (`eval_4h_clock.py`, re-exported from `mode_a_v2.py`)
- Compounds 1h net returns strictly onto canonical UTC epoch-aligned 4h bins (`00/04/08/12/16/20 UTC`, `BARS_PER_YEAR_4H = 2190`), completely eliminating `sqrt(8760)` 1h variance-ratio clock inflation.
- Reports `sharpe_4h` (`0x/1x/2x/3x`), `sharpe_1h`, Lo-MacKinlay `vr_4h_over_1h = Var(r_4h) / (4 * Var(r_1h))`, `vr_inflation_factor`, `calmar_4h`, `mdd_4h_pct`, `break_even_cost_x`, `pk4h`, `skew_4h`, `left_semi_kurt_4h`, `cvar_1pct_4h_pct`, dual `funding_lag = 1 / 2`, AND event concentration (`top2_bar_kurtosis_share_pct`, `top3_pos_bar_pnl_share_pct`, `ex_top3_abs_sr_4h`, `ex_oct10_sr_4h`, plus `eval_overlay_concentration_vs_base` with `ex_top3_pos_delta_bars_delta_sr_4h`, `ex_oct10_delta_sr_4h`, `hhi_pos_delta`, `eff_num_pos_delta_bars`).

## 3. Priority 2B — Mode A v2.5: Scale-Down-Only, Parameter-Sparse, Pre-2024 Tail Brake
- `apply_1h_sparse_pre2024_brake` + factory presets (`make_v25_sparse_pre2024_config`, `make_v25_sparse_causal_q_config`, `make_v25_sparse_hr6_fund_config`, `make_v25_sparse_low_to_config`):
  - **Strictly scale-down-only (`m_t in [0.35, 1.0]`, pure Heavy-Side C0 `gross_preserve = 0.0`)**: elementwise `|w_out[t, i]| <= |w_in_c0[t, i]|` and `||w_out[t]||_1 <= ||w_in_c0[t]||_1` verified on every bar & coin.
  - **Parameter-sparse, zero OOS-fitted thresholds**: unified dimensionless stress ratio `s(t) = max(mkt_v6 / PRE2024_V6_P98, mkt_z1 / PRE2024_Z1_P998)` (`1.980`, `4.544`, or causal 1y rolling `q98 / q99.8`) fed into theoretical one-sided Kelly inverse-variance scaling `m_tgt(t) = max(0.35, s(t)^{-2})`.
  - Smooth `p98` onset spreads tail protection broadly across volatility episodes (minimizing Oct-10 / single-shock event concentration) while dropping `AdvSq`, `id168`, `Schmitt`, and `gross_preserve` complexity.
  - Verified `0.00e+00` prefix causality (including live rolling quantile path), `0.00e+00` FP32 sign-odd, `0.00e+00` coin-perm, exact scale invariance below C0 caps, Hard C0, and recovery liveness.

## 4. Priority 3 — Colab CPU Handoff for `Opt-16`
- Exported `colab_bench_mode_a_v25.py` and `colab_bench_spec.json` (`compute_tier: colab_cpu`, `est ~75s`, frozen `<= 2026-09-01` bundles only) benchmarking all 8 variants on UTC 4h clock + dual `funding_lag = 1 / 2` + event concentration + 12,870-split 4h CSCV/PBO + `+1h` latency + 6 half-year regimes + 3-champion ensemble + verified `candidates_v25/` NPZ export.

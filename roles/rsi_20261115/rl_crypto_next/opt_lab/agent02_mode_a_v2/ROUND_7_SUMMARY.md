# Opt-02 Round 7 Summary (Supervisor-1 & Supervisor-2 P2 Fixes + Stress Hardening)

## 1. Supervisor-1 & Supervisor-2 `[P2]` Fixes in `colab_bench_spec.json` — Verified Against `Opt-16`!
- Fixed all 8 `allowed_inputs_only` paths to exact canonical repo-root paths:
  - `checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz`
  - `checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz`
  - `checkpoints/rl_crypto_next/v16/...` & `checkpoints/rl_crypto_next/v15/...`
- Removed literal `"forbidden_paths"` deny-list array (which tripped `Opt-16`'s date-ceiling scanner) and replaced with `"data_ceiling": "<= 2026-09-01"`.
- Added `Opt-16` registry metadata (`spec_version`, `owner`, `module`, `runner_module`, `benchmarks`).
- **Direct Self-Test Against `Opt-16` Validators (PASSED 100%)**:
  - `audit_spec_data_firewall`: `ok=True`, `issues=[]`
  - `_extract_spec_symbol_refs` + `_resolve_dotted_ref`: **11/11** module & factory symbols resolved cleanly
  - `_extract_cpu_cli_commands(cuda_available=False)`: **1/1** CPU benchmark command (`mode_a_v25_utc4h_and_lag2_benchmark`)
  - Every `allowed_inputs_only` file verified on disk AND passed `validate_arcname(..., include_data=True)`!

## 2. Mode A v2.4-hr6 & v2.5 Hardening (`mode_a_v2.py` + `colab_bench_mode_a_v25.py`)
- **Dollar-Neutral Scale-Down Trim on `hr % 8 == 6`**:
  - Enforces `net_lim = min(abs(L0 - S0), max_net)` via Heavy-Side C0 (`gross_preserve = 0.0`) inside both `apply_1h_prefunding_trim_hr6` and `apply_1h_firm_ntb_filter`.
  - Eliminates unwanted short-beta net drift when trimming positive-funding longs before settlement, preserves exact `0.00e+00` FP32 sign-odd & coin-perm equivariance, and guarantees exact `w(2w) == 2*w(w)` scale invariance below C0 caps!
- **NaN / Inf / Zero-Vol Resilience**:
  - Hardened `project_c0_hybrid_np`, `compute_causal_market_vol_ratio`, `compute_causal_market_1h_shock`, `compute_causal_relative_coin_vol`, and `compute_causal_normalized_funding` against non-finite inputs and zero `vol_ref`.
- **New Ultra-Low-Concentration Continuous Pareto Sibling (`make_v25_sparse_continuous_p95_config`)**:
  - Pre-2024 `PRE2024_V6_P95 = 1.70`, gentle Kelly exponent `sparse_power = 1.5`, floor `0.45`, pure Heavy-Side C0 (`gross_preserve = 0.0`), zero NTB churn -> lets Colab CPU benchmark the complete pre-2024 onset curve (`p95=1.70` vs `p98=1.98` vs `p99=2.333` vs causal rolling `q98`) for event concentration (`hhi_pos_delta`, `eff_num_pos_delta_bars`, `ex_top3_pos_delta_bars_delta_sr_4h`, `ex_oct10_delta_sr_4h`).

## 3. Expanded Fast Synthetic Verification (`test_mode_a_v2_synthetic.py`, Cloud Rule V4 Compliant)
- **9/9 PASSED** (`T <= 64, N <= 8`, ~0.8s test compute, zero disk bundle reads):
  - Added `test_dollar_neutral_scale_invariance_with_hr6_funding_t48_n6` (exact `1x vs 2x` invariance + zero net-drift on `hr%8==6`).
  - Added `test_delisting_relisting_double_crash_and_nan_stress_t64_n8` (coin delisting right across `hr=6->7`, relisting, double crash cascade, funding sign-flip storm, NaN/zero-vol injection -> `0.00e+00` sign-odd/perm, Hard C0, recovery liveness).
  - Added `test_v25_p95_continuous_broader_activation_than_p99_t64_n8` (broader smooth activation, strictly scale-down-only `<= 1.0`).

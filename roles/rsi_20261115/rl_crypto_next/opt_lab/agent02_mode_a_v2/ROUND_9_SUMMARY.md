# Opt-02 Round 9 Summary (Strict `funding_lag=2` Audit Alignment + Honest UTC 4h DSR & 7d Block Bootstrap)

## 1. Strict `funding_lag = 2` Audit Alignment in `colab_bench_mode_a_v25.py`
- Caught and fixed an evaluation mismatch in `colab_bench_mode_a_v25.py`: previously CSCV/PBO and event concentration used `ev_l1` (`funding_lag=1`) while the headline scoreboard used `ev_l2` (`funding_lag=2`).
- Aligned ALL statistical audits (`scoreboard`, 12,870-split `cscv_pbo_4h`, `conc_vs_c0`/`conc_vs_raw`, `dsr_4h_lag2`, `bootstrap_7d_delta_sr4_vs_c0_lag2`, 6 half-year regimes, `+1h` latency stress) strictly to conservative **`funding_lag = 2`** UTC 4h compounded returns.
- Hardened candidate `.npz` timestamp serialization to pandas-version-independent `datetime64[ns]` -> `int64`.

## 2. Honest UTC 4h-Clock Statistical Significance Helpers (`eval_4h_clock.py`, re-exported from `mode_a_v2.py`)
- Added `deflated_sharpe_ratio_4h(r_4h, n_trials=20)` (skew & Pearson-kurtosis adjusted Bailey-LdP DSR strictly on canonical UTC 4h compounded returns, zero 1h VR inflation).
- Added `paired_block_bootstrap_delta_sr_4h(r4_base, r4_cand, block_bars_4h=42, n_boot=1000)` (7-day circular block bootstrap strictly on canonical UTC 4h returns at `sqrt(2190)`).
- Registered both in `colab_bench_spec.json` (`14/14` Opt-16 symbol refs verified).

## 3. Verification (Cloud Rule V4 Compliant — Zero Heavy Mac Compute)
- `py_compile`: PASS across all 4 Python modules.
- `Opt-16` validators (`audit_spec_data_firewall`, `_resolve_dotted_ref`, `_extract_cpu_cli_commands`, `validate_arcname`): **ALL PASS (14/14 refs, 0 firewall issues, 1 CPU cmd)**.
- `test_mode_a_v2_synthetic.py` (`T <= 64, N <= 8`, zero disk reads): **14/14 PASSED in 2.45s** (~0.7s test compute).

# Opt-01 Round 9 Summary (Sprint Cycle 4 — Opt-16 CPU-Tier Fix, Dual Funding-Lag2 & Risk-Monotone Smooth Trajectory-Sortino)

- **Status**: `COMPLETED_VERIFIED_CLOUD_RULE_V4_COMPLIANT` (`py_compile` PASS across all `.py`, `test_mode_b_v24_fast.py`: **`14/14 PASSED`**, `0` warnings, `FORBIDDEN_HITS: 0`, zero heavy local Mac compute).

## Key Upgrades Landed (Strictly Inside `opt_lab/agent01_1h_lowto/`)
1. **Critical `Opt-16` CPU-Safety Fix in `colab_bench_spec.json` (`v3`)**:
   - Caught by reading `agent16_colab_cpu_bench_runner/remote_optlab_suite.py::_extract_cpu_cli_commands`: `opt01_gpu_l4_mode_b_v24_assemble_all5` previously carried `compute_tier="colab_cpu_or_gpu"`, which would execute on Colab CPU before L4 training and fail with `FileNotFoundError`.
   - Upgraded to `compute_tier="colab_l4_gpu"`, explicit `"requires_gpu": true`, and `"depends_on": [fam0..fam4]`, plus explicit `"requires_gpu"` flags on all 8 jobs.
   - Directly unit-tested against `Opt-16`'s real `_extract_cpu_cli_commands`: `cuda_available=False` yields ONLY `['opt01_cpu_v24_defensive_mtf_and_utc4h_audit']`, while `cuda_available=True` yields all 7 non-pytest jobs!
2. **Dual `funding_lag = 1 / 2` Zero-Race Audit & Lo-MacKinlay Variance Ratio (`eval_1h_v24_metrics.py`)**:
   - Added strictly additive fields under `utc_4h_compounded` (`vr_4h_over_1h`, `funding_lag2_4h_1x`, `funding_lag_delta_sr_4h`, `funding_hr7_delta_l1_mean`) with zero changes to any existing key cross-checked by `Opt-16`.
   - Proved in synthetic tests: `hr%8==6`-locked portfolios get exact `0.0` `funding_lag_delta_sr_4h` and `0.0` `funding_hr7_delta_l1_mean`, while a synthetic `hr%8==7` funding-race strategy immediately diverges (`> 1.0` SR gap).
3. **Risk-Monotone Smooth Trajectory-Sortino Coupling (`mode_b_v2_module.py`)**:
   - Implemented `compute_smooth_trajectory_sortino_1h_v2` ($\text{MSortino}_b = \operatorname{relu}(\mu_b)/\tilde{s}_b - \operatorname{relu}(-\mu_b)(1+\tilde{s}_b)/2$, $\tilde{s}_b = \sqrt{s_0^2 + \operatorname{mean}(\operatorname{relu}(-r_h)^2)}/s_0 \ge 1$) wired into `compute_attached_trajectory_penalties_1h_v2` (`w_traj_sortino=0.08, s0=0.70` in `with_v24_upgrades` & `Fam5`; default `0.0` and omitted from v2.2/v2.3 `to_dict()`).
   - Verified: strictly negative downside-vol gradient on BOTH $\mu > 0$ AND $\mu < 0$, exact `0.0` upside-volatility suppression, `0.00e+00` FP32 sign-even invariance, and `< 1e-5` exact Bellman step-credit conservation.
4. **Expanded Fast Synthetic Verification (`test_mode_b_v24_fast.py`)**:
   - Added 3 new synthetic tests (`14/14 PASSED`, all `T <= 64, N <= 6`, zero real bundle reads).

# Opt-04 Round 16 Summary — `LossWeightedEMAAveragerV18` & Complete `B1..B5` Colab Runner

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Compliance**: 100% Cloud Rule V4 compliant (`12/12` pure synthetic tests `T<=48, N<=8` in `3.26s`, zero `.npz` loads on Mac), 100% Live V17 API-Freeze compliant (frozen V17 modules untouched), `CLEAN_ZERO_FORBIDDEN_MATCHES`.  
> **Artifacts**: [v18_domain_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v18_domain_generalization.py), [colab_run_opt04_benchmarks.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py), [test_v18_and_r9_tiny.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v18_and_r9_tiny.py).

---

## 1. Round 16 Deliverables

1. **`LossWeightedEMAAveragerV18` (`v18_domain_generalization.py`)**:
   - Bounded invariance-weighted late-tail weight averager (`start_frac=0.65`, weights bounded in `[0.35, 1.50]`) that gently downweights noisy outlier-batch iterates (`aux_invariance_score > ema_score`) while preserving **exact `0.00e+00` FP32 equivariance** after averaging.
2. **Direct `B5` Colab Execution Path (`colab_run_opt04_benchmarks.py`)**:
   - Added `_run_b5_causal_ood_guard_on_checkpoints` (`--bench B5` / `--bench all`) running `CausalOODCoinExposureGuard.apply_np` on V16/V17 checkpoints strictly on Colab (`<= 2026-09-01`), verified inside `--synthetic-smoke` (`b5_calm_identity_err == 0.0`).
3. **Verification**:
   - `py_compile` across ALL `agent04_generalization/*.py`: **PASSED**.
   - `pytest -v test_v18_and_r9_tiny.py`: **`12/12` PASSED in `3.26s`** (`T<=48, N<=8` pure synthetic).
   - Lockbox & audit token scan: **`CLEAN_ZERO_FORBIDDEN_MATCHES`**.

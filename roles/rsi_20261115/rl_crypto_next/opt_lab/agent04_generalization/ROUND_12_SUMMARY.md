# Opt-04 Round 12 Summary — Funding/Basis Domain-Shift Guard, Colab CLI Runner (`Opt-16`) & V18 Handoff

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Compliance**: 100% Cloud Rule V4 compliant (`7/7` pure synthetic tests `T<=48, N<=8` in `1.84s`, zero `.npz` loads on Mac), 100% Live V17 API-Freeze compliant (frozen V17 modules untouched), `CLEAN_ZERO_FORBIDDEN_MATCHES`.  
> **Artifacts**: [v18_domain_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v18_domain_generalization.py), [colab_run_opt04_benchmarks.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py), [HANDOFF_V18_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V18_OPT04.md), [colab_bench_spec.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_bench_spec.json), [test_v18_and_r9_tiny.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v18_and_r9_tiny.py).

---

## 1. Round 12 Deliverables

1. **`FundingAndBasisDomainShiftGuard` (`v18_domain_generalization.py`)**:
   - Coherently scales raw Carry/Basis odd signals `(20, 21, 22, 23, 27, 28)`, step `funding_t`, and sign-even `f_abs` (`se[:, :, 10]`) by per-episode positive scalar `c ~ LogUniform(0.65, 1.50)` while leaving cross-sectional Carry ranks `(24, 25, 29, 42, 43, 45)` **100.0% untouched** (`0.00e+00` bit-identity when inactive; `0.00e+00` FP32 sign-odd/even equivariant; zero host sync).
   - Integrated directly into `V18DomainGenConfig` & `V18DomainGenCoordinator`.
2. **One-Command Colab L4/T4 Benchmark Runner (`colab_run_opt04_benchmarks.py`)**:
   - Hard **Cloud Rule V4 safety guard**: refuses real bundle execution without CUDA (unless `--allow-cpu-colab`), while `--synthetic-smoke` verifies all B1/B3/B4 code paths on tiny synthetic tensors (`T=48, N=8, B=4`, `< 1s`).
   - Ready for `Opt-16` to execute `B1` (`DG-ValGate v2` on V16/V17 checkpoints) & `B3` (CUDA `recompute_base_ranks_batched` speedup) immediately on Colab.
3. **Complete Drop-In Spec (`HANDOFF_V18_OPT04.md`)**:
   - Exact integration code for V17.1 zero-retrain post-train `DG-ValGate v2` + `Cluster-Aligned Model Soup`, full 5-component V18 DomainGen architecture, and exact `Opt-16` Colab CLI commands.

---

## 2. Verification Summary

- `py_compile`: **PASSED** on all 4 Python files.
- `pytest -v test_v18_and_r9_tiny.py`: **7/7 PASSED in 1.84s** (including `--synthetic-smoke` CLI validation with `b3_max_fp32_err == 0.0`).
- Lockbox & audit hygiene: **`CLEAN_ZERO_FORBIDDEN_MATCHES`**.

# Opt-04 Round 15 Summary — `CausalOODCoinExposureGuard` & Full Sprint Integrity Audit

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Compliance**: 100% Cloud Rule V4 compliant (`11/11` pure synthetic tests `T<=48, N<=8` in `5.15s`, zero `.npz` loads on Mac), 100% Live V17 API-Freeze compliant (SHA-256 checksums locked below), `CLEAN_ZERO_FORBIDDEN_MATCHES`.  
> **Artifacts**: [v18_domain_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v18_domain_generalization.py), [colab_bench_spec.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_bench_spec.json), [HANDOFF_V18_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V18_OPT04.md), [test_v18_and_r9_tiny.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v18_and_r9_tiny.py).

---

## 1. Round 15 New Capability: `CausalOODCoinExposureGuard`

- Added **Pillar 7 (`CausalOODCoinExposureGuard`)** in `v18_domain_generalization.py` (with both differentiable `apply_torch` and zero-retrain inference `apply_np` wrappers, wired into `V18DomainGenConfig` / `V18DomainGenCoordinator`):
  - Computes strictly sign-even, coin-permutation-equivariant OOD stress from cross-sectional relative vol (`vol_ref / median_alive(vol_ref) > 1.80`), short-term vol bursts (`v_ratio > 1.60`), and blind-OI/LSR telemetry multiplier (`1 + 0.75 * blind`).
  - Preserves **exact `0.00e+00` bit-identity on calm bars**, smooth bounded damping (`min_damp = 0.35`), **exact `0.00e+00` FP32 sign-odd & coin-permutation equivariance**, and **exact dollar-neutral zero-centering** (`|sum(w)| < 1e-6`).
- Registered `OPT04_COLAB_B5_CAUSAL_OOD_EXPOSURE_GUARD` inside `colab_bench_spec.json` (`5` total Colab L4/T4 benchmarks queued for `Opt-16`) and updated `HANDOFF_V18_OPT04.md`.

---

## 2. Full Sprint Integrity & Hygiene Audit (`Rounds 10–15`)

- **`py_compile` across ALL `agent04_generalization/*.py`**: **PASSED**.
- **Frozen Live V17 API SHA-256 Lock**:
  - `v17_generalization.py`: `d1d6491a47d2f5496b930b67d0f3edc29a1063998b2f24648da9ba6890aa8b06`
  - `v17_trainer_hook.py`: `a36dc0b5256d48f28bd35eb108122b733fd83cdde0c9f54abe4e7bd4337816b0`
  - `v17_presets_blueprint.py`: `61373c916a4467365a852e60aa9ae368a0de9fab9c4b6fbda44bd336d6603df2`
- **Tiny Synthetic Test Suite (`test_v18_and_r9_tiny.py`)**: **`11/11` PASSED in `5.15s`** (including live 67-odd/42-even `EquivariantV17GrandActor` parity, adversarial dead-coin/zero-weight edge cases, and `colab_run_opt04_benchmarks.py --synthetic-smoke`).
- **Lockbox & Audit Token Scan**: **`CLEAN_ZERO_FORBIDDEN_MATCHES`**.

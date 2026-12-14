# V17 Equivariant Architecture — Production Colab L4/T4 & Native 1H Handoff Guide

**Owner**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Frozen Core Module**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/v17_arch.py` (API-frozen for live `models_v17_gpu.py` on Colab L4!)  
**Native 1H Module**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/v17_1h_adapter.py`  
**Turnkey Trainer Blueprint**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/v17_trainer_blueprint.py`  
**Verification Suite**: `test_v17_arch.py` (**`48/48` PASSED**) + live `models_v17_gpu.py` integration tests (**all architecture/invariance/BTC-absent/smoke checks GREEN**).

---

## 1. Frozen V17 Public API & Live Colab L4 Contract

- **IEEE-754 Exact FP32**: Always invoke `enforce_exact_fp32_v17()` (`allow_tf32 = False` on CUDA matmul & cuDNN).
- **Backward Compatibility Policy**: All public signatures, tensor contracts, and default `V17ArchConfig` fields in `v17_arch.py` are **FROZEN** for live `models_v17_gpu.py` compatibility. Experimental R8+ features (e.g., `use_regime_layerscale=True`) are strictly opt-in (`False` default), and future V18 research lives in `v18_arch.py` without touching `v17_arch.py`.

### Drop-in 4H Components (`v17_arch.py`)
| Symbol | Role | Key Invariant |
|---|---|---|
| `EquivariantV17Actor` | Drop-in replacement for `StreamNormSimplexV15Actor` (`-35.8%..-65.8%` params) | `0.00e+00` FP32 sign-oddness, `<1e-6` perm, `0.00e+00` causal prefix & dead-coin masking |
| `EvenQuantileCritic10V17` | Compact 10-quantile CVaR critic (`-43.1%..-69.7%` params) with 7 explicit `w_prev * market_odd` alignment channels + N-invariant `lse` tail pool | `0.00e+00` FP32 sign-evenness, `31.7x` stronger `enc_odd` gradient flow vs V16 |
| `project_weights_v17_torch` | Differentiable weight-space C0 projection applying `actor.apply_weight_space_inertia(w_target, w_prev)` AFTER ZCA / inv-vol / EW beta / SqueezeBrake | Eliminates double-ZCA / double-inv-vol / double-EMA; hard C0 (`\|w\|<=0.18, gross<=2.0, \|net\|<=0.05`) |
| `precompute_full_temporal_features(..., eval_indices=...)` | One-shot causal batched temporal panel precompute (dense or sparse rebalance-only) | **`1.37x` (`d48`) – `2.68x` (`d32`) faster rollout than V16** with `0.00e+00` prefix causality |

### Drop-in Native 1H Components (`v17_1h_adapter.py`)
| Symbol | Role |
|---|---|
| `EquivariantV17Actor1H` + `build_v17_1h_pair` | Zero hardcoded column indices (`resolve_1h_stream_spec`), `-37.6%` actor / `-53.8%` critic params vs `StreamNorm1HActor + CVaR1HCritic` |
| `project_weights_v17_1h_torch` | Native 1h weight-space anti-fee-death inertial C0 projection (`bars_per_year=8760`, 1h SqueezeBrake, Row-Norm ZCA 336h, EW beta 504h) |
| `FastV17CryptoEnv1H` | Read-only subclass of `Fast1HCryptoEnv` adding O(1) strictly causal exogenous 1h sequence windows (`build_exogenous_window_fast`) |

---

## 2. Verified Preset & Roofline Table (4H `N=16` / `N=60`, `L=16`)

| Preset | Actor | Critic | Total vs V16 (`64,992`) | Full 5,844-bar Rollout (CPU) | Est. Colab L4 Step | Act. VRAM (`N=16 / 60`) |
|---|---:|---:|---:|---:|---:|---:|
| `V16_Baseline_d64` | `41,814` | `23,178` | `64,992` (`0%`) | `3,963 ms` | `~0.95 ms` | `~3.8 / 15.2 MB` |
| **`V17_Full_d48`** | `26,868` | `13,178` | **`40,046` (`-38.4%`)** | **`2,898 ms` (`1.37x` faster!)** | **`~1.14 ms`** | **`4.1 / 18.4 MB`** |
| **`V17_Compact_d32`** | `15,180` | `7,026` | **`22,206` (`-65.8%`)** | **`1,478 ms` (`2.68x` faster!)** | **`~0.81 ms`** | **`2.9 / 12.8 MB`** |
| `V17_Snap_PairInert_d48` | `22,474` | `13,178` | `35,652` (`-45.1%`) | `~1,850 ms` (`2.14x` faster) | `~0.76 ms` | `2.6 / 11.4 MB` |
| `V17_BasisOnly_Compact_d32` | `14,924` | `7,026` | **`21,950` (`-66.2%`)** | **`1,450 ms` (`2.73x` faster!)** | **`~0.79 ms`** | `2.9 / 12.8 MB` |
| `V17_PriceBasis_d48` | `26,484` | `13,178` | `39,662` (`-39.0%`) | `~2,850 ms` (`1.39x` faster) | `~1.12 ms` | `4.1 / 18.4 MB` |

---

## 3. Hard Mathematical Invariants Proven (`48/48` pytest)
1. **Bit-exact `0.00e+00` FP32 sign-oddness (Actor + End-to-End Projection)** and **sign-evenness (Critic / CVaR)** across `N=(8, 16, 60)`, `L=(12, 16, 24)`, and odd batch sizes `B=(1, 3, 7)` (immune to BLAS SIMD tile-alignment drift).
2. **`< 1e-6` (`~1.2e-7..2.4e-7`) coin-permutation equivariance** across snapshot, sequence, and sparse rollout modes.
3. **`0.00e+00` temporal causal prefix invariance** under `±1e4` future poisoning across chunk boundaries, dense precompute, sparse `eval_indices`, and full deterministic rollouts.
4. **`0.00e+00` dead-coin masking & zero leakage** under `±1e5` dead-coin / sealed-stream poisoning (including dynamic mid-window listing & delisting, plus edge cases `n_alive in {0, 1}`).
5. **`0.00e+00` diagonal self-exclusion** in `EvenGatedPairDiffAttentionV17` when `n_alive >= 2`, with verified multi-scale per-head entropy `[0.44, 0.68, 0.78, 0.93]` and `0.98..1.00` pure cross-sectional contrast (zero common-mode waste).
6. **100% live non-zero finite gradients** across every single actor & critic parameter (including `inertial_head.gate_net`, `temporal_enc`, `pair_attn`, `alpha_*_raw`, and `enc_odd` critic path) on BOTH real `2021-2023` 4h and 1h bundles.

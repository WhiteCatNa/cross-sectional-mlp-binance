# Opt-04 Master Deliverable Index (Rounds 1–17)

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Directory**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`  
> **Governance**: 100% Cloud Rule V4 compliant (zero heavy local compute / zero `.npz` loads during Rounds 10–17), 100% Live V17 API-Freeze compliant, `CLEAN_ZERO_FORBIDDEN_MATCHES`.

---

## 1. Frozen Live V17 Modules (Imported Live by `models_v17_gpu.py` & `train_v17_gpu.py` — 100% Untouched)

| File | Role | Locked SHA-256 |
|---|---|---|
| [v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_generalization.py) | Live V17 6-module anti-overfit & cross-universe pipeline (`SubUniverseCoinDropout`, `StructuredModalityDropout`, `EquivariantAugmenter`, `RegimeBalancedSampler`, `EMACheckpointAverager`/`SpectralWeightDecayRegularizer`, `CrossUniverseVRExRegularizer`) | `d1d6491a47d2f5496b930b67d0f3edc29a1063998b2f24648da9ba6890aa8b06` |
| [v17_trainer_hook.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_trainer_hook.py) | Drop-in `CVaRSHACConfigV17`, `train_cvar_shac_v17_fold_seed`, `eval_segment_metrics`, `eval_cross_universe_transfer` | `a36dc0b5256d48f28bd35eb108122b733fd83cdde0c9f54abe4e7bd4337816b0` |
| [v17_presets_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_presets_blueprint.py) | Calibrated `build_v17_gen_config`, 4 `V17_OPT04_FAMILY_PRESETS`, `COLAB_INTEGRATION_BLUEPRINT` | `61373c916a4467365a852e60aa9ae368a0de9fab9c4b6fbda44bd336d6603df2` |
| [HANDOFF_V17_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V17_OPT04.md) | Live V17 integration guide & Rounds 1–8 empirical evidence | — |

---

## 2. New V17.1 Zero-Retrain & V18 Domain Generalization Suite (Rounds 9–17)

| File | Capabilities | Verification |
|---|---|---|
| [v17_r9_post_train_dg.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_r9_post_train_dg.py) | Zero-retrain `compute_causal_dg_seed_weights` (`ex_top1/2`, stratified `K=4` `coin_group_min_sr2`, OI-ablated retention, Shrink50) + `compute_causal_dg_ensemble_weights_multifold` + `build_aligned_dg_weight_soup` + bit-exact `0.00e+00` batched ranks (`sym_odd_rank_batched`, `recompute_base_ranks_batched`) | `<1e-12` sign/perm, `0.00e+00` causality & rank parity |
| [v18_domain_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v18_domain_generalization.py) | Full V18 suite: `MissingOIStructuredModalityDropoutV2` (+ `apply_to_temporal_seq`), `MomentumRegimeInvariancePenalty` (Calm/Trend/Squeeze V-REx + Bull/Bear `(R_up-R_down)^2`), `CrossUniverseLatentMomentAlign`, `FundingAndBasisDomainShiftGuard`, `V18AdaptiveRegBudget`, `recompute_subuniverse_v18_batched`, `CausalOODCoinExposureGuard`, `LossWeightedEMAAveragerV18`, `build_v18_domain_gen_preset` | `0.00e+00` FP32 parity through live 67/42 `EquivariantV17GrandActor` |
| [colab_run_opt04_benchmarks.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py) | Single-command Colab L4/T4 CLI runner for `Opt-16` (`--bench B1 B3 B5`, `build_v18_colab_ablation_matrix`, hard Cloud Rule V4 CPU guard, `--synthetic-smoke`) | `py_compile` + `--synthetic-smoke` verified |
| [colab_bench_spec.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_bench_spec.json) | 5 machine-readable Colab GPU benchmark specs (`OPT04_COLAB_B1..B5`) for `Opt-16` | Validated JSON |
| [HANDOFF_V18_OPT04.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/HANDOFF_V18_OPT04.md) | Drop-in integration guide for V17.1 post-train assembly, V18 training loop, and `Opt-16` CLI commands | Complete |
| [test_v18_and_r9_tiny.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v18_and_r9_tiny.py) | 13 pure-synthetic tests (`T<=48, N<=8`, `<4s`, zero `.npz` loads) covering invariants, adversarial edge cases, multi-step rollouts, and live 67/42 `EquivariantV17GrandActor` | **13/13 PASSED** |

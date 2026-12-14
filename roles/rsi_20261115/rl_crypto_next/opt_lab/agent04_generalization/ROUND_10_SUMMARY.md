# Opt-04 Round 10 Summary — Hardened V17.1 DG-ValGate v2, V18 Domain Generalization Suite & Colab Spec

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Compliance**: 100% Cloud Rule V4 compliant (zero `.npz` bundle loads or heavy compute on Mac; `< 4s` tiny synthetic tests `T<=48, N<=8`), 100% Live V17 API-Freeze compliant (`v17_generalization.py`, `v17_trainer_hook.py`, `v17_presets_blueprint.py` untouched), `CLEAN_ZERO_FORBIDDEN_MATCHES`.  
> **Artifacts**: [v17_r9_post_train_dg.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_r9_post_train_dg.py), [v18_domain_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v18_domain_generalization.py), [test_v18_and_r9_tiny.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v18_and_r9_tiny.py), [colab_bench_spec.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_bench_spec.json).

---

## 1. Hardened `v17_r9_post_train_dg.py` (Zero-Retrain Post-Train DG-ValGate v2 + Batched Exact Ranks)

1. **`compute_causal_dg_seed_weights` (v2 — Ready Immediately After Colab V17 Finishes!)**:
   - Operates strictly inside double-purged `[val_start, val_end - 1)` (`0.00e+00` causality error under future corruption).
   - Combines **Leave-Top-1-Coin-Out (`ex_top1_sr2`)** + **Leave-Top-2-Coins-Out (`ex_top2_sr2`)** + **Deterministic Stratified `K=4` Coin-Group Min Val 2x SR (`coin_group_min_sr2`)** + **Positive-Coin Breadth** + **Gross-HHI Concentration Guard** + **OI/LSR-Ablated Validation Retention (`w_val_no_oi_batch` + asymmetric `oi_collapse_coef` penalty)** + **Redundant-Clone Diversity Penalty** + **Default `Shrink50` blend (`shrink_to_eq=0.50`)** matching V17's empirically verified diversification floor (`n_eff >= 10/12`).
   - Verified `< 1e-12` sign-even & coin-permutation-invariant, and strictly penalizes single-coin heroes and OI-brittle seeds.
2. **Batched Exact Pairwise Rank Kernels (`sym_odd_rank_batched`, `sym_even_rank_batched`, `recompute_base_ranks_batched`)**:
   - Fuses all 10 base odd rank channels (`core_env` `/N`), 3 base even rank channels (`3, 6, 9`), and arbitrary extra V17/V18 `unit_span` `(/(N-1))` channels (`54..66`) into batched `[B, C, N, N]` FP32 kernels with **`0.00e+00` bit-exact parity** vs sequential `sym_odd_rank_torch` and zero host sync.

---

## 2. New `v18_domain_generalization.py` (Missing-OI Modality Dropout v2 + Momentum-Regime Invariance)

1. **`MissingOIStructuredModalityDropoutV2`**:
   - Models all real-world Binance Futures OI/LSR failure modes across unseen coins: **joint OI+LSR drop**, **LSR-only drop**, **OI-only drop**, **partial coin drop** (with batched native-`lsr_avail`/`oi_avail` re-ranking), and **Markov mid-episode feed outage** (`h_step >= outage_cut_step` at rebalance boundaries while holding live `w_prev`!).
   - Availability-aware headroom floor (never starves pre-2024 `u60` bars), coherent per-episode scalar jitter on raw `(30..32)` only, `0.00e+00` bit-identity on kept episodes, dynamic V15 (`54/37`) / V17 (`67/42`) / V18 channel support, plus optional sign-even `consistency_loss`.
2. **`MomentumRegimeInvariancePenalty`**:
   - Zero-extra-forward-pass, zero-host-sync differentiable cross-regime regularizer:
     - Soft-partitions episodes into 3 sign-even regimes (`Calm/Chop`, `Strong-Trend`, `Squeeze/Vol-Stress`) and penalizes cross-regime V-REx variance + worst-regime downside floor (`26JulAug` hardening).
     - Simultaneously penalizes Bull-vs-Bear asymmetry `(R_up - R_down)^2` — proven **`0.00e+00` FP32 sign-even** because `Up` and `Down` trend masks swap identically under `X_odd -> -X_odd`!

---

## 3. Colab Benchmark Spec for `Opt-16` (`colab_bench_spec.json`)

Registered 3 Colab L4/T4 benchmarks for `Opt-16`:
- `OPT04_COLAB_B1_DG_VALGATE_V16_V17`: Zero-retrain DG-ValGate v2 (with & without OI-ablated retention) vs `EB_CondRG_Shrink50` vs `EQ` on all real 12-seed V16 & V17 families.
- `OPT04_COLAB_B2_U45_TO_U15_TRANSFER_ALL6FOLDS`: Full 6-fold (`splits[0..5]`, 6 seeds, `d=64, B=16, H=24, iters=32`) `u45 -> u16 & 15 NEVER-SEEN` ablation comparing V16 S36 vs Live V17 vs V18 `MissingOIV2` + `RegimeInv`.
- `OPT04_COLAB_B3_BATCHED_RANK_GPU_SPEEDUP`: CUDA L4/T4 speedup & `0.00e+00` FP32 parity of `recompute_base_ranks_batched`.

---

## 4. Verification Summary

- `py_compile`: **PASSED** on all 3 Python files.
- `colab_bench_spec.json`: valid JSON (`3` Colab benchmarks registered).
- `pytest -v test_v18_and_r9_tiny.py`: **4/4 PASSED in 3.51s** (`T<=48, N<=8`, pure synthetic).
- Lockbox & audit hygiene: **`CLEAN_ZERO_FORBIDDEN_MATCHES`**.

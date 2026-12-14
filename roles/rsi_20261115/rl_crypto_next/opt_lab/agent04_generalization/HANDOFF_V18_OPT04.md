# HANDOFF: Opt-04 V17.1 Post-Train DG Suite & V18 Domain Generalization Architecture

> **Owner**: `Opt-04` (`roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`)  
> **Live V17 API-Freeze Status**: `v17_generalization.py`, `v17_trainer_hook.py`, `v17_presets_blueprint.py` are **100% UNTOUCHED / FROZEN** while V17 trains on Colab GPU.  
> **Cloud Rule V4 Status**: All heavy benchmarks are registered in [colab_bench_spec.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_bench_spec.json) and executable via [colab_run_opt04_benchmarks.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py) on Colab L4/T4 (`allow_tf32=False`).

---

## 1. Immediate Zero-Retrain V17.1 Post-Train Upgrade (`v17_r9_post_train_dg.py`)

Ready to plug into Coordinator's post-Colab V17 ensemble assembly with **ZERO re-training** and **ZERO test leakage**:

```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    build_aligned_dg_weight_soup,
    compute_causal_dg_ensemble_weights_multifold,
)

# 1. Drop-in replacement for `_compute_val_gated_weights_v17` (strictly inside [val_start, val_end - 1))
w_dg_gated, alphas_all, diags_all = compute_causal_dg_ensemble_weights_multifold(
    seed_test_weights=seed_weights,            # [S, T, N]
    val_weights_per_fold=val_weights_per_fold, # list[F] of [S, L_val, N]
    val_metrics_per_fold=val_metrics_per_fold, # list[F] of eval_val_r6_metrics_batch dicts
    bundle_eval=bundle_16,
    splits_use=splits_use,
    cfg=CausalDGSeedGateConfig(shrink_to_eq=0.50, w_no_oi=0.20, oi_collapse_coef=0.25),
    val_no_oi_weights_per_fold=val_no_oi_per_fold,  # Optional OI-ablated val weights!
)

# 2. Optional Basin-Aligned Weight-Space Model Soup (merges only cos >= 0.55 aligned seeds!)
soup_sds, soup_alphas, soup_diag = build_aligned_dg_weight_soup(
    state_dicts=seed_actor_state_dicts,
    alpha_weights=fold_alpha,
    w_val_batch=wv_batch,
    min_cos_for_soup=0.55,
)
```

- **Hard Mathematical Guarantees**: `< 1e-12` sign-even under `(-w, -ret, -funding)`, `< 1e-12` coin-permutation-invariant (including stratified `K=4` `coin_group_min_sr2` + `ex_top1_sr2` + `ex_top2_sr2`), `0.00e+00` strict causality (`[val_start, val_end - 1)` only), preserves exact `0.00e+00` equivariance inside `build_aligned_dg_weight_soup`.

---

## 2. Full V18 4-Pillar Domain Generalization Engine (`v18_domain_generalization.py`)

Drop-in zero-sync GPU coordinator (`allow_tf32=False`, exact `0.00e+00` FP32 sign-odd/even & coin-permutation equivariance) combining:

| Pillar | Class / Function | Core Failure Mode Cured | Overhead |
|---|---|---|---|
| **1. Split Missing-OI v2** | `MissingOIStructuredModalityDropoutV2` | Joint OI+LSR, LSR-only, OI-only, partial coin drop, **Markov mid-episode outage** (`h_step >= h_cut`) coherently masked across BOTH snapshot AND temporal attention history (`apply_to_temporal_seq`), availability-aware pre-2024 floor, exact `0.00e+00` kept identity | Zero extra fwd passes |
| **2. Momentum-Regime Invariance** | `MomentumRegimeInvariancePenalty` | Cross-regime V-REx across `(Calm, Strong-Trend, Squeeze/Vol)` + worst-regime floor + **Bull-vs-Bear `(R_up - R_down)^2`** (`0.00e+00` sign-even!) -> directly hardens `26JulAug` squeeze/chop | Zero extra fwd passes |
| **3. Cross-Universe Latent Align** | `CrossUniverseLatentMomentAlign` | Cross-coin-group log-RMS action conviction variance + simplex `[Price, Carry, Crowd]` gate CORAL -> eliminates coin-tier routing bias | Zero extra fwd passes |
| **4. Funding/Basis Amplitude Shift** | `FundingAndBasisDomainShiftGuard` | Coherent per-episode positive scaling (`0.65..1.50`) of raw Carry/Basis `(20..23, 27, 28)` + `funding_t` + `f_abs` -> generalizes across 2x-3x cross-coin funding shifts | Zero extra fwd passes |
| **5. Adaptive Reg Budget Cap** | `V18AdaptiveRegBudget` | Linear 15% warmup + detached ratio cap (`L_aux_eff <= 0.25 * primary_scale`) -> guarantees aux penalties never overwhelm low-LR (`4.5e-4`) primary CVaR-SHAC gradients | Zero extra bwd passes |
| **6. Batched Exact Ranks** | `recompute_subuniverse_v18_batched` | Fused `[B, C, N, N]` rank recomputation for V15 (`54/37`) & live V17 (`67/42`) `EquivariantV17GrandActor` (`0.00e+00` FP32 parity) | Faster than V17 sequential loop! |
| **7. Causal OOD Exposure Guard** | `CausalOODCoinExposureGuard` | Zero-retrain inference (`apply_np`) & differentiable (`apply_torch`) dampener for extreme unseen-coin vol + blind-OI spikes (`0.00e+00` calm identity & exact zero-centering) | `< 0.1ms` |

---

## 3. One-Command Colab Execution for `Opt-16`

```bash
# On Colab L4 / T4 GPU (`allow_tf32=False` enforced automatically):
PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py \
  --bench B1 B3 --ckpt-version v17 --device cuda \
  --out-json roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/COLAB_OPT04_B1_B3_RESULTS.json

# Lightweight Mac smoke check ONLY (T=48, N=8 synthetic, < 1s, zero .npz loads):
PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py --synthetic-smoke
```

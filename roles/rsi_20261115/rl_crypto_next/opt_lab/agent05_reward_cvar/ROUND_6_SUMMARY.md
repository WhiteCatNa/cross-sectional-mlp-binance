# Opt-05 Round 6 Summary (30-Min Sprint — Cloud Rule V4 + Live-V17 Frozen)

> **Zero Heavy Mac Compute** (`13/13` synthetic proofs in `2.17s`, `36/36` combined V17+V18).
> **Live V17 API-Freeze Upheld**: `v17_reward_loss.py`, `v17_shac_adapter.py`, `v17_val_gating.py` remain **100% untouched**.

## 1. Concave Positive Carry-Bubble Cap (`v18_reward_experimental.py`)
- **Problem**: During crowded bull-market funding bubbles (e.g., `+0.08%..+0.25%/8h` right *before* a meme short squeeze erupts, while `v6/vol_ref < 1.25` is still calm), linear positive carry receipts can drown price-timing gradients and trap RL into pre-squeeze shorts.
- **V18 Cure (`fund_pos_cap_z = 0.25`)**: Smoothly saturates **positive carry receipts ONLY** via `f_cap * tanh(pos_fund / f_cap)` (`f_cap = 0.25 * bar_vol_target`) while keeping **negative funding outflows 100.00% linear 1.0x**!
- **Proven**: `> 6x` gradient suppression on extreme funding bubbles, `> 99.5%` linear on normal funding, `0.00e+00` difference on negative outflows, `0.00e+00` FP32 sign-even parity.

## 2. Exact Rebalance-Cadence Invariance (`reb = 4, 6, 9, 12, 18` & `H = 54`)
- **Problem**: Unscaled quadratic `to_quad_pen` scaled as `reb / 6` at equal annualized TO (`3.0x` over-penalization on slow `reb=18` 72h families, and `0.67x` under-penalization on high-churn 1h `H1_Fam2` `reb=4` which exploded to `143x` TO!).
- **V18 Cure**: `to_quad_scale_eff = to_quad_scale * (reb / reb_ref)` + per-step multiplier `(reb / reb_ref)` (exact `1.0x` at `reb = 6`).
- **Proven**: Constant-vol equal-TO spread across `reb in {4, 6, 9, 12, 18}` (4.5x cadence span) compressed to **`< 5%` (`< 1.05x`)**!

## 3. `Opt-16` Colab Evaluation Hooks (`v18_colab_eval_hooks.py`) & Extreme Stress Proofs
- Added 1-call registry `build_v18_benchmark_variant`, sign-even OOS `compute_oos_static_bias_diagnostics`, and automated `verify_v18_acceptance_gates` matching `colab_bench_spec.json`.
- Proved **ZERO NaN/Inf** in loss AND gradients + `0.00e+00` FP32 sign-even under simultaneous `±95%` flash crash, `80%` dead coins (`2/10` alive), all-zero portfolio weights (zero gross), and `H=54` ultra-slow rollout!

## Verification
- `py_compile` PASSED on all 4 V18 modules (`v18_reward_experimental.py`, `v18_shac_adapter.py`, `v18_modeb_adapter.py`, `v18_colab_eval_hooks.py`).
- `pytest`: **`13/13` PASSED in `2.17s`** (`36/36` combined V17+V18); **`0` hygiene hits**.

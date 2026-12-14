# Opt-05 Round 5 Summary (30-Min Sprint — Cloud Rule V4 Compliant)

> **Zero Heavy Mac Compute** (`< 2s` synthetic invariance proofs only; heavy 6-fold 12-seed GPU sweeps delegated via `colab_bench_spec.json` to `Opt-16`).
> **Live V17 API-Freeze Strictly Upheld**: `v17_reward_loss.py`, `v17_shac_adapter.py`, `v17_val_gating.py` remain **100% untouched**.

## 1. Dual Scale-Free Antithetic-Invariant Static-Coin-Bias Penalty (`v18_reward_experimental.py`)
Added `compute_static_coin_bias_penalty(...)` to penalize static coin-identity bias WITHOUT conflicting with intra-episode slow holding / turnover control:
- **Mode 1 (`signed_pen`)**: Cross-episode signed directional persistence ratio $R_{\text{signed}} = \frac{\frac{1}{2}(\|\bar{u}^{(1)}\|_2^2 + \|\bar{u}^{(2)}\|_2^2)}{\text{mean}_b \|\bar{u}_b\|_2^2} \in [0, 1]$ evaluated symmetrically across batch halves so **Rao-Blackwellized antithetic pairing `(+X, -X)` does NOT cancel out**, with iid dynamic-timing deadzone `2.0 / (B/2)`.
- **Mode 2 (`abs_pen`)**: Chronic cross-episode gross-share concentration $N_{\text{alive}} \sum_i \bar{p}_i^2$ beyond `1.25` (stops chronically overweighting XRP/TRX across all regimes).
- **Exact Autograd Calibration**:
  - Dynamic timing (even with constant slow holding across `H`): **`grad_ratio = 0.0000`** on both 4h & 1h!
  - 70% static signed bias (`r_sig = 0.984`): **`0.1852x r_bud`** (4h) / **`0.1479x r_bud`** (1h).
  - Chronic gross-share bias (`hhi = 2.94`): **`0.7525x r_bud`** (4h) / **`0.5641x r_bud`** (1h).
- **Exact Invariants Proven**: `0.00e+00` FP32 sign-even, `< 1e-6` antithetic-pair invariance, `< 1e-5` Euler radial `conv_gate` gradient, `< 1e-6` coin-permutation & `0.00e+00` dead-coin corruption invariance.

## 2. Complete Standalone Mode B v2 (1h) Drop-In (`v18_modeb_adapter.py`) & Monotone Critic Fix (`v18_shac_adapter.py`)
- Fixed `quantile_huber_monotone_loss_v18` reduction to match `quantile_huber_loss_v13`'s `.sum(dim=1).mean()` scale (`w_mono=2.5, margin=0.02`) + sorted Bellman bootstrap targets (`torch.sort(target_critic(...), dim=-1).values`) -> slashed critic quantile crossings from `35%–44%` down to **`< 2%` standalone & `< 5%` inside SHAC**!
- Built complete `v18_modeb_adapter.py` uniting `ModeBV2Config` (`l2_cs_tan` + Static-Coin-Bias + Universe-N/H invariance), `apply_1h_off_rebalance_brake_v2_torch` (`1.72/1.85`, `0.00e+00` sign-odd, strict C0 bounds), `modeb_v2_shac_actor_critic_update`, and `eval_modeb_v2_val_gating` (hard-enforcing `BARS_PER_YEAR_1H = 8760.0` to permanently eliminate the 4x EB overconfidence bug!).

## 3. Colab Benchmark Spec for `Opt-16` (`colab_bench_spec.json`)
Specified 3 reproducible L4 GPU sweeps strictly `<= 2026-09-01`:
- `B1`: 4h 6-Fold × 12-Seed (`V17.5 Frozen` vs `V18_SoftTO + StaticBias + Monotone` vs `NoStaticBias Ablation` vs `V18_HighBE`).
- `B2`: 1h ALL-6-Fold × 6-Seed (`Mode B v1` vs `Mode B v2 V18 Full` across `H1_Fam1..3`).
- `B3`: `u60` (`N=26..40`) + `Fam3` (`H=36 reb=9`) Universe-N & Horizon-H Invariance Ablation.

## Verification
- `py_compile` PASSED on all 3 V18 modules.
- `pytest`: **`32/32` PASSED** (`23` V17 + `9` `< 2s` synthetic V18/ModeBv2 proofs; strict unrelaxed `tail4_single > 1.0`).
- Hygiene scan: **`0` forbidden tokens**.

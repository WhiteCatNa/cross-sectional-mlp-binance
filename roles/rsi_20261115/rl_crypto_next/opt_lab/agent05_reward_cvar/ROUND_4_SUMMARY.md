# Opt-05 Round 4 Summary: Live-V17 Full-Stack Audit, 3-Seed 6-Fold Validation & V18 Experimental Breakthrough

> **Live-V17 API-Freeze Compliance**: `v17_reward_loss.py` & `v17_shac_adapter.py` were kept **100% unmodified & backward-compatible** for live Colab L4 V17 training. All Round 4 next-gen upgrades live cleanly in standalone `v18_reward_experimental.py` (`27/27` agent05 pytest passing; `8/8` V17 reward/invariance/smoke tests inside `test_v17_gpu.py` passing; `0` hygiene hits).

---

## 1. Mission 4A: Live-V17 & 1h Mode B v2 Full-Stack Production Audit (`audit_r4_live_v17_stack.py`)
Ran real production architectures (`EquivariantV17GrandActor` + `EvenQuantileCritic10V17` + `project_weights_v17_torch` on 4h Fam1/Fam4; `StreamNorm1HActor` + `CVaR1HCritic` + `project_weights_1h_torch` + `BrakeV2` on 1h) through live `v17_cvar_shac_actor_critic_update`:
1. **3.94x Faster Than V15 Step Loop**: vectorized 3-cost (`1x/2x/3x`) V17.5 loss runs in **`33.31 ms`** vs V15's Python loop **`131.29 ms`** (`B=16, H=24` CPU)!
2. **Bit-Exact `0.00e+00` Post-Training Equivariance**:
   - `V17_Fam1_GrandSynth_u60_Micro4_d48_24h` (`H=24`): `exact_fp32_zero=True`, `aLoss 2.557->1.473`, `cLoss 4.517->2.640`, `TO 22.4x->10.5x`.
   - `V17_Fam4_u16_PriceBasis_Slow36h_LowTO` (`H=36`): `exact_fp32_zero=True`, `cLoss 3.585->3.350`, `TO 18.7x->11.5x`.
   - **`Mode B v2 1h` (`StreamNorm1HActor` + `BrakeV2` + `V17.5`)**: `exact_fp32_zero=True`, `cLoss 2.248->2.057`, **`TO 101.7x -> 53.6x` (-47% in just 6 steps!!)**.
3. **Antithetic Batch DRO Pair Invariance**: `smooth_batch_dro_objective` is **bit-exact `0.00e+00`** invariant under `pipe.aug.pair_antithetic_tensor` duplication!
4. **3 Scaling Discoveries Audited for V18** (variable universe `u16` vs `u60`, variable horizon `H=24` vs `H=36`, critic crossing):
   - V17's `to_quad_pen` attenuated by `sqrt(16/N)` (`0.449 @ N=12 -> 0.397 @ N=16 -> 0.272 @ N=36`) and `conc_hhi_pen` by `1/N` (`0.049 -> 0.032 -> 0.010`).
   - V17's `maxdd_softmax` & `ulcer_dur` doubled from `H=24 -> H=36` (`0.049->0.099`, `0.036->0.068`).
   - Unconstrained 10-quantile critic exhibited `34.7%–44.4%` adjacent quantile crossings during training.

---

## 2. Mission 4B: 3-Seed Ensemble 6-Fold Full Production Projection (`benchmark_r4_multiseed_6fold.py`)
| 4h 3-Seed 6-Fold Ensemble | Pos 1x / 2x | 1x SR | 2x SR | 3x SR | BE | Ann Ret | Raw / VM MDD | VM Calmar | VM Ulcer | TO | ExK (L4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V15_FullProj_3S` | 6/6, 6/6 | `+1.31` | `+1.05` | `+0.78` | `6.0x` | `+9.7%` | `-3.80% / -3.80%` | `2.96` | `1.77%` | `44.4x` | `18.4 (6.0)` |
| **`V17.5_FullProj_3S`** | 5/6, 5/6 | **`+1.57`** | **`+1.42`** | **`+1.27`** | **`11.1x`** | **`+14.4%`** | `-4.19% / -3.99%` | **`3.49`** | **`1.76%`** | **`28.0x`** | **`17.4 (5.4)`** |

- **Confirmed**: Fold `2024-07-01` was single-seed noise (recovered `-0.06 -> +1.05 / +0.92` under 3S!); **`2026-07-01` (`JulAug26`) surged to `+2.93 / +2.77` (`vmMDD -2.86%` vs V15 `-4.67%`)**!
- **Diagnosed remaining soft spot**: Fold `2026-01-01` (`-0.14`, `TO=19.8x`) over-froze because `to_budget_ann=28.0` had `toB ~ 0.79 * r_bud` -> directly solved in V18 `SoftTO` below!

---

## 3. Mission 4C: Standalone V18 Experimental Breakthrough (`v18_reward_experimental.py`)
- **Universe-N & Horizon-H Invariance Verified**:
  - `toQ` across `N = 12 -> 16 -> 36`: V17.5 `0.449 -> 0.397 -> 0.272` -> **V18 `0.389 -> 0.397 -> 0.408`** (`±2.7%` across 3x universe change!).
  - `conc_hhi` across `N = 12 -> 16 -> 36`: V17.5 `0.049 -> 0.032 -> 0.010` -> **V18 `0.037 -> 0.032 -> 0.022`**.
  - `maxdd / ulcer` across `H = 24 -> 36`: V17.5 `2.02x / 1.89x` -> **V18 `1.31x / 1.25x`** (and bit-identical to V17.5 at `N=16, H=24`!).
  - `quantile_huber_monotone_loss_v18`: cuts critic quantile crossing from `>35%` to **`< 2%`** (`test_v18_monotone_quantile_critic_loss_eliminates_crossings`).
- **V18 4h Empirical Benchmark (Dual Linear 3F + Nonlinear FullProj 6F)**:
  - **`V18_4h_SoftTO` (`w_to_budget=0.014, to_budget_ann=32.0`)** achieves **`6/6` positive at BOTH 1x AND 2x AND STRICTLY BEATS V15 ON `vmMDD` TOO**:
    - `NL6(6/6, 6/6)`: **`1x=+1.88` (+0.61), `2x=+1.69` (+0.75), `3x=+1.50` (+0.88), `BE=11.1x` (+106%), `vmMDD=-4.16%` (vs V15 `-4.21%`!), `vmCalmar=4.46` (+65%!), `TO=41.1x` (-30%), `L4=4.0` (-17%)**!
    - `LIN3`: `1x=+1.55, 2x=+1.38, BE=10.1x, vmMDD=-7.36% (vs -7.45%), TO=51.8x, ExK=13.0 (vs 19.0)`.
  - **`V18_4h_HighBE`**: `LIN3 1x=+1.63, 2x=+1.48, BE=11.9x, vmMDD=-7.16%, ExK=11.9` | `NL6(6/6, 6/6) 1x=+1.57, 2x=+1.40, 3x=+1.23, BE=10.1x, TO=37.7x, ExK=14.0`.

---

## Next (Round 5 Targets)
1. **3-Seed 6-Fold FullProj Validation of `V18_4h_SoftTO` + `V18_1h` (Mode B v2) + `quantile_huber_monotone_loss_v18`** to confirm whether `V18_4h_SoftTO` delivers **6/6 positive 3-seed folds AND strictly lower `rawMDD`/`vmMDD` than V15 across 3 seeds**!
2. **Audit V17 Colab Training Outputs (when available `<= 2026-09-01`)** or design **Mode B v2 (`hourly_1h`) Complete Drop-In Integration Adapter** combining `V18RewardConfig.for_1h_v18()`, `compute_1h_squeeze_trigger_v2_torch()`, `v17_val_gating.py` (with the 4x `BARS_PER_YEAR` fix!), and `quantile_huber_monotone_loss_v18()`!

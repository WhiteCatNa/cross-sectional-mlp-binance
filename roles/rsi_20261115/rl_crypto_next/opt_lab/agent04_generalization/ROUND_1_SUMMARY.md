# Opt-04 Round 1 Summary — V14–V16 Generalization Audit & V17 Anti-Overfit Core Modules

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Scope**: Isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`  
> **Data Used**: Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` SHA `d093020e3e169a80...`, `u60_binance_4h_bundle.npz` SHA `38a4dc258f334759...`) & V14–V16 checkpoints/ledgers.  
> **Artifacts**: [v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_generalization.py), [test_v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v17_generalization.py), [run_round1_audit.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/run_round1_audit.py), [ROUND_1_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_1_REPORT.json).

---

## 1. Empirical Audit of V14–V16 Transfer Mechanics & Coin Sensitivity (`<= 2026-09-01`)

| Family | `u60` | 1x SR | 2x SR | 3x SR | BE(x) | Ann% | MDD% | Calmar | TO/y | exTRX 1x | exTop2 | TRX%g | XRP% | MaxG Coin | effN | +C | Bear | JulAug26 | Seed Mean±SD (Neg) | Seed Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|
| `V14_Fam1_PhysicsFiLM_S36` | Y | +1.72 | +1.49 | +1.25 | 7.9x | +8.4 | -3.6 | 2.34 | 26.8 | +1.33 | +0.92 | 10.2% | -2.7 | `TRXUSDT` | 15.06 | 12/16 | +2.14 | +1.48 | +1.06±0.60 (0/12) | 0.359 |
| `V14_Fam3_u16_BasisOnly` | N | +1.74 | +1.46 | +1.18 | 7.2x | +7.6 | -5.0 | 1.51 | 28.2 | +1.44 | +0.95 | 5.9% | -0.2 | `BTCUSDT` | 14.52 | 10/16 | +1.76 | +4.27 | +1.13±0.40 (0/12) | 0.358 |
| `V15_Fam1_StreamNorm_W4` | Y | +2.22 | +1.94 | +1.67 | 9.1x | +10.1 | -2.8 | 3.61 | 28.3 | +1.86 | +1.54 | 8.9% | +0.6 | `TRXUSDT` | 15.51 | 12/16 | +1.76 | +0.43 | +1.23±0.30 (0/12) | 0.256 |
| `V15_Fam3_u16_Basis36h` | N | +1.82 | +1.43 | +1.05 | 5.7x | +6.9 | -3.6 | 1.94 | 29.7 | +1.49 | +0.75 | 6.5% | -2.5 | `BNBUSDT` | 15.33 | 9/16 | +1.87 | +1.16 | +1.39±0.34 (0/12) | — |
| `V16_Fam1_GrandApex_S36` | Y | +2.34 | +2.10 | +1.86 | 10.6x | +10.2 | -2.2 | 4.57 | 24.2 | +2.05 | +1.37 | 10.0% | +0.7 | `TRXUSDT` | 15.12 | 12/16 | +2.20 | **-1.45** | +1.34±0.56 (1/12) | 0.292 |
| `V16_Fam2_u16_Basis24h` | N | +1.76 | +1.35 | +0.94 | 5.3x | +6.5 | -3.7 | 1.74 | 34.6 | +1.48 | +0.55 | 5.6% | -0.9 | `BNBUSDT` | 15.43 | 8/16 | +1.29 | +1.32 | +0.73±0.62 (1/12) | 0.358 |
| `V16_Fam3_u16_PriceBasis` | N | +1.40 | +1.07 | +0.75 | 5.3x | +5.0 | -4.3 | 1.17 | 26.8 | +1.18 | +0.52 | 7.5% | -2.4 | `BTCUSDT` | 15.57 | 11/16 | +1.99 | +2.63 | +0.65±0.43 (1/12) | 0.299 |
| `V16_Fam4_S36_BetaNeut` | Y | +2.06 | +1.81 | +1.57 | 9.4x | +8.0 | -2.0 | 4.02 | 22.1 | +1.84 | +1.11 | 8.9% | +0.2 | `TRXUSDT` | 15.38 | 11/16 | +1.95 | **-1.04** | +1.09±0.39 (0/12) | 0.273 |

### Five Root Causes of Cross-Universe & Regime Overfitting Identified
1. **Severe Pre-Baked Rank Staleness under `u60 -> u16` / S36 Bagging (NEW P1 FINDING)**:
   - Static `coin_keep` in V14–V16 drops 24/60 coins once per seed (locking in 100% of `u16` + unclipped `u16` returns) and **never recomputes cross-sectional ranks, broadcasts, ZCA, or cov**.
   - Measured directly on `u60`'s `u16` slice vs true `u16` ranks: `rk_f42` has **MAE = 0.253, cross-sectional mean bias = 0.230, std compressed to 0.769x**; `rk_ls_taker` has **MAE = 0.323**; `rk_prem6` **MAE = 0.243**; momentum ranks **MAE = 0.180–0.200**.
2. **Structural TRX Gross-Exposure Concentration**:
   - Every single `u60->u16` flagship (`V14_Fam1` 10.2%, `V15_Fam1` 8.9%, `V16_Fam1` 10.0%, `V16_Fam4` 8.9%) still assigns `TRXUSDT` the #1 highest gross exposure share (~1.5x uniform 6.25%), while `u16-native` families collapse on `exTop2`/`exTop3` (`+0.52..+0.55` / `+0.08..+0.20`).
3. **High Single-Seed Variance & Low Policy Agreement**:
   - `V16_Fam1` has `1x = +2.34` as a 12-seed ensemble, yet single-seed mean is `+1.34 ± 0.56` (1/12 negative seed), pairwise seed cosine agreement is only `0.292`, and double-purged `valJ` has SD `1.35` (`1.88` on `V16_Fam2`).
4. **Squeeze-Regime Undersampling (`26JulAug`)**:
   - Uniform `t_starts` sampling exposes policies predominantly to normal periods, leaving `V16_Fam1` (`-1.45`) and `V16_Fam4` (`-1.04`) negative in `26JulAug` funding-reversal squeezes.
5. **OI/LSR Modality Availability Shift on Non-`u16` Coins**:
   - `u16` OOS has `100.0%` OI/LSR availability, whereas `u44` (`u60 \ u16`) OOS has `80.9%` (and Pre-2024 has `36.9–42.1%` LSR). V15/V16 only drops single odd channels at `5%` and never drops the coherent OI/LSR block across both `s_odd` and `s_even` (`lsr_avail=0, oi_avail=0`).

---

## 2. V17 Anti-Overfit & Domain-Generalization Modules Delivered (`v17_generalization.py`)

1. **`SubUniverseCoinDropout` + `sym_odd_rank_torch`**:
   - Per-rollout random coin subsetting (`p_drop ~ Uniform(0.20, 0.35)`, `min_active_coins=8`, zero anchor lock-in) with bit-exact `0.00e+00` FP32 pairwise integer-sum rank recomputation (`sym_odd_rank_torch`), cross-sectional broadcasts (`breadth`, `disp_m42`, `disp_f42`, `mkt_turb`, `frac_alive`), row-renormalized ZCA isolation, cov masking, and `v_eff` median-floor recomputation.
   - **Verified fix**: reduces `u60 -> u16` `rk_f42` MAE from `0.253 -> 0.000000`, mean bias from `0.230 -> 0.000000`, correlation = `1.000000`!
2. **`StructuredModalityDropout`**:
   - Coherently drops the entire OI/LSR block across BOTH `s_odd` `(30,31,32,33,34,52)` and `s_even` `(7,8,9,13,30,33,34)` plus `oi_d42` (`p_crowd_episode_drop=0.25`, plus partial coin-level drop `p=0.20`, plus positive sign-preserving multiplicative jitter `p=0.15`), re-ranking surviving OI/LSR coins cleanly and triggering `StreamNormSimplexV15Actor`'s exact Simplex availability fallback (`w_crowd == 0.0`, `w_price + w_carry == 1.0`).
3. **`EquivariantAugmenter` + `RegimeBalancedSampler`**:
   - Antithetic sign-flip pairing (`[:B/2]` vs `[B/2:]`, preserving live portfolio odd channels `40:42` so multi-step rollouts never double-negate `w_prev`) + coherent global (`0.65..1.60x`) & per-coin (`0.80..1.25x`) volatility rescaling across `ret1`, `funding`, `vol_ref`, `v6`, `v_eff`, PSD `cov`, and `s_even` (`v_abs`, `v_rk`, `mkt_turb`).
   - Strictly causal (`max_causality_err = 0.00e+00` across all 6 folds) & strictly sign-even (`max_sign_even_err = 0.00e+00`) regime-balanced sampler mixing `45%` uniform + `25%` extreme directional crash/melt-up stress + `30%` high-vol / carry-momentum collision squeeze (`max_prob_ratio <= 4.0x`).
4. **`EMACheckpointAverager`, `SpectralWeightDecayRegularizer`, `compute_loss_landscape_sharpness`**:
   - Weight-space EMA (`decay=0.88`) + late-tail SWA (`tail=0.35`) blend preserving exact `0.00e+00` FP32 equivariance, differentiable power-iteration spectral-norm hinge decay (`sigma_1` caps per group) + gentle L2-init anchor, and filter-normalized PAC-Bayes validation loss-landscape sharpness diagnostic strictly inside double-purged `[val_start, val_end - 1)`.
5. **`build_subuniverse_bundle` (Legal `u60 \ u16` Cross-Universe Benchmark Builder)**:
   - Builds strictly causal, `0.00e+00` parity self-contained sub-universe bundles from frozen `u60`. Identified **30 clean non-`u16` coins** (`>=98%` OOS alive, `>=85%` pre-2024 alive) partitioned into two 100% disjoint 15-coin holdout pools (`pool_A_15`, `pool_B_15`) strictly `<= 2026-09-01` for Round 2+ leave-universe-out ablations!

---

## 3. Verification Results (Round 1)
- **Pytest**: `8/8 PASSED` in `8.79s` (`test_v17_generalization.py`).
- **Equivariance**: Exact `0.00e+00` FP32 sign-odd/even & permutation parity across `N=(60, 16, 15, 10)` and full antithetic multi-step rollouts (`allow_tf32=False`).
- **Causality**: Exact `0.00e+00` prefix invariance for `RegimeBalancedSampler` (all 6 folds) & `build_subuniverse_bundle`.
- **Hard C0 Compliance**: `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`, `dead_coin_max_abs_w == 0.0` verified under simultaneous sub-universe dropout + modality dropout + vol rescaling.
- **Runtime Overhead (CPU)**: `1.195 ms/step` (`B=16, N=16`) and `6.164 ms/step` (`B=16, N=60`) — negligible on Colab L4/T4 GPU.

## 4. Next Steps (Round 2)
- Build exact drop-in V17 training loop & micro-ablation benchmark (`v17_trainer_hook.py` + `run_round2_ablation.py`) comparing V16 baseline vs each Opt-04 module (`SubUniverseDropout`, `ModalityDrop`, `EquivariantAug+RegimeSampler`, `EMA/SWA+SpectralDecay`, and combined V17 recipe) on BOTH `u16` AND legal leave-universe-out disjoint pools `u44_pool_A_15` / `u44_pool_B_15` (plus OI/LSR-ablated stress test & sharpness flatness comparison)!

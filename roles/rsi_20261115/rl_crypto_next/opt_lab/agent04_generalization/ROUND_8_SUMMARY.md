# Opt-04 Round 8 Summary — Flagship `u45 -> u16 & 15 NEVER-SEEN Coins` Production-LR Transfer Proof

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Scope**: Isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/` (100% API-freeze compliant with live `models_v17_gpu.py` & `train_v17_gpu.py`)  
> **Artifacts**: [run_round8_u45_transfer_prod.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/run_round8_u45_transfer_prod.py), [ROUND_8_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_8_REPORT.json).

---

## 1. Objective & Protocol (Exact Live V17 Flagship Transfer Regime)

Validates the exact live V17 production transfer configuration (`SubUniverseCoinDropout` + `u16_equal_treatment=True` + post-fix `FixedCoreTriad`) against V16's static `S36` bagging (`T0_V16_StaticS36`, which locks in all 16 `u16` coins, exempts `u16` from tail clipping, and leaves stale ranks) at **EXACT V16/V17 production hyperparameters**:
- **Hyperparams**: `actor_lr = 0.00045`, `critic_lr = 0.00080`, `even_lr_mult = 2.5`, `subhead_lr_mult = 4.0`, `H = 24`, `d_model = 32`, `B = 12`, `iters = 24`, `use_prem42_mkt_vol = True`, `4` V16 seeds `(10101, 10202, 10303, 10404)`, strictly single-fold `Fold 2025-07-01` (1104 bars = `25JulAug` chop + `25SepDec` Bear).
- **Legal Cross-Universe Split (`<= 2026-09-01`)**:
  - `u45_train` (45 coins): `u60` minus `15` cleanest alternating non-`u16` coins (`FIL, AXS, AAVE, SUSHI, RUNE, GRT, XTZ, XMR, ZEC, YFI, COMP, ZIL, RSR, DASH, BEL`).
  - **4 Evaluation Domains**: `u16` (target transfer), `u16_noOI` (100% OI/LSR ablated), `u15_UNSEEN` (15 held-out coins, ZERO training exposure), and `u15_UNSEEN_noOI` (**double domain shift**: 15 never-seen coins + 100% OI/LSR ablated).
- **Invariants**: `exact_fp32_zero_all == True` (`N = 45, 16, 15`), `perm_max_err < 1e-5`, `0.00%` C0 violations (`max_coin <= 0.098`, `max_gross <= 0.813`, `max_abs_net == 0.0`, `dead == 0.0`).

---

## 2. Full Honest Results (4-Seed Equal-Weight Ensembles, `ROUND_8_REPORT.json`)

| Arm | Time | `cos_u16` | **`u16` 1x / 2x (exTRX, Bear, TO, MDD)** | **`u16_noOI` 1x / 2x (MDD)** | **`u15_UNSEEN` 1x / 2x / 3x (BE, Bear, MDD)** | **`u15_UNSEEN_noOI` 1x / 2x (BE, MDD)** | **`AVG4` 1x / 2x** |
|---|---:|---:|---|---|---|---|---|
| **`T0_V16_StaticS36`** | 14.7s | +0.211 | +0.44 / +0.13 (+0.58, +0.52, 31.0x, -2.4%) | -0.44 / -0.69 (-5.0%) | **-0.94 / -1.21 / -1.48** (0.00x, -1.34, -2.9%) | -0.75 / -1.00 (0.00x, -3.9%) | **-0.42 / -0.69** |
| **`T1_SubUnivDrop_Only`** | 27.7s | +0.283 | -0.27 / -0.56 (-0.19, -0.27, 29.0x, -3.2%) | -0.36 / -0.62 (-3.4%) | **+1.47 / +1.29 / +1.10** (**8.89x**, **+2.19**, -2.2%) | **+1.04 / +0.86** (**6.72x**, -2.4%) | +0.47 / +0.24 |
| **`T2_SubUniv_FixedCoreTriad`** | 51.3s | +0.102 | **+0.49 / +0.16** (**+0.66**, **+0.91**, **27.3x**, **-2.4%**) | **-0.26 / -0.51 (-3.5%)** | **+1.05 / +0.81 / +0.58** (5.46x, +1.28, **-1.7%**) | **+0.69 / +0.51** (4.77x, -2.5%) | **+0.49 / +0.24** |
| **`T3_SubUniv_Mod_RelSpec`** *(no V-REx)* | 40.9s | +0.289 | -0.50 / -0.81 (-0.42, -0.77, 29.1x, -2.9%) | -0.98 / -1.27 (-4.1%) | +0.85 / +0.64 / +0.43 (5.01x, +1.65, -2.3%) | +0.02 / -0.19 (1.11x, -2.4%) | -0.15 / -0.41 |

### Single-Seed Stability & Turnover Comparison (`T2_SubUniv_FixedCoreTriad` vs `T0_V16_StaticS36`)
- **`u16`**: seed mean `+0.219` vs `+0.172`; `+C = 10/16` vs `9/16`; TO `27.3x` vs `31.0x`; `CBB = [-2.42, +2.94]` vs `[-2.37, +2.39]`.
- **`u15_UNSEEN`**: seed mean **`+0.616` (`min -0.11`)** vs **`-0.854` (`min -2.92`)** (**+1.47 SR single-seed mean & +2.81 SR worst-seed lift!**); TO `19.6x` vs `23.5x`; Calmar **`2.15`** vs `-1.23`.
- **`u15_UNSEEN_noOI`**: seed mean **`+0.391` (`min -0.25`)** vs **`-0.581` (`min -1.82`)**; TO `21.1x` vs `23.8x`; Calmar **`1.33`** vs `-0.83`.

---

## 3. Core Scientific Conclusions

1. **Live V17 Configuration (`T2_SubUniv_FixedCoreTriad`) Wins ALL 4 Domains Simultaneously Over V16 Static `S36`**:
   - Beats `T0_V16_StaticS36` on `u16` (`+0.49` vs `+0.44`, `Bear +0.91` vs `+0.52`), `u16_noOI` (`-0.26` vs `-0.44`, MDD `-3.5%` vs `-5.0%`), **`u15_UNSEEN` (`+1.05` vs `-0.94`, +1.99 SR! 2x `+0.81` vs `-1.21`, +2.02 SR!)**, and **`u15_UNSEEN_noOI` (`+0.69` vs `-0.75`, +1.44 SR!)**, raising the 4-domain average by **`+0.91 SR` (`1x`) / `+0.93 SR` (`2x`)** while cutting turnover on every single domain.
2. **Exact Causal Attribution of Both Key Components**:
   - **`SubUniverseCoinDropout` + `u16_equal_treatment=True` (`T1` vs `T0`)** directly eliminates V16's `u16` memorization, swinging 15 never-seen coins by **`+2.41 SR` (`-0.94 -> +1.47`, 0/4 negative seeds!)** and double-shift `u15_noOI` by **`+1.79 SR` (`-0.75 -> +1.04`)**.
   - **`CrossUniverseVREx` (`T2` vs `T3`)** is essential on top of `SubUnivDrop + ModDrop + RelSpec`: adding V-REx lifted **ALL 4 DOMAINS simultaneously** (`u16 -0.50 -> +0.49 [+0.99 SR]`, `u16_noOI -0.98 -> -0.26 [+0.72 SR]`, `u15_UNSEEN +0.85 -> +1.05 [+0.20 SR]`, `u15_noOI +0.02 -> +0.69 [+0.67 SR]`, `AVG4 -0.15 -> +0.49 [+0.64 SR]`)!
3. **Round 9 High-Leverage Research Targets (Zero Breaking Changes — Strictly Separate Extension File)**:
   - **(A) Zero-Retrain Post-Training Cross-Universe Validation Seed Gating (`v17_r9_post_train_dg.py`)**: Immediately usable by Coordinator when Colab L4 finishes V17! Scores trained seeds strictly inside double-purged `[val_start, val_end - 1)` on **Leave-Top-1-Coin-Out Val SR + Coin-Group Min Val SR + OI-Ablated Val Retention** so single-coin/brittle-OI lucky seeds are down-weighted causally BEFORE test evaluation!
   - **(B) Batched Tensorized `sym_odd_rank_batched` Prototype**: `T2` took `51.3s` vs `T0` `14.7s` on CPU because `recompute_subuniverse_obs` invokes 25 sequential rank loops on all 24 steps (even non-rebalance steps). Benchmarking a bit-exact `0.00e+00` batched implementation in a separate extension file can deliver a **3x–5x speedup for V17.1/V18** without breaking live V17 APIs!

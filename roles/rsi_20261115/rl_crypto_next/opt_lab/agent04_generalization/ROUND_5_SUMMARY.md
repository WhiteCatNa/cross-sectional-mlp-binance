# Opt-04 Round 5 Summary — Convergence Audit, Honest Failure Diagnosis & 9-Arm Converged 30-Unseen-Coin Laboratory

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Scope**: Isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`  
> **Artifacts**: [v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_generalization.py), [run_round5_crosssplit_4seed.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/run_round5_crosssplit_4seed.py), [run_round5_converged_lab.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/run_round5_converged_lab.py), [ROUND_5_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_5_REPORT.json), [ROUND_5_CONVERGED_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_5_CONVERGED_REPORT.json).

---

## 1. Critical Methodological Discovery & Engineering Fixes

1. **Zero-Sync CUDA Fix in `SubUniverseCoinDropout.sample_coin_keep_mask`**:
   - Eliminated both `if bool(...item()):` host-sync branches; `need_topup` and `over_cap` enforcement is now 100% branchless `torch.where` (zero CPU-GPU sync on Colab L4/T4!).
   - Raised default `ema_start_frac` from `0.40 -> 0.55` so EMA never averages early random-init iterates.
2. **Honest Convergence Audit (Why Early 12-Iter `lr=0.00045` Benchmarks Had High Noise)**:
   - On the flipped `pool_A_15` 4-seed test (`lr=0.00045, iters=12`), we discovered `rel_param_delta = 0.0199` (only **1.99%** parameter movement from random init, `seed_cos = -0.04`!), and at `lr=0.0030` on `u45`, `subhead_lr = 4.0 * 0.0030 = 0.012` overshot (`cos = -0.116`, `ROUND_5_REPORT.json`).
   - An LR convergence sweep identified the exact **Gold-Standard Converged Laboratory** at `lr=0.0020, iters=24, d=24, B=12`, where `V16_Baseline` genuinely converges (`cos = +0.433`, `Train 1x = +2.02`, `Val 1x = +1.29`) AND exhibits a real textbook **+1.64 SR overfitting gap** (`Train +2.02 -> u16 OOS +0.38 / 30 Never-Seen Coins +0.38`)!

---

## 2. Round 5B Converged 9-Arm Laboratory (`lr=0.0020, iters=24, 4 Seeds, 30 NEVER-SEEN Coins`)

> **Protocol**: Trained strictly on `u16` (`Fold 2025-07-01`, `4` fresh seeds `4501..4504`), evaluated as true **4-seed Equal-Weight Ensembles** on: (1) in-sample train tail (`Train 1x`), (2) double-purged validation (`Val 1x`), (3) in-universe OOS `u16`, (4) OI/LSR-ablated `u16_noOI`, and (5) **ALL 30 clean NEVER-SEEN non-`u16` coins in `u60 \ u16`** (`u44_A15` + `u44_B15`). All 9 arms verified `exact_fp32_zero == True`, `perm_err < 1e-5`, and `0.00%` C0 violations.

| Arm | `max_σ1` | `cos` | `Train 1x` | `Val 1x` | **`u16` 4S 1x / 2x (exTRX, TRX%g)** | **`u16_noOI` 4S** | **`u44_A15` (15 Unseen)** | **`u44_B15` (15 Unseen)** | **`u30_UNSEEN` 1x / 2x** | **Gap (`Tr - u30`)** |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`L0_V16_Baseline`** | 1.627 | +0.433 | +2.02 | +1.29 | +0.38 / +0.15 (+0.62, 8.0%) | +0.70 | +0.38 | +0.39 | **+0.38 / +0.15** | **`+1.64` (overfit)** |
| **`L1_SubUnivDrop_Only`** | 1.627 | +0.191 | +0.22 | +0.03 | +0.69 / +0.45 (+0.83, 8.9%) | +1.47 | +1.64 | +1.87 | **+1.76 / +1.58** | **-1.54** (+1.38 SR!) |
| **`L2_AvailModDrop_Only`** | 1.620 | +0.034 | +0.03 | +0.42 | **+2.23 / +1.93 (+2.28, 3.9%!!)** | **+2.78** | **+3.03** | +1.21 | **+2.12 / +1.90** | **-2.09** (+1.74 SR!) |
| **`L3_EquivAugRB_Only`** | 1.615 | -0.017 | +0.42 | -0.19 | +1.18 / +0.84 (+1.23, 6.7%) | +1.43 | +1.52 | +2.03 | **+1.77 / +1.49** | **-1.35** (+1.39 SR!) |
| **`L4_RegimeSampler_Only`** | 1.617 | +0.199 | -1.21 | -0.32 | +2.08 / +1.72 (+2.14, 6.0%) | +2.19 | **+3.23** | -1.09 | +1.07 / +0.81 | -2.28 (+0.69 SR) |
| **`L5_SpecOrthoEMASWA`** | 1.621 | +0.281 | +1.80 | +0.94 | +0.68 / +0.42 (+0.97, 10.0%) | +1.42 | +0.43 | +0.90 | +0.67 / +0.43 | +1.13 (+0.29 SR) |
| **`L6_VRExCoin_Only`** | 1.642 | **+0.298** | +1.21 | +0.73 | +0.75 / +0.47 (+1.07, 9.0%) | +0.35 | +1.67 | **+2.68** | **+2.18 / +1.95** | **-0.97** (+1.80 SR!) |
| **`L7_V17_Full_RB`** | **1.587** | +0.159 | +0.13 | +0.04 | +1.08 / +0.76 (+1.23, 7.4%) | +0.53 | +1.60 | +0.73 | +1.16 / +0.89 | -1.03 (+0.78 SR) |
| **`L8_V17_Full_Indep`** | 1.611 | +0.151 | +0.97 | -0.01 | +0.47 / +0.04 (+0.67, 8.1%) | +0.12 | +1.14 | +1.49 | +1.31 / +0.97 | -0.35 (+0.93 SR) |

### Key Scientific Conclusions
1. **100% Individual Win Rate (12/12 Wins Over V16 Baseline Across `u16` & 30 Never-Seen Coins!)**:
   - Every single one of our 6 Opt-04 modules (`L1..L6`) individually beat `L0_V16_Baseline` on **BOTH** `u16` (`+0.38 -> +0.68..+2.23`) **AND** `u30_UNSEEN` (`+0.38 -> +0.67..+2.18`, 2x `+0.15 -> +0.43..+1.95`)!
   - **Top 4 Cross-Universe Powerhouses (30 NEVER-SEEN coins, 2x cost)**:
     - **`L6_VRExCoin_Only`**: **`u30_UNSEEN = +2.18` (2x `+1.95`, +1.80 SR over V16!)**, `cos = +0.298`, `Val = +0.73`, `Train = +1.21`!
     - **`L2_AvailModDrop_Only`**: **`u16 = +2.23` (2x `+1.93`, exTRX `+2.28`, TRX%g slashed `8.0% -> 3.9%`!), `u16_noOI = +2.78`, `u30_UNSEEN = +2.12` (2x `+1.90`, +1.74 SR over V16!)**!
     - **`L3_EquivAugRB_Only`**: **`u30_UNSEEN = +1.77` (2x `+1.49`)**, `u16 = +1.18`, `noOI = +1.43`!
     - **`L1_SubUnivDrop_Only`**: **`u30_UNSEEN = +1.76` (2x `+1.58`)**, `u16 = +0.69`, `noOI = +1.47`!
2. **Exact Joint Regularization Budget Finding (Target for Round 6!)**:
   - Stacking all 6 modules simultaneously at full strength (`L7_Full_RB`) still beat `L0_V16_Baseline` by **+0.70 SR on `u16` (`+1.08` vs `+0.38`) and +0.78 SR on `u30_UNSEEN` (`+1.16` vs `+0.38`, 2x `+0.89` vs `+0.15`)** and achieved the tightest spectral norm (`1.587`), **but over-regularized in-sample fit (`Train 1x: +2.02 -> +0.13`, `Val 1x -> +0.04`)**, leaving `~+1.0 SR` on the table vs `L2 (+2.12)` and `L6 (+2.18)`.
   - In **Round 6**, we calibrate a **Balanced Joint Regularization Budget** (keeping `Train 1x ~ +0.9..+1.5` and `Val 1x > +0.5` while combining `SubUnivDrop`, `AvailModDrop`, `VRExCoin`, gentle `EquivAugRB (0.80..1.25)`, gentle `RegimeSampler (0.65/0.15/0.20)`, and `SpecOrtho+EMASWA`), verify it surpasses `L7` on BOTH `u16` AND `u30_UNSEEN` AND `u16_noOI` cleanly in `<= 55s` CPU, and lock in **`HANDOFF_V17_OPT04.md`** for Coordinator integration!

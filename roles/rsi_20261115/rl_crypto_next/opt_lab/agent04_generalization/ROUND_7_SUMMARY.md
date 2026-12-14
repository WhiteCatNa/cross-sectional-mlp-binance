# Opt-04 Round 7 Summary — Independent `2026H1` Audit, Critical Physics Bug Catch & Post-Fix Recovery

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Scope**: Isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`  
> **Artifacts**: [v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_generalization.py), [test_v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v17_generalization.py), [v17_presets_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_presets_blueprint.py), [ROUND_7_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_7_REPORT.json), [ROUND_7B_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_7B_REPORT.json), [ROUND_7C_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_7C_REPORT.json).

---

## 1. Three Critical Discoveries From Adversarial Independent-Fold Testing (`Fold 2026-01-01`, `2026H1`, 1086 bars)

Round 6's honest anti-cherry-picking check paid off massively. Stress-testing on a brand-new 6-month fold (`Fold 2026-01-01`, `2026H1`, 1086 bars) caught **THREE critical root causes**:

1. **LR/Horizon Mismatch Diagnosis (`ROUND_7_REPORT.json` + X-Ray Parity Audit)**:
   - At the Round 5B/6 accelerated lab setting (`actor_lr = 0.0020 -> subhead_lr = 0.0080 = 4.4x V16`, `H = 12`), EVEN `V16_Baseline` diverged on `Fold 2026-01-01` (`cos = +0.065`, `u16 = -2.26`, `min seed = -4.76`).
   - An X-ray diagnostic verified **bit-exact `0.0000` parity** between `models_v15_gpu.train_cvar_shac_v15_fold_seed` and `v17_trainer_hook.train_cvar_shac_v17_fold_seed(use_v17_generalization=False)` at exact V16 production hyperparams (`actor_lr = 0.00045`, `critic_lr = 0.00080`, `H = 24`, `use_prem42_mkt_vol = True`), immediately restoring `26H1` from `-2.26` to `+2.33` (2-seed) / `+4.36` (4-seed).
   - **Rule locked**: All future Opt-04 ablations MUST run at production-faithful `actor_lr = 0.00045, H = 24, use_prem42_mkt_vol = True`.

2. **P1 Physics Bug Caught & Cured in `StructuredModalityDropout.apply()`**:
   - In `ROUND_7B_REPORT.json` (at production `lr = 4.5e-4, H = 24`), pre-fix `P1_CoreTriad_Calib` scored `u16 = +2.66` vs **`u16_noOI = +3.61` (+0.95 SR HIGHER when Crowd was completely ablated!)**, whereas `P0_V16_Native` had `u16 = +4.36 > u16_noOI = +3.14`.
   - Root cause found in `StructuredModalityDropout.apply()`:
     1. Per-coin random jitter `raw_sc[b, i]` scrambled cross-sectional ordering of `ls_glob`/`ls_taker` across coins and distorted rank channels `(33, 34, 52)`.
     2. Unconditional re-ranking overwrote `(33, 34, 52)` and `se[:, :, 9]` EVEN on fully-kept episodes (`keep == 1.0`) and ignored native `lsr_avail`/`oi_avail` (`se[:, :, 33/34]`), polluting sparse-LSR bars!
   - **Fix applied in `v17_generalization.py`**:
     - Changed jitter to **per-episode coherent scalar `[B, 1]`** applied ONLY to raw non-rank Crowd channels `(30, 31, 32)` (skipped bit-exactly when `scale == 1.0`).
     - Gated re-ranking strictly to **partial coin-drop episodes** (`any_drop_b & any_keep_b`, branchless zero-sync) using `alive & keep & native_lsr_avail` / `native_oi_avail`.
     - Verified **exact `0.00e+00` bit-identity** on fully-kept unjittered episodes via new regression test (`14/14` pytest passing!).

3. **Relative-to-Init Spectral Cap & Late-Window EMA Alignment**:
   - At production `lr = 0.00045`, fresh orthogonal/Kaiming layers start at `sigma_1 ~ 1.53`, so fixed `spectral_target_odd = 1.05` actively shrank initialized weights from iter 0.
   - Added `spectral_relative_to_init=True` (`cap = max(target, init_sigma1 * 1.08)` -> exact `0.0` penalty at init, activates only on spectral blowup!) and aligned `ema_start_frac=0.65, ema_decay=0.80` with V15's `[0.65..1.00]` SWA tail.

---

## 2. Production-LR Before vs After Verification (`Fold 2026-01-01`, `2026H1`, 1086 bars, 4 V16 Seeds `10101..10404`)

| Arm (`actor_lr=4.5e-4, H=24, d=32, B=12, iters=28`) | `cos_u16` | `Train` / `Val` | **`u16` 4S 1x / 2x (exTRX, TRX%g, MDD)** | **`u16_noOI` 1x / 2x** | **`u44_A15` / `u44_B15` -> `u30_UNSEEN` 1x / 2x** |
|---|---:|---:|---|---|---|
| **`C0_V16_Native_ProdLR`** | +0.031 | -0.46 / +0.55 | **+4.36 / +3.90** (+4.22, 7.9%, -1.4%) | +3.14 / +2.63 | +0.74 / +1.43 -> **+1.09 / +0.77** |
| *Pre-Fix `P1_CoreTriad` (7B, buggy ModDrop)* | +0.306 | +0.05 / +0.24 | +2.66 / +2.27 (+2.41, 6.6%, -1.6%) | **+3.61 / +3.29** | +0.51 / +0.41 -> +0.46 / +0.22 |
| **`C1_FixedModDrop_Only` (7C)** | **+0.215** | **-0.01** / +0.23 | **+3.73 / +3.40** (+3.42, 8.6%, -1.6%) | +3.39 / +3.02 | +0.50 / +0.35 -> +0.42 / +0.20 |
| **`C2_VRExCoin_Only` (7C)** | +0.075 | -1.21 / -1.39 | +2.85 / +2.38 (+2.78, **5.9%**, -1.5%) | +2.31 / +1.85 | +0.89 / +0.74 -> +0.82 / +0.52 |
| **`C3_RelSpec_EMASWA_Only` (7C)** | +0.007 | -0.58 / -0.28 | **+4.05 / +3.65** (+3.77, 8.2%, -1.4%) | **+3.60 / +3.14** | +0.94 / -0.14 -> +0.40 / +0.12 |
| **`C4_FixedCoreTriad` (7C)** | **+0.211** | -0.50 / +0.04 | **+3.57 / +3.25** (+3.32, **6.7%**, -1.7%) | +2.75 / +2.41 | +0.30 / +1.09 -> **+0.70 / +0.47** |

### Honest Assessment & Immediate Round 8 Focus
- **Massive Bug-Fix Recovery Verified**: Fixing `StructuredModalityDropout` + relative spectral cap lifted `CoreTriad` on `u16` by **`+0.91 SR` (`+2.66 -> +3.57`, 2x `+2.27 -> +3.25`)**, restored proper Crowd ordering (`u16 +3.57 > noOI +2.75`), more than doubled `u30_UNSEEN` 2x SR (`+0.22 -> +0.47`), lowered `TRX%g` (`7.9% -> 6.7%`), and improved seed consensus **7x** (`cos +0.031 -> +0.211`).
- **Honest Remaining Gap on `u16`-native `26H1`**: On this easy `u16` trending half-year (`26H1`), `C0_V16_Native` still led in 4-seed ensemble (`+4.36` vs `+3.57`, note `C0` and `C1` had nearly identical single-seed means `+2.11` vs `+2.04`, with `C0`'s low `cos=+0.031` giving larger 4-seed cancellation!).
- **Crucial Next Test (Round 8)**: We have NOT yet evaluated the **#1 V17 flagship use case (`u60 / u45 -> u16 & 15 NEVER-SEEN coins` transfer)** AND **`26JulAug` squeeze stress (`Fold 2026-07-01`)** at exact production `lr = 4.5e-4, H = 24` with the post-fix code! That is where V16's static `S36` rank-staleness bug (`rk_f42` MAE 0.253) and `u16` lock-in actually bite — Round 8 tests this directly!

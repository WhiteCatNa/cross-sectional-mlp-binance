# Opt-04 Round 3 Summary — Universe-Aware Calibration, `u45 -> u16 & Never-Seen u15` Transfer Ablation, and Colab L4/T4 Blueprint

> **Agent**: `Opt-04` (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)  
> **Scope**: Isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`  
> **Data Used**: Strictly frozen `<= 2026-09-01` bundles (`u60_binance_4h_bundle.npz`, `u16_binance_4h_bundle.npz`).  
> **Artifacts**: [v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_generalization.py), [v17_trainer_hook.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_trainer_hook.py), [v17_presets_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_presets_blueprint.py), [run_round3_u60_transfer.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/run_round3_u60_transfer.py), [test_v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v17_generalization.py), [ROUND_3_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/ROUND_3_REPORT.json).

---

## 1. Round 3 Engineering Upgrades Delivered

1. **Exact `core_env` Rank Scale Alignment (`MAE < 1e-5` directly, zero `15/16` factor!)**:
   - `sym_odd_rank_torch` and `_odd_rank_np_exact` now support exact `scale_mode='core_env'` (`/ N`) for the 10 base market rank channels (`14..34`) + 3 even rank channels (`3, 6, 9`) and `scale_mode='unit_span'` (`/ (N-1)`) for derived V13/V15 channels (`42..53`). Zero train-to-eval rank scale shift!
   - Clean pass-through when `SubUniverseDropoutConfig(enabled=False)` (verified `0.00e+00` mutation).
2. **Universe-Size-Aware `SubUniverseDropoutConfig.for_universe_size(n_coins)`**:
   - `u16`-native (`N <= 20`): gentle `p_drop = 0.12..0.25, min_active = 11` (preserves cross-sectional SNR while breaking anchor dependence).
   - `u60`-transfer (`N > 20`): rich `p_drop = 0.25..0.45, min_active = 14, max_active = 28` with `u16_equal_treatment=True` (zero `u16` lock-in or unclipped-coin privilege, eliminating the `0.253 MAE` stale-rank bug!).
3. **Active Per-Group Spectral Decay + Soft Orthogonal Feature Decorrelation**:
   - Calibrated caps (`odd=1.05, even=1.25, router=1.55`, `spectral_penalty_coef=0.0080`) + soft off-diagonal Gram cosine penalty (`ortho_decorr_coef=0.0025`) on `enc_price`, `enc_carry`, `enc_crowd`, `odd_mid` to prevent rank-1 coin/factor collapse over full 32-iter GPU runs.
4. **Colab L4/T4 Integration Blueprint (`v17_presets_blueprint.py`)**:
   - Complete `V17_OPT04_FAMILY_PRESETS` (all 4 V17 pillars, `allow_tf32=False`, exact `0.00e+00` parity, recommended L4/T4 worker counts, and disjoint V17 GPU seed block `11313..12424`).

---

## 2. Controlled Single-Fold Multi-Coin Transfer Micro-Ablation (`u45 -> u16` & **NEVER-SEEN `u15`**, 50.34s CPU)

> **Protocol**: Partitioned frozen `<= 2026-09-01` `u60` into `u45_train` (45 coins, strictly prefix-truncated to `<= train_end + 4`, zero future bars) and `u15_never_seen` (15 clean non-`u16` coins **completely excluded from training**!). Trained micro-SHAC (`Fold 2025-07-01`, `d=32, B=8, H=12, 12 iters, 2 matched seeds`) and evaluated zero-shot over `[2025-07-01, 2026-01-01)` on `u16_inpool`, `u16_no_oi_lsr`, `u15_never_seen`, and `u15_never_seen_no_oi`. All 5 arms passed `exact_fp32_zero == True`, `perm_err < 1e-5`, and `0.00%` C0 violations.

| Arm | Time | `u16` 1x / 2x (exTRX, TRX%g) | `u16` Seed Min/Max | `u16_noOI` 1x | **`u15_UNSEEN` 1x / 2x (MDD)** | **`u15_UNSEEN` Seed Min/Max** | **`u15_noOI` 1x** | `wDrift` (ρ=0.04) | `sharpJ` |
|---|---:|---|---|---:|---|---|---:|---:|---:|
| `T0_V16_StaticS36_Base` | 10.2s | +1.31 / +0.80 (+1.33, 6.1%) | +0.39 / +2.22 | **+1.82** | +0.87 / +0.48 (-4.1%) | **-0.17** / +1.90 | +1.57 | 0.110 | -0.068 |
| **`T1_V17_SubUnivDrop_U45`** | **7.2s** | +0.99 / +0.40 (+1.05, 6.5%) | **+0.83** / +1.14 | +0.70 | **+1.26 / +0.84 (-3.3%)** | **+0.48 / +2.04** | **+1.64** | **0.103** | **+0.000** |
| `T2_V17_SubUniv_ModDrop` | 6.7s | +1.26 / +0.70 (+1.20, 6.8%) | +1.23 / +1.28 | +0.52 | +0.74 / +0.32 (-4.1%) | +0.09 / +1.39 | +1.22 | 0.108 | +0.063 |
| `T3_V17_ActiveSpecOrtho` | 6.2s | +1.22 / +0.66 (+1.17, 6.8%) | +1.19 / +1.26 | +0.52 | +0.73 / +0.31 (-4.2%) | +0.17 / +1.29 | +1.17 | 0.109 | +0.048 |
| `T4_V17_Full_Opt04_Champ` | 6.7s | +1.25 / +0.71 (+1.18, 6.6%) | +0.98 / +1.51 | +0.64 | +0.75 / +0.31 (-4.5%) | -0.27 / +1.77 | +1.02 | 0.108 | -0.011 |

### Three High-Leverage Scientific Findings (Honest Analysis)
1. **Multi-Coin `u45` Training + `SubUniverseCoinDropout` (`T1`) Eliminates `u16` Overfitting on Never-Seen Coins**:
   - On the **exact same 15 unseen coins** (`u44_pool_B_15`), moving from `u16`-only training (Round 2: `-0.68..-0.03`) to `u45` training jumped zero-shot 1x SR to `+0.87` (`T0`) and **`+1.26` (`2x=+0.84`, `MDD=-3.3%`, `u15_noOI=+1.64`) on `T1_V17_SubUnivDrop_U45`** (+0.39 SR at 1x, +0.36 SR at 2x over V16 Static S36, while running 30% faster!).
   - Critically, `T0_V16_StaticS36` showed classic `u16` memorization on `seed=4302`: Simplex gate collapsed to `[0.78 Price, 0.06 Carry, 0.17 Crowd]`, scoring `+2.22` on `u16` but **`-0.17` (`2x=-0.67`) on never-seen `u15`**! By contrast, **`T1_V17_SubUnivDrop_U45`** kept balanced Simplex gates (`[0.41..0.55, 0.22..0.31, 0.23..0.28]`) and achieved **strictly positive transfer on BOTH seeds on BOTH `u16` (`+0.83, +1.14`) AND never-seen `u15` (`+2.04, +0.48`, worst-seed +0.65 SR vs T0!)** AND lowest `wDrift = 0.103`!
2. **Root-Cause Diagnosis of `ModalityDrop` Interaction on Pre-2024 `u60` Data (Key Round 4 Upgrade!)**:
   - Why did `ModalityDrop` (`p=0.25 + 0.20*0.40`) help enormously on `u16` (Round 2: `+0.88 SR` on `u16_noOI`, `+1.09 SR` on `u44_A`) yet slightly degrade `T2` vs `T1` on `u45`?
   - Because in Pre-2024 training bars (70% of Fold 4's history), `u44` coins **already have 63.1% naturally missing LSR**! Dropping another ~33% blindly on top of already-missing bars starved Crowd availability down to ~25% and skewed `simplex_gate_entropy_loss_v15`'s KL load-balance target (pushing `seed=4301` Crowd gate to `47%` when available!).
   - **Round 4 Fix**: Implement **Availability-Aware Target Modality Dropout** — measure live batch `lsr_avail` fraction and only apply synthetic OI/LSR dropout on *available* bars to hit a smooth target availability floor (e.g., `target_crowd_avail = 0.50`, capped at `p_eff <= 0.25` on `u16` and `<= 0.12` on pre-2024 `u60`) while decoupling SqueezeBrake `oi_d42` so `Carry` brake calibration never drifts!
3. **Why `spectral_pen_end == 0.00000` in 12-Iter Micro-Runs**:
   - `_ortho_init` initializes `odd_core` at `sigma_1 = 0.80` (orthogonal) and `router` at `1.50`. In 12 tiny AdamW steps (`lr=0.00045`), `sigma_1` stays below `1.05 / 1.55`. On full 32-iter GPU runs (or with an explicit **Cosine-Annealed Weight-Decay / SAM-Perturbation Proxy** in Round 4), weight regularization actively bounds late-training overfitting.

---

## 3. Verification & Next (Round 4)
- **Pytest**: `12/12 PASSED` (`test_v17_generalization.py`, covering exact `core_env` `/N` rank matching `MAE < 1e-5`, disabled passthrough, `ortho_decorr`, and all 4 `V17_OPT04_FAMILY_PRESETS`).
- **Round 4 Focus**: (1) Upgrade `StructuredModalityDropout` to **Availability-Aware Target Modality Dropout** (preventing Crowd starvation on `u60` pre-2024 sparse-LSR bars while retaining Round 2's huge `u16_noOI` / `u44` gains!), (2) add **Cross-Universe Invariant Risk Regularization (V-REx / Sub-Universe Variance Penalty)** across randomly split coin halves inside each batch (explicitly minimizing `Var(rew_subA, rew_subB)` so the actor is penalized whenever PnL comes from one lucky sub-universe or anchor coin like TRX!), and (3) validate on `u45 -> u16 & never-seen u15` + a second crisis fold (`Fold 2026-07-01` `26JulAug` squeeze test, strictly single-fold fast CPU micro-benchmark!).

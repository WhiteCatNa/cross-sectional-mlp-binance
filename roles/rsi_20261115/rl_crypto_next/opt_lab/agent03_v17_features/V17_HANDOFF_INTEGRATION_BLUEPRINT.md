# V17 Handoff Integration Blueprint — Orthogonal Market-Physics & 4-Stream Actor (`Opt-03`)

> **Status**: Production-Ready Release Candidate (Verified across Rounds 1–5; `114` total odd laws scanned, `100%` pre-2024 mechanically train-locked, `6/6` pytest PASSED, `0.00e+00` caus/odd/even/perm/dead across `u16`, `u60`, and BTC-absent bundles, charter grep CLEAN).
> **Isolated Source Modules** (copy/import directly into `models_v17_gpu.py` / `train_v17_gpu.py` during Coordinator integration):
> - Feature Tensor Builder: [v17_physics_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_physics_features.py)
> - 4-Stream PyTorch Actor & 4 Pillar Blueprints: [v17_actor_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_actor_blueprint.py)
> - Unit & Invariant Suite: [test_v17_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/test_v17_features.py)

---

## 1. Exact State Tensor Expansion (Zero Bundle SHA Change!)

Replace `compute_derived_physics_v15_panels(bundle)` with `compute_derived_physics_v17_panels(bundle)`:
- **State ODD dim**: `54 -> 67` (`42` base+port + `12` V15 + **`13` V17 new channels `54..66`**).
- **State EVEN dim**: `37 -> 42` (`30` base+port + `7` V15 + **`5` V17 new regime gates `37..41`**).
- **BTC-Absent Universe Safe**: Zero `btc_idx` hardcoding in all 13 new odd + 5 new even channels; `compute_derived_physics_v17_panels` also respects `getattr(bundle, 'btc_ref_ret1', None)` with equal-weight market fallback when `btc_idx` is outside `[0, N)`.

### Channel Map (New V17 Channels)

| Ch | Type | Name | Physics Family | `+24h` Lag Retention | Corr vs `V16_Fam1` | Routed Stream(s) |
|---:|---|---|---|---:|---:|---|
| 54 | ODD | `v17_basis_fip168_bneut` | Beta-Neut 28d Basis Persistence | `97.8%` | `+0.37` | `CARRY`, `BASIS_ONLY` |
| 55 | ODD | `v17_calm_basis_bneut_e42` | Beta-Neut Slow Calm-Basis (`1 - prem_rng`) | `101.0%` | `+0.32` | `CARRY`, `BASIS_ONLY` |
| 56 | ODD | `v17_bf_disloc_slow_e84` | Slow Signed Basis-minus-Funding Dislocation | `99.1%` | **`+0.10`** | `CARRY` |
| 57 | ODD | `v17_oi_pos_basis_e84` | 3-Way OI-Amplified Basis (`relu(oi_d42)`) | `98.8%` | `+0.28` | `CARRY` |
| 58 | ODD | `v17_oi_idio42_build` | Crowded OI × Idio42 Leverage-Build Fade | `108.1%` | **`-0.10`** | `CROWD`, **`ORTHO_NONBASIS7`** |
| 59 | ODD | `v17_jump_asym_84` | Idiosyncratic Tail-Jump Semi-Var Fade | `97.1%` | **`-0.10`** | `PRICE`, **`ORTHO_NONBASIS7`** |
| 60 | ODD | `v17_smooth_minus_jump84` | Smooth Continuous Semi-Var minus Tail-Jump | `75.2%` | `+0.27` | `PRICE`, **`ORTHO_NONBASIS7`** |
| 61 | ODD | `v17_qv_log_rsj_168` | Volume-Weighted Log Semi-Variance Ratio | **`127.3%`** | **`-0.27`** | `PRICE`, **`ORTHO_NONBASIS7`** |
| 62 | ODD | `v17_basis_sq_breakout_e24` | Basis-Opposed Squeeze-Breakout (Opt-09 #1) | `87.6%` | `+0.47` | `PRICE_CLEAN` (sealed out of `PURE`) |
| 63 | ODD | `v17_amihud168_orth_zid` | Drift-Orthogonalized Amihud Thin-Book Impact | **`104.9%`** | `+0.29` | `PRICE`, **`ORTHO_NONBASIS7`** |
| 64 | ODD | `v17_wyckoff_ami_qv_om42` | Zero-Mom Wyckoff Stealth-vs-Climax Spread | **`105.2%`** | `+0.27` | `PRICE`, **`ORTHO_NONBASIS7`** |
| 65 | ODD | `v17_core_minus_es_168` | Robust L-Moment Core minus Tail ES | **`100.9%`** | **`+0.04`** | `PRICE`, **`ORTHO_NONBASIS7`** |
| 66 | ODD | `v17_jensen_concave_168` | Jensen Concave Log-Return Tail-Damping | `84.6%` | `+0.47` | `PRICE_CLEAN` |
| 37 | EVEN | `v17_e_pc1_absorb` | Causal Rolling PC1 Absorption Ratio `λ1 / N` | — | — | Macro Simplex Gate (Basis collapses at high PC1) |
| 38 | EVEN | `v17_e_oi_liq_stress` | OI-Collapse Liquidation Cascade Hazard | — | — | Universal Risk Brake (Train & OOS) |
| 39 | EVEN | `v17_e_peer_disp_mag` | Peer-Cluster Idiosyncratic Dispersion Mag | — | — | Cross-Sectional Opportunity Gate |
| 40 | EVEN | `v17_e_sq_breakout_alarm` | Basis-Opposed Vol-Breakout Squeeze Alarm | — | — | Opt-09 #1 Squeeze Detector (`Basis +0.77->+3.69`) |
| 41 | EVEN | `v17_e_asym_beta_mag` | Ang-Chen-Xing Asymmetric Beta Dispersion | — | — | Structural Tail-Hazard Gate |

---

## 2. Recommended 4 Structurally Orthogonal V17 GPU Pillars (Solves V16's `0.973` `Fam1/Fam4` Collapse!)

1. **`V17_Fam1_Full4Stream_CleanPrice_S36_24h`** (`u60->u16`, `reb=6`): All 4 streams active (`PRICE_V17_CLEAN_IDX` **dropping toxic `ch 2 mom_6` & `ch 14 rk_m6`** per Opt-09 + `CARRY_V17_FULL_IDX` + `CROWD_V17_IDX` + `ORTHO_PHYSICS_V17_NONBASIS_IDX`), all 5 new even gates!
2. **`V17_Fam2_u16_V17SlowBasisOnly_24h`** (`u16-native`, `reb=6`): Sealed `CARRY_V17_BASIS_ONLY_IDX` (upgraded with `ch 54, 55`), `hard_mask_price=True, hard_mask_crowd=True, hard_mask_ortho=True`.
3. **`V17_Fam3_u16_CleanPriceBasis_Slow36h`** (`u16-native`, `reb=9`): `PRICE_V17_CLEAN_IDX` + `CARRY_V17_BASIS_ONLY_IDX`, `hard_mask_crowd=True, hard_mask_ortho=True`.
4. **`V17_Fam4_Sealed_OrthoNonBasis7_S36_48h`** (`u60->u16`, **`reb=12` = 48h!**): **REPLACES redundant `V16_Fam4`!** Strictly sealed `hard_mask_price=True, hard_mask_carry=True, hard_mask_crowd=True, hard_mask_ortho=False` (zeros all carry/crowd/basis/OI-alarm even channels -> verified `0.00e+00` leak!). Standalone zero-RL prior achieves `u16 1x/2x/3x=+1.42/+1.25/+1.07`, `u60 +1.44/+1.23/+1.02`, **`+24h` lag retention = `102%`**, **`+48h` retention = `106%`**, and **`0.05–0.10` correlation across ALL 6 V7–V16 Grand Apex Ensembles**, lifting `V7toV16_Hier2L_Bal_8p5` from `+2.61 -> +2.75` (`P(SR+)=97.1%, P(MDD+)=99.9%`)!

## 3. Pre-Launch Verification Checklist (Already Passing!)

- [x] `allow_tf32 = False`, `cudnn.allow_tf32 = False` enforced in `enforce_exact_fp32_v17()`.
- [x] `caus_err == 0.00e+00`, `odd_err == 0.00e+00`, `even_err == 0.00e+00`, `perm_err == 0.00e+00`, `dead_err == 0.00e+00` on `u16`, `u60`, `noBTC+ref`, and `noBTC_none`.
- [x] All 4 `StreamNormSimplexV17Actor` blueprints pass `mu_sign_odd == 0.00e+00`, `q10_sign_even == 0.00e+00`, `perm_err <= 1.79e-07` on `N=(60, 16, 15)`.
- [x] `V17_Fam4` strict sealing verified `0.00e+00` under `50x` Price/Carry/Crowd corruption.
- [x] Zero-RL `V17_NonBas7` & `V17_Static50` survive `ex-Top1/Top2/Top3` breadth stress AND `+48h` execution lag (`99%–106%` gross retention!).

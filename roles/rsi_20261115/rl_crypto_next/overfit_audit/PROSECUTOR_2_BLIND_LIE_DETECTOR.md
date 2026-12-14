# Overfit Prosecutor 2 — True Blind Lockbox & Unseen-Coin Lie-Detector Audit Report

> **Auditor**: `Overfit-Prosecutor-2 (True Blind Lockbox & Unseen-Coin Lie-Detector Auditor)`  
> **Firewall Policy**: Strictly ONE-WAY read-only audit. ZERO writes outside `overfit_audit/`, ZERO RL training, ZERO parameter retuning, exact frozen `opt_lab` defaults.  
> **Machine Artifact (v2 Colab Clean-Room Verified)**: [PROSECUTOR_2_BLIND_LIE_DETECTOR.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_2_BLIND_LIE_DETECTOR.json) (`SHA-256: 8de4d02f1b83faf1ba61516b7fa72a2530ed0f54117ffea5c852eca23a5aca53`; original v1 preserved in `v1_baseline_archive/` with `SHA-256: bb9801b0d7760b423a0690daafcfc1ac2d9072ffd796159bcfe91dc16dcc9bee`)  
> **Audit Script**: [prosecutor2_blind_liedetector.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor2_blind_liedetector.py)

---

## Executive Verdict — Strict 3-Tier Epistemic Separation (Evidence & Uncertainty First)

**Direct, Uncertainty-Calibrated Answer: Exploratory `u16 <= 2026-09` headlines (`+2.61 -> +3.05 -> +3.40`) are SEVERELY INFLATED (~2x–3.5x above blind point estimates), several high-profile `opt_lab` claims FAILED outright on the untouched blind lockboxes, AND across 102-day, 1-year, and 2.67-year blind lockboxes almost every strategy's 95% confidence interval STILL INCLUDES ZERO — meaning the zero-effect null CANNOT be excluded at 95% confidence and NO deterministic live-return promise is justified.**

Three epistemic tiers must be kept strictly separate:
- **Tier A — Exploratory Reused Window (`u16 <= 2026-09`, `747..1,817` cumulative evaluations)**: Strictly exploratory; **CANNOT** be treated as independent confirmation of future performance.
- **Tier B — Unseen-Coin & Forward Blind Point Estimates (Lockboxes A/B/C/C-pre/D)**: Several simple, un-levered modules show consistently positive point estimates and turnover/MDD reduction across unseen coins and crashes (`V16_Fam2` BasisOnly, `Opt-03 NonBas7` 20% sleeve, unscaled `Opt-07 StrongDD_AutoHier + RP50`, `Opt-08 4h LOCKED_UNIFORM_R3_CFG`, `Opt-09 NoClone` + `Heavy-Side C0`), sharply outperforming failed/overfit modules (`CvxGARCH R4`, `PreStagV6`, `EqWt6`, `ch58/60/66`).
- **Tier C — Zero Effect Not Excluded at 95% Confidence**: Across **242** total blind strategy × window evaluations (Tests 1–3 across A, B, C, C-pre, D), **239 / 242 (`98.8%`)** have 95% block-bootstrap CIs that include `0` — including **`100%` (41/41)** of strategies on 365-day Lockbox C (`Opt08_on_RP50 = +1.38 [-0.58, +3.26]`, `Opt07_R3_GARCH = +1.80 [-0.08, +3.68]`) and **`100%` (41/41)** on 2.67y Lockbox D (`Opt08_on_Fam1 = +0.52 [-0.58, +1.65]`). Pre-OI Lockbox C-pre degrades near/below zero across nearly all strategies.
- **Window Dependence & Bootstrap Interpretation Warning (Mandatory Methodological Disclosure)**:
  - **Overlapping / Non-Independent Windows**: Lockboxes A, B, C, C-pre, and D are **NOT 4–5 independent replications**. Specifically: (i) **A (`u16`) and B (`Unseen-16`) share the exact same 102-day time window** (`2026-09-01..2026-12-11`, same BTC `-43.5%` crash); (ii) **D (`2024-01..2026-09`) is the exact union of C-pre (`2024-01..2025-09`) and C (`2025-09..2026-09`)**; and (iii) **C / C-pre / D share the exact same calendar macro period as exploratory `u16` and disjoint `u44`**. Across the entire audit there are only **2 non-overlapping time regimes** and **2 disjoint coin universes**.
  - **Paired Bootstrap Share ≠ Null-Imposed p-Value**: In `_paired_boot_delta`, resampling the observed series by 42-bar blocks without imposing $H_0: \Delta = 0$ yields the paired difference **`delta_sr_1x`** and its 95% interval **`[ci95_lo, ci95_hi]`** as the primary uncertainty summary. Any reported resample positive-difference share (`boot_pos_diff_frac`, legacy column `P`) describes ONLY the fraction of resamples with $\hat{\Delta}^* > 0$ — it is **NOT** a formal null-imposed permutation/hypothesis-test p-value or true out-of-sample win probability. See [AUDIT_CONCLUSION_AND_ERRATUM.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/AUDIT_CONCLUSION_AND_ERRATUM.md).

Six empirical findings proved by the blind lockboxes (Lockbox A: `u16` Forward `2026-09..12` BTC `-43.5%` crash; Lockbox B: `Unseen-16` Double-Blind `2026-09..12`; Lockbox C: `Unseen-16` Full-Year Live OI `2025-09..2026-09`; Lockbox D: `Unseen-16` Full `2.67y` `2024-01..2026-09`):

1. **Why `V16_Blind_Raw` dipped to `-0.13` on Lockbox A (`u16 2026-09..12`)**: Test 3 proves it was a **violent Idiosyncratic-Momentum factor crash (`Lin_P_IdioMom = -4.61` on A, `-1.95` on B, `-1.13` on C)** — NOT a collapse of Carry (`+2.86`) or Basis (`+1.91`). However, **zero-parameter `Lin_Equal4Laws` (`+0.36` on A, `+1.82` on B) BEAT 4-family Deep-RL `V16_Blind_Raw` (`-0.13` on A, `+1.44` on B)** because `V16_Fam1/3/4` over-loaded momentum on `u16`, while only the **sealed BasisOnly RL specialist `V16_Fam2` (`+1.30` on A, `+3.37` on B; both 95% CIs still include zero)** had strong positive point estimates.
2. **`Opt-03` Pure-Physics (`v17_physics_features.py` v4)**: The `34/34` (`100%`) streak **SHATTERED** (`6/13` positive on A, `8/13` on B, `9/13` on C, `3/13` on C-pre, `4/13` on D), and standalone `13-Law Core` collapsed to **`-0.29` (24h) / `-0.05` (48h)** on 2.67y `Unseen-16` (vs `+1.85/+1.92` on exploratory `u16`). **HOWEVER**, `Opt-03 NonBas7` delivered **`+2.28` (`2x=+2.13`, CI `[-0.87, +5.58]`) on the `u16` crash** and adding `20%` vol-matched `NonBas7` to `V16` **improved `1x` SR, `2x` SR, and cut MDD on `4/4` (100%) blind lockboxes**, led by 3 laws positive across all 4 main lockboxes (`ch61 qv_log_rsj`, `ch59 jump_asym`, `ch65 core_minus_es`).
3. **`Opt-07` Aggressive Vol-Scaling Overlays (`GARCH R3` & `CvxGARCH R4`) & Legacy `PreStagV6`**: **FAILED BOTH 2026-09..12 CRASH LOCKBOXES — EVEN WITH 2.67 YEARS OF WARM HISTORY!** Test 4 debunks the "cold-start only" excuse: on Lockbox A warm `CvxGARCH` crashed `-0.16 -> -1.07` (`GARCH -0.98`, `PreStagV6 -0.45`), and on Lockbox B `PreStagV6` & `CvxGARCH` actually *profited* during Sep 1–10 and then **collapsed strictly AFTER Sep 10 (`Sep10-Dec11 = -1.05` vs `Raw +0.83`)**. Meanwhile, **unscaled `Opt-07 StrongDD_AutoHier + RP50`** posted positive point estimates on BOTH crash lockboxes (`+0.84` on A, `+2.73` on B, `TO 7.5–16.5x`; both 95% CIs include zero), and **`Opt-07 GARCH R3` outperformed `R4 CvxGARCH` on `4/4` blind lockboxes**, showing R4's extra convex tail parameters (`k=1.8, th=1.55`) were overfit to `u16`'s 5–12 historical shock bars.
4. **`Opt-08` 4h `LOCKED_UNIFORM_R3_CFG` (FirmBlend + 10% `$25M` PartCap + Heavy-Side C0)**: **BLIND POINT-ESTIMATE COST/TURNOVER SHIELD (LEVEL & PAIRED 95% CIs STILL INCLUDE ZERO)** — slashed turnover **`-44% to -48%`** across all 4 slices (non-independent: A/B share time; D = C-pre ∪ C), improved `2x` and `3x` Sharpe point estimates across all 4 slices, and shifted `1x` by **`+0.16` (C, paired CI `[-0.30, +0.60]`) and `+0.22` (D, paired CI `[-0.04, +0.46]` — crosses zero)**, with positive rescue interactions (`I = +0.27..+0.65`) on top of `RP50` / `PreStagV6` (`RP50 + Opt-08 = +2.03` on Lockbox B, `TO = 9.1x`). Caveat: slight `0x` entry lag on 102d crashes (`-0.18..-0.26`), and **the 1h stack (`Opt-02` + `Opt-08 1h`, responsible for `+3.20 -> +3.40`) is 100% UNTESTED on blind data** (no 1h blind bundle exists).
5. **`Opt-09` Mechanistic Upgrades**: **`NoClone` (dropping `V16_Fam4`)** and **`Heavy-Side C0`** improved blind point estimates / enforced C0 hygiene cleanly (`NoClone`: A `Δ1x=+0.20 [-0.13, +0.55]`, B `Δ1x=+0.49 [-0.00, +0.98]`; `Sh50+NoClone+EMA25` on B `Δ1x=+0.51 [+0.04, +0.98]`, on A `+0.18 [-0.31, +0.71]`); **`EMA25`** is **MIXED/PARTIAL** (cuts TO `-20%` and lifts `3x` SR, minor `1x` lag on crashes); **`Equal-Seed Bagging (EqWt6)` / `Shrink50` FAILED to beat `Val-Gated` on `7/10` blind family slices** (`EqWt6` trailed `VG` on Lockboxes A, B, and D!).
6. **Uncertainty & Statistical Significance Boundary (No Deterministic Live Promise)**: Exploratory `u16` (`<=2026-09`) suffered heavy iterative reuse (`747..1,817` runs) and **cannot confirm future edge**. Even on full-year (365d) and 2.67y `Unseen-16` blind windows, 95% CIs still include `0` (`[-0.58, +3.26]` and `[-0.58, +1.65]`), so **zero true excess return cannot be excluded at 95% confidence**. Research-only reference point estimates for an un-levered core sit far below exploratory claims (`~+0.5..+1.4` across live-OI blind windows, with wide uncertainty bands extending below zero — NOT `+3.0..+3.4`, and NOT a live profit guarantee).

---

### Master Component Classification Ledger (Zero-Spin Lie-Detector Verdict)

| Component / Claim | Exploratory `u16 <=26-09` | Lockbox A (`u16` Fwd 102d) | Lockbox B (`Un16` Dbl-Blind) | Lockbox C (`Un16` 1y OI) | Lockbox D (`Un16` 2.67y) | **FINAL VERDICT** |
|---|---:|---:|---:|---:|---:|---|
| **`V16_Fam2` Sealed BasisOnly (RL)** | `+1.76` | **`+1.30`** (`2x +0.96`) | **`+3.37`** (`2x +3.10`) | *N/A* (not WF6) | *N/A* | **`BLIND PT+ (95% CI INCLUDES 0)`** |
| **Core Economic Alpha (`Lin_Equal4Laws` / `V16` Raw)** | `+1.80` / `+2.33` | `+0.36` / `-0.13` | `+1.82` / `+1.44` | `+0.70` / `+0.89` | `+0.10` / `+0.30` | **`MIXED / INFLATED ON u16 (95% CI INCLUDES 0)`** |
| **Deep-RL Excess Edge over `Lin_Equal4Laws`** | **`+0.90..+1.27`** | **`-0.49`** (RL lost!) | **`-0.38`** (RL lost!) | `+0.19` (`P=57%`) | `+0.20` (`P=63%`) | **`OVERFIT / FAILED ON BLIND`** (except `Fam2` BasisOnly) |
| **`Opt-03` Standalone `13-Law Core` (`24h/48h`)** | `+1.85 / +1.73` | **`+1.37 / +0.77`** | **`+1.81 / +1.77`** | `+0.04 / +0.30` | **`-0.29 / -0.05`** | **`PARTIAL (FAILED ON UN16 2.67y; 34/34 BROKEN)`** |
| **`Opt-03` `NonBas7` 20% Sleeve (`80/20` Vol-Match)** | `+0.14..+0.24` | **`+0.75`** (`-0.13->+0.61`) | **`+0.20`** (`+1.44->+1.64`) | **`+0.09`** (`+0.89->+0.98`) | **`+0.07`** (`+0.30->+0.37`) | **`BLIND PT+ 4/4 SR+ & MDD- (95% CI INCLUDES 0)`** |
| **`Opt-03` Top 3 Laws (`ch61`, `ch59`, `ch65`)** | `+0.49..+1.25` | **`+1.34..+4.55`** | **`+0.33..+2.26`** | **`+0.20..+0.82`** | **`+0.08..+0.33`** | **`BLIND PT+ 4/4 MAIN LOCKBOXES (95% CI WIDE)`** |
| **`Opt-03` `ch58`, `ch60`, `ch66`, `EvenGateRouted`** | `+0.63..+1.25` | **`-0.77..-2.51`** | **`-1.44..-2.98`** | `-2.26..+1.18` | **`-1.37..-0.36`** | **`OVERFIT / FAILED ON BLIND`** |
| **`Opt-07` `StrongDD_AutoHier + RP50` (Unscaled)** | `+2.8+` | **`+0.84`** (`Δ=+0.97`) | **`+2.73`** (`Δ=+1.30`) | *N/A* (1 fam) | *N/A* (1 fam) | **`BLIND PT+ 2/2 CRASHES (95% CI INCLUDES 0)`** |
| **`Opt-07` `RP50` Coin Risk-Parity (Unscaled)** | `+2.33 -> +2.39` | `-0.16 -> -0.40` (Raw); `+0.12->+0.24` (Inv) | **`+1.44 -> +1.56`** (`2x +1.39`) | **`+0.89 -> +1.21`** (`P=91.5%`) | **`+0.30 -> +0.32`** (`2x +0.15`) | **`PARTIAL (TO-CUT & UN16 PT+, MIXED ON u16 CRASH)`** |
| **`Opt-07` `GARCH R3` (`Bal_LowKurt`, `2.4x` max)** | `+3.0+` | **`-0.98`** (`Δ=-0.82`, warm!) | **`+0.82`** (`Δ=-0.62`) | **`+1.80`** (`Δ=+0.90`, `pK4 9.2`) | **`+0.61`** (`Δ=+0.30`) | **`PARTIAL (1Y UN16 PT+, FAILED CRASH WHIPSAW)`** |
| **`Opt-07` `CvxGARCH R4` (`TripleCrown`, `k=1.8`)** | `+3.03` | **`-1.07`** (`Δ=-0.91`, warm!) | **`+0.67`** (`Δ=-0.77`) | `+1.50` (< R3 `+1.80`) | `+0.34` (`pK4 34.2` worse!) | **`OVERFIT / FAILED ON BLIND`** (strictly worse than R3 on `4/4`!) |
| **Legacy `PreStagV6_Bal8p5` (`2.5x` max)** | `+2.61` | **`-0.83` Cold / `-0.45` Warm** | **`-0.21` Cold** (`Sep10-Dec11 -1.05`) | `+1.11` (`Δ=+0.22`) | `+0.57` (`Δ=+0.27`) | **`OVERFIT / FAILED ON CRASH BLIND`** (real post-Sep-10 whipsaw!) |
| **`Opt-08` 4h `LOCKED_UNIFORM_R3_CFG` (FirmBlend+C0)** | `+2.33 -> +2.46` | `1x -0.11`, **`2x +0.04, 3x +0.20, TO -44%`** | `1x -0.05`, **`2x +0.07, 3x +0.20, TO -48%`** | **`1x +0.16 [-0.30,+0.60], 2x +0.28, TO -46%`** | **`1x +0.22 [-0.04,+0.46], 2x +0.30, TO -40%`** | **`BLIND COST-SHIELD PT+ (ALL LEVEL & PAIRED 95% CIs INCLUDE 0)`** |
| **`Opt-02` v2.2 1h Brake + `Opt-08` 1h PreFund/TWAP** | `+3.20 -> +3.40` | *NO 1H BLIND DATA* | *NO 1H BLIND DATA* | *NO 1H BLIND DATA* | *NO 1H BLIND DATA* | **`UNTESTED ON BLIND (SCOPE LIMITATION — ZERO 1H BLIND BUNDLE)`** |
| **`Opt-09` `NoClone` (Drop `V16_Fam4`)** | `+0.03` | **`-0.16 -> +0.04`** (`CI [-0.13,+0.55]`) | **`+1.44 -> +1.92`** (`CI [-0.00,+0.98]`) | *N/A* (1 fam) | *N/A* (1 fam) | **`BLIND DELTA PT+ ON SAME 102d WINDOW (LEVEL 95% CI INCLUDES 0)`** |
| **`Opt-09` `EMA25` on `V16_Fam2` BasisOnly** | `1x -0.02, 2x +0.09, 3x +0.20` | `1x -0.17, 3x +0.00, TO -19%` | `1x -0.13, 3x +0.01, TO -21%` | `+0.01` (`2x +0.08` on F1) | `+0.05` (`2x +0.10` on F1) | **`PARTIAL (TO-CUT & 3x PROTECT, SLIGHT 1x CRASH LAG)`** |
| **`Opt-09` `Heavy-Side C0` (`MaxNet <= 0.05`)** | `0.00` drag | `0.00` drag | `0.00` drag | `MaxNet 0.085->0.050`, `-0.01` SR | `MaxNet 0.085->0.050`, `0.00` SR | **`MECHANICAL C0 CONSTRAINT PASS (ZERO SR DRAG)`** |
| **`Opt-09` / `Opt-07` `EqWt6` / `Shrink50` vs `Val-Gated`** | `+0.12..+0.40` | **`-0.11`** (`VG` won 3/4 fams) | **`-0.13`** (`VG` won 3/4 fams) | `0.00` (tied) | **`-0.10`** (`VG` won) | **`OVERFIT / FAILED ON BLIND`** (`VG` beat `EqWt6` on `7/10` tests!) |

---

## 1. Frozen Version Snapshot

- **Git Commit (`HEAD`)**: `aacb2f9049ceb2a10c4bbbb4f7910e0a1db2b546`
- **Python Runtime**: `/Users/jiangzhiwei/.venvs/rl-crypto/bin/python3` (`PYTHONPATH=.`)
- **Blind 1h Bundle Check**: `checkpoints/rl_crypto_next/blind_oos_audit/*1h*.npz` -> **`[]` (ZERO 1h blind bundles exist!)**. Every 1h module (`Opt-02` v2.2 1h Brake, `Opt-08` 1h PreFund/TWAP) is strictly unverified on blind out-of-distribution data.

| Role | Exact File Path (Relative to Repo Root) | SHA-256 (Full) |
|---|---|---|
| Blind Lockbox A Bundle | `checkpoints/rl_crypto_next/blind_oos_audit/u16_4h_blind_forward_202612.npz` | `6a90b0b920cffeb1d0df3e318588d67ccca9576b5ccb287d9fde543eade47e24` |
| Blind Lockbox B/C/D Bundle | `checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz` | `5618380dd955ffb973c77bf21bb23bca1f7eff4f5b73f668509d8eedbfadab00` |
| Exploratory `u16` Bundle | `checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz` | `727fda0f186b741668da7a6d2c443807d9b11e8c66a235e58bfd6941f21006ab` |
| Prior Blind V16 Audit JSON | `roles/rsi_20261115/runs/rl_crypto_blind_oos_audit_results.json` | `da5fbb488990f12ab5aaac158f4c5ea489d0a594ca80daf6cded91137a0c4b9d` |
| Blind Ckpt `V16_Fam1` | `checkpoints/rl_crypto_next/blind_oos_audit/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_blind_fwd_oos.npz` | `09eb21bb7168c1ec679f25ee835ae10be5f3cc6a67775696af587153a1885dca` |
| Blind Ckpt `V16_Fam2` | `checkpoints/rl_crypto_next/blind_oos_audit/V16_Fam2_GrandApex_u16_BasisOnly_24h_blind_fwd_oos.npz` | `56686192dd206e8377ebe8700c2771ba96d940ceadb7c8e12d6664465556943d` |
| Blind Ckpt `V16_Fam3` | `checkpoints/rl_crypto_next/blind_oos_audit/V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_blind_fwd_oos.npz` | `12d8c24be11f669c00db7c2650c9ab166cf5d4eea9c1a183170dc4f331eef565` |
| Blind Ckpt `V16_Fam4` | `checkpoints/rl_crypto_next/blind_oos_audit/V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h_blind_fwd_oos.npz` | `3eb4833b450e84a9557ce8c7a326923533913b3970ff733638f0be9ca86615ef` |
| Blind Ckpt `V16_Fam1` WF6 | `checkpoints/rl_crypto_next/blind_oos_audit/V16_Fam1_unseen16_wf6_oos.npz` | `c42317849ba610bcbecea02d27e2bf61ca24731d9e05baf2978273cc239e71be` |
| Pre-Sep-1 `u16` Warm `V16_Fam1..4` | `checkpoints/rl_crypto_next/v16/V16_Fam{1,2,3,4}_*_oos.npz` | `bba0e03f...`, `c657dd44...`, `5c6ee327...`, `03cdc367...` |
| Blind Evaluator | `roles/rsi_20261115/rl_crypto_next/blind_oos_audit/run_blind_oos_gpu.py` | `874fa098b57ddde87947dcd6312b784713493b8ba66a9081841ac2b6f0dddc46` |
| Legacy `PreStagV6` | `roles/rsi_20261115/rl_crypto_next/forensics.py` | `e40adfdfbaa8cf23b76dddc181c667735f56eb43e974bfb0bc2a55c3cd05344e` |
| Frozen `Opt-02` (1h, untested) | `roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/mode_a_v2.py` | `a8e703f2af7ed2f26f32cc927533306679b2e1a2b8c3ddc5a1fa936d6d055849` |
| Frozen `Opt-03` Physics v4 | `roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_physics_features.py` | `ca2faa2790e8773611e4663094687d89d5af42f40588a738128896108f5b349c` |
| Frozen `Opt-03` Eval Harness | `roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/eval_harness.py` | `6e801ac8654bc0404038a25ffd7f4ef81504f5a565ee7d80a4ed428370b6cebb` |
| Frozen `Opt-07` Risk/Meta | `roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/prereg_meta_opt.py` | `afe8c4a90980003725de10a03771f6344375fd89ea8db0244b37e52db20e11a9` |
| Frozen `Opt-08` Execution | `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/execution_opt.py` | `3133b7dcb490777c2271254560f73d7e9ac58d9de2a3c5ffdd361f191b038825` |
| Frozen `Opt-09` EMA/C0/Lin | `roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/mech_audit_r{2,4,5}.py` | `6a182522...`, `4f9eecdd...`, `7e0ac79d...` |

---

## 2. Dataset First-Look & Reuse Provenance Ledger

| Dataset & Window | Bars (4h) | Market Regime | First-Look Date & Artifact | Reuse Count | Governance Tag |
|---|---:|---|---|---:|---|
| `u16` `2024-01-01..2026-09-01` | 5,844 | Bull + Chop + Bear (`2024–2026`) | `2026-11` / `V7..V16` & `Opt-01..Opt-10` | **>500** | **`EXPLORATORY / 探索性`** (NOT valid for final inference!) |
| **Lockbox A**: `u16` `2026-09-01..2026-12-11` | 612 (102d) | Violent crash (`BTC -43.5%`, `EW16 -38.3%`) | V16: `2026-12-12` (`da5fbb48...`) / `Opt-03/07/08/09`: **THIS RUN (1st-ever!)** | V16: `2` / Opt: **`1`** | **`BLIND LOCKBOX` (zero tuning)** |
| **Lockbox B**: `Unseen-16` `2026-09-01..2026-12-11` | 612 (102d) | 16 new coins (`0` overlap w/ `u60/u16`) × crash (`EW -42.9%`) | V16: `2026-12-12` (`da5fbb48...`) / `Opt-03/07/08/09`: **THIS RUN (1st-ever!)** | V16: `2` / Opt: **`1`** | **`DOUBLE-BLIND LOCKBOX` (zero tuning)** |
| **Lockbox C**: `Unseen-16` `2025-09-01..2026-09-01` | 2,190 (365d) | 100% live warmed OI/LSR, alt bear (`EW -81.3%`) | V16: `2026-12-12` (`da5fbb48...`) / `Opt-03/07/08/09`: **THIS RUN (1st-ever!)** | V16: `2` / Opt: **`1`** | **`BLIND LOCKBOX` (zero tuning)** |
| **Lockbox C-pre**: `Unseen-16` `2024-01-01..2025-09-01` | 3,654 (608d) | **Price + Funding ONLY (NO OI/LSR metrics!)** | V16: `2026-12-12` (`da5fbb48...`) / `Opt-03/07/08/09`: **THIS RUN (1st-ever!)** | V16: `2` / Opt: **`1`** | **`BLIND LOCKBOX — DEGRADED FEATURE REGIME`** |
| **Lockbox D**: `Unseen-16` `2024-01-01..2026-09-01` | 5,844 (2.67y) | Combined C-pre + C (`EW -96.7%`, `BTC +14.6%`) | V16: `2026-12-12` (`da5fbb48...`) / `Opt-03/07/08/09`: **THIS RUN (1st-ever!)** | V16: `2` / Opt: **`1`** | **`BLIND LOCKBOX` (zero tuning)** |

---

## 3. Test 1 — `Opt-03` Pure-Physics Zero-RL Laws (`v17_physics_features.py` v4) COLD

Sanity check on exploratory `u16` (`2024-01..2026-09`) matched `Opt-03` R4/R5 exactly: `Opt03_13Law_Core_24h = +1.85` (`MDD = -6.45%`, `Calmar = 3.89`), `Opt03_NonBas7_24h = +1.36` (`48h = +1.38`).

### 3.1 Composite & `80% V16 + 20% NonBas7` Blend Scorecard Across All Blind Lockboxes

| Lockbox | Strategy | 0x | **1x** | 1x 95% CI | **2x** | **3x** | Ret% | MDD% | Calm | TO | β_BTC | PosC | pK4h | Δ1x vs V16 (`P`) / `r` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A (`u16` Fwd)** | `V16_Blind_Raw` (Ref) | +0.25 | **-0.13** | `[-2.93, +2.65]` | -0.51 | -0.89 | -0.13% | -1.44% | -0.33 | 28.9x | -0.03 | 8/16 | 22.2 | — |
| **A** | `Opt03_13Law_Core_24h` | +1.50 | **+1.37** | `[-1.37, +4.35]` | +1.24 | +1.10 | +5.05% | -4.43% | +4.35 | 41.2x | -0.06 | 7/16 | 8.3 | `+1.50` (`80.0%`) / `r=+0.51` |
| **A** | `Opt03_13Law_Core_48h` | +0.87 | **+0.77** | `[-1.97, +3.67]` | +0.68 | +0.58 | +2.67% | -4.71% | +2.10 | 28.3x | -0.06 | 7/16 | 7.9 | `+0.91` (`71.3%`) / `r=+0.50` |
| **A** | **`Opt03_NonBas7_24h`** | +2.43 | **+2.28** | `[-0.87, +5.58]` | **+2.13** | **+1.99** | **+8.40%** | -5.02% | **+6.67** | 44.0x | -0.03 | 6/16 | **8.2** | **`+2.42` (`87.0%`) / `r=+0.33`** |
| **A** | `Opt03_NonBas7_48h` | +1.62 | **+1.52** | `[-1.53, +4.77]` | +1.41 | +1.31 | +5.23% | -5.36% | +3.73 | 29.5x | -0.03 | 5/16 | 6.8 | `+1.65` (`78.3%`) / `r=+0.34` |
| **A** | `Opt03_Basis4_24h` | -0.01 | **-0.09** | `[-2.96, +2.92]` | -0.17 | -0.25 | -0.64% | -5.52% | -0.41 | 26.6x | -0.08 | 7/16 | 13.6 | `+0.04` (`53.9%`) / `r=+0.54` |
| **A** | **`80% V16 + 20% NB7 (VolMatch 24h)`** | +0.95 | **+0.61** | `[-1.82, +3.11]` | **+0.28** | -0.06 | +0.50% | **-0.94%** | +1.94 | **23.9x** | -0.02 | 9/16 | 23.3 | **`+0.75` (`91.6%`) / `r=+0.96`** |
| **A** | `80% V16 + 20% NB7 (RawUnsc 24h)` | +1.65 | **+1.38** | `[-1.11, +3.78]` | +1.11 | +0.85 | +1.62% | -1.40% | +4.23 | 26.6x | -0.03 | 9/16 | 18.4 | `+1.51` (`90.2%`) / `r=+0.81` |
| **B (`Un16` Fwd)** | `V16_Blind_Raw` (Ref) | +1.72 | **+1.44** | `[-2.76, +5.20]` | +1.15 | +0.87 | +1.25% | -1.63% | +2.78 | 20.6x | -0.01 | 7/16 | 6.2 | — |
| **B** | **`Opt03_13Law_Core_24h`** | +1.96 | **+1.81** | `[-2.58, +5.58]` | **+1.66** | **+1.50** | +5.44% | -5.34% | +3.90 | 36.4x | -0.02 | 9/16 | 15.1 | `+0.37` (`55.6%`) / `r=+0.25` |
| **B** | `Opt03_13Law_Core_48h` | +1.88 | **+1.77** | `[-2.37, +5.31]` | +1.66 | +1.55 | +5.13% | -4.85% | +4.04 | 24.6x | -0.02 | 9/16 | 13.8 | `+0.34` (`55.3%`) / `r=+0.25` |
| **B** | `Opt03_NonBas7_24h / 48h` | +0.30/+0.46 | **+0.18 / +0.37** | `[-4.46, +4.58]` | +0.06/+0.27 | -0.07/+0.18 | +0.42/+1.00% | -8.22/-7.97% | +0.18/+0.46 | 33.9/23.3x | -0.02 | 10/16 | 9.6 | `-1.25/-1.07` / **`r=-0.30/-0.26`** |
| **B** | **`Opt03_Basis4_24h`** | +4.49 | **+4.39** | **`[+0.78, +8.05]`** | **+4.29** | **+4.19** | **+17.12%** | -3.37% | +22.56 | 28.4x | +0.00 | 12/16 | 6.8 | **`+2.95` (`97.3%`)** / `r=+0.70` |
| **B** | **`80% V16 + 20% NB7 (VolMatch 48h)`** | +1.94 | **+1.64** | `[-2.58, +5.16]` | **+1.34** | **+1.05** | +1.10% | **-1.25%** | **+3.20** | **16.7x** | -0.01 | 8/16 | **5.5** | **`+0.20` (`62.8%`) / `r=+0.95`** |
| **C (`Un16` 1y)** | `V16_Fam1_ZeroShot` (Ref) | +1.18 | **+0.89** | `[-0.87, +2.65]` | +0.61 | +0.32 | +3.38% | -3.83% | +0.88 | 25.2x | -0.00 | 7/16 | 18.4 | — |
| **C** | `Opt03_13Law_Core_24h / 48h` | +0.17/+0.39 | **+0.04 / +0.30** | `[-1.97, +1.89]` | -0.09/+0.21 | -0.22/+0.12 | -0.18/+2.79% | -17.35/-16.08% | -0.01/+0.17 | 34.4/22.1x | +0.04 | 11/16 | 11.0 | `-0.85/-0.59` / `r=+0.16` |
| **C** | `Opt03_NonBas7_24h / 48h` | +0.23/+0.44 | **+0.10 / +0.35** | `[-1.95, +1.99]` | -0.03/+0.26 | -0.15/+0.17 | +0.55/+3.19% | -17.33/-16.18% | +0.03/+0.20 | 32.4/21.4x | +0.04 | 9/16 | 7.3 | `-0.79/-0.54` / **`r=-0.05/-0.03`** |
| **C** | `Opt03_Basis4_24h` | -0.12 | **-0.22** | `[-2.20, +1.72]` | -0.32 | -0.42 | -3.58% | -14.24% | -0.25 | 29.0x | +0.04 | 9/16 | 13.6 | `-1.11` (`17.8%`) / `r=+0.29` |
| **C** | `Opt03_EvenGateRouted_24h` | -0.18 | **-0.29** | `[-2.31, +1.59]` | -0.41 | -0.52 | -4.07% | -18.25% | -0.22 | 31.5x | +0.04 | 9/16 | 10.5 | `-1.18` (`20.0%`) |
| **C** | **`80% V16 + 20% NB7 (VolMatch 48h)`** | +1.26 | **+0.98** | `[-0.73, +2.66]` | **+0.70** | **+0.42** | +3.03% | **-2.92%** | **+1.04** | **20.4x** | -0.00 | 8/16 | 23.4 | **`+0.09` (`62.5%`) / `r=+0.97`** |
| **C-pre (No-OI)** | `V16_Fam1_ZeroShot` (Ref) | +0.14 | **-0.06** | `[-1.42, +1.38]` | -0.26 | -0.46 | -0.46% | -5.08% | -0.06 | 17.4x | -0.01 | 7/16 | 31.0 | — |
| **C-pre** | `Opt03_13Law_Core_24h / 48h` | -0.39/-0.19 | **-0.50 / -0.27** | `[-2.18, +1.16]` | -0.61/-0.35 | -0.73/-0.43 | -9.62/-5.64% | -17.37/-13.29% | -0.34/-0.26 | 27.9/18.7x | -0.00 | 9/16 | 7.9 | FAILED (No-OI) |
| **C-pre** | `Opt03_NonBas7_24h / 48h` | +0.10/+0.27 | **+0.00 / +0.20** | `[-1.55, +1.46]` | -0.10/+0.12 | -0.21/+0.05 | -0.97/+2.60% | -10.52/-9.64% | -0.06/+0.16 | 26.3/17.8x | -0.00 | 9/16 | 7.8 | Only positive sleeve on C-pre |
| **D (`Un16` 2.67y)** | `V16_Fam1_ZeroShot` (Ref) | +0.54 | **+0.30** | `[-0.77, +1.42]` | +0.07 | -0.16 | +2.91% | -5.08% | +0.21 | 20.2x | -0.01 | 8/16 | 26.1 | — |
| **D** | `Opt03_13Law_Core_24h / 48h` | -0.18/+0.03 | **-0.29 / -0.05** | `[-1.51, +0.91]` | -0.41/-0.13 | -0.52/-0.21 | -9.75/-2.98% | -18.75/-16.08% | -0.20/-0.07 | 30.1/19.8x | +0.01 | 8/16 | 9.3 | **`-0.59/-0.35`** (FAILED standalone!) |
| **D** | `Opt03_NonBas7_24h / 48h` | +0.16/+0.34 | **+0.04 / +0.26** | `[-1.15, +1.20]` | -0.07/+0.17 | -0.19/+0.10 | -0.39/+5.90% | -17.33/-16.18% | -0.01/+0.13 | 28.3/18.9x | +0.01 | 7/16 | 7.6 | **`r=0.00/+0.03`** (true zero-corr!) |
| **D** | **`80% V16 + 20% NB7 (VolMatch 48h)`** | +0.60 | **+0.37** | `[-0.70, +1.49]` | **+0.15** | -0.08 | +3.01% | **-3.55%** | **+0.32** | **16.4x** | -0.01 | 7/16 | 22.7 | **`+0.07` (`67.2%`) / `r=+0.97`** |

### 3.2 All 13 Individual V17 Laws (24h `1x` SR) — Proof That `34/34` Streak Broke & Which 3 Laws Survived

| Law (`ch 54..66`) | Group | `u16` Dev (Exploratory) | Lockbox A (`u16` Fwd) | Lockbox B (`Un16` Fwd) | Lockbox C (`Un16` 25–26) | Lockbox C-pre (No-OI) | Lockbox D (`Un16` 2.67y) | Blind Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`ch61_v17_qv_log_rsj_168`** | NB7 | +0.49 | **+4.55** | **+2.26** | **+0.82** | **+0.02** | **+0.33** | **`BLIND PT+ (5/5 POSITIVE)`** |
| **`ch59_v17_jump_asym_84`** | NB7 | +0.91 | **+3.02** | **+0.33** | **+0.20** | **+0.00** | **+0.08** | **`BLIND PT+ (5/5 POSITIVE)`** |
| **`ch65_v17_core_minus_es_168`** | NB7 | +1.25 | **+1.34** | **+0.88** | **+0.77** | -0.09 | **+0.24** | **`BLIND PT+ (4/4 MAIN LOCKBOXES)`** |
| `ch64_v17_wyckoff_ami_qv_om42` | NB7 | +1.47 | +2.15 | +0.68 | +0.36 | -0.26 | -0.02 | `PARTIAL` (3/4; weak on pre-OI) |
| `ch54_v17_basis_fip168_bneut` | BAS | +1.63 | +1.12 | **+4.37** | +0.18 | -0.46 | -0.20 | `PARTIAL` (3/4; fails pre-OI) |
| `ch55_v17_calm_basis_bneut_e42` | BAS | +1.71 | -0.75 | **+3.62** | +0.33 | -0.33 | -0.07 | `PARTIAL` (regime-dependent) |
| `ch63_v17_amihud168_orth_zid` | NB7 | +1.19 | +1.34 | -0.93 | +0.10 | -0.08 | -0.02 | `PARTIAL` (2/4; flat on Un16) |
| `ch57_v17_oi_pos_basis_e84` | BAS | +0.71 | -0.74 | +1.67 | -0.83 | +0.16 | -0.43 | `OVERFIT / FAILED` (1/4) |
| `ch56_v17_bf_disloc_slow_e84` | BAS | +0.98 | -0.76 | +0.84 | -0.46 | -0.60 | -0.54 | `OVERFIT / FAILED` (1/4) |
| `ch62_v17_basis_sq_breakout_e24` | BAS | +0.57 | -1.50 | -0.20 | +0.25 | -0.63 | -0.29 | `OVERFIT / FAILED` (1/4) |
| `ch66_v17_jensen_concave_168` | BAS | +1.25 | **-2.51** | **-2.98** | +1.18 | -0.38 | +0.24 | `OVERFIT / FAILED CRASH` (crashed on A & B!) |
| **`ch60_v17_smooth_minus_jump84`** | NB7 | +0.92 | **-0.77** | **-2.24** | **-0.46** | **-0.30** | **-0.36** | **`OVERFIT / FAILED (0/5!)`** |
| **`ch58_v17_oi_idio42_build`** | NB7 | +0.63 | **-1.13** | **-1.44** | **-2.26** | **-0.30** | **-1.37** | **`OVERFIT / FAILED (0/5!)`** |
| **Positive Hit Rate** | **All 13** | **13/13 (100%)** | **6/13 (46%)** | **8/13 (62%)** | **9/13 (69%)** | **3/13 (23%)** | **4/13 (31%)** | **`34/34` STREAK BROKEN** |

---

## 4. Test 2 — `Opt-07` / `Opt-08` / `Opt-09` COLD + Mandatory 2×2 Controlled Decomposition

Sanity check on exploratory `u16` (`2024-01..2026-09`): `V16_Raw = +2.33` (`TO 22.9x`), `RP50 = +2.39` (`TO 14.2x`), `Opt-08 R3 = +2.46` (`TO 11.9x`), `V16_Fam2 = +1.76 -> EMA25 = +1.74` (`2x +1.35 -> +1.44`, `3x +0.94 -> +1.14`, `TO 34.6x -> 26.4x`) — 100% bit-exact parity with `opt_lab`!

### 4.1 Complete Blind Scorecard Across Lockboxes A, B, C, and D

| Lockbox | Strategy (Zero Retuning) | 0x | **1x** | 1x 95% CI | **2x** | **3x** | Ret% | MDD% | Calm | TO | MaxNet | pK4h | Δ1x vs Base (`P`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A (`u16` Fwd)** | `Base_V16_Blind_Raw_WarmStitched` | +0.23 | **-0.16** | `[-2.94, +2.63]` | -0.55 | -0.93 | -0.16% | -1.44% | -0.39 | 29.4x | 0.0000 | 22.2 | Ref (Cold: `-0.13`) |
| **A** | `Base_V16_Blind_InvCorrDD_Cold / Warm` | +0.12/+0.55 | **-0.30 / +0.12** | `[-2.56, +2.75]` | -0.72/-0.29 | -1.14/-0.71 | -0.29/+0.11% | -1.48/-1.36% | -0.70/+0.28 | 32.1/34.2x | 0.0000 | 29.7/32.3 | Cold `-0.17` / **Warm `+0.26`** |
| **A** | `Base_V16_Blind_PreStagV6_Cold / Warm` | -0.42/-0.03 | **-0.83 / -0.45** | `[-3.17, +2.12]` | -1.24/-0.87 | -1.65/-1.29 | -1.34/-0.76% | -2.98/-2.58% | -1.58/-1.04 | 53.4/56.2x | 0.0448 | 22.4/20.9 | **FAILED** (even warm!) |
| **A** | **`Base_V16_Fam2_VG_Warm`** | +1.67 | **+1.32** | `[-0.99, +3.72]` | **+0.97** | +0.63 | +1.97% | -1.58% | +4.56 | 42.8x | 0.0000 | 23.8 | BasisOnly survivor |
| **A** | `Opt09_Fam2_EMA25_Warm` | +1.42 | +1.15 | `[-1.16, +3.54]` | +0.89 | +0.63 | +1.73% | -1.72% | +3.69 | **34.5x** | 0.0000 | 23.6 | `-0.17` vs F2 (`TO -19%`) |
| **A** | `Opt09_V16_Raw_EqWt6 / Shrink50` | +0.13/+0.18 | **-0.24 / -0.20** | `[-3.13, +2.71]` | -0.62/-0.58 | -1.00/-0.96 | -0.22/-0.19% | -1.53/-1.48% | -0.52/-0.45 | 27.9/28.6x | 0.0000 | 21.4 | **`-0.09 / -0.04` (VG won)** |
| **A** | **`Opt09_V16_NoClone_VG` (Drop Fam4)** | +0.43 | **+0.04** | `[-2.68, +2.76]` | -0.35 | -0.74 | +0.02% | -1.36% | +0.06 | 31.2x | 0.0000 | 24.4 | **`+0.20` (`85.0%`)** |
| **A** | `Opt09_Combo_Sh50_NoClone_EMA25` | +0.34 | **+0.03** | `[-2.76, +2.77]` | -0.28 | -0.59 | +0.01% | -1.37% | +0.03 | 25.2x | 0.0000 | 28.2 | `+0.18` (`72.9%`) |
| **A** | `Opt07_RP50_on_Raw_Warm` | -0.12 | **-0.40** | `[-3.35, +2.30]` | -0.67 | -0.94 | -0.36% | -1.47% | -0.86 | **19.8x** | 0.0451 | 32.9 | `-0.24` (but `+0.12` on Inv) |
| **A** | **`Opt07_StrongDD_AutoHier_RP50_Warm`** | +1.03 | **+0.84** | `[-2.35, +3.52]` | **+0.64** | **+0.44** | **+0.82%** | -1.38% | +2.16 | **16.5x** | 0.0500 | 35.0 | **`+0.99` (`89.6%`)** |
| **A** | `Opt07_RP50_R3_GARCH_BalLK_Warm` | -0.51 | **-0.98** | `[-3.58, +1.60]` | -1.45 | -1.92 | -1.15% | -2.24% | -1.82 | 45.1x | 0.0500 | **9.4** | **`-0.82` (FAILED!)** |
| **A** | `Opt07_RP50_R4_CvxGARCH_TC_Warm` | -0.65 | **-1.07** | `[-3.65, +1.50]` | -1.48 | -1.90 | -1.17% | -1.94% | -2.13 | 37.5x | 0.0500 | **14.6** | **`-0.91` (WORST!)** |
| **A** | `Opt08_R3_Uniform_on_Raw_Warm` | -0.03 | -0.27 | `[-3.20, +2.56]` | **-0.50** | **-0.74** | -0.23% | -1.43% | -0.59 | **16.4x** | 0.0167 | 29.3 | `1x -0.11`, **`2x +0.04, 3x +0.20`** |
| **A** | **`Opt08_R3_Uniform_on_Fam2_EMA25`** | +1.70 | **+1.53** | `[-1.08, +4.08]` | **+1.36** | **+1.19** | **+2.05%** | **-1.30%** | **+5.87** | **18.5x** | 0.0372 | 19.0 | **`+0.21` vs F2 (`I=+0.61`)!** |
| **A** | `Opt08_R3_Uniform_on_PreStagV6_Raw` | +0.16 | -0.11 | `[-3.00, +2.68]` | -0.39 | -0.66 | -0.20% | -1.90% | -0.37 | 32.3x | 0.0500 | 29.2 | Rescues PreStag (`-0.45->-0.11`) |
| **B (`Un16` Fwd)** | `Base_V16_Blind_Raw_VG` | +1.72 | **+1.44** | `[-2.76, +5.20]` | +1.15 | +0.87 | +1.25% | -1.63% | +2.78 | 20.6x | 0.0000 | 6.2 | Ref |
| **B** | `Base_V16_Blind_PreStagV6_Cold` | +0.06 | **-0.21** | `[-4.16, +3.45]` | -0.47 | -0.73 | -0.36% | -3.66% | -0.35 | 32.5x | 0.0346 | 6.2 | **`-1.64` (`P=0.1%`, FAILED!)** |
| **B** | **`Base_V16_Fam2_VG`** | +3.63 | **+3.37** | `[-0.58, +6.84]` | **+3.10** | **+2.83** | **+4.69%** | -1.37% | +13.01 | 29.9x | 0.0000 | 8.1 | BasisOnly star |
| **B** | `Opt09_Fam2_EMA25_Clean` | +3.44 | +3.24 | `[-0.57, +6.70]` | +3.04 | +2.84 | +4.56% | **-1.27%** | +13.61 | **23.7x** | 0.0000 | 8.2 | `-0.13` vs F2 (`TO -21%`) |
| **B** | `Opt09_V16_Raw_EqWt6 / Shrink50` | +1.58/+1.65 | **+1.31 / +1.38** | `[-2.92, +5.08]` | +1.03/+1.10 | +0.76/+0.82 | +1.11/+1.18% | -1.50/-1.57% | +2.67/+2.72 | 19.4/20.0x | 0.0000 | 6.5 | **`-0.13 / -0.06` (VG won)** |
| **B** | **`Opt09_V16_NoClone_VG` (Drop Fam4)** | +2.22 | **+1.92** | `[-2.33, +5.67]` | **+1.62** | **+1.32** | +1.69% | -1.55% | +3.98 | 22.0x | 0.0000 | 5.9 | **`+0.49` (`95.9%`)** |
| **B** | **`Opt09_Combo_Sh50_NoClone_EMA25`** | +2.18 | **+1.94** | `[-2.30, +5.61]` | **+1.71** | **+1.48** | +1.67% | -1.47% | +4.16 | **17.2x** | 0.0000 | 6.0 | **`+0.51` (`98.4%`)** |
| **B** | `Opt07_RP50_on_Raw` | +1.74 | **+1.56** | `[-2.22, +5.03]` | **+1.39** | **+1.22** | +1.37% | -1.42% | +3.51 | **12.3x** | 0.0298 | 6.2 | `+0.13` (`60.4%`) |
| **B** | **`Opt07_StrongDD_AutoHier_RP50`** | +2.85 | **+2.73** | `[-0.61, +5.91]` | **+2.61** | **+2.49** | **+2.08%** | **-0.96%** | **+7.98** | **7.5x** | 0.0215 | 6.4 | **`+1.30` (`92.4%`)** |
| **B** | `Opt07_RP50_R3_GARCH_BalLK_Raw` | +1.07 | **+0.82** | `[-2.72, +4.14]` | +0.56 | +0.31 | +1.03% | -2.17% | +1.72 | 26.2x | 0.0500 | 6.8 | **`-0.62` (DEGRADED)** |
| **B** | `Opt07_RP50_R4_CvxGARCH_TC_Raw` | +0.94 | **+0.67** | `[-2.75, +4.00]` | +0.40 | +0.13 | +0.72% | -1.78% | +1.46 | 23.9x | 0.0454 | 7.9 | **`-0.77` (DEGRADED)** |
| **B** | `Opt08_R3_Uniform_on_Raw` | +1.54 | +1.38 | `[-2.50, +4.94]` | **+1.22** | **+1.06** | +1.11% | -1.46% | +2.77 | **10.8x** | 0.0222 | 6.4 | `1x -0.05`, **`2x +0.07, 3x +0.20`** |
| **B** | **`Opt08_R3_Uniform_on_RP50_Raw`** | +2.16 | **+2.03** | `[-1.50, +5.41]` | **+1.90** | **+1.77** | +1.72% | **-1.17%** | **+5.41** | **9.1x** | 0.0306 | 6.6 | **`+0.59` (`I=+0.52`)!** |
| **B** | `Opt08_R3_NoPartCap_on_Fam2` | +3.88 | **+3.71** | **`[+0.10, +6.98]`** | **+3.53** | **+3.36** | +4.83% | **-1.17%** | +15.72 | 17.9x | 0.0261 | 9.3 | `+0.34` vs F2 (`80.5%`) |
| **C (`Un16` 1y)** | `Base_V16_Fam1_ZeroShot_VG` | +1.18 | **+0.89** | `[-0.87, +2.65]` | +0.61 | +0.32 | +3.38% | -3.83% | +0.88 | 25.2x | 0.0000 | 18.4 | Ref |
| **C** | `Opt09_Fam1_EqWt6 / Shrink50 / EMA25` | +1.17/+1.11 | +0.89 / +0.90 / +0.90 | `[-0.95, +2.69]` | +0.61/+0.69 | +0.33/+0.48 | +3.41/+3.48% | -3.67/-3.97% | +0.93/+0.88 | 25.2/19.6x | 0.0000 | 18.9/22.9 | Neutral (`EMA25` `2x +0.08`) |
| **C** | `Base_V16_Fam1_PreStagV6_Bal8p5` | +1.40 | +1.11 | `[-0.82, +3.07]` | +0.82 | +0.54 | +6.02% | -5.77% | +1.04 | 35.5x | **0.0851** | 10.7 | `+0.22` (violates C0 `0.085`!) |
| **C** | `Opt09_PreStagV6_HeavySideC0` | +1.39 | +1.10 | `[-0.83, +3.07]` | +0.81 | +0.53 | +5.96% | -5.82% | +1.02 | 35.5x | **0.0500** | 10.8 | C0 fixed at `-0.01` SR |
| **C** | **`Opt07_RP50_on_Fam1_VG`** | +1.42 | **+1.21** | `[-0.59, +2.93]` | **+0.99** | **+0.78** | +4.54% | -3.82% | +1.19 | **18.0x** | 0.0500 | 18.9 | **`+0.31` (`91.5%`)** |
| **C** | **`Opt07_RP50_R3_GARCH_BalLK`** | +2.12 | **+1.80** | `[-0.08, +3.68]` | **+1.47** | **+1.15** | **+8.66%** | -3.84% | **+2.26** | 34.5x | 0.0500 | **9.2** | **`+0.90` (`98.6%`)!** |
| **C** | `Opt07_RP50_R4_CvxGARCH_TC` | +1.83 | +1.50 | `[-0.31, +3.39]` | +1.18 | +0.85 | +6.75% | -4.06% | +1.66 | 32.7x | 0.0500 | 11.4 | `+0.61` (`92.0%`, **< R3!**) |
| **C** | `Opt08_R3_Uniform_on_Fam1_VG` | +1.22 | **+1.05** | `[-0.91, +2.89]` | **+0.89** | **+0.72** | +3.69% | -3.89% | +0.95 | **13.7x** | 0.0415 | 18.9 | **`+0.16` (`2x +0.28`)** |
| **C** | **`Opt08_R3_Uniform_on_RP50`** | +1.53 | **+1.38** | `[-0.58, +3.26]` | **+1.22** | **+1.06** | +4.91% | **-3.55%** | +1.38 | **12.6x** | 0.0500 | 14.2 | **`+0.48` (`TO -50%`, unscaled!)** |
| **C** | `Opt08_R3_Uniform_on_Opt07_GARCH` | +1.90 | **+1.67** | `[-0.23, +3.60]` | **+1.45** | **+1.23** | +7.29% | -4.48% | +1.63 | **21.9x** | 0.0500 | 11.6 | `+0.78` (`96.0%`, `3x +0.90`) |
| **D (`Un16` 2.67y)** | `Base_V16_Fam1_ZeroShot_VG` | +0.54 | **+0.30** | `[-0.77, +1.42]` | +0.07 | -0.16 | +2.91% | -5.08% | +0.21 | 20.2x | 0.0000 | 26.1 | Ref |
| **D** | `Opt09_Fam1_EqWt6 / Shrink50` | +0.43/+0.49 | **+0.20 / +0.26** | `[-0.84, +1.31]` | -0.03/+0.03 | -0.26/-0.20 | +1.85/+2.39% | -5.38/-5.22% | +0.13/+0.17 | 19.9/20.0x | 0.0000 | 26.3 | **`-0.10 / -0.05` (VG won!)** |
| **D** | `Opt07_RP50_on_Fam1_VG` | +0.49 | +0.32 | `[-0.79, +1.46]` | +0.15 | -0.02 | +3.03% | -6.14% | +0.18 | **14.2x** | 0.0500 | 25.9 | `+0.01` (`2x +0.08`) |
| **D** | `Opt07_RP50_R3_GARCH_BalLK` | +0.88 | +0.61 | `[-0.52, +1.80]` | +0.34 | +0.06 | +7.41% | -6.61% | +0.41 | 28.0x | 0.0500 | 20.0 | `+0.30` (`85.5%`) |
| **D** | `Opt07_RP50_R4_CvxGARCH_TC` | +0.61 | **+0.34** | `[-0.80, +1.52]` | +0.08 | -0.19 | +3.76% | -6.75% | +0.21 | 25.6x | 0.0500 | **34.2** | `+0.04` (**worse pK4 & < R3!**) |
| **D** | **`Opt08_R3_Uniform_on_Fam1_VG`** | +0.67 | **+0.52** | `[-0.58, +1.65]` | **+0.37** | **+0.22** | +4.72% | **-3.98%** | +0.44 | **12.1x** | 0.0415 | 24.5 | **`+0.22` (`94.8%`, `2x +0.30`)** |
| **D** | **`Opt08_R3_Uniform_on_PreStagV6`** | +0.89 | **+0.72** | `[-0.36, +1.87]` | **+0.55** | **+0.37** | **+9.44%** | -6.05% | **+0.57** | **19.1x** | 0.0500 | 21.9 | **`+0.41` (`96.3%`)** |

### 4.2 Per-Family Seed Bagging Audit (`Val-Gated` vs `EqWt6` vs `Shrink50`)

`Val-Gated` beat `EqWt6` on **7 out of 10** blind family-lockbox tests (`Fam1 A: -0.58 vs -0.69`, `Fam3 A: -1.83 vs -2.40`, `Fam4 A: -0.80 vs -0.83`, `Fam1 B: +0.72 vs +0.68`, `Fam2 B: +3.37 vs +3.20`, `Fam3 B: -0.47 vs -0.84`, `Fam1 D: +0.30 vs +0.20`), tied on `Fam1 C (+0.89 vs +0.89)`, and only lost on `Fam2 A (+1.30 vs +1.58)` and `Fam4 B (-0.09 vs +0.14)`. **`Opt-07`/`Opt-09`'s `EqSeed` lift did NOT transfer out-of-sample.**

### 4.3 Mandatory 2×2 Controlled Decomposition (`Baseline` / `Exec-Only` / `Risk-Only` / `Combined`)

Computed on **EXACT identical bars & cost schedules (`0x / 1x / 2x / 3x`)**, with exact **Zero-Cost Gain (`ΔSR_0x`)** and **Interaction Term**:
$$I = \big(\text{SR}_{\text{Combined}} - \text{SR}_{\text{Base}}\big) - \big(\text{SR}_{\text{ExecOnly}} - \text{SR}_{\text{Base}}\big) - \big(\text{SR}_{\text{RiskOnly}} - \text{SR}_{\text{Base}}\big)$$

| Lockbox & 2×2 Design | Cost | Baseline | Exec-Only (`ΔE`) | Risk-Only (`ΔR`) | Combined (`ΔC`) | **Interaction `I`** | TO (B / E / R / C) | pK4h (B / E / R / C) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **A**: `RawWarm` × `[Risk=Opt07 RP50+CvxGARCH, Exec=Opt08 R3]` | **0x** | +0.232 | -0.032 (**-0.264**) | -0.649 (**-0.881**) | -0.683 (**-0.915**) | **+0.230** | 29.4 / 16.4 / 37.5 / 26.3x | 22.2 / 29.3 / 14.6 / 20.1 |
| | **1x** | -0.157 | -0.268 (-0.111) | -1.067 (-0.910) | -1.014 (-0.857) | **+0.164** | | |
| | **2x** | -0.546 | -0.503 (**+0.043**) | -1.484 (-0.938) | -1.344 (-0.798) | +0.097 | | |
| | **3x** | -0.933 | -0.738 (**+0.195**) | -1.901 (-0.968) | -1.675 (-0.742) | +0.031 | | |
| **A**: `RawWarm` × `[Risk=PreStagV6, Exec=Opt08 R3]` | **0x** | +0.232 | -0.032 (-0.264) | -0.063 (-0.295) | +0.160 (-0.072) | **+0.487** | 29.4 / 16.4 / 51.6 / 32.3x | 22.2 / 29.3 / 23.0 / 29.2 |
| | **1x** | -0.157 | -0.268 (-0.111) | -0.454 (-0.297) | -0.114 (**+0.043**) | **+0.451** | | |
| | **2x** | -0.546 | -0.503 (+0.043) | -0.845 (-0.299) | -0.388 (**+0.158**) | **+0.414** | | |
| **A**: `Fam2` × `[Risk=Opt09 EMA25, Exec=Opt08 R3]` | **0x** | +1.671 | +1.314 (-0.357) | +1.417 (-0.254) | +1.696 (**+0.025**) | **+0.636** | 42.8 / 25.1 / 34.5 / 18.5x | 23.8 / 19.3 / 23.6 / 19.0 |
| | **1x** | +1.323 | +1.086 (-0.237) | +1.154 (-0.169) | **+1.529 (+0.206)** | **+0.612** | | |
| | **2x** | +0.974 | +0.859 (-0.115) | +0.891 (-0.083) | **+1.361 (+0.387)** | **+0.585** | | |
| **B**: `Raw` × `[Risk=Opt07 RP50+CvxGARCH, Exec=Opt08 R3]` | **0x** | +1.719 | +1.541 (**-0.178**) | +0.939 (**-0.780**) | +0.656 (**-1.063**) | -0.105 | 20.6 / 10.8 / 23.9 / 15.4x | 6.2 / 6.4 / 7.9 / 9.2 |
| | **1x** | +1.435 | +1.382 (-0.053) | +0.669 (-0.766) | +0.478 (-0.957) | -0.138 | | |
| | **2x** | +1.151 | +1.223 (**+0.072**) | +0.399 (-0.752) | +0.300 (-0.851) | -0.171 | | |
| | **3x** | +0.867 | +1.064 (**+0.197**) | +0.130 (-0.737) | +0.121 (-0.746) | -0.206 | | |
| **B**: `Raw` × `[Risk=Opt07 RP50 Only, Exec=Opt08 R3]` | **0x** | +1.719 | +1.541 (-0.178) | +1.735 (+0.016) | **+2.160 (+0.441)** | **+0.603** | 20.6 / 10.8 / 12.3 / **9.1x** | 6.2 / 6.4 / 6.3 / 6.6 |
| | **1x** | +1.435 | +1.382 (-0.053) | +1.562 (+0.127) | **+2.028 (+0.593)** | **+0.519** | | |
| | **2x** | +1.151 | +1.223 (+0.072) | +1.389 (+0.238) | **+1.897 (+0.746)** | **+0.436** | | |
| **B**: `Raw` × `[Risk=PreStagV6, Exec=Opt08 R3]` | **0x** | +1.719 | +1.541 (-0.178) | +0.489 (-1.230) | +0.999 (-0.720) | **+0.688** | 20.6 / 10.8 / 30.0 / 18.1x | 6.2 / 6.4 / 6.4 / 6.7 |
| | **1x** | +1.435 | +1.382 (-0.053) | +0.246 (-1.189) | +0.847 (-0.588) | **+0.654** | | |
| **C**: `Fam1` × `[Risk=Opt07 RP50+CvxGARCH, Exec=Opt08 R3]` | **0x** | +1.177 | +1.219 (**+0.042**) | +1.833 (**+0.656**) | +1.833 (+0.656) | -0.042 | 25.2 / 13.7 / 32.7 / 21.2x | 18.4 / 19.0 / 11.4 / 15.5 |
| | **1x** | +0.893 | +1.052 (**+0.159**) | +1.504 (**+0.611**) | **+1.603 (+0.710)** | -0.060 | | |
| | **2x** | +0.608 | +0.885 (**+0.277**) | +1.176 (+0.568) | **+1.373 (+0.765)** | -0.080 | | |
| | **3x** | +0.323 | +0.718 (**+0.395**) | +0.848 (+0.525) | **+1.142 (+0.819)** | -0.101 | | |
| **C**: `Fam1` × `[Risk=Opt07 RP50 Only, Exec=Opt08 R3]` | **0x** | +1.177 | +1.219 (+0.042) | +1.418 (+0.241) | +1.533 (+0.356) | **+0.073** | 25.2 / 13.7 / 18.0 / **12.6x** | 18.4 / 19.0 / 18.9 / **14.2** |
| | **1x** | +0.893 | +1.052 (+0.159) | +1.206 (+0.313) | **+1.375 (+0.482)** | +0.010 | | |
| | **2x** | +0.608 | +0.885 (+0.277) | +0.995 (+0.387) | **+1.218 (+0.610)** | -0.054 | | |
| **D**: `Fam1` × `[Risk=Opt07 RP50+CvxGARCH, Exec=Opt08 R3]` | **0x** | +0.535 | +0.672 (**+0.137**) | +0.609 (+0.074) | +0.670 (+0.135) | -0.076 | 20.2 / 12.1 / 25.6 / 18.0x | 26.1 / 24.5 / 34.2 / 42.0 |
| | **1x** | +0.304 | +0.520 (**+0.216**) | +0.344 (+0.040) | +0.470 (+0.166) | -0.090 | | |
| | **2x** | +0.072 | +0.369 (**+0.297**) | +0.079 (+0.007) | +0.270 (+0.198) | -0.106 | | |
| **D**: `Fam1` × `[Risk=PreStagV6, Exec=Opt08 R3]` | **0x** | +0.535 | +0.672 (+0.137) | +0.818 (+0.283) | +0.891 (+0.356) | -0.064 | 20.2 / 12.1 / 29.2 / 19.1x | 26.1 / 24.5 / 19.7 / 21.9 |
| | **1x** | +0.304 | +0.520 (+0.216) | +0.575 (+0.271) | **+0.719 (+0.415)** | -0.072 | | |

**Key 2×2 Economic Insights**:
1. **Zero-Cost (`ΔSR_0x`) Exposes the Crash Failure**: On Lockboxes A & B, `Opt-07 CvxGARCH` lost **`-0.881` (A)** and **`-0.780` (B)** *at zero transaction cost* — proving its crash blowup is **pure adverse leverage timing**, not transaction costs!
2. **Exec-Only (`Opt-08`) Pays a Small `0x` Lag on Short Crashes (`-0.264` A, `-0.178` B) That Immediately Reverses Into Positive Cost-Saved Alpha at `2x/3x` (`+0.04..+0.20`) and Is Positive Even at `0x` Over 1–2.67 Years (`+0.042` C, `+0.137` D)** because deadband throttling filters noise whipsaw!
3. **Strong Positive Interaction (`I = +0.45..+0.69`)**: Stacking `Opt-08` on top of high-churn risk layers (`PreStagV6`, `RP50`, `Fam2_EMA25`) produces **super-additive synergy** on crashes because `Opt-08` damps the risk layer's leverage-rebalance whipsaw! On `Unseen-16` 1y (C), `RP50 + Opt-08` is cleanly additive (`I = +0.010`), lifting `1x` `+0.89 -> +1.38`, `2x` `+0.61 -> +1.22`, cutting TO `25.2x -> 12.6x` with ZERO leverage up-scaling!

---

## 5. Test 3 — Canonical 4-Law Linear Benchmark (`Lin_Equal4Laws`) vs Deep RL

Sanity check on exploratory `u16` (`2024-01..2026-09`): `Lin_Equal4Laws_RawExec = +1.80`, `PreStag8p5 = +1.78` (exact match to Opt-09 R5 `+1.77`).

| Lockbox | Strategy (ZERO Fitted Parameters vs Deep RL) | 0x | **1x** | 1x 95% CI | **2x** | **3x** | Ret% | MDD% | TO | β_BTC | `r(RL)` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **A (`u16` Fwd)** | `RL: V16_Blind_Raw` | +0.25 | **-0.13** | `[-2.93, +2.65]` | -0.51 | -0.89 | -0.13% | -1.44% | 28.9x | -0.03 | 1.00 |
| **A** | **`Lin_Equal4Laws_RawExec`** | +0.52 | **+0.36** | `[-3.13, +4.17]` | **+0.19** | **+0.02** | +0.99% | -6.19% | 44.6x | -0.12 | +0.78 |
| **A** | `Lin_Equal4Laws_RP50_CvxGARCH` | +1.22 | **+0.93** | `[-2.60, +4.51]` | +0.64 | +0.34 | +1.35% | -2.65% | 35.8x | -0.06 | +0.70 |
| **A** | `Lin_P_Carry` (Funding only) | +2.99 | **+2.86** | `[-0.66, +6.62]` | **+2.72** | **+2.59** | **+9.71%** | -4.72% | 36.4x | -0.13 | +0.65 |
| **A** | `Lin_P_Basis` (Premium only) | +2.37 | **+1.91** | `[-1.38, +5.10]` | +1.46 | +1.00 | +4.33% | -3.75% | 82.1x | -0.05 | +0.67 |
| **A** | `Lin_P_Crowd` (Top-LSR only) | +1.02 | **+0.91** | `[-2.52, +4.69]` | +0.81 | +0.70 | +3.13% | -7.18% | 31.5x | -0.12 | +0.58 |
| **A** | **`Lin_P_IdioMom` (Momentum only)** | -4.32 | **-4.61** | **`[-7.18, -2.23]`** | **-4.89** | **-5.16** | **-11.29%** | -11.29% | 59.7x | -0.01 | +0.22 |
| **B (`Un16` Fwd)** | `RL: V16_Blind_Raw` | +1.72 | **+1.44** | `[-2.76, +5.20]` | +1.15 | +0.87 | +1.25% | -1.63% | 20.6x | -0.01 | 1.00 |
| **B** | **`Lin_Equal4Laws_RawExec`** | +1.95 | **+1.82** | `[-2.02, +5.23]` | **+1.70** | **+1.58** | +6.03% | -4.20% | 31.9x | -0.03 | +0.68 |
| **B** | **`Lin_Equal4Laws_RP50`** | +2.52 | **+2.39** | `[-1.53, +5.90]` | **+2.27** | **+2.15** | +7.75% | -4.17% | 31.6x | -0.06 | +0.68 |
| **B** | `Lin_P_Carry / Basis / Crowd` | — | **+1.90 / +1.49 / +0.95** | — | +1.80/+1.20/+0.85 | — | +7.0/+3.9/+3.2% | — | — | — | — |
| **B** | **`Lin_P_IdioMom`** | -1.78 | **-1.95** | `[-5.19, +1.10]` | -2.12 | -2.29 | -3.21% | -3.93% | 22.7x | -0.01 | +0.22 |
| **C (`Un16` 1y)** | `RL: V16_Fam1_ZeroShot` | +1.18 | **+0.89** | `[-0.87, +2.65]` | +0.61 | +0.32 | +3.38% | -3.83% | 25.2x | -0.00 | 1.00 |
| **C** | `Lin_Equal4Laws_RawExec` | +0.86 | **+0.70** | `[-1.24, +2.52]` | +0.54 | +0.38 | +7.58% | -8.37% | 41.3x | -0.03 | +0.51 |
| **C** | `Lin_Equal4Laws_RP50_CvxGARCH` | +1.39 | **+1.11** | `[-0.98, +3.00]` | +0.83 | +0.56 | +5.69% | -3.39% | 32.0x | -0.03 | +0.47 |
| **C** | `Lin_P_Carry / Basis / Crowd / IdioMom` | — | `+0.90 / +0.12 / +1.62 / -1.13` | — | — | — | — | — | — | — | — |
| **C-pre (No-OI)** | `RL: V16_Fam1_ZeroShot` vs `Lin_Eq4` | +0.14/-0.19 | **-0.06 vs -0.34** | `[-1.42, +1.38]` | -0.26/-0.49 | -0.46/-0.64 | -0.46/-5.88% | -5.08/-13.91% | 17.4/31.5x | -0.01 | +0.60 |
| **D (`Un16` 2.67y)** | `RL: V16_Fam1_ZeroShot` vs `Lin_Eq4` | +0.54/+0.25 | **+0.30 vs +0.10** | `[-0.77, +1.42]` | +0.07/-0.06 | -0.16/-0.21 | +2.91/+1.28% | -5.08/-13.91% | 20.2/34.9x | -0.01 | +0.56 |

**Smoking-Gun Diagnosis**:
- The `-0.13` dip on Lockbox A was a **factor-specific Momentum crash (`Lin_P_IdioMom = -4.61`, `CI [-7.18, -2.23]`, `p < 0.001`)** — Carry (`+2.86`), Basis (`+1.91`), and Crowd (`+0.91`) were ALL strongly profitable!
- **Deep RL (`V16_Fam1/3/4`) actually UNDERPERFORMED a zero-parameter equal-weight linear formula (`Lin_Equal4Laws`) on BOTH Lockbox A (`-0.13 vs +0.36`) and Lockbox B (`+1.44 vs +1.82`)**, and barely beat it on Lockboxes C (`+0.89 vs +0.70`) & D (`+0.30 vs +0.10`) — though RL did maintain much lower MDD (`-1.4%..-5.1%` vs `-4.2%..-13.9%`). Only **architecturally sealed `V16_Fam2` (BasisOnly)** decisively beat linear on Lockbox B (`+3.37 vs +1.82`), confirming that **clean factor-stream isolation (not unconstrained deep-RL policy complexity)** is the real driver!

---

## 6. Test 4 — Cold-Start vs Warm-History Forensic Ablation (`Sep 01..10` vs `Sep 10..Dec 11`)

| Lockbox & Variant | Full `Sep01..Dec11` (`1x`, Ret, TO) | Early `Sep01..Sep10` (54 bars: `1x`, Ret, `m_mean/m_max`) | **Post-Warmup `Sep10..Dec11`** (558 bars: `1x`, Ret, `m_mean/m_max`, `pK4h`) | Diagnosis |
|---|---|---|---|---|
| **A**: `u16_Raw_Ref` | `-0.13` (`-0.13%`, `28.9x`) | `-0.98` (`-0.08%`, `1.00/1.00`) | **`-0.06`** (`-0.06%`, `1.00/1.00`, `pK4 23.9`) | Flat base |
| **A**: `u16_InvCorrDD_COLD` vs **`WARM`** | `-0.30` vs **`+0.12`** | `-1.65` vs `-0.44` | `-0.18` vs **`+0.17`** (`+0.13%`) | **Warm history DOES fix `InvCorrDD` (`+0.42` SR)!** |
| **A**: `u16_PreStagV6_Inv_COLD` vs **`WARM`** | `-0.83` vs **`-0.45`** (`56.2x`) | `-2.57` (`m=2.10/2.51`) vs `-1.60` (`m=2.07/2.35`) | `-0.65` vs **`-0.32`** (`-0.50%`, `m=1.75/2.52`) | Warm fixes `InvCorrDD` half; **post-Sep10 still `-0.49` below `Inv_WARM`!** |
| **A**: `u16_PreStagV6_Raw_COLD` vs **`WARM`** | `-0.42` vs **`-0.45`** (`51.6x`) | `-1.29` (`m=2.14/2.48`) vs `-1.65` (`m=2.10/2.32`) | `-0.33` vs **`-0.33`** (`-0.52%`, `m=1.82/2.63`) | **IDENTICAL post-Sep10 (`-0.33 vs -0.06` Raw) — NOT cold-start!** |
| **A**: `u16_Opt07_GARCH_Raw_COLD` vs **`WARM`** | `-0.86` vs **`-0.98`** (`45.1x`) | `-4.91` (`m=1.52/2.28`) vs **`-6.07`** (`m=1.53/2.23`) | `-0.45` vs **`-0.46`** (`-0.50%`, `pK4 9.3`) | **Warm is WORSE than cold — genuine whipsaw!** |
| **A**: `u16_Opt07_CvxGARCH_Raw_COLD` vs **`WARM`** | `-1.28` vs **`-1.07`** (`37.5x`) | `-5.54` (`m=1.43/1.96`) vs **`-5.89`** (`m=1.47/2.01`) | `-0.78` vs **`-0.50`** (`-0.50%`, `pK4 15.3`) | **Fails BOTH early AND post-Sep10 even when warm!** |
| **B**: `un16_Raw_Ref` | **`+1.44`** (`+1.25%`, `20.6x`) | `+8.92` (`+0.57%`, `1.00/1.00`) | **`+0.83`** (`+0.66%`, `1.00/1.00`, `pK4 6.2`) | Strong post-Sep10 base |
| **B**: `un16_PreStagV6_Inv_COLD` | **`-0.21`** (`-0.36%`, `32.5x`) | **`+7.77` (`+1.13%`, `m=2.33/2.51`)** | **`-1.05` (`-1.48%`, `m=1.86/3.03`)** | **100% of failure happened AFTER Sep 10 (NOT cold-start)!** |
| **B**: `un16_Opt07_GARCH / CvxGARCH_Raw_COLD` | `+0.82` / `+0.67` | **`+10.00` / `+9.65`** (`+1.22% / +0.99%`) | **`-0.15` / `-0.26`** (`-0.20% / -0.27%`) | **Profited Sep 1–10; lost AFTER Sep 10 (`-1.0` SR vs Raw)!** |
| **B**: `un16_Fam1_Raw_Ref` | **`+0.72`** (`+0.68%`, `19.3x`) | `+6.78` (`+0.40%`, `1.00/1.00`) | **`+0.32`** (`+0.27%`, `1.00/1.00`, `pK4 7.0`) | Positive post-Sep10 |
| **B**: `un16_Fam1_PreStagV6_COLD` vs **`WARM_WF6`** | `-0.43` vs **`-0.31`** (`28.6x`) | `+5.65` vs `+6.80` (`+0.95%`, `m=2.15/2.33`) | `-1.02` vs **`-1.03`** (`-1.47%`, `m=1.71/3.07`) | **2.67y warm history changed NOTHING post-Sep10 (`-1.03`)!** |
| **B**: `un16_Fam1_Opt07_GARCH_COLD` vs **`WARM_WF6`** | `-0.39` vs **`-0.55`** (`24.5x`) | `+6.13` vs `+3.79` (`m=1.76/1.98`) | `-0.97` vs **`-0.91`** (`-1.07%`) | **Warm history did NOT save GARCH post-Sep10!** |
| **B**: `un16_Fam1_Opt07_CvxGARCH_COLD` vs **`WARM_WF6`** | `-0.57` vs **`-0.40`** (`22.7x`) | `+6.47` vs `+3.19` (`m=1.55/1.78`) | `-1.22` vs **`-0.68`** (`-0.75%`) | **Still `-1.00` SR below Raw post-Sep10 even when warm!** |

**100% Honest Conclusion on Test 4**: Warm history fixes `InvCorrDD`'s cold-start lag on Lockbox A (`-0.30 -> +0.12`), **but DOES NOT FIX `PreStagV6`, `Opt-07 GARCH`, or `Opt-07 CvxGARCH`**! All three suffer **real post-Sep-10 pro-cyclical leverage whipsaw** (levering up `1.5x–2.5x` into low-vol crash breathers and slashing leverage after crash legs) on BOTH Lockbox A and Lockbox B.

---

## 7. Signal-Available Time vs Trade-Execution Time & Causality Audit

Programmatically verified in `run_signal_vs_execution_alignment_audit()` inside [prosecutor2_blind_liedetector.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor2_blind_liedetector.py):

1. **Bar-by-Bar Timestamp Contract (`eval_blind_weight_matrix`)**:
   - **Decision bar**: `oix[k] - 1` (bar open `ts[t-1]`, bar close **`t_signal_ready = ts[t]`**). All market tensors (`X_odd`, `X_even`, `vol_ref`, `v6`, `cov_shrunk`, `quote_vol`) at index `t-1` are strictly computed from data `<= ts[t]`.
   - **Execution bar**: **`t_trade_exec = ts[t]`** (open of bar `oix[k]`). Executed weight is `we[k] = weights_4h[oix[k] - 1]`.
   - **Return accrual**: **`t_return_accrued = ts[t] + 4h`** (close of bar `oix[k]`), earning `we[k] * (ret1[oix[k]] - funding[oix[k]]) - cost(|we[k] - we[k-1]|)`.
   - **Cold vs Warm Boundary (`2026-09-01 00:00 UTC`, `idx = 12414`)**:
     - Cold checkpoints (`V16_Fam*_blind_fwd_oos.npz`): `sum(|w[12413]|) == 0.0` (bar 0 is flat; first trade executes at `2026-09-01 04:00 UTC`).
     - Warm-stitched checkpoints: `sum(|w[12413]|) == 0.14165421` (strictly pre-`2026-09-01` OOS weights from `2026-08-31 20:00` bar close; executes at `2026-09-01 00:00 UTC` with ZERO post-Sep-1 data).
2. **Double-Purge Verification (`PURGE = 42` bars = `7.0` days)**:
   - `train_end_utc = 2026-02-16 08:00:00` (`idx 11235`) -> **Purge 1 = `42` bars** -> `val = 2026-02-23 12:00:00 .. 2026-08-24 20:00:00` -> **Purge 2 = `42` bars** -> `blind_test = 2026-09-01 00:00:00 .. 2026-12-11 20:00:00`. `assert_purge_42_both = True`.
3. **Live 10× Future-Corruption Prefix-Causality Check (`cut = 2026-09-01 00:00 UTC`, `idx = 12414`)**:
   - Multiplied ALL bundle tensors (`X_odd`, `X_even`, `ret1`, `funding`, `vol_ref`, `v6`, `cov_shrunk`, `quote_vol`) at `t >= 12414` by `10.0` and verified max absolute difference on `t < 12414`:
     - `Opt-03 v17_physics_features`: **`0.00e+00`**
     - `Opt-07 RP50`: **`0.00e+00`**
     - `Opt-07 CvxGARCH`: **`0.00e+00`**
     - `Opt-08 LOCKED_UNIFORM_R3_CFG`: **`0.00e+00`**
     - `PreStagV6`: **`0.00e+00`**
4. **Zero Coin Overlap**: `len(set(unseen16) & set(u16)) == 0`; `BTCUSDT` used strictly as external read-only benchmark (`btc_ref_ret1`), never traded or ranked.

---

## 8. Complete Failure & Degradation Registry

Every single failure, negative return, high-turnover whipsaw, or degraded module observed across ALL blind lockboxes:

1. **Idiosyncratic Momentum Collapse (`Lin_P_IdioMom`)**: `-4.61` (`-11.29%`, `p < 0.001`) on Lockbox A, `-1.95` on B, `-1.13` on C, `-0.72` on D -> dragged `V16_Fam1` (`-0.58`), `V16_Fam3` (`-1.83`), `V16_Fam4` (`-0.80`), and `V16_Blind_Raw` (`-0.13`) negative on Lockbox A!
2. **Pre-OI / Missing-Metrics Collapse (`Lockbox C-pre`, `2024-01..2025-09`)**: Without live Binance OI/LSR metrics, almost EVERYTHING failed: `V16_Fam1_ZeroShot = -0.06` (`2x -0.26`), `Lin_Equal4Laws = -0.34`, `Lin_P_Basis = -0.74`, `Lin_P_Crowd = -0.96` (`pK4h = 518.5`), `Opt03_13Law_Core = -0.50` (`MDD -17.37%`), `Opt03_Basis4 = -0.55`. **Live deployment is strictly contingent on live OI/LSR/premium feed integrity!**
3. **`Opt-07 CvxGARCH R4` (`TripleCrown`) Crash Failure & Overfit Tuning**: Crashed `-0.16 -> -1.07` (Lockbox A warm, `Ret -1.17%`), degraded `+1.44 -> +0.67` (Lockbox B), degraded `V16_Fam2` `+1.32 -> -0.25` (A) and `+3.37 -> +2.31` (B), had *worse* kurtosis (`pK4h = 34.2 vs 26.1`) on Lockbox D, and **underperformed simpler `Opt-07 GARCH R3` on `4/4` blind lockboxes** (`-1.07 vs -0.98` A, `+0.67 vs +0.82` B, `+1.50 vs +1.80` C, `+0.34 vs +0.61` D).
4. **Legacy `PreStagV6_Bal8p5` & `Opt-07 GARCH R3` Crash Whipsaw**: Both degraded Lockbox A (`-0.45 / -0.98` warm, `TO 56.2x / 45.1x`) AND Lockbox B (`-0.21` / `+0.82`, with `Sep10-Dec11 = -1.05` / `-0.15` vs `Raw +0.83`). On `Unseen-16 Fam1` warm (`wf6`), `PreStagV6` dropped `+0.72 -> -0.31` (`Sep10-Dec11 = -1.03`) and `GARCH` dropped `+0.72 -> -0.55`.
5. **`Opt-03` Broken `34/34` Streak & Failed Laws**: `ch58_v17_oi_idio42_build` (`-1.13 / -1.44 / -2.26 / -1.37`, `0/5`!), `ch60_v17_smooth_minus_jump84` (`-0.77 / -2.24 / -0.46 / -0.36`, `0/5`!), `ch66_v17_jensen_concave_168` (`-2.51` A, `-2.98` B), `ch56_bf_disloc` (`-0.76 / -0.46 / -0.54`), `ch57_oi_pos_basis` (`-0.74 / -0.83 / -0.43`), `ch62_basis_sq_breakout` (`-1.50 / -0.20 / -0.29`), `Opt03_EvenGateRouted` (`-0.29` C, `-0.37` D), and standalone `13-Law Core` on `Unseen-16` 2.67y (`-0.29` 24h / `-0.05` 48h, `MDD -18.75%`).
6. **`Opt-09` / `Opt-07` `Equal-Seed Bagging (EqWt6)`**: Lost to `Val-Gated` on **`7/10` blind family tests**, including `V16_Blind_Raw` on A (`-0.24 vs -0.16`), B (`+1.31 vs +1.44`), and D (`+0.20 vs +0.30`).
7. **`Opt-08` `0x` Entry Lag on Fast 102d Crashes**: On Lockboxes A & B, `Opt-08` had slight `1x` drag on unscaled `Raw` (`-0.11` A, `-0.05` B) because `0x` throttling lag (`-0.26` A, `-0.18` B) exceeded `1x` fee savings (though it turned positive at `2x` and `3x` on BOTH!).
8. **Unverified 1h Stack (`Opt-02` + `Opt-08 1h`)**: Zero 1h blind bundles exist; the `+3.20 -> +3.40` 1h jump in `opt_lab` has **ZERO blind out-of-distribution evidence**.

---

## 9. Interval Estimates (42-Bar Block-Bootstrap 95% CIs) & Epistemic Uncertainty Bounds

| Lockbox (Window Length) | Strategy | `1x` SR | **`1x` 95% CI** (`P>0`) | `2x` SR | **`2x` 95% CI** (`P>0`) |
|---|---|---:|---|---:|---|
| **A (`u16` Fwd, 102d)** | `V16_Blind_Raw` | -0.13 | `[-2.93, +2.65]` (`46%`) | -0.51 | `[-3.38, +2.37]` (`36%`) |
| **A (102d)** | `V16_Fam2` (BasisOnly) | +1.32 | `[-0.99, +3.72]` (`87%`) | +0.97 | `[-1.35, +3.47]` (`79%`) |
| **A (102d)** | `Opt03_NonBas7_24h` | +2.28 | `[-0.87, +5.58]` (`92%`) | +2.13 | `[-1.30, +5.58]` (`90%`) |
| **A (102d)** | `Opt07_StrongDD_AutoHier_RP50` | +0.84 | `[-2.35, +3.52]` (`69%`) | +0.64 | `[-2.62, +3.50]` (`63%`) |
| **A (102d)** | `Opt07_RP50_CvxGARCH_Warm` | -1.07 | `[-3.65, +1.50]` (`21%`) | -1.48 | `[-4.03, +1.21]` (`15%`) |
| **B (`Un16` Fwd, 102d)** | `V16_Blind_Raw` | +1.44 | `[-2.76, +5.20]` (`76%`) | +1.15 | `[-2.73, +5.19]` (`70%`) |
| **B (102d)** | `V16_Fam2` (BasisOnly) | +3.37 | `[-0.58, +6.84]` (`96%`) | +3.10 | `[-0.76, +6.70]` (`94%`) |
| **B (102d)** | `Opt07_StrongDD_AutoHier_RP50` | +2.73 | `[-0.61, +5.91]` (`94%`) | +2.61 | `[-0.62, +6.05]` (`94%`) |
| **B (102d)** | `Opt08_R3_on_RP50_Raw` | +2.03 | `[-1.50, +5.41]` (`88%`) | +1.90 | `[-1.53, +5.44]` (`86%`) |
| **B (102d)** | `Opt03_Basis4_24h` | +4.39 | **`[+0.78, +8.05]` (`99%`)** | +4.29 | **`[+0.53, +8.13]` (`99%`)** |
| **C (`Un16` Live OI, 365d)** | `V16_Fam1_ZeroShot` | +0.89 | `[-0.87, +2.65]` (`84%`) | +0.61 | `[-1.20, +2.35]` (`77%`) |
| **C (365d)** | `Opt07_RP50_on_Fam1` | +1.21 | `[-0.59, +2.93]` (`91%`) | +0.99 | `[-0.78, +2.67]` (`88%`) |
| **C (365d)** | `Opt08_R3_on_RP50` | +1.38 | `[-0.58, +3.26]` (`92%`) | +1.22 | `[-0.71, +3.04]` (`90%`) |
| **C (365d)** | `Opt07_RP50_R3_GARCH` | +1.80 | `[-0.08, +3.68]` (`97%`) | +1.47 | `[-0.38, +3.22]` (`94%`) |
| **C (365d)** | `Opt08_R3_on_Opt07_GARCH` | +1.67 | `[-0.23, +3.60]` (`95%`) | +1.45 | `[-0.47, +3.31]` (`93%`) |
| **D (`Un16` Full, 2.67y)** | `V16_Fam1_ZeroShot` | +0.30 | `[-0.77, +1.42]` (`70%`) | +0.07 | `[-1.04, +1.16]` (`55%`) |
| **D (2.67y)** | `Opt08_R3_on_Fam1` | +0.52 | `[-0.58, +1.65]` (`81%`) | +0.37 | `[-0.77, +1.44]` (`75%`) |
| **D (2.67y)** | `Opt08_R3_on_PreStagV6` | +0.72 | `[-0.36, +1.87]` (`89%`) | +0.55 | `[-0.62, +1.68]` (`83%`) |

**Critical Statistical Warning — Zero Effect NOT Excluded at 95% Confidence (No Deterministic Live Promise)**:
- On 102-day Lockboxes A & B, the 95% CBB CI spans **5.5 to 7.6 Sharpe units** — **almost NO strategy achieves 95% single-window statistical significance on 102 days** (only `Opt03_Basis4` on B and `Opt08_NoPartCap_on_Fam2` on B cleared `CI_lo > 0`). Even over a full year (365d) on `Unseen-16` (Lockbox C) and 2.67 years (Lockbox D), **100% of audited strategies have 95% CIs containing `0`** (`Opt08_on_RP50` C: `[-0.58, +3.26]`; `Opt07_R3_GARCH` C: `[-0.08, +3.68]`; `Opt08_on_Fam1` D: `[-0.58, +1.65]`).
- **Epistemic Boundary (Research Reference Only — NOT a Live-Trading Return Promise)**:
  - **Exploratory `u16` claimed Sharpe (`<=2026-09`)**: `+2.61 .. +3.40` (**EXPLORATORY ONLY — severely reused; NOT valid for future inference!**)
  - **Observed Blind Point Estimates on Live-OI Windows (A/B/C)** for an un-levered core (`V16` Basis+Core without `Fam4` clone + `Opt-03` top `NonBas7` sleeve + `Opt-07 StrongDD/RP50` + `Opt-08 4h LOCKED_UNIFORM_R3_CFG`, **DROPPING** `2.0x–2.5x` `PreStagV6`/`CvxGARCH` up-scaling, `EqWt6`, and `ch58/60/66`): **`1x` point estimates span `~+0.60 .. +1.50` (`2x` `~+0.45 .. +1.25`)**, **BUT 95% uncertainty intervals still cross below zero**, and Pre-OI windows (`C-pre`) degrade near/below zero (`-0.06` to `+0.16`).
  - **1-Quarter Crash Regime Uncertainty** (like `2026-09..12` Momentum crash): point estimates span **`-0.50 .. +1.50`** with 95% CIs `±2.8..±3.8` and MDD `-1.5% .. -4.0%` *only if* `2.5x` vol-target up-scaling is disabled. Zero deterministic live profit expectation is asserted.

---

## 10. Exact Reproducible Paths, Commands & Output Verification

```bash
cd /Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114
PYTHONPATH=. /Users/jiangzhiwei/.venvs/rl-crypto/bin/python3 -u \
  roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor2_blind_liedetector.py
```

- **Script**: [prosecutor2_blind_liedetector.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor2_blind_liedetector.py)
- **JSON Output (v2 Colab Clean-Room Verified)**: [PROSECUTOR_2_BLIND_LIE_DETECTOR.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_2_BLIND_LIE_DETECTOR.json) (`SHA-256: 8de4d02f1b83faf1ba61516b7fa72a2530ed0f54117ffea5c852eca23a5aca53`; original v1 preserved in `v1_baseline_archive/` with `SHA-256: bb9801b0d7760b423a0690daafcfc1ac2d9072ffd796159bcfe91dc16dcc9bee`)
- **Markdown Report**: [PROSECUTOR_2_BLIND_LIE_DETECTOR.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_2_BLIND_LIE_DETECTOR.md)

# Overfit Prosecutor 1 — Adversarial Statistical Haircut, Adaptive Hill-Climbing, 2x2 Decomposition, Disjoint `u44` Cold Replay & Synthetic Placebo Audit

> **Author / Role**: `Overfit-Prosecutor-1` (`Adaptive Overfitting, Placebo & Statistical Haircut Auditor`) — Anhui TieJian Engineering Co., Ltd. (蒋志伟)  
> **Audit Date (UTC)**: `2026-12-12T16:31:23Z`  
> **Firewall Guarantee**: Strictly frozen `<= 2026-09-01` data bundles & checkpoints ONLY (`u16 4h`, `u60 4h`, `u16 1h`). **ZERO read/write access to `blind_oos_audit/` or `rl_crypto_blind_oos_audit_results.json`** (100% orthogonal to Prosecutor 2).  
> **Machine-Readable Ledger (v2 Colab Clean-Room Verified)**: `roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.json` (`SHA-256: 193aa1dff8a9388e074a6f8000e8365368d1d2db38777408857eaf7a0dacaa29`; original v1 preserved in `v1_baseline_archive/` with `SHA-256: 33cdad502374b24e6063ab7416aa3ff74460fc1763609baca5d1f7ad7f527039`)  
> **Reproducible Script**: `roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor1_stat_placebo.py`

---

## Executive Verdict: How Much Is Genuine Edge vs Adaptive Overfitting?

**Bottom Line (Evidence- & Uncertainty-First Verdict — Strictly Exploratory Sample):**
1. **Exploratory Core Signal (`V16 Core RL` on Reused `u16 <= 2026-09`) Shows Clean Mechanics & Positive Exploratory Point Estimates, NOT Independent Future Proof**: All audited modules retain `93.7%–99.8%` of Sharpe under `+1 bar` execution delay, pass exact `0.00e+00` sign-odd / prefix-causality checks, and do not fabricate directional alpha on zero-mean AR(1) or block-sign-flipped placebos (`d0x = -0.013..+0.041`, subject to `B = 20` small-sample bounds in Section 8.1). Even on this **heavily reused exploratory window** (`747..1,817` cumulative trials — **CANNOT serve as independent future confirmation**), severe multiple-testing haircuts shrink zero-cherry-pick `V16_PreReg_40F` from `+2.00` raw to **`+0.95` Haircut SR** (`N=2,000`, `t_HAC6 = 3.40`, 7d CBB 95% CI `[+0.81, +3.08]`) and `V16_Fam1` from `+2.34` raw to **`+1.31` Haircut SR** (`t_HAC6 = 4.05`, 95% CI `[+1.24, +3.43]`). Whether any positive edge persists prospectively cannot be established from reused `<= 2026-09` data and must be evaluated alongside Prosecutor 2's untouched blind lockboxes (where full-year 95% CIs still touch zero — zero effect NOT excluded).
2. **The Headline `+2.00 → +3.40 (+1.40 SR)` Leap From `opt_lab` Overlays Is HEAVILY INFLATED BY ADAPTIVE HILL-CLIMBING, VARIANCE-RATIO SCALING, AND `u16`-SPECIFIC OVERFITTING**:
   - **Exact Forensic Anatomy of the `+2.00 → +3.40` Leap**:
     - `V16_PreReg_40F` baseline (`4h 1x`): **`+2.002`**
     - `+ Opt-07 R2/R3` (`EqSeed + StrongDD AutoHier + RP50 + GARCH` on `u16`): **`+1.027`** → `+3.029`. Yet on **disjoint untouched `u44` (`44` coins outside `u16`)**, cold `RP50 + CvxGARCH` adds only **`+0.079` `1x` SR (`-0.017` `2x` SR)** (`+0.155` with simpler R3 linear GARCH), while cutting MDD in half (`-9.3%`)! The rest of the `+1.03` jump on `u16` comes from `u16`-specific 40F-cluster reweighting, a sharp local peak at `vol_gamma=0.50` (`0.40=+2.84 → 0.50=+3.03 → 0.60=+2.83`), Moreira-Muir volatility-scaling amplification of static coin drift (`+0.905 → +1.184` even on a zero-timing constant portfolio!), and **4 rounds of adaptive OOS autopsy (`R1→R4`)** — accompanied by a **`-1.03 SR` Early-vs-Late OOS degradation (`+3.48 → +2.45`)**!
     - `+ Opt-08 R7 Uniform4h` (`FirmBlend`): **`+0.176`** → `+3.205` — **ANOMALOUSLY driven by `+0.124` ZERO-COST (`0x`) gross gain on `Opt07_R3`** (concentrated in `26JulAug: +0.91 → +1.87`), whereas the EXACT same `LOCKED_UNIFORM_R3_CFG` produced **`d0x = -0.067` on `PreReg_40F`**, **`-0.057` on `Hier2L_Unscaled`**, and **`d0x = -0.108` / `d1x = -0.045` on disjoint `u44`**!
     - `+ Opt-02 v2.2` 1h Brake + TWAP on **apples-to-apples 4h UTC clock**: **`+0.088`** → `+3.293` (with **negative** interaction `I = -0.019`, and heavily concentrated in 2025 crash days).
     - `+ 1h sqrt(8760) Variance-Ratio Frequency Inflation`: **`+0.110`** → **`+3.403`** (**PURE STATISTICAL ARTIFACT** from positive 1h autocorrelation `ac1 = +0.0343` pushing Lo-MacKinlay `VR(4h / 4*1h) = 1.0689`, inflating `sqrt(8760)` Sharpe by `+0.110` over true 4h-compounded Sharpe!).
3. **Three Components Failed Adversarial Testing Outright**:
   - **`Opt-03` (`V17_R4_13Law`, claimed `u60 +2.07 / u16 +1.85`)**: Collapsed **`-61%`** on disjoint `u44` (`Train +1.84 → OOS +0.716`, `2x = +0.567`, `MDD = -19.2%`, `Calmar = 0.46`, only `23/44` positive coins). The headline `u60 = +2.07` masked `u44`'s collapse by mixing `u16` winners with `u44` shorts!
   - **`Mode B v2` (`+1.54`)**: Fails Harvey-Liu-Zhu `t >= 3.0` (`t_HAC6 = 2.60`, `2x = 2.25`), Haircut `2x SR = +0.28` (`N=2,000`), crashes `-3.04` in `26JulAug`, `36%` of PnL from `ETHUSDT` alone (`ex-Top1 = +0.98`), `45%` of PnL from Top-10 days (`ex-Top10d = +0.93`), correlates `+0.67..+0.74` with 4h and **degrades** 4h when blended (`+2.63 → +2.36 / +2.05`).
   - **`Opt-07 R4` Custom Convex Exponent (`garch_convex_k=1.8`) & `Opt-02 v2.4` (`hr%8==7` funding skew)**: `R4 CvxGARCH` was engineered by autopsying 12 `u16` shock bars and **loses to simpler R3 linear GARCH (`k=0`) on BOTH `u16` AND disjoint `u44` zero-RL strategies** (`+0.079/-0.017` vs `+0.155/+0.075` on `u44`); `Opt-02 v2.4` has a live **0ms funding-settlement race** (`34%` of incremental gain vanishes when funding settles on pre-close holdings `w[t-2]`).

### Layer-by-Layer Prosecutor Classification Table

| Layer / Component | Claimed 1x SR (Clock) | Apples-to-Apples 4h 1x / 2x | Haircut 1x SR (`N=2k`, Corr Null) | Disjoint `u44` Cold Verdict | Prosecutor Classification (Exploratory `<=26-09`) | Post-Haircut Exploratory Reference (NOT a Live Promise) |
|---|---|---|---|---|---|---|
| **Core RL `V16_PreReg_40F`** (Zero-Cherry-Pick Anchor) | `+2.00` (4h) | `+2.00 / +1.85` | **`+0.95`** (`t_H6=3.40`) | Zero-RL 4-law base holds `+1.62` on `u44` | **`EXPLORATORY POSITIVE ANCHOR`** *(reused window; not future proof)* | **`+0.90 .. +1.30`** *(exploratory haircut)* |
| **Core RL `V16_Fam1` & `Hier2L_Bal_8p5`** | `+2.34 / +2.61` (4h) | `+2.34 / +2.61` (`2x: +2.10/+2.43`) | **`+1.31 / +1.56`** (`t_H6=4.05/4.43`) | Static coin bias accounts for `+0.90` raw SR on `u16` | **`EXPLORATORY POSITIVE — INFLATED`** *(includes `+0.45` vol-scale & selection)* | **`+1.10 .. +1.65`** *(exploratory haircut)* |
| **`Opt-09` (`Shrink50/EMA25` & `PlateauAvg6`)** | `+2.70` (4h) | `+2.70 / +2.52` (`Δ=+0.09` vs `Hier2L`) | **`+1.64`** (`t_H6=4.54`) | Clean C0 fix (`MaxNet: 0.127→0.050`); modest `+0.08..+0.09` lift | **`EXPLORATORY POSITIVE — MODEST`** *(clean C0 constraint; small `ΔSR`)* | **`ΔSR: 0.00 .. +0.05`** *(exploratory)* |
| **`Opt-03` (`V17_R4_13Law` Features)** | `+1.85` (`u16`) / `+2.07` (`u60`) | `+1.85 / +1.71` (`u16`) | **`+0.78`** (`t_H6=3.09`, `2x=2.87`) | **COLLAPSED on `u44`: `+0.72` (`2x +0.57`, MDD `-19.2%`, `Cal 0.46`)** | **`LIKELY ADAPTIVELY OVERFIT`** *(severe `u44` decay + `26JulAug +4.84` spike)* | **`u44` point est: `+0.72` (`2x +0.57`)** |
| **`Opt-07` (`RP50 + R3/R4 CvxGARCH`)** | `+3.03 / +3.07` (4h) | `+3.03 / +3.07` (`2x: +2.80/+2.85`) | *Static DSR invalid (R1→R4 hill-climb)* | **`ΔMDD = -9.3%`** on `u44`; cold `u44` `Δ1x = +0.08` (`2x -0.02`); R4 loses to R3! | **`RISK-CUTTING ON u44 / ADAPTIVELY OVERFIT ON SHARPE`** | **`u44 ΔSR: +0.00..+0.15`** *(NOT `+1.03`!)* |
| **`Opt-08` (`FirmBlend` + `Inst_v22_AdapTWAP`)** | `+3.20` (4h) / `+3.40` (1h) | `+3.20 / +3.29` (`2x: +3.03/+3.08`) | *Static DSR invalid (R1→R7 hill-climb)* | Standalone `u44` `Δ0x=-0.11 / Δ1x=-0.05`; positive `2x` interaction `I=+0.06..+0.12` | **`LIKELY ADAPTIVELY OVERFIT`** *(+0.11 1h VR inflation + u16 `0x` anomaly; 2x/3x cost brake only)* | **`u44 Δ1x: -0.05..+0.05`; `Δ2x+: +0.05..+0.12`** |
| **`Opt-02` (`Mode A v2.3 / v2.4`)** | `+2.75` (1h, `Δ=+0.124`) | `+2.68 / +2.48` (`Δ=+0.066` 4h) | *46% of `+0.124` lift is 1h VR artifact!* | 4h `ex-shocks Δ = +0.04`; `v2.4` has 0ms funding race (`-34%` gain) | **`LIKELY ADAPTIVELY OVERFIT`** *(Sharpe lift mostly Oct-10 + VR inflation; zero blind 1h test)* | **`4h ex-shocks Δ1x: ~+0.04`** *(untested blindly)* |
| **`Mode B v2` (`CausalInvCorrDD`)** | `+1.54` (1h) | `+1.56 / +1.35` | **`+0.49`** (`2x: +0.28`, `t_H6=2.60`) | Fails HLZ `t>=3`, Gate-6 (`JA=-3.04`), `ETH=36%`, `Top10d=45%`, `corr4h=0.74` | **`WEAK / LIKELY ADAPTIVELY OVERFIT`** *(do NOT blend into 4h)* | **Fails `t>=3`; `2x` haircut `+0.28`** |

---

## 1. Frozen Version Snapshot (Mandatory Provenance #1)

- **Git Commit (`HEAD`)**: `aacb2f9049ceb2a10c4bbbb4f7910e0a1db2b546` (`2026-12-05 15:43:06 +0800`, `"v0.50: remove generative-AI declaration section per author decision"`)
- **Python Environment**: `/Users/jiangzhiwei/.venvs/rl-crypto/bin/python3` (`PYTHONPATH=.`)
- **Frozen Market Bundles Audited (Read-Only)**:

| Bundle | Path | File SHA-256 | Internal `data_sha256` | Window (UTC) | OOS Bars |
|---|---|---|---|---|---:|
| `u16_4h` | `checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz` | `727fda0f186b7416...` | `d093020e3e169a80...` | `2021-01-01 .. 2026-08-31 20:00` | `5,844` |
| `u60_4h` | `checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle.npz` | `7da6f4b1473befb7...` | `38a4dc258f334759...` | `2021-01-01 .. 2026-08-31 20:00` | `5,844` |
| `u16_1h` | `checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz` | `0265b1bb6d33c851...` | `76f7182651abe711...` | `2021-01-01 .. 2026-08-31 23:00` | `23,376` |

- **Audited Checkpoint Artifacts (17 `.npz` files, all SHA-256 verified in JSON)**:
  - `V16_PreReg_40F` (`d0ed3a6b5d6b0ddf...`), `Hier2L_Unscaled` (`e9dce4d12d91cd64...`), `V16_Fam1` (`bba0e03fad4713e9...`), `Hier2L_Bal_8p5` (`ac3199e89314e5aa...`)
  - `ModeB_V2_CausalInvCorrDD` (`00563cd0a11d3fde...`)
  - `Opt09_PlateauAvg6` (`f491f5bb585a2b37...`), `Opt09_HeavySideC0` (`b8c2d86169a5b200...`)
  - `Opt02_ModeAv23_Bal` (`cefeeb4440aca141...`), `Opt02_ModeAv23_Grow` (`6f8c0d010ccb561e...`)
  - `Opt07_R3_RP50_Bal` (`be5914839148c073...`), `Opt07_R3_RP50_LowTO` (`8b8577fe9dab20e5...`), `Opt07_R4_TripleCrown` (`a1d55c43dc200e41...`), `Opt07_R4_GrowthBal` (`e6e3aa6aa815fe09...`)
  - `Opt08_R7_All40F_4h` (`0e194d515350191f...`), `Opt08_R7_All40F_1h` (`e12a20b542f2b9ca...`), `Opt08_R7_OrthoMeta_4h` (`345fb1fb66709f5f...`), `Opt08_R7_OrthoMeta_1h` (`40f9b4f546b0f606...`)

---

## 2. Dataset First-Look & Reuse Provenance Ledger (Mandatory Provenance #2)

| Dataset | First-Look Stage / Date | Cumulative Reuse Scope | Approx. Cumulative Trials (`N_nom` / `N_eff`) | Scientific Validity Classification |
|---|---|---|---|---|
| **`u16 4h (2024-01..2026-09)`** | `RSI Gen 0` / `V1` (Nov–Dec 2026) | Reused across **V1–V16 (16 gens)** + **60-Agent Wave 1–4** + **all 10 `opt_lab` agents (`R1..R15`)** | `Opt-10: 547 / 305` → **True: `747` (Tier A) / `1,205` (Tier B) / `1,817` (Tier C)**; `rho_bar=0.733` (`opt_lab=0.856`) | **`EXPLORATORY / 探索性`** — *Severely burned test set; cannot serve as unbiased OOS confirmation for `opt_lab` overlays!* |
| **`u16 1h (2024-01..2026-09)`** | `Mode A v1` & `Mode B v1` (Dec 12) | Reused across Mode A v1, Mode B v1/v2, `Opt-01` R1–R4, `Opt-02` R1–R5 (`v2.0..v2.4`), `Opt-08` R2–R7, `Opt-09` R14 | `~450+` 1h OOS model×config evaluations | **`EXPLORATORY / 探索性`** — *Exact same underlying 974-day price path as `u16 4h`!* |
| **`u60 4h (2021-01..2026-09)`** | `V10` transfer training + `Opt-03` R1–R7 | Training pool for V10–V16 RL + `Opt-03` feature screening; **`u44 = u60 \ u16` NEVER tuned for `Opt-07` or `Opt-08` overlays** | `Opt-03`: 129 feature checks on `u60`; `Opt-07`/`Opt-08`: **0 prior tunes on `u44`** | **`u60`: `EXPLORATORY / 探索性`**; **`u44` for `Opt-07/08` overlays: `SEMI-OOS COLD REPLAY`** *(same time regime, disjoint 44 coins)* |

---

## 3. Part 1 — True Cumulative Trial Count & Severe Multiple-Testing Haircuts

### 3.1 Exposing `Opt-10`'s Trial-Count Undercounting (`1.37x` to `3.32x`)

`Opt-10` Round 6 reported `N_nominal_total = 547` (`N_eff = 305`). Line-by-line forensic inspection of every JSON sweep/grid/ablation artifact across all 9 sibling `opt_lab` workspaces proves `Opt-10` missed hundreds of OOS evaluations:

| Agent / Source | `Opt-10` Counted | True `u16` OOS Evals | Pre-2024 / Feature / Sweep Arms | Forensic Audit Detail |
|---|---:|---:|---:|---|
| Base `V1–V16` + `1h Mode A/B` | 186 | **186** | — | 34 V1–V6 + 118 V7–V16 + 18 Mode A + 16 Mode B v1/v2 |
| `agent01_1h_lowto` | 29 | **35** | 54 | 26 postproc configs on H1_Fam1 OOS + 9 Mode B v2 evals + 54 pre-2024 val/ablation runs |
| `agent02_mode_a_v2` | **12** | **246** | — | **41 distinct Mode A configs/plateau-pts × 6 champions = 246 OOS evals** (Opt-10 undercounted by **20.5x**!) |
| `agent03_v17_features` | **56** | **106** | 146 | **129 4h + 17 1h features scanned** + 106 OOS law/composite/6-ens blend evals |
| `agent04_generalization` | 11 | **12** | 53 | 12 OOS coin-sensitivity audits + 53 V-REx/transfer training arms |
| `agent05_reward_cvar` | **3** | **18** | 108 | 18 OOS val-gating arms + 108 reward/CVaR sweep arms across 17 JSON files |
| `agent06_architecture` | 7 | **0** | 31 | 31 pre-2024 architecture ablation/calibration arms |
| `agent07_ensemble_risk` | 86 | **106** | — | 32 candidates + 54 OOS plateau-grid pts + ~20 documented rejected OOS sweeps (`R3` grid winners explicitly seeded `R4`!) |
| `agent08_execution_stress` | **115** | **365** | — | **365 OOS config×champion / 3×3 plateau / TWAP / POV evaluations** across R1–R7 (Opt-10 undercounted by **3.2x**!) |
| `agent09_interpretability` | **42** | **131** | — | 131 OOS diagnostic/ablation/grid evals across 15 rounds (incl. 4×8=32 Shrink×EMA grid in R12) |
| Wave 1–4 (60-Agent) + RSI Gen 0–17 | 0 | — | ~220 | Conservative ~120 Wave 1–4 audits + ~100 prior RSI Gen 0–17 models on overlapping Binance data |
| **TOTALS** | **547** | **Tier A: `747` (distinct) / Tier B: `1,205` (all OOS)** | **Tier C Grand Cumulative: `1,817`** | **Understatement ratio vs Opt-10: `1.37x` (Tier A), `2.20x` (Tier B), `3.32x` (Tier C)** |

- **Empirical Return Correlation Across All `248` Models (`118` live V7–V16 + `130` opt_lab/Mode B v2, aligned 4h UTC clock)**:
  - `rho_bar_all = 0.7327` (`median = 0.7430`), `rho_bar_live_118 = 0.6803`, **`rho_bar_opt_lab = 0.8555`**!
  - **Eigenvalue Participation Ratio = `1.76`** across 248 models (less than 2 effective independent return factors!).
  - **Why `Opt-10`'s CSCV PBO Drop (`0.335 → 0.024`) Is an Illusion**: Adding 71 adaptively hill-climbed, `0.856`-correlated `opt_lab` overlays (that were iteratively tuned on the EXACT 974-day window CSCV partitions!) causes the hill-climbed overlay to win across all 16 CSCV blocks, artificially collapsing PBO from `0.335` (`0.497` on pure 40 families!) down to `0.024`. And `Opt-07`'s own internal 20-point perturbation CSCV had **`PBO = 0.619`**!

### 3.2 Severe Haircut Sharpes, Harvey-Liu-Zhu (2015) Hurdles, HAC-DSR & 7-Day CBB 95% CIs (`1x` & `2x`, Aligned 4h UTC Clock)

> All metrics below are computed on the **exact same `5,844`-bar UTC 4h clock** (`2.668` years, `null_gauss_SE = 0.6122/yr`, `rho_bar = 0.7327`).  
> - `HC_Corr(N)` = Bailey–López de Prado Haircut Sharpe `SR - E[max SR_null(N, rho=0.7327)]` using **GMM Bartlett HAC-6 SE**.  
> - `DSR_NullC(2k)` = HAC-6 DSR against equicorrelated null (`N=2,000`, `rho=0.7327`); `DSR_NullI(2k)` = adversarial independent null (`rho=0`); `DSR_Opt10(2k)` = using Opt-10's empirical dispersion at `N=2,000`.  
> - `HLZ_BHY(2k)` = Harvey-Liu-Zhu (2015) Benjamini-Yekutieli haircut Sharpe (`N=2,000`, HAC-6).

| Model | 4h `1x` SR | 7d CBB 95% CI (`1x`) | `t_HAC6` / `t_HAC42` | `HC_Corr` `N=500 / 1k / 2k / 5k` | `DSR_NullC` (`2k`) | `DSR_NullI` (`2k`) | `DSR_Opt10` (`2k`) | `HLZ_BHY` (`2k`) | 4h `2x` SR (`95% CI`) | `2x HC_Corr` (`2k / 5k`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---|---|
| `V16_PreReg_40F` | **+2.00** | `[+0.81, +3.08]` | `3.40 / 3.49` | `+1.07 / +1.01 / +0.95 / +0.88` | `0.9467` | `0.4796` | `0.3235` | `+0.00` | `+1.85` `[+0.66,+2.94]` | `+0.80 / +0.73` |
| `Hier2L_Unscaled` | **+2.16** | `[+0.97, +3.25]` | `3.72 / 3.85` | `+1.25 / +1.19 / +1.13 / +1.05` | `0.9737` | `0.6075` | `0.4266` | `+0.00` | `+2.05` `[+0.86,+3.14]` | `+1.01 / +0.94` |
| `V16_Fam1` | **+2.34** | `[+1.24, +3.43]` | `4.05 / 4.25` | `+1.43 / +1.37 / +1.31 / +1.24` | `0.9883` | `0.7261` | `0.5497` | `+0.11` | `+2.10` `[+0.98,+3.19]` | `+1.07 / +0.99` |
| `Hier2L_Bal_8p5` | **+2.61** | `[+1.41, +3.73]` | `4.43 / 4.48` | `+1.68 / +1.62 / +1.56 / +1.49` | `0.9959` | `0.8368` | `0.7176` | `+0.84` | `+2.43` `[+1.22,+3.56]` | `+1.38 / +1.30` |
| `ModeB_V2_CausalInvCorrDD` | **+1.56** *(1h: +1.54)* | `[+0.43, +2.61]` | **`2.60 / 2.69`** *(FAILS `t>=3`!)* | **`+0.61 / +0.55 / +0.49 / +0.41`** | **`0.7925`** | **`0.1977`** | **`0.1168`** | **`+0.00`** | `+1.35` `[+0.22,+2.41]` | **`+0.28 / +0.21`** |
| `Opt03_V17_R4_13Law_u16` | **+1.85** | `[+0.73, +2.87]` | `3.09 / 3.46` *(2x: `2.87`!)* | `+0.90 / +0.84 / +0.78 / +0.71` | `0.9050` | `0.3615` | `0.2380` | `+0.00` | `+1.71` `[+0.59,+2.74]` | `+0.65 / +0.58` |
| `Opt09_PlateauAvg6` | **+2.70** | `[+1.52, +3.78]` | `4.54 / 4.62` | `+1.76 / +1.70 / +1.64 / +1.56` | `0.9971` | `0.8630` | `0.7624` | `+1.00` | `+2.52` `[+1.34,+3.61]` | `+1.46 / +1.39` |
| `Opt02_ModeAv23_Bal` | **+2.68** *(1h: +2.75)* | `[+1.43, +3.81]` | `4.41 / 4.46` | `+1.72 / +1.66 / +1.59 / +1.52` | `0.9957` | `0.8321` | `0.7482` | `+0.83` | `+2.48` `[+1.23,+3.63]` | `+1.40 / +1.32` |
| `Opt07_R3_RP50_Bal`* | **+3.03** | `[+1.78, +4.20]` | `4.92 / 4.94` | `+2.06 / +1.99 / +1.93 / +1.86`* | `0.9992`* | `0.9300`* | `0.8910`* | `+1.51`* | `+2.80` `[+1.55,+3.97]` | `+1.70 / +1.62`* |
| `Opt07_R4_TripleCrown`* | **+3.03** | `[+1.75, +4.25]` | `4.86 / 4.78` | `+2.04 / +1.98 / +1.92 / +1.84`* | `0.9990`* | `0.9210`* | `0.8870`* | `+1.46`* | `+2.80` `[+1.54,+4.03]` | `+1.70 / +1.62`* |
| `Opt08_R7_All40F_4h`* | **+3.20** | `[+1.99, +4.35]` | `5.22 / 5.26` | `+2.23 / +2.17 / +2.11 / +2.03`* | `0.9997`* | `0.9615`* | `0.9356`* | `+1.82`* | `+3.03` `[+1.81,+4.17]` | `+1.93 / +1.85`* |
| `Opt08_R7_All40F_1h`* | **+3.29** *(1h: +3.40)* | `[+2.04, +4.45]` | `5.28 / 5.34` | `+2.31 / +2.24 / +2.18 / +2.10`* | `0.9998`* | `0.9666`* | `0.9493`* | `+1.92`* | `+3.08` `[+1.83,+4.24]` | `+1.97 / +1.89`* |
| `Opt08_R7_OrthoMeta_1h`* | **+3.06** *(1h: +3.14)* | `[+1.84, +4.18]` | `5.04 / 5.13` | `+2.10 / +2.03 / +1.97 / +1.90`* | `0.9994`* | `0.9440`* | `0.9018`* | `+1.61`* | `+2.89` `[+1.66,+4.01]` | `+1.80 / +1.73`* |

*\*CRITICAL STATISTICAL WARNING*: Static single-stage DSR / HLZ formulas assume strategies are pre-registered before viewing the test set. Because `Opt-07` (`R1→R4`) and `Opt-08` (`R1→R7`) performed **sequential adaptive hill-climbing on the exact same `u16` test window** (Dwork et al. 2015), their static DSR values (`0.999+`) are **mathematically invalid upper bounds**. Their true out-of-sample validity must be judged by the disjoint `u44` Cold Replay (Section 6) and 2x2 Decomposition (Section 4)!

---

## 4. Part 2 — Adaptive Hill-Climbing Trajectory Audit (`R1 → R7`) & Temporal Decay

### 4.1 Documented Adaptive Feedback Loops on the Same 974-Day `u16` Slice

| Track | Round-by-Round `1x` SR Trajectory (Same `2024-01..2026-09` `u16` Slice) | Exact Adaptive OOS Peeking Hook |
|---|---|---|
| **`Opt-07`** | `2.00 (PreReg40F)` → `2.44 (R1)` → `2.81 (R2)` → `3.03 / 3.05 (R3)` → `3.03 / 3.07 (R4)` | R1 autopsied top-10 OOS tail bars (`Apr12, Oct10`); R2 saw R1 `TO=31.8x/Cal=3.53` on OOS → switched to EqSeed+StrongDD; R3 autopsied R2 `-3.0%` OOS DD → chose `vol_gamma=0.50` (**sharp local peak: `0.40=+2.84`, `0.50=+3.03`, `0.60=+2.83`, `0.70=+2.62`!**) & picked R3 sensitivity-grid winner `max_mult=2.0`; R4 autopsied top-12 OOS bars of R3's `max_mult=2.0` winner → engineered `garch_convex_k=1.8, ratio_th=1.55` targeting ONLY top `2.2%–4.1%` shock bars! |
| **`Opt-08`** | `2.46 (R1)` → `2.65 (R2)` → `2.66 (R3)` → `2.76 (R4)` → `2.91 (R5)` → `2.94 (R6)` → `3.20 4h / 3.40 1h (R7)` | R1 swept 12 throttle modes × 7 champs on OOS; R2 dropped zero-center after seeing Hier2L drag; R3–R7 sequentially stacked Opt-07 R1 → R2 → R3 OOS winners + Opt-09 R13 winner + Opt-02 v2.2 + AdapTWAP POV100 on the exact same `u16` window. |
| **`Opt-02`** | `2.63 (Base)` → `2.69 (R1)` → `2.71 (R2)` → `2.76 (R3)` → `2.75 (R4)` *(1h native)* | R1 brake derived 55% of 6-champ `ΔSR` from Oct 10; R2 kurtosis exploded to `pK4h=82.0`; R3 added `mkt_z1 > 4.54` + `AdvSq` + `id168h` to fix R2 kurtosis; R4 tuned dust-floor + vol-pow + Schmitt hysteresis (`ΔY24=+0.10 / ΔY25=+0.40 / ΔY26=+0.09`). |

### 4.2 Early-OOS (`24Jan–25Jun`) vs Late-OOS (`25Jul–26Aug`), Calendar Years & 6 Subperiods (`1x`, 4h UTC Clock)

| Model | Early 18m | Late 14m | **Early→Late Drop** | `2024 / 2025 / 2026` | `24H1 / 24H2 / 25H1 / 25H2 / 26H1 / 26JulAug` | Beats `Hier2L` |
|---|---:|---:|---:|---|---|---:|
| `V16_PreReg_40F` | +2.11 | +1.86 | `-0.25` | `+2.33 / +1.29 / +2.56` | `+2.26 / +2.42 / +1.62 / +1.03 / +3.70 / -1.45` | 0/6 |
| `Hier2L_Unscaled` | +2.18 | +2.14 | **`-0.04`** *(most stable!)* | `+2.41 / +1.36 / +2.98` | `+2.89 / +1.86 / +1.67 / +1.07 / +3.84 / +0.02` | 0/6 |
| `V16_Fam1` | +2.66 | +2.06 | `-0.59` | `+2.85 / +1.79 / +2.47` | `+3.26 / +2.38 / +2.23 / +1.48 / +3.78 / -1.45` | 2/6 |
| `Hier2L_Bal_8p5` | +2.90 | +2.21 | `-0.69` | `+3.22 / +1.69 / +3.00` | `+3.49 / +2.92 / +2.22 / +1.16 / +3.84 / +0.47` | base |
| `Opt09_PlateauAvg6` | +2.87 | +2.46 | `-0.41` | `+3.00 / +1.99 / +3.28` | `+3.06 / +2.95 / +2.60 / +1.38 / +4.09 / +0.90` | 5/6 |
| `Opt02_ModeAv23_Bal` | +2.87 | +2.42 | `-0.45` | `+3.14 / +1.85 / +3.16` | `+3.33 / +2.94 / +2.29 / +1.41 / +3.95 / +0.71` | 5/6 |
| **`Opt07_R3_RP50_Bal`** | +3.48 | +2.45 | **`-1.03` (SEVERE DECAY!)** | `+3.61 / +2.36 / +3.13` | `+3.55 / +3.74 / +3.20 / +1.56 / +3.86 / +0.91` | 6/6 |
| **`Opt07_R4_TripleCrown`** | +3.36 | +2.59 | **`-0.77`** | `+3.38 / +2.55 / +3.15` | `+3.16 / +3.75 / +3.33 / +1.82 / +4.20 / +0.05` | **4/6** *(loses 24H1 `-0.34`, JA `-0.42`)* |
| **`Opt08_R7_All40F_4h`** | +3.60 | +2.70 | **`-0.91`** | `+3.68 / +2.63 / +3.32` | `+3.67 / +3.75 / +3.44 / +1.89 / +3.78 / +1.87` | 5/6 *(loses 26H1 `-0.06`)* |
| **`Opt08_R7_All40F_1h`** | +3.68 | +2.79 | **`-0.90`** | `+3.77 / +2.79 / +3.27` | `+3.76 / +3.85 / +3.50 / +2.13 / +3.71 / +1.92` | 5/6 *(loses 26H1 `-0.13`)* |
| `Opt08_R7_OrthoMeta_1h` | +3.25 | +2.80 | `-0.45` | `+3.39 / +2.48 / +3.35` | `+3.69 / +3.07 / +2.94 / +2.05 / +3.94 / +1.64` | 6/6 |
| `ModeB_V2_CausalInvCorrDD` | +1.80 | +1.27 | `-0.53` | `+1.25 / +2.27 / +0.94` | `+1.75 / +0.72 / +2.96 / +1.68 / +2.29 / -2.98` | 2/6 |
| `Opt03_V17_R4_13Law_u16` | +1.75 | +1.97 | `+0.22` | `+2.01 / +0.98 / +2.88` | `+2.48 / +1.50 / +1.17 / +0.83 / +2.15 / +4.84` | 1/6 *(JA spike `+4.84`!)* |

**Key Takeaway**: While base `Hier2L_Unscaled` (`-0.04`) and `V16_PreReg_40F` (`-0.25`) are remarkably stable from Early to Late OOS, **`Opt-07` and `Opt-08` suffer massive `-0.88` to `-1.03` Early-to-Late OOS degradation** and **underperform `Hier2L_Bal` in `26H1` (`-0.06..-0.13`)**, with gains concentrated heavily in `24H2`/`25H1` and `26JulAug`.

---

## 5. 2x2 Controlled Decomposition & 1h-vs-4h Variance-Ratio Inflation Audit (Mandatory Checklist #3)

All 2x2 matrices below are evaluated on **EXACT identical `2024-01-01..2026-09-01` timestamps and `0x / 1x / 2x / 3x` cost basis**. Interaction Term: $I = (\text{Combined} - \text{Base}) - (\text{ExecOnly} - \text{Base}) - (\text{RiskOnly} - \text{Base})$.

### 5.1 Matrix A & B — 4h `PreReg_40F` and `Hier2L_Unscaled`: `Exec-Only (Opt-08 FirmBlend)` × `Risk-Only (Opt-07 RP50+CvxGARCH)`

| Matrix / Cell | `0x` SR | `1x` SR | `2x` SR | `3x` SR | MDD% | TO/yr | exK4h |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: `PreReg_40F` Base** | +2.148 | +2.002 | +1.855 | +1.708 | -1.81% | 11.8x | 33.9 |
| A: `Exec-Only` (`Opt-08 FirmBlend`) | +2.081 (`Δ=-0.067`) | +1.973 (`Δ=-0.029`) | +1.865 (`Δ=+0.010`) | +1.758 (`Δ=+0.049`) | -1.68% | **7.6x** | 27.1 |
| A: `Risk-Only` (`Opt-07 RP50+CvxGARCH`) | +2.431 (`Δ=+0.283`) | +2.168 (`Δ=+0.167`) | +1.905 (`Δ=+0.050`) | +1.641 (`Δ=-0.067`) | -2.71% | **23.3x** | **11.2** |
| A: `Combined (Risk + Exec)` | +2.385 (`Δ=+0.237`) | +2.181 (`Δ=+0.179`) | +1.976 (`Δ=+0.121`) | +1.770 (`Δ=+0.062`) | -2.37% | 16.5x | 13.2 |
| **A: Interaction Term `I`** | **`+0.0215`** | **`+0.0409`** | **`+0.0603`** | **`+0.0796`** | — | — | — |
| **B: `Hier2L_Unscaled` Base** | +2.276 | +2.164 | +2.051 | +1.939 | -1.63% | 8.3x | 31.5 |
| B: `Exec-Only` (`Opt-08 FirmBlend`) | +2.219 (`Δ=-0.057`) | +2.126 (`Δ=-0.038`) | +2.032 (`Δ=-0.020`) | +1.938 (`Δ=-0.001`) | -1.61% | **6.4x** | 30.8 |
| B: `Risk-Only` (`Opt-07 RP50+CvxGARCH`) | +2.964 (`Δ=+0.688`) | +2.721 (`Δ=+0.558`) | +2.478 (`Δ=+0.427`) | +2.234 (`Δ=+0.295`) | -2.35% | **21.1x** | **15.8** |
| B: `Combined (Risk + Exec)` | +2.952 (`Δ=+0.676`) | +2.764 (`Δ=+0.601`) | +2.576 (`Δ=+0.525`) | +2.388 (`Δ=+0.449`) | -2.39% | 14.9x | 24.0 |
| **B: Interaction Term `I`** | **`+0.0443`** | **`+0.0813`** | **`+0.1181`** | **`+0.1551`** | — | — | — |

**Economic Explanation of Matrix A & B**:
- **`Exec-Only` (`Opt-08 FirmBlend`) ALWAYS HURTS Zero-Cost (`0x`) Gross Sharpe (`-0.067` and `-0.057`)** and hurts `1x` SR on already-low-TO bases (`-0.029`, `-0.038`)! It is purely a turnover damper, NOT an alpha generator.
- **`Risk-Only` (`Opt-07`) DOUBLES turnover (`11.8x → 23.3x`, `8.3x → 21.1x`)**, which actually **hurts `PreReg_40F` at `3x` (`-0.067`)**.
- **Positive Cost-Interaction `I` (`+0.041..+0.155`, rising linearly with cost multiplier `0x → 3x`)**: The ONLY genuine synergy is `Opt-08` pruning the excessive scaling churn created by `Opt-07` (`23.3x → 16.5x`, `21.1x → 14.9x`).

### 5.2 Matrix C & D — 1h Decomposition & **Exposing the `+0.073 .. +0.110 SR` Lo-MacKinlay `VR(4h / 4*1h)` Frequency Inflation!**

| Matrix / Cell | **True 4h-Clock `0x / 1x / 2x / 3x`** | Naive 1h `sqrt(8760)` `0x / 1x / 2x` | `VR(4h/4·1h)` | `ac1(1h)` | **1h VR Inflation (`1x`)** | MDD% (4h) | TO/yr |
|---|---|---|---|---:|---:|---:|---:|
| **C1: `Hier2L_Bal` Base (`step_held_1h`)** | `+2.791 / +2.611 / +2.431 / +2.251` | `+2.808 / +2.627 / +2.445` | `1.0122` | `+0.0312` | `+0.0154` | -2.75% | 23.6x |
| C1: `Exec-Only` (`Firm-NTB` only, 0 brake) | `+2.734 / +2.575 / +2.417 / +2.259` | `+2.734 / +2.576 / +2.417` | `1.0002` | `+0.0304` | `+0.0002` | -2.72% | 20.2x |
| C1: `Risk-Only` (`Opt-02` 1h Brake, 0 NTB) | `+2.926 / +2.700 / +2.473 / +2.245` | `+3.013 / +2.777 / +2.542` | **`1.0593`** | `+0.0310` | **`+0.0773`** | -2.44% | 28.6x |
| C1: `Combined` (`Opt-02 v2.3` full) | `+2.874 / +2.678 / +2.480 / +2.282` | `+2.955 / +2.750 / +2.545` | **`1.0563`** | `+0.0319` | **`+0.0728`** | -2.50% | 24.5x |
| **C1: 4h-Clock Decomp (`1x` / `2x`)** | **`dExec=-0.036, dRisk=+0.089, dComb=+0.066, I=+0.013`** (`2x: dComb=+0.049, I=+0.021`) | *(Naive 1h claims `dComb=+0.124` — **46% is VR inflation!**)* | — | — | — | — | — |
| C2: `Exec-Only` (`AdapTWAP` alone on `Hier2L_Bal`) | `+2.775 / +2.591 / +2.407 / +2.223` (`Δ1x=-0.020`) | `+2.788 / +2.603 / +2.418` | `1.0100` | `+0.0301` | `+0.0125` | -2.73% | 24.2x |
| **D: Headline `+3.40` Base (`Opt07_R3_RP50_Bal`)** | `+3.261 / +3.029 / +2.796 / +2.563` | `+3.321 / +3.083 / +2.846` | `1.0371` | `+0.0329` | `+0.0549` | -2.34% | 21.3x |
| D: `Exec-Only` (`Opt08_R7_Uniform4h` on 1h) | `+3.385 / +3.205 / +3.025 / +2.844` (**`Δ0x=+0.124`!**) | `+3.437 / +3.254 / +3.070` | `1.0312` | `+0.0322` | `+0.0490` | -1.98% | 15.0x |
| D: `Risk-Only` (`Opt-02 v2.2` Brake only) | `+3.404 / +3.135 / +2.866 / +2.596` (`Δ1x=+0.107`) | `+3.516 / +3.236 / +2.956` | **`1.0663`** | `+0.0336` | **`+0.1009`** | -1.99% | 24.2x |
| D: `Combined` (`Opt08_R7_All40F_1h`, claimed `+3.40`) | **`+3.505 / +3.293 / +3.080 / +2.865`** | **`+3.626 / +3.403 / +3.180`** | **`1.0689`** | **`+0.0343`** | **`+0.1103`!!** | -1.69% | 17.8x |
| **D: 4h-Clock Decomp (`0x / 1x / 2x / 3x`)** | **`dExec=+0.124/+0.176/+0.229/+0.281`**, **`dRisk=+0.143/+0.107/+0.070/+0.033`**, **`I = -0.023 / -0.019 / -0.015 / -0.011`** *(NEGATIVE interaction!)* | *(Naive 1h adds `+0.110` pure VR artifact!)* | — | — | — | — | — |

**Two Huge Catches in Matrix C & D**:
1. **1h Variance-Ratio Inflation Confirmed**: Applying the 1h intraday brake boosts `VR(4h / 4*1h)` from `1.012` → `1.056..1.069` (`ac1 = +0.032..+0.034`), creating **`+0.073 SR` phantom inflation on `Opt-02 v2.3`** (nearly half of its claimed `+0.124` gain!) and **`+0.110 SR` phantom inflation on `Opt08_R7_All40F_1h`** (`+3.403` native 1h is really **`+3.293`** on the 4h clock!).
2. **`Opt-08`'s Anomalous `+0.124` Zero-Cost (`0x`) Gain on `Opt07_R3`**: Whereas `Opt-08 FirmBlend` had `Δ0x = -0.067` on `PreReg_40F`, `-0.057` on `Hier2L_Unscaled`, `-0.037` on `u16` zero-RL, and `-0.108` on `u44` zero-RL, on `Opt07_R3` it magically jumped `0x` by `+0.124` (concentrated in `26JulAug: +0.91 → +1.87`, a `+0.96` squeeze-window inertia spike) — classic signature of lucky sample-specific interaction on the reused `u16` slice!

---

## 6. Part 3 — Shock-Date & Single-Event Overfitting Forensics (`1x`, 4h UTC Clock)

| Strategy | Full `1x` | `ex-Top3b` | `ex-Top5b` | `ex-Top10b` | `ex-Top20b` | `ex-Top10d` (`1d Full`) | `ex-Oct10` | `ex-3Crashes` | `ex-All4Shocks` | Top10b PnL Share | `ΔHier2L` (`Full / ex10b / ex3Cr / ex4`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `V16_PreReg_40F` | +2.00 | +1.76 | +1.65 | +1.41 | +1.02 | `+1.25` (`+1.98`) | +1.96 | +1.76 | +1.96 | 35.5% | `-0.61 / -0.68 / -0.61 / -0.55` |
| `V16_Fam1` | +2.34 | +2.12 | +2.02 | +1.82 | +1.44 | `+1.72` (`+2.36`) | +2.34 | +2.17 | +2.48 | 29.0% | `-0.27 / -0.27 / -0.21 / -0.02` |
| `Hier2L_Bal_8p5` | +2.61 | +2.41 | +2.30 | +2.08 | +1.75 | `+1.93` (`+2.57`) | +2.57 | +2.38 | +2.51 | 26.6% | `0.00 / 0.00 / 0.00 / 0.00` |
| `Opt09_PlateauAvg6` | +2.70 | +2.49 | +2.38 | +2.18 | +1.85 | `+2.02` (`+2.65`) | +2.65 | +2.47 | +2.58 | 25.8% | `+0.08 / +0.09 / +0.09 / +0.07` |
| **`Opt02_ModeAv23_Bal`** | +2.68 | +2.49 | +2.38 | +2.18 | +1.84 | `+1.95` (`+2.59`) | +2.63 | +2.43 | +2.54 | 23.8% | **`+0.07 / +0.10 / +0.05 / +0.04`** *(collapses ex-crashes!)* |
| `Opt07_R3_RP50_Bal` | +3.03 | +2.85 | +2.75 | +2.55 | +2.21 | `+2.38` (`+2.95`) | +3.03 | +2.86 | +2.99 | 21.5% | `+0.42 / +0.46 / +0.48 / +0.49` |
| `Opt07_R4_TripleCrown` | +3.03 | +2.87 | +2.78 | +2.59 | +2.25 | `+2.40` (`+2.95`) | +3.04 | +2.87 | +3.07 | 18.6% | `+0.41 / +0.50 / +0.50 / +0.57` |
| `Opt08_R7_All40F_4h` | +3.20 | +3.03 | +2.93 | +2.73 | +2.39 | `+2.51` (`+3.08`) | +3.20 | +3.04 | +3.12 | 20.8% | `+0.59 / +0.64 / +0.66 / +0.61` |
| `Opt08_R7_All40F_1h` | +3.29 | +3.13 | +3.03 | +2.83 | +2.48 | `+2.58` (`+3.14`) | +3.29 | +3.12 | +3.21 | 19.4% | `+0.68 / +0.74 / +0.75 / +0.70` |
| **`ModeB_V2_CausalInvCorrDD`** | +1.56 | +1.33 | +1.21 | **+1.01** | **+0.65** | **`+0.93`** (`+1.57`) | +1.49 | +1.36 | +1.67 | **39.3%** | `-1.05 / -1.08 / -1.02 / -0.84` |
| **`Opt03_V17_R4_13Law_u16`** | +1.85 | +1.62 | +1.54 | +1.36 | +1.07 | `+1.27` (`+1.90`) | +1.82 | +1.69 | **`+1.45`** | 30.7% | **`-0.76 / -0.73 / -0.69 / -1.06`** *(loses `-0.40` ex-shocks!)* |

**Honest Forensic Nuance**:
- **`Opt-02 v2.3` IS shock-concentrated**: On the true 4h clock, removing the 3 named crash windows cuts its lift over `Hier2L_Bal` from `+0.07` to **`+0.05`** (`+0.04` ex-all-4, and **`+0.02` on `ex-Top10d`**).
- **`Mode B v2` & `Opt-03` ARE heavily event-concentrated**: `Mode B v2` gets `39.3%` of PnL from Top-10 4h bars (`ex-Top20b = +0.65`, `ex-Top10d = +0.93`); `Opt-03` drops `-0.40 SR` (`+1.85 → +1.45`) when removing `26JulAug` + crash episodes.
- **`Opt-07`/`Opt-08`'s `u16` lead over `Hier2L_Bal` (`+0.42..+0.70`) DOES NOT come solely from 3 crash bars** — it persists after removing top-10/20 bars and all 4 named shock windows (`+0.48..+0.70`). Rather, it comes from **`u16`-specific 40F-reweighting + Moreira-Muir drift amplification + adaptive parameter hill-climbing** — which we now expose cleanly on disjoint `u44`!

---

## 7. Part 4 — Independent Untouched-Universe (`u44 = u60 \ u16`) Cold Overlay Replay (THE ACID TEST)

We extracted the `44` Binance perpetuals in `u60_binance_4h_bundle.npz` strictly disjoint from `u16` (`YFIUSDT, SUSHIUSDT, GRTUSDT, EOSUSDT, UNIUSDT, ...`), built **4 zero-RL strictly causal base strategies** identically on BOTH `u16` and `u44`, and applied **`Opt-07` (`RP50`, `R4 CvxGARCH`, `R3 GARCH`)** and **`Opt-08` (`LOCKED_UNIFORM_R3_CFG` with & without `$25M` ADV cap)** **COLD with ZERO retuning**.

### 7.1 Bombshell #1: `Opt-03 V17_R4_13Law` Collapses `-61%` on Disjoint `u44`!

| Universe | Train `1x / 2x` (`2021–2023`) | OOS `1x / 2x` (`2024–2026`) | OOS MDD | OOS Calmar | Positive Coins | Verdict |
|---|---|---|---:|---:|---:|---|
| `u16` (tuned/inspected) | `+1.39 / +1.27` | **`+1.85 / +1.71`** | `-6.45%` | `3.89` | `12/16` (75%) | Looks strong on `u16` |
| **`u44_disjoint` (44 non-`u16` coins)** | `+1.84 / +1.68` | **`+0.72 / +0.57`** | **`-19.18%`** | **`0.46`** | **`23/44` (52%)** | **CATASTROPHIC `-1.12 SR` OOS COLLAPSE!** |
| `u60` (headline claimed `+2.07`) | `+2.71 / +2.54` | `+2.07 / +1.91` | `-14.83%` | `2.13` | `40/60` (67%) | `u16` + cross-cap spread masked `u44` collapse! |

*(By contrast, zero-parameter `Lin_Equal4Laws_Env` transfers cleanly: `u16 = +1.80 (Cal 2.87)` → **`u44 = +1.62 (Cal 2.93)`**!)*

### 7.2 Bombshell #2: `Opt-07` & `Opt-08` Cold Overlay Replay — Aggregate Mean Deltas Across All 4 Zero-RL Signals (`u16` vs Disjoint `u44`)

| Cold Overlay (Zero Retuning) | **`u16` Mean `Δ0x / Δ1x / Δ2x`** (`Wins`) | `u16` `ΔMDD / ΔexK4h` | **`u44` Mean `Δ0x / Δ1x / Δ2x`** (`Wins`) | `u44` `ΔMDD / ΔexK4h` | Acid-Test Verdict |
|---|---|---|---|---|---|
| `1_Opt07_RP50_Only` | `+0.116 / +0.102 / +0.088` (`4/4`) | `+0.69% / -5.0` | **`+0.049 / +0.048 / +0.046` (`2/4`)** | `+1.81% / +2.3` | Helps `Lin4Laws` (`+0.12/+0.31`), **hurts BOTH Opt-03 (`-0.21/-0.03`)**, raises kurtosis on `u44` |
| `2_Opt07_CvxGARCH_Only` (R4) | `+0.092 / -0.033 / -0.158` (`1/4`) | `+4.65% / -15.1` | `+0.127 / +0.050 / -0.027` (`2/4`) | **`+9.38% / -0.4`** | **HUGE real MDD cut (`-9.4%`)**, but **`2x` SR NEGATIVE** on both `u16` & `u44`! |
| `3_Opt07_RP50 + R4 CvxGARCH` | `+0.223 / +0.076 / -0.070` (`3/4`) | `+4.56% / -14.1` | `+0.174 / +0.079 / -0.017` (`3/4`) | **`+9.30% / +1.4`** | Real MDD cut, modest `+0.08` `1x` SR (**`-0.02` at `2x`!**) — nowhere near `+1.03`! |
| **`4_Opt07_RP50 + R3 GARCH (k=0)`** | `+0.234 / +0.102 / -0.030` (`3/4`) | `+4.47% / -14.8` | **`+0.234 / +0.155 / +0.075` (`3/4`)** | **`+9.54% / +0.6`** | **BEATS R4 `CvxGARCH` on BOTH `u16` & `u44`!** Proves R4's convex exponent is `u16`-overfit! |
| `5_Opt08_FirmBlend (Locked R3, $25M)` | `-0.037 / +0.014 / +0.065` (`2/4`) | `+0.64% / +9.8` | **`-0.108 / -0.045 / +0.017` (`2/4`)** | `+0.36% / +1.1` | **HURTS `0x` & `1x` on `u44`** (`-0.29` on `Lin_Env` due to `$25M` midcap cap!); raises kurtosis `+9.8` on `u16` |
| `6_Opt08_FirmBlend (No ADV Cap)` | `-0.043 / +0.007 / +0.058` (`3/4`) | `+0.62% / +9.6` | **`-0.064 / -0.009 / +0.046` (`2/4`)** | `+0.69% / +1.2` | **HURTS `0x` & `1x` standalone**; genuinely helps ONLY at `2x+` costs (`+0.046..+0.058`)! |
| `8_Stacked Opt07 + Opt08 (No ADV)` | `+0.096 / +0.033 / -0.030` (`3/4`) | `+5.28% / -8.7` | **`+0.195 / +0.158 / +0.120` (`4/4`)** | **`+9.93% / +2.0`** | **Real cost-synergy** when `Opt-08` tames `Opt-07`'s churn: `+0.16` `1x` / `+0.12` `2x`, `-9.9%` MDD on `u44`! |

**Verdict from `u44`**: `Opt-07` (`RP50 + R3 GARCH`) + `Opt-08` (`FirmBlend` without `$25M` midcap cap) DOES contain **genuine universal risk-management & cost-interaction physics** (`MDD` cut in half `-9.9%`, realistic `1x/2x` Sharpe boost **`+0.08..+0.16`**). However, **`R4 CvxGARCH` is strictly dominated by simpler `R3` linear GARCH out-of-universe**, `Opt-08` standalone is negative at `0x/1x` on `u44`, and **the `+0.80..+1.40` Sharpe leap on `u16` is 5x–10x larger than true cold out-of-universe physics!**

---

## 8. Part 5 — Synthetic Placebo Torture Test & Static-Coin-Bias Discovery

### 8.1 Null-Distribution Results (`80` Null Strategies + Exact Sign-Flip Sanity)

| Null Family (`N_reps=20`, `u16 4h`) | Raw `0x` Mean ± SD (`1x`) | `Opt-07` `0x` (`Δ0x`) / `1x` (`max`, `>0.5`) | `Opt-08` `0x` / `1x` (`Δ1x`, `>0.5`) | Stacked `1x` (`max`) | ExK4h Raw→Opt07 |
|---|---|---|---|---|---|
| **`BlockSign42_Null`** (7d Rademacher sign flips) | `+0.237 ± 0.605` (`-0.030`) | `+0.224` (**`-0.013`**) / `-0.195` (`+0.95`, `15%`) | `+0.268` / `+0.028` (`+0.058`, `25%`) | `-0.124` (`+1.09`) | `31.6 → 14.0` |
| **`Pure AR(1) Zero-Mean Null`** (`phi=0.90`, 0 static bias) | `-0.225 ± 0.622` (`-3.250`) | `-0.184` (**`+0.041`**) / `-2.593` | `-0.243` / `-2.525` | — | — |
| **`CoinPerm_Null`** (random coin permutation) | `+0.324 ± 0.651` (`+0.204`) | `+0.358` (`+0.034`) / `+0.093` (`+1.45`, `30%`) | `+0.305` / `+0.205` (`+0.001`, `35%`) | `+0.145` (`+1.45`) | `12.3 → 12.4` |
| **`CircularTimeShift_Null`** (random time shift, **preserves static coin mean!**) | **`+0.426 ± 0.791`** (`+0.321`) | **`+0.714` (`+0.288`!!)** / `+0.484` (**`+1.47`, `50%`**) | `+0.458` / `+0.370` (`+0.049`, `35%`) | **`+0.535` (`+1.79`!!)** | `28.7 → 11.4` |

- **Exact Anti-Alpha Sign-Flip Sanity (`-Hier2L_Unscaled`)**: Raw `0x` flips `+2.276 → -2.276`; `Opt-07` `0x` flips `+2.9643 → -2.9642` (`odd_err = 2.44e-5`); `Opt-08` `0x` flips `+2.2194 → -2.2194` (`odd_err = 0.00e+00`). **Zero directional lookahead or sign-cheat exists in the overlay code!**
- **MANDATORY SMALL-SAMPLE PLACEBO LIMITATION (`B = 20` Draws per Family — Cloud Rule V2)**:
  - Each of the 4 synthetic null families above ran **`B = 20` Monte Carlo draws** (80 total null draws). With `B = 20`, **NEVER interpret `0/20` exceedances as `p = 0.000` or "probability zero"!**
  - **Exact Finite-Sample Empirical p-Value (`Phipson–Smyth`: `p_emp = (k + 1) / (B + 1)`)**:
    - Any `k = 0 / 20` exceedance event (e.g., `SR_1x >= +2.00` beating `V16_PreReg_40F` across all 4 null families, or `opt08_delta_0x / 1x > +0.50` at `0/20`) has an exact finite-sample empirical p-value floor of **`p_emp = (0 + 1) / (20 + 1) = 1 / 21 = 0.0476` (NOT `0.000`!)**.
    - Observed `SR_1x > +0.50` exact finite-sample empirical p-values (`(k + 1) / 21`):
      - `BlockSign42_Null`: `Opt-07` `k = 3/20` → **`p_emp = 4/21 = 0.1905`**; `Opt-08` `k = 5/20` → **`6/21 = 0.2857`**; `Stacked` `k = 4/20` → **`5/21 = 0.2381`** (`Opt-07 Δ0x > +0.50`: `k = 2/20` → `3/21 = 0.1429`).
      - `CoinPerm_Null`: `Opt-07` `k = 6/20` → **`p_emp = 7/21 = 0.3333`**; `Opt-08` `k = 7/20` → **`8/21 = 0.3810`**; `Stacked` `k = 6/20` → **`7/21 = 0.3333`**.
      - `CircularTimeShift_Null`: `Opt-07` `k = 10/20` → **`p_emp = 11/21 = 0.5238`**; `Opt-08` `k = 7/20` → **`8/21 = 0.3810`**; `Stacked` `k = 9/20` → **`10/21 = 0.4762`** (`Opt-07 Δ0x > +0.50`: `k = 6/20` → `7/21 = 0.3333`).
  - **Exact 95% Clopper-Pearson Upper Confidence Bound for `0/20`**:
    - One-sided 95% upper bound: $1 - 0.05^{1/20} = \mathbf{13.91\%}$ (**`95% CI: [0.00%, 13.91%]`**; two-sided 95% Clopper-Pearson upper bound: $1 - 0.025^{1/20} = 16.84\%$). Thus `0/20` only rules out tail exceedance rates above `~13.9%`, NOT `1%` or `5%` false-positive rates!
    - For non-zero `B = 20` proportions (`15%–50%`), exact 95% Clopper-Pearson intervals span `±15%` to `±23%` (e.g., `10/20 = 50%` has two-sided 95% CI `[27.2%, 72.8%]`).
  - **Compute Policy (Cloud Rule V2)**: Higher-precision placebo stress batches (**`B >= 500`**, reducing the `0/B` floor to `p_emp <= 1/501 = 0.0020` and one-sided 95% Clopper-Pearson upper bound to **`0.60%`**) **MUST be queued for Colab CPU** rather than re-run locally on Mac.
- **SMOKING GUN — Static Coin-Bias Amplification**: Why did `CircularTimeShift_Null` jump `+0.426 → +0.714 (+0.288 0x SR)` under `Opt-07` and hit `max 1x SR = +1.79` (`10/20` exceeding `+0.50`, `p_emp = 0.5238`)? Because `Hier2L_Unscaled` has a strong persistent coin-level static bias over `2024–2026` (long `TRX +0.0190, ATOM +0.0122, BCH +0.0113, XLM +0.0102, BTC +0.0099`; short `ETC -0.0118, LTC -0.0110, DOGE -0.0109, LINK -0.0103, ADA -0.0075`). **A ZERO-TIMING CONSTANT STATIC PORTFOLIO (`w_static = mean_t(w_Hier2L)`) earns `Raw 0x/1x = +0.905 / +0.904`, and `Opt-07` mechanically amplifies that zero-timing constant portfolio to `0x/1x = +1.184 / +1.130 (+0.279 0x / +0.226 1x)`!** This proves Moreira-Muir volatility-scaling multiplies ANY persistent positive drift (including static cross-sectional crypto bear-market survivorship/carry bias!), NOT just high-frequency RL timing skill.

### 8.2 Deep Forensic Audit of `Mode B v2` (`+1.54`)

| Model (`hourly_1h_v2`) | `0x / 1x / 2x / 3x` (1h) | MDD / Calmar | `PosC` / `exTRX` / `exTop1` (Top1 Share) | 6 Subperiods (`24H1..26JulAug`) | Funding % Gross | `ex-Top10d` (Top10d Sh) | `corr(Hier / Fam1)` | `t_HAC6` / `DSR_NullC(2k)` |
|---|---|---|---|---|---:|---|---|---|
| `H1V2_Fam1_Macro24h` | `+1.47/+1.33/+1.19/+1.05` | `-2.3% / 1.75` | `11/16` / `+1.15` / `+0.91` (`ETH: 34%`) | `+2.39,+1.72,+2.06,+1.10,+1.41,-2.69` | 16% | `+0.70` (`54%`) | `+0.61 / +0.70` | `2.22 / 0.668` |
| `H1V2_Fam2_MacroAnchor` | `+0.96/+0.87/+0.78/+0.69` | `-3.7% / 0.71` | `11/16` / `+0.75` / `+0.51` (`ETH: 44%`) | `+2.02,+0.08,+1.89,+0.74,+1.90,-4.79` | 28% | `+0.14` (`85%`) | `+0.52 / +0.65` | `1.44 / 0.367` |
| `H1V2_Fam3_PureBasis` | `+1.21/+1.04/+0.87/+0.70` | `-2.4% / 0.97` | `9/16` / `+0.65` / `+0.52` (`DOT: 53%`) | `+0.42,+0.45,+3.41,+0.29,+2.24,-1.72` | 24% | `+0.44` (`63%`) | `+0.44 / +0.40` | `1.80 / 0.507` |
| `H1V2_Fam4_PurePrice` | `+0.95/+0.76/+0.58/+0.39` | `-3.8% / 0.46` | `11/16` / `+0.78` / `+0.25` (`ETH: 66%`) | `+0.88,-1.23,+0.69,+2.78,+0.40,+1.01` | -2% | `+0.08` (`90%`) | `+0.38 / +0.44` | `1.23 / 0.289` |
| `ModeB_V2_Raw` | `+1.55/+1.39/+1.23/+1.07` | `-1.6% / 1.76` | `11/16` / `+1.16` / `+0.82` (`ETH: 42%`) | `+1.89,+0.53,+2.41,+1.52,+2.19,-3.50` | 17% | `+0.77` (`51%`) | `+0.67 / +0.76` | `2.37 / 0.723` |
| **`ModeB_V2_CausalInvCorrDD`** | **`+1.74/+1.54/+1.34/+1.13`** | `-1.6% / 1.72` | `12/16` / **`+1.23` / `+0.98` (`ETH: 36%`)** | `+1.75,+0.72,+2.92,+1.61,+2.26,` **`-3.04`** | 15% | **`+0.93` (`45%`)** | **`+0.67 / +0.74`** | **`2.60 / 0.792`** |
| `MTF_4hModeA_1hModeBV2_Eq50` | `+2.60/+2.36/+2.13/+1.89` | `-2.1% / 3.74` | `13/16` / `+1.95` / `+1.73` (`ETH: 26%`) | `+3.13,+2.18,+2.79,+1.30,+3.75,-1.07` | 12% | `+1.73` (`34%`) | `+0.91 / +0.85` | `3.94 / 0.985` |

**Mode B v2 fails 5 independent scientific bars simultaneously**: fails HLZ `t >= 3.0` (`2.60`), fails Gate 6 (`26JulAug = -3.04`), fails breadth (`ETH = 36%`, `ex-Top1 = +0.98`, `ex-TRX = +1.23 < 1.50`), extreme day concentration (`Top-10 days = 45%`), and **destroys Sharpe when combined with 4h (`+2.63 → +2.36 / +2.05`)** because it is a noisier `0.74`-correlated clone of 4h V16!

---

## 9. Signal-Available Time vs Trade-Execution Time & 0ms Funding-Race Audit (Mandatory Checklist #4)

| Pipeline / Module | `t_signal_ready` (Wall-Clock UTC) | `t_order_exec` (Assumed) | `t_return_accrued` | Timing Verdict |
|---|---|---|---|---|
| **4h Canonical (`core_env.py`)** | Bar `t0` closes at **`t0 + 4h`** (`X_odd[t0]`, `ret1[t0]`) | `t0 + 4h` (`w[t0]`) | `[t0+4h, t0+8h)` (`ret1[t0+4h]`) | **CLEAN on price (`0.00e+00`)**; *0ms funding race on `funding[t0+4h]`* |
| **4h→1h Upsampler (`mode_a_hybrid.py`)** | 4h bar `t0` closes at **`t0 + 4h`** | Placed on 1h bar `t0 + 3h` (closes `t0 + 4h`) | 1h bars `t0+4h .. t0+7h` | **EXACT match (`0.00e+00`)** |
| **`Opt-07` Meta-Allocator & GARCH/RP** | Meta uses `u = t - lag` (`lag >= 2`, `< t - 1`); GARCH/RP use `<= t` closed | `t_close` (`w[t]`) | `t + 1` | **CLEAN (`0.00e+00` prefix causality)** |
| **`Opt-08` Pre-Funding Deferral (`execution_opt.py`)** | Snapshots `c_fund_last` at **`hrs % 8 == 6`** (closes `07/15/23 UTC`, **1h early!**) | Defers entries across `hrs % 8 in (6, 7)` until `00/08/16 UTC` | Post-settlement | **CLEAN — properly avoids 0ms race** |
| **`Opt-02 v2.3` 1h Brake (`mode_a_v2.py`)** | 1h bar `t` closes at `t + 1h` (`v6`, `|ret1|`, `rk_id168h`) | `t + 1h` (`w[t]`) | `[t+1h, t+2h)` (`ret1[t+1]`) | **CLEAN on price**; *`+1h` lag retains `98.1%` SR* |
| **`Opt-02 v2.4` Funding Band Skew (`mode_a_v2.py:554`)** | **`hr_t % 8 == 7`** (`07/15/23:00` bar closes at **`08/16/00:00:00.000 UTC`**!) | Modifies `w[07:00]` at `08:00:00 UTC` | Charged `funding[08:00]` (which ALREADY settled at `08:00:00.000 UTC`!) | **[P2 TIMING BUG / 0ms SETTLEMENT RACE!]** In live trading `funding[08:00]` hits `w[06:00]`, NOT `w[07:00]`! |

### Empirical Quantification of 0ms Funding-Race (`funding_lag_bars = 1` vs True Pre-Settlement `2`) & `+1 Bar` Latency

| Strategy | Clock | Sim `1x` SR (`w[t-1]` fund) | True Pre-Settle `1x` (`w[t-2]` fund) | **0ms Race Bias** | `+1 Bar` Lag 4h SR (`Retention%`) |
|---|---|---:|---:|---:|---|
| `V16_PreReg_40F` | 4h | `+2.0015` | `+2.0063` | `-0.0047` (negligible) | `+1.876` (`93.7%`) |
| `V16_Fam1` | 4h | `+2.3438` | `+2.3461` | `-0.0023` (negligible) | `+2.214` (`94.5%`) |
| `Hier2L_Bal_8p5` | 4h | `+2.6109` | `+2.6118` | `-0.0009` (negligible) | `+2.486` (`95.2%`) |
| `Opt07_R3_RP50_Bal` | 4h | `+3.0293` | `+3.0302` | `-0.0009` (negligible) | `+2.888` (`95.3%`) |
| `Opt07_R4_TripleCrown` | 4h | `+3.0252` | `+3.0250` | `+0.0002` (negligible) | `+3.011` (`99.5%`) |
| `Opt08_R7_All40F_4h` | 4h | `+3.2048` | `+3.2050` | `-0.0002` (negligible) | `+3.024` (`94.3%`) |
| `Opt08_R7_All40F_1h` | 1h | `+3.4031` | `+3.4043` | `-0.0012` (negligible) | `+3.211` (`97.5%`) |
| `Opt02_ModeAv23_Bal` | 1h | `+2.7504` | `+2.7493` | `+0.0011` (negligible) | `+2.626` (`98.1%`) |
| **`Opt02_ModeAv24_Bal` (`hr%8==7` skew)** | 1h | `+2.7604` (`+0.0100` vs v2.3) | `+2.7559` (`+0.0066` vs v2.3) | **`+0.0045` (`34%` of v2.4 gain & `42%` of funding lift vanishes!)** | Must shift to `hr%8==6`! |

---

## 10. Complete Failure & Degradation Registry (Mandatory Checklist #5)

| # | Failed / Brittle Item | Exact Quantitative Failure | Root Cause |
|---:|---|---|---|
| 1 | **`Mode B v1` (`H1_Fam1..3`)** | `1x SR = -0.46 .. -0.56`, `TO ≈ 75x/yr`, `Opt-01` R1 postproc plateau = `4%` (sharp peak) | Hourly turnover fee destruction & short-horizon noise |
| 2 | **`Mode B v2` (`CausalInvCorrDD`, `+1.54`)** | Fails HLZ `t>=3` (`t_HAC6=2.60`, `2x=2.25`), `26JulAug = -3.04` (Gate-6 fail), `ETH = 36%` (`ex-Top1 = +0.98`), `Top10d = 45%` (`ex-Top10d = +0.93`), degrades 4h when blended (`+2.63→+2.36`) | Over-relies on slow macro carry + single-coin/day spikes; high `0.74` corr with 4h |
| 3 | **`Opt-03` (`V17_R4_13Law` & `NonBas7`) on Disjoint `u44`** | `13Law`: Train `+1.84 → OOS +0.72` (`-1.12 SR` collapse, `MDD -19.2%`, `Cal 0.46`, `23/44` pos coins); `NonBas7`: `u44 = +0.62` (`MDD -21.3%`, `Cal 0.33`) | Headline `u60 = +2.07` masked `u44` decay via `u16` majors vs `u44` altcaps; `u16` relied heavily on `26JulAug (+4.84)` |
| 4 | **`Opt-07 R4` Custom `CvxGARCH` (`garch_convex_k=1.8`)** | Loses to simpler `R3` linear GARCH (`k=0`) on BOTH `u16` (`+0.076/-0.070` vs `+0.102/-0.030`) AND disjoint `u44` (`+0.079/-0.017` vs `+0.155/+0.075`); loses to `Hier2L_Bal` in `24H1 (-0.34)` & `26JulAug (-0.42)`; internal CSCV `PBO = 0.619` | Engineered by autopsying 12 specific `u16` shock bars (`Apr12, Aug05, Oct10`) |
| 5 | **`Opt-07 R3` `RP50` Sharp Peak & Late-OOS Decay** | Sharp peak at `vol_gamma=0.50` (`0.40=+2.84, 0.50=+3.03, 0.60=+2.83, 0.70=+2.62`); hurts both `Opt-03` signals on `u44` (`-0.21, -0.03`); Early→Late OOS drop `-1.03 SR` (`+3.48→+2.45`) | Adaptive hill-climbing on `u16` + Moreira-Muir drift amplification |
| 6 | **`Opt-08` `FirmBlend` Standalone & `Inst_v22` `+3.40` Headline** | Standalone hurts `0x` everywhere (`PreReg -0.067`, `Hier2L_U -0.057`, `u16 -0.037`, `u44 -0.108`) & hurts `1x` on `u44` (`-0.045`, `-0.29` on `Lin_Env` under `$25M` cap); raises `u16` kurtosis `+9.8`; `+3.40` contains **`+0.110` pure 1h VR inflation** + **`+0.124` anomalous `u16` `0x` jump** | Midcap `$25M` ADV cap + adaptive 4-layer stacking + `sqrt(8760)` VR artifact |
| 7 | **`Opt-02` `Mode A v2.3` & `v2.4`** | `46%` of `+0.124` lift on `Hier2L_Bal` is 1h VR inflation (`+0.073` vs `+0.015`); 4h `ex-shocks Δ = +0.04`; `v2.4` (`hr%8==7`) suffers 0ms funding race (`34%` of incremental lift vanishes at `funding_lag=2`) | 1h autocorrelation VR scaling + Oct-10 concentration + bar-close settlement race |
| 8 | **`Opt-10` Trial Undercount & CSCV Illusion** | Claimed `N=547` vs true `747` (Tier A) / `1,205` (Tier B) / `1,817` (Tier C); dumped 71 `0.856`-correlated adaptively tuned overlays into CSCV to drop PBO from `0.335` (`0.497` pure 40F) → `0.024` | Undercounted nested grids/sweeps; CSCV fails when strategies are adaptively engineered on the CSCV sample |
| 9 | **Static Coin-Bias / Time-Shift Placebo False Positives** | Constant zero-timing `mean(w_Hier2L)` earns `+0.904` raw → **`+1.130`** under `Opt-07`; `50%` of `CircularTimeShift_Null` exceed `+0.50` (`max = +1.79` stacked); `30%–35%` of `CoinPerm_Null` exceed `+0.50` (`max = +1.45`) | Short 2.67y window (`SE=0.61`) + Moreira-Muir vol-scaling amplifying persistent crypto bear-market coin drift |

---

## 11. Exact Reproducible Paths, Commands & Output Checksums (Mandatory Checklist #7)

- **Script**: `roles/rsi_20261115/rl_crypto_next/overfit_audit/prosecutor1_stat_placebo.py`
- **Command**:
```bash
cd /Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114
PYTHONPATH=. /Users/jiangzhiwei/.venvs/rl-crypto/bin/python3 -m roles.rsi_20261115.rl_crypto_next.overfit_audit.prosecutor1_stat_placebo
```
- **Outputs**:
  - JSON Ledger (v2 Colab Verified): `roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.json` (`SHA-256: 193aa1dff8a9388e074a6f8000e8365368d1d2db38777408857eaf7a0dacaa29`)
  - JSON Checksum: `roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.json.sha256`
  - Original v1 Baseline Preserved: `roles/rsi_20261115/rl_crypto_next/overfit_audit/v1_baseline_archive/` (`SHA-256: 33cdad502374b24e6063ab7416aa3ff74460fc1763609baca5d1f7ad7f527039`)
  - Markdown Report: `roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.md`
  - Markdown Checksum: `roles/rsi_20261115/rl_crypto_next/overfit_audit/PROSECUTOR_1_STAT_PLACEBO_REPORT.md.sha256`
- **Cloud Rule V2 Follow-Up Note**: Do NOT re-run `prosecutor1_stat_placebo.py` locally on Mac; any expanded `B >= 500` synthetic null placebo batch should be queued for Colab CPU.

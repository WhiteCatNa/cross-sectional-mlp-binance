# Opt-08 Round 2 Summary: Heavy-Side C0 + Vol-Adaptive Band + 10% Participation Cap, V16_Fam2/3/4 Slow Inertia, 1h Pre-Funding & Maker/Taker Frontier

- **Agent**: `Opt-08` (Execution Microstructure, Friction & Turnover Optimizer)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`
- **Data Protocol**: Frozen `<= 2026-09-01` 4h & 1h bundles + real Binance 4h `quote_vol` (`end_exclusive='2026-09-01'`). **Zero lockbox references (`GREP_CLEAN`).**
- **Artifacts**:
  - Updated module: `execution_opt.py` (added `net_proj_mode='heavy_side'`, `vol_band_power`, `part_cap_aum/frac`, `ex_ante_vol_norm_ann`, `build_prehs_ensembles`, `build_prezc_ensembles`, `apply_1h_prefund_entry_deferral`, `eval_1h_maker_taker_execution`, `export_candidate_npz`)
  - Runner: `run_round2.py`
  - Unit Tests: `test_execution_opt.py` (**16/16 pytest PASS in 9.85s**)
  - Full JSON Report: `ROUND_2_REPORT.json`
  - Exported Candidates (`.npz` + `.sha256` + `MANIFEST.json`): `candidates/` (**14 charter-verified `max_abs_net <= 0.05` matrices** for `Opt-10` & Supervisors)

---

## 1. Part 1 — Opt-09 Guided High-Churn Single-Family Audit (`V16_Fam1..4` & `V15_Fam1`)

All 5 single families verified `causal=0.00e+00`, `odd=0.00e+00`, `perm<1e-5`, `max_abs_net <= 0.05`:

| Family | Overlay | TO/yr (Cut%) | SR 0x | SR 1x | SR 2x (d2x, boot p) | SR 3x | BE | MDD | JA26 SR | Kurt | MaxNet |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `V16_Fam1` | `HS_FirmBlend_t035_g075_P10` | 24.2→**11.7** (-51.8%) | 2.587→2.522 | 2.344→**2.394** | 2.100→**2.265** (+0.165, p=0.945) | 1.856→**2.137** | 10.6→**19.7x** | -2.24→**-2.21%** | -1.80 | 61.5 | 0.0456 |
| `V16_Fam2` | `HS_SlowInertia_t050_g050_P10` | 34.6→**14.0** (-59.6%) | 2.170→1.964 | 1.761→1.758 | 1.352→**1.553** (+0.201, p=0.822) | 0.942→**1.348** | 5.3→**9.6x** | -3.73→**-2.48%** | **+0.49** | **20.8** | 0.0471 |
| `V16_Fam3` | `HS_SlowInertia_t050_g050_P10` | 26.8→**12.3** (-54.2%) | 1.717→**1.920** | 1.396→**1.742** | 1.074→**1.563** (+0.489, **p=0.998**) | 0.752→**1.385** | 5.3→**10.8x** | -4.31→**-2.76%** | **+2.27** | **30.9** | 0.0442 |
| `V16_Fam4` | `HS_SlowInertia_t050_g050_P10` | 22.1→**8.1** (-63.5%) | 2.304→2.210 | 2.059→**2.104** | 1.814→**1.999** (+0.185, p=0.859) | 1.568→**1.893** | 9.4→**20.9x** | -2.00→-2.16% | -1.90 | **48.2** | 0.0456 |
| `V15_Fam1` | `HS_SlowInertia_t050_g050_P10` | 28.3→**9.9** (-64.9%) | 2.495→2.289 | 2.220→2.176 | 1.944→**2.062** (+0.118, p=0.765) | 1.669→**1.949** | 9.1→**20.2x** | -2.79→**-1.81%** | — | 145.1 | 0.0431 |

**Key Finding**: Opt-09's hypothesis is **decisively confirmed** — on `V16_Fam3`, slow inertia (`tau=0.50, gamma=0.50`) even boosts **0x gross Sharpe by +0.203** (`1.717 -> 1.920`) by stripping negative short-horizon `F_REV_24H` churn, yielding **+0.489** at 2x (`p=0.998`) and **+0.633** at 3x!

---

## 2. Part 2 — Heavy-Side Hard C0 + Vol-Adaptive FirmBand + 10% Participation Cap & Kurtosis Control

### Ablation Proof (Why Each Lever Was Kept or Rejected)
- **Liquidity-scaled deadband (`liq_p > 0`)**: **REJECTED** — hurt `Avg2x` (`2.367 -> 2.316`) by freezing small-cap alpha (`TRXUSDT`).
- **Volatility-adaptive band (`vol_band_power = 0.35`)**: **KEPT** — boosts `Hier2L` 2x Sharpe by `+0.022..+0.024` and Crash SR.
- **Causal 10% Participation Cap (`part_cap_aum=$25M, part_cap_frac=0.10`)**: **KEPT** — slashes `$25M` peak single-bar `ATOMUSDT` participation from **`57.3% -> 15.0%`** with **zero Sharpe drag** and higher `$25M` AUM Sharpe!
- **Heavy-Side Hard C0 Net Projection (`net_proj_mode='heavy_side', max_net=0.05`)**: **BREAKTHROUGH** (per `Opt-10` / `Opt-02`) — shrinking ONLY the overweight leg avoids injecting artificial short-squeeze risk during `26JulAug`, flipping `Hier2L_Balanced/Growth` `JA26` from `-0.36/-0.25` back to **`+0.34 / +0.33`** and cutting `kurt` to **`30.1–32.5`**!
- **Causal Ex-Ante Covariance Vol-Norm (`ex_ante_vol_norm_ann=0.04`) on `V16_WtEns`**: Diagnosed `kurt=91` as right-tail convexity (`+25.6 sigma` positive crash windfall on `2025-10-10 20:00`); causal 4% vol-norm slashes `V16_WtEns` kurtosis **`91.0 -> 29.1`** while lifting `1x` to **`2.482` (+0.152)**, `2x` to **`2.267` (+0.292)**, `JA26` to **`+1.55`**, `MaxN=0.0303`!

### Full Honest Ensemble Scorecard (All Charter Metrics + Opt-10 Gate Preview)

| Candidate (`.npz` in `candidates/`) | Gate Preview | TO/yr (Cut%) | SR 0x | SR 1x | SR 2x (p) | SR 3x | BE | AnnRet | MDD | Calm | ex-TRX 1x | XRP% | Bear | JA26 | Pos | Kurt | Crash | $25M SR (maxP) | MaxNet |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`PreHS05_Hier2L_Balanced_8p5`** | **STRICT** | 14.2 (-39.8%) | 2.696 | **2.571** | **2.446** (0.555) | **2.321** | **21.6x** | 13.26% | -2.98% | 4.46 | 2.15 | -1.89% | **2.52** | **+0.06** | 13/16 | **45.6** | **1.54** | **2.35** (15.0%) | 0.0500 |
| **`Hier2L_Growth_12p0_HS`** | **STRICT** | 21.7 (-36.9%) | 2.688 | **2.551** | **2.414** (0.566) | **2.277** | 19.6x | 18.81% | **-3.48%** | **5.40** | 2.13 | -3.77% | **2.52** | **+0.33** | 13/16 | **30.1** | 1.26 | **2.28** (15.0%) | 0.0500 |
| **`Hier2L_Balanced_8p5_HS`** | **STRICT** | 15.2 (-35.6%) | 2.673 | **2.544** | 2.414 (0.421) | **2.284** | **20.6x** | 13.54% | **-2.66%** | **5.09** | 2.13 | -2.92% | **2.50** | **+0.34** | 13/16 | **32.5** | **1.46** | **2.31** (15.0%) | 0.0500 |
| **`PreHS05_Hier2L_Growth_12p0`** | **STRICT** | 20.4 (-40.5%) | 2.642 | 2.510 | 2.378 (0.473) | 2.246 | **20.1x** | 18.04% | -3.63% | 4.97 | 2.09 | -2.87% | **2.59** | **+0.14** | 13/16 | **43.4** | 1.30 | **2.25** (15.0%) | 0.0500 |
| **`V16_WtEns_HS_VolNorm4`** | **STRICT** | 16.6 (-36.3%) | 2.696 | **2.482** | **2.267** (**0.958**) | **2.053** | 12.6x | **8.42%** | -1.96% | 4.30 | 2.04 | -1.21% | 2.25 | **+1.55** | 11/16 | **29.1** | 1.19 | **2.17** (15.0%) | 0.0303 |
| **`PreZC_Hier2L_Unscaled`** | **STRICT** | 7.2 (-13.6%) | 2.461 | **2.350** | **2.238** (0.859) | **2.127** | **22.1x** | 6.65% | **-1.59%** | 4.18 | 1.96 | -1.54% | **2.63** | **+0.06** | 13/16 | **23.2** | **1.58** | **2.16** (18.6%) | 0.0500 |
| `PreZC_Hier2L_Growth_12p0` | COND (JA26) | 18.8 (-45.3%) | 2.778 | **2.656** | **2.533** (0.761) | **2.411** | **22.8x** | 19.09% | -4.21% | 4.54 | 2.21 | -2.88% | **2.71** | -0.04 | 13/16 | 41.4 | **1.50** | **2.42** (15.0%) | 0.0500 |
| `PreZC_Hier2L_Balanced_8p5` | COND (JA26) | 13.2 (-44.1%) | 2.762 | **2.645** | **2.529** (0.696) | **2.412** | **23.7x** | 13.60% | -3.25% | 4.18 | 2.23 | -1.90% | **2.69** | -0.11 | 13/16 | 43.1 | **1.67** | **2.44** (15.0%) | 0.0500 |
| `PreZC_PreReg_40F` | COND (JA26) | 11.7 (-1.6%) | 2.249 | **2.099** | **1.949** (0.901) | **1.798** | 15.0x | 7.03% | -1.67% | 4.22 | 1.72 | -1.02% | 2.14 | -0.99 | 10/16 | 46.9 | 1.29 | 1.91 (20.7%) | 0.0500 |
| `Stag12_Grow_12p2_HS` | COND (JA26,K) | 17.4 (-43.0%) | 2.417 | 2.313 | 2.209 (0.374) | 2.106 | **23.3x** | 17.31% | -3.26% | 5.31 | 1.89 | -3.39% | 2.33 | -0.15 | 12/16 | 61.0 | **1.82** | 2.21 (10.0%) | 0.0500 |

---

## 3. Part 3 — 1h Pre-Funding Settlement Entry Deferral (`hrs%8==6`) & Maker/Taker Adverse Selection

1. **Causal `hrs % 8 == 6` Zero-Fee Entry Deferral (`apply_1h_prefund_entry_deferral`)**:
   - Snapshots `c_fund_last` strictly 1 full hour before settlement (`hrs % 8 == 6`, zero 0ms race!) and defers risk-increasing entries on funding-paying legs across `hrs % 8 in (6, 7)`.
   - **5/5 POSITIVE, ZERO EXTRA TURNOVER**: `Hier2L_Bal_HS` (`+0.0058`), `Hier2L_Gro_HS` (`+0.0054`), `PreHS05_Bal` (`+0.0053`), `V16_WtEns_VolNorm4` (`+0.0064`), `ModeA1_1h` (`+0.0036`, `MaxN 0.0836 -> 0.0500`). Exact `0.00e+00` causality & FP32 odd-symmetry verified!
2. **Realistic 1h Maker/Taker Passive-Entry Horizon Frontier (`eval_1h_maker_taker_execution`)**:
   - **Brutally Honest Live Warning**: Because Binance Perp maker fee savings are `2.2 bps` (`4.0 -> 1.8 bps`) while crypto 1h volatility is `~100 bps`, naive passive limit orders (`maker_all`) suffer severe adverse selection (`+2.6%..+4.0%` drag at `5m`, `+9.5%..+14.2%` drag at `60m`, losing `-0.18` to `-1.18` Sharpe!).
   - **Contra-Flow Selective Maker (`maker_contra`)** cuts adverse selection ~9x (within `-0.002..-0.005` SR of Pure Taker at `1m` timeout with `1 bp` half-spread capture).
   - **Live Execution Recommendation**: Execute primarily **Taker / IOC or `<= 30s` contra-flow Post-Only-with-immediate-IOC-fallback** — our throttled strategies ALREADY deliver **`2.41–2.53` Sharpe at 2x Taker (8 bps!)** without fragile passive-fill assumptions!

---

## 4. Round 3 Plan (Directly Addressing Supervisor 1's 2 P2 Conditions + `Opt-07` Synergy)
1. **Condition 1 (Strict Uniformity)**: Lock **ONE SINGLE UNIFORM** Heavy-Side Vol-Adaptive + 10% Participation Cap overlay config (`HS_VolAdp_P10`) across ALL champions (ZERO per-champion overlay selection!) and publish a clean uniform apples-to-apples matrix.
2. **Condition 2 (Honest Lab-Wide DSR Ledger)**: Report DSR at BOTH **`N_eff = 140`** and **`N_nominal = 280`** matching `Opt-10`'s cumulative trial ledger!
3. **`Opt-07` Cross-Agent Synergy**: Load `Opt-07`'s 6 low-kurtosis / PreReg `.npz` candidates (read-only) and apply our **single locked uniform low-TO throttle** to test pushing `Hier2L` past **`1x >= 2.70+, 2x >= 2.55+, Calmar > 6.0, kurt < 18, BE > 22x, maxP <= 15%, MaxN <= 0.05`**!

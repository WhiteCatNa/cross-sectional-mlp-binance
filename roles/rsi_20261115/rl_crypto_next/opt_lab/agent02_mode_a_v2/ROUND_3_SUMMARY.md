# Opt-02 Round 3 Summary: Mode A v2.2 — Kurtosis-Safe 3-Pillar Causal 1h Pipeline (Curing R2 Kurtosis Regression + Calmar >= 6.0)

> Workspace: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/`
> Frozen Data Only (`<= 2026-09-01`): `u16_binance_1h_bundle.npz` (`sha256=76f71826...`) & `u16_binance_4h_bundle.npz` (`sha256=d093020e...`). Zero blind-lockbox access.

## 1. Root-Cause Forensics of Auditor 1's Round 18 Catch (R2 Kurtosis Spike)
- **Exact Diagnosis**: Round 2 (`Mode A v2.1`) increased 4h-resampled Pearson kurtosis (`pK4h`) to `50.2 / 93.0 / 112.1` (mean `82.0` vs raw `38.5`). Forensic decomposition proved **80%–92% of the entire 4h fourth moment came from just two positive climax 4h bars**: `2025-10-10 20:00` (`+18.3σ..+26.1σ`) and `2024-04-12 16:00` (`+17.3σ..+18.9σ`).
- **Mechanism**: Trailing 6h std (`v6`) lagged the sudden opening crash hour by 1 bar (`2025-10-10 20:00` `mkt_v6 = 2.45` was blocked by `hyst=0.14`; `2024-04-12 17:00` `mkt_v6 = 2.17 < 2.33`), so R2 stayed at 100% exposure during the `+2.1%` liquidation climax hour and then cut exposure before the `-1.0%` whipsaw hours, inflating net 4h bar z-scores by 1.4x and fourth powers by 2–3x.
- **Exact Stationary Cure (`compute_causal_market_1h_shock`)**: At both exact opening crash hours, instantaneous 1h shock `mkt_z1 = median(|ret1| / vol_ref)` had **already spiked to `6.40` and `5.97`**. Its 5.67-year upper tail is near-perfectly stationary (**Pre-OOS 2021–2023 exact `p99.8 = 4.544` vs OOS 2024–2026 `p99.8 = 4.537` — 0.15% drift**). Adding `mkt_z1 > 4.54` (`z1_strength = 0.36`, or zero-constant causal rolling `q99.8`) eliminates the 1h lag and slashes `pK4h` **strictly below raw baseline on 6/6 champions** (`mean pK4h: 82.0 -> 30.9`, raw `38.5`; `pK1h: 248.1 -> 52.7`, raw `208.2`!).

## 2. Mode A v2.2 Architecture (3 Orthogonal, Scale-Invariant, Stationary Pillars)
1. **Pillar 1 — Vol- & Squeeze-Adaptive Smooth Firm-Thresholding (SCAD) NTB + Hybrid C0 (`firm_rho = 0.26`, `max_net <= 0.05`, `gross_preserve = 0.50`)**:
   - Smooth SCAD ramp tapers `rho_t -> 0` when EITHER market vol spikes (`mkt_v6 -> 2.00`) OR held-book adverse 168h idio-momentum elevates (`s_id168 -> 0.15`), eliminating NTB lag during calm-vol multi-week short squeezes while suppressing calm micro-churn.
2. **Pillar 2 — Dual-Shock 1h Flash-Crash + Intraday Squeeze Brake**:
   - Combines `mkt_v6` (Pre-OOS exact `p99 = 2.33`), instantaneous `mkt_z1` (Pre-OOS exact `p99.8 = 4.54`, kurtosis cure), and orthogonal portfolio intraday squeeze `AdvSq` (`opp6/24 * clip(0.5*(v_rat - 1.2) + 0.5*opp_zprem168, 0, 1.8) > 0.38`) inside ONE low-churn hysteretic scalar brake (`hyst = 0.14`, `cd = 8h`, `rec = 0.70`).
3. **Pillar 3 — 4h-Gated Adverse 168h Idio-Momentum Regime Throttle (`s_id168 = sum(-(w/gross) * p_rk_id168h) > 0.18`, `str = 0.35`)**:
   - Rank-normalized `p_rk_id168h` is 100% stationary across 2021–2026 (`q90 = 0.938` Pre & OOS) and catches calm-vol multi-week altcoin short-squeeze drawdowns (`DD1..DD4`), driving `Hier2L_Bal_8p5 Calmar -> 6.01` (`MDD -2.51%`) and `Hier2L_Grow_12p0 Calmar -> 5.93` (`MDD -3.57%`).

## 3. Verified Hard Invariants (`pytest`: 5/5 PASSED in 8.55s)
- Prefix causality (`t <= T_cut` with poisoned future): **`0.00e+00`** (`v2.2`, `v2.2_causal_q`, `v2.2_low_to`, `v2.1`)
- FP32 sign-flip equivariance: **`0.00e+00`**
- Coin-permutation equivariance: **`0.00e+00`**
- Hard C0 + SHA-256 + **Kurtosis Regression Guard** (`test_exported_strict_c0_candidate_npzs_and_kurtosis_guard`) across all 18 exported weight matrices (`6 champions x 3 keys: weights_1h, weights_1h_causal_q99, weights_1h_low_to`): `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.0500`, `dead == 0.0`, `pre_oos == 0.0`, **`pK4h <= raw` on 18/18 AND `pK4h <= 35.0` on all `Hier2L_Bal/Grow` matrices** — **PASSED**.

## 4. Full Canonical 1h OOS Results: `Mode A v2.2 Strict-C0 (max_net <= 0.05)` vs RAW Unconstrained `step_held_1h` (`ROUND_3_REPORT.json`)

| Champion | 1x SR (Δ) | 2x SR (Δ) | 3x SR (Δ) | ex-Oct10 Δ | MDD (Δ) | Calmar (Δ) | TO (Δ) | pK4h (raw / R2) | pK1h (raw) | CVaR1% (raw) | Bear Δ | JA (Δ) | DSR(80) | 7d-Boot P(Δ2x>0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V16_Fam1` | **2.607** (+0.306) | **2.356** (+0.295) | **2.104** (+0.284) | +0.201 | **-2.25%** (+0.21%) | **4.72** (+0.57) | **23.1x** (-1.2x) | **31.1** (34.8 / 93.0) | **57.9** (238.1) | **-0.28%** (-0.30%) | +0.40 | -1.07 (+0.44) | 0.962 | **99.0%** |
| `V15_Fam1` | **2.359** (+0.207) | **2.070** (+0.187) | **1.780** (+0.167) | +0.082 | **-2.11%** (+0.81%) | **4.66** (+1.24) | **27.1x** (-1.2x) | **39.8** (54.3 / 136.9) | **89.7** (438.1) | **-0.29%** (-0.31%) | +0.25 | +0.55 (+0.11) | 0.922 | **90.2%** |
| `Hier2L_Unscaled` | **2.486** (+0.348) | **2.323** (+0.296) | **2.159** (+0.244) | +0.276 | **-1.46%** (+0.29%) | **5.15** (+1.17) | 11.3x (+3.0x) | **26.6** (32.4 / 53.1) | **33.8** (105.3) | **-0.23%** (-0.24%) | +0.41 | +0.09 (+0.08) | 0.940 | **99.9%** |
| `Hier2L_Bal_8p5` | **2.757** (+0.130) | **2.549** (+0.104) | **2.340** (+0.077) | +0.064 | **-2.51%** (+0.32%) | **6.01** (+0.47) | 24.9x (+1.3x) | **23.9** (30.5 / 50.2) | **30.4** (99.2) | **-0.39%** (-0.41%) | +0.36 | **+0.58** (+0.11) | 0.976 | 83.5% (87.2% vs C0) |
| `Hier2L_Grow_12p0` | **2.736** (+0.140) | **2.518** (+0.111) | **2.300** (+0.081) | +0.075 | **-3.57%** (+0.43%) | **5.93** (+0.32) | 35.7x (+1.4x) | **21.5** (30.4 / 47.0) | **28.5** (98.9) | **-0.54%** (-0.57%) | +0.40 | **+0.44** (+0.09) | 0.974 | 82.0% (**97.0% vs C0**) |
| `Stag12_Grow_12p2` | **2.593** (+0.224) | **2.402** (+0.186) | **2.211** (+0.148) | +0.095 | **-3.49%** (+0.96%) | **6.05** (+1.26) | 33.7x (+3.1x) | **42.8** (49.0 / 112.1) | **75.7** (269.8) | **-0.56%** (-0.59%) | +0.33 | **+0.17** (+0.13) | 0.961 | 88.4% (**93.2% vs C0**) |
| **6-Champ Mean** | **+0.2259** | **+0.1965** | **+0.1668** | **+0.1322** | **+0.503%** | **+0.837** | +1.06x | **30.9** (-7.6 / -51.1) | **52.7** (-155.5) | **6/6 better** | **+0.358** | **+0.160** | **0.956** | **6/6 ALL-WIN** |

### Pareto Siblings, Anti-Overfit Checks & Smoothness Plateau
- **All 3 OOS Years Strictly Positive (1x & 2x)**: `v2.2` mean `ΔY24/25/26 = +0.15 / +0.37 / +0.04` (`2x: +0.13 / +0.34 / +0.02`).
- **Zero-Constant Causal Rolling Quantiles (`weights_1h_causal_q99`: `v6 q99 + z1 q99.8 + id168 q95`, `max_net <= 0.05`)**: **6/6 ALL-WIN**, **6/6 `pK4h <= raw` (`mean 33.9`; `Hier2L_8p5 = 27.8`, `Hier2L_12p0 = 24.4`)**, `Δ1x = +0.2089`, `Δ2x = +0.1788`, `ΔCal = +0.805` (`Hier2L_8p5 Cal = 5.88`, `Hier2L_12p0 Cal = 5.85`, `V16 Cal = 5.01`), `ΔY24/25/26 = +0.12 / +0.33 / +0.07` (`2x: +0.10 / +0.29 / +0.04`).
- **Low-TO Kurtosis-Safe Pareto Sibling (`weights_1h_low_to`: `v6 + z1 + AdvSq`, `id168 = 0`, `max_net <= 0.05`)**: **6/6 ALL-WIN**, **6/6 `pK4h <= raw` (`mean 28.9`; `Hier2L_8p5 = 22.4`, `Hier2L_12p0 = 20.2`)**, **`ΔTO = -0.87x` (4/6 lower TO!)**, `Δ1x = +0.1907`, `Δ2x = +0.1797`, `Δ3x = +0.1685`, `ΔCal = +0.548`, `ΔY24/25/26 = +0.15 / +0.27 / +0.07` (`2x: +0.13 / +0.26 / +0.07`).
- **Zero-Net Stress Test (`max_net <= 0.01`)**: **5/6 ALL-WIN, 6/6 `pK4h <= raw` (`31.1`)**, `Δ1x = +0.2199`, `Δ2x = +0.1731`, **`ΔMDD = +0.675%`**, **`ΔCal = +0.848`**.
- **2D Smoothness Plateau (`rho = 0.22..0.28`, `id_thr = 0.16..0.22`)**: **7/7 grid points are 6/6 ALL-WIN AND 6/6 `pK4h <= raw`**, with `Hier2L_Bal_8p5 Cal = 5.96–6.08` (`pK4h = 23.6–23.9`) across every single grid point.

## 5. Honest Residual Trade-Off & Round 4 Focus
- **Honest Trade-Off**: Adding Pillar 3 (`id168` throttle) + `Squeeze-Adaptive Firm-NTB` lifts `Hier2L_Bal_8p5` Calmar from `5.59 -> 6.01` and mean `Δ1x` from `+0.191 -> +0.226`, at the cost of `+1.06x` mean TO vs raw (`+0.60x` vs C0 baseline, `ΔBE = -1.21x` vs raw; `V16_Fam1` and `V15_Fam1` still have `-1.2x` LOWER TO and POSITIVE `ΔBE`). Both `weights_1h` (Max-Calmar `6.01`, `+1.06x` TO) and `weights_1h_low_to` (`-0.87x` TO, `pK4h=22.4`) are exported inside every candidate `.npz` so `Opt-10` & Supervisors can compare both directly.
- **Round 4 Goal**: Eliminate the residual `+1.06x` TO overhead of Pillar 3 while preserving `Calmar >= 6.0` and `pK4h <= 25` — specifically testing **impact-aware / partial-step execution** on Pillar 3 (`id168`) transitions (2-step 1h split on large brake cuts/recoveries to slash nonlinear `|dw|^1.5` market impact!) and **asymmetric recovery hysteresis** so `ΔTO <= 0` AND `ΔBE >= 0` simultaneously with `Calmar >= 6.0`!

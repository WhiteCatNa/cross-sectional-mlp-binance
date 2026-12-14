# Opt-08 Round 1 Summary: Execution Reality Audit & Causal Optimal Trade-Throttling

- **Agent**: `Opt-08` (Execution Microstructure, Friction & Turnover Optimizer)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`
- **Data Protocol**: Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` SHA `d093020e3e169a80`, `u16_binance_1h_bundle.npz` SHA `76f7182651abe711`) + real Binance 4h `quote_vol` (`end_exclusive='2026-09-01'`). **Zero lockbox peeking.**
- **Artifacts**:
  - Module: `execution_opt.py`
  - Runner: `run_round1.py`
  - Unit Tests: `test_execution_opt.py` (**12/12 passed in 8.12s**)
  - Full JSON Report: `ROUND_1_REPORT.json`

---

## 1. Part 1 — Brutally Honest Baseline Execution Reality Audit (7 V16 Champions)

### 1.1 Canonical Costs, Charter C0 Audit & Churn Structure

| Champion | SR 0x | SR 1x | SR 2x | SR 3x | BE | AnnRet | MDD | Calmar | TO/yr | MaxCoin | MaxGross | MaxNet | Bear SR | JA26 SR | ex-TRX 1x | XRP% | Pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V16_Fam1` | 2.587 | 2.344 | 2.100 | 1.856 | 10.62x | 10.24% | -2.24% | 4.57 | 24.2 | 0.119 | 0.841 | 0.000 | 2.20 | -1.45 | 2.05 | +0.69% | 12/16 |
| `V16_WtEns` | 2.685 | 2.330 | 1.975 | 1.619 | **7.56x** | 7.36% | -1.51% | 4.86 | 26.0 | 0.088 | 0.618 | 0.000 | 2.33 | +1.20 | 2.01 | -1.09% | 12/16 |
| `PreReg_40F` | 2.148 | 2.002 | 1.855 | 1.708 | 14.66x | 7.00% | -1.81% | 3.86 | 11.8 | 0.061 | 0.485 | **0.134** | 1.84 | -1.45 | 1.65 | -0.83% | 10/16 |
| `Hier2L_Unscaled` | 2.276 | 2.164 | 2.051 | 1.939 | 20.28x | 7.01% | -1.63% | 4.30 | 8.3 | 0.072 | 0.479 | **0.086** | 2.38 | +0.02 | 1.81 | -1.47% | 13/16 |
| `Hier2L_Balanced_8p5` | 2.790 | 2.611 | 2.432 | 2.252 | 15.57x | 15.72% | -2.75% | 5.71 | 23.6 | 0.132 | 1.053 | **0.127** | 2.46 | +0.47 | 2.21 | -2.53% | 14/16 |
| `Hier2L_Growth_12p0` | 2.766 | 2.580 | 2.394 | 2.208 | 14.88x | 22.49% | -3.89% | 5.78 | 34.3 | 0.180 | 1.469 | **0.179** | 2.38 | +0.35 | 2.18 | -2.93% | 14/16 |
| `Stag12_Grow_12p2` | 2.555 | 2.401 | 2.248 | 2.093 | 16.59x | 21.45% | -3.49% | 6.15 | 30.6 | 0.168 | 1.348 | **0.144** | 2.35 | +0.03 | 1.99 | -3.47% | 12/16 |

**Critical Execution Vulnerabilities Diagnosed**:
1. **Severe Micro-Churn**: `V16_WtEns` rebalances on **100.0% of 4h bars** (`med |dw| = 0.0002`, 71.3% of turnover from `|dw| < 0.005`), dragging Breakeven down to **7.56x**. `V16_Fam1` has 59.5% of turnover from `|dw| < 0.005` (`BE = 10.62x`); `Stag12_Grow_12p2` trades on 100.0% of bars (`92.1%` from `< 0.005`).
2. **Charter Net-Exposure Breach**: 5 of 7 champions (`PreReg_40F`, `Hier2L_*`, `Stag12_Grow_12p2`) breach the `max_abs_net <= 0.05` rule (`0.086` to `0.179`).
3. **Liquidity Bottleneck at `$25M` AUM**: Real Binance 4h quote volume shows `ATOMUSDT` (median 4h `$7.03M`, p10 `$2.13M`) and `ETCUSDT` (median `$10.60M`, p10 `$2.98M`) create peak single-bar participation rates of **40.9%–57.4%** on `Hier2L_Balanced`/`Growth` at `$25M` AUM.

### 1.2 Latency Decay Curve (`+0h`, `+1h` via 1h bundle, `+4h`, `+8h`) & Adverse Impact / AUM Capacity

| Champion | +0h (1h) | +1h (1h) | +4h (4h) | +8h (4h) | +1h/+4h/+8h Ret% | DynVol 1x | Crash Stress | AUM $1M | AUM $5M | AUM $25M | MaxPart @ $25M (Bot) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `V16_Fam1` | 2.30 | 2.23 | 2.21 | 2.20 | 96.9% / 94.5% / 93.8% | 1.22 | 0.94 | 2.29 | 2.21 | 2.02 | 48.3% (`ATOMUSDT`) |
| `V16_WtEns` | 2.23 | 2.14 | 2.13 | 2.13 | 95.8% / 91.3% / 91.6% | 0.92 | 0.60 | 2.26 | 2.15 | 1.91 | 30.1% (`ATOMUSDT`) |
| `PreReg_40F` | 1.97 | 1.91 | 1.88 | 1.85 | 97.0% / 93.7% / 92.5% | 1.34 | 1.20 | 1.97 | 1.92 | 1.81 | 24.0% (`ETCUSDT`) |
| `Hier2L_Unscaled` | 2.14 | 2.10 | 2.14 | 2.16 | 98.4% / 99.0% / 99.9% | 1.52 | 1.38 | 2.13 | 2.08 | 1.97 | 26.7% (`ETCUSDT`) |
| `Hier2L_Balanced_8p5` | 2.63 | 2.57 | 2.49 | 2.38 | 97.8% / 95.2% / 91.3% | 1.44 | 1.17 | 2.56 | 2.47 | 2.29 | 40.9% (`ATOMUSDT`) |
| `Hier2L_Growth_12p0` | 2.60 | 2.54 | 2.48 | 2.36 | 97.8% / 96.0% / 91.6% | 1.22 | 0.91 | 2.52 | 2.42 | 2.20 | 57.4% (`ATOMUSDT`) |
| `Stag12_Grow_12p2` | 2.37 | 2.34 | 2.32 | 2.26 | 98.6% / 96.7% / 94.1% | 1.86 | 1.73 | 2.38 | 2.34 | 2.25 | 14.6% (`ATOMUSDT`) |

- **Latency Finding**: All 7 champions are genuinely resilient to real API/execution latency, retaining **95.8%–98.6%** of `1x` Sharpe at `+1h` and **91.3%–99.9%** at `+8h`!
- **Impact Finding**: Under direct vol-ratio nonlinear impact (`0.025 * (vol_t / med_vol_t) * |dw|^1.5`) and crash-liquidity stress (widened taker spread + liquidity drought), high-turnover unthrottled models degrade steeply (`V16_WtEns` `2.33 -> 0.60`, `Hier2L_Growth` `2.58 -> 0.91`), whereas `Stag12_Grow_12p2` (small bar-by-bar slices) survives best (`1.73` crash SR, `14.6%` max participation at `$25M`).

---

## 2. Part 2 — Causal Optimal Trade-Throttling Design & Sweep (Universal Config, Zero Per-Champion Tuning)

### Key Microstructure Findings
1. **Naive Proximal Soft-Thresholding (`Prox_Naive`)** introduces permanent shrinkage lag (`-delta` offset on every trending coin), losing `-0.050` at `1x`.
2. **Naive Hard Band (`Hard_Naive`)** blocks emergency VolCeil risk-reduction cuts on scaled tiers (`Hier2L_Balanced/Growth`), hurting MDD and `1x` Sharpe.
3. **De-Risk & Sign-Flip Bypass + VolCeil Gross-Cut Bypass (Strictly Sign-Even)**:
   - Tightening band to `0.30 * delta` when `|w_tgt| < |w_prev|` (de-risking), `0.0` when `w_tgt * w_prev < 0` (sign reversal), and bypassing when `gross(w_tgt) < 0.90 * gross(w_prev)` (VolCeil spike) preserves exact `0.00e+00` FP32 odd-symmetry while eliminating delayed de-risking.
4. **Non-Convex SCAD/Firm Thresholding + Mild Convex Blend (`FirmBlend_DR_t035_g075`)**:
   - Exact zero trade for `|dw| <= delta`, smooth continuous ramp on `(delta, 2*delta)`, zero shrinkage bias for `|dw| >= 2*delta`, scaled by `gamma = 0.75` to cut `|dw|^1.5` nonlinear impact, with exact alive-coin zero-centered target (`zero_center_target=True`) and hard C0 output cap (`max_abs_net <= 0.05`).

### Universal Sweep Table (Mean Across All 7 V16 Champions)

| Config | Mean TO Cut (Min) | dSR 1x | dSR 2x | dSR 3x | Mean BE (>=20x) | Mean Crash SR | Mean $25M SR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0_ZeroCenter_Only` (net<=0.05 baseline) | -14.1% (-38.1%) | -0.0405 | -0.0723 | -0.1041 | 11.6x (0/7) | 1.005 | 2.005 |
| `Hard_Naive_t035` | 29.7% (9.5%) | -0.0441 | +0.0125 | +0.0691 | 17.9x (2/7) | 1.031 | 2.012 |
| `Prox_Naive_t020` | 39.6% (25.9%) | -0.0501 | +0.0267 | +0.1035 | 20.8x (6/7) | 1.557 | 2.136 |
| `Hard_DR_t035` | 22.6% (3.2%) | +0.0306 | +0.0647 | +0.0989 | 16.1x (0/7) | 1.113 | 2.080 |
| `Hard_DR_t055` | 33.3% (15.3%) | **+0.0553** | **+0.1058** | **+0.1563** | 18.0x (2/7) | 1.167 | 2.113 |
| `Firm_DR_t030` | 32.2% (10.8%) | +0.0024 | +0.0543 | +0.1062 | 17.8x (1/7) | 1.308 | 2.115 |
| `FirmBlend_DR_t030_g080` | 36.3% (19.6%) | +0.0019 | +0.0619 | +0.1218 | 18.7x (2/7) | 1.434 | 2.147 |
| **`FirmBlend_DR_t035_g075` (Primary Winner)** | **41.9% (26.3%)** | **+0.0037** | **+0.0730** | **+0.1423** | **20.0x (3/7, 6/7 >=19.6x)** | **1.500** | **2.166** |
| `FirmBlend_DR_t040_g075` | 46.0% (30.7%) | -0.0107 | +0.0651 | +0.1410 | 20.9x (6/7) | 1.519 | 2.161 |

*(Note: Relative to C0-compliant `C0_ZeroCenter_Only`, `FirmBlend_DR_t035_g075` delivers **+0.0442** 1x SR, **+0.1453** 2x SR, and **+0.2464** 3x SR.)*

---

## 3. Part 3 — Honest Per-Champion Verification of Round-1 Winner (`FirmBlend_DR_t035_g075`)

| Champion | TO/yr (Cut%) | SR 1x | SR 2x (d2x, boot p) | SR 3x | BE | AnnRet | MDD | Calmar | Bear SR | JA26 SR | ex-TRX 1x | XRP% | Pos | Crash SR | $25M SR | 25–26 2x | DSR 2x | MaxNet |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V16_Fam1` | 11.7 (-51.7%) | **2.396** | **2.267** (+0.167, p=0.941) | **2.139** | 19.66x | 9.64% | -2.18% | 4.42 | **2.29** | -1.76 | 2.05 | +0.54% | 13/16 | **1.54** | **2.21** | 1.85→**2.10** | 0.960 | 0.0438 |
| `V16_WtEns` | 12.4 (-52.2%) | **2.465** | **2.279** (+0.304, **p=0.998**) | **2.093** | 14.29x | 7.17% | -1.57% | 4.57 | **2.40** | **+1.49** | **2.12** | -0.69% | 12/16 | **1.40** | **2.22** | 1.69→**2.03** | 0.964 | 0.0249 |
| `PreReg_40F` | 7.0 (-41.3%) | **2.073** | **1.967** (+0.112, p=0.699) | **1.861** | **20.60x** | 5.85% | -1.65% | 3.55 | **2.05** | -1.48 | **1.67** | -1.10% | 10/16 | **1.52** | **1.94** | 1.65→**1.85** | 0.888 | 0.0330 |
| `Hier2L_Unscaled` | 6.1 (-26.3%) | 2.087 | 1.988 (-0.063, p=0.404) | 1.889 | **22.11x** | 5.57% | -1.69% | 3.29 | **2.42** | -1.10 | 1.69 | -1.93% | 13/16 | **1.50** | 1.94 | 1.88→**1.95** | 0.892 | 0.0289 |
| `Hier2L_Balanced_8p5` | 14.6 (-38.5%) | 2.481 | 2.349 (-0.083, p=0.357) | 2.216 | 19.69x | 12.21% | **-2.57%** | 4.75 | **2.51** | -0.36 | 2.04 | -3.40% | 13/16 | **1.37** | 2.25 | 2.02→**2.09** | 0.969 | 0.0500 |
| `Hier2L_Growth_12p0` | 20.6 (-40.0%) | 2.534 | **2.400** (+0.006, p=0.515) | **2.264** | 19.80x | 17.97% | **-3.83%** | 4.69 | **2.56** | -0.25 | 2.09 | -4.29% | 13/16 | **1.25** | **2.27** | 1.98→**2.14** | 0.975 | 0.0500 |
| `Stag12_Grow_12p2` | 17.3 (-43.5%) | **2.421** | **2.316** (+0.068, p=0.652) | **2.210** | **23.92x** | 17.64% | -4.11% | 4.29 | **2.39** | -0.39 | 1.99 | -3.85% | 12/16 | **1.92** | **2.32** | 2.00→**2.18** | 0.968 | 0.0500 |

### Hard Quantitative Invariants (7/7 Champions Verified)
- `causal_prefix_max_err == 0.00e+00` (exact)
- `sign_odd_fp32_max_err == 0.00e+00` (exact)
- `coin_perm_max_err == 0.00e+00` (< 1e-5)
- `dead_coin_max_abs_w == 0.0`, `pre_oos_max_abs_w == 0.0`, `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.0500`
- **7/7 champions improved Bear SR AND 7/7 improved 2025–2026 2x Sharpe!**

### Honest Residual Risks & Round 2 Targets
1. **Vol-Attenuation / 2024 Net-Cap Drag on Pre-Scaled `Hier2L_Balanced/Growth`**: Zero-centering the target + `gamma=0.75` reduced `AnnRet` on `Hier2L_Balanced` (`15.7% -> 12.2%`) and `Hier2L_Growth` (`22.5% -> 18.0%`) and nudged `2024` Sharpe down (while improving Bear 2025–2026 on all 7/7!).
2. **`ATOMUSDT` / `ETCUSDT` Peak Participation (`40–56%` at `$25M` AUM)** remains high on non-staggered tiers.
3. **Round 2 Plan**:
   - Incorporate Opt-09's discovery: test **volatility- & liquidity-adaptive no-trade band + slow inertia smoothing** across `V16_Fam2` (`TO=35x`, 95% Sharpe retained at +24h!) & `V16_Fam3` as well as `V16_Fam1` / `V16_WtEns` / `Hier2L` / `Stag12`!
   - Add **causal liquidity-aware participation cap** (`|dw_i|` smoothly throttled when `AUM * |dw_i| / V_{t,i}` spikes on illiquid coins like `ATOMUSDT`/`ETCUSDT`!) to push `$25M` AUM Sharpe & capacity even higher.
   - Build and benchmark a realistic **Maker/Taker Passive-Entry Fill Model** (with realistic 1h fill probability & adverse-selection cost!) + **Causal Pre-Funding-Settlement Cost Avoidance (`hrs % 8 == 6`)** on the 1h bundle!

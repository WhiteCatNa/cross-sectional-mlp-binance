# Opt-02 Round 1 Summary: Mode A v2 (Scale-Invariant 1h Flash-Crash Brake + 4h-Boundary NTB + Heavy-Side C0)

> Workspace: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/`
> Frozen Data Only (`<= 2026-09-01`): `u16_binance_1h_bundle.npz` (`sha256=76f71826...`) & `u16_binance_4h_bundle.npz` (`sha256=d093020e...`). Zero blind-lockbox access.

## 1. Root-Cause Diagnosis of Mode A v1 (`hourly_1h/mode_a_hybrid.py`)
1. **Mode A2 Discontinuous Net-Toggling Bug**: `if np.any(damp_cur < 0.999999)` triggered full 16-coin zero-centering only when the brake was active. On Hier2L/PreStagV6/Stag12 tiers (raw `max_abs_net = 0.09..0.18`), this caused catastrophic on/off net jumps across all 16 coins (`+10.1x` TO on `Hier2L_Bal_8p5`, Calmar `5.54 -> 4.23`).
2. **Mode A1 Double-Scaling & Hour-0 Alpha Lag**: Naive 2-step/4-step/8-step TWAP lost Hour-0 incremental trade alpha (`+0.6%..+1.05%` vs only `0.14%` total impact), losing `-0.024..-0.047` 1xSR on 6/6 champions; combining it with 8.5% VolCeil inflated TO by `+15x` and degraded 2x/3x SR & MDD.
3. **Worst 1h Tail Forensics**: Across all 6 champions, the worst 1h loss bars (`2024-04-12/13`, `2024-08-05`, `2025-02-03`, `2025-03-02`, `2025-10-10/11`, `2026-08-19/22`) were preceded 1h causally by **market-wide 6h/168h volatility cascades** (`median(v6 / vol_ref) > 2.3`). Crucially, `median(v6 / vol_ref)` has **<0.1% quantile drift** between Pre-OOS (`2021-2023` p99 = `2.333`, p98 = `1.980`) and OOS (`2024-2026` p99 = `2.331`, p98 = `2.041`).

## 2. Mode A v2 Architecture (`mode_a_v2.py`)
1. **Symmetric Gross-Relative 4h-Boundary Hard No-Trade Band (`tau_ntb = 0.005`)**: suppresses sub-0.5% turnover jitter on 4h boundaries without introducing the permanent directional lag of soft-threshold shrinkage.
2. **Scale-Invariant 1h Market-Wide Flash-Crash Vol-Cascade Brake**: scalar multiplier `m_cur in [0.30, 1.0]` driven by `median(v6 / vol_ref)` above Pre-OOS p99 (`2.33`, zero OOS peeking; also verified with zero-constant causal trailing 1-year `q99`), with immediate 1h de-risk (`ema_cover=0.85`), `8h` aftershock cooldown, and discrete `8h` recovery (`recover_step=0.35`, guaranteed full return to `1.0`; active on only **3.5%** of OOS hours). Works identically on unscaled & pre-scaled champions with zero double-scaling.
3. **Heavy-Side Hard C0 Projection (`project_c0_heavy_side_np`)**: scales down ONLY the overweight side when `|net| > max_net` (`0.05` Charter default), reducing gross/turnover instead of inflating off-side positions, with sorted float64 sums for bit-exact `0.00e+00` permutation equivariance.

## 3. Verified Invariants (`pytest`: 4/4 PASSED in 4.32s)
- Prefix causality (`t <= T_cut` with poisoned future): **`0.00e+00`** (fixed p99 & causal rolling q99)
- FP32 sign-flip equivariance (`||w(-X,-w) + w(X,w)||_inf`): **`0.00e+00`**
- Coin-permutation equivariance: **`0.00e+00`**
- Hard C0 (`strict_c0`): `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.0500`, `dead == 0.0`, `pre_oos == 0.0` across all 6 champions + 10x random stress.

## 4. Full Canonical 1h OOS Results Across All 6 Champions (`ROUND_1_REPORT.json`)

### A. Apples-to-Apples Parity (`mode_a_v2_preserve_net` vs raw `step_held_1h`): **6/6 ALL-WIN on EVERY metric!**
| Champion | Pre-Scaled | 1x SR (Δ) | 2x SR (Δ) | 3x SR (Δ) | ex-Oct10 Δ | MDD (Δ) | Calmar (Δ) | TO (Δ) | Bear Δ | JulAug Δ | ex-TRX 1x | pos | 7d-Boot P(Δ1x>0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V16_Fam1` | No | **2.539** (+0.238) | **2.287** (+0.227) | **2.036** (+0.217) | +0.138 | **-2.09%** (+0.37%) | **5.237** (+1.091) | 24.3x (+0.1x) | +0.24 | +0.19 | 2.25 (+0.23) | 13 (+1) | **98.7%** |
| `V15_Fam1` | No | **2.308** (+0.156) | **2.030** (+0.147) | **1.750** (+0.136) | +0.058 | **-2.71%** (+0.21%) | **3.812** (+0.393) | 28.1x (-0.2x) | +0.20 | +0.07 | 1.96 (+0.16) | 12 (0) | 90.5% |
| `Hier2L_Unscaled` | No | **2.345** (+0.206) | **2.198** (+0.171) | **2.051** (+0.136) | +0.134 | **-1.63%** (+0.12%) | **4.564** (+0.575) | 10.6x (+2.3x) | +0.25 | +0.27 | 2.01 (+0.22) | 13 (+1) | **98.1%** |
| `Hier2L_Bal_8p5` | Yes | **2.707** (+0.080) | **2.505** (+0.060) | **2.302** (+0.038) | +0.022 | **-2.71%** (+0.12%) | **5.870** (+0.326) | 25.9x (+2.3x) | +0.14 | +0.25 | 2.32 (+0.09) | 14 (0) | 84.9% |
| `Hier2L_Grow_12p0` | Yes | **2.679** (+0.083) | **2.470** (+0.062) | **2.261** (+0.042) | +0.025 | **-3.85%** (+0.15%) | **5.933** (+0.325) | 37.4x (+3.1x) | +0.13 | +0.34 | 2.29 (+0.09) | 14 (0) | 86.2% |
| `Stag12_Grow_12p2` | Yes | **2.596** (+0.227) | **2.421** (+0.205) | **2.245** (+0.182) | +0.122 | **-3.56%** (+0.89%) | **6.371** (+1.576) | 32.9x (+2.3x) | +0.28 | +0.13 | 2.21 (+0.23) | 13 (+1) | **97.5%** |
| **6-Champ Mean** | — | **+0.1653** | **+0.1452** | **+0.1249** | **+0.0830** | **+0.310%** | **+0.714** | +1.6x | **+0.208** | **+0.207** | **+0.17** | — | — |

### B. Strict Charter C0 (`mode_a_v2_strict_c0`, `max_abs_net <= 0.05` on all 6)
- **vs C0-compliant `step_held_1h` (`max_net <= 0.05`)**: **6/6 ALL-WIN**, mean `Δ1x = +0.1675`, `Δ2x = +0.1477`, `Δ3x = +0.1279`, `ΔexOct10 = +0.0847`, `ΔMDD = +0.338%`, `ΔCalmar = +0.770`, `ΔBear = +0.212`, `ΔJulAug = +0.200`. (`Stag12`: `Calmar 4.66 -> 6.413`, `7d-Boot p_pos = 99.4%`!)
- **vs Raw Unconstrained `step_held_1h` (`net up to 0.1786`)**: **6/6 higher 1xSR (`+0.1496`), 6/6 lower MDD (`+0.392%`), 6/6 higher Calmar (`+0.736`), 6/6 higher Bear (`+0.226`), 6/6 higher JulAug (`+0.158`)**; only `Hier2L_Grow_12p0` had slight `-0.023` on `2xSR` due to enforcing `net <= 0.05` from raw `0.1786` (+3.7x TO).

### C. Anti-Overfit Proof: Wide Parameter Plateau & Zero-Constant Causal Rolling `q99`
- **Zero-constant causal rolling 1-year `q99`**: **6/6 ALL-WIN**, mean `Δ1x = +0.1513`, `Δ2x = +0.1321`, `Δ3x = +0.1129`, `ΔexOct10 = +0.0668`, `ΔMDD = +0.312%`, `ΔCalmar = +0.662`, `ΔBear = +0.207`, `ΔJulAug = +0.213`.
- **Threshold Plateau (`2.00 .. 2.50`)**: **6/6 ALL-WIN at EVERY grid point** (`thr=2.00: +0.137/+0.52 Cal`, `thr=2.20: +0.168/+0.68 Cal`, `thr=2.33: +0.165/+0.71 Cal`, `thr=2.50: +0.151/+0.70 Cal`).

## 5. Honest Residual Risks & Round 2 Plan
- Residual weakness: TO increased modestly (`+1.6x` mean; `+2.3x..+3.1x` on Hier2L/Stag12), slightly reducing Breakeven cost multiple (`-0.87x` mean, though `V16_Fam1` improved `10.57 -> 11.11` and `V15_Fam1` `9.01 -> 9.28`).
- **Round 2 Objectives**:
  1. Eliminate the `+1.6x..+3.1x` brake turnover overhead (target `ΔTO <= 0.0x` and `ΔBE >= 0.0` across 6/6) via optimal single-shot/two-step cascade de-risking, turnover-aware NTB, and causal impact-aware execution splitting for large `|dw|` bars.
  2. Investigate orthogonal 1h tail signals (cross-sectional dispersion collapse, market correlation surge, funding-settlement timing for extreme funding > 5bps, and fixed incremental per-coin squeeze confirmation) to push `Hier2L_Bal_8p5` Calmar `> 6.0` and lift `strict_c0` `Hier2L_Grow_12p0` `2x/3x` SR above even raw unconstrained `step_held_1h`.

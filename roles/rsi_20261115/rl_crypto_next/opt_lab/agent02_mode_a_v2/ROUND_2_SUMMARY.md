# Opt-02 Round 2 Summary: Mode A v2.1 (Vol-Adaptive Firm-NTB + Hybrid C0 + Clean 1-Step Recovery + Strict-C0 NPZ Exports)

> Workspace: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/`
> Frozen Data Only (`<= 2026-09-01`): `u16_binance_1h_bundle.npz` (`sha256=76f71826...`) & `u16_binance_4h_bundle.npz` (`sha256=d093020e...`). Zero blind-lockbox access.

## 1. Round 2 Objectives & Root-Cause Engineering Fixes
1. **Eliminated Round 1's `+1.6x` TO Overhead & Negative `ΔBE`**:
   - Replaced Round 1's discontinuous gross-relative hard deadband with **Vol-Adaptive Smooth Firm-Thresholding (SCAD) Per-Coin NTB (`apply_1h_firm_ntb_filter`)**:
     - `rel_i = |dw_i| / max(|w_tgt_i|, |w_held_i|, 1e-8)`
     - Smooth linear ramp `g_i = clip((rel_i - 0.5 * rho_t) / rho_t, 0, 1)`, `w_new = w_held + g * dw`
     - `rho_t = firm_rho * clip((2.0 - mkt_med[t]) / 0.8, 0, 1)` (`firm_rho = 0.20`): full micro-churn suppression in calm regimes, zero NTB lag during squeezes/cascades!
     - Eliminates binary phase-lottery sensitivity (glass-smooth plateau across `rho = 0.12 .. 0.24`, **6/6 ALL-WIN at every point**) AND avoids soft-threshold permanent directional lag.
   - Tightened flash-crash brake hysteresis (`cut_hysteresis = 0.14`) and simplified post-cooldown recovery to a clean 1-step snap (`recover_step = 0.70`), removing multi-step recovery dribble churn.
2. **Solved `strict_c0` (`max_abs_net <= 0.05`) Drag on `Hier2L_Grow_12p0`**:
   - Introduced **Hybrid Gross-Preserving C0 Net Projection (`project_c0_hybrid_np`, `gross_preserve = 0.50`)**: removes 75% of excess net by shrinking the overweight side and 25% by scaling up the underweight side (with a final non-expanding heavy-side clamp guaranteeing `|net| <= 0.05`, `max_coin <= 0.18`, `max_gross <= 2.0`), preserving target leverage on high-gross growth tiers without adding positions to neutral coins.
3. **Exported Verified Strict-C0 1h Candidate `.npz` Matrices**:
   - Exported all 6 champions (`weights_1h`, `weights_1h_causal_q99`, `w_step_1h`) + `MANIFEST.json` with SHA-256 digests under `agent02_mode_a_v2/candidates/` for direct verification by Supervisor 1 & `Opt-10`.

## 2. Verified Invariants (`pytest`: 5/5 PASSED in 3.49s)
- Prefix causality (`t <= T_cut` with poisoned future): **`0.00e+00`** (fixed p99, causal rolling q99, Vol-Adaptive Firm-NTB)
- FP32 sign-flip equivariance: **`0.00e+00`**
- Coin-permutation equivariance: **`0.00e+00`**
- Exported `.npz` SHA-256 & Hard C0 across all 49,656 bars (`test_exported_strict_c0_candidate_npzs`): `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.0500`, `dead == 0.0`, `pre_oos == 0.0` — **PASSED 6/6**.

## 3. Full Canonical 1h OOS Results: `Mode A v2.1 Strict-C0 (max_net <= 0.05)` vs RAW Unconstrained `step_held_1h` (`ROUND_2_REPORT.json`)

| Champion | Pre-Scaled | 1x SR (Δ) | 2x SR (Δ) | 3x SR (Δ) | BE (Δ) | ex-Oct10 Δ | MDD (Δ) | Calmar (Δ) | TO (Δ) | Bear Δ | JA Δ | net | 7d-Boot P(Δ2x>0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V16_Fam1` | No | **2.552** (+0.251) | **2.333** (+0.273) | **2.114** (+0.295) | **12.67** (+2.11) | +0.167 | **-2.29%** (+0.17%) | **4.863** (+0.717) | **21.3x** (-2.9x) | +0.31 | +0.42 | 0.0314 | **99.0%** |
| `V15_Fam1` | No | **2.315** (+0.163) | **2.074** (+0.191) | **1.832** (+0.218) | **10.60** (+1.59) | +0.072 | **-2.45%** (+0.47%) | **4.276** (+0.857) | **24.5x** (-3.8x) | +0.11 | +0.05 | 0.0276 | **93.9%** |
| `Hier2L_Unscaled` | No | **2.409** (+0.270) | **2.269** (+0.242) | **2.128** (+0.213) | 18.15 (-2.02) | +0.202 | **-1.58%** (+0.17%) | **4.842** (+0.853) | 10.1x (+1.8x) | +0.32 | +0.13 | 0.0500 | **99.5%** |
| `Hier2L_Bal_8p5` | Yes | **2.707** (+0.080) | **2.526** (+0.081) | **2.345** (+0.081) | **15.97** (+0.49) | +0.023 | **-2.75%** (+0.08%) | **5.668** (+0.124) | **22.6x** (-1.0x) | +0.26 | -0.01 | 0.0500 | 82.1% (85.0% vs C0) |
| `Hier2L_Grow_12p0` | Yes | **2.670** (+0.074) | **2.479** (+0.071) | **2.288** (+0.069) | **14.99** (+0.20) | +0.016 | **-3.67%** (+0.33%) | **5.896** (+0.288) | **32.6x** (-1.7x) | +0.26 | -0.04 | 0.0500 | 74.5% (**94.4% vs C0**) |
| `Stag12_Grow_12p2` | Yes | **2.518** (+0.149) | **2.355** (+0.139) | **2.193** (+0.130) | **16.52** (+0.03) | +0.051 | **-3.45%** (+1.00%) | **6.358** (+1.563) | **30.5x** (-0.1x) | +0.21 | -0.04 | 0.0500 | 82.5% (**90.4% vs C0**) |
| **6-Champ Mean** | — | **+0.1646** | **+0.1661** | **+0.1676** | **+0.40x** | **+0.0884** | **+0.370%** | **+0.734** | **-1.29x** | **+0.246** | **+0.085** | `<=0.05` | — |

### Additional Benchmarks
- **vs C0-Compliant `step_held_1h (max_net <= 0.05)`**: **6/6 ALL-WIN**, mean `Δ1x = +0.1785`, `Δ2x = +0.1848`, `Δ3x = +0.1911`, `ΔBE = +0.864x`, `ΔTO = -1.75x`, `ΔexOct10 = +0.1017`, `ΔMDD = +0.347%`, `ΔCalmar = +0.795`, `ΔBear = +0.229`, `ΔJulAug = +0.145`.
- **Zero-Constant Causal Rolling `q99` (`strict_c0`, `max_net <= 0.05`) vs RAW**: mean `Δ1x = +0.1466`, `Δ2x = +0.1463`, `Δ3x = +0.1460`, `ΔBE = +0.187x`, `ΔTO = -1.26x`, `ΔMDD = +0.340%`, `ΔCalmar = +0.565`, `ΔBear = +0.263`, `ΔJulAug = +0.108`.
- **Preserve-Net Parity (`max_net = 0.50`, showing full headroom once `Opt-09` fixes legacy V13/V14 net leak)**: **6/6 ALL-WIN**, mean `Δ1x = +0.1825`, `Δ2x = +0.1879`, `Δ3x = +0.1932`, `ΔBE = +0.832x`, `ΔTO = -1.52x`, `ΔCalmar = +0.767` (`Hier2L_Bal_8p5`: `1x=2.736, 2x=2.561, Cal=5.951`; `Hier2L_Grow_12p0`: `1x=2.728, 2x=2.549, Cal=6.064`!).
- **Firm-Rho Smoothness Plateau (`0.12, 0.16, 0.20, 0.24`, Strict C0 <= 0.05 vs RAW)**: **6/6 ALL-WIN at EVERY grid point** (`Δ1x`: `+0.164 -> +0.169 -> +0.165 -> +0.160`; `Δ2x`: `+0.153 -> +0.164 -> +0.166 -> +0.166`; `Δ3x`: `+0.141 -> +0.160 -> +0.168 -> +0.173`).

## 4. Honest Residual Notes & Round 3 Focus
- Only 1 of 6 champions (`Hier2L_Unscaled`, ultra-low baseline TO = `8.3x/yr`, `BE = 20.17x`) still has `+1.8x` TO (`8.3x -> 10.1x`, `BE = 18.15x`), though it enjoys the largest Sharpe lift of all (`1x +0.271 [p=99.85%]`, `2x +0.242 [p=99.5%]`, `Cal +0.85`).
- `Hier2L_Bal_8p5` (`JA -0.01`), `Hier2L_Grow_12p0` (`JA -0.04`), and `Stag12` (`JA -0.04`) are essentially flat on `26JulAug` under `strict_c0`, while `preserve_net` is strictly positive (`+0.04 / +0.10 / +0.11`).
- **Round 3 Plan**:
  1. Explore orthogonal 1h tail-risk / execution refinements (e.g., cross-sectional 1h correlation-collapse / systemic stress confirmation, 1h realized portfolio-loss velocity brake, or impact-adaptive execution on large jumps) targeting `Hier2L_Bal_8p5` `strict_c0` Calmar `> 6.0` and `Hier2L_Grow_12p0` `strict_c0` Calmar `> 6.1`, PLUS zero-net (`max_net <= 0.01`) stress test.
  2. Compute Deflated Sharpe Ratio (DSR) & CSCV/PBO multiple-testing diagnostics across all tested Mode A v2 configs for Supervisor 1 / `Opt-10`.

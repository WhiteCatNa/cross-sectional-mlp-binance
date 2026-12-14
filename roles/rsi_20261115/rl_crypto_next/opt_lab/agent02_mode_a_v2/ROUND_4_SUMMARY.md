# Opt-02 Round 4 Summary: Mode A v2.3 — Cost-Optimal Vol-Weighted Dust-Floor Firm-NTB & Schmitt-Trigger Hysteresis

> Workspace: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/`
> Frozen Data Only (`<= 2026-09-01`): `u16_binance_1h_bundle.npz` (`sha256=76f71826...`) & `u16_binance_4h_bundle.npz` (`sha256=d093020e...`). Zero blind-lockbox access.

## 1. Round 4 Forensic Discovery & Microstructure Execution Breakthroughs
- **Exact Turnover & Cost Attribution of Mode A v2.2**:
  - Linear fee (`4 bps × TO`) accounts for **94% of total cost** (`99.6 bp` linear vs `6.3 bp` nonlinear impact on baseline).
  - Naive 2-/3-step consecutive-hour recovery splitting slightly hurt Sharpe/Calmar (`-0.01` SR, `-0.05` Cal) because delayed re-entry cost more than 29% of impact.
  - Conversely, **three strictly causal, scale-invariant, 0.00e+00 sign-odd & perm-equivariant microstructure execution laws** slashed **88% of Round 3's TO overhead** (`ΔTO: +1.06x -> +0.13x` vs RAW, and **`-0.33x` strictly BELOW C0 baseline**!) while SIMULTANEOUSLY raising `1x / 2x / 3x` Sharpe, lowering kurtosis, and doubling 2026 alpha:
  1. **Scale-Invariant Dust-Floor in Firm-NTB (`firm_dust_alpha = 1.20`)**:
     `denom_i = max(|w_tgt_i|, |w_held_i|, 1.20 * mean(|w_tgt_alive|))` stops tiny zero-crossing noise (`0.003 -> -0.005`) from generating `rel > 1` and bypassing SCAD Firm-NTB.
  2. **Cross-Sectional Relative Vol-Cost Band Weighting (`firm_vol_pow = 0.60`)**:
     `rho_{t,i} = rho_t * clip((vol_ref_i / median(vol_ref))^0.60, 0.65, 1.60)` widens the calm no-trade buffer on expensive volatile altcoins (higher `0.05 * sigma_i * |dw_i|^1.5` impact) while keeping tight execution on cheap liquid majors (Garleanu-Pedersen / Boyd optimal cost scaling).
  3. **Schmitt-Trigger Exit Hysteresis on Pillar 3 (`id168_schmitt_margin = 0.08`)**:
     Once Pillar 3 latches during an adverse 168h idio-momentum squeeze (`s_id168 > 0.18`), recovery cooldown only begins after `s_id168 < 0.10`, eliminating choppy boundary whipsaws.

## 2. Verified Hard Invariants (`pytest`: 5/5 PASSED in 8.56s)
- Prefix causality (`t <= T_cut` with poisoned future): **`0.00e+00`** (`v2.3`, `v2.3_causal_q`, `v2.3_low_to`, `v2.2`, `v2.1`)
- FP32 sign-flip equivariance: **`0.00e+00`**
- Coin-permutation equivariance: **`0.00e+00`**
- Hard C0 + SHA-256 + **Kurtosis Regression Guard** across all 18 exported strict-C0 weight matrices (`6 champions × 3 keys: weights_1h, weights_1h_causal_q99, weights_1h_low_to`): `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.0500`, `dead == 0.0`, `pre_oos == 0.0`, **`pK4h <= raw` on 18/18 AND `pK4h <= 35.0` on all `Hier2L` exports** — **PASSED**.

## 3. Full Canonical 1h OOS Results: `Mode A v2.3 Strict-C0 (max_net <= 0.05)` vs RAW Unconstrained `step_held_1h` (`ROUND_4_REPORT.json`)

| Champion | 1x SR (Δ) | 2x SR (Δ) | 3x SR (Δ) | BE (Δ) | ex-Oct10 Δ | MDD (Δ) | Calmar (Δ) | TO (Δ) | pK4h (raw / R2) | pK1h (raw) | Bear Δ | JA (Δ) | DSR(110) | 7d-Boot P(Δ2x>0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V16_Fam1` | **2.656** (+0.355) | **2.424** (+0.363) | **2.191** (+0.371) | **12.44** (+1.87) | +0.254 | **-2.25%** (+0.21%) | **4.81** (+0.66) | **21.3x** (-2.9x) | **32.0** (34.8 / 93.0) | **54.1** (238.1) | +0.41 | -1.06 (+0.45) | 0.959 | **99.5%** |
| `V15_Fam1` | **2.336** (+0.184) | **2.066** (+0.183) | **1.796** (+0.182) | **9.68** (+0.67) | +0.054 | **-2.12%** (+0.80%) | **4.54** (+1.12) | **25.1x** (-3.2x) | **36.5** (54.3 / 136.9) | **79.0** (438.1) | +0.28 | +0.50 (+0.06) | 0.895 | 89.2% |
| `Hier2L_Unscaled` | **2.488** (+0.350) | **2.325** (+0.298) | **2.161** (+0.246) | 16.25 (-3.93) | +0.279 | **-1.49%** (+0.26%) | **5.04** (+1.05) | 11.2x (+2.9x) | **24.0** (32.4 / 53.1) | **30.2** (105.3) | +0.41 | +0.15 (+0.14) | 0.925 | **99.9%** |
| `Hier2L_Bal_8p5` | **2.750** (+0.124) | **2.545** (+0.100) | **2.340** (+0.076) | 14.43 (-1.05) | +0.058 | **-2.52%** (+0.31%) | **5.95** (+0.40) | 24.5x (+0.9x) | **22.6** (30.5 / 50.2) | **27.7** (99.2) | +0.38 | **+0.73** (+0.25) | 0.968 | 80.8% (83.7% vs C0) |
| `Hier2L_Grow_12p0` | **2.752** (+0.156) | **2.538** (+0.130) | **2.322** (+0.103) | 13.85 (-0.94) | +0.091 | **-3.54%** (+0.46%) | **6.00** (+0.39) | 35.1x (+0.7x) | **20.3** (30.4 / 47.0) | **26.0** (98.9) | +0.46 | **+0.70** (+0.35) | 0.969 | 84.4% (**96.3% vs C0**) |
| `Stag12_Grow_12p2` | **2.578** (+0.209) | **2.390** (+0.174) | **2.201** (+0.138) | 14.72 (-1.77) | +0.083 | **-3.50%** (+0.95%) | **5.95** (+1.16) | 32.9x (+2.4x) | **38.1** (49.0 / 112.1) | **65.2** (269.8) | +0.33 | +0.09 (+0.05) | 0.946 | 86.1% (**91.6% vs C0**) |
| **6-Champ Mean** | **+0.2296** | **+0.2079** | **+0.1860** | -0.86x | **+0.1365** | **+0.498%** | **+0.797** | **+0.13x** (`-0.33x` vs C0) | **28.9** (-9.6 / -53.1) | **47.0** (-161.2) | **+0.378** | **+0.217** | **0.944** | **6/6 ALL-WIN** |

## 4. Evolution Across Rounds (Strict-C0 `<= 0.05` vs RAW Unconstrained)

| Profile / Round | All-Win | pK4h <= raw | Mean Δ1x | Mean Δ2x | Mean Δ3x | Mean ΔBE | Mean ΔMDD | Mean ΔCal | Mean ΔTO | Mean pK4h | ΔY24/25/26 (1x) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R2 `Mode A v2.1` | 6/6 | 0/6 | +0.1646 | +0.1661 | +0.1676 | +0.40x | +0.370% | +0.734 | -1.29x | 82.0 (+43.5) | +0.15/+0.26/+0.04 |
| R3 `Mode A v2.2` | 6/6 | 6/6 | +0.2259 | +0.1965 | +0.1668 | -1.21x | +0.503% | +0.837 | +1.06x | 30.9 (-7.6) | +0.15/+0.37/+0.04 |
| **R4 `Mode A v2.3` (Primary)** | **6/6** | **6/6** | **+0.2296** | **+0.2079** | **+0.1860** | -0.86x | **+0.498%** | **+0.797** | **+0.13x** (`-0.33x` vs C0) | **28.9 (-9.6)** | **+0.10/+0.40/+0.09** |
| **R4 `v2.3 Causal-Q` (Zero-Const)** | **6/6** | **6/6** | **+0.2177** | **+0.1958** | **+0.1736** | -0.95x | **+0.503%** | **+0.811** | +0.26x (`-0.21x` vs C0) | **29.4 (-9.2)** | **+0.07/+0.35/+0.15** |
| **R4 `v2.3 Low-TO` (Pareto Sibling)** | **6/6** | **6/6** | **+0.1695** | **+0.1711** | **+0.1725** | **+0.27x** | **+0.382%** | **+0.490** | **-2.28x** (5/6 lower) | **28.1 (-10.5)** | **+0.07/+0.27/+0.09** |

- **8/8 Smoothness Plateau Grid Points** (`dust_alpha = 0.90..1.35`, `vol_pow = 0.40..0.80`, `schmitt = 0.04..0.12`): **100% are 6/6 ALL-WIN AND 6/6 `pK4h <= raw` (`28.7..29.1`)**, with `Hier2L_Grow_12p0 Cal = 5.96–6.02` and `Hier2L_Bal_8p5 Cal = 5.86–6.00` across the entire grid!
- **6/6 CVaR1% strictly improved** across all 6 champions.

## 5. Round 5 Research Agenda
1. Investigate **cross-sectional dispersion / funding-timing & liquidity-aware (`e_log_qvol24h_z`) execution weighting** inside Firm-NTB (`vol_ref / sqrt(liquidity)` cost proxy!) to push `Mode A v2.3` from `ΔTO = +0.13x` down to **strictly negative `ΔTO <= -0.3x..-0.6x`** while keeping **`Hier2L_Bal_8p5 Cal >= 6.00` AND `Hier2L_Grow_12p0 Cal >= 6.05` AND `pK4h <= 22`**.
2. Compute **Combinatorial Symmetric Cross-Validation (CSCV) / Probability of Backtest Overfitting (PBO)** across our 1h overlay family and verify robustness under **4h-vs-1h latency stress (+1h execution delay)** for Supervisor 1 & `Opt-10` audit readiness!

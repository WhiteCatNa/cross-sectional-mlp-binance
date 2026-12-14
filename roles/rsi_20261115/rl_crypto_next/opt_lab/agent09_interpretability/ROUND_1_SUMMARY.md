# Opt-09 Round 1: Mechanistic Interpretability & Economic-Law Audit (`<= 2026-09-01`)

> Scope: Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`) and existing V15/V16/H1 OOS checkpoints (`2024-01-01 .. 2026-09-01`). Zero lookahead, exact causal factor construction verified in `test_mech_audit.py`.

## 1. Executive Verdict: 是真的捕捉到交易规律了吗？还是线性因子的马甲？

- **Canonical 9-Factor Spanning Hurdle (1x Net Strategy vs 0x Cost-Free Linear Factors, Daily HAC)**:
  - `Hier2L_Unscaled`: `R² = 0.472`, unexplained nonlinear residual alpha = **`+2.18%/yr`** (`t_NW = +1.50`, `p = 0.1332`, Residual SR = `0.94`).
  - `Hier2L_Balanced_8p5`: `R² = 0.440`, residual alpha = **`+6.53%/yr`** (`t_NW = +2.37`, `p = 0.0181`, Residual SR = `1.52`).
  - `PreReg_40F`: `R² = 0.459`, residual alpha = **`+2.01%/yr`** (`t_NW = +1.20`, `p = 0.2288`, Residual SR = `0.79`).
  - `V16_Fam1` (single family): `R² = 0.481`, residual alpha = **`+4.06%/yr`** (`t_NW = +2.05`, `p = 0.0411`).
  - `H1_Fam1` (1h Mode B): `R² = 0.290`, residual alpha = **`-5.36%/yr`** (`t_NW = -3.05`, `p = 0.0024`).

- **Honest Scientific Answer to "是否真的捕捉到交易规律 / 掌握盈利密码"**:
  1. **YES — Real Economic Laws (Not Pure Noise or Luck)**: The champions cleanly harvest two orthogonal perpetual-futures risk premia (`Carry + Basis + Crowding Unwind` ~50% + `7d-21d Idiosyncratic Momentum` ~50%) with zero BTC market beta (`β_BTC ≈ 0`) and zero Low-Vol/BAB bias. Even deleting the 10 best days out of 974 leaves `ExTop10d SR = 1.93` (`Hier2L_Balanced_8p5`) and `1.72` (`V16_Fam1`), with `12-14/16` profitable coins and `DSR(40) = 0.957–0.983`.
  2. **WHERE the Nonlinear RL Edge Truly Lives (No Hype)**: Static linear projections onto the 8 factors only reach `1x SR = 1.23–1.29`, while orthogonal residual weights `w_nonlin` alone only earn `0.08–0.39` SR. The true nonlinear RL value-add is **NOT** a mysterious directional crystal ball — it is **multiplicative state-conditioned risk gating + ultra-patient cost-aware execution**: scaling gross down sharply into high volatility (`corr(gross, v_abs) = -0.69 to -0.79`) and funding/turbulence spikes (`-0.32 to -0.39`), scaling UP into cross-sectional dispersion (`+0.24 to +0.27`), and compressing raw 300–800x/yr factor signals down to **8–24x/yr** (`228–446h` holding, only `4.9%–9.4%` cost drag). On an apples-to-apples **1x Net-on-1x Net** factor basis, `Hier2L_Balanced_8p5` (`t_NW = +4.81`) and `V16_Fam1` (`t_NW = +5.04`) beat linear factors overwhelmingly.
  3. **Honest Weaknesses & Real Bugs Uncovered**:
     - **Unwanted `F_REV_24H` Drag**: Raw 24h reversal has `-1.57` gross SR (`-4.37` net SR), yet every 4h model carries a statistically significant positive loading (`t = +1.8 to +3.3`), leaking `-0.52% to -0.89%/yr` and worsening JulAug26 squeeze drawdowns.
     - **Single-Family Short-Leg Skew**: `V16_Fam1..3` derive `73%–96%` of gross PnL from their SHORT leg, whereas `Hier2L_Balanced_8p5` restores a balanced `49% Long / 51% Short` PnL split.
     - **Over-Trading in `V16_Fam2/3`**: Both retain `78%–95%` of gross alpha at +24h delay yet pay `18.7%–18.9%` cost drag (`TO = 27–35x/yr`).
     - **`H1_Fam1` (1h Mode B) Structural Failure**: Fails even at 0x gross (`SR = 0.49`, residual `α = -2.30%/yr`), pays `193.7%` cost drag at 1x (`TO = 73x`), and picks up a negative Low-Vol/Beta bias (`t = -3.4`) that collapses in squeezes (`-4.07`).
     - **Ensemble C0 Net-Exposure Drift**: `PreReg_40F` (`0.134`), `Hier2L_Unscaled` (`0.086`), and `Hier2L_Balanced_8p5` (`0.127`) drift above `max_abs_net <= 0.05` (single families are exact `0.0000`).

## 2. Master Mechanistic Comparison Table (9 Models)

| Model | Freq | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | 9F R² | 1x Res α%/yr | Res α t_NW | W-R²(8F) | Nonlin 1x SR | Hold(h) | Fund%Gr | Cost%Gr | Ret@4h | Ret@24h | EffN(PnL) | ExTop10d SR | PosMo% | DSR(40) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V16_Fam1 | 4h | 2.34 | 2.10 | 10.62 | -2.2 | 4.57 | 24 | 0.48 | +4.1 | +2.05 | 0.36 | 0.08 | 228 | 9.5% | 9.4% | 95% | 84% | 9.9 | 1.72 | 72% | 0.957 |
| V16_Fam2 | 4h | 1.76 | 1.35 | 5.31 | -3.7 | 1.74 | 35 | 0.29 | +2.1 | +1.08 | 0.24 | 0.02 | 162 | 8.8% | 18.9% | 89% | 95% | 5.8 | 1.06 | 66% | 0.735 |
| V16_Fam3 | 4h | 1.40 | 1.07 | 5.34 | -4.3 | 1.17 | 27 | 0.33 | +1.5 | +0.87 | 0.29 | -0.51 | 170 | 2.5% | 18.7% | 92% | 78% | 7.2 | 0.67 | 62% | 0.548 |
| V16_Fam4 | 4h | 2.06 | 1.81 | 9.40 | -2.0 | 4.02 | 22 | 0.44 | +2.8 | +1.55 | 0.33 | -0.21 | 231 | 10.7% | 10.6% | 94% | 86% | 8.8 | 1.40 | 72% | 0.899 |
| V15_Fam1 | 4h | 2.22 | 1.94 | 9.06 | -2.8 | 3.61 | 28 | 0.48 | +3.3 | +1.70 | 0.34 | 0.36 | 197 | 9.8% | 11.0% | 92% | 84% | 8.3 | 1.59 | 78% | 0.940 |
| PreReg_40F | 4h | 2.00 | 1.85 | 14.66 | -1.8 | 3.86 | 12 | 0.46 | +2.0 | +1.20 | 0.48 | -0.17 | 342 | 13.0% | 6.8% | 94% | 94% | 7.3 | 1.25 | 66% | 0.859 |
| Hier2L_Unscaled | 4h | 2.16 | 2.05 | 20.28 | -1.6 | 4.30 | 8 | 0.47 | +2.2 | +1.50 | 0.48 | -0.15 | 446 | 11.6% | 4.9% | 99% | 92% | 8.7 | 1.41 | 69% | 0.911 |
| Hier2L_Balanced_8p5 | 4h | 2.61 | 2.43 | 15.57 | -2.8 | 5.71 | 24 | 0.44 | +6.5 | +2.37 | 0.44 | 0.39 | 298 | 9.8% | 6.4% | 95% | 83% | 9.6 | 1.93 | 72% | 0.983 |
| H1_Fam1 | 1h | -0.46 | -1.40 | 0.52 | -6.2 | -0.24 | 73 | 0.29 | -5.4 | -3.05 | n/a | n/a | 63 | 31.4% | 193.7% | 60% | 69% | 6.0 | -1.26 | 56% | 0.002 |

## 3. Canonical Linear Crypto Risk Premia Benchmarks (OOS 2024-01 .. 2026-08)

| Factor | 0x Gross SR | 1x Net SR | 0x AnnRet% | 1x AnnRet% | TO/yr | Price0x% | Fund0x% | VIF(1d) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC_MKT | +0.34 | +0.34 | +16.1 | +16.1 | 0 | +61.9 | -18.8 | 1.87 |
| F_CARRY | +1.70 | +1.41 | +28.8 | +23.8 | 116 | +55.2 | +21.8 | 1.75 |
| F_BASIS_REV | +0.61 | -1.70 | +10.3 | -28.6 | 826 | +17.0 | +10.6 | 1.45 |
| F_REV_24H | -1.57 | -4.37 | -34.1 | -94.9 | 1265 | -98.9 | +8.0 | 1.45 |
| F_MOM_7D | +1.59 | +0.45 | +32.3 | +9.2 | 510 | +91.7 | -5.4 | 5.99 |
| F_MOM_21D | +1.11 | +0.38 | +20.6 | +7.1 | 306 | +56.0 | -1.1 | 1.52 |
| F_IDIO_MOM | +1.50 | +0.42 | +30.4 | +8.5 | 484 | +85.8 | -4.8 | 5.75 |
| F_CROWD_OI | +1.31 | +0.52 | +24.2 | +9.6 | 323 | +56.0 | +8.6 | 2.10 |
| F_LOW_VOL_BETA | +0.78 | +0.56 | +19.4 | +14.0 | 124 | +47.6 | +4.3 | 2.48 |

## 4. Economic Factor Loadings (Daily 1x Net on 0x Gross Factors: `beta (t_NW)`)

| Model | BTC_MKT | F_CARRY | F_BASIS_REV | F_REV_24H | F_MOM_7D | F_MOM_21D | F_IDIO_MOM | F_CROWD_OI | F_LOW_VOL_BETA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V16_Fam1 | -0.00 (-0.6) | +0.05 (+3.6) | +0.03 (+3.3) | +0.03 (+3.3) | +0.00 (+0.1) | +0.07 (+4.8) | +0.07 (+2.7) | +0.06 (+3.8) | -0.01 (-0.5) |
| V16_Fam2 | +0.01 (+2.2) | +0.03 (+2.3) | +0.06 (+5.9) | -0.00 (-0.0) | -0.01 (-0.6) | -0.00 (-0.1) | +0.06 (+3.2) | +0.03 (+2.5) | +0.02 (+1.8) |
| V16_Fam3 | +0.00 (+0.6) | +0.02 (+2.4) | +0.02 (+1.9) | +0.03 (+3.2) | -0.03 (-1.9) | +0.06 (+4.5) | +0.10 (+4.5) | +0.01 (+1.1) | +0.01 (+1.5) |
| V16_Fam4 | -0.00 (-0.8) | +0.05 (+4.2) | +0.03 (+3.3) | +0.02 (+3.0) | +0.01 (+0.7) | +0.06 (+5.1) | +0.04 (+2.2) | +0.05 (+3.4) | -0.02 (-1.9) |
| V15_Fam1 | +0.00 (+1.0) | +0.06 (+5.4) | +0.03 (+2.4) | +0.02 (+2.0) | -0.01 (-0.5) | +0.05 (+3.3) | +0.08 (+3.3) | +0.07 (+4.0) | +0.01 (+1.2) |
| PreReg_40F | -0.00 (-0.7) | +0.06 (+6.1) | +0.03 (+2.8) | +0.02 (+2.3) | +0.02 (+0.8) | +0.03 (+1.7) | +0.05 (+2.1) | +0.04 (+2.6) | -0.01 (-0.6) |
| Hier2L_Unscaled | -0.00 (-0.7) | +0.05 (+5.0) | +0.02 (+2.8) | +0.02 (+2.1) | +0.02 (+1.0) | +0.03 (+2.5) | +0.04 (+1.9) | +0.05 (+3.5) | -0.00 (-0.3) |
| Hier2L_Balanced_8p5 | -0.00 (-0.3) | +0.10 (+5.1) | +0.03 (+1.7) | +0.02 (+1.8) | +0.02 (+0.8) | +0.06 (+2.6) | +0.07 (+2.3) | +0.07 (+3.4) | +0.01 (+0.6) |
| H1_Fam1 | -0.00 (-0.7) | +0.03 (+2.8) | +0.01 (+0.6) | +0.00 (+0.5) | +0.00 (+0.3) | +0.04 (+4.0) | +0.04 (+2.9) | +0.05 (+5.2) | -0.02 (-3.4) |

## 5. Regime Attribution X-Ray (4h 1x Net Sharpe Across Market Regimes)

| Model | Bull (>+10%) | Bear (<-10%) | SideCalm | SideChop | SqueezeTop10% | HiFundTop25% | NegFundPanic | Bear25Sep-26Aug | JulAug26Sqz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V16_Fam1 | +2.89 | +1.88 | +2.06 | +2.72 | +1.20 | +4.84 | +1.99 | +2.20 | -1.45 |
| V16_Fam2 | +3.77 | +0.89 | +1.16 | +1.35 | +3.48 | +3.42 | +1.11 | +1.29 | +1.32 |
| V16_Fam3 | +2.65 | -0.19 | +2.28 | -0.03 | -0.07 | +4.09 | +0.01 | +1.99 | +2.63 |
| V16_Fam4 | +2.45 | +2.08 | +1.67 | +2.33 | +0.66 | +4.44 | +1.95 | +1.95 | -1.04 |
| V15_Fam1 | +2.37 | +2.39 | +1.80 | +2.62 | +0.35 | +4.76 | +1.54 | +1.76 | +0.43 |
| PreReg_40F | +2.50 | +1.37 | +1.79 | +2.30 | +0.89 | +3.62 | +1.76 | +1.84 | -1.45 |
| Hier2L_Unscaled | +1.84 | +1.36 | +2.58 | +2.48 | +0.23 | +3.86 | +1.77 | +2.38 | +0.02 |
| Hier2L_Balanced_8p5 | +2.98 | +1.31 | +2.74 | +3.00 | +1.29 | +4.54 | +2.17 | +2.46 | +0.47 |
| H1_Fam1 | +1.35 | -0.24 | -1.37 | -0.73 | -2.84 | +1.55 | -1.01 | -1.37 | -4.07 |

## 6. Charter Rule 4 Honest Baseline Audit (0x/1x/2x/3x, Breadth, C0, Bootstrap 95% CI)

| Model | 0x SR | 1x SR | 2x SR | 3x SR | AnnRet% | Ex-TRX 1x | XRP% | PosCoins | MaxCoin | MaxGross | MaxNet | Boot 95% CI (1d SR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V16_Fam1 | 2.59 | 2.34 | 2.10 | 1.86 | +10.2 | 2.05 | +0.7 | 12/16 | 0.119 | 0.841 | 0.0000 | [1.25, 3.44] |
| V16_Fam2 | 2.17 | 1.76 | 1.35 | 0.94 | +6.5 | 1.48 | -0.9 | 8/16 | 0.077 | 0.691 | 0.0000 | [0.61, 2.85] |
| V16_Fam3 | 1.72 | 1.40 | 1.07 | 0.75 | +5.0 | 1.18 | -2.4 | 11/16 | 0.108 | 1.096 | 0.0000 | [0.39, 2.39] |
| V16_Fam4 | 2.30 | 2.06 | 1.81 | 1.57 | +8.0 | 1.84 | +0.2 | 11/16 | 0.113 | 0.839 | 0.0000 | [0.97, 3.20] |
| V15_Fam1 | 2.50 | 2.22 | 1.94 | 1.67 | +10.1 | 1.86 | +0.6 | 12/16 | 0.118 | 0.838 | 0.0000 | [1.19, 3.27] |
| PreReg_40F | 2.15 | 2.00 | 1.85 | 1.71 | +7.0 | 1.65 | -0.8 | 10/16 | 0.061 | 0.485 | 0.1338 | [0.88, 3.11] |
| Hier2L_Unscaled | 2.28 | 2.16 | 2.05 | 1.94 | +7.0 | 1.81 | -1.5 | 13/16 | 0.072 | 0.479 | 0.0862 | [1.06, 3.22] |
| Hier2L_Balanced_8p5 | 2.79 | 2.61 | 2.43 | 2.25 | +15.7 | 2.21 | -2.5 | 14/16 | 0.132 | 1.053 | 0.1267 | [1.45, 3.70] |
| H1_Fam1 | 0.49 | -0.46 | -1.40 | -2.35 | -1.5 | -0.46 | -0.1 | 9/16 | 0.097 | 0.713 | 0.0000 | [-1.70, 0.81] |

## 7. Actionable V17 Optimization Prescriptions (Mechanistically Derived)

1. **Eliminate Unwanted `F_REV_24H` Leakage (`-0.52% to -0.89%/yr` drag)**: Ablate/damp ultra-short reversal channels (`mom_1, mom_2, rk_m6`) or add a causal 24h-breakout short-squeeze veto (`mom_6 > +1.5σ`) in V17 to stop fighting short-term continuation breakouts.
2. **Preserve & Amplify State-Conditioned Vol/Dispersion Gating**: `Hier2L_Balanced_8p5` jumps residual alpha `t_NW` from `+1.50` -> `+2.37` primarily via stronger causal volatility throttling (`corr(gross, v_abs) = -0.795`) and dispersion scaling (`corr(gross, disp_m42) = +0.265`). Make explicit dispersion-conditioned gross scaling a first-class causal module in V17.
3. **Slow Down Over-Trading Basis/Slow Families (`V16_Fam2/Fam3`)**: `V16_Fam2` retains `95%` of gross Sharpe at +24h execution lag yet pays `18.9%` cost drag (`TO = 35x`). Tightening EMA/deadband or using `36h–48h` rebalance can cut cost drag ~35% with minimal alpha loss while keeping its rare **squeeze-hedging superpower** (`SqueezeTop10% SR = +3.48`, `JulAug26 = +1.32`).
4. **Enforce Hard Zero-Centering Inside Ensemble Final Projection**: `PreReg_40F` (`MaxNet = 0.134`), `Hier2L_Unscaled` (`0.086`), and `Hier2L_Balanced_8p5` (`0.127`) drift above `max_abs_net <= 0.05`. Re-impose exact alive-coin zero-centering post-blend.
5. **Re-Architect 1h Mode B (`H1_Fam1` Autopsy)**: Do not trade 1h reversal/taker noise at 63h holding (`TO = 73x`, `0x SR = 0.49`, negative Low-Vol/Beta bias `t = -3.4`). Use 1h data for **Mode A execution/squeeze-brake timing** or constrain 1h Mode B to multi-day holding (`>= 160h`) + explicit beta/vol neutrality.

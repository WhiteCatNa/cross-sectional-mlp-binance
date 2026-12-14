# Opt-03 Round 5 Summary — Institutional Lag-Decay, 48h Cadence Stress, Breadth Ex-Top3 & Ultra-Slow Multi-Week Physics Lab

> **Agent**: `Opt-03` | **Scope**: Isolated `opt_lab/agent03_v17_features/` | **Date Window**: Strictly `<= 2026-09-01`
> **Deliverables**: [V17_HANDOFF_INTEGRATION_BLUEPRINT.md](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/V17_HANDOFF_INTEGRATION_BLUEPRINT.md), [v17_actor_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_actor_blueprint.py) (updated `V17_Fam4` to optimal `48h` cadence `reb=12`), [ROUND_5_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/ROUND_5_REPORT.json)

## 1. Round 5 Executive Highlights

1. **Execution Lag-Decay Proof (`+4h`, `+12h`, `+24h`, `+48h`) Confirms 100% Durable Slow-Wave Institutional Physics**:
   - Whereas `V16_Fam1` decays to `84%` gross Sharpe at `+24h` and `77%` at `+48h`:
     - **`V17_R4_NonBas7`** (ZERO basis, ZERO funding, ZERO RL) retains **`102%` at `+24h` (`+1.55`) and `106%` at `+48h` (`+1.60`)**!
     - **`V17_R4_Static50_Bas_NB7`** retains **`101%` at `+24h` (`+2.12`) and `99%` at `+48h` (`+2.07`)**!
     - **`V17_R4_13Law_Core`** retains **`98%` at `+24h` (`+1.94`) and `95%` at `+48h` (`+1.88`)**!
   - **10/13 individual V17 laws retain `97% – 127%` of gross Sharpe at `+24h` delay** (`v17_qv_log_rsj_168` `127%`, `v17_oi_idio42_build` `108%`, `v17_wyckoff_ami_qv_om42` `105%`, `v17_amihud168_orth_zid` `105%`, `v17_calm_basis_bneut_e42` `101%`, `v17_core_minus_es_168` `101%`).
2. **48-Hour Rebalance Cadence (`reb = 12`) Unlocks New Zero-RL Highs + Clean `ex-Top3` Breadth**:
   - **`V17_13Law_Core` (`reb=48h`)**: **`u16 1x/2x/3x = +1.92/+1.77/+1.62`** (`MDD=-6.5%`, **`exTop1/2/3 = +1.58/+1.16/+0.76`**); **`u60 1x/2x/3x = +2.18/+2.01/+1.83`** (over **`+2.01` at 2x cost** on 60 coins with ZERO RL training!)!
   - **`V17_Static50` (`reb=48h`)**: **`u16 1x/2x/3x = +2.04/+1.90/+1.76`** (`BE=15.9x`, `MDD=-7.6%`, `exTop1/2/3=+1.60/+1.11/+0.77`); **`u60 1x/2x/3x = +2.10/+1.95/+1.80`**!
   - **`V17_NonBas7` (`reb=48h`)**: **`u16 1x/2x/3x = +1.42/+1.25/+1.07`** (`exTop1/2/3=+0.96/+0.68/+0.52`); **`u60 1x/2x/3x = +1.44/+1.23/+1.02`** -> updated `V17_Fam4_Sealed_OrthoNonBasis7_S36_48h` blueprint to **`rebalance_bars=12`**!
3. **6/6 (100.0%!) Round 5 Ultra-Slow Multi-Week Train-Passed Hits (`20/20` Consecutive Across R3+R4+R5!)**:
   - Scanned 14 new ultra-slow candidates (`span/W = 168..504`, `0.00e+00` caus/odd/perm/dead across all 4 bundle regimes).
   - 6/14 passed strict pre-2024 Gate A, and **6/6 (100%)** delivered positive untouched OOS `1x` SR on BOTH `u16` & `u60` (led by `F15_wyckoff_336_om126` `u60=+1.83/+1.67`, `F15_jensen336_orth_m126` `Bear=+2.05, JA=+3.94, corr(F1)=+0.29`, and `F15_core_minus_es_336` `TO=26x, BE=11.7x, corr(F1)=+0.10`).
   - **Anti-Feature-Bloat Decision**: Because all 6 ultra-slow variants correlate `0.54–0.94` with our existing 13-law core, we keep `v17_physics_features.py` frozen at the lean, deduplicated **13-Odd (`ch 54..66`) + 5-Even (`ch 37..41`) Release Candidate** rather than bloating actor input width, and ship the Coordinator-ready `V17_HANDOFF_INTEGRATION_BLUEPRINT.md`!
4. **Honest Round 5 Rejections**:
   - `F15_aroon_id_336/504` (time-domain drawdown-duration asymmetry) and `F15_omega_log_336` (L1 gain/loss ratio) failed dual-universe pre-2024 Train Gate (`u60` train `< 0`) and were cleanly rejected before OOS.

---

## 2. Lag-Decay & 48h Cadence Summary Table

| Portfolio / Sleeve | `0h` Gross / 1x | `+12h` Gross (%) | `+24h` Gross (%) | `+48h` Gross (%) | `reb=48h` u16 `1x/2x/3x` (`exTop3`) | `reb=48h` u60 `1x/2x/3x` |
|---|---|---|---|---|---|---|
| `V16_Fam1` (RL Ref) | `+2.59 / +2.34` | `+2.28` (`88%`) | `+2.18` (`84%`) | `+2.00` (`77%`) | — | — |
| `V16_Fam2` BasisOnly (Ref) | `+2.17 / +1.76` | `+1.90` (`87%`) | `+2.05` (`94%`) | `+2.47` (`114%`) | — | — |
| **`V17_R4_13Law_Core`** | `+1.98 / +1.85` | `+1.93` (`98%`) | **`+1.94` (`98%`)** | **`+1.88` (`95%`)** | **`+1.92/+1.77/+1.62`** (`+0.76`) | **`+2.18/+2.01/+1.83`** |
| **`V17_R4_NonBas7`** | `+1.51 / +1.36` | `+1.54` (`102%`) | **`+1.55` (`102%`)** | **`+1.60` (`106%`)** | **`+1.42/+1.25/+1.07`** (`+0.52`) | **`+1.44/+1.23/+1.02`** |
| **`V17_R4_Static50_Bas_NB7`** | `+2.10 / +1.98` | `+2.07` (`99%`) | **`+2.12` (`101%`)** | **`+2.07` (`99%`)** | **`+2.04/+1.90/+1.76`** (`+0.77`) | **`+2.10/+1.95/+1.80`** |

## 3. Round 6 Next Frontier

1. **Cross-Frequency Synergy Bridge (1h Intraday Microstructure -> 4h Aggregated Physics Features!)**:
   - Inspect the frozen `<= 2026-09-01` `checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz` (explicitly authorized in `SUPERVISION_CHARTER.md` §1.2!) to discover **true 1h-aggregated intrabar microstructure physics** (4h Parkinson/Rogers-Satchell range-vs-close ratio, intrabar 1h realized semi-variance skew inside each 4h bar, intrabar 1h path-reversal / efficiency ratio, and 1h-to-4h lead-lag acceleration) that are **fundamentally invisible to 4h OHLCV** — strictly causal, `0.00e+00` parity, and strictly pre-2024 train-locked!

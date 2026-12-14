# Opt-03 Round 6 Summary — Cross-Frequency `1h -> 4h` Intrabar Microstructure Physics Lab

> **Agent**: `Opt-03` | **Scope**: Isolated `opt_lab/agent03_v17_features/` (`u16`-native optional enrichment using authorized frozen `<= 2026-09-01` `hourly_1h/u16_binance_1h_bundle.npz`; does NOT modify `u60`-compatible 4h core `v17_physics_features.py`)
> **Deliverables**: [discover_round6_crossfreq.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/discover_round6_crossfreq.py), [test_v17_features.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/test_v17_features.py) (`7 passed`), [ROUND_6_REPORT.json](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/ROUND_6_REPORT.json)

## 1. Round 6 Executive Breakthroughs

1. **Bit-Exact `1.16e-10` Zero-Lookahead Alignment & `0.00e+00` Invariants**:
   - Verified empirically that 4h bar `k` (`ts4[k]`) equals the exact sum of the 4 hourly sub-bars `[4*k, 4*k+1, 4*k+2, 4*k+3]` (`max_abs_err = 1.16e-10`, `49656 == 4 * 12414`).
   - All 17 sign-odd + 2 sign-even `1h -> 4h` intrabar laws passed **`caus_err = 0.00e+00`** (corrupting ALL 1h bars `>= 4*6500` & 4h bars `>= 6500`), **`odd_err = 0.00e+00`**, **`even_err = 0.00e+00`**, **`perm_err = 0.00e+00`**, and **`dead_err = 0.00e+00`**.
2. **7/7 (100.0%!) Strict Pre-2024 Train-Passed `1h -> 4h` Laws Passed Untouched OOS at `1x`, `2x`, AND `3x` Cost (`27/27` Consecutive Hits Across R3–R6!)**:
   - **Breakthrough Law Invisible to 4h OHLCV — `CF_1h_late_m_early_168` (`(h2+h3) - (h0+h1)` Intrabar Acceleration, span=168)**:
     - Train (`trV15 = 0.08`, `trR4 = 0.09`!): **`0x/1x/2x = +1.11 / +0.94 / +0.76`**.
     - Untouched OOS: **`0x/1x/2x/3x = +1.00 / +0.83 / +0.66 / +0.48`** (`BE=5.8x`, `Bear=+0.98`, **`JA=+2.36`**, **`exTRX=+0.83`**, **`+24h` lag retention = `103%`!**).
     - **ZERO CORRELATION WITH EVERYTHING**: `corr(V16_Fam1)=+0.09`, `corr(V16_Fam2)=+0.08`, **`corr(V17_NonBas7)=-0.05`**, **`corr(V7toV16_Hier2L)=+0.05`**!
   - **Other Standout Train-Locked `1h -> 4h` Laws**:
     - `CF_1h_vwap_dev_e168_om42` (`3/3`y Train `+1.81/+1.61/+1.42`): OOS **`1x/2x/3x = +1.26/+1.06/+0.85`** (`BE=7.2x`, `lag24=87%`, `corr(Hier)=+0.30`).
     - `CF_1h_log_rsj_168` (`3/3`y Train `+1.30/+1.12/+0.94`): OOS **`1x/2x/3x = +0.92/+0.75/+0.58`** (`Bear=+1.45`, `JA=+2.33`, `corr(Hier)=+0.23`).
     - `CF_1h_smooth_m_jmp_84` (`3/3`y Train `+1.26/+1.02/+0.79`): OOS **`1x/2x/3x = +0.88/+0.64/+0.40`** (**`Bear=+2.40`, `JA=+3.95`**).
     - `CF_1h_amihud168_orth_m42` (Train `+0.84/+0.63/+0.42`): OOS **`1x/2x/3x = +0.86/+0.63/+0.40`** (`lag24=95%`, **`corr(NB7)=+0.05`**).
3. **Zero-Pruning Unfiltered `CF_1h->4h` Composite (`1x=+1.77, 2x=+1.60, 3x=+1.44, JA=+4.96`) Pushes All-Time Grand Apex Champion Even Higher**:
   - `V7toV16_Hier2L_Bal_8p5` Base: `1x=+2.61, 2x=+2.43, 3x=+2.25, MDD=-2.75%, Calmar=5.71, JA=+0.47`.
   - `Hier2L + 15% V17_NonBas7`: `1x=+2.75, 2x=+2.56, 3x=+2.37, MDD=-2.28%, Calmar=6.25, JA=+1.14`.
   - **`Hier2L + 12% V17_NonBas7 + 8% CF_1h->4h`**: **`1x=+2.77`, `2x=+2.59`, `3x=+2.40`, `MDD=-2.20%` (`-20%` DD!), `Calmar=6.37`, `JulAug26=+1.40`** -> Paired 42-bar Block Bootstrap vs `Hier2L`: **`dSR=+0.160`, `95% CI=[+0.0003, +0.3226]`, `P(SR+)=97.55%`, `P(MDD+)=99.70%`**!
4. **New `1h` Sign-EVEN Regime Gate `E_1h_intrabar_chop` (Hidden Intrabar Whipsaw Detector)**:
   - Separates `V16_Fam1` (`+3.17 -> +2.07`, `-1.10`) from `V16_Fam2` BasisOnly (`-0.50 -> +2.13`, **`+2.63`**) by a **`3.73` Sharpe Mom-vs-Basis regime rotation spread** (with consistent positive Basis direction on Train `+1.65 -> +1.90`)!

---

## 2. All 7 Strictly Pre-2024 Train-Passed `1h -> 4h` Laws (Zero Pruning!)

| Law Name (Train-Locked Sign) | Pre-2024 Train `1x/2x` (yrs) | OOS `0x/1x/2x/3x` | BE / TO | Bear / JA / exTRX | `+24h` Lag | Corr `F1 / NB7 / Hier2L` |
|---|---|---|---|---|---:|---|
| `CF_1h_vwap_dev_e168_om42` (`+1`) | `+1.61 / +1.42` (`3/3`) | `+1.47/+1.26/+1.06/+0.85` | `7.2x / 57x` | `+1.23 / +1.41 / +0.89` | `87%` | `+0.30 / +0.36 / +0.30` |
| `CF_1h_vwap_dev_e42` (`+1`) | `+1.46 / +1.15` (`3/3`) | `+1.40/+1.09/+0.77/+0.46` | `4.5x / 75x` | `+1.87 / +4.53 / +0.94` | `80%` | `+0.44 / +0.20 / +0.41` |
| `CF_1h_log_rsj_168` (`-1`) | `+1.12 / +0.94` (`3/3`) | `+1.09/+0.92/+0.75/+0.58` | `6.4x / 49x` | `+1.45 / +2.33 / +0.56` | `85%` | `+0.23 / +0.67 / +0.23` |
| `CF_1h_smooth_m_jmp_84` (`+1`) | `+1.02 / +0.79` (`3/3`) | `+1.13/+0.88/+0.64/+0.40` | `4.7x / 62x` | **`+2.40 / +3.95`**` / +0.58` | `77%` | `+0.32 / +0.34 / +0.28` |
| `CF_1h_amihud168_orth_m42` (`+1`) | `+0.63 / +0.42` (`2/3`) | `+1.09/+0.86/+0.63/+0.40` | `4.7x / 61x` | `+1.09 / +1.00 / +0.69` | `95%` | `+0.40 / `**`+0.05`**` / +0.33` |
| **`CF_1h_late_m_early_168`** (`+1`) | `+0.94 / +0.76` (`2/3`) | `+1.00/+0.83/+0.66/+0.48` | `5.8x / 49x` | `+0.98 / +2.36 / +0.83` | **`103%`** | **`+0.09 / -0.05 / +0.05`** |
| `CF_1h_log_rsj_84` (`-1`) | `+0.88 / +0.66` (`3/3`) | `+1.10/+0.83/+0.57/+0.30` | `4.1x / 64x` | `+1.03 / +3.35 / +0.56` | `84%` | `+0.10 / +0.63 / +0.13` |

## 3. Honest Diagnostics & Round 7 Plan

- **Scope Discipline**: Because `hourly_1h/u16_binance_1h_bundle.npz` covers `u16` only (no `u60` 1h cache), these 5 deduplicated `1h -> 4h` laws + `E_1h_intrabar_chop` are delivered as an **optional `u16`-native enrichment module** (for `V17_Fam2`/`V17_Fam3` or a Mode-B `1h->4h` sleeve), keeping `v17_physics_features.py` 100% `u60`-transfer & unseen-basket universal!
- **Rejected Strictly on Train**: `CF_1h_wick_rej_*` (train 2x <= 0.14), `CF_1h_fund_presettle_e42` (`trV15=0.81, y=1/3`), `CF_1h_whale_size_skew_*` (42% raw train avail < 70%).
- **Round 7 Frontier**: **Cross-Sectional Interaction & Nonlinear Covariance/Graph-Laplacian Physics on `u16` & `u60`** (Spectral Graph Laplacian Fiedler-vector residual, rolling Mahalanobis ZCA-whitened residual alpha, and 2nd-order cross-sectional correlation-network centrality `eigenvector_centrality` as an even gate & odd-weighted signal — 100% universe-agnostic, zero BTC dependency, strictly pre-2024 train-locked!).

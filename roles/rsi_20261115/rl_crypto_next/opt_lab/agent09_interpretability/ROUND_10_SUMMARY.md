# Opt-09 Round 10: Worst-5 Drawdown Episode Forensic Autopsy & Crisis-Alpha / Contagion Audit

> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. Compares our strict-C0 Deep-RL champion directly against `Hier2L_Bal8p5_ORIG`, `V16_Fam1`, and matched-execution `Lin_Equal4Laws_PreStag8p5`.

## 1. Underwater, Ulcer Index, CVaR & Tail-Risk Profile

| Model | MDD% | Ulcer% | Martin | MaxUW(d) | MeanUW(d) | DDs>1% | VaR95% | CVaR95% | CVaR99% | Omega | Gain/Pain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lin_Equal4Laws_PreStag8p5 | -5.20 | 1.645 | 8.53 | 110 | 7.0 | 24 | -0.534 | -0.812 | -1.275 | 1.29 | 0.29 |
| V16_Fam1 | -2.24 | 0.717 | 14.28 | 62 | 5.8 | 16 | -0.285 | -0.444 | -0.664 | 1.43 | 0.42 |
| Hier2L_Bal8p5_ORIG | -2.75 | 0.933 | 16.85 | 79 | 5.8 | 21 | -0.388 | -0.570 | -0.858 | 1.48 | 0.48 |
| V17_Champ_StrictC0_Bal8p5 | -2.82 | 0.884 | 17.77 | 93 | 5.5 | 20 | -0.378 | -0.553 | -0.873 | 1.50 | 0.50 |

## 2. Crisis-Alpha & Crash-Contagion Audit (BTC Worst-10 Crashes & Alt Best-10 Short Squeezes)

| Model | BTC Worst-10 Crash Mean% (Win%) | BTC Best-10 Melt-Up Mean% (Win%) | Alt Worst-10 Liq Mean% (Win%) | Alt Best-10 Squeeze Mean% (Win%) | Down-BTC β | Up-BTC β |
|---|---|---|---|---|---:|---:|
| Lin_Equal4Laws_PreStag8p5 | +0.852% (100%) | -0.584% (10%) | +1.057% (90%) | -0.300% (40%) | -0.1164 | -0.0855 |
| V16_Fam1 | +0.429% (80%) | -0.086% (40%) | +0.597% (80%) | +0.008% (60%) | -0.0527 | -0.0307 |
| Hier2L_Bal8p5_ORIG | +0.567% (90%) | -0.212% (40%) | +0.892% (90%) | -0.058% (30%) | -0.0874 | -0.0394 |
| V17_Champ_StrictC0_Bal8p5 | +0.555% (90%) | -0.250% (40%) | +0.795% (90%) | -0.083% (40%) | -0.0815 | -0.0420 |

## 3. Worst-5 Drawdown Episode Autopsy (`V17_Champ_StrictC0_Bal8p5`)

| # | Peak -> Trough -> Recovery | Depth% | UW(d) | Gross (Peak→Tr) | Top-2 Offending Coins | Worst Factor(s) in Episode | BTC% |
|---|---|---:|---:|---|---|---|---:|
| 1 | 2024-05-01 → 2024-05-28 → 2024-08-02 | -2.82% | 93 | 0.38→0.31 (-19%) | ETC(S:-0.82%), DOGE(S:-0.56%) | F_LOW_VOL_BETA(-11.4%), F_MOM_21D(-6.6%) | +16.4% |
| 2 | 2025-08-12 → 2025-09-10 → 2025-10-10 | -2.22% | 60 | 0.33→0.45 (+35%) | ADA(S:-0.80%), AVAX(S:-0.57%) | F_BASIS_REV(-6.1%), BTC_MKT(-4.5%) | -4.5% |
| 3 | 2025-11-22 → 2025-12-09 → 2026-01-11 | -2.13% | 50 | 0.35→0.37 (+5%) | LINK(S:-0.42%), ATOM(L:-0.32%) | F_REV_24H(-5.4%), F_CARRY(-3.1%) | +10.8% |
| 4 | 2024-01-09 → 2024-01-11 → 2024-02-11 | -2.09% | 33 | 0.34→0.18 (-45%) | ETC(S:-1.43%), XRP(S:-0.29%) | F_CARRY(-3.7%), F_LOW_VOL_BETA(-2.6%) | -1.7% |
| 5 | 2024-08-23 → 2024-09-29 → 2024-10-16 | -2.06% | 55 | 0.30→0.37 (+21%) | ADA(S:-0.84%), LINK(S:-0.57%) | F_MOM_7D(-8.0%), F_IDIO_MOM(-5.5%) | +8.0% |

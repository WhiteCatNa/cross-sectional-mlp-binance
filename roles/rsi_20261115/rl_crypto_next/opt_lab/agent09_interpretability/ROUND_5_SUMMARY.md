# Opt-09 Round 5: Ultimate Devil's-Advocate Test (Matched-Execution Linear Baselines vs Deep RL) & Heavy-Side C0 Synthesis

> Every linear benchmark runs inside the **EXACT SAME** `CorrSqueezeCryptoEnv` (`P_corr`, `SqueezeGuard v6`, `24h Rebalance`, `EMA 0.28`, `Deadband 0.006`, `C0 max_net=0.05`) and `PreStagV6_VolCeil(8.5%)` execution engine as our Deep-RL champions. Zero OOS leakage; exact sign-odd & causal invariants verified in `test_mech_audit_r5.py`.

## 1. Matched-Execution Linear Benchmarks vs Deep-RL Champions vs V17 Heavy-Side C0 Candidates

| Strategy | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | MaxNet | 9F α%/yr (t) | DSR(132/266) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Lin_Equal4Laws_RawExec | 1.95 | 1.80 | 1.64 | 1.49 | 12.56 | +26.3 | -9.14 | 2.87 | 47.8 | 1.32 | -14.9 | 2.16 | -1.75 | +0.55 | 0.0520 | +0.3% (+0.06) | 0.593/0.499 |
| Lin_Equal4Laws_PreStag8p5 | 1.95 | 1.77 | 1.60 | 1.43 | 11.28 | +14.0 | -5.20 | 2.70 | 30.5 | 1.35 | -7.5 | 1.97 | -1.97 | +0.24 | 0.0500 | +0.9% (+0.29) | 0.595/0.502 |
| Lin_InvCorrDD_4Pillars_RawExec | 1.79 | 1.45 | 1.11 | 0.77 | 5.26 | +13.6 | -6.99 | 1.94 | 72.2 | 0.96 | -11.3 | 2.16 | -1.97 | -0.04 | 0.0329 | -2.7% (-0.65) | 0.319/0.237 |
| Lin_InvCorrDD_4Pillars_PreStag8p5 | 1.79 | 1.49 | 1.20 | 0.90 | 6.03 | +9.8 | -5.09 | 1.93 | 44.5 | 1.14 | -5.1 | 2.09 | -0.65 | -0.34 | 0.0500 | +0.0% (+0.01) | 0.409/0.321 |
| Lin_WF_Ridge40_RawExec | 1.54 | 1.25 | 0.96 | 0.67 | 5.33 | +15.0 | -9.95 | 1.51 | 76.4 | 0.88 | -11.0 | 2.07 | -0.15 | -1.56 | 0.0507 | -4.4% (-1.00) | 0.252/0.183 |
| Lin_WF_Ridge40_PreStag8p5 | 1.73 | 1.41 | 1.09 | 0.77 | 5.42 | +10.3 | -6.92 | 1.50 | 53.2 | 1.09 | -6.4 | 1.88 | +0.14 | -1.20 | 0.0500 | -0.4% (-0.13) | 0.354/0.271 |
| V16_Fam1_VG | 2.59 | 2.34 | 2.10 | 1.86 | 10.62 | +10.2 | -2.24 | 4.57 | 24.2 | 2.05 | +0.7 | 2.20 | -1.45 | +1.20 | 0.0000 | +4.1% (+2.05) | 0.897/0.848 |
| V16_Fam1_EqWt12S | 2.71 | 2.46 | 2.21 | 1.96 | 10.83 | +10.3 | -2.16 | 4.77 | 23.9 | 2.18 | +0.2 | 2.46 | -0.65 | +1.31 | 0.0000 | +4.5% (+2.32) | 0.924/0.884 |
| Hier2L_Unscaled_ORIG | 2.28 | 2.16 | 2.05 | 1.94 | 20.28 | +7.0 | -1.63 | 4.30 | 8.3 | 1.81 | -1.5 | 2.38 | +0.02 | +0.23 | 0.0862 | +2.2% (+1.50) | 0.815/0.744 |
| Hier2L_Bal8p5_ORIG | 2.79 | 2.61 | 2.43 | 2.25 | 15.57 | +15.7 | -2.75 | 5.71 | 23.6 | 2.21 | -2.5 | 2.46 | +0.47 | +1.29 | 0.1267 | +6.5% (+2.37) | 0.952/0.923 |
| V17_HeavySideC0_Shrink50_EMA25_NoClone_Unscaled | 2.28 | 2.17 | 2.06 | 1.95 | 20.70 | +6.9 | -1.46 | 4.71 | 8.0 | 1.80 | -1.5 | 2.45 | +0.43 | -0.19 | 0.0500 | +2.0% (+1.48) | 0.818/0.747 |
| V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5 | 2.88 | 2.70 | 2.52 | 2.34 | 15.89 | +15.7 | -2.82 | 5.58 | 23.1 | 2.27 | -2.0 | 2.75 | +0.83 | +1.71 | 0.0500 | +6.5% (+2.50) | 0.963/0.939 |
| V17_HeavySideC0_Trim2_EMA25_NoClone_Unscaled | 2.40 | 2.28 | 2.17 | 2.06 | 21.43 | +7.1 | -1.53 | 4.64 | 7.9 | 1.89 | -1.5 | 2.25 | +0.36 | -0.20 | 0.0500 | +2.2% (+1.59) | 0.860/0.800 |
| V17_HeavySideC0_Trim2_EMA25_NoClone_Bal8p5 | 2.80 | 2.62 | 2.44 | 2.26 | 15.56 | +15.3 | -3.11 | 4.90 | 23.0 | 2.18 | -1.9 | 2.53 | +0.63 | +0.78 | 0.0500 | +6.1% (+2.26) | 0.949/0.918 |
| V17_85pct_RL_15pct_Lin4Laws_Bal8p5 | 2.78 | 2.60 | 2.42 | 2.24 | 15.40 | +15.5 | -3.16 | 4.90 | 23.9 | 2.15 | -2.9 | 2.66 | +0.29 | +1.45 | 0.0500 | +5.7% (+2.21) | 0.946/0.914 |

## 2. Head-to-Head Statistical Spanning & Paired Sharpe Tests (Deep RL vs Matched-Execution Linear)

| Deep-RL Model | Matched-Exec Linear Benchmark | RL 1d SR | Lin 1d SR | ΔSR | Corr | Memmel z (p) | RL→Lin R² | RL α over Lin (t_NW, p) | Lin α over RL (t_NW) |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| V16_Fam1_VG | Lin_Equal4Laws_RawExec | 2.36 | 1.75 | +0.61 | 0.77 | +1.48 (0.1388) | 0.60 | +4.2% (+2.57, p=0.0102) | -1.1% (-0.20) |
| V16_Fam1_EqWt12S | Lin_Equal4Laws_RawExec | 2.46 | 1.75 | +0.71 | 0.76 | +1.67 (0.0950) | 0.57 | +4.6% (+2.78, p=0.0056) | -1.7% (-0.30) |
| V16_Fam1_VG | Lin_WF_Ridge40_RawExec | 2.36 | 1.21 | +1.15 | 0.78 | +2.85 (0.0044) | 0.62 | +5.9% (+3.73, p=0.0002) | -7.8% (-1.76) |
| Hier2L_Unscaled_ORIG | Lin_InvCorrDD_4Pillars_RawExec | 2.14 | 1.34 | +0.80 | 0.77 | +1.91 (0.0558) | 0.59 | +3.5% (+3.07, p=0.0022) | -3.0% (-0.89) |
| Hier2L_Bal8p5_ORIG | Lin_Equal4Laws_PreStag8p5 | 2.57 | 1.75 | +0.82 | 0.81 | +2.18 (0.0290) | 0.66 | +6.6% (+3.23, p=0.0013) | -2.6% (-0.93) |
| Hier2L_Bal8p5_ORIG | Lin_InvCorrDD_4Pillars_PreStag8p5 | 2.57 | 1.47 | +1.10 | 0.80 | +2.84 (0.0046) | 0.64 | +8.0% (+3.98, p=0.0001) | -3.9% (-1.67) |
| Hier2L_Bal8p5_ORIG | Lin_WF_Ridge40_PreStag8p5 | 2.57 | 1.38 | +1.19 | 0.75 | +2.71 (0.0067) | 0.56 | +8.8% (+3.84, p=0.0001) | -3.9% (-1.38) |
| V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5 | Lin_Equal4Laws_PreStag8p5 | 2.65 | 1.75 | +0.90 | 0.83 | +2.48 (0.0133) | 0.68 | +6.7% (+3.35, p=0.0008) | -3.4% (-1.16) |
| V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5 | Lin_InvCorrDD_4Pillars_PreStag8p5 | 2.65 | 1.47 | +1.18 | 0.82 | +3.17 (0.0015) | 0.67 | +8.1% (+4.07, p=0.0001) | -4.5% (-1.89) |
| V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5 | Lin_WF_Ridge40_PreStag8p5 | 2.65 | 1.38 | +1.27 | 0.75 | +2.93 (0.0034) | 0.56 | +9.0% (+4.10, p=0.0000) | -4.5% (-1.59) |

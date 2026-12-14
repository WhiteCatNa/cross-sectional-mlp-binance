# Opt-09 Round 9: Opening the FiLM Black Box — Exact `X_odd x X_even` Interaction Rules & 4-Part MDP Policy Partition

> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. Every bilinear interaction column is strictly sign-ODD (`Odd x Even = Odd`) and cross-sectionally demeaned.

## 1. Exact 4-Part Policy Weight Variance Partition (Linear vs FiLM Interactions vs MDP Memory)

| Model | S1: Lin7 R² | S2: +FiLM R² | ΔR²(FiLM) | S3: All40+FiLM | S4: +MDP Mem R² | ΔR²(MDP Mem) | Deep Resid% | S1 Surr 1x SR | S2 FiLM Surr 1x SR | Lag-1 β |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V16_Fam1 | 0.371 | 0.440 | +0.069 | 0.600 | 0.995 | +0.395 | 0.5% | 1.29 | 1.12 | 0.974 |
| V16_Fam2_BasisOnly | 0.187 | 0.262 | +0.075 | 0.478 | 0.988 | +0.510 | 1.2% | -0.25 | -0.53 | 0.958 |
| V15_Fam1 | 0.365 | 0.432 | +0.067 | 0.558 | 0.993 | +0.434 | 0.7% | 1.24 | 0.97 | 0.969 |
| Hier2L_Bal8p5_ORIG | 0.500 | 0.576 | +0.076 | 0.712 | 0.995 | +0.283 | 0.5% | 1.37 | 1.02 | 0.975 |
| V17_Champ_StrictC0_Bal8p5 | 0.500 | 0.574 | +0.073 | 0.711 | 0.995 | +0.284 | 0.5% | 1.37 | 1.01 | 0.976 |

## 2. Human-Readable FiLM Conditioning Rules Discovered (`Top 6 X_odd x X_even Standardized Betas`)

- **`V16_Fam1`**: Top Even Drivers = `[('E_LIQ_RANK', 0.1809), ('E_FUND_ABS', 0.1496), ('E_DISP_MOM', 0.1214), ('E_VOL_ABS', 0.0971)]` | Top 6 Interactions = `[('S_BASIS__x__E_LIQ_RANK', 0.1187), ('S_CROWD__x__E_FUND_ABS', -0.1145), ('S_CROWD__x__E_DISP_MOM', 0.0971), ('S_MOM21D__x__E_LIQ_RANK', 0.0883), ('S_CARRY28D__x__E_LIQ_RANK', -0.0707), ('S_BASIS__x__E_VOL_ABS', -0.065)]`.
- **`V16_Fam2_BasisOnly`**: Top Even Drivers = `[('E_LIQ_RANK', 0.2427), ('E_VOL_ABS', 0.1528), ('E_FUND_ABS', 0.0958), ('E_VOL_RATIO', 0.0627)]` | Top 6 Interactions = `[('S_CARRY__x__E_LIQ_RANK', -0.1475), ('S_BASIS__x__E_LIQ_RANK', 0.1454), ('S_CARRY__x__E_VOL_ABS', 0.1134), ('S_CARRY28D__x__E_LIQ_RANK', -0.1071), ('S_BASIS__x__E_FUND_ABS', -0.0739), ('S_CARRY28D__x__E_VOL_ABS', 0.0654)]`.
- **`V17_Champ_StrictC0_Bal8p5`**: Top Even Drivers = `[('E_LIQ_RANK', 0.1735), ('E_VOL_ABS', 0.1216), ('E_FUND_ABS', 0.1181), ('E_DISP_MOM', 0.0958)]` | Top 6 Interactions = `[('S_BASIS__x__E_LIQ_RANK', 0.1228), ('S_BASIS__x__E_VOL_ABS', -0.0872), ('S_CROWD__x__E_FUND_ABS', -0.0792), ('S_CARRY28D__x__E_VOL_ABS', 0.0777), ('S_MOM21D__x__E_LIQ_RANK', 0.075), ('S_CARRY__x__E_LIQ_RANK', -0.0722)]`.

## 3. Liquidity-Tier Attribution (`MegaCap 6` vs `MidCap 10`) & Conditional Vol / Funding Regime Spanning

| Model | MegaCap6 1x SR (PnL%, Share%) | MidCap10 1x SR (PnL%, Share%) | HiVol SR (α t) | LoVol SR (α t) | HiFund SR (α t) | CalmFund SR (α t) |
|---|---|---|---|---|---|---|
| V16_Fam1 | 1.45 (+15.1%, 41%) | 0.94 (+11.2%, 59%) | 2.31 (+1.80) | 2.40 (+0.09) | 2.57 (+1.44) | 2.14 (+1.30) |
| V16_Fam2_BasisOnly | -0.27 (-3.0%, 40%) | 1.53 (+19.9%, 60%) | 1.74 (+1.33) | 1.69 (-0.49) | 1.56 (+0.34) | 1.91 (+0.64) |
| V15_Fam1 | 0.76 (+8.6%, 40%) | 1.33 (+17.2%, 60%) | 2.46 (+2.24) | 2.04 (-0.91) | 2.44 (+1.54) | 2.04 (+0.29) |
| Hier2L_Bal8p5_ORIG | 1.51 (+17.0%, 37%) | 1.56 (+22.4%, 63%) | 2.63 (+2.42) | 2.51 (+0.41) | 2.73 (+1.99) | 2.40 (+1.15) |
| V17_Champ_StrictC0_Bal8p5 | 1.64 (+18.2%, 37%) | 1.50 (+21.1%, 63%) | 2.47 (+2.00) | 2.84 (+0.85) | 2.62 (+1.73) | 2.70 (+1.62) |

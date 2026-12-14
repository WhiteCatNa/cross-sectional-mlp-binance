# Opt-08 Round 6 Summary — Quad-Agent Kurtosis-Safe v2.2 Stack (`Opt-09` V17 + `Opt-07` R2 + `Opt-02` v2.2 + `Opt-08`) & `$321M` Institutional POV-Guarded Execution

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Agent**: `Opt-08` (`Execution Microstructure, Friction & Turnover Optimizer`)  
> **Scope**: Frozen `<= 2026-09-01` Binance Perpetual bundles ONLY (`u16_binance_4h_bundle.npz`, `u16_binance_1h_bundle.npz`), read-only sibling `Opt-02` v2.2 / `Opt-07` R1–R2 / `Opt-09` V17 artifacts.  
> **Supervisor 1 P2 Compliance**: (1) Locked uniform configs (`LOCKED_UNIFORM_R3_CFG` + frozen `Opt-02` `ModeAV2Config()` v2.2 defaults + `LOCKED_ADAPTIVE_TWAP_PORT_CFG`, ZERO per-model tuning); (2) Updated lab-wide cumulative DSR ledger to **`N_eff=210, N_nominal=390`** (strictly exceeding `Opt-10` Round 4's `191 / 348`, Newey-West HAC lag=6 on 4h UTC compounded returns).  
> **Code, Tests & Deliverables**: `adv_liquidity_cap.py`, `test_adv_liquidity_cap.py`, `run_round6.py`, `ROUND_6_REPORT.json`, updated `INTEGRATION_BLUEPRINT.md`, `candidates_r6_v22_adv/` (`15` verified Strict-Pass `.npz` + `.sha256` + `MANIFEST.json`).

---

## 1. Executive Breakthroughs & Honest Negative Discovery

1. **`Opt-02` Round 3 (`v2.2`) 3-Pillar Brake Cures ALL 1h Kurtosis Failures (`11/11 = 100%` Strict All-8-Gate PASS!)**:
   - Replacing `Opt-02` v2.1's lagged `v6` brake with frozen `Opt-02` v2.2 (`z1_strength=0.36, sq_strength=0.50, id168_strength=0.35`, zero tuning by Opt-08) inside `run_triple_agent_1h_stack_v22` **slashed excess 4h kurtosis `K4` by `-42%..-65%` across ALL 11/11 targets** (`56.8->24.4`, `81.1->31.4`, `62.5->21.6`, `56.8->23.9`, `52.5->20.8`, `51.5->19.0`, `26.7->12.9`) while **simultaneously boosting `1x` Sharpe on 11/11 models**!
   - Every single model verified **`0.00e+00`** prefix causality, **`0.00e+00`** FP32 sign-odd, `< 1e-5` coin-perm, `MaxNet = 0.0500`, and **11/11 STRICT ALL-8-GATE PASS**.

2. **New All-Time Strictly Uniform Quad-Agent Champion (`Opt09_V17_HeavySideC0_Bal8p5` + `Opt-08` + `Opt-02` v2.2)**:
   - **Pure 4h Uniform (`Opt09_V17_HeavySideC0_Bal8p5__Opt08_R6_Uniform4h`)**: **`1x=+2.737 / 2x=+2.612 / 3x=+2.487 / BE=22.9x / TO=14.6x / Calm=5.51 / JA26=+0.77 / K4=37.4 [STRICT-PASS]`** (beats `Opt-09` base `2x +2.518 -> +2.612` while cutting TO `-36.8%`!).
   - **1h Quad-Agent Uniform (`Opt09_V17_HeavySideC0_Bal8p5__QuadStack_v22_1h`)**: **`1x=+2.931 / 2x=+2.757 / 3x=+2.583 / BE=17.9x / MDD=-2.63% / Calm=5.55 / TO=19.0x / exTRX=+2.51 / XRP=-1.85% / Bear=+3.04 / +C=14/16 / JA26=+1.15 / K4=24.4 / HAC-DSR(390)=0.947 / Split-AC Ceil2=$186.4M [STRICT-PASS]`**!
   - **1h Institutional POV-Guarded (`Opt09_V17_HeavySideC0_Bal8p5__Inst_v22_AdapTWAP_POV100`)**:
     - **`1x=+2.942 (VIP3 +3.016 / VIP0 +2.901) / 2x=+2.771 / 3x=+2.600 / BE=18.2x / MDD=-2.67% / Calm=5.48 / TO=19.0x / exTRX=+2.52 / Bear=+3.07 / JA26=+1.25 / K4=24.6 / HAC-DSR(390)=0.948`**!
     - **Honest Split-AC Capacity (`Y_temp=0.45 + Y_perm=0.25`)**: `$50M=+2.58`, `$100M=+2.42`, `$150M=+2.30`, `$200M=+2.20`, **`SR>=2.0` Ceiling = `$321.6M`** (`SR>=1.5`: **`$748.0M`**; Bar-Level AC `SR>=2.0`: **`$457.4M`**) — with **Peak 1h Participation @ `$100M` slashed from `601.6% -> 100.0%`**!!

3. **Zero-Cherry-Pick All-40F PreReg Also Hits New Highs Under v2.2**:
   - `Opt07_R2_PreReg40F_LowTO_Apex__NoDT__QuadStack_v22_1h`: **`1x=+2.932 (VIP3 +3.040) / 2x=+2.680 / 3x=+2.427 / MDD=-2.71% / Calm=5.31 / exTRX=+2.57 / Bear=+2.84 / JA26=+0.57 / K4=19.6 / HAC(390)=0.936 [STRICT-PASS]`** (`+AdapTWAP+POV100`: Split-AC Ceil2 **`$128.5M`**, `MaxP@100M 668.9% -> 138.9%`).
   - `Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__QuadStack_v22_1h` (Strictly Uniform): **`1x=+2.814 (VIP3 +2.910) / 2x=+2.589 / 3x=+2.364 / MDD=-2.64% / Calm=4.60 / JA26=+1.02 / K4=16.7 / HAC(390)=0.909 [STRICT-PASS]`**.
   - `Opt07_R1_Hier2L_UltraLowKurt_Bal__QuadStack_v22_1h`: **`1x=+2.816 / 2x=+2.576 / Calm=5.03 / JA26=+0.73 / K4=12.9`** (lowest 4h excess kurtosis in the entire lab!).

4. **Brutally Honest Negative Finding — Why Bar-by-Bar ADV Position Clipping (`ADVCap50`) Fails vs Flow-Level POV Guard (`EmergPOV100`)**:
   - Clipping 4h position weights bar-by-bar against noisy trailing volume (`|w_i| <= 0.50 * V_4h_eff / $100M`, profile `C_ADVCap50_V22_AdapTWAP_NEG`) **collapsed `1x` Sharpe by `-0.31..-0.38` and Split-AC ceiling from `$122–322M -> $12–49M` on 4/4 champions**!
   - **Exact Root Cause**: (1) Spot 4h volume oscillates 2x–4x bar-by-bar, inducing massive boundary-clipping turnover churn; (2) It clipped `TRXUSDT` on `1,927–2,278` bars, amputating a major alpha contributor.
   - **Winning Alternative (`B2_V22_AdapTWAP_POV100`)**: Never rate-limit *position targets* against noisy bar-by-bar volume. Rate-limit **execution order flow** via convex `Adaptive_Port_50M` TWAP + `100%` 1h Emergency POV Guard — which adds **zero churn**, preserves `100%` of `TRXUSDT` alpha, cuts `MaxP@100M` from `553–695% -> 100–139%`, and expands honest Split-AC capacity **`+50%..+73%`**!

---

## 2. Part 1 — Quad-Agent Uniform v2.1 -> v2.2 Benchmark (`N_eff=210, N_nom=390`, Zero Tuning)

| Source Model -> QuadStack v2.2 (1h) | v2.1 1x / K4 | v2.2 0x | v2.2 1x (d, p>0) | v2.2 2x | v2.2 3x | BE | MDD% | Calm | TO | exTRX | Bear | +C | JA26 | **K4 (v2.2)** | +1h / +4h | HAC(390) | Split Ceil2 | 8-Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| **`Opt09_V17_HeavySideC0_Bal8p5`** (Unif) | +2.88 / 56.8 | +3.105 | **+2.931** (+0.046, 0.88) | **+2.757** | **+2.583** | **17.9x** | **-2.63%** | **5.55** | **19.0x** | +2.51 | **+3.04** | 14 | **+1.15** | **24.4** | 97.4% / 89.9% | **0.947** | **$186.4M** | **STRICT-PASS** |
| `Opt09_V17_HeavySideC0_Unscaled` (Unif) | +2.34 / 81.1 | +2.540 | +2.396 (+0.044, 0.84) | +2.253 | +2.109 | 17.7x | -1.43% | 4.61 | 9.1x | +2.03 | +2.75 | 14 | +0.30 | **31.4** | 94.3% / 86.5% | 0.785 | $68.1M | **STRICT-PASS** |
| **`Opt07_R2_PreReg40F_Bal_LowKurt`** (Unif) | +2.77 / 28.7 | +3.038 | **+2.814** (+0.036, 0.80) | **+2.589** | +2.364 | 13.6x | -2.64% | 4.60 | 21.3x | +2.43 | +2.71 | 13 | **+1.02** | **16.7** | 97.3% / 92.0% | 0.909 | $81.5M | **STRICT-PASS** |
| `Opt07_R2_PreReg40F_LowTO_Apex` (Unif) | +2.76 / 34.2 | +2.976 | +2.777 (+0.011, 0.60) | +2.578 | +2.378 | 15.0x | -3.01% | 4.06 | 19.4x | +2.40 | +2.72 | 12 | +0.98 | **19.5** | 96.9% / 90.4% | 0.898 | $96.1M | **STRICT-PASS** |
| `Opt07_R2_Hier2L_PostHS_GARCH_Bal` (Unif) | +2.71 / 62.5 | +2.970 | +2.785 (+0.061, 0.91) | **+2.599** | **+2.414** | 16.1x | -2.77% | 5.22 | 21.0x | +2.37 | +2.63 | 14 | +0.90 | **21.6** | 97.1% / 90.0% | 0.914 | $112.6M | **STRICT-PASS** |
| `Opt07_R2_PreReg40F_EqSeed_Unscaled` (Unif) | +2.58 / 56.8 | +2.819 | +2.656 (+0.050, 0.86) | +2.494 | +2.331 | 17.4x | **-1.25%** | 4.93 | **8.7x** | +2.27 | +2.72 | 13 | +0.40 | **23.9** | 95.2% / 86.7% | 0.874 | $149.9M | **STRICT-PASS** |
| `Opt07_R1_Hier2L_UltraLowKurt_Bal` (Unif) | +2.76 / 26.7 | +3.055 | **+2.816** (+0.045, 0.87) | +2.576 | +2.335 | 12.8x | -2.72% | 5.03 | 25.4x | +2.44 | +2.46 | 14 | +0.73 | **12.9** | 99.4% / 92.9% | **0.928** | $68.8M | **STRICT-PASS** |
| `V16_Hier2L_Balanced_8p5` (Unif) | +2.66 / 52.5 | +2.910 | +2.731 (+0.059, 0.92) | +2.552 | +2.372 | 16.3x | **-2.55%** | 5.36 | 19.7x | +2.33 | +2.64 | 14 | +0.76 | **20.8** | 97.5% / 90.0% | 0.896 | $107.2M | **STRICT-PASS** |
| `V16_Hier2L_Growth_12p0` (Unif) | +2.67 / 51.5 | +2.927 | +2.739 (+0.063, 0.92) | +2.551 | +2.363 | 15.6x | -3.57% | 5.32 | 27.9x | +2.33 | +2.69 | 14 | +0.81 | **19.0** | 97.4% / 90.8% | 0.902 | $78.7M | **STRICT-PASS** |
| **`Opt07_R2_PreReg40F_LowTO_Apex__NoDT`** | +2.91 / 34.5 | **+3.183** | **+2.932** (+0.018, 0.67) | **+2.680** | **+2.427** | 12.7x | -2.71% | **5.31** | 26.9x | **+2.57** | +2.84 | 13 | +0.57 | **19.6** | 96.6% / 89.2% | **0.936** | $82.2M | **STRICT-PASS** |
| `Opt09_V17_HeavySideC0_Bal8p5__NoDT` | +2.83 / 42.4 | +3.100 | +2.868 (+0.028, 0.77) | +2.636 | +2.403 | 13.4x | -2.81% | **5.61** | 27.8x | +2.45 | +2.82 | 14 | +1.02 | **19.9** | 98.6% / 90.6% | 0.938 | $94.7M | **STRICT-PASS** |

---

## 3. Part 2 — Institutional `$50M–$200M` Execution Matrix (`AdapTWAP + POV100` vs Negative `ADVCap50`)

| Champion -> Profile | 1x | 2x | 3x | Calm | JA26 | K4 | SplitAC `$50M` | `$100M` | `$150M` | `$200M` | **Split Ceil `SR>=2.0`** | Split `SR>=1.5` | Bar Ceil `SR>=2.0` | **MaxP @ `$100M`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Opt09_V17_Bal8p5` (Unif)** -> `A_OneShot` | +2.931 | +2.757 | +2.583 | 5.55 | +1.15 | 24.4 | +2.46 | +2.25 | +2.10 | +1.97 | $186.4M | $435.8M | $185.7M | 601.6% |
| -> `B_AdapTWAP` | +2.944 | +2.773 | — | 5.49 | +1.25 | 24.6 | +2.57 | +2.42 | +2.30 | +2.19 | $314.7M | — | $442.4M | 376.3% |
| -> **`B2_AdapTWAP_POV100` (WIN)** | **+2.942** | **+2.771** | **+2.600** | **5.48** | **+1.25** | **24.6** | **+2.58** | **+2.42** | **+2.30** | **+2.20** | **$321.6M (+73%)** | **$748.0M** | **$457.4M** | **100.0%** |
| -> `C_ADVCap50_NEG` (Honest Fail) | +2.592 | +2.336 | — | 5.30 | +1.39 | 27.0 | +2.00 | +1.74 | +1.55 | +1.39 | $49.3M | — | $75.5M | 245.2% |
| **`Opt07_R2_LowTO_Apex__NoDT`** -> `A_OneShot` | +2.932 | +2.680 | +2.427 | 5.31 | +0.57 | 19.6 | +2.21 | +1.90 | +1.67 | +1.47 | $82.2M | $191.4M | $81.7M | 668.9% |
| -> **`B2_AdapTWAP_POV100` (WIN)** | **+2.896** | **+2.649** | **+2.402** | **5.24** | +0.54 | **19.7** | **+2.34** | **+2.11** | **+1.93** | **+1.77** | **$128.5M (+56%)** | **$308.4M** | **$183.2M** | **138.9%** |
| -> `C_ADVCap50_NEG` (Honest Fail) | +2.550 | +2.114 | — | 3.99 | -0.17 | 21.2 | +1.39 | +0.90 | +0.53 | +0.21 | $11.7M | — | $17.5M | 587.4% |
| **`Opt07_R2_Bal_LowKurt` (Unif)** -> `A_OneShot` | +2.814 | +2.589 | +2.364 | 4.60 | +1.02 | 16.7 | +2.18 | +1.91 | +1.70 | +1.53 | $81.5M | $209.1M | $81.0M | 552.5% |
| -> **`B2_AdapTWAP_POV100` (WIN)** | **+2.780** | **+2.560** | **+2.340** | 4.53 | **+0.98** | **16.7** | **+2.29** | **+2.07** | **+1.91** | **+1.78** | **$121.9M (+50%)** | **$323.9M** | **$168.4M** | **124.9%** |
| **`V16_Hier2L_Balanced_8p5` (Unif)** -> `A_OneShot` | +2.731 | +2.552 | +2.372 | 5.36 | +0.76 | 20.8 | +2.24 | +2.03 | +1.86 | +1.73 | $107.2M | $299.2M | $106.8M | 695.2% |
| -> **`B2_AdapTWAP_POV100` (WIN)** | **+2.736** | **+2.561** | **+2.385** | **5.24** | **+0.82** | **21.3** | **+2.36** | **+2.20** | **+2.07** | **+1.97** | **$183.4M (+71%)** | **$510.9M** | **$260.6M** | **100.0%** |

---

## 4. Part 3 — Live Binance Operational Stress on Top Round 6 Quad-Agent Champions

| Champion (1h Live Execution) | VIP3 (2.2bp) | VIP1 (4bp) | VIP0 (5bp) | Worst 6x8h Crash Blackout | MC 24h Outage P05 | 85% Partial Fill | `$50k` (`$20` min-lot) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Opt09_V17_Bal8p5__Inst_v22_AdapTWAP_POV100`** | **+3.016** | **+2.942** | **+2.901** | **+2.941 (100.0%)** | **+2.873** | **+2.929** | **+2.938** |
| `Opt09_V17_Bal8p5__Uniform_v22` | +3.007 | +2.931 | +2.891 | +2.931 (100.0%) | +2.869 | +2.925 | +2.927 |
| **`Opt07_R2_PreReg40F_LowTO_Apex__NoDT__v22`** | **+3.040** | **+2.932** | +2.873 | +2.932 (100.0%) | +2.862 | +2.918 | +2.928 |
| `Opt07_R2_PreReg40F_Bal_LowKurt__v22` | +2.910 | +2.814 | +2.762 | +2.814 (100.0%) | +2.750 | +2.811 | +2.814 |

---

## 5. Verification & Round 7 Plan

- **Verification**: `pytest -q` **25/25 PASS**, `GREP_CLEAN` verified, `15` verified Strict-Pass `.npz` files in `candidates_r6_v22_adv/` (`MANIFEST.json` + `.sha256`).
- **Round 7 Focus**:
  1. **Cross-Agent Ensemble Execution Stress & Parameter-Plateau Audit of `B2_V22_AdapTWAP_POV100`**: Run a 3x3 sensitivity plateau check on `Adaptive_Port` triggers (`part_k2 x part_k4`) and `emerg_max_1h_part in {0.50, 0.75, 1.00, 1.50}` + test a strictly causal **50/50 Orthogonal Meta-Portfolio** combining our #1 Deep-RL `Opt09_V17_Bal8p5` (`QuadStack v2.2`) + #1 Zero-Cherry-Pick All-40F `Opt07_R2_PreReg40F_Bal_LowKurt` (`QuadStack v2.2`) to verify whether blending BOTH architectures pushes `1x > +3.00, 2x > +2.80, Calmar > 5.8, K4 < 18, Split-AC Ceiling > $300M` with zero added parameters!
  2. **Adverse Microstructure / Funding-Shock & Spread-Widening Stress Test**: Simulate 2x/3x funding-rate spikes, asymmetric bid-ask spread expansion during top-5% volatility regimes, and multi-exchange tick latency (`+1m/+5m/+15m/+60m`) on our Round 6 Quad-Agent champions!

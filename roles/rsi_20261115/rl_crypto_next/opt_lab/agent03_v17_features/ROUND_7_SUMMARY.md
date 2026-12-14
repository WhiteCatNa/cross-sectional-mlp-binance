# Opt-03 Round 7 Summary — Spectral Graph-Laplacian, ZCA-Whitened & Eigenvector-Centrality Network Physics Lab

**Agent**: `Opt-03 (V17 Orthogonal Market-Physics & Alpha Feature Lab)`  
**Scope**: Strictly pre-`2026-09-01` frozen `u16` & `u60` 4h bundles + frozen V16 OOS checkpoints (zero blind-lockbox access, zero bundle SHA change, zero local RL training).  
**Cumulative Scan**: **129 4h candidates + 12 cross-frequency (`1h -> 4h`) candidates scanned**; **`34/34` (100.0%)** consecutive strictly pre-2024 Train-passed laws positive on untouched `2024-01..2026-08` OOS across Rounds 3–7!

---

## 1. Executive Conclusion (Anti-Bloat Scientific Verdict)

1. **All 15 Spectral Odd + 2 Spectral Even candidates pass `0.00e+00` exact invariants across ALL 4 bundle regimes** (`u16`, `u60_slice`, `noBTC_ref`, `noBTC_none`): `caus=0.00e+00`, `odd=0.00e+00`, `even=0.00e+00`, `perm=0.00e+00`, `dead=0.00e+00` (using basis-independent `V @ diag(lam^{-1/2}) @ V.T` ZCA whitening, normalized Graph Laplacian `L_sym = I - D^{-1/2} W D^{-1/2}`, and deterministic 5-step power-iteration eigenvector centrality).
2. **7/7 (100.0%) Train-passed spectral laws are positive on untouched OOS at `1x`, `2x`, and `3x` on BOTH `u16` and `u60`**:
   - Standouts: `F16_cent_neut_basis168` (`u16 1x/2x/3x = +1.70/+1.60/+1.49`, `BE=17.1x`, `OOS h9 IC=+0.0637 (t=5.81)`, `u60 +1.24/+1.15`), `F17_zca_core_m_es_168` (`u16 +1.37/+1.25/+1.12`, `BE=11.9x`, `Bear=+1.89`, `JA=+2.90`, `u60 +0.91/+0.76`, `corr(F1)=+0.04, corr(Hier)=+0.04`), `F17_zca_wyckoff_168_om42` (`u16 +1.33/+1.12`, `u60 +1.57/+1.34`), and `F18_lap_hp_smj_84` (`u16 +1.32/+1.10`, `Bear=+2.10`, `JA=+2.82`, `u60 +1.01/+0.71`).
3. **Production Engineering Verdict — KEEP `V17_R4` FROZEN (`67` odd / `42` even), DO NOT BLOAT WITH `O(T * N^3)` `eigh`!**
   - **Pairwise Redundancy**: Spectral ZCA / Graph-Laplacian / Centrality laws have `0.79–0.93` OOS return correlation with our `50x` faster `O(T * N)` EW-beta residual laws (`V17_R4`).
   - **Standalone vs Grand Apex Proof**: Blending `V17_R4_NonBas7` 50/50 with `R7_Spec_NonBas5` gives only a noisy, non-significant standalone nudge (`u16 +1.36 -> +1.42`, `P=60.2%`; `u60 +1.35 -> +1.42`, `P=64.8%`), while `V17_R4_13Law` strictly beats `V17_R4 + R7_All7` (`u16 +1.85` vs `+1.73`, `u60 +2.07` vs `+1.92`). Crucially, across **ALL 6 Grand Apex V7–V16 ensembles (`6/6`)**, pure `V17_R4_NonBas7` **unanimously outperforms** both `R7_Spec_NonBas5` and `NB7+R7NB5` because `O(T * N)` EW-beta residuals stay much closer to orthogonal (`corr(F1)=+0.09`, `corr(Hier)=+0.07`, `JA=+4.66`) than ZCA/Laplacian (`corr(F1)=+0.28`, `corr(Hier)=+0.24`, `JA=+2.90`).
   - **Eigenvalue Entropy Equivalence Proof**: Exact full-spectrum `eigvalsh` Shannon entropy (`E7_eig_entropy`) has **`r = -0.995` (Train) / `-0.996` (OOS)** ($R^2 = 0.992$) with our existing lightweight `O(T * N)` `v17_e_pc1_absorb` (`ch 37`)! Our `ch 37` already captures `99.2%` of the full correlation-matrix spectral entropy without eigendecomposition.
   - **Notable Research Gate**: Fast 5-step power-iteration `E7_cent_dispersion` (`corr = -0.514` OOS vs `ch 37`) cleanly separates both `V16_Fam1` (`+2.47 -> +3.12`) and `V16_Fam2` (`+1.46 -> +3.53`, `+2.07` spread) with matching Train sign (`TR Mom -0.39 -> +2.24`, `TR Bas +0.99 -> +1.96`), logged as an optional research gate without altering the frozen `42`-ch V17 contract.

---

## 2. Exact Invariant Verification (`discover_round7_spectral.py`)

| Bundle Regime | `all_pass` | `caus_err` | `odd_err` | `even_err` | `perm_err` | `dead_err` |
|---|:---:|---:|---:|---:|---:|---:|
| `u16` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `u60_slice` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `noBTC_ref` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `noBTC_none` | `True` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |

---

## 3. All 7 Strictly Pre-2024 Train-Passed Spectral Laws — Untouched OOS Verification (`2024-01..2026-08`)

*(All 8 Train-rejected spectral candidates — including `F16_cent_weighted_basis42` & `F18_lap_basis_disloc_e42` rejected by `trV15 >= 0.78`, plus `F16_periph_*`, `F17_zca_jump_asym_84`, `F17_zca_smooth_m_jmp_84`, `F17_zca_minus_ew168`, `F18_lap_lp_minus_hp_84` — were mechanically excluded pre-2024 with zero OOS peeking.)*

| Tier | Law (Train-Locked Sign) | Train `u16 / u60` 1x (yrs) | `u16` OOS `1x/2x/3x` | BE | Bear | JulAug26 | exTRX | `u60` OOS `1x/2x` | `cF1` | `cNB7` | `cHier` | `dSR(F1)` |
|:---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **A** | `F16_cent_neut_basis168 (-1)` | `+1.43/+1.23` (`3/3`) | **`+1.70/+1.60/+1.49`** | **17.1x** | `+1.09` | `+1.27` | `+1.51` | `+1.24/+1.15` | `+0.29` | `+0.30` | `+0.41` | `+0.140` |
| **A** | `F17_zca_wyckoff_168_om42 (+1)` | `+1.56/+2.26` (`3/3`) | `+1.33/+1.12/+0.91` | `7.3x` | `+1.04` | `+2.55` | `+1.09` | **`+1.57/+1.34`** | `+0.27` | `+0.77` | `+0.24` | `+0.087` |
| **B** | `F17_zca_core_m_es_168 (+1)` | `-0.15/+1.24` (`2/3`) | **`+1.37/+1.25/+1.12`** | **11.9x** | **`+1.89`** | **`+2.90`** | `+1.25` | `+0.91/+0.76` | **`+0.04`** | `+0.76` | **`+0.04`** | **`+0.186`** |
| **A** | `F17_zca_jensen_168_om42 (+1)` | `+1.28/+1.81` (`3/3`) | `+1.03/+0.85/+0.66` | `6.6x` | `+1.40` | `+2.16` | `+0.73` | `+1.02/+0.80` | `+0.28` | `+0.60` | `+0.25` | `+0.031` |
| **A** | `F18_lap_basis_fip_168 (-1)` | `+1.52/+1.22` (`3/3`) | `+0.97/+0.90/+0.83` | `14.5x` | `+0.62` | `-0.58` | `+0.57` | `+1.07/+0.98` | `+0.46` | `+0.23` | `+0.53` | `-0.042` |
| **B** | `F18_lap_hp_smj_84 (+1)` | `+0.15/+0.70` (`2/3`) | `+1.32/+1.10/+0.88` | `7.0x` | **`+2.10`** | **`+2.82`** | `+1.30` | `+1.01/+0.71` | `+0.27` | `+0.52` | `+0.23` | `+0.084` |
| **A** | `F18_lap_hp_jensen_168 (+1)` | `+1.41/+2.02` (`3/3`) | `+1.13/+0.93/+0.74` | `6.7x` | `+1.27` | `+2.45` | `+0.85` | `+0.72/+0.50` | `+0.31` | `+0.57` | `+0.26` | `+0.039` |

*(Note on strict Train-lock discipline: `F17_zca_core_m_es_168` outperforms `v17_core_minus_es_168` on OOS (`+1.37/+0.91` vs `+1.25/+0.60`), but LOST on pre-2024 Train (`-0.15/+1.24` vs `+0.39/+1.66`), so we strictly refuse to swap it post-hoc!)*

---

## 4. Head-to-Head, Composites & 6-Ensemble Grand Apex Bootstrap (`run_round7_benchmark.py`)

### 4a. Composites & Lag Retention (`reb=24h` & `reb=48h`)

| Composite (Train-Locked) | Train `u16/u60` | `u16` (24h) `1x/2x/3x` | `u16` MDD / JA | `u60` (24h) `1x/2x` | `u16/u60` (48h) `1x` | Lag `+24h/+48h` | `corr(F1)` |
|---|---:|---|---:|---:|---:|---:|---:|
| **`V17_R4_13Law` (Production)** | `+1.39/+2.71` | **`+1.85/+1.71/+1.58`** | **`-6.45% / +4.84`** | **`+2.07/+1.91`** | **`+1.92 / +2.18`** | `101% / 102%` | `+0.35` |
| **`V17_R4_NonBas7` (Production)** | `+0.52/+2.14` | `+1.36/+1.20/+1.05` | `-10.55% / +4.66` | `+1.35/+1.16` | `+1.42 / +1.44` | **`110% / 121%`** | **`+0.09`** |
| `R7_Spec_All7` | `+1.41/+2.20` | `+1.62/+1.50/+1.37` | `-8.84% / +2.22` | `+1.72/+1.56` | `+1.64 / +1.81` | `97% / 95%` | `+0.38` |
| `R7_Spec_NonBas5` | `+1.00/+2.03` | `+1.44/+1.29/+1.13` | `-11.30% / +2.90` | `+1.33/+1.14` | `+1.45 / +1.43` | `96% / 95%` | `+0.28` |
| `V17_R4 + R7_All7 (50/50)` | `+1.43/+2.48` | `+1.73/+1.61/+1.49` | `-7.86% / +3.32` | `+1.92/+1.77` | `+1.77 / +2.03` | `99% / 100%` | `+0.38` |
| `V17_NB7 + R7_NB5 (50/50)` | `+0.69/+2.17` | `+1.42/+1.27/+1.13` | `-10.70% / +3.77` | `+1.42/+1.23` | `+1.46 / +1.52` | `102% / 108%` | `+0.20` |

### 4b. Grand Apex 6-Ensemble Sweep (`+15%` vol-matched `0.35x`, 42-bar Block Bootstrap `B=2000`)

| Grand Apex Baseline | Base `1x/2x` | `+15% V17_NB7` | `+15% R7_Spec_NB5` (`c`, `P`) | `+15% Combo` (vs Base `P`, vs `NB7` `dSR / P`) |
|---|---:|---:|---:|---:|
| `V16_Fam1` | `+2.34/+2.10` | **`+2.53/+2.29`** | `+2.47/+2.24` (`+0.28`, `91.0%`) | `+2.50/+2.26` (`95.3%`, `-0.033 / 21.5%`) |
| `V16_WtEns_48S` | `+2.33/+1.97` | **`+2.55/+2.21`** | `+2.48/+2.15` (`+0.29`, `88.1%`) | `+2.51/+2.18` (`93.5%`, `-0.045 / 21.8%`) |
| `V13toV16_PureNext` | `+2.21/+1.90` | **`+2.45/+2.14`** | `+2.37/+2.08` (`+0.27`, `91.5%`) | `+2.41/+2.11` (`96.5%`, `-0.044 / 20.2%`) |
| `V7toV16_PreReg_40F` | `+2.00/+1.85` | **`+2.23/+2.08`** | `+2.22/+2.06` (`+0.16`, `96.5%`) | `+2.23/+2.07` (`98.2%`, `-0.007 / 44.8%`) |
| **`V7toV16_Hier2L_8p5`** | `+2.61/+2.43` | **`+2.75/+2.56`** | `+2.71/+2.52` (`+0.24`, `91.0%`) | `+2.73/+2.54` (`96.2%`, `-0.022 / 24.9%`) |
| `V7toV16_Stag12_8p5` | `+2.40/+2.25` | **`+2.53/+2.38`** | `+2.50/+2.34` (`+0.27`, `91.5%`) | `+2.51/+2.36` (`96.2%`, `-0.019 / 27.1%`) |

### 4c. Sign-Even Spectral Regime Gates vs Existing `v17_e_pc1_absorb` (`ch 37`)

| Sign-Even Gate | Corr vs `ch 37` (TR / OOS) | Train Basis `[Lo, Hi]` | OOS `V16_Fam1` `[Lo, Hi]` | OOS `V16_Fam2` `[Lo, Hi]` (Spread) |
|---|---:|---:|---:|---:|
| `v17_e_pc1_absorb` (`ch 37`, `O(TN)`) | `1.000 / 1.000` | `[+2.16, +0.82]` | `[+2.44, +2.79]` | `[+2.61, +0.25]` (`-2.36`) |
| `E7_eig_entropy` (`eigvalsh`, `O(TN^3)`) | **`-0.995 / -0.996`** | `[+0.47, +2.12]` | `[+2.91, +2.74]` | `[+0.41, +3.05]` (`+2.63`) |
| `E7_cent_dispersion` (5-step power iter) | `-0.729 / -0.514` | `[+0.99, +1.96]` | `[+2.47, +3.12]` | `[+1.46, +3.53]` (`+2.07`) |

---

## 5. Artifacts Produced in Round 7
- `discover_round7_spectral.py`: 15 spectral odd + 2 spectral even candidates (`F16_CENTRALITY`, `F17_ZCA_PHYSICS`, `F18_GRAPH_LAPLACIAN`, `E7_SPECTRAL_GATES`) + 4-regime invariant audit + strict pre-2024 Train lock.
- `run_round7_benchmark.py`: Pairwise EW-Beta vs Spectral head-to-head, `reb=24h/48h`, `+24h/+48h` lag retention, 6-ensemble Grand Apex 42-bar block bootstrap (`B=2000`), and `E7` vs `ch 37` gate audit.
- `ROUND_7_REPORT.json` & `ROUND_7_BENCHMARK.json`: Complete reproducible numerical records.
- Production `v17_physics_features.py` (`67` odd / `42` even) and `v17_actor_blueprint.py` kept **clean, lean, and frozen** (`pytest 7/7 PASSED`).

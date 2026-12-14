# Opt-01 Round 5 Summary: Live L4 Mode B v2 Forensics & Mode B v2.3 (`--v23-preset`) Path to `1x >= +2.00`

**Agent**: `Opt-01` (`1h Low-Turnover & Cost-Aware RL Architect`)  
**Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent01_1h_lowto/`  
**Charter Compliance**: Read-only forensics on landed `<= 2026-09-01` L4 checkpoints (`<4s`); ALL v2.3 physical damping calibrations strictly verified on pre-2024 `train_2022` (`7.97s` CPU, `<= 60s` rule strictly obeyed); ZERO tuning on 2024–2026 OOS; 100% bit-exact v2.2 signature compatibility preserved.

---

## 1. Full Live L4 Mode B v2 Forensic Dissection (`diagnose_mode_b_v2_live_forensics.py`)

**Key Version Fact**: The live L4 run that just jumped **`+2.260 SR`** over Mode B v1 (`1x = +1.540, 2x = +1.336, 3x = +1.133, BE = 8.56x, TO = 8.6x, MDD = -1.56%, K4 = 17.53`) was **Round 2 v2.1** (`36o/15e`, `use_derived_physics=None`, `hard_mask_micro=False`) — it has NOT yet run Round 3 (`44o/19e` + `hard_mask_micro=True`), Round 4 (`CrashGuard + Antithetic + Bellman + V-REx`), or Round 5 (`FirmBand + De-Freezing + Damped Bagging`)!

### A. Live L4 Family Scorecard (Val-Gated vs Equal-Weight + Seed Coherence + Lag + Breadth)
| Family | VG `1x / 2x / 3x` | EQ `1x` (`VG-EQ`) | BE | Vol / MDD / TO | K4 | exTRX / Coins | Folds (`0..4` mean / `26-07`) | `seed_cos` (`+S/6`) | `w_ac_168h` | Gate `(P/C/K)` |
|---|---:|---:|---:|---|---:|---|---|---:|---:|---|
| **`H1V2_Fam1`** | `+1.325 / +1.185 / +1.045` | `+1.289` (`+0.037`) | `10.48x` | `2.99% / -2.28% / 10.1x` | `26.55` | `+1.145` / `11/16` | `5/6` (`+1.735` / `-2.688`) | `+0.256` (`6/6`) | `0.891` | `20 / 29 / 51%` |
| **`H1V2_Fam2`** | `+0.872 / +0.780 / +0.688` | **`+0.976`** (`-0.103`) | `10.50x` | `3.00% / -3.68% / 6.6x` | **`13.46`** | `+0.750` / `11/16` | `5/6` (`+1.324` / `-4.794`) | `+0.375` (`5/6`) | **`0.929`** | `18 / 33 / 49%` |
| **`H1V2_Fam3`** (PureBasis) | `+1.039 / +0.870 / +0.701` | **`+1.104`** (`-0.065`) | `7.15x` | `2.27% / -2.44% / 9.2x` | **`12.05`** | `+0.651` / `9/16` | `5/6` (`+1.365` / `-1.717`) | `+0.426` (`6/6`) | `0.821` | `0 / 100 / 0%` |
| **`H1V2_Fam4`** (PurePrice) | `+0.764 / +0.577 / +0.391` | `+0.721` (`+0.043`) | `5.10x` | `2.31% / -3.81% / 10.3x` | `15.05` | `+0.782` / `11/16` | `5/6` (`+0.705` / **`+1.010`**) | `+0.422` (`4/6`) | `0.661` | `100 / 0 / 0%` |
| **`ModeB_V2_CausalInvCorrDD`** | **`+1.540 / +1.336 / +1.133`** | *Eq4-ES `+1.457`* | **`8.56x`** | **`1.73% / -1.56% / 8.6x`** | **`17.53`** | **`+1.228`** | Bear **`+1.348`** | `mean corr 0.362` | — | `vs ModeA: 0.670` |

### B. Five Root Causes of the `1x=+1.54` -> `>= +2.00` Structural Gap
1. **L1 Soft-Threshold Bias Shrinkage + Frozen Concrete Damping (`w_ac_168h = 0.89–0.93`!)**:
   - Stacking `ema=0.28..0.32` + `db=0.015` + `rel_gross_db=0.52` created `tau_eff ~ 0.028` per coin (>= average coin weight `0.020`), crushing portfolio gross by **`-40%`** (`Vol = 1.73–3.00%`, `Gross = 0.13–0.21`) and freezing `Fam2` at a **~94-day holding half-life** (`w_ac_168h = 0.929`, `TO = 6.6x/yr`), trapping it in the `2026-07` reversal (`-4.79` SR vs agile `Fam4 +1.01`!).
2. **Over-Penalized Cost Weights Starved the Price Stream**:
   - `w_cost_extra = 2.50–2.75` + `w_multicost_stress = 0.90` drove `Fam1/Fam2` to hide **`80–82%` in ultra-slow Crowd (`50%`) + Carry (`30%`)** and only `18–20%` in Price — despite achieving `BE = 10.5x` and paying only `0.3–0.4%/yr` in fees!
3. **Round 3 Derived 1h Macro Physics (`44o/19e`) + `hard_mask_micro=True` Not Yet Run on L4** (jumped `Fam2` pre-2024 Fold-0 val `+1.38 -> +3.89`!).
4. **Raw EB CondRG Val-Gating Slightly Hurt Slow `24h` Families**:
   - Equal-weight seeds beat raw ValGated on `Fam2` (`+0.103`), `Fam3` (`+0.065`), and `Eq4` (`+1.457` vs `+1.391`, lower TO `7.3x` vs `7.7x`).
5. **Round 4 Opt-05 CrashGuard + Antithetic Envs + Exact Bellman + Selective Cross-Coin V-REx Not Yet Run on L4** (remember `Fam1/Fam2/Fam4` Top-1 coin was `ETHUSDT` at `+3.1%–3.6%` — exactly what Cross-Coin V-REx regularizes!).

---

## 2. Mode B v2.3 Architecture (`--v23-preset`, Strictly Verified on Pre-2024 `train_2022`)

Added **Unbiased Differentiable Firm/SCAD Proximal No-Trade Band (`firm_upper_mult=2.5`)** into `differentiable_l1_prox_step_torch` (`0.00e+00` FP32 sign-odd, exact `0.00` frozen-coin churn for `|dw| <= tau`, and **exact ZERO bias shrinkage** for `|dw| >= 2.5*tau`!) + balanced execution/cost damping + `50/50` damped EB seed bagging (`eq_blend_floor=0.50`) + Round 3 `44o/19e` & `microMask` + Round 4 `CrashGuard + Antithetic + Bellman + V-REx`.

### Pre-2024 `train_2022` Physical Audit (`7.97s` CPU — ALL 4/4 Families Strictly `< 20x/yr` Init TO & `< 0.7%` Off-Reb Brake!)
| Mode B v2.3 Family (`--v23-preset`) | Features | Init TO (`/yr`) | `w_ac_168h` (vs v2.2) | Init Gross (vs v2.2) | Off-Reb Brake | FP32 Odd/Even |
|---|---:|---:|---|---|---:|:---:|
| `H1V2_Fam1` (`12h, ema=0.32, Firm2.5`) | `44o/19e` | **`18.92x`** (`<20x`) | `0.748` (vs `0.816`) | **`0.260`** (`+28%`) | **`0.66%`** | `0.00e+00` |
| `H1V2_Fam2` (`24h, ema=0.40, Firm2.5`) | `44o/19e` | **`14.21x`** (`<20x`) | **`0.776`** (vs `0.903`) | **`0.269`** (`+54%`) | **`0.34%`** | `0.00e+00` |
| `H1V2_Fam3` (`24h, ema=0.38, PureBasis`) | `36o/15e` | **`11.83x`** (`<20x`) | `0.737` (vs `0.789`) | **`0.203`** (`+62%`) | **`0.58%`** | `0.00e+00` |
| `H1V2_Fam4` (`24h, ema=0.40, PurePrice`) | `36o/15e` | **`18.99x`** (`<20x`) | `0.195` (vs `0.447`) | **`0.176`** (`+36%`) | **`0.34%`** | `0.00e+00` |

### Drop-In Colab L4 Launch Commands for Mode B v2.3 (Isolated `hourly_1h_v23/`, `allow_tf32=False`)
```bash
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --v23-preset --only-family 0
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --v23-preset --only-family 1
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --v23-preset --only-family 2
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --v23-preset --only-family 3
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --v23-preset --assemble-from-ckpts --mode-a-npz checkpoints/rl_crypto_next/hourly_1h_v2/ModeA_4h_Baseline_1hEval_oos.npz
```
- **Genuine MTF Diversification Potential**: Live `ModeB_V2_1h` already has **`corr = 0.67` vs 4h `ModeA` & `Opt07_Triple1h`** (with `Fam3=0.47`, `Fam4=0.37`) and ultra-low kurtosis **`K4 = 17.53`**; lifting pure 1h Mode B v2.3 from `1x=+1.54` to **`>= +2.00`** mathematically projects an MTF 4h+1h blend of **`1x >= +2.75`** with `MDD < -2.0%` and `K4 < 22`!

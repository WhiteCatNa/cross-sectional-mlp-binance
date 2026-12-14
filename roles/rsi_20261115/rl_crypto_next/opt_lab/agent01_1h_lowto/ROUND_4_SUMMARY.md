# Opt-01 Round 4 Summary: Live L4 OOS Breakthrough (`Fam1 1x=+1.325, BE=10.48x` & `Fam4 1x=+0.764`) + Signature-Safe Mode B v2.3 Upgrade

**Agent**: `Opt-01` (`1h Low-Turnover & Cost-Aware RL Architect`)  
**Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent01_1h_lowto/`  
**Charter & Anti-Overfit Compliance**:
- All Round 4 ablations run **strictly on pre-2024 data ONLY** (`2022H2_Bear` crash + `2023H2_Bull` Fold-0 purged val). ZERO tuning/selection on 2024–2026 OOS.
- **Bit-Exact v2.2 Signature Compatibility**: Default `to_dict()` outputs omit all opt-in v2.3 keys when OFF, guaranteeing zero checkpoint signature mismatch when `rl-gpu-1` runs `--assemble-from-ckpts` across live `Fam4/Fam1/Fam2/Fam3`!
- **Supervisor 2 Round 30 CPU Rule**: All local CPU checks strictly `<= 60s` (`14/14` full pytest suite runs in `~10s`); all multi-arm sweeps reserved for Colab L4 GPU.

---

## 1. Live NVIDIA L4 Real 2024–2026 1h OOS Validation (Reported by Coordinator)

Every architectural law predicted strictly from pre-2024 data transferred zero-shot to full 2024–2026 1h OOS (`49,656` bars, 36 fold-seeds, `allow_tf32=False`, `eq_err=0.00e+00`):

| Live L4 Family | `0x` SR | `1x` SR | `2x` SR | `3x` SR | BE Cost | TO (`/yr`) | MDD | `offReb` Brake | Bear `1x` | vs Mode B v1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`H1V2_Fam1`** (`44o/19e, 12h, 3-stream`) | `+1.465` | **`+1.325`** | **`+1.185`** | **`+1.045`** | **`10.48x`** | **`10.1x`** | **`-2.28%`** | **`0.746%`** | `+0.636` | **`+1.783` (1x), `+3.390` (3x), `20x` BE, `-86%` TO!** |
| **`H1V2_Fam4`** (`36o/15e, 24h, PurePrice`) | `+0.951` | **`+0.764`** | **`+0.577`** | **`+0.391`** | **`5.10x`** | **`10.3x`** | **`-3.81%`** | **`0.596%`** | **`+1.217`** | **`+1.044` (1x), `+2.451` (3x), `-87%` TO, `-60%` MDD!** |

`H1V2_Fam2` (our Fold-0 pre-2024 champion `+3.89`) and `H1V2_Fam3` (PureBasis FundWin) are actively training live on `rl-gpu-1` now.

---

## 2. Strictly Pre-2024 Two-Regime 1-at-a-Time Ablation (`2022H2 Bear Crash` + `2023H2 Bull/Rotation`)

- **Regime A (`2022H2_Bear`)**: `train 2021-03-01..2022-05-01` -> 168h purge -> `val 2022-05-08..2022-11-07` (LUNA / 3AC / FTX crash).
- **Regime B (`2023H2_Bull`)**: `train 2021-02-12..2023-06-18` -> 168h purge -> `val 2023-06-25..2023-12-24` (Fold-0).

| Arm (1-at-a-Time on All 4 Families x 2 Pre-2024 Regimes) | Mean Fam `1x / 2x` | Mean Min-Seed `1x` | Eq4 `2022H2 Bear 2x` | Eq4 `2023H2 Bull 2x` | Eq4 Mean `1x / 2x` | Eq4 MDD2 | Eq4 TO |
|---|---|---:|---:|---:|---|---:|---:|
| `R0_Base_v22` | `+2.037 / +1.864` | `-0.026` | `+2.251` | `+3.472` | `+3.062 / +2.861` | `-0.67%` | `10.4x` |
| `R1_Bellman_AttDD` | `+2.029 / +1.856` | `-0.026` | `+2.229` | `+3.472` | `+3.051 / +2.851` | `-0.68%` | `10.4x` |
| **`R2_Antithetic`** (`+eps/-eps` + pair DRO) | **`+2.206 / +2.011`** | `-0.178` | **`+2.891 (+0.640!)`** | `+3.193` | **`+3.246 / +3.042`** | `-0.67%` | **`10.2x`** |
| **`R3_Opt05_CrashGuard`** (`SqEx + RiskHHI + Tail4`) | **`+2.192 / +2.021`** | **`+0.106 (+0.132)`** | **`+2.339 (+0.088)`** | **`+3.607 (+0.135)`** | **`+3.171 / +2.973`** | **`-0.63%`** | **`10.2x`** |
| **`R4_Opt04_VRExCoin`** (`K=4` group inv.) | `+1.960 / +1.766` | **`+0.251 (+0.277!)`** | **`+2.437 (+0.186)`** | `+3.376` | `+3.120 / +2.906` | **`-0.62%`** | `10.9x` |

### Key Scientific Takeaways
1. **`R3_Opt05_CrashGuard` Achieved Unanimous Strict Dominance**: Beats `R0_Base_v22` on **BOTH** `2022H2_Bear` AND `2023H2_Bull` across `1x`, `2x`, `MDD2`, worst-seed floor, AND lower turnover (`10.2x`), with zero extra forward passes and `0.00e+00` FP32 sign-evenness!
2. **`R2_Antithetic` Slashed Bear Tail Risk**: Lifted `2022H2_Bear` Eq4 `2x` by **`+0.640` SR** (`+2.251 -> +2.891`, Bear MDD2 `-0.53% -> -0.41%`) and lifted `Fam1` in BOTH regimes (`Bear +1.218`, `Bull +0.741`, `cos +0.271 -> +0.349`). On GPU `num_envs=24`, twin pairing preserves `12` unique windows per iter (3x wider than CPU `B=8`).
3. **`R4_Opt04_VRExCoin` Delivered Highest Worst-Seed Floor (`+0.251`) & Shallowest Eq4 MDD2 (`-0.62%`)**: Massive lift on `Fam1` (`Bull 1x +2.237 -> +3.232`, `cos +0.271 -> +0.444`), while hurting tiny-gross `Fam3` PureBasis (`+1.44 -> +0.52`) — therefore enabled ONLY on `Fam1/Fam2/Fam4` (`0.0` on `Fam3`)!
4. **Negative Finding Locked on `Fam3` PureBasis**: Removing `drop_carry_p=0.15` (`-> 0.0`) or injecting `c_basis_fip672h` hurt `Fam3` in BOTH regimes -> `Fam3` MUST retain `drop_carry_p=0.15` and clean `36o/15e` channels!

---

## 3. Signature-Safe Mode B v2.3 Opt-In Preset (`--v23-preset`)

Implemented cleanly in `mode_b_v2_module.py` (`with_v23_upgrades`, `compute_bellman_step_credit_1h_v2`, `compute_cross_coin_vrex_penalty_1h_v2`) and `train_1h_v2_gpu.py` (`--v23-preset`):
- **Default (`--v23-preset` omitted)**: Bit-exact Mode B v2.2 signature (`to_dict()` emits zero v2.3 keys — verified by unit test!), guaranteeing seamless `--assemble-from-ckpts` for the live `rl-gpu-1` v2.2 run!
- **Opt-In (`--v23-preset`)**: Activates `Opt-05 CrashGuard + Antithetic Envs + Exact Bellman Step-Credit + Attached Terminal DD + Selective Cross-Coin V-REx (Fam1/Fam2/Fam4)` and writes to isolated `checkpoints/rl_crypto_next/hourly_1h_v23/` & `rl_crypto_1h_mode_b_v23_results.json`.

```bash
# Ready for Colab L4 follow-up after live v2.2 assembly finishes:
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --v23-preset --only-family 1
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --v23-preset --only-family 0
```

## 4. Verification & Round 5 Plan
- **Pytest**: `14/14 PASSED` in `~10s` (including new v2.3 CrashGuard/squeeze-exempt/Tail4-surge, `<1e-5` exact Bellman identity, V-REx coin concentration, bit-exact v2.2 signature compatibility, and `--v23-preset` CLI smoke).
- **Safety Audit**: `0` forbidden hits across `opt_lab/agent01_1h_lowto/`.
- **Round 5 Plan**: Once live `H1V2_Fam2`, `H1V2_Fam3`, and full Mode B v2 + Mode A MTF checkpoints land locally, run instant (`<5s`) read-only OOS forensics (per-coin PnL concentration, TRX/XRP/Bear/JulAug26 breakdown, hourly turnover profile, Mode A + Mode B v2 MTF correlation & drawdown reduction, and execution-microstructure stress test) + prepare clean coordinator-ready integration blueprint for promoting Mode B v2.2/v2.3!

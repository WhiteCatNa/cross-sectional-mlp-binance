# Opt-01 Round 2 Summary — Drop-In Colab L4/T4 Mode B v2.1 Runner & Fold-0 Pre-2024 Verification

> Status: **COLAB GPU PILOT READY (`rl-gpu-2`)** — `10/10` Pytest PASSED (`7.31s`), `0.00e+00` FP32 odd/even equivariance, `< 1e-5` perm, `0.00e+00` 168-bar causal poison, Hard C0, `allow_tf32=False`, zero CUDA loop `.item()` syncs, zero forbidden references.
> Data Scope: Strictly frozen `<= 2026-09-01` 1h bundle; ALL gradient audits, warm-start/DD ablations, and 10-iter x 3-seed Fold-0 purged-val benchmarks ran strictly on **pre-2024 (`train <= 2023-06-18`, purged `val 2023-06-25..2023-12-24`)**.

## 1. Full Mode B v1 Forensics (`H1_Fam1`, `H1_Fam2`, `H1_Fam3`)

| Family (v1) | 0x SR | 1x SR | 2x SR | BE | TO/yr | Seed Cos | Non-Reb TO% | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `H1_Fam1` (6h, 3-stream) | +0.488 | -0.458 | -1.403 | 0.52x | 73.3x | 0.1425 | 20.9% | Over-traded 1h–6h noise + 43.8% brake leak |
| `H1_Fam2` (4h, basis+price) | +0.798 | -1.663 | -4.111 | 0.32x | 144.4x | 0.2123 | 8.3% | Severe 4h fee bleed; JulAug +2.78 gross alpha |
| `H1_Fam3` (12h, PurePriceTaker) | +0.609 | -0.281 | -1.171 | 0.68x | 77.2x | **0.3356** | 16.3% | **Highest coherence + Bear (+0.47) & JulAug (+1.12)!** |

## 2. Mode B v2.1 Engineering Upgrades (Integrating Opt-05 Audit + Fold-0 Ablations)

1. **Attached Trajectory Log-Equity DD/Ulcer + Deterministic 1x/2x/3x Stress + TO Budget Barrier (`compute_attached_trajectory_penalties_1h_v2`)**:
   - Calibrated via exact Fold-0 autograd (`grad_norm_r_bud = 12.82`): attached DD/Ulcer **`15.1%`** of `r_bud` (vs `0.011%` detached in v1), TO budget barrier **`17.5%`**, live active HHI (`hhi_free_frac = 0.72` -> **`0.51%`**, vs `0.00%` dead in v1), and balanced macro stream grads (`price=3.97, carry=3.33, crowd=2.27, deadzone_head=0.047, micro=0.071`).
2. **Zero-CUDA-Sync GPU Hot Loop**:
   - Eliminated ALL `.item()` CPU-GPU synchronizations inside `ModeBV2MacroMicroActor.forward`, `_inter_rebalance_emergency_brake_torch`, and `deterministic_rollout_1h_v2_actor` (pure tensor `torch.where` + device counter).
3. **Fold-0 Pre-2024 Purged-Val Warm-Start & DD Ablation (Crucial Pre-Flight Catch!)**:
   - `warm_start_steady_state = False` + `highDD(3.5/5.0)` beat `warm_start = True` by **`+0.60` val 1x SR** and **`+0.23` seed cosine** while keeping `TO = 14.4x/yr` (no 24h-stale initial portfolio mismatch with critic `buf_odd[0]`).
4. **Fam3 Destructive Interference Catch (`+3.16` Val 1x SR Swing!) + 4th Orthogonal Pillar**:
   - Mixing 2-channel `basis_only` with 9-channel `price` under Stream-RMS-Lock caused destructive sign interference (`val 1x = -2.35`).
   - Sealing **`H1V2_Fam3_PureBasis_FundWin24h_ProxL1`** (`hard_mask_price=True, hard_mask_crowd=True, carry_mode='basis_only', funding_window_only=True, reb=24h, H=96h` — exact 1h mirror of `V16_Fam2`!) swung Fold-0 purged-val 1x SR from **`-2.346 -> +0.815`** (`+3.161` SR, `TO = 10.7x/yr`!).
   - Added **`H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1`** (`hard_mask_carry=True, hard_mask_crowd=True, reb=24h, H=96h`) preserving `H1_Fam3`'s Bear/JulAug26 orthogonal alpha at `< 25x` TO!

## 3. Strictly Pre-2024 Fold-0 Purged-Val 10-Iter x 3-Seed Benchmark (`2023-06-25..2023-12-24`)

| Model (10 tiny CPU iters, d=32, 3 seeds) | Val 0x | Val 1x | Val 2x | TO/yr (Seed) | MDD 2x | Seed Cos | Off-Reb Brake% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mode B v1 (`H1_Fam1`, `H=24, reb=6h`) | +3.071 | +2.107 | +1.142 | 100.7x (141.0x) | -4.07% | +0.291 | ~34–44% |
| **[0] `H1V2_Fam1_Macro24h_ProxL1_12hReb`** | +2.059 | +1.802 | **+1.544** | **20.4x** (28.1x) | **-2.17%** | -0.043 | **0.65%** |
| **[1] `H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO`** | +1.564 | +1.385 | **+1.205** | **14.4x** (18.4x) | **-2.93%** | +0.181 | **0.60%** |
| **[2] `H1V2_Fam3_PureBasis_FundWin24h_ProxL1`** | — | **+0.815** | **+0.577** | **10.7x** | — | — | **< 0.8%** |
| **[3] `H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1`** | +2.583 | **+2.338** | **+2.092** | **25.2x** (27.3x) | **-2.56%** | **+0.820** | **0.58%** |

## 4. Drop-In Colab L4/T4 Runner (`train_1h_v2_gpu.py`) & Pilot Commands

- File: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent01_1h_lowto/train_1h_v2_gpu.py`
- Default isolated checkpoint dir: `checkpoints/rl_crypto_next/hourly_1h_v2/` (never overwrites v1!)
- Pilot priority order on `rl-gpu-2` (estimated ~8–11 min/family on L4 with `--gpu-workers 4`):
  1. `--only-family 3` (`H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1` — highest coherence `+0.820` & Bear/JulAug26 alpha!)
  2. `--only-family 0` (`H1V2_Fam1_Macro24h_ProxL1_12hReb` — full 3-stream 12h Macro+Micro anchor!)
  3. `--only-family 1` (`H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO` — ultra-low-TO `14x` 24h anchor!)
  4. `--only-family 2` (`H1V2_Fam3_PureBasis_FundWin24h_ProxL1` — sealed PureBasis pre-funding `hour%8==6`!)
  5. `--assemble-from-ckpts --mode-a-npz checkpoints/rl_crypto_next/hourly_1h/mode_a_weights/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_1h_oos.npz`

## 5. Verification
- `pytest -v opt_lab/agent01_1h_lowto/test_mode_b_v2.py opt_lab/agent01_1h_lowto/test_train_1h_v2_smoke.py`: **10/10 PASSED** (`7.31s`), fixing both Supervisor 2 P1 catches.
- Lockbox-isolation audit grep across `agent01_1h_lowto/`: **0 forbidden references**.

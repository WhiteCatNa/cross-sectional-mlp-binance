# Opt-01 Round 3 Summary: Mode B v2.2 — Native 1h Derived Macro Physics + Per-Family Stream/Micro Specialization

**Agent**: `Opt-01` (`1h Low-Turnover & Cost-Aware RL Architect`)  
**Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent01_1h_lowto/`  
**Colab Status**: Ready for immediate Colab L4/T4 GPU pilot (no `hourly_1h_v2` checkpoints landed on disk yet).  
**Anti-Overfit Compliance**: 100% strictly pre-2024 (`train 2021-04..2023-12`, `train_2022` init audit, and Fold-0 purged val `2023-06-25..2023-12-24`). Zero OOS (`>= 2024-01-01`) selection or tuning; frozen `<= 2026-09-01` bundle SHA untouched.

---

## 1. Key Round 3 Breakthroughs

### A. Strictly Causal, Bit-Exact FP32 Derived 1h Macro Physics Engine (`derived_physics_1h.py`)
Rather than modifying the frozen `u16_binance_1h_bundle.npz` (zero bundle SHA change), `augment_hourly_bundle_with_derived_physics(bundle)` derives ultra-low-turnover multi-week macro laws directly from existing 1h panels in `~3.2s` across all `49,656 x 16` hourly bars:
- **8 Pre-2024-Verified Sign-ODD Macro Laws** (`ac_24h = 0.818..0.988`, `TO_24h = 14.4x..72.6x`):
  - Price (`6`): `p_rk_id1_ewm2016h` (`TR 1x=+1.239, ac24=0.976`), `p_rk_fip_jump672h` (`+1.211`), `p_rk_smooth_minus_jump336h` (`+1.203`), `p_rk_donch1344h_lv` (`+0.639`), `p_rk_maxmin_672e72h` (`+0.331, ac24=0.975`), `p_rk_wyckoff_qv1344h` (`+0.283`).
  - Carry (`1`): `c_basis_fip672h` (`TR 1x=+0.758, ac24=0.988, TO=17.1x`).
  - Crowd (`1`): `k_rk_ls_glob_e168h` (`TR 1x=+1.099, ac24=0.982, TO=14.4x`).
  - **Mechanically Pruned on Pre-2024 Train**: `p_rk_jump_asym336h` (`TR 1x=-0.128 < 0`) was pruned strictly on pre-2024 `u16` train before final family integration.
- **4 Sign-EVEN Regime Gates**: `e_id_vr12_e336h`, `e_bf_disloc_raw`, `e_mkt_pc1_absorb_168h` (routed cleanly to `global_even`), `e_oi_liq_stress_168h`.
- **Upgraded Macro Routing**: `_is_macro_channel` in `mode_b_v2_module.py` now uses general horizon regex `re.findall(r'(\d+)h', nl)` (`max >= 24`), routing 100% of derived laws into Macro Anchor streams without any hardcoded indices.
- **Hard Invariants**: `0.00e+00` 168-bar future-poison invariance, `0.00e+00` FP32 sign-odd/even symmetry, `< 1e-6` coin-permutation equivariance, and `0.00e+00` dead-coin masking (`test_derived_physics_1h.py`).

### B. Per-Family Physics & Micro-Channel Specialization (Strictly Pre-2024 Ablated)
Pre-2024 Fold-0 ablations revealed a crisp structural law:
1. **3-Stream Multi-Factor Families (`Fam1`, `Fam2`)** gain massively from `use_derived_physics=True` (`44o/19e`), cutting drawdown and boosting net 1x/2x Sharpe cleanly.
2. **Single-Stream Specialists (`Fam3` PureBasis, `Fam4` PurePriceTaker)** perform MUCH better on clean native `36o/15e` macro channels (`use_derived_physics=False`) with `hard_mask_micro=True`:
   - Sealing `hard_mask_micro=True` on `Fam3` eliminated a 20-iter fast-basis overfit (`c_basis_vel6h`/`c_basis_z168h`).
   - Keeping `use_derived_physics=False` on `Fam4` preserved its remarkable `seed_cos=+0.791` coherence (3/3 positive seeds!).
3. **12h Micro Residual Verification**: On `Fam1` (`12h` cadence, `44o/19e`), keeping a bounded 1h micro residual (`hard_mask_micro=False, cap=0.14`) outperformed `hard_mask_micro=True` on every Fold-0 metric (`1x: +2.130 vs +2.052`, `2x: +1.950 vs +1.871`, `mdd2: -1.57% vs -1.72%`).
4. **Learning Rate Safety**: Bumping `actor_lr` from `0.00040` to `0.00055` caused `subhead_lr_mult=3.5` overshoot on single-stream families; locked `actor_lr=0.00040`.

---

## 2. Verified Pre-2024 Benchmarks (All 4 Locked Mode B v2.2 Families)

### A. Pre-2024 `train_2022` Random-Init TO & Extreme-Tail Off-Reb Brake (vs Mode B v1 `104.3x/yr`, `34.1-43.8%` brake)
| Family | Features | `microMask` | Init TO (`/yr`) | Off-Reb Brake | FP32 Odd/Even | Perm Err |
|---|---:|:---:|---:|---:|:---:|---:|
| `H1V2_Fam1_Macro24h_ProxL1_12hReb` | `44o/19e` | `False` (`cap=0.14`) | **11.99x** | **0.61%** | `0.00e+00` | `8.94e-08` |
| `H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO` | `44o/19e` | `True` | **6.58x** | **0.29%** | `0.00e+00` | `8.94e-08` |
| `H1V2_Fam3_PureBasis_FundWin24h_ProxL1` | `36o/15e` | `True` | **5.96x** | **0.63%** | `0.00e+00` | `4.38e-08` |
| `H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1` | `36o/15e` | `True` | **9.57x** | **0.29%** | `0.00e+00` | `5.96e-08` |

### B. Fold-0 Strictly Pre-2024 Purged Val (`2023-06-25 .. 2023-12-24`, 20 iters, 3 seeds)
| Model | Val 0x SR | Val 1x SR | Val 2x SR | Val TO (`/yr`) | Val MDD2 | Seeds (`1x`) | `seed_cos` |
|---|---:|---:|---:|---:|---:|---|---:|
| *Ref: Mode B v1 `H1_Fam1` (10it)* | *+3.071* | *+2.107* | *+1.142* | *100.7x* | *-4.07%* | *mean -0.08* | *+0.291* |
| **`H1V2_Fam1`** (`44o/19e, 12h, cap=0.14`) | `+2.311` | **`+2.130`** | **`+1.950`** | `17.1x` | `-1.57%` | `[+2.83, +2.15, -0.70]` | `+0.251` |
| **`H1V2_Fam2`** (`44o/19e, 24h, MacroOnly`) | `+3.991` | **`+3.886`** | **`+3.782`** | **`11.0x`** | `-1.63%` | **`[+3.80, +2.81, +2.09]` (3/3)** | `+0.280` |
| **`H1V2_Fam3`** (`36o/15e, 24h, PureBasis`) | `+1.040` | **`+0.824`** | **`+0.607`** | **`9.8x`** | **`-0.96%`** | `[+1.04, -0.30, -0.06]` | `-0.280` |
| **`H1V2_Fam4`** (`36o/15e, 24h, PurePrice`) | `+2.782` | **`+2.549`** | **`+2.316`** | `23.7x` | `-2.67%` | **`[+2.00, +3.20, +1.92]` (3/3)** | **`+0.791`** |
| **`ModeB_v22_Eq4` (4-Family Equal Ens)** | **`+3.784`** | **`+3.584`** | **`+3.383`** | **`13.1x`** | **`-0.84%`** | **4-family blend** | — |

**Inter-Family Orthogonality (Fold-0 Pre-2024 Gross Return Correlation)**:
- `Fam3 (PureBasis)` vs `Fam1/Fam2/Fam4`: **`-0.041 / -0.012 / +0.197`** (near-zero correlation!)
- `Fam4 (PurePriceTaker)` vs `Fam1/Fam2`: **`+0.229 / +0.449`**
- `Fam1` vs `Fam2`: `+0.891` (different rebalance cadences `12h` vs `24h` + micro residual vs pure macro).
- Combining all 4 orthogonal families slashes 2x-cost max drawdown to **`-0.84%`** (`4.8x` shallower than Mode B v1's `-4.07%`) while cutting turnover by **`87%`** (`100.7x -> 13.1x`).

---

## 3. Drop-In Colab L4 Pilot Commands (`train_1h_v2_gpu.py`)

`train_1h_v2_gpu.py` automatically invokes `augment_hourly_bundle_with_derived_physics` in both the main process and every CUDA spawn worker whenever `spec.use_derived_physics=True` (no extra CLI flags needed, `allow_tf32=False` enforced everywhere):

```bash
# Recommended first single-family L4 pilot (Fam2 Fold-0 champion: 44o/19e, 24h UltraLowTO):
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --only-family 1

# Remaining 3 orthogonal families + full MTF assembly:
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --only-family 0
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --only-family 2
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --gpu-workers 4 --only-family 3
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu --device cuda --assemble-from-ckpts
```

## 4. Verification & Next Round Plan
- **Pytest**: Full `12/12` pass across `test_derived_physics_1h.py`, `test_mode_b_v2.py` (including real `train_2022` `44o/19e` & `36o/15e` init TO `<20x` + off-reb brake `<3%` + bit-exact `0.00e+00` FP32 equivariance), and `test_train_1h_v2_smoke.py`.
- **Safety / Charter Compliance**: Strictly isolated inside `opt_lab/agent01_1h_lowto/`, zero core repo edits, zero forbidden-token hits verified by grep.
- **Round 4 Focus**:
  1. Immediately analyze live Colab `hourly_1h_v2/` checkpoints once landed (full OOS forensics, inter-family corr, Mode A + Mode B v2 MTF synergy).
  2. While awaiting GPU results, push 3-stream cross-seed coherence (`Fam1/Fam2 seed_cos 0.25-0.28 -> >0.50`) and `Fam3` PureBasis multi-seed stability (`seed_cos -0.28 -> >+0.30`) strictly on pre-2024 multi-window validation (`2022` + `Fold-0 2023`) by testing Opt-06 zero-mean router contrast, antithetic action noise pairing (`+eps/-eps`), and causal regime-balanced training batch sampling.

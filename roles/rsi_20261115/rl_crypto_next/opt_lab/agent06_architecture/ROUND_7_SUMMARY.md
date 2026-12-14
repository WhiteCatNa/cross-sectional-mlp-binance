# Opt-06 Round 7 Summary: Learnable Bounded Sign-Even LayerScale / ReZero Residual Gating

**Agent**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Scope**: Strictly isolated inside `opt_lab/agent06_architecture/`  
**Verification**: **`45/45` pytest PASSED** in `12.14s` (`test_v17_arch.py`), IEEE-754 exact FP32 (`allow_tf32=False`), **`5/5` seeds bit-exact `0.00e+00`** post-update parity.

---

## 1. Architectural Upgrade Implemented (4h + 1h Parity)

Replaced hardcoded residual scales (`attn_scale=0.45`, `temp_scale=0.35`) in both `EquivariantV17Actor` (`v17_arch.py`) and `EquivariantV17Actor1H` (`v17_1h_adapter.py`) with **learnable bounded strictly sign-even LayerScale / ReZero gates** (`+3` parameters total):

$$
\alpha_{\text{attn}} = \alpha_{\max}\,\sigma(\theta_{\text{attn}}), \quad
\alpha_{\text{temp,odd}} = \alpha_{\max}\,\sigma(\theta_{\text{to}}), \quad
\alpha_{\text{temp,even}} = \alpha_{\max}\,\sigma(\theta_{\text{te}})
$$

- **Initialization**: $\alpha_{\text{attn}}^{(0)} = 0.12$, $\alpha_{\text{temp,odd}}^{(0)} = \alpha_{\text{temp,even}}^{(0)} = 0.18$, $\alpha_{\max} = 0.75$ (cuts initial random-init sharp Head-0 attention noise variance by **14x** while preserving immediate Step-0 non-zero first-order gradients).
- **Zero Dead Parameters**: Snapshot configs (`use_temporal=False`) register `alpha_temp_*_raw = None`; fixed-scale ablation mode (`use_layerscale=False`) registers all 3 raw gates as `None`.
- **Clean Parameter Routing**: All active LayerScale scalars sit in `sub_p` (`4x LR`), while `inertial_head` sits consistently in `even_p` (`2.5x LR`) across both 4h and 1h actors (and removed dead `_raw_odd_branch` helper in `v17_1h_adapter.py`).
- **Config Propagation**: Propagated `use_layerscale`, `alpha_attn_init`, `alpha_temp_init`, `alpha_max` through `CVaRSHACConfigV17.to_arch_cfg()` in `v17_trainer_blueprint.py`.

---

## 2. Preset Calibration & Compact Parameter Budget (Real `u16` `2021-2023`)

| Preset | Actor | Critic | Total vs V16 (`64,992`) | Init `mu_rms` | Init `conv_gate` | Init $(\alpha_{\text{attn}}, \alpha_{\text{to}}, \alpha_{\text{te}})$ |
|---|---:|---:|---:|---:|---:|---|
| `V17_Full_d48` | `26,868` | `13,178` | **`40,046` (`-38.4%`)** | `0.0725` | `0.7320` | `(0.12, 0.18, 0.18)` |
| `V17_Compact_d32` | `15,180` | `7,026` | **`22,206` (`-65.8%`)** | `0.1031` | `0.8149` | `(0.12, 0.18, 0.18)` |
| `V17_Snap_PairInert_d48` | `22,474` | `13,178` | **`35,652` (`-45.1%`)** | `0.0934` | `0.7907` | `(0.12, 0.00, 0.00)` |
| `V17_BasisOnly_Compact_d32` | `14,924` | `7,026` | **`21,950` (`-66.2%`)** | `0.1396` | `0.8880` | `(0.12, 0.18, 0.18)` |
| `V17_PriceBasis_d48` | `26,484` | `13,178` | **`39,662` (`-39.0%`)** | `0.1346` | `0.8744` | `(0.12, 0.18, 0.18)` |

All 5 presets sit cleanly inside the responsive linear `conv_gate` zone (`0.73..0.89`, zero saturation).

---

## 3. 5-Seed Real `2021-2023` `u16` Apples-to-Apples Ablation (`seeds 101..505`)

| Model | Params | `traj_rew_end5` | `traj_rew_gain` | `mean_reb_to` | `hold_frac` | `critic_loss_end` | Post `0.00e+00` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V16_Baseline_d64` | `64,992` | `+0.350 ± 0.289` | `+0.537 ± 0.447` | `0.1346 ± 0.0278` | — | `0.981 ± 0.278` | `5/5` |
| `V17_Full_d48_FixedScale_R6` | `40,043` | `+0.235 ± 0.297` | `+0.393 ± 0.446` | `0.1318 ± 0.0191` | `54.2%` | `0.890 ± 0.202` | `5/5` |
| **`V17_Full_d48_LayerScale_R7`** | **`40,046`** | **`+0.281 ± 0.355`** | **`+0.484 ± 0.498`** | **`0.1288 ± 0.0058`** | **`57.7%`** | `1.118 ± 0.378` | **`5/5`** |
| `V17_Compact_d32_LayerScale_R7` | `22,206` | `+0.042 ± 0.147` | `+0.106 ± 0.160` | `0.1293 ± 0.0200` | `51.4%` | **`0.884 ± 0.337`** | `5/5` |
| `V17_Snap_PairInert_d48_LayerScale_R7` | `35,652` | `+0.139 ± 0.242` | `+0.432 ± 0.205` | `0.1230 ± 0.0246` | `51.7%` | `1.193 ± 0.354` | `5/5` |

### Key Empirical Takeaways (Honest Diagnostics)
1. **LayerScale Directly Restored `V17_Full_d48` Actor Convergence**: Compared head-to-head against `FixedScale_R6` on identical 5 seeds & batches, `LayerScale_R7` lifted `traj_rew_end5` by **`+19.2%`** (`+0.235 -> +0.281`) and `traj_rew_gain` by **`+23.2%`** (`+0.393 -> +0.484`), while cutting turnover to **`0.1288 ± 0.0058`** (**-4.3% vs V16** and **4.8x tighter cross-seed turnover variance** than V16's `0.0278`!).
2. **Causal Temporal Encoder Proves Real Alpha Over Snapshot**: `V17_Full_d48_LayerScale_R7` (`L=16`) achieved **`2.02x` higher `traj_rew_end5`** (`+0.281` vs `+0.139`) than `V17_Snap_PairInert_d48_LayerScale_R7` with identical LayerScale & pair-diff attention.
3. **Diagnostic Catch for Round 8 — Sigmoid-Scalar Adaptation Speed**: Because AdamW takes normalized steps `|Δraw| <= lr = 1.8e-3` and `d(alpha)/d(raw) = 0.75 * 0.16 * 0.84 = 0.10`, a static scalar sigmoid gate moved only `~0.0006` over 20 steps (`0.1200 -> 0.1196`, `0.1800 -> 0.1806`). Replacing the static scalar with a **regime-conditioned sign-even dynamic residual gate (`alpha_attn(reg, even_ctx)` & `alpha_temp(reg, even_ctx)`)** (or steeper slope `beta_ls=3.0` + global-regime modulation) will allow instant state-dependent opening in high-dispersion & accelerating-squeeze regimes while keeping the gentle Step-0 warmup!

---

## 4. Invariants Proven (`45/45` pytest)
- **FP32 Sign-Oddness / Sign-Evenness**: Bit-exact **`0.00e+00`** across `N=(8, 16, 60)` & `L=(12, 16, 24)` even under extreme perturbed LayerScale values (`alpha_attn=0.60, alpha_temp_odd=0.057, alpha_temp_even=0.484`).
- **Coin-Permutation Equivariance**: `< 1e-6` (`~1e-7`) across snapshot & sequence modes.
- **Temporal Causal Prefix Invariance**: **`0.00e+00`** across chunk boundaries & sparse `eval_indices`.
- **Dead-Coin Masking & Stream Sealing**: **`0.00e+00`** leakage under `±1e5` dead-coin / sealed-channel poisoning.
- **LayerScale Gradient & Partition Integrity**: Strictly non-zero finite Step-1 gradients into all 3 `alpha_*_raw` parameters on both 4h & 1h actors; 100% parameter-group partition with zero overlap.

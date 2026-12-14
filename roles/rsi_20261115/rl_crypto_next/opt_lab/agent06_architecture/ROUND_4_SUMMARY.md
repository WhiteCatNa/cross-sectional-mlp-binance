# Opt-06 Round 4 Summary: Turnkey Colab L4/T4 V17 Launch Package, Turnover Calibration & One-Shot Temporal Rollout

- **Agent**: `Opt-06` (Equivariant Neural Policy Architecture Optimizer)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/`
- **Pytest Status**: **`37/37 PASSED`** in `11.43s` (including single-fold 2-iter CPU smoke test, `0.00e+00` rollout prefix causality, chunk-boundary precompute causality, and 4 Colab families verification!).
- **Deliverables**:
  - `v17_arch.py` — Calibrated normal-rebalance inertia bounds (`g_max=0.55`, init `g_even~0.24`, `dz~0.082`, emergency cover still `a_cov=0.68`), moved `inertial_head` to `even_p` (`2.5x` LR), added strictly causal one-shot `precompute_full_temporal_features(...)`.
  - `v17_trainer_blueprint.py` — Turnkey drop-in V17 training & rollout stack (`CVaRSHACConfigV17`, `V17FamilySpec`, 4 orthogonal `V17_COLAB_FAMILIES`, `FastV17CryptoEnv`, `deterministic_rollout_v17_actor`, `train_cvar_shac_v17_fold_seed`, `allow_tf32=False` enforced).
  - `test_v17_arch.py` (**`37/37 PASSED`**), `bench_round4_colab_ready.py`, `ROUND_4_REPORT.json`.

---

## 1. Pre-Registered 4-Family V17 Colab L4/T4 Launch Matrix (`V17_COLAB_FAMILIES`)

Mirrors V16's 4 orthogonal Grand-Apex pillars with **-38.9% to -66.6% fewer parameters** and exact `0.00e+00` FP32 equivariance & causality:

| V17 Colab Family | Universe | Cadence | Temporal `L` | `g_max` | Actor | Critic | Total | vs V16 (`64,992`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `V17_Fam1_TempPairInert_d48_S36_24h` | `u60->u16` | 24h | `16` | `0.55` | `26,861` | `12,842` | **`39,703`** | **-38.91%** |
| `V17_Fam2_u16_BasisOnly_Compact32_24h` (sealed) | `u16-native` | 24h | `16` | `0.50` | `14,917` | `6,802` | **`21,719`** | **-66.58%** |
| `V17_Fam3_u16_PriceBasis_Slow36h` (crowd-sealed) | `u16-native` | 36h | `18` | `0.55` | `26,477` | `12,842` | **`39,319`** | **-39.50%** |
| `V17_Fam4_LowTO_Compact32_BetaNeut_S36_24h` | `u60->u16` | 24h | `24` | `0.45` | `15,173` | `6,802` | **`21,975`** | **-66.19%** |

---

## 2. Round 4 Verification: Rollout Speed & Real `2021–2023` Low-Turnover SHAC Dynamics

### Full 5,844-Bar (974 Rebalance) Rollout Latency (`N=16, L=16`, CPU)
- `V16_d64`: `605.2 ms`
- `V17_d48_windowed`: `1,011.4 ms` → **`V17_d48_full_precomp`: `749.9 ms` (`1.35x` faster than windowed; precompute over all 5,860 bars takes only `106.6 ms`!)**
- **`V17_d32_full_precomp`: `746.2 ms`** (`< 0.75s` for an entire 2.67-year OOS rollout!).

### Real `2021–2023` `u16` 25-Step Differentiable SHAC Probe (Fixed Batches, Calibrated `g_max=0.55`)

| Model | Params | Mean `conv_gate` | Traj Rew Gain | Critic Loss End | Mean Reb TO | Hold Frac | Inertial Grad L2 | Post-Update `0.00e+00` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `V16_Baseline_d64` | `64,992` | `0.8632` | `+0.2173` | `0.7555` | `0.0978` | — | — | `True` |
| `V17_Snap_PairInert_d48_R4` | `35,311` | `0.7504` | `-0.1629` | **`0.7207`** | **`0.0880`** (`-10%`) | `68.0%` | `0.1718` | **`True`** |
| **`V17_Full_d48_L16_R4`** | **`39,703`** | **`0.8837`** | **`+0.4231` (1.95x)** | `0.8517` | `0.1252` (`-31% vs R3`) | `53.5%` | `0.3325` | **`True`** |
| **`V17_Compact_d32_L16_R4`** | **`21,975`** | **`0.7439`** | **`+0.6467` (2.98x)** | **`0.5833` (-23%)** | **`0.0993`** (`-28% vs R3`) | `63.3%` | `0.2399` | **`True`** |

---

## 3. Honest Ablation Discovery → Round 5 Polish Targets

1. **Cross-Preset `z`-Stage Symmetric RMS Lock (Fixing `V17_Snap` Low Initial Amplitude)**:
   - Notice `V17_Snap` (no temporal encoder) had smaller initial signal amplitude (`mu_rms ~ 0.047` vs `V17_Full` `0.111`), because `z = h_mix + attn_scale * h_diff` changes scale depending on whether `h_temp` or 1/2/3 streams are active (`BasisOnly` vs `Full` vs `Snap`).
   - **Round 5 Fix**: Apply bit-exact `0.00e+00` symmetric RMS lock to `(z_pos, z_neg)` immediately before `odd_mid` so ALL presets (`Full`, `Snap`, `Compact`, `BasisOnly`, `PriceBasis`) & ALL universe sizes (`N=8, 16, 60`) have identical calibrated `mu_rms ≈ 0.11` & `conv_gate ≈ 0.83`!
2. **Sparse `eval_indices` Temporal Precomputation**:
   - In `deterministic_rollout_v17_actor`, only 974 rebalance bars (1/6 of 5,844 bars) need temporal embeddings -> evaluating `precompute_full_temporal_features(..., eval_indices=reb_idx)` cuts precompute time by **6x** (`107 ms -> ~18 ms`), pushing full 5,844-bar rollout latency to `~660 ms` (~parity with V16!).
3. **Multi-Seed (5-Seed) Real `2021–2023` Ablation Verification**:
   - Run a fast 5-seed mean±std statistical check across `V16` vs `V17_Full_d48` vs `V17_Compact_d32` vs `V17_Snap_d48` on `2021–2023` `u16` trajectories to verify gains are seed-robust (not single-seed luck!).

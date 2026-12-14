# Opt-06 Round 2 Summary: Vectorized Causal EMA Speedup, 1H Prefix-Dynamic Adapter, Roofline & Quantitative Trap Diagnostics

- **Agent**: `Opt-06` (Equivariant Neural Policy Architecture Optimizer)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/`
- **Deliverables**:
  - Updated `v17_arch.py` — Vectorized closed-form causal EMA (`O(1)` launch replacing `128` Python loop ops), vectorized lag-tap conv, `RollingTemporalBufferV17`, and 5 pre-registered presets (`V17_PRESETS` / `build_v17_preset`).
  - New `v17_1h_adapter.py` — Prefix-dynamic `EquivariantV17Actor1H` + `build_v17_1h_pair` (zero hardcoded indices via `resolve_1h_stream_spec`, calibrated 1h anti-fee-death deadzone).
  - Expanded `test_v17_arch.py` — **`27/27 PASSED`** in `4.84s` (adds vectorized EMA exactness + `±1e4` future causality, odd `B=(1,3,7)` bit-exactness, 32-step streaming buffer equivalence, all 5 presets, and 1H adapter sealing).
  - `bench_round2_roofline.py` & `ROUND_2_REPORT.json`.

---

## 1. Round 1 → Round 2 Vectorized Causal EMA Speedup & Preset Budget

Replacing `8 × L = 128` sequential Python EMA loop ops with 2 closed-form exponential contractions (`_causal_masked_ema_last_multi`) + vectorized lag-tap conv delivered major backward speedups with `0.00e+00` invariance regression:

| Config (`B=16, L=16`) | Round 1 Fwd+Bwd | Round 2 Fwd+Bwd | Speedup |
|---|---:|---:|---:|
| `N=8` (`V17_Full_d48`) | `9.13 ms` | **`4.85 ms`** | **1.88x** |
| `N=16` (`V17_Full_d48`) | `15.90 ms` | **`6.95 ms`** | **2.29x** |
| `N=60` (`V17_Full_d48`) | `33.74 ms` | **`18.90 ms`** | **1.79x** |

### Pre-Registered V17 Preset & 1H Parameter Table (Anti-Overfit Budget)

| Preset / Architecture | Actor Params | Critic Params | Total Params | vs V16 / 1H Base |
|---|---:|---:|---:|---:|
| V16 Baseline (`d=64`) | `41,814` | `23,178` | `64,992` | baseline |
| `V17_Full_d48` | `26,861` | `12,842` | `39,703` | **-38.9%** |
| `V17_Snap_PairInert_d48` | `22,469` | `12,842` | `35,311` | **-45.7%** |
| `V17_Compact_d32` (`u16` ultra-anti-overfit) | `15,173` | `6,802` | `21,975` | **-66.2%** |
| `V17_BasisOnly_Compact_d32` (sealed) | `14,917` | `6,802` | `21,719` | **-66.6%** |
| `V17_PriceBasis_d48` (crowd-sealed) | `26,477` | `12,842` | `39,319` | **-39.5%** |
| Mode B 1H Base (`StreamNorm1HActor` + `CVaR1HCritic`) | `39,624` | `25,418` | `65,042` | 1h baseline |
| **`EquivariantV17Actor1H` + `Critic10V17` (`d=48`)** | **`24,731`** (`-37.6%`) | **`11,738`** (`-53.8%`) | **`36,469`** | **-43.9%** |

### Colab NVIDIA L4 & Tesla T4 Roofline Estimates (`allow_tf32=False`, `B=16`)
- All V17 presets are **kernel-launch-latency bound** (peak activation VRAM only `4.1 MB` at `N=16` / `18.4 MB` at `N=60`, trivially fitting 4 parallel GPU workers on L4 or T4!).
- Estimated actor fwd+bwd on **L4**: `0.81 ms` (`V17_Snap`) / `1.14 ms` (`V17_Full L=16`, only `+12%` vs V16's `1.02 ms`!). On **T4**: `1.08 ms` (`V17_Snap`) / `1.53 ms` (`V17_Full L=16`).

---

## 2. Real `2021–2023` `u16` 15-Step SHAC Dynamics Probe & Critical Quantitative Traps Discovered!

Running an honest 15-step fixed-batch optimization probe strictly inside the `2021–2023` `u16` training window revealed BOTH real gains (`-28%..-34%` rebalance turnover reduction; `0.00e+00` post-update sign parity!) AND **three concrete flaws to fix in Round 3**:

1. **[P1 QUANT TRAP DISCOVERED] Double-ZCA / Double-InvVol / Double-EMA Distortion**:
   - In Round 1/2, `TurnoverAwareInertialHeadV17` blended `w_prop` (pre-risk score space) with `w_prev_norm` (post-ZCA, post-inv-vol weight space) *before* `project_weights_v15_torch`. Passing `w_prev` back through `P_corr^{1/2}` and `1/v_eff^{0.8}` + external `ema_alpha=0.28` applies ZCA, inverse-vol scaling, and EMA **twice** to `w_prev`!
   - **Round 3 Fix**: Separate score generation from true **Weight-Space Inertial Execution (`project_weights_v17_torch`)**: actor emits `(w_raw_score, g_even, dz_even)` (or applies `TurnoverAwareInertialHeadV17` directly to `(w_target, w_prev)` *after* ZCA/inv-vol/beta-neut/target-vol/squeeze-brake, replacing hardcoded `ema_alpha`/`deadband`, followed by `_project_c0_v15_zc_torch`!).
2. **[P1 QUANT TRAP DISCOVERED] `conv_gate` Saturation (`mu_rms ~ 0.50` vs V16's `0.10`)**:
   - `project_weights_v15_torch` uses `conv_gate = 0.45 + 0.55 * tanh(rms_ac / 0.125)`. V17's `mu_rms ≈ 0.50` pushed `tanh(4.0) = 0.9993` into saturation (dead conviction-gate gradient!), inflating initial trajectory variance & critic loss (`2.12` vs V16 `1.04`).
   - **Round 3 Fix**: Calibrate V17 `mu` initialization & output gain so `mu_rms ≈ 0.10–0.13` (right in the `0.65..0.90` linear sweet spot of `conv_gate`!).
3. **[P2 PERF FIX] `RollingTemporalBufferV17` `.clone()/.copy_()` Overhead**:
   - For `B=1, N=16`, 4 `.clone()+.copy_()` calls per bar made `v17_rolling_buffer` (`1,141 ms` for 974 rebalances) slightly slower than `v17_windowed` (`1,114 ms`).
   - **Round 3 Fix**: Replace slice-shifting with a **zero-copy circular pointer ring buffer** + **pre-projected panel rollout path** (`O(1)` batched GEMM over `T` bars once before rollout), targeting `< 500 ms` for a full 5,844-bar rollout (faster than V16's `627 ms`!).

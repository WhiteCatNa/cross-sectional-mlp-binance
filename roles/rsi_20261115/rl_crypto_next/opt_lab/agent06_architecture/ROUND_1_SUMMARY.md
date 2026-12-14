# Opt-06 Round 1 Summary: V16 Bottleneck Audit & V17 Parameter-Efficient Equivariant Architecture

- **Agent**: `Opt-06` (Equivariant Neural Policy Architecture Optimizer)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/`
- **Deliverables**:
  - `v17_arch.py` — Standalone, drop-in compatible V17 Actor (`EquivariantV17Actor`), Critic (`EvenQuantileCritic10V17`), 3 core architectural modules, `V17ArchConfig`, `enforce_exact_fp32_v17()`, and `probe_v17_invariants()`.
  - `test_v17_arch.py` — 16 unit tests (`16/16 PASSED` in `3.27s`) across `N=(8, 16, 60)` & `L=(12, 16, 24)`.
  - `audit_v16_bottlenecks.py` & `v16_audit_diagnostics.json` — Real `u16`/`u60` (`<= 2026-09-01`) V16 audit.
  - `bench_v16_vs_v17.py` & `ROUND_1_REPORT.json` — Head-to-head V16 vs V17 parameter, real 2021–2023 SHAC gradient, attention/inertia, FLOPs, and CPU micro-benchmark report.

---

## 1. Root-Cause Bottleneck Audit of V16 (`StreamNormSimplexV15Actor` + `EvenQuantileCritic10V14`)

Measured on frozen `<= 2026-09-01` `u16` & `u60` panels and real `2021-2023` differentiable CVaR-SHAC rollouts:

1. **Parameter Bloat & Head-Heavy Allocation (`64,992` total = `41,814` actor + `23,178` critic)**:
   - `router` consumes `13,152` params (`31.5%` of actor), while 6 separate dense MLPs on `even_ctx` consume `21,254` params (`50.8%`), leaving only `2,624` params (`6.3%`) in the core alpha encoders (`enc_price/carry/crowd`).
2. **Router Common-Mode Waste (`xs_variance_ratio = 0.478..0.511`) & N-Dilution**:
   - `BipartiteNInvariantRouterV15` performs positive cluster gather/scatter (`u = scatter(gather(h_odd))`), so **~50% of its output RMS energy is a common cross-sectional mean shift** that is immediately annihilated by final zero-centering!
   - Coarse gather normalized entropy drifts upward with universe size (`0.790` at `N=8` → `0.803` at `N=16` → `0.823` at `N=60`).
3. **Markovian Single-Bar Blindness**:
   - On real `u16` 4h bars, **33.76%** exhibit 6-vs-18 bar basis velocity inflections and **18.42%** exhibit funding velocity inflections (`12-bar curvature std = 0.173` basis, `0.335` mom42). V16 cannot distinguish accelerating squeezes from decelerating mean-reversions.
4. **Rigid Execution Inertia & Starved Critic Odd Gradients**:
   - V16's `inert_odd` is a 2-param additive score nudge (`inert_gate` `grad_to_param = 0.0032` on real 2021–2023 SHAC), leaving all HOLD/TRADE decisions to fixed external `ema_alpha`/`deadband`.
   - `EvenQuantileCritic10V14` relies solely on `0.5*(MLP(he,+ho)+MLP(he,-ho))`, cancelling linear gradients and starving `critic.enc_odd` (`grad_to_param = 2.1e-5`, `155x` critic imbalance).

---

## 2. V17 Architectural Upgrades & Head-to-Head Verification

| Metric | V16 Baseline | V17 (`EquivariantV17Actor` + `Critic10V17`) | Improvement |
|---|---:|---:|---|
| **Actor Parameters** | `41,814` | **`26,861`** | **-35.76%** (even with all 3 upgrades!) |
| **Critic Parameters** | `23,178` | **`12,842`** | **-44.59%** |
| **Total Parameters** | `64,992` | **`39,703`** | **-38.91%** (anti-overfit budget) |
| **Sign-Odd Error (`N=8,16,60`, snap & `L=12..24`)** | `0.00e+00` | **`0.00e+00`** | Bit-exact FP32 (`allow_tf32=False`) |
| **Critic / CVaR Sign-Even Error** | `0.00e+00` | **`0.00e+00`** | Bit-exact FP32 |
| **Coin-Perm Equivariance (`N=8,16,60`)** | `1.04e-07` | **`1.19e-07` (snap) / `2.38e-07` (seq)** | `< 1e-6` |
| **Temporal Causal Prefix Error (`L=12,16,24`)** | N/A | **`0.00e+00`** | Exact explicit lag-taps + causal EMA |
| **Dead-Coin Zero Leakage (Actor & Critic)** | `0.00e+00` | **`0.00e+00`** | Exact under `1e5` dead-coin noise & `n_alive in {0,1}` |
| **Cross-Sectional Contrast Ratio (Router/Attn)** | `0.478–0.511` | **`0.979–0.998`** | Eliminates ~50% wasted common mode! |
| **Attn Norm Entropy (`N=8 / 16 / 60`)** | `0.790 / 0.803 / 0.823` | **`0.845 / 0.836 / 0.832`** | SSMax prevents `N=60` dilution |
| **Real 2021–2023 SHAC Actor Grad Ratio (5-step)** | `3,492.8x` | **`507.1x`** | **6.9x better balance** (`pair_attn +5.0x`, `inertial +11.0x`) |
| **Real 2021–2023 SHAC Critic `enc_odd` `g2p`** | `2.10e-05` (`155.2x`) | **`6.66e-04` (`11.0x`)** | **+31.7x stronger odd grad**, **14.1x better balance** |
| **CPU Fwd+Bwd Latency (`B=16, N=16`)** | `3.38 ms` | `3.94 ms` (snap) / `15.90 ms` (seq `L=16`) | Snapshot ~parity (-42% FLOPs); **Seq EMA loop is Round 2 target!** |
| **CPU Critic Fwd+Bwd (`B=16, N=60`)** | `1.59 ms` | **`1.48 ms`** | **1.08x faster** |

### Three Core V17 Modules
1. **`MultiScaleCausalTemporalEncoderV17` (`4,392` params)**: Depthwise-separable explicit lag-tap causal conv (`k=4, d=1` & `k=4, d=3`) + 3-scale masked causal EMA (`fast/med/slow`) extracting velocity, trend slope, 2nd-order curvature, and bit-exact sign-even alignment (`u_t * ema_slow`) & impulse energy.
2. **`EvenGatedPairDiffAttentionV17` (`7,336` params vs V16 router `13,152`)**: Multi-head sign-odd pair-difference aggregation `sum_j (A_ij * G_ij) * (V_i - V_j) = (sum_j W_ij) V_i - W @ V` (avoids 5D tensor; peak VRAM only `0.25 MB` at `N=16` / `3.52 MB` at `N=60`), reusing `v_proj` for value-space symmetrized sign-even cosine similarity + SSMax log-N temperature scaling + bilinear edge gate `G_ij`.
3. **`TurnoverAwareInertialHeadV17` (`1,322` params)**: Differentiable `C^infty` quartic soft-threshold deadzone `s_dz = delta^4 / (delta^4 + dz_even^4 + eps)` + regime-adaptive `g_even(s_t)` conditioned on `even_ctx` and exact sign-even `(|w_raw|, |w_prev|, |delta|, tanh(w_raw * w_prev))`, with clean cold-start passthrough (`w_prev == 0`) and exact zero-centering.

---

## 3. Honest Residual Bottleneck & Round 2 Optimization Plan

1. **Temporal EMA Kernel Launch Bottleneck (Round 2 #1 Priority)**:
   - Currently `_causal_masked_ema_last` runs 8 Python `for t in range(L)` loops (`8 * 16 = 128` Python ops / autograd steps), making `v17_seq` `15.9 ms` (`N=16`) / `33.7 ms` (`N=60`) on CPU and kernel-launch-bound on Colab L4/T4!
   - **Round 2 Fix**: Vectorize all 3 odd + 2 even EMA scales into a **single closed-form exact causal exponential-decay tensor contraction (`O(1)` kernel launch instead of `128`)** AND fuse `(+s_odd, -s_odd)` batching inside `temporal_enc` and `pair_attn` — targeting **3x–4x speedup on CPU and 8x–10x on L4/T4** while keeping bit-exact `0.00e+00` causality & sign parity!
2. **Drop-In `V17` Environment Wrapper + Fast Rolling Temporal Buffer + L4/T4 Roofline Profiling**:
   - Build zero-copy `O(1)` sliding-window sequence gather & stateful streaming rollout mode for `FastV15CryptoEnv`, plus an ablation matrix (`V17-Full`, `V17-NoTemp`, `V17-NoInertial`, `V17-UltraCompact d=32`, `V17-1H` prefix-dynamic adapter) ready for Coordinator's Colab GPU validation!

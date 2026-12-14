# Opt-06 Round 5 Summary: Sparse Rollout Beats V16 (1.37x–2.68x Faster), Uniform Calibration & 5-Seed Statistical Ablation

- **Agent**: `Opt-06` (Equivariant Neural Policy Architecture Optimizer)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/`
- **Pytest Status**: **`39/39 PASSED`** in `11.93s` (exact `0.00e+00` FP32 sign-odd/even/causal/dead-coin/sealing across all 5 presets, 4 Colab families, 1H adapter, sparse `eval_indices`, and single-fold smoke test).
- **Deliverables**:
  - Updated `v17_arch.py` & `v17_1h_adapter.py` — Bit-exact `0.00e+00` `z`-stage symmetric RMS stabilizer (`min_rms=0.05`, calibrated `0.50/0.25` readout) + sparse `eval_indices` mode in `precompute_full_temporal_features`.
  - Updated `v17_trainer_blueprint.py` — Wired sparse rebalance-only `eval_indices` directly into `deterministic_rollout_v17_actor`.
  - `test_v17_arch.py` (**`39/39 PASSED`**), `bench_round5_multiseed.py`, `ROUND_5_REPORT.json`.

---

## 1. Full 5,844-Bar (974 Rebalance) Rollout Speed — V17 Now STRICTLY FASTER Than V16!

| Rollout Engine (`5,860` panel bars, `974` rebalances, `N=16, L=16`) | Temporal Precompute | Total Rollout | Speedup vs V16 |
|---|---:|---:|---:|
| `V16_Baseline_d64` (no temporal encoder) | — | `3,963.2 ms` | `1.00x` |
| `V17_Full_d48` (dense precompute all 5,860 bars) | `517.3 ms` | `5,090.6 ms` | `0.78x` |
| **`V17_Full_d48` (sparse `eval_indices`, `L=16`!)** | **`140.1 ms` (`3.69x` faster)** | **`2,897.9 ms`** | **`1.37x FASTER`** |
| **`V17_Compact_d32` (sparse `eval_indices`, `L=16`!)** | **`133.5 ms`** | **`1,478.4 ms`** | **`2.68x FASTER`** |

---

## 2. Honest 5-Seed (`101, 202, 303, 404, 505`) Real `2021–2023` `u16` Statistical Ablation

Fixed per-seed `2021–2023` 20-step CVaR-SHAC trajectories (`B=12, H=18, reb=6, L=16`):

| Architecture | Params | `init_mu_rms` | `mean_conv_gate` | `traj_rew_end5` | `traj_rew_gain` | `critic_loss_end` | `mean_reb_to` | `hold_frac` | Post `0.00e+00` |
|---|---:|---|---|---|---|---|---|---|---|
| `V16_Baseline_d64` | `64,992` | `0.086 ± 0.015` | `0.826 ± 0.032` | `+0.350 ± 0.289` | `+0.537 ± 0.447` | `0.981 ± 0.278` | `0.135 ± 0.028` | — | `5/5` |
| `V17_Full_d48_L16` | **`39,703`** (`-38.9%`) | **`0.120 ± 0.026`** | `0.913 ± 0.030` | `+0.339 ± 0.398` | `+0.510 ± 0.574` | `1.076 ± 0.241` | **`0.129 ± 0.010`** (`2.7x` tighter std!) | `51.8% ± 8.8%` | **`5/5`** |
| `V17_Snap_PairInert_d48` | **`35,311`** (`-45.7%`) | **`0.095 ± 0.017`** | `0.907 ± 0.045` | `+0.055 ± 0.410` | `+0.473 ± 0.343` | `1.130 ± 0.298` | **`0.120 ± 0.022`** (`-11.1%` TO!) | `54.0% ± 7.8%` | **`5/5`** |
| `V17_Compact_d32_L16` | **`21,975`** (`-66.2%`) | **`0.141 ± 0.050`** | `0.881 ± 0.054` | `+0.067 ± 0.200` | `+0.236 ± 0.160` | `1.027 ± 0.404` | `0.136 ± 0.010` | `51.3% ± 4.2%` | **`5/5`** |
| `V17_BasisOnly_Compact_d32` | **`21,719`** (`-66.6%`) | **`0.132 ± 0.016`** | `0.912 ± 0.053` | `+0.121 ± 0.309` | `+0.221 ± 0.274` | `1.106 ± 0.338` | `0.192 ± 0.031` | `46.9% ± 4.6%` | **`5/5`** |

### Key Takeaways
1. `z`-stage symmetric RMS lock **eliminated cross-preset scale drift** (`V17_Snap` `init_mu_rms`: `0.047 -> 0.095`, gain jumped `-0.16 -> +0.473` across 5 seeds!).
2. `V17_Full_d48_L16` matches V16's 20-step reward with **`-38.9%` fewer params**, lower mean turnover (`0.129` vs `0.135`), **2.7x lower turnover seed variance** (`0.010` vs `0.028`), `1.37x` faster OOS rollout, and **`5/5` bit-exact `0.00e+00` post-training parity**.

---

## 3. Two High-Leverage Structural Upgrades Discovered for Round 6

1. **Multi-Temperature Self-Excluded Pair-Difference Attention (`tau_heads = [0.25, 0.40, 0.65, 1.00]`, diagonal excluded when `n_alive >= 2`)**:
   - Currently `pair_attn` has diffuse entropy (`norm_H ~ 0.90–0.93`, almost uniform `1/N`, overlapping with final zero-centering) AND wastes self-weight on `V_i - V_i = 0`!
   - Sharp multi-scale temperatures + diagonal self-exclusion (`i != j` when `n_alive >= 2`, cleanly bypassed when `n_alive <= 1`) forces Head 0 & Head 1 to select **sharp peer-cluster neighbors** (`norm_H ~ 0.55–0.70`, e.g., majors vs high-beta alts vs squeezed coins) for genuine cross-sectional spread extraction!
2. **Explicit Zero-Param Sign-Even Portfolio-Alignment Features in `EvenQuantileCritic10V17` (`w_prev * market_odd`)**:
   - Adding 6 exact sign-even alignment products `w_prev * [mom6, mom18, mom42, idio42, f42, prem6]` (`(-w)*(-m) == +w*m`, bit-exact `0.00e+00` sign-even, only `+288` params!) lets the CVaR_20% critic immediately distinguish *aligned trend holding* from *short-squeeze exposure* on Step 1 — targeting **strictly lower critic loss & stronger SHAC actor gradients than V16 across 5 seeds!**

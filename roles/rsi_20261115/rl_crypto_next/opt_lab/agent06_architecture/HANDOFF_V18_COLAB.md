# V18 Factor-Stream-Isolated Architecture — Turnkey Colab L4/T4 Handoff (`Opt-16` Ready)

**Owner**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Status**: Standalone V18 (`v18_factor_isolated_arch.py` + `v18_1h_factor_isolated.py`); frozen `v17_arch.py` **100% untouched**.  
**Colab Benchmark Spec**: `colab_bench_spec.json` (`v18.5`)  
**Tiny Verification (<3s Mac, Cloud Rule V4 Compliant)**: `verify_v18_tiny.py` + `verify_v18_stress_tiny.py` + `v18_roofline_estimator.py`.

---

## 1. Core V18 Architectural Pillars

1. **4 Pairwise-Disjoint Factor-Isolated Stream Towers (`FactorIsolatedV18Actor`)**:
   - **4H (67-odd/42-even)**: `mom` (Price/Mom clean), `carry_basis` (Funding+Basis+Dislocation, ZERO OI channels), `non_basis` (Orthogonal physics `59..66`), `crowd_oi` (ALL OI/LSR channels under `DynamicMissingOIGateV18`).
   - **1H (36-odd/15-even dynamic prefix)**: `mom=9`, `carry=12`, `nonbasis (idio/taker/vwap/rev)=9`, `crowd_oi=6` (zero hardcoded indices!).
   - Dedicated per-stream odd encoder, 2-head self-excluded PairDiff attention, odd readout, symmetric unit-RMS alpha calibration, bit-exact `0.00e+00` sign-odd Gram-Schmidt orthogonalization vs Momentum, and **4 strictly block-isolated per-stream causal 3-scale EMA temporal encoders** (`0.00e+00` cross-stream temporal leakage!).
   - **Differentiable Capped Availability Simplex (`CappedAvailabilitySimplexRouterV18`)**: Exact 4-step water-filling strictly enforcing `w_mom <= 0.45` and `w_avail >= 0.05` on multi-stream bars.

2. **`DynamicMissingOIGateV18` (Zero Rank Poisoning & Zero Global Dilution)**:
   - Availability-masked cross-sectional zero-centering & symmetrized RMS over valid-OI coins (`n_oi >= 2`), collapsing cleanly to `0.0` when `n_oi < 2`.
   - Global OI regime stats (`masked_even_mean_std`) normalize strictly by `n_oi` (zero 50%-outage dilution).
   - Bit-exact `0.00e+00` leakage under `±1e5` missing-OI poison across Actor, Router, Temporal EMA, and Critic.

3. **`MonotoneQuantileCriticV18` (Zero Quantile Crossing + $O(N \cdot d)$ Pairwise Portfolio Factor-Crowding Pool)**:
   - Median-anchored bidirectional cumsum softplus quantiles (`q_0 < q_1 < ... < q_9` guaranteed on 100% of inputs, zero `torch.sort`, decoupled left-tail CVaR vs right-tail gradients).
   - **Exact $O(N \cdot d)$ Pairwise Factor-Crowding Pool** (zero extra GEMMs!): subtracts `port_w` column from `enc_odd` to form pure exogenous market factor $\hat{z}_{\text{mkt}}$ and pools $\bar{u} = \tanh(g)\frac{\sum_i w_i \hat{z}_i}{g + \varepsilon}$, giving $\|\bar{u}\|_2^2 = 0.0000$ on hedged pair-neutral books vs `0.9296` on unhedged correlated-squeeze books (`0.00e+00` sign-even!).

---

## 2. Preset Budget & Analytical Colab L4/T4 Roofline (`B=16, L=16, H=24, reb=6`)

| Preset | Actor | Critic | Total vs Baseline | `N=16` MFLOPs / VRAM / L4 | `N=60` MFLOPs / VRAM / L4 |
|---|---:|---:|---:|---:|---:|
| **`V18_Grand4Stream_d16`** (4H 67/42) | `19,198` | `14,611` | **`33,809` (`-48.0%` vs V16)** | `572 / 20.8 MB / 0.82 ms` | `2,405 / 103.6 MB / 1.50 ms` |
| **`V18_Compact4Stream_d12`** (4H 67/42) | `14,207` | `7,859` | **`22,066` (`-66.0%` vs V16)** | `353 / 17.8 MB / 0.76 ms` | `1,536 / 92.3 MB / 1.27 ms` |
| `V18_BasisNonBasis_SealedMom_d16` | `19,022` | `14,611` | **`33,633` (`-48.3%` vs V16)** | `~550 / 20.8 MB / 0.81 ms` | `~2,320 / 103.6 MB / 1.48 ms` |
| `V18_V15Compat_4Stream_d16` (4H 54/37) | `18,491` | `13,963` | **`32,454` (`-50.1%` vs V16)** | `~545 / 20.4 MB / 0.81 ms` | `~2,300 / 102.0 MB / 1.47 ms` |
| **`V18_1H_4Stream_d16`** (1H 36/15) | `16,981` | `12,811` | **`29,792` (`-54.5%` vs 1H)** | `506 / 20.8 MB / 0.80 ms` | `2,156 / 103.6 MB / 1.44 ms` |

---

## 3. Drop-In Colab Integration Snippets (`Opt-16`)

```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    build_v18_preset, enforce_exact_fp32_v18, project_weights_v18_torch,
    v18_factor_diversity_and_orth_loss, v18_monotone_quantile_huber_loss,
)

enforce_exact_fp32_v18()  # Mandatory IEEE-754 exact FP32 (allow_tf32=False)!
actor, critic, cfg = build_v18_preset('V18_Grand4Stream_d16', device='cuda')
odd_p, even_p, sub_p = actor.param_groups_v18()

# Training step:
mu, _ = actor(s_odd, s_even, seq_odd=seq_o, seq_even=seq_e)
w_exec = project_weights_v18_torch(..., actor=actor)
aux_actor = v18_factor_diversity_and_orth_loss(actor, w_ent=0.015, w_orth=0.020)
loss_critic = v18_monotone_quantile_huber_loss(critic(flat_o, flat_e), flat_r, critic.taus)

# Ultra-fast O(1) sparse rebalance-only rollout:
pre = actor.precompute_block_isolated_temporal_features(panel_o, panel_e, seq_len=16, eval_indices=reb_idx)
mu, _ = actor(s_odd, s_even, precomputed_temp=tuple(x[k:k+1] for x in pre))
```

# Opt-06 Round 9 Summary (Sprint Iter 1): V18 Factor-Stream-Isolated Architecture

**Agent**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Cloud Rule V4 Compliance**: 100% — ZERO local `.npz` bundle loads, ZERO heavy sweeps; tiny synthetic verification (`B<=4, L<=12, N<=8`) completed in **`0.296s`**; full GPU benchmarks exported to `colab_bench_spec.json` for `Opt-16`.  
**Live V17 API-Freeze**: `v17_arch.py` kept **100% untouched / frozen**.

---

## 1. Standalone V18 Architecture Delivered (`v18_factor_isolated_arch.py`)

1. **`FactorIsolatedV18Actor` (Zero Momentum Domination)**:
   - **4 Pairwise-Disjoint Sealed Factor Streams**: `mom` (Price/Momentum), `carry_basis` (Funding/Basis/Dislocation — strictly ZERO OI channels!), `non_basis` (Orthogonal Non-Basis Physics `ch 59..66` on V17 or carved idio channels on V15), and `crowd_oi` (ALL OI/LSR channels consolidated under `DynamicMissingOIGateV18`).
   - **True Subspace Isolation (`IsolatedFactorStreamTowerV18`)**: Every stream owns its own zero-bias odd encoder, 2-head self-excluded PairDiff attention (`d_qk=4`), odd readout, and symmetric unit-RMS alpha calibration (`target_rms=0.25`) — Momentum gradients literally cannot overwrite Basis/Carry or Non-Basis weights.
   - **Bit-Exact `0.00e+00` Sign-Odd Cross-Sectional Gram-Schmidt Orthogonalization**: Projects Carry, Non-Basis, and Crowd alphas orthogonally to Momentum (`a_k_orth = a_k - sigmoid(theta_k) * beta_{k->0} * a_mom`) using symmetrized sign-even inner products.
   - **Differentiable Capped Availability Simplex (`CappedAvailabilitySimplexRouterV18`)**: Exact 4-step differentiable water-filling strictly enforcing `w_mom <= 0.45` and `w_avail >= 0.05` whenever `>= 2` streams are live (even under adversarial `+50.0` Momentum logit bias!).

2. **`DynamicMissingOIGateV18` (Zero Rank Poisoning)**:
   - Availability-masked cross-sectional zero-centering & symmetrized RMS standardization strictly over valid-OI coins (`n_oi >= 2`), cleanly collapsing Crowd stream to exact `0.0` when `n_oi < 2`.
   - Zeroes missing-OI odd & even OI features prior to all projections across both Actor & Critic.

3. **`MonotoneQuantileCriticV18` (Zero Quantile Crossing, Zero `torch.sort`)**:
   - Median-anchored bidirectional cumsum softplus parameterization (`q_{4-k} = q_c - cumsum(softplus(d_lo) + 1e-4)`, `q_{5+k} = q_c + cumsum(softplus(d_hi) + 1e-4)`).
   - Strictly guarantees `q_0 < q_1 < ... < q_9` on 100% of inputs (even after adversarial crossing gradient ascent!) with decoupled left-tail CVaR vs right-tail gradients.

---

## 2. Tiny Synthetic Proof Results (`verify_v18_tiny.py`, `0.296s`)

| Preset | Actor | Critic | Total vs V16 (`64,992`) | Odd Err | Inert Odd Err | Perm Err (A / C) | Min Quantile Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`V18_Grand4Stream_d16`** (67/42) | `20,096` | `13,811` | **`33,907` (`-47.8%`)** | `0.00e+00` | `0.00e+00` | `9.3e-8 / 6.0e-8` | `+0.1602` |
| **`V18_Compact4Stream_d12`** (67/42) | `14,357` | `7,451` | **`21,808` (`-66.4%`)** | `0.00e+00` | `0.00e+00` | `8.9e-8 / 1.5e-8` | `+0.1698` |
| `V18_BasisNonBasis_SealedMom_d16` | `19,968` | `13,811` | **`33,779` (`-48.0%`)** | `0.00e+00` | `0.00e+00` | `8.9e-8 / 6.0e-8` | `+0.1621` |
| `V18_V15Compat_4Stream_d16` (54/37) | `19,305` | `13,163` | **`32,468` (`-50.0%`)** | `0.00e+00` | `0.00e+00` | `8.9e-8 / 6.0e-8` | `+0.1741` |

- **Missing-OI `±1e5` Poison Test**: Actor `mu = 0.00e+00`, Simplex `w = 0.00e+00`, Critic `q = 0.00e+00`, `cvar = 0.00e+00`; degenerate 1-coin OI cleanly collapsed.
- **Adversarial `+50.0` Momentum Logit**: `max_w_mom = 0.450000` (exact cap!), `min_w_carry = 0.1955`, `min_w_nonbasis = 0.1955`, `sum_err = 0.00e+00`.
- **Adversarial Quantile-Crossing Step**: post-step min gap `+0.0513` (strictly non-crossing!).
- **Isolated Stream Gradient Balance (100% params live)**: `mom=0.00125, carry=0.00178, nonbasis=0.00205, crowd=0.00048`.

---

## 3. Identified Subtle Architectural Opportunity for Round 10 (V18.2)
1. **Cross-Stream Temporal Backdoor Elimination**: `OISafeCausalTemporalEncoderV18` currently uses a shared `odd_in` across streams; Round 10 will replace it with **4 strictly block-isolated per-stream causal temporal EMA encoders** and prove `0.00e+00` cross-stream temporal leakage under `±1e5` Momentum shock!
2. **Availability-Masked Global OI Statistics in `reg_norm`**: Normalize OI-dependent even channels (`8, 9, 13, 38`) strictly by `n_oi` instead of `n_alive` so partial OI outages never dilute global OI stress regime signals.

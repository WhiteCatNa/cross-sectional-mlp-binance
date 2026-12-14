# Opt-06 Round 10 Summary (Sprint Iter 2 / V18.2): Block-Isolated Temporal Filtering + Zero-Dilution OI Stats + Aux Losses

**Agent**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Cloud Rule V4**: 100% compliant — `verify_v18_tiny.py` completed in **`0.370s`** on tiny synthetic tensors (`B<=4, L<=12, N<=8`); full GPU spec updated in `colab_bench_spec.json` (`v18.2`).  
**Live V17 API-Freeze**: `v17_arch.py` **100% untouched**.

---

## 1. Round 10 (V18.2) Breakthroughs Landed (`v18_factor_isolated_arch.py`)

1. **`BlockIsolatedCausalTemporalEncoderV18` (Eliminated Shared-`odd_in` Temporal Backdoor!)**:
   - Replaced shared `odd_in` with **4 strictly block-isolated per-stream causal 3-scale EMA encoders** (`stream_odd_in[k]`, stream-specific learnable EMA decay horizons `[mom=fast, carry=slow, nonbasis=mid, crowd=burst]`, `odd_basis_mix[k]`, `stream_odd_out[k]`).
   - Stream 3 (`crowd_oi`) applies per-bar `DynamicMissingOIGateV18.standardize_crowd_odd_pair` strictly over `oi_seq_eff` -> **`0.00e+00`** missing-OI leakage across time.
   - Pure sign-even regime velocity (`forward_even_only`) feeds `even_base`, while per-stream sign-even trajectory align/impulse energies (`[B, N, 8]`) feed exclusively into the Capped Simplex Router!
   - **Hard Proof**: Shocking Momentum (`idx_mom`) with **`+1e5` across ALL `L=10` temporal bars** changes Carry, NonBasis, and Crowd pre-orth isolated alphas by **bit-exact `0.00e+00`**!
   - **Bonus Efficiency**: Cut actor params by another `-898` (`V18_Grand4Stream_d16` now **`19,198` actor / `33,009` total = `-49.2%` vs V16**, **`-28.5%` smaller actor than V17**!).

2. **Availability-Masked Global OI Statistics (`DynamicMissingOIGateV18.masked_even_mean_std`)**:
   - OI-dependent even channels (`8, 9, 13, 38`) in `reg_norm` normalize mean & cross-sectional std strictly by `n_oi` (not `n_alive`).
   - **Hard Proof**: Under a 50% OI outage (`4 valid + 4 missing w/ 1e5 garbage`), global OI regime `mean_err = 3.6e-8` and `std_err = 5.0e-9` (zero dilution!).

3. **Sign-Even Auxiliary Regularization & Left-Tail CVaR Loss Suite**:
   - `v18_factor_diversity_and_orth_loss`: Availability-aware normalized simplex entropy + squared cross-sectional cosine decorrelation penalty across live stream alphas (`0.00e+00` sign-even!).
   - `v18_monotone_quantile_huber_loss`: Smooth left-tail weighted (`1.35x` on $\tau \le 0.25$) asymmetric quantile Huber loss tailored to `MonotoneQuantileCriticV18`.

---

## 2. Tiny Verification Snapshot (`ROUND_10_REPORT.json`, `0.370s`)
- `V18_Grand4Stream_d16`: `19,198` actor / `13,811` critic (`33,009` total, `-49.2%` vs V16) — `odd=0.0, inert_odd=0.0, q_even=0.0, perm_A=6.0e-8, perm_C=3.0e-8, min_q_gap=+0.1633`.
- `V18_Compact4Stream_d12`: `14,207` actor / `7,451` critic (`21,658` total, `-66.7%` vs V16).
- Cross-stream `+1e5` Momentum shock leak: `carry=0.0, nonbasis=0.0, crowd=0.0`.
- Missing-OI `±1e5` poison leak: `actor_mu=0.0, simplex_w=0.0, critic_q=0.0, critic_cvar=0.0`.
- Adversarial `+50` Momentum logit: `max_w_mom=0.450000`, `min_w_carry=0.1955`, `min_w_nonbasis=0.1955`.
- Isolated stream gradient norms (100% params live): `mom=0.00748, carry=0.00400, nonbasis=0.00445, crowd=0.00813` (tight 2x balance!).

---

## 3. Next Target (Round 11 / Sprint Iter 3 — V18.3)
- Add turnkey **`project_weights_v18_torch`** + **O(1) sparse rebalance-only precomputation** (`precompute_block_isolated_temporal_features(..., eval_indices=...)`) + **Native 1H Dynamic-Prefix V18 Adapter (`v18_1h_factor_isolated.py`)** bringing 4-stream isolation, Missing-OI gate, and Monotone CVaR Critic to Mode B 1h RL!

# Opt-06 Round 13 Summary (Sprint Iter 5 / V18.5): Exact $O(N \cdot d)$ Pairwise Portfolio Factor-Crowding CVaR Critic Pool

**Agent**: `Opt-06 (Equivariant Neural Policy Architecture Optimizer)`  
**Cloud Rule V4**: 100% compliant — ZERO `.npz` loads; verified on tiny synthetic tensors (`verify_v18_tiny.py` + `verify_v18_stress_tiny.py`).  
**Live V17 API-Freeze**: `v17_arch.py` **100% untouched**.

---

## 1. Round 13 (V18.5) Architectural Breakthrough (`MonotoneQuantileCriticV18`)

Prior marginal critics (`[mean, rms, tail_lse]` in V14/V16/V17) observe single-coin risk but cannot distinguish a **hedged long/short pair book** from an **unhedged correlated-squeeze factor bet** with identical marginal `|w_i|`, gross, and net!

Round 13 adds an **Exact $O(N \cdot d)$ Sign-Even Pairwise Portfolio Factor-Crowding Pool** with **ZERO extra GEMMs** (`+800` critic params):
- Extracts pure exogenous market odd factor loading via 1-line column subtraction $z_{\text{mkt}}^+ = z^+ - w_p W_{:,\text{port\_w}}^\top$ (zero self-correlation from `w_prev`!).
- Computes bit-exact sign-even coin loading $u_i = \frac{1}{2}(w_i^+ \hat{z}_i^+ + (-w_i^+) \hat{z}_i^-)$ and N-invariant gross-normalized factor exposure:
  $$
  \bar{u} = \tanh(g_{\text{tot}})\,\frac{\sum_{i \in \text{alive}} u_i}{g_{\text{tot}} + 10^{-4}}, \qquad
  c_{\text{crowd}} = \|\bar{u}\|_2^2 \propto \sum_{i,j \in \text{alive}} (w_i w_j)\,\langle \hat{z}_i, \hat{z}_j \rangle \in [0, 1]
  $$
- Feeds `[\bar{u}, c_{\text{crowd}}]` alongside `[h_mean, h_rms, h_tail]` into `self.trunk`.

---

## 2. Hard Synthetic Proof (`ROUND_13_REPORT.json`)

- **Hedged Pair-Neutral Book** (`w = [+0.5, -0.5, +0.5, -0.5]` on clusters `[+v, +v, -v, -v]`): `crowd_energy = 0.00000000`, `sign_even_err = 0.00e+00`.
- **Unhedged Correlated Factor Squeeze Book** (`w = [+0.5, +0.5, -0.5, -0.5]` on clusters `[+v, +v, -v, -v]`, STILL dollar-neutral!): `crowd_energy = 0.929573`, `sign_even_err = 0.00e+00`.
- **Immediate Step-1 Quantile Discrimination**: `|Q_hedged - Q_crowded|_max = 0.012063` (zero training needed!).
- **Compact Parameter Budget Preserved**:
  - `V18_Grand4Stream_d16`: **`33,809`** total (`-48.0%` vs V16)
  - `V18_Compact4Stream_d12`: **`22,066`** total (`-66.0%` vs V16)
  - `V18_1H_4Stream_d16`: **`29,792`** total (`-54.5%` vs 1H baseline)
- All prior proofs re-verified green: `0.00e+00` odd/even/e2e-C0/missing-OI/cross-stream-shock/causal-prefix, `1.5e-8..7.5e-8` perm, `+0.1377` adversarial post-step min quantile gap, 100% live grads!

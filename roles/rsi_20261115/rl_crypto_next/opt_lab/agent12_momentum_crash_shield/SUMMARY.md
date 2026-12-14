# Opt-12 (`agent12_momentum_crash_shield`) — Momentum-Crash & Factor-Rotation Shield Lab

> **Round 5 Milestone (Finalized & Fuzz-Hardened)** | Strictly isolated to `roles/rsi_20261115/rl_crypto_next/opt_lab/agent12_momentum_crash_shield/`
> **Cloud Rule V4 Compliant**: ZERO historical bundle backtests on Mac; local validation uses tiny synthetic tensors (`T <= 64, N <= 8`, `< 1.1s` actual test compute across 18 tests including 16 adversarial fuzz worlds) while full historical `u16_4h` / `u60_4h` / disjoint `u44_4h` (`<= 2026-09-01`) benchmarks are exported cleanly into `colab_bench_spec.json` (`v1.3`) + `colab_bench_runner.py` for `Opt-16` Colab CPU execution.

---

## 1. Core Architecture & First-Principles Physics

Standard equity momentum-crash indicators (e.g., `r_mkt < 0`) violate cross-sectional sign-odd symmetry (`w(-X) = -w(X)`). Every detector here is formulated as a **strictly sign-even (`0.00e+00` FP32)** product/correlation of sign-odd signals or sign-even market channels:

1. **Winner–Loser Correlation Breakdown + 1-Bar Flash Shock-Gap Guard (`h_wl_rev`)**:
   - Realized cross-sectional momentum IC $c_t = \text{corr}_{\mathcal{A}_t \cap \mathcal{A}_{t-1}}(\tilde{m}_{t-1}, r_t / \sigma_{t-1})$ tracked via fast (`span=10`) vs slow (`span=60`) causal EWMAs + fast-vs-slow cross-sectional whip $-\text{corr}_{\mathcal{A}_t}(m^{\text{slow}}_t, m^{\text{fast}}_t)$ + instantaneous 1-bar shock-gap guard $\text{relu}(z^{\text{crash}}_{1b} - 2.2) \cdot \text{relu}(-c_t)$ (strictly zero on calm bars, immediate bar-1 jump on flash reversals).
2. **Sign-Symmetric Daniel–Moskowitz Rebound-Vol Asymmetry (`h_rebound_asym`)**:
   - Market snapback opposition $\text{relu}(-M^{\text{ew}}_{t-1} \cdot R^{\text{fast}}_t)$ paired with momentum-factor downside-vs-upside semi-variance asymmetry and Barroso–Santa-Clara momentum vol expansion.
3. **Chunked Exact Joint-Alive Lou–Polk Comomentum + Missing-OI Resilience (`h_crowding`)**:
   $$\overline{\text{CoMom}}_t = \frac{\sum_{i \neq j \in \mathcal{A}^{\text{joint}}_t} u_{t-1, i} u_{t-1, j} \, \rho^{\text{idio}}_{t, ij}}{\max\big((\sum_i |u_{t-1, i}|)^2 - \sum_i u_{t-1,i}^2,\; 10^{-8}\big)} \in [-1, +1]$$
   - Chunked (`comom_chunk_size=512`, **22x lower RAM on `u60_4h`**: `<= 65 MB` vs `1.4 GB`) with exact joint-alive conditional means and variances per coin pair (Cauchy–Schwarz bounded under asynchronous listings).
   - **Availability-Aware Missing-OI & Missing-LSR Resilience (`Opt-13` synergy)**: tracks strictly causal sign-even modality availability (`oi_availability`, `lsr_availability`), dynamically renormalizing `crowd_vec` across live Funding/Basis/LSR feeds and seamlessly falling back to `0.55 * v_surge + 0.45 * prem_abs` when `oi_d42` is absent — zero amplitude loss and exact `0.00e+00` sign-oddness even under 100% OI/LSR outage.
4. **Joint Funding–Momentum Squeeze Hazard (`h_squeeze_joint` + `squeeze_env` + `squeeze_ramp`)**:
   - Separates pure momentum crashes from `26JulAug`-style funding-carry squeezes so Carry is protected during pure momentum crashes and discounted toward **Basis + Non-Basis + Cash** during joint funding squeezes.

---

## 2. Four Drop-In Interfaces (Strictly Scale-Down-Only `<= 1.0` + Hard C0 `MaxNet <= 0.05`)

- **Mode A (`apply_momentum_crash_pillar_rotation`)**: Smooth convex simplex rotation from Momentum (or auto-detected momentum-tilted sleeves) into orthogonal Carry / Basis / Non-Basis sleeves, `total_alloc <= 1.0`, strict gross non-expansion vs base blend, and Heavy-Side Hard-C0 (`MaxNet <= 0.05` / `ExactZC 0.0000`).
- **Mode B (`apply_momentum_crash_shield_single`)**: 2D Orthogonal Gram-Schmidt surgical shield ($W_t = W^{\text{mom}}_t + W^{\text{carry}\perp\text{mom}}_t + W^{\text{basis+nonbasis}}_t$) with guaranteed Pythagorean L2 & explicit L1 non-expansion (`<= 1.0`).
- **Mode C (`MomentumCrashShieldTorch`)**: Differentiable FP32 (`allow_tf32=False`) PyTorch mirror with both precomputed-gate (`forward_single` / `forward_pillars`) and **GPU-native zero-sync end-to-end (`compute_fast_crash_gates_torch` / `forward_end_to_end_single`)** methods preserving exact `0.00e+00` forward AND backward gradient sign-oddness across variable `N` and batch dimensions.
- **V18 Direct Hook (`apply_momentum_crash_shield_causal` / `apply_crash_shield`)**: Auto-discovered at runtime by `Opt-11` (`models_v18_gpu.py`). See [INTEGRATION_BLUEPRINT.md](INTEGRATION_BLUEPRINT.md).

---

## 3. Local Synthetic Verification (Round 5: 18/18 PASS, incl. 16 Adversarial Fuzz Worlds)

| Verification Gate (`T <= 64, N <= 8`, Mac CPU, ZERO historical bundles) | Result |
|---|---|
| `py_compile` all 4 modules + Cloud Rule V4 interlock (blocks local historical execution) | PASS |
| Exact FP32 sign-odd (`W(-X)+W(X)`) & sign-even hazard (`H(-X)-H(X)`), Mode A/B/C + V18 hook | `0.00e+00` PASS |
| Exact prefix causality (`< t0`) across chunk boundaries (`chunk=16`) + `extra_signal_lag=1` | `0.00e+00` PASS |
| Coin-permutation equivariance (`< 1e-6`) & pillar-key-order invariance (`0.00e+00`) | PASS |
| Strict scale-down-only (`<= 1.0`, `total_alloc <= 1.0`, L1 & L2 non-expansion) + Hard C0 (`MaxNet <= 0.05`/`0.0`) | PASS (6/6 presets) |
| Walsh-Hadamard 2D Gram-Schmidt selective shielding (pure mom crash vs funding squeeze) | PASS |
| Chunked exact joint-alive Comomentum under asynchronous listings (`chunk=12` vs `512` `< 1e-6`) | PASS |
| GPU-native pure-PyTorch `forward_end_to_end_single` (batched `B=2`, forward + backward grad sign-odd, prefix causality, coin perm, C0) | `0.00e+00` PASS |
| **4-Regime Synthetic Stress Battery**: Calm Persistent Trend (`>= 90%` transparent, `mean_scale >= 0.99`), 1-Bar Flash Shock-Gap (`h_wl_rev > 0.75`), Missing-OI/LSR Crash (`0.00e+00` sign-odd, positive crash PnL delta), High-Vol Chop (bounded step `< 0.08`) | 4/4 PASS |
| **16-World Adversarial Randomized Fuzz Suite** (`N=2..8, T=8..32`, ties, all-dead/1-alive bars, zero-var coins, OI outage, spikes): caught & fixed real off-rebalance coin-delisting Hard-C0 net-violation bug (`0.0782 -> <= 0.0500`) | 16/16 PASS |
| **Live Cross-Agent Composition (`Opt-12 -> Opt-18`)**: exact `0.00e+00` FP32 sign-odd, `0.00e+00` prefix causality, non-expansion, Hard C0 | PASS |
| `Opt-16` spec `v1.3` firewall + symbol resolution + `--synthetic-smoke` + zero forbidden lockbox tokens | `FIREWALL=True, 8/8 symbols, 1 CPU cmd, banned_hits=0` PASS |

---

## 4. Machine-Readable Verification & Artifact Manifest

- Full SHA-256 manifest & invariant audit recorded atomically in `VERIFICATION_REPORT.json` (+ `VERIFICATION_REPORT.json.sha256`, `sha256=b979931d6c3c4973...`).
- Files delivered inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent12_momentum_crash_shield/`:
  - `__init__.py`
  - `momentum_crash_shield.py`
  - `colab_bench_runner.py`
  - `test_momentum_crash_shield.py`
  - `colab_bench_spec.json`
  - `INTEGRATION_BLUEPRINT.md`
  - `VERIFICATION_REPORT.json` (+ `.sha256`)
  - `SUMMARY.md`

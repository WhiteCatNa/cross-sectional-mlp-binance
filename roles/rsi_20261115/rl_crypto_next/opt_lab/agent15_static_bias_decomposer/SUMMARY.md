# Agent 15 (`Opt-15`): Static-Coin-Bias Neutralization & Dynamic-Timing Lab

> **Strict Isolation**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent15_static_bias_decomposer/`
> **Cloud Rule V4 Compliance**: Zero historical bundle execution on Mac. Local verification strictly limited to `py_compile`, tiny synthetic unit tests (`T <= 64, N <= 8`, **15/15 PASS in 2.46s**), 5-archetype synthetic stress (`0.094s`), and live `Opt-15 × Opt-18` joint synthetic stress (`0.067s`). All historical `<= 2026-09-01` benchmarks exported cleanly to `colab_bench_spec.json` (`v2.0.0`, 100% firewall + symbol + CLI verified directly against `Opt-16`).

---

## 1. Core Scientific & Mathematical Contributions (Rounds 1–3)

Even strictly sign-odd policies ($f(-X) = -f(X)$) can accumulate persistent per-coin static weight tilts $\hat{W}_{\text{static}, t, i}$ when crypto assets carry multi-month secular drift or persistent funding carry. When downstream risk layers (pro-cyclical vol-targeting **or even un-levered scale-down-only shields**) modulate gross exposure $m_t$ on top of a static coin vector $W_t = m_t c$, volatility timing can **artificially inflate Sharpe on pure static coin drift** even when genuine cross-sectional timing alpha is zero.

### A. Strictly Causal Static Weight Bias Estimators (`estimate_causal_static_bias_np` / `_torch`)
- Enforces hard strict causal lag (`lag >= 1`, validated; `lag = 0` raises `ValueError`): at bar $t$, $\hat{W}_{\text{static}, t}$ reads **ONLY** $\{W_s, A_s : s \le t - \text{lag}\}$.
- Four bit-exact estimators (`ewma`, `sma`, `expanding`, `multi_ewma`) using incremental **Welford-Finch variance updates** & anchored residuals:
  $$\mu_s = \mu_{s-1} + \beta_s (W_s - \mu_{s-1}), \qquad v_s = (1 - \beta_s)\!\left(v_{s-1} + \beta_s (W_s - \mu_{s-1})^2\right)$$
  - Strictly non-negative $v_s \ge 0$ (zero catastrophic cancellation).
  - **Bit-exact `0.00e+00` constant-weight fixed point** ($\mu_s \equiv c$, $v_s \equiv 0$, persistence $\rho_s \equiv 1.0$) in FP32 & FP64.
  - **Bit-exact `0.00e+00` sign-oddness** ($\mu(-W) = -\mu(W)$) and **bit-exact sign-evenness** ($\rho(-W) = \rho(W)$).
  - Pre-OOS inactive bars (`||W_t||_1 == 0`) remain strictly `0.0` and never dilute OOS warmup.

### B. Scale-Invariant Directional Dynamic Energy $E_{\text{dir}, t}$ + Online O(N) Stepper
- Normalizes active weights to unit sphere $\hat{u}_s = W_s / \|W_s\|_2$ (exact sign-odd, invariant to arbitrary positive scalar risk multipliers $m_s > 0$):
  $$E_{\text{dir}, t} := \sum_{i=1}^N v^{\text{dir}}_{t, i} = 1 - \|\bar{\hat{u}}_t\|_2^2 \in [0, 1]$$
  - Exact `0.00e+00` on constant $W_t = c$ AND `< 1e-12` (`0.00e+00` gated) on arbitrarily jumping risk-scaled static $W_t = m_t c$; `0.95+` on orthogonal dynamic timing.
  - Strictly causal ($\le t - \text{lag}$), exact `0.00e+00` sign-even, differentiable in PyTorch, and equipped with an exact **`0.00e+00` parity O(N) online stepper** (`init_dir_energy_state` + `step_directional_dynamic_energy_torch`).

### C. Exact 2-Way, 3-Way Orthogonal, Static Net/XS, Shapley-Net & Multi-Horizon Audit
- Unready-separated exact partition (cold-start warmup bars never contaminate orthogonal timing):
  $$W_t = W_t^{\text{unready}} + \underbrace{\hat{W}^{\text{static-net}}_t + \hat{W}^{\text{static-xs}}_t}_{\hat{W}_{\text{static}, t}\text{ (Market Net + Coin-Selection Bias)}} + \underbrace{(\gamma_t - 1)\hat{W}_{\text{static}, t}}_{\text{Static-Direction Scaling } W^{\text{scale}}_t} + \underbrace{(W_t - \gamma_t \hat{W}_{\text{static}, t})}_{\text{Pure Orthogonal Timing } W^{\text{ortho}}_t}$$
  with $\gamma_t = \langle W_t, \hat{W}_{\text{static}, t}\rangle / \|\hat{W}_{\text{static}, t}\|_2^2$ split into static-aligned ($\gamma_t \ge 0$) vs contrarian timing ($\gamma_t < 0$).
- **Exact identities**: weight/return residuals `< 1e-14`, additive Sharpe contributions summing to `SR_0x`, Euler variance shares summing to `1.0`, Price vs Funding static shares, **Shapley-Exact 1x & 2x Net-Return + Turnover-Cost Attribution** ($\phi_c(\text{static}) + \phi_c(\text{dyn}) \equiv C(W_{\text{ready}})$), **Causal Static-Scaling Placebo** (`audit_risk_layer_inflation_np`), and **Multi-Horizon Static-Decay Spectrum** (`audit_multi_horizon_spectrum_np`, `H = 24..504`).

### D. Shrinkage Layer, Risk-Layer Shield Wrapper, V18 Hook & Sign-Even Regularizer
- **`CausalStaticBiasShrinkageLayer` / `apply_causal_static_shrinkage_np`**: 4 modes (`additive`, `coin_aligned_cap`, `orthogonal_aligned`, `adaptive`), branchless differentiable Hard C0 projection (`heavy_side` / `uniform`, `MaxNet <= 0.05` & `ExactZC = 0.0000`), exact `0.00e+00` zero-output on constant portfolios (`lambda=1.0`), bit-exact `0.00e+00` online `step()` vs batch `forward()` parity.
- **`StaticDriftShieldedRiskWrapper` / `shield_risk_layer_np`**: wraps ANY causal risk overlay (`pre` / `post` / `sandwich`) + `E_dir` gate + Hard C0.
- **Drop-In V18 Hook (`apply_static_bias_neutralizer_causal` / `neutralize_static_bias_causal`)**: exact signature match for `Opt-11`'s `models_v18_gpu.py` (float32, Hard C0, zero pre-OOS dilution).
- **`CausalStaticBiasRegularizer`**: exact `0.00e+00` sign-even differentiable training penalties (`static_l2`, `static_ratio`, `persist_hinge`, `online_align`).

---

## 2. Live `Opt-15 × Opt-18` Joint Composition Stress (`T=64, N=8`, `0.067s`, `ROUND_3_JOINT_STRESS_REPORT.json`)

Evaluates `Opt-18`'s real `apply_scale_down_tail_shield` standalone vs wrapped inside `Opt-15`'s `StaticDriftShieldedRiskWrapper` across calm-to-crash synthetic regimes:

| Case | Raw (`1x SR / MDD / Static% / E_dir`) | `Opt-18` Alone (`1x SR / MDD / ΔSR_0x / StatInfl% / Flag`) | **`Opt-15 × Opt-18` Joint (`1x SR / MDD / Static% / PureTiming SR / Gate`)** |
|---|---|---|---|
| **J1 Pure Static Drift** | `9.83 / -3.75% / 100.0% / 0.000` | `21.63 / -1.31% / +11.95 / 96.7% / FLAGGED` | **`0.00 / 0.00% / max\|W\|=0.000000 / Gate=0.000` (100% Blocked!)** |
| **J2 Mixed 50/50** | `5.99 / -3.30% / 85.3% / 0.584` | `15.87 / -0.98% / +10.08 / 43.0% / False` | **`9.46 / -0.82% (-0.16pp) / 34.9% (-50.4pp) / +7.27 / Gate=0.934`** |
| **J3 Pure Dynamic Timing** | `2.36 / -1.88% / -8.5% / 0.951` | `11.56 / -0.55% / +10.21 / -7.3% / False` | **`12.14 (+0.58!) / -0.46% (-0.09pp!) / -11.2% / +16.96 / Gate=0.958`** |

Joint composition preserves **exact `0.00e+00` sign-oddness** under simultaneous `(-W, -ret, -funding)`, **exact `0.00e+00` prefix causality** (`< t0`), **exact `0.00e+00` static-portfolio zero-output**, and **Hard C0 compliance**.

*(See also [`ROUND_2_SYNTHETIC_REPORT.json`](./ROUND_2_SYNTHETIC_REPORT.json) for the 5-archetype Pro-Cyclical VT vs Scale-Down-Only stress benchmark.)*

---

## 3. Verified Local Invariants (`pytest -q`, 15/15 PASS in 2.46s)

| Invariant / Test | Verified Bound |
|---|---|
| Prefix causality (`< t0`, strict `< t0 + lag`) | **`0.00e+00` exact** (all 4 estimators × 4 modes × lags 1..2, `E_dir`, and live `Opt-15 × Opt-18`) |
| Sign-odd symmetry (`f(-W) + f(W)`) & sign-evenness (`E_dir`, `rho`, `L`) | **`0.00e+00` exact** (FP32 & FP64, NP & Torch, `heavy_side`/`uniform`, `ExactZC`, `Opt-15 × Opt-18`) |
| Constant-weight zero-output (`lambda=1.0`, all-alive & staggered/pre-OOS) | **`0.00e+00` exact** (FP32 & FP64, all 4 estimators × 4 modes, NP & Torch, `Opt-15 × Opt-18`) |
| Exact audit identities (2-way, 3-way, Static Net/XS, Shapley 1x/2x net, Sharpe, Euler var) | **Residuals `< 1e-14`, sums `< 1e-12`** |
| Online `step()` vs Batch `forward()` parity (Shrinkage Layer & `E_dir` stepper) | **`0.00e+00` exact** (`lag=1, 2`) |
| Hard C0 & coin-permutation equivariance | **C0 100% PASS, perm err `< 1e-13`** |
| V18 drop-in hook (`apply_static_bias_neutralizer_causal`) | **Zero pre-OOS dilution (`0.00e+00` diff vs unpadded), float32, C0 PASS** |
| `Opt-16` Colab CPU spec (`v2.0.0`) firewall, symbols & CLI check | **Firewall OK, symbols OK, 1 CPU CLI command** |

---

## 4. Artifacts in Folder

- [`static_bias_neutralizer.py`](./static_bias_neutralizer.py) — Full library & Colab CLI runner.
- [`test_static_bias_neutralizer.py`](./test_static_bias_neutralizer.py) — 15 fast synthetic unit tests (`T <= 64, N <= 8`).
- [`colab_bench_spec.json`](./colab_bench_spec.json) — `v2.0.0` Colab CPU benchmark spec for `Opt-16` (10 frozen `<= 2026-09-01` candidates, 4 pairs, 6-subperiod + Bear audits, 6-point horizon spectrum, 14-point shrinkage grid).
- [`run_synthetic_stress_round2.py`](./run_synthetic_stress_round2.py) & [`ROUND_2_SYNTHETIC_REPORT.json`](./ROUND_2_SYNTHETIC_REPORT.json) — 5-archetype synthetic stress benchmark.
- [`run_joint_opt15_opt18_stress.py`](./run_joint_opt15_opt18_stress.py) & [`ROUND_3_JOINT_STRESS_REPORT.json`](./ROUND_3_JOINT_STRESS_REPORT.json) — Live `Opt-15 × Opt-18` joint composition stress benchmark.
- [`__init__.py`](./__init__.py) — Clean package exports.

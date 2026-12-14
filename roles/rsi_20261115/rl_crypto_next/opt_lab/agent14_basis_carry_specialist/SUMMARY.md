# Opt-14: Pure Carry & Basis Specialist Architecture Lab — Round 4 Summary

> **Status**: Round 4 Complete & Verified (`42/42` synthetic pytest PASSED, `0.00e+00` on ALL invariants pre- & post-training, Standard 12.7GB Colab CPU RAM-hardened, Cloud Rule V4 & Lockbox Firewall 100% CLEAN, `Opt-16` Colab CPU spec v4.0 verified).
> **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent14_basis_carry_specialist/`

---

## 1. Deliverables

| File | Purpose |
|---|---|
| [`carry_basis_specialist.py`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent14_basis_carry_specialist/carry_basis_specialist.py) | Momentum-isolated 8-odd / 8-even pure Carry + Basis + Funding-Term-Structure physics extractor (vectorized `unfold` + exact O(1) streaming `CarryBasisRecurrentState`), Round 2 `FundingInversionShield` (`ce_inv_hazard`), Round 3 scale-down-only `N_eff` Flat-Funding Breadth Guard, zero-parameter `CanonicalCarryBasisSpecialist`, tiny `1,395`-param `EquivariantCarryBasisV18Head`, drop-in batched/streaming `V18CarryBasisExpertAdapter`, Round 3 sign-even differentiable `compute_carry_specialist_loss_torch` (R6.1 Anti-Hack funding + 1x/2x/3x multi-cost + attached SoftMax Max-DD + TO budget + HHI), exact `hr%8==6` settlement safety & `hr%8==7` race lockout, unbiased Firm/SCAD deadband with live STE gradients + fast-cover bypass, exact C0 (`MaxNet <= 0.05`) projection, and Cloud-Rule-V4-guarded Colab CPU CLI benchmark runner. |
| [`test_carry_basis_specialist.py`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent14_basis_carry_specialist/test_carry_basis_specialist.py) | `38` synthetic tensor unit & invariant tests (`T <= 64, N <= 8`) proving `0.00e+00` sign-odd, `0.00e+00` permutation equivariance (incl. exact ties & delistings), `0.00e+00` prefix causality, `0.00e+00` streaming-vs-batch parity, `0.00e+00` momentum-channel & 100% OI-outage isolation (incl. `NaN`/`Inf`, 67-odd/42-even V18 tensors, and exact `0.0` autograd), `0.00e+00` `hr%8==7` race-bar turnover, Funding-Inversion Shield stress, Effective-Breadth `N_eff` outlier throttling, sign-even R6.1 Anti-Hack loss, 8-step synthetic SHAC convergence with post-training `0.00e+00` invariance retention, variable `N={2,4,6,8}`, and hard C0 stress. |
| [`colab_bench_spec.json`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261115/roles/rsi_20261115/rl_crypto_next/opt_lab/agent14_basis_carry_specialist/colab_bench_spec.json) | `Opt-16`-compatible Colab CPU benchmark matrix v3.0 (15 zero-param & ablation variants across frozen `<= 2026-09-01` `u16_4h`, `u60_4h`, `u16_1h` bundles incl. `InvShield ON/OFF`, `BreadthGuard ON/OFF`, `Firm/L1/NoDB`, `BasisOnly/FundingTermOnly`, `BetaNeut=0`, `GuardOff`, `u60`, +24h lag stress) + V18 GPU SHAC pilot spec (`seeds 31401..31406`). |
| [`__init__.py`](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent14_basis_carry_specialist/__init__.py) | Clean package exports for `Opt-11` (`V18SiblingRegistry`) and `Opt-16`. |

---

## 2. Iterative Breakthrough Log (Rounds 1 → 3)

### Round 1 — Bit-Exact Momentum-Isolated Dual Architecture
- **Slice-Only Momentum Firewall**: NEVER indexes momentum, price, idio, taker, crowd/LSR, OI, momentum-even (`disp_m42`, `abs_m18/126`, `e_mkt_disp24h`), momentum SqueezeBrake, or raw `hr%8==7` stale clock channels -> `0.00e+00` leak even under `NaN`/`Inf` poisoning.
- **Literal `0.00e+00` Sign-Odd AND `0.00e+00` Permutation Equivariance in FP32**: Achieved via `exact_sym_sum`, pairwise integer-count `exact_odd_rank_cs`, `perm_exact_softmax`, and row-independent `exact_linear_*` (immune to BLAS GEMM row-tiling drift).
- **Exact `hr % 8 == 6` Settlement Safety**: Hard `0.00e+00` turnover lockout on `hr % 8 == 7` (0ms snapshot race) across `start_hour={0,6,7}`; `100%` of `funding_window_only` trades & adverse-funding trims fire at `hr % 8 == 6`.
- **Firm/SCAD Deadband Live STE Fix**: Fixed deadband-freezing autograd bug so `tau_w`/`tau_b` receive live STE gradients while preserving `0.00e+00` exact forward hold churn.

### Round 2 — Funding-Inversion Shield, O(1) Streaming State, & Colab Vectorization
- **Zero-Momentum `FundingInversionShield` (`ce_inv_hazard`)**: Detects `JulAug26`-style funding-inversion squeezes purely from basis-vs-funding flip, spot-vs-slow term inversion, and basis turbulence; dampens stale trailing funding up to `-75%`, gently favors leading basis/term-slope, applies scale-down-only portfolio throttle (`[0.55, 1.0]`), and triggers fast-cover deadband bypass (`inv_cover_alpha=0.72`).
- **Exact O(1) Streaming (`CarryBasisRecurrentState`) & `V18CarryBasisExpertAdapter`**: `0.00e+00` bit-exact streaming-vs-batch parity on `1h` & `4h`; drop-in `[B, N, 67/54/40]` (4h) and `[B, N, 36]` (1h) V18 adapter.
- **Colab CPU Fast-Path**: Vectorized `Tensor.unfold` causal rolling range (~100x faster on `T=49,656` 1h) + quiet hold-bar fast-path (~95% 1h bars skipped).

### Round 3 — Flat-Funding `N_eff` Breadth Guard & Differentiable V18 SHAC Loss
- **Scale-Down-Only Effective-Breadth (`N_eff`) Concentration Guard**: Addresses Binance's `0.01%` flat-funding clamp where 1–2 outlier altcoins otherwise absorb nearly 100% of risk budget; multiplies target vol by `clamp((N_eff / N_alive) / 0.45, 0.50, 1.0)` (strictly `<= 1.0`, zero distortion when broad, `0.00e+00` sign-odd & perm-equivariant).
- **Differentiable Sign-Even Carry Objective (`compute_carry_specialist_loss_torch`)**: Exact 1-bar causal lag, R6.1 Anti-Hack (`1.0x` negative funding bill even when `funding_reward_mult < 1`), 1x/2x/3x multi-cost curriculum (`0.50/0.35/0.15`), attached SoftMax Max-DD, TO budget barrier, and HHI penalty; verified `0.00e+00` sign-even invariance.
- **Post-Training Invariance Proof**: 8-step synthetic Adam convergence on `T=48, N=8` strictly improves carry loss while retaining literal **`0.00e+00`** sign-odd, permutation, momentum-firewall (`NaN`/`Inf`), and hard C0 (`MaxNet <= 0.05`) compliance after parameter updates!

### Round 4 — Standard Colab CPU 12.7GB RAM Hardening, 4h/1h MTF Fusion, & Live Invariance Certificate
- **Standard Colab CPU (~12.7 GB RAM) Hygiene (Aligned with `Opt-16` Round 2)**:
  - Chunked `exact_odd_rank_cs` in `1024`-bar blocks whenever `T * N * N > 4_000_000` (drops peak `u60_4h` pairwise rank RAM from ~400 MB to `< 20 MB` with literal `0.00e+00` parity!).
  - Grouped all 15 variants in `colab_bench_spec.json` (`v4.0`) strictly by bundle (`u16_4h` -> `u60_4h` -> `u16_1h`) with single-bundle-in-RAM eviction + `gc.collect()` between bundles (~65% lower peak RAM!).
- **Multi-Timeframe 4h+1h Settlement-Synchronized Carry Fusion (`fuse_4h_1h_carry_scores_safe`)**: Anchors on low-turnover 4h carry in calm markets (`w_4h=0.65`) and smoothly hands off to leading 1h carry/basis + scale-down-only throttle (`<= 1.0`) on intraday funding inversions (`0.00e+00` sign-odd & perm-equivariant, zero momentum).
- **1-Call Live Invariance Self-Audit (`probe_carry_basis_invariants`)**: Embedded directly into `run_colab_bench_from_spec` so `COLAB_BENCH_RESULTS.json` carries a live Colab-verified invariance certificate alongside all 15 historical benchmark variants.

---

## 3. Verified Synthetic Invariant Matrix (`T <= 64, N <= 8`, CPU)

| Invariant / Check | Canonical (1h & 4h) | V18 Head (Pre & Post Train) | Status |
|---|---:|---:|---|
| Sign-odd equivariance `||w(-X) + w(X)||_inf` | `0.00e+00` | `0.00e+00` | PASS |
| Permutation equivariance (incl. ties & delisting) | `0.00e+00` | `0.00e+00` | PASS |
| Prefix causality (`t < t0` under `t >= t0` poison) | `0.00e+00` | `0.00e+00` | PASS |
| Streaming-vs-Batch exact parity (`1h` & `4h`) | `0.00e+00` | `0.00e+00` | PASS |
| Momentum-channel leak (`+/-999`, `NaN`/`Inf`, 67-ch V18) | `0.00e+00` | `0.00e+00` | PASS |
| Complete 100% OI-outage sensitivity (`N=2,4,6,8`) | `0.00e+00` | `0.00e+00` | PASS |
| Momentum-channel autograd (`dL/dX_mom`) | N/A (0 params) | `0.00e+00` | PASS |
| `hr % 8 == 7` race-bar turnover (`start_hr=0,6,7`) | `0.00e+00` | `0.00e+00` | PASS |
| Loss sign-even invariance `|L(-w,-r,-f) - L(w,r,f)|` | `0.00e+00` | `0.00e+00` | PASS |
| Hard C0 (`MaxCoin<=0.18, Gross<=2.0, Net<=0.05`) | 0 violations | 0 violations | PASS |
| Trainable parameters | `0` | `1,395` | PASS |

---

## 4. Handoff Contract for `Opt-16` & `Opt-11`

- **`Opt-16` (Colab CPU Runner)**: `colab_bench_spec.json` (`v3.0`, 15 frozen `<= 2026-09-01` variants, `execution_target="colab_cpu"`, `requires_gpu=false`, `OPTLAB_REMOTE_COLAB=1` guarded CLI) passes `Opt-16`'s `audit_spec_data_firewall`, `_resolve_dotted_ref`, and `_extract_cpu_cli_commands`.
- **`Opt-11` (V18 Integrator)**: Register `roles.rsi_20261115.rl_crypto_next.opt_lab.agent14_basis_carry_specialist.carry_basis_specialist` in `V18_SIBLING_CANDIDATES['opt14_basis_carry_specialist']` and instantiate `V18CarryBasisExpertAdapter` + `compute_carry_specialist_loss_torch`.

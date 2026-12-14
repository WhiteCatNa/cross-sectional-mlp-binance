# Opt-17: Causal Multi-Timeframe (4h + 1h) Orthogonal Fusion Lab (Round 4 Finalized)

- **Agent**: `Opt-17` (`Causal Multi-Timeframe 4h+1h Orthogonal Fusion Lab`)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent17_multi_timeframe_fusion/`
- **Compliance**:
  - **CLOUD RULE V4**: Zero historical bundle loading or heavy compute on Mac; local verification runs strictly on tiny synthetic tensors (`T <= 96, N <= 8`, **33/33 PASS in 1.24s with `-W error`**).
  - **OPT-16 LIVE PIPELINE COMPATIBILITY**: Confirmed 100% auto-discovered, firewall-clean, symbol-verified, and output-mirrored (`colab_bench_results.json`) by `Opt-16` (`HARDENED_16_SPECS_100PCT_SYMBOL_VERIFIED`), with lazy single-metric RAM caching + `gc.collect()` hygiene (`< 450 MB` peak RAM on Standard 12.7 GB Colab CPU).
  - **WRITE ISOLATION & FROZEN SCOPE**: All deliverables strictly isolated inside `agent17_multi_timeframe_fusion/`; strict frozen allowlist (`<= 2026-09-01` bundles only).

---

## 1. Root-Cause Proof: Why Naive 50/50 (`+2.63 -> +2.36`, `26JulAug = -1.07`) Failed

1. **Collinear Signal Dilution ($\rho \approx 0.67\text{--}0.74$)**:
   By Markowitz / Grinold-Kahn Information-Ratio algebra, optimal relative risk weight is $\sigma_1^* / \sigma_4^* = (S_1 - \rho S_4) / (S_4 - \rho S_1)$. With $S_4 = 2.63$, $S_1 = 1.54$, $\rho = 0.74$, the numerator is $-0.41 < 0$: naive 50/50 donates half of the 4h risk budget to a noisier collinear clone of 4h (and InvVol/InvCorrDD donated ~70% to lower-vol 1h, plunging to `+2.05` and `26JulAug = -2.17`).
2. **Stale Slow-Carry Residual Drift & Squeeze Bleed (`26JulAug = -1.07`)**:
   In `26JulAug`, frozen slow 1h carry/crowd (`H1V2_Fam2`, `w_ac_168h = 0.929`) bled `-4.79` SR against adverse 168h idiosyncratic momentum, while agile uncorrelated `H1V2_Fam4` (`PurePrice`, `corr = 0.37`) posted **`+1.01` SR**.
3. **Cross-Family Redundancy & 1h VR Sharpe Inflation**:
   - Correlated macro 1h families (`Fam1 + Fam2`) double-count each other if combined without decorrelation, swamping unique orthogonal `Fam4`.
   - Evaluating slow/step-held 1h blends on raw 1h bars inflates Sharpe by $\sqrt{\mathrm{VR}_4}$ whenever intraday serial correlation gives $\mathrm{VR}_4 = \mathrm{Var}(r_{4h}) / (4\,\mathrm{Var}(r_{1h})) > 1$.

---

## 2. Architecture Summary (`mtf_orthogonal_fusion.py`)

1. **Strict `+3h` Causal 4h -> 1h Aligner (`align_4h_to_1h_strict_plus3h`)**:
   - Maps 4h bar `open_time = t0` (closing at `t0 + 4h`) exclusively to 1h bars `[t0 + 3h, t0 + 4h, t0 + 5h, t0 + 6h]` with stale-gap protection (`max_age_hours = 4`) and explicit poisoning audit (`verify_plus3h_alignment_zero_lookahead` -> **`0.00e+00`** pre-cut diff).
2. **Causal Risk-Metric Gram-Schmidt + High-Pass Innovation Orthogonalizer (`orthogonalize_1h_against_4h`)**:
   - Extracts $w_{1h, \perp, t} = w_{1h, t} - \beta_t w_{4h, t}$ under causal ex-ante covariance $\Sigma_t$ (`cov_shrunk`), diagonal variance, Euclidean, or causal realized return beta (`cov_inst`, `cov_ewma`, `cov_hybrid`, `ret_ewma`, `dual_cov_ret`), guaranteeing exact zero ex-ante covariance $w_{4h, t}^\top \Sigma_t w_{1h, \perp, t} = 0$ (`< 1e-12` both pre- and post-HP re-orthogonalization).
   - **One-Sided Non-Negative Cone Projection (`nonneg_beta=True`)**: strips positive collinear overlap while preserving genuine anti-correlated reversal hedges ($\beta_t < 0$).
   - **Causal High-Pass Innovation Filter (`apply_causal_highpass_innovation_filter`)**: $w_{\perp, t}^{\text{hp}} = w_{\perp, t} - \kappa_{\text{hp}}\,\mathrm{EWMA}_{H_{\text{hp}}}(w_{\perp, t})$ strips frozen multi-week static residual drift (curing `Fam2`-style trapped inertia) while preserving agile 4h–168h orthogonal 1h alpha.
   - **Bounded Soft Vol-Matching (`resid_sin_floor=0.35`)**: collapses collinear noise smoothly to zero when $\sin\theta \to 0$.
3. **Squeeze-Gated Asymmetric MTF Blender + Symmetric Cross-Family Decorrelation**:
   - **Exact Realized-Residual Pythagorean Variance Preservation**:
     $$w_{\text{mix}, t} = \frac{w_{4h, t} + \text{res\_exec}_t}{\sqrt{1 + \|\text{res\_exec}_t\|_{M_t}^2 / \|w_{4h, t}\|_{M_t}^2}}$$
     Guarantees exact `0.00e+00` anchor shrinkage on collinear clones (`w_1h = c * w_4h => w_mix == C0(w_4h)`) and zero variance creep.
   - **Causal 4h-Compounded James-Stein Optimal-IR Allocator (`alpha_mode='james_stein_ir'`)**: updates Bayesian-shrunk $\hat{S}_{\perp}^{\text{shr}} / \hat{S}_{4}^{\text{shr}}$ strictly on completed UTC 4h-compounded blocks (zero 1h VR inflation inside the online allocator!).
   - **Round 3 Symmetric Inverse-Overlap Cross-Family Decorrelation (`compute_symmetric_family_decorr_weights`)**:
     $d_{t, k} = g_{t, k} / (1 + \sum_{j \neq k} g_{t, j} \max(0, C_{t, kj})^{\gamma})$ with unbiased first-bar pair initialization — exact `0.00e+00` family-key-order invariance, clone-immune (2 redundant clones split `0.50/0.50` while unique `Fam4` keeps `1.00`), and preserves anti-correlated hedges.
   - **4-Pillar Squeeze Gate + Asymmetric Hysteresis + Round 3 Vol-Weighted Off-4h Piggyback SCAD Firm-NTB**:
     - Pillars: `s_id168_resid` Schmitt hysteresis (`26JulAug` trap detector), `s_sq_resid`, vectorized `mkt_vrat/z1`, trailing IR + 30d rolling DD (zero freeze).
     - Instant 0h-lag emergency squeeze cuts + calm 4h-boundary (`hour % 4 == 3`) recovery + vol-weighted SCAD Firm-NTB (`(vol_ref_i / med)^0.60`, `1.5x` wider on off-4h hours to piggyback residual trades onto 4h rebalance ticks, cutting synthetic noisy hourly churn by `> 30%`!).
     - Exact pos-neg sorted float64 Hard C0 projection (`max_coin <= 0.18, max_gross <= 2.0, max_net <= 0.05` & `ExactZC = 0.0000`, `dead == 0.0`, `pre_oos == 0.0`).
4. **Honest UTC 4h-Compounded Evaluator + Newey-West HAC (`eval_mtf_utc4h_compounded`)**:
   - Evaluates ALL primary metrics strictly on **UTC 4h-compounded returns (`BARS_PER_YEAR_4H = 2190`)**, including Bartlett Newey-West HAC 4h Sharpe (`nw_sharpe_4h`, `nw_tstat_4h`, `nw_lrv_ratio_4h`), explicit `vr_4h` & `sr_1h_1x_diag - sr_4h_1x`, 7d paired block bootstrap, and 252-split CSCV/PBO.

---

## 3. Local Verification Scorecard (Synthetic Tensors `T <= 96, N <= 8`)

| Check | Result |
|---|---|
| `py_compile` + `pytest -W error -q` | **33/33 PASS in 1.24s (0 warnings)** |
| Strict `+3h` alignment zero-lookahead poison audit | **`0.00e+00`** |
| Prefix causality (all 5 ortho modes × `fixed_gated`/`james_stein_ir` + HP + multi-family) | **`0.00e+00`** |
| FP32 sign-odd & coin-permutation equivariance (Standard C0 & ExactZC `0.0000`, HP + JS-IR + Decorr + Off-4h NTB) | **`0.00e+00`** |
| Exact `Sigma_t`-metric Gram-Schmidt orthogonality (pre- & post-HP re-ortho) | **`< 1e-12`** |
| Collinear clone immunity (`w_1h = 1.35 * w_4h`) & counter-hedge preservation | **`max_abs_diff < 1e-6` vs `C0(w_4h)`** |
| Round 2 HP drift-trap cure, JS-IR separation & Multi-Family `Fam4` vs `Fam2` routing | **PASS (strictly beats Naive 50/50 & 4h-only)** |
| Round 3 Symmetric cross-family decorrelation (`0.50/0.50` twin split vs `1.00` unique, `0.00e+00` key-order) & Off-4h NTB (`>30%` churn cut) | **PASS** |
| Extreme fuzzing (all-dead bar, single-alive coin, NaN/Inf, pre-OOS warmup leak) | **PASS (`0 warnings`, `c0_pass=True`)** |
| `Opt-16` live firewall, CLI extractor & symbol resolution self-audit | **PASS** |
| End-to-end `run_colab_benchmark_spec` synthetic dry-run (2-sleeve, native-4h `+3h`, multi-fam, optional skip, atomic JSON + `.sha256`) | **PASS** |

---

## 4. Handoff to `Opt-16` (`colab_bench_spec.json` — Ready for Colab CPU Execution)

Auto-discovered and executed by `Opt-16` via `cli_entrypoint`:
```bash
PYTHONPATH=. python3 -m roles.rsi_20261115.rl_crypto_next.opt_lab.agent17_multi_timeframe_fusion.mtf_orthogonal_fusion \
  --spec roles/rsi_20261115/rl_crypto_next/opt_lab/agent17_multi_timeframe_fusion/colab_bench_spec.json \
  --output roles/rsi_20261115/rl_crypto_next/opt_lab/agent17_multi_timeframe_fusion/colab_bench_results.json
```

Suites (`B1–B4, B6` 100% staged by `Opt-16`; `B5` graceful skip if optional Opt-07 candidate isn't staged):
- **B1**: `ModeA_4h_Baseline + ModeB_V2_1h` (9 presets incl. `HP240_JamesSteinIR` & `HP168_LowTO` vs `Naive_Eq50_50` & `CausalInvCorrDD`)
- **B2**: Multi-Family `ModeA_4h_Baseline + {H1V2_Fam1..Fam4}` (Symmetric Cross-Family Decorrelation vs `NoDecorr_Ablation` + HP + JS-IR)
- **B3**: Native 4h `V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5` (`+3h` aligned, `0.00e+00` lookahead) + Multi-Family `H1V2_Fam1..Fam4`
- **B4**: Guaranteed-staged `ModeA_1h` `Hier2L_PreStagV6_Balanced_8p5` + `ModeB_V2_1h`
- **B5** *(optional)*: Native 4h `Opt07_R4_TripleCrown_C0` (`+3h` aligned) + Multi-Family `H1V2_Fam1..Fam4`
- **B6**: 14-Point Flat-Plateau Sensitivity Grid + 252-Split CSCV/PBO + 7d Block Bootstrap + `+1h/+4h` Latency Stress

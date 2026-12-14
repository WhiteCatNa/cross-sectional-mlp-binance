# Opt-13: Missing-OI & Feed-Degradation Resilience Lab (`agent13_missing_oi_resilience/`)

> **Status**: Round 5 Complete & Verified (**29/29** tiny-tensor unit tests pass; `0.00e+00` FP32 equivariance/causality across all **13** feed-degradation regimes, V15/V16 + V17 + 1h schemas, and mid-episode onboarding/delisting lifecycles).
> **Compute & Firewall Compliance**: Strictly Cloud Rule V4 & Lockbox Firewall compliant — zero historical bundle loading or heavy training on Mac; all historical `<= 2026-09-01` benchmarks exported cleanly to `colab_bench_spec.json` + turnkey CLI `run_colab_opt13_benchmarks.py` for `Opt-16`.

## 1. Forensic Diagnosis of Upstream Feed-Degradation Fragilities

Codebase audit across `core_env.py`, `models_v13_gpu.py`, `models_v15_gpu.py`, `v17_physics_features.py`, `v17_arch.py`, `models_v17_gpu.py`, and `hourly_1h/data_1h.py` uncovered **7 concrete live & historical failure modes**:

1. **Zero-Poisoning Cross-Sectional Ranks**: `core_env._odd_rank_2d` (`rk_ls_taker`, `rk_ls_top`, `oi_rk`), `models_v15_gpu._odd_rank_vec` (`rk_ls_glob_e42`), `v17_physics_features._odd_rank_vec` (`v17_oi_pos_basis_e84`, `v17_oi_idio42_build`), and `data_1h._odd_rank_2d` rank over ALL `alive` coins even when a subset lacks OI/LSR. On skewed markets, missing coins (`0.0`) receive phantom extreme ranks (`0.6667` max error on tiny `N=8` partial-outage test!) while distorting live coins' ranks.
2. **Zombie-EWMA Freeze Bug (`v17_physics_features.py:_ewma_masked_causal`)**: When `valid[t] == 0`, both `num` and `den` shrink by `(1 - alpha)`, keeping `num / den` **frozen at the stale pre-outage value for ~580 bars (~96 days)** before snapping abruptly to `0`.
3. **42-Bar Frozen Raw-OI Lag-Echo Trap**: When Binance's raw OI feed freezes at bar `t0`, `oi_d6 = log(oi_t) - log(oi_{t-6})` hits `0.0` at `t0 + 6`, BUT `oi_d42 = log(oi_t) - log(oi_{t-42})` **keeps wobbling non-zero for 36 more bars (6 days!)** due to `oi_{t-42}`! Naive `|oi_d42| > 1e-8` (and naive `max(|oi_d6|, |oi_d42|)`) stays completely blind for 6 days of frozen OI!
4. **Naive Pointwise `|x| > 1e-8` Blindspots**: Misses frozen non-zero LSR/Taker feeds, cross-sectionally constant non-zero placeholders, degenerate 1-to-2 surviving coin subsets, and intermittent API flapping (`healthy <-> dead`).
5. **Cross-Stream OI Contamination (`CARRY_V17_FULL_IDX`) & Asymmetric Sub-Modality Mixing**: `ch57 (v17_oi_pos_basis_e84)` sits inside Carry rather than Crowd/OI; `CROWD_V17_IDX` mixes LSR (`32, 34, 52`) and OI (`58`) under a single `lsr_avail` gate.
6. **Outage-Onset Temporal Velocity Cliff & Missing-Data Exposure Inflation**:
   - Sudden outage onset creates a massive phantom negative velocity spike (`u_t - ema_fast = -ema_fast`) inside `MultiScaleCausalTemporalEncoderV17`.
   - Under partial 50% outages, degraded coins falling back from 3 streams to 2 streams suffer `+11.7%..+22.5%` RMS exposure inflation vs healthy coins (`ratio = 1.1172` without variance parity).
7. **SqueezeBrake OI Blindness**: `project_weights_v17_torch`'s `gate = clamp(0.8 * oi_p + 0.5 * v6_s, 0, 1.2)` loses up to `67%` of its trigger sensitivity when OI drops offline.

## 2. Implemented Architecture (`missing_oi_resilience.py`)

| Module | Key Capabilities (Rounds 1–3) | Exact FP32 Invariants |
|---|---|---|
| `LiveModalityAvailabilityDetector` (+ `StreamingModalityState`) | O(1)-loop **fully vectorized** `_vec_run_length` (`20x–50x` faster on `T=50k` 1h Colab bundles!) + bit-exact O(1) streaming `step(...)`. Independently monitors `oi`, `lsr`, `taker`, `funding`, `basis`: catches zero/NaN/Inf, stale frozen runs (`stale_bars=3`), **Fast-OI-Sentinel lag-echo (`oi_fast_zero_bars=2` + optional `raw_oi_level_seq`)**, cross-sectional flatness (`xs_std <= eps`), low breadth (`min_valid_coins=3`, `min_coverage_frac=0.25`), and **anti-flapping recovery confirm holdoff (`recovery_confirm_bars`) + smooth warmup ramp (`recovery_warmup_bars`)**. | `0.00e+00` causal, sign-even, perm, dead, vectorized==streaming |
| `zero_poisoning_xs_rank_torch` & `causal_masked_ewma_decay_to_zero` | Exact skew-symmetric pairwise rank strictly over `alive & mod_avail` with `sqrt_breadth` confidence shrinkage (`1.0` at 100% coverage) + autograd-clean zero-decaying causal EWMA fixing the 580-bar zombie freeze. | `0.00e+00` zero-poisoning, healthy parity, sign-odd, perm, causal |
| `ResilientFeatureSanitizer` + `recompute_resilient_v17_oi_lsr_channels` | Chunked-vectorized (`chunk_t=512`) causal sanitizer & source-level derived OI/LSR recomputer for V17 (`67/42`), V15 (`54/37`), and 1h (`36/15`) schemas + `sanitize_temporal_window` eliminating outage-onset velocity cliffs. | `0.00e+00` causal, sign-odd/even, perm, dead, chunk parity, zero NaN |
| `GracefulFallbackStreamRouter` | **2-Level Hierarchical Graceful Fallback**: Level-1 Intra-Crowd (`OI`, `LSR`, `Taker` independently RMS-locked & re-normalized!) -> Level-2 Macro-Stream (`Price`, `Funding`, `Basis`, `Crowd`, with `ch57` quarantined to Crowd/OI and `core_even_mask` isolating router logits). Exact sign-even variance parity prevents partial-outage exposure bias. | `0.00e+00` causal, sign-odd, sign-even, perm, dead |
| `ResilientV17PolicyActor` + `ResilientV17InferenceWrapper` | Both (a) full drop-in trainable V17 actor (`Sanitizer` + 2-level `GracefulFallbackStreamRouter` + cliff-guarded `MultiScaleCausalTemporalEncoderV17` + `EvenGatedPairDiffAttentionV17` + `TurnoverAwareInertialHeadV17`) AND (b) zero-retrain wrapper for existing V17/V15 checkpoints. | `0.00e+00` sign-odd/even, dead; clean differentiable grads under 100% OI outage |
| `project_weights_resilient_v17_torch` + `compute_resilient_squeeze_brake_gate` + `ModalityHealthPortfolioGuard` | Exact C0 projection (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`, `dead == 0`) with Price/Vol/Funding-Basis fallback SqueezeBrake (`0.00e+00` healthy parity), core-outage risk-budget throttling (`m_feed`), and anti-flapping transition turnover damping (`alpha_mult`, never dampening emergency squeeze covers!). | `0.00e+00` sign-odd on projected C0 weights, `0` C0 violations |
| `inject_feed_degradation` + `audit_panel_feed_degradation` + `run_colab_opt13_benchmarks.py` | 13-regime fault suite (`healthy`, `oi_100_outage`, `lsr_100_outage`, `taker_100_outage`, `full_micro_outage`, `partial_new_coins_50pct`, `stale_frozen_feed`, `frozen_raw_oi_lag_echo`, `constant_placeholder_feed`, `nan_inf_corruption`, `sudden_outage_and_recovery`, `intermittent_api_flapping`, `single_coin_survivor`) + turnkey Colab B1 runner. | Verified via `--tiny-synthetic-selftest` (`T=24, N=8`, `< 1s`) |

## 3. Tiny-Tensor Synthetic Verification Results (`T <= 48, N <= 8`, CPU)

- **Pytest suite**: `test_missing_oi_resilience.py` — **29/29 passed** (`5.82s`, covering all 13 fault modes, V15/V16 `StreamNormSimplexV15Actor` auto-schema zero-retrain wrapping, V17 `EquivariantV17GrandActor` wrapping, trainable `ResilientV17PolicyActor` C0 projection & grad flow, mid-episode new-coin onboarding & delisting lifecycle, streaming==vectorized & chunk parity, and 1h schema!).
- **Zero-Poisoning Immunity (50% missing coins on skewed live signal)**:
  - Upstream naive rank max error on missing coins: **`0.6667`**
  - `zero_poisoning_xs_rank_torch`: **`0.00e+00`** on missing coins, **`0.00e+00`** diff under `NaN`/`±999` corruption, **`0.00e+00`** healthy-feed diff vs upstream.
- **Partial 50% Outage Exposure Parity (`degraded_rms / healthy_rms`)**:
  - Without variance parity: **`1.1172`** (`+11.7%` missing-data exposure inflation)
  - With `GracefulFallbackStreamRouter(use_variance_parity=True)`: **`0.9967`** (`-0.33%` deviation from exact `1.000`!).
- **Worst-Case FP32 Invariants Across ALL 13 Fault Modes**:
  - `odd_err = 0.00e+00` | `even_err = 0.00e+00` | `caus_err = 0.00e+00` | `perm_err = 0.00e+00` | `dead_err = 0.00e+00` | `streaming_vs_vec_err = 0.00e+00` | `chunk_err = 0.00e+00`.
- **2-Level Hierarchical Fallback Verification (`--tiny-synthetic-selftest`)**:
  - `healthy`: `mean_crowd_w = 0.2045`, `mean_surv_sum = 0.7955` (`odd=0.0, even=0.0, dead=0.0`)
  - `oi_100_outage`: `w_sub_oi = 0.00e+00`, `w_sub_lsr + w_sub_taker = 1.0000`, `mean_crowd_w = 0.1160`, `mean_surv_sum = 0.8840`
  - `lsr_100_outage`: `w_sub_lsr = 0.00e+00`, `w_sub_oi + w_sub_taker = 1.0000`, `mean_crowd_w = 0.1055`, `mean_surv_sum = 0.8945`
  - `full_micro_outage`: `w_sub = 0.00e+00`, `mean_crowd_w = 0.00e+00`, `mean_surv_sum(Price+Funding+Basis) = 1.0000`

## 4. Colab CPU/GPU Benchmark Handoff (`colab_bench_spec.json` v2.0 -> `Opt-16`) & Integration Blueprint

Turnkey Colab runner (`run_colab_opt13_benchmarks.py`) & 4 legal (`<= 2026-09-01`) benchmark specs ready for `Opt-16`, plus drop-in patch blueprints in `INTEGRATION_BLUEPRINT.md`:
1. `OPT13_COLAB_B1_HIST_MISSING_OI_AUDIT_U16_U60_1H` (Colab CPU, `~0.5 min` via `--run-b1-colab`)
2. `OPT13_COLAB_B2_ZERO_RETRAIN_DEGRADATION_STRESS_V16_V17` (Colab CPU/T4, `~2.5 min` via `--run-b2-colab`, 13 fault modes)
3. `OPT13_COLAB_B3_HIERARCHICAL_4STREAM_ACTOR_TRAIN_ABLATION` (Colab L4/T4, `~6.0 min`, 6 folds)
4. `OPT13_COLAB_B4_1H_MISSING_OI_TAKER_STRESS` (Colab CPU, `~1.0 min`)

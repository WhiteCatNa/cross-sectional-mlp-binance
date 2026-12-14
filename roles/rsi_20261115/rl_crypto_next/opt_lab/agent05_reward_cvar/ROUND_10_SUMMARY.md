# Opt-05 Round 10 Summary — Scale-Invariant Bellman Critic Calibrator, Sign-Even PopArt & Cosine Cost Curriculum

## Summary
- **Diagnosis**: Closed-form Bellman return variance analysis shows 1h Mode B (`gamma=0.992`, infinite discounted sum `125.0`) has a **1.875x larger** value scale than 4h (`gamma=0.985`, sum `66.67`), and 4h `H=54` has `>1.20x` larger truncated return std than `H=24`. With hardcoded `huber_kappa=0.5`, `margin=0.02`, and `w_mono=2.5`, the critic's Huber-vs-Monotonicity balance shifts substantially across timeframes, horizons, and market volatility regimes.
- **Compliance**: Strictly Cloud Rule V4 (`7.33s` full synthetic suite on Mac), Live-V17 API-Freeze (`v17_*.py` SHA-256 unchanged), and `0` forbidden hygiene hits.

## Deliverables
1. **`v18_critic_calibrator.py` (Standalone)**:
   - `RunningBellmanScaleTracker`: cold-start-exact EMA `(mu, sigma)` tracker (`0.00e+00` FP32 sign-even on identical `+X/-X` targets, full `state_dict()` support).
   - `scale_invariant_quantile_huber_monotone_loss_v18`: zero-architecture-change normalized Quantile-Huber + Monotonicity loss (`9.5e-08` relative diff across 4h `std=4.2` vs 1h `std=15.0`).
   - `SignEvenPopArtQuantileHead`: exact output-preserving PopArt 10-quantile head (`8.34e-07` max preservation error across `12x` target jump; `<0.02` quantile crossing rate even at 1h `std=15.0`).
   - `cosine_cost_curriculum_weights`: smooth $C^1$ cosine multi-cost ramp (`warmup_frac=0.15` alpha discovery -> late `3x` cost hardening matching exact analytical `1.85/1.45 = 1.276x` pure cost-gradient shift).
2. **Backward-Compatible Adapter Wiring & Ergonomics Fix**:
   - Wired opt-in `scale_tracker: RunningBellmanScaleTracker | None = None` into `v18_shac_adapter.py` + `critic_target_sigma` telemetry (`0.00e+00` FP32 sign-even end-to-end).
   - Fixed `V18RewardConfig.for_4h_high_be_v18` / `for_4h_soft_to_v18` override merging via `dict.update()` so ablation overrides never raise duplicate-kwarg `TypeError`.
3. **Certificate & Spec Upgrade**:
   - Upgraded `v18_preflight_certificate.py` to **11/11** gates (adding Gate 11 `popart_value_preservation_and_scale_invariance`) and hashing all 9 frozen V17 + V18 modules (`v18_preflight_cert.json`).
   - Updated `colab_bench_spec.json` (`opt05_r10_colab_v18_modeb_v2`) with `11/11` preflight gate and `B4_ScaleInvariant_Critic_PopArt_1h_4h_Ablation`.

## Verification
- `v18_preflight_certificate.py --device cpu`: **certified=True (11/11)**
- `pytest`: **18/18 V18 PASSED** + **23/23 frozen V17 PASSED** (**41/41 combined in 7.33s**)
- Hygiene scan: **0 hits**

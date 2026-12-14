# Opt-05 Round 9 Summary — Fail-Closed V18 Pre-Flight Certificate CLI & Spec Sync

## Summary
- **Goal**: Give `Opt-16` and Colab L4/A100 training runners a **<2s fail-closed pre-flight certificate** (`v18_preflight_certificate.py`) that proves all 10 V18 & Mode B v2 mathematical/autograd invariants on the actual target device (`cuda` or `cpu`) and records exact SHA-256 hashes of all 3 frozen V17 + 5 V18 modules before spending GPU minutes.
- **Compliance**: Strictly Cloud Rule V4 (`<2s` tiny synthetic tensors only on Mac), Live-V17 API-Freeze (`v17_reward_loss.py`, `v17_shac_adapter.py`, `v17_val_gating.py` untouched), and zero forbidden tokens (`0` hits).

## Deliverables & Key Findings
1. **`v18_preflight_certificate.py` + `v18_preflight_cert.json` (`10/10` CERTIFIED)**:
   - Runs 10 hard gates:
     1. `allow_tf32_disabled` (exact FP32 matmul/cuDNN enforced)
     2. `fp32_sign_even_zero_4h_1h` (`4h=0.0`, `1h=0.0`)
     3. `bellman_alignment_lt_1e6` (`4h=1.14e-07`, `1h=9.90e-08`)
     4. `strict_tail4_single_gt_1` (`3.0038 > 1.0`)
     5. `static_coin_bias_calibrated_and_0homog` (`dyn_grad=0.0`, `stat70_grad=0.1938`, Euler radial `= 1e-09`)
     6. `concave_carry_bubble_suppression` (`bubble_grad_ratio=0.0013`)
     7. `rebalance_cadence_invariance_lt_1p05` (`spread=1.0179` across `reb=4..18`)
     8. `monotone_sortino_cures_neg_mu_bug` (`smooth_vs_choppy_delta=+0.231`)
     9. `modeb_v2_brake_sign_odd_zero` (`0.0`)
     10. `crash95_and_zero_gross_finite` (zero NaN/Inf under `±95%` crash + zero gross)
   - Records SHA-256 digests of all 8 frozen V17 + V18 modules for exact Colab reproducibility.
2. **Stale Spec Catch & Sync (`colab_bench_spec.json` -> `opt05_r9_colab_v18_modeb_v2`)**:
   - Caught stale `critic_w_mono: 0.50` in `colab_bench_spec.json` (which would have under-weighted critic monotonicity vs the calibrated `2.5` + `margin=0.02` in `v18_shac_adapter.py` & `v18_colab_eval_hooks.py`). Synced all B1 variants (`critic_w_mono=2.5`, `critic_mono_margin=0.02`, `fund_pos_cap_z=0.25`, `w_traj_sortino=0.08`) and wired both `mandatory_preflight_gpu_gate` and `online_training_health_monitor`.

## Verification
- `py_compile`: PASS
- `v18_preflight_certificate.py --device cpu`: `certified=True (10/10)`
- `pytest test_v18_reward_experimental.py`: **16/16 PASSED**
- `pytest test_v17_reward_loss.py` (frozen V17): **23/23 PASSED** (**39/39 combined**)
- Hygiene scan: **0 hits**

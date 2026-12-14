# Opt-12 Momentum-Crash & Factor-Rotation Shield — Integration Blueprint

> Strictly isolated standalone module: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent12_momentum_crash_shield/`
> Zero core files modified; all integrations are opt-in or auto-discovered via standard hooks.

## 1. Live Auto-Discovery by `Opt-11` (`agent11_v18_integrator/models_v18_gpu.py`)

`Opt-11` automatically discovers and binds to our module at runtime:
```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.momentum_crash_shield import (
    apply_momentum_crash_shield_causal,
)
w_shielded = apply_momentum_crash_shield_causal(
    bundle, weights_4h, max_coin=0.18, max_net=0.05, max_gross=2.0
)
```
- Uses Mode B 2D Orthogonal Gram-Schmidt (`Momentum` + `Carry_perp_Mom` + `Basis/NonBasis`), strictly scale-down-only (`<= 1.0`), `0.00e+00` FP32 sign-odd, `0.00e+00` prefix-causal, and Hard-C0 compliant.

## 2. Multi-Pillar Rotation Wiring for `Opt-07` (Meta-Ensemble) & `Opt-14` (Basis-Carry Specialist)

Combine Momentum, Carry, Basis, and Non-Basis sleeves cleanly with zero pro-cyclical leverage:
```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield import (
    DEFAULT_BENCH_PRESETS,
    apply_momentum_crash_pillar_rotation,
    summarize_shield_attribution,
)

w_rot, diag = apply_momentum_crash_pillar_rotation(
    bundle,
    pillars={
        'momentum': w_price_mom,
        'carry': w_funding_carry,
        'basis': w_basis_only,       # e.g. Opt-14 Basis-Carry specialist or V14/V16 Fam2
        'nonbasis': w_ortho_nonbasis, # e.g. V17 Fam4 Sealed Ortho Non-Basis
    },
    base_pillar_weights={'momentum': 0.35, 'carry': 0.20, 'basis': 0.25, 'nonbasis': 0.20},
    pillar_roles={'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'},
    cfg=DEFAULT_BENCH_PRESETS['MCS_Balanced_C0'],
)
attr = summarize_shield_attribution(diag, oos_start_idx=oos_start_idx, w_base=w_static, w_shield=w_rot)
```
- When `pillar_roles=None` (`'auto'`), every sleeve's momentum & funding affinity is estimated strictly causally from live weights vs `X_odd` (zero family-name hardcoding, `0.00e+00` pillar-key-order invariant).

## 3. Synergy with `Opt-13` (Missing-OI Resilience) & `Opt-18` (Scale-Down Tail Control)

- **Missing-OI / Missing-LSR (`Opt-13`)**: `compute_momentum_crash_hazard_panel` continuously tracks strictly causal, sign-even modality availability (`oi_availability`, `lsr_availability`). When `oi_d42` or `ls_top` drop to zero, `crowd_vec` dynamically renormalizes across available Funding/Basis feeds and `oi_eff` seamlessly falls back to the sign-even `0.55 * v_surge + 0.45 * prem_abs` proxy — retaining crash protection and exact `0.00e+00` sign-oddness.
- **Scale-Down Tail Chaining (`Opt-18`)**: Because both `Opt-12` (factor-rotation + subspace surgical shield) and `Opt-18` (portfolio-level tail-risk scale-down) are strictly scale-down-only (`<= 1.0`), sign-odd (`0.00e+00`), and Hard-C0 (`MaxNet <= 0.05`), chaining `Opt-12 -> Opt-18` preserves exact `0.00e+00` sign-oddness, `0.00e+00` prefix causality, and Hard C0 without leverage stacking!

## 4. Differentiable End-to-End PyTorch Wiring (`MomentumCrashShieldTorch`)

For V18 actor or differentiable trajectory-loss training (`allow_tf32=False`):
- Forward pass (`forward_single` / `forward_pillars`) and backward gradients (`dL/dW`) both maintain **exact `0.00e+00` FP32 odd symmetry** across variable universe sizes `N`.

## 5. Colab CPU Verification Dispatch via `Opt-16`

`Opt-16` (`remote_optlab_suite.py`) automatically:
1. Audits `colab_bench_spec.json` (`v1.2`) against the `<= 2026-09-01` firewall (`0 issues`),
2. Verifies all 6 Python module/symbol references,
3. Executes `colab_bench_runner.py` inside Colab CPU (`OPTLAB_REMOTE_COLAB=1`) across `u16_4h`, `u60_4h`, and disjoint `u44_4h` (including 6 pre-registered presets, `lag=1` latency stress, `missing_oi_lsr_stress`, optional staged RL checkpoints, and real-bundle invariant verification), writing atomic `COLAB_BENCH_RESULTS.json` + `.sha256`.

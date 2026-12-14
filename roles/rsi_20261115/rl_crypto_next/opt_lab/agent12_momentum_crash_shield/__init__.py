"""Opt-12: Momentum-Crash & Factor-Rotation Shield Lab.

Strictly isolated standalone package under `opt_lab/agent12_momentum_crash_shield/`.
Provides strictly causal (`0.00e+00` prefix invariance), strictly sign-odd (`0.00e+00` FP32),
coin-permutation equivariant, strictly scale-down-only (`<= 1.0`), hard-C0 (`MaxNet <= 0.05`)
cross-sectional momentum-crash and crowding-unwind shielding + factor rotation.
"""
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.momentum_crash_shield import (
    DEFAULT_BENCH_PRESETS,
    MomentumCrashHazardPanel,
    MomentumCrashShieldConfig,
    MomentumCrashShieldTorch,
    apply_crash_shield,
    apply_momentum_crash_pillar_rotation,
    apply_momentum_crash_shield_causal,
    apply_momentum_crash_shield_single,
    compute_momentum_crash_hazard_panel,
    project_c0_heavy_side_shield_np,
    project_c0_heavy_side_shield_torch,
    summarize_shield_attribution,
)

__all__ = [
    'DEFAULT_BENCH_PRESETS',
    'MomentumCrashHazardPanel',
    'MomentumCrashShieldConfig',
    'MomentumCrashShieldTorch',
    'apply_crash_shield',
    'apply_momentum_crash_pillar_rotation',
    'apply_momentum_crash_shield_causal',
    'apply_momentum_crash_shield_single',
    'compute_momentum_crash_hazard_panel',
    'project_c0_heavy_side_shield_np',
    'project_c0_heavy_side_shield_torch',
    'summarize_shield_attribution',
]

"""Agent 11 (Opt-11) — V18 Grand Synthesis Integrator Package."""
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.models_v18_gpu import (
    CVaRSHACConfigV18,
    EquivariantV18GrandActor,
    EvenQuantileCritic10V18,
    FastV18CryptoEnv,
    V18RewardConfig,
    build_v18_actor,
    build_v18_critic,
    compute_v18_physics_panels,
    discover_v18_sibling_modules,
    enforce_exact_fp32_v18,
    probe_v18_grand_invariants,
    resolve_v18_state_dims,
    train_cvar_shac_v18_fold_seed,
)

__all__ = [
    'CVaRSHACConfigV18',
    'EquivariantV18GrandActor',
    'EvenQuantileCritic10V18',
    'FastV18CryptoEnv',
    'V18RewardConfig',
    'build_v18_actor',
    'build_v18_critic',
    'compute_v18_physics_panels',
    'discover_v18_sibling_modules',
    'enforce_exact_fp32_v18',
    'probe_v18_grand_invariants',
    'resolve_v18_state_dims',
    'train_cvar_shac_v18_fold_seed',
]

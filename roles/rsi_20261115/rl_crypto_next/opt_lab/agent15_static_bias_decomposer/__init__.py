"""Agent 15 (Opt-15): Static-Coin-Bias Neutralization & Dynamic-Timing Lab.

Strictly isolated inside `opt_lab/agent15_static_bias_decomposer/`.
Provides:
  - Strictly causal rolling per-coin static weight bias estimators (NumPy & PyTorch)
  - Scale-invariant, `0.00e+00` sign-even Directional Dynamic Energy & Gate (`E_dir`)
  - Exact 2-way (static + dynamic), 3-way orthogonal (static + scale + ortho),
    Shapley-exact 1x/2x net-return, and multi-horizon spectral decay audit decomposers
  - Risk-layer static-drift Sharpe inflation auditor & `StaticDriftShieldedRiskWrapper`
  - Differentiable & post-hoc Causal Coin-Drift Shrinkage Layer (`0.00e+00` sign-odd, C0-preserving)
  - Drop-in V18 integration hooks (`apply_static_bias_neutralizer_causal` / `neutralize_static_bias_causal`)
  - Differentiable sign-even training regularizers against chronic static coin tilts
"""
from .static_bias_neutralizer import (
    CausalStaticBiasRegularizer,
    CausalStaticBiasResult,
    CausalStaticBiasShrinkageLayer,
    OnlineDirEnergyState,
    OnlineShieldState,
    OnlineStaticBiasState,
    StaticBiasConfig,
    StaticDriftShieldConfig,
    StaticDriftShieldedRiskWrapper,
    apply_causal_static_shrinkage_np,
    apply_static_bias_neutralizer_causal,
    audit_multi_horizon_spectrum_np,
    audit_risk_layer_inflation_np,
    audit_static_vs_dynamic_np,
    causal_static_bias_loss_torch,
    check_c0_compliance_np,
    compute_directional_dynamic_energy_np,
    compute_directional_dynamic_energy_torch,
    estimate_causal_static_bias_np,
    estimate_causal_static_bias_torch,
    init_dir_energy_state,
    neutralize_static_bias_causal,
    project_c0_heavy_side_np,
    project_c0_heavy_side_torch,
    project_c0_uniform_np,
    project_c0_uniform_torch,
    run_colab_bench_from_spec,
    shield_risk_layer_np,
    step_directional_dynamic_energy_torch,
)

__all__ = [
    'StaticBiasConfig',
    'CausalStaticBiasResult',
    'OnlineStaticBiasState',
    'OnlineDirEnergyState',
    'OnlineShieldState',
    'StaticDriftShieldConfig',
    'estimate_causal_static_bias_np',
    'estimate_causal_static_bias_torch',
    'compute_directional_dynamic_energy_np',
    'compute_directional_dynamic_energy_torch',
    'init_dir_energy_state',
    'step_directional_dynamic_energy_torch',
    'project_c0_heavy_side_np',
    'project_c0_heavy_side_torch',
    'project_c0_uniform_np',
    'project_c0_uniform_torch',
    'check_c0_compliance_np',
    'apply_causal_static_shrinkage_np',
    'apply_static_bias_neutralizer_causal',
    'neutralize_static_bias_causal',
    'CausalStaticBiasShrinkageLayer',
    'shield_risk_layer_np',
    'StaticDriftShieldedRiskWrapper',
    'causal_static_bias_loss_torch',
    'CausalStaticBiasRegularizer',
    'audit_static_vs_dynamic_np',
    'audit_risk_layer_inflation_np',
    'audit_multi_horizon_spectrum_np',
    'run_colab_bench_from_spec',
]

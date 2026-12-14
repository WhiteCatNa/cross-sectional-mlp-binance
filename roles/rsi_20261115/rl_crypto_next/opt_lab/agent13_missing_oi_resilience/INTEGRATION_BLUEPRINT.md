# Opt-13 Integration Blueprint (V17 Zero-Retrain, V18 Training & 1h Pipelines)

> Strictly standalone blueprint inside `opt_lab/agent13_missing_oi_resilience/`. Core repo files remain untouched until Coordinator approves Colab B1–B4 results from `Opt-16`.

## Path 1: Immediate Zero-Retrain Live & Inference Hardening (V17 / V16 Checkpoints)

Drop-in wrapper around any existing `EquivariantV17GrandActor` or `EquivariantV17Actor` checkpoint with **`0.00e+00` healthy-feed distortion** and **`0.00e+00` FP32 sign-odd / causal / dead-coin invariants**:

```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent13_missing_oi_resilience.missing_oi_resilience import (
    ModalityDetectorConfig,
    ModalityHealthPortfolioGuard,
    PortfolioFeedGuardConfig,
    ResilientV17InferenceWrapper,
    SanitizerConfig,
    project_weights_resilient_v17_torch,
)

det_cfg = ModalityDetectorConfig(
    stale_bars=3,             # 12h frozen OI/LSR/Taker -> quarantine
    oi_fast_zero_bars=2,      # Defeats 42-bar frozen raw-OI lag-echo trap at t0+6
    min_valid_coins=3,        # Blocks 1-2 coin degenerate XS rank inflation
    min_coverage_frac=0.25,
    recovery_confirm_bars=1,  # Eliminates 1-bar API flapping whipsaw
    recovery_warmup_bars=3,   # Smooth post-outage 0 -> 1/3 -> 2/3 -> 1.0 ramp
)
wrapper = ResilientV17InferenceWrapper(
    actor,
    sanitizer_cfg=SanitizerConfig(detector=det_cfg, rank_shrink_mode='sqrt_breadth'),
    partial_outage_parity=True,
)
guard = ModalityHealthPortfolioGuard(PortfolioFeedGuardConfig(
    crowd_outage_haircut=0.00,   # Preserve full target vol when Price+Funding+Basis are intact
    funding_outage_haircut=0.20, # Throttle target vol only if core Funding/Basis degrade
    basis_outage_haircut=0.20,
    transition_alpha_mult=0.65,  # Dampen non-emergency turnover on coverage cliffs
))

# Per 4h live bar `t`:
mu, reg_mult, stream_state, health = wrapper.forward_step(
    s_odd_t, s_even_t, alive_t, stream_state,
    seq_odd=seq_odd, seq_even=seq_even,
)
m_feed_t = guard.compute_feed_risk_multiplier(health, alive_t)
alpha_mult_t = guard.compute_transition_alpha_step(health.coverage['oi'], prev_oi_cov)
w_t = project_weights_resilient_v17_torch(
    mu, w_prev, alive_t, v_eff_t, cov_t, p_corr_t, mkt_beta_t, eq_dd,
    mom18_t, mom42_t, oi_d42_t, health.reliability['oi'], v_ratio_t, env_cfg,
    prem_abs_t=s_even_t[:, :, 11], f_abs_t=s_even_t[:, :, 10],
    actor=actor, m_mkt_t=m_mkt_t, m_feed_t=m_feed_t, alpha_mult_t=alpha_mult_t,
)
```

## Path 2: Upstream Source Bug Fixes for V18 Training

1. **`v17_physics_features.py` (lines 138–150, 322–329, 414–416)**:
   - Replace `_ewma_masked_causal` (which froze `num/den` for ~580 bars during OI outage) with `causal_masked_ewma_decay_to_zero(..., outage_forget_span=4.0)`.
   - Replace `_odd_rank_vec(..., alive)` on `v17_oi_pos_basis_e84` (ch57) and `v17_oi_idio42_build` (ch58) with `zero_poisoning_xs_rank_torch(..., alive, oi_avail)`.
   - Move `ch57 (v17_oi_pos_basis_e84)` OUT of `CARRY_V17_FULL_IDX` and INTO `CROWD_V17_IDX` so Basis/Carry stays 100% OI-free.
2. **`models_v15_gpu.py` (line 165) & `core_env.py` (lines 372–373, 419)**:
   - Replace naive alive-only ranks on `rk_ls_taker` (ch33), `rk_ls_top` (ch34), `rk_ls_glob_e42` (ch52), and `oi_rk` (ch9 even) with `recompute_resilient_v17_oi_lsr_channels(...)` (zero bundle SHA breakage when applied causally inside `FastV17CryptoEnv.__init__`!).
3. **Trainable 2-Level Hierarchical Actor (`ResilientV17PolicyActor`)**:
   - Directly drop-in replaces 3-stream `(Price, Carry, Crowd)` routing with 2-level `(OI, LSR, Taker) -> (Price, Funding, Basis, Crowd)` variance-calibrated routing + `core_even_mask` router isolation + `sanitize_temporal_window` cliff guard.
4. **SqueezeBrake Fallback (`v17_arch.py` line 1641)**:
   - Replace `gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)` with `compute_resilient_squeeze_brake_gate(oi_d42_t, v_ratio_t, oi_rel_t, prem_abs_t=..., f_abs_t=...)`.

## Path 3: 1h Pipeline Integration (`hourly_1h/`)

- Instantiate `get_1h_modality_schema(36, 15)` with `ModalityDetectorConfig(stale_bars=12, oi_fast_zero_bars=6, recovery_confirm_bars=2, recovery_warmup_bars=6)`.
- Sanitize `p_rk_taker6h` (ch15), `k_rk_ls_top` (ch33), `k_rk_ls_glob` (ch34), `k_oi_d24h_signed` (ch35), and `e_oi_d24h`/`e_oi_z168h` (even ch8–9) via `ResilientFeatureSanitizer`.

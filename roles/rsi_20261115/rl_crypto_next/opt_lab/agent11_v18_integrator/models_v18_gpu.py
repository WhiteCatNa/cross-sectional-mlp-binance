"""RL Crypto V18 Grand Synthesis GPU Engine (Bit-Exact 0.00e+00 FP32 Equivariant).

Cleanly housed inside `opt_lab/agent11_v18_integrator/` (ZERO edits to frozen live V1-V17 files!).

Round 2 Full Native Integration — Wires ALL 13 Landed V18 Sibling Modules Directly:
  - `Opt-03`: `agent03_v17_features.v18_universal_physics` (`68o/43e`, 10 OI-free/BTC-free/Basis-free
              universal physics laws + 4 universal carry/basis laws + 6 universal even gates; plus
              `v17_physics_features` v4 `67o/42e` backward-compatible mode with `btc_ref_ret1` threading!)
  - `Opt-04`: `agent04_generalization.v18_domain_generalization` (`V18DomainGenCoordinator`,
              `recompute_subuniverse_v18_batched`, `MissingOIStructuredModalityDropoutV2`,
              `MomentumRegimeInvariancePenalty`, `FundingAndBasisDomainShiftGuard`) + `v17_r9_post_train_dg`
              (`compute_causal_dg_seed_weights`, `sym_odd_rank_batched`)
  - `Opt-05`: `agent05_reward_cvar.v18_reward_experimental` + `v18_shac_adapter` + `v18_reward_health_monitor`
              (`V18RewardConfig`, Universe-N & Horizon-H invariance, Monotone Non-Crossing 10-Quantile
              Critic Loss, `RewardHealthMonitor` tripwire telemetry)
  - `Opt-06`: `agent06_architecture.v18_factor_isolated_arch` (`FactorIsolatedV18Actor` with 4 isolated
              towers Mom/Carry/NonBasis/Crowd, `DynamicMissingOIGateV18`, `CappedAvailabilitySimplexRouterV18`,
              Gram-Schmidt orthogonalization, `BlockIsolatedCausalTemporalEncoderV18`, `MonotoneQuantileCriticV18`,
              `project_weights_v18_torch`, `v18_factor_diversity_and_orth_loss`) + `EquivariantV18GrandActor`
  - `Opt-07`: `agent07_ensemble_risk.v18_anti_whipsaw_meta` + `prereg_meta_opt`
  - `Opt-08`: `agent08_execution_stress.v18_adaptive_exec` (`apply_v18_for_opt11` with causal X_even
              quote-vol proxy on Colab when raw `data/` is absent + delisting winddown)
  - `Opt-09`: `agent09_interpretability.v18_factor_crash_diagnostics` (`apply_causal_4law_budget_guard`)
  - `Opt-12`: `agent12_momentum_crash_shield.momentum_crash_shield` (`apply_momentum_crash_shield_causal`
              + `apply_momentum_crash_pillar_rotation`)
  - `Opt-13`: `agent13_missing_oi_resilience.missing_oi_resilience` (`ResilientFeatureSanitizer`,
              `get_v17_modality_schema`, `inject_feed_degradation`, `compute_resilient_squeeze_brake_gate`)
  - `Opt-14`: `agent14_basis_carry_specialist.carry_basis_specialist` (`CanonicalCarryBasisSpecialist`,
              `CarryBasisConfig.for_4h()`, `rollout_carry_basis_specialist`)
  - `Opt-15`: `agent15_static_bias_decomposer.static_bias_neutralizer` (`StaticBiasConfig`,
              `apply_causal_static_shrinkage_np`, `causal_static_bias_loss_torch`)
  - `Opt-17`: `agent17_multi_timeframe_fusion.mtf_orthogonal_fusion` (`fuse_mtf_orthogonal`)
  - `Opt-18`: `agent18_tail_risk_drawdown_control.scale_down_tail_shield` (`TailShieldConfig`,
              `apply_scale_down_tail_shield_bundle` — strictly `<= 1.0x` scale-down-only!)
"""
from __future__ import annotations

import copy
import importlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    PORT_EVEN_DIM,
    PORT_ODD_DIM,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    V15_STATE_ODD_DIM,
    _project_c0_v15_zc_torch,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    CARRY_V17_BASIS_ONLY_IDX,
    CARRY_V17_FULL_IDX,
    CROWD_V17_IDX,
    EVEN_CARRY_CROWD_V17_IDX,
    ORTHO_PHYSICS_V17_NONBASIS_IDX,
    PRICE_V17_CLEAN_IDX,
    PRICE_V17_FULL_IDX,
    PRICE_V17_PURE_IDX,
    PRICE_V17_SLOW_IDX,
    V17_STATE_EVEN_DIM,
    V17_STATE_ODD_DIM,
    XS_EVEN_V17_IDX,
    compute_derived_physics_v17_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
    V18_CARRY_NEW_ABS_IDX,
    V18_EVEN_NEW_ABS_IDX,
    V18_EXT_STATE_EVEN_DIM,
    V18_EXT_STATE_ODD_DIM,
    V18_PURE_NEW_ABS_IDX,
    XS_EVEN_V18_IDX,
    compute_derived_physics_v18_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    CROWD_ODD_BLOCK_IDX,
    OI_LSR_EVEN_BLOCK_IDX,
    CrossUniverseVRExConfig,
    EquivariantAugConfig,
    RegimeSamplerConfig,
    StructuredModalityDropoutConfig,
    SubUniverseDropoutConfig,
    V17GeneralizationConfig,
    WeightSpaceRegConfig,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    compute_causal_dg_seed_weights,
    sym_even_rank_batched,
    sym_odd_rank_batched,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
    V17GeneralizationPipeline,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v18_domain_generalization import (
    V18DomainGenConfig,
    V18DomainGenCoordinator,
    recompute_subuniverse_v18_batched,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    enforce_exact_fp32_v17,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
    compute_v18_trajectory_loss,
    quantile_huber_monotone_loss_v18,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_health_monitor import (
    HealthTripwireThresholds,
    RewardHealthMonitor,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_shac_adapter import (
    v18_cvar_shac_actor_critic_update,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    EquivariantV17Actor,
    EvenQuantileCritic10V17,
    V17ArchConfig,
    project_weights_v17_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    FactorIsolatedV18Actor,
    MonotoneQuantileCriticV18,
    V18ArchConfig,
    V18StreamLayout,
    build_v18_stream_layout as _build_opt06_v17_stream_layout,
    enforce_exact_fp32_v18 as _enforce_opt06_fp32_v18,
    project_weights_v18_torch,
    v18_factor_diversity_and_orth_loss,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    project_c0_heavy_side_np,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.momentum_crash_shield import (
    MomentumCrashShieldConfig,
    apply_momentum_crash_pillar_rotation as _opt12_pillar_rotation,
    apply_momentum_crash_shield_causal as _opt12_crash_shield,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent13_missing_oi_resilience.missing_oi_resilience import (
    ResilientFeatureSanitizer,
    SanitizerConfig,
    get_v17_modality_schema,
    inject_feed_degradation,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent14_basis_carry_specialist.carry_basis_specialist import (
    CanonicalCarryBasisSpecialist,
    CarryBasisConfig,
    V18CarryBasisExpertAdapter,
    rollout_carry_basis_specialist,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent15_static_bias_decomposer.static_bias_neutralizer import (
    StaticBiasConfig,
    apply_static_bias_neutralizer_causal as _opt15_neutralize_static_bias,
    causal_static_bias_loss_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield import (
    TailShieldConfig,
    apply_scale_down_tail_shield_bundle as _opt18_scale_down_tail,
)


# ---------------------------------------------------------------------------
# 0. Exact Live 13-Module V18 Sibling Registry
# ---------------------------------------------------------------------------

OPT_LAB_ROOT = Path(__file__).resolve().parent.parent

V18_SIBLING_CANDIDATES: dict[str, tuple[str, ...]] = {
    'opt03_universal_physics': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics',
    ),
    'opt04_domain_generalization': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v18_domain_generalization',
    ),
    'opt05_reward_cvar_v18': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_shac_adapter',
    ),
    'opt05_modeb_adapter': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_modeb_adapter',
    ),
    'opt05_health_monitor': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_health_monitor',
    ),
    'opt06_factor_isolated_arch': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch',
    ),
    'opt07_anti_whipsaw_meta': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.v18_anti_whipsaw_meta',
    ),
    'opt08_adaptive_exec': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec',
    ),
    'opt09_factor_crash_diagnostics': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.v18_factor_crash_diagnostics',
    ),
    'opt12_momentum_crash_shield': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.momentum_crash_shield',
    ),
    'opt13_missing_oi_resilience': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent13_missing_oi_resilience.missing_oi_resilience',
    ),
    'opt14_basis_carry_specialist': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent14_basis_carry_specialist.carry_basis_specialist',
    ),
    'opt15_static_bias_neutralizer': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent15_static_bias_decomposer.static_bias_neutralizer',
    ),
    'opt17_mtf_orthogonal_fusion': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent17_multi_timeframe_fusion.mtf_orthogonal_fusion',
    ),
    'opt18_scale_down_tail_control': (
        'roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield',
    ),
}


def _try_import_module(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def discover_v18_sibling_modules(*, reload_cache: bool = False) -> dict[str, dict[str, Any]]:
    """Probe `opt_lab/` for all landed standalone V18 sibling modules (read-only, zero side effects)."""
    status: dict[str, dict[str, Any]] = {}
    for key, mod_names in V18_SIBLING_CANDIDATES.items():
        bound_name = None
        bound_mod = None
        for mn in mod_names:
            mod = _try_import_module(mn)
            if mod is not None:
                if reload_cache:
                    try:
                        mod = importlib.reload(mod)
                    except Exception:
                        pass
                bound_name = mn
                bound_mod = mod
                break
        status[key] = {
            'available': bound_mod is not None,
            'module_name': bound_name,
            'module': bound_mod,
        }
    return status


# ---------------------------------------------------------------------------
# 1. Exact V18 Feature / Channel Definitions & Disjoint 4-Tower Stream Layouts
# ---------------------------------------------------------------------------

DOMAIN_SHIFT_MASK_MICRO4_IDX: tuple[int, ...] = (0, 1, 2, 14)
DOMAIN_SHIFT_MASK_7_IDX: tuple[int, ...] = (0, 1, 2, 14, 22, 30, 33)
PROTECTED_EVEN_FILM_IDX: tuple[int, ...] = (2, 6, 10, 14)

CARRY_V18_BASIS_DISLOC_IDX: tuple[int, ...] = (27, 28, 29, 42, 43, 54, 55, 56)
CARRY_V18_UNIV_BASIS_IDX: tuple[int, ...] = (27, 28, 29, 42, 43) + tuple(V18_CARRY_NEW_ABS_IDX)

V18_EXTRA_ODD_RANK_CH_V17: tuple[int, ...] = (54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66)
V18_EXTRA_ODD_RANK_CH_UNIV: tuple[int, ...] = tuple(V18_PURE_NEW_ABS_IDX) + tuple(V18_CARRY_NEW_ABS_IDX)

V18_CROWD_OI_ODD_BLOCK_V17: tuple[int, ...] = tuple(sorted(set(CROWD_ODD_BLOCK_IDX) | {57, 58}))
V18_CROWD_OI_ODD_BLOCK_UNIV: tuple[int, ...] = tuple(sorted(set(CROWD_ODD_BLOCK_IDX)))
V18_CROWD_OI_EVEN_BLOCK_V17: tuple[int, ...] = tuple(sorted(set(OI_LSR_EVEN_BLOCK_IDX) | {38}))
V18_CROWD_OI_EVEN_BLOCK_UNIV: tuple[int, ...] = tuple(sorted(set(OI_LSR_EVEN_BLOCK_IDX)))

# Backward-compatible aliases
V18_CROWD_OI_ODD_BLOCK_IDX = V18_CROWD_OI_ODD_BLOCK_UNIV
V18_CROWD_OI_EVEN_BLOCK_IDX = V18_CROWD_OI_EVEN_BLOCK_UNIV


def enforce_exact_fp32_v18() -> bool:
    """Enforce IEEE-754 exact FP32 (`allow_tf32=False`) across matmul & cuDNN."""
    enforce_exact_fp32_cuda_v14()
    enforce_exact_fp32_v17()
    _enforce_opt06_fp32_v18()
    if torch.cuda.is_available():
        return (not bool(torch.backends.cuda.matmul.allow_tf32)) and (not bool(torch.backends.cudnn.allow_tf32))
    return True


def compute_v18_physics_panels(
    bundle: CryptoMarketBundle,
    *,
    feature_mode: str = 'v18_universal',
    btc_ref_ret1: np.ndarray | None = None,
    core_es_min_alive: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal, `0.00e+00` sign-equivariant, BTC-absent-safe V18 physics panels.

    Modes:
      - `'v18_universal'` (default): Opt-03 `v18_universal_physics.compute_derived_physics_v18_panels`
        producing `68`-odd / `43`-even (10 OI-free/BTC-free/Basis-free universal physics laws at ch54..63,
        4 universal carry/basis laws at ch64..67, 6 universal even gates at ch37..42!).
      - `'v17_v4'`: Frozen Opt-03 `v17_physics_features.compute_derived_physics_v17_panels` (`67`-odd / `42`-even).

    Explicitly threads external `btc_ref_ret1` (or `getattr(bundle, 'btc_ref_ret1', None)`) for
    BTC-absent transfer universes (`u44` or external coin pools without BTCUSDT).
    """
    ref = btc_ref_ret1 if btc_ref_ret1 is not None else getattr(bundle, 'btc_ref_ret1', None)
    if ref is not None and getattr(bundle, 'btc_ref_ret1', None) is not ref:
        bundle_use = copy.copy(bundle)
        setattr(bundle_use, 'btc_ref_ret1', np.asarray(ref, dtype=np.float32))
    else:
        bundle_use = bundle

    if feature_mode == 'v18_universal':
        eff_min_alive = min(int(core_es_min_alive), max(int(bundle_use.X_odd.shape[0]) // 2, 4))
        d_o, d_e, _ = compute_derived_physics_v18_panels(
            bundle_use, include_v15_base=True, core_es_min_alive=eff_min_alive
        )
        return np.asarray(d_o, dtype=np.float32), np.asarray(d_e, dtype=np.float32)

    d_o, d_e = compute_derived_physics_v17_panels(bundle_use)
    return np.asarray(d_o, dtype=np.float32), np.asarray(d_e, dtype=np.float32)


def resolve_v18_state_dims(
    bundle: CryptoMarketBundle | None = None,
    *,
    feature_mode: str = 'v18_universal',
) -> tuple[int, int]:
    """Resolve `(odd_dim, even_dim)` dynamically from active V18 physics feature provider."""
    if bundle is not None:
        d_o, d_e = compute_v18_physics_panels(bundle, feature_mode=feature_mode)
        return (
            int(bundle.X_odd.shape[-1] + PORT_ODD_DIM + d_o.shape[-1]),
            int(bundle.X_even.shape[-1] + PORT_EVEN_DIM + d_e.shape[-1]),
        )
    if feature_mode == 'v18_universal':
        return int(V18_EXT_STATE_ODD_DIM), int(V18_EXT_STATE_EVEN_DIM)
    return int(V17_STATE_ODD_DIM), int(V17_STATE_EVEN_DIM)


def build_v18_universal_stream_layout(
    *,
    odd_dim: int = V18_EXT_STATE_ODD_DIM,
    even_dim: int = V18_EXT_STATE_EVEN_DIM,
    feature_mode: str = 'v18_universal',
    price_mode: str = 'clean',
    carry_mode: str = 'full',
) -> V18StreamLayout:
    """Build exact, 100% disjoint 4-tower `V18StreamLayout` aligned to EITHER Opt-03 V18 (68/43) OR V17 (67/42)!

    Crucial alignment guarantee:
      - Under `'v18_universal'` (68o/43e):
        * Tower 1 (`mom`):      V15 price/momentum channels
        * Tower 2 (`carry`):    V15 carry/basis + Opt-03 `V18_CARRY_NEW_ABS_IDX` `(64, 65, 66, 67)`
        * Tower 3 (`nonbasis`): ALL 10 OI-free/BTC-free/Basis-free `V18_PURE_NEW_ABS_IDX` `(54..63)`
        * Tower 4 (`crowd`):    V15 OI/LSR channels `(32, 34, 52)` (cleanly isolated for `DynamicMissingOIGateV18`!)
        * `idx_even_oi`:        `(8, 9, 13, 33)` ONLY (preserving universal even ch38!)
        * `idx_xs_even`:        `XS_EVEN_V18_IDX` union `PROTECTED_EVEN_FILM_IDX = (2, 6, 10, 14)`!
      - Under `'v17_v4'` (67o/42e): delegates directly to Opt-06's native `build_v18_stream_layout`.
    """
    if feature_mode != 'v18_universal' or odd_dim < V18_EXT_STATE_ODD_DIM:
        pm = 'clean' if price_mode == 'ortho_nonbasis' else price_mode
        cm = 'basis_only' if carry_mode == 'basis_strict' else carry_mode
        lay = _build_opt06_v17_stream_layout(
            odd_dim=int(odd_dim), even_dim=int(even_dim), price_mode=pm, carry_mode=cm
        )
        lay.validate_disjoint()
        return lay

    if price_mode == 'pure':
        idx_mom = tuple(i for i in PRICE_V17_PURE_IDX if i < V15_STATE_ODD_DIM)
    elif price_mode == 'slow':
        idx_mom = tuple(i for i in PRICE_V17_SLOW_IDX if i < V15_STATE_ODD_DIM)
    elif price_mode == 'full':
        idx_mom = tuple(i for i in PRICE_V17_FULL_IDX if i < V15_STATE_ODD_DIM)
    else:
        idx_mom = tuple(i for i in PRICE_V17_CLEAN_IDX if i < V15_STATE_ODD_DIM)

    if carry_mode in ('basis_only', 'basis_strict'):
        idx_carry = tuple(i for i in CARRY_V18_UNIV_BASIS_IDX if i < odd_dim)
    else:
        v15_carry = (19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 42, 43, 45)
        idx_carry = v15_carry + tuple(i for i in V18_CARRY_NEW_ABS_IDX if i < odd_dim)

    idx_nonbasis = tuple(i for i in V18_PURE_NEW_ABS_IDX if i < odd_dim)
    idx_crowd = (32, 34, 52)
    idx_xs_even = tuple(sorted(set(i for i in XS_EVEN_V18_IDX if i < even_dim) | set(PROTECTED_EVEN_FILM_IDX)))
    idx_even_oi = (8, 9, 13, 33)
    idx_even_carry = tuple(i for i in (11, 12, 13, 15, 30, 31, 32, 33, 36, 41, 42) if i < even_dim)

    lay = V18StreamLayout(
        odd_dim=int(odd_dim),
        even_dim=int(even_dim),
        idx_mom=idx_mom,
        idx_carry=idx_carry,
        idx_nonbasis=idx_nonbasis,
        idx_crowd=idx_crowd,
        idx_xs_even=idx_xs_even,
        idx_even_oi=idx_even_oi,
        idx_even_carry=idx_even_carry,
        lsr_avail_even_idx=33,
        port_w_prev_idx=40,
        port_dw_prev_idx=41,
        port_even_start=24,
        port_even_end=30,
        align_odd_indices=(3, 4, 12, 21, 27, 41, 59, 64),
    )
    lay.validate_disjoint()
    return lay


# ---------------------------------------------------------------------------
# 2. Legacy V17-Grand Actor Wrapper (Kept for Clean A/B vs FactorIsolatedV18Actor)
# ---------------------------------------------------------------------------

def _dynamic_v17grand_indices(
    odd_dim: int, even_dim: int, *, feature_mode: str, price_mode: str, carry_mode: str
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    lay = build_v18_universal_stream_layout(
        odd_dim=odd_dim, even_dim=even_dim, feature_mode=feature_mode, price_mode=price_mode, carry_mode=carry_mode
    )
    p_idx = tuple(sorted(set(lay.idx_mom) | set(lay.idx_nonbasis)))
    return p_idx, lay.idx_carry, lay.idx_crowd, lay.idx_xs_even, lay.idx_even_carry


class EquivariantV18GrandActor(EquivariantV17Actor):
    """V17-style Equivariant Actor upgraded to dynamic V18 `(68o/43e)` dims & LayerScale R7/R8."""

    def __init__(
        self,
        cfg: V17ArchConfig,
        *,
        odd_dim: int = V18_EXT_STATE_ODD_DIM,
        even_dim: int = V18_EXT_STATE_EVEN_DIM,
        feature_mode: str = 'v18_universal',
    ) -> None:
        base_cfg = copy.deepcopy(cfg)
        base_cfg.odd_dim = int(odd_dim)
        base_cfg.even_dim = int(even_dim)
        if base_cfg.price_mode == 'ortho_nonbasis':
            base_cfg.price_mode = 'clean'
        if base_cfg.carry_mode == 'basis_strict':
            base_cfg.carry_mode = 'basis_only'
        super().__init__(base_cfg)

        self.odd_dim = int(odd_dim)
        self.even_dim = int(even_dim)
        self.feature_mode = str(feature_mode)
        p_idx, c_idx, k_idx, xs_e_idx, ecc_idx = _dynamic_v17grand_indices(
            self.odd_dim, self.even_dim,
            feature_mode=self.feature_mode,
            price_mode=str(cfg.price_mode),
            carry_mode=str(cfg.carry_mode),
        )
        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(k_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(xs_e_idx, dtype=torch.long), persistent=False)

        odd_mask = torch.zeros(self.odd_dim, dtype=torch.float32)
        if not self.hard_mask_price:
            for ch in p_idx:
                odd_mask[ch] = 1.0
        if not self.hard_mask_carry:
            for ch in c_idx:
                odd_mask[ch] = 1.0
        if not self.hard_mask_crowd:
            for ch in k_idx:
                odd_mask[ch] = 1.0
        self.register_buffer('odd_stream_mask', odd_mask.view(1, 1, -1), persistent=False)

        carry_ch_mask = torch.zeros(self.odd_dim, dtype=torch.float32)
        for ch in c_idx:
            carry_ch_mask[ch] = 1.0
        self.register_buffer('carry_odd_mask', carry_ch_mask.view(1, 1, -1), persistent=False)

        oi_even_blk = V18_CROWD_OI_EVEN_BLOCK_UNIV if self.feature_mode == 'v18_universal' else V18_CROWD_OI_EVEN_BLOCK_V17
        even_mask = torch.ones(self.even_dim, dtype=torch.float32)
        if self.hard_mask_crowd:
            for ch in oi_even_blk:
                if ch < self.even_dim and ch not in PROTECTED_EVEN_FILM_IDX:
                    even_mask[ch] = 0.0
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in ecc_idx:
                if ch < self.even_dim and ch not in PROTECTED_EVEN_FILM_IDX:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        temp_even_mask = even_mask.clone()
        for ch in range(24, min(30, self.even_dim)):
            temp_even_mask[ch] = 0.0
        self.register_buffer('temp_even_mask', temp_even_mask.view(1, 1, -1), persistent=False)

        d = int(self.d_model)
        self.enc_price = nn.Linear(len(p_idx), d, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), d, bias=False)
        self.enc_crowd = nn.Linear(len(k_idx), d, bias=False)

        reg_in = self.even_dim + len(xs_e_idx)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(
            nn.Linear(reg_in + self.d_coll, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 3),
        )
        for m in (self.enc_price, self.enc_carry, self.enc_crowd, self.film_global[0]):
            _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)

        if getattr(self, 'res_gate_reg_attn', None) is not None:
            self.res_gate_reg_attn = nn.Linear(reg_in, 1, bias=False)
            _ortho_init(self.res_gate_reg_attn, gain=0.12)
        if getattr(self, 'res_gate_reg_temp', None) is not None:
            self.res_gate_reg_temp = nn.Linear(reg_in, 2, bias=False)
            _ortho_init(self.res_gate_reg_temp, gain=0.12)


class EvenQuantileCritic10V18(EvenQuantileCritic10V17):
    """Fallback Sign-Even 10-Quantile Critic (when `arch_mode='v17_grand'`)."""

    def __init__(
        self,
        *,
        odd_dim: int = V18_EXT_STATE_ODD_DIM,
        even_dim: int = V18_EXT_STATE_EVEN_DIM,
        d_critic: int = 48,
    ) -> None:
        super().__init__(odd_dim=int(odd_dim), even_dim=int(even_dim), d_critic=int(d_critic))


# ---------------------------------------------------------------------------
# 3. FastV18CryptoEnv (Dynamic V18 Universal Dims + Domain Mask + BTC-Ref Safe)
# ---------------------------------------------------------------------------

class FastV18CryptoEnv(FastV15CryptoEnv):
    """V18 GPU-resident Environment supporting both Opt-03 `v18_universal` (68o/43e) & `v17_v4` (67o/42e)."""

    def __init__(
        self,
        bundle: CryptoMarketBundle,
        *,
        env_cfg: CryptoEnvConfig,
        reward_cfg: RewardConfigV15 | V18RewardConfig,
        device: torch.device | str = 'cuda',
        feature_mode: str = 'v18_universal',
        use_prem42_mkt_vol: bool = True,
        domain_shift_mask_idx: tuple[int, ...] = (),
        train_clip_ret: float = 0.0,
        train_clip_fund: float = 0.0,
        unclipped_coin_idx: list[int] | None = None,
        precomputed_v_eff: np.ndarray | None = None,
        precomputed_p_corr: np.ndarray | None = None,
        precomputed_d_odd: np.ndarray | None = None,
        precomputed_d_even: np.ndarray | None = None,
        precomputed_mkt_beta: np.ndarray | None = None,
        precomputed_m_mkt: np.ndarray | None = None,
        btc_ref_ret1: np.ndarray | None = None,
    ) -> None:
        self.feature_mode = str(feature_mode)
        if precomputed_d_odd is None or precomputed_d_even is None:
            d_odd_v18, d_even_v18 = compute_v18_physics_panels(
                bundle, feature_mode=self.feature_mode, btc_ref_ret1=btc_ref_ret1
            )
        else:
            d_odd_v18, d_even_v18 = precomputed_d_odd, precomputed_d_even

        super().__init__(
            bundle,
            env_cfg=env_cfg,
            reward_cfg=reward_cfg,  # type: ignore[arg-type]
            device=device,
            use_prem42_mkt_vol=use_prem42_mkt_vol,
            train_clip_ret=train_clip_ret,
            train_clip_fund=train_clip_fund,
            unclipped_coin_idx=unclipped_coin_idx,
            precomputed_v_eff=precomputed_v_eff,
            precomputed_p_corr=precomputed_p_corr,
            precomputed_d_odd=d_odd_v18,
            precomputed_d_even=d_even_v18,
            precomputed_mkt_beta=precomputed_mkt_beta,
            precomputed_m_mkt=precomputed_m_mkt,
        )

        self.odd_dim = int(self.X_odd.shape[-1] + PORT_ODD_DIM + self.D_odd.shape[-1])
        self.even_dim = int(self.X_even.shape[-1] + PORT_EVEN_DIM + self.D_even.shape[-1])
        self.domain_shift_mask_idx: tuple[int, ...] = tuple(
            sorted({int(c) for c in domain_shift_mask_idx if 0 <= int(c) < self.odd_dim})
        )
        odd_mask = torch.ones(self.odd_dim, dtype=torch.float32, device=self.device)
        for ch in self.domain_shift_mask_idx:
            odd_mask[ch] = 0.0
        self.odd_channel_mask = odd_mask.view(1, 1, -1)
        self.has_domain_mask = bool(len(self.domain_shift_mask_idx) > 0)

        oi_odd_blk = V18_CROWD_OI_ODD_BLOCK_UNIV if self.feature_mode == 'v18_universal' else V18_CROWD_OI_ODD_BLOCK_V17
        oi_even_blk = V18_CROWD_OI_EVEN_BLOCK_UNIV if self.feature_mode == 'v18_universal' else V18_CROWD_OI_EVEN_BLOCK_V17
        co_mask = torch.zeros(self.odd_dim, dtype=torch.float32, device=self.device)
        for ch in oi_odd_blk:
            if ch < self.odd_dim:
                co_mask[ch] = 1.0
        ce_mask = torch.zeros(self.even_dim, dtype=torch.float32, device=self.device)
        for ch in oi_even_blk:
            if ch < self.even_dim and ch not in PROTECTED_EVEN_FILM_IDX:
                ce_mask[ch] = 1.0
        self._crowd_odd_exog_mask = co_mask.view(1, 1, 1, -1)
        self._crowd_even_exog_mask = ce_mask.view(1, 1, 1, -1)

        af = self.alive.to(torch.float32).unsqueeze(-1)
        z_po = torch.zeros((self.T, self.N, PORT_ODD_DIM), dtype=torch.float32, device=self.device)
        z_pe = torch.zeros((self.T, self.N, PORT_EVEN_DIM), dtype=torch.float32, device=self.device)
        s_odd_exog = torch.cat([self.X_odd * af, z_po, self.D_odd * af], dim=-1)
        if self.has_domain_mask:
            s_odd_exog = s_odd_exog * self.odd_channel_mask
        self.S_odd_exog = s_odd_exog
        self.S_even_exog = torch.cat([self.X_even * af, z_pe, self.D_even * af], dim=-1)

    def build_obs_fast(
        self,
        t_idx,
        w_prev,
        dw_prev,
        eq_dd,
        port_vol_ann,
        step_int: int,
        *,
        apply_domain_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_odd, s_even = super().build_obs_fast(t_idx, w_prev, dw_prev, eq_dd, port_vol_ann, step_int)
        if apply_domain_mask and self.has_domain_mask:
            s_odd = s_odd * self.odd_channel_mask
        return s_odd, s_even

    def build_exogenous_window_fast(
        self,
        t_idx: torch.Tensor,
        seq_len: int,
        *,
        coin_keep: torch.Tensor | None = None,
        crowd_keep: torch.Tensor | None = None,
        sign_b: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        L = max(int(seq_len), 1)
        lags = torch.arange(L - 1, -1, -1, dtype=torch.long, device=self.device)
        win_t = torch.clamp(t_idx.unsqueeze(1) - lags.unsqueeze(0), min=0)
        seq_o = self.S_odd_exog[win_t]
        seq_e = self.S_even_exog[win_t]
        if coin_keep is not None:
            ck = coin_keep.to(seq_o.dtype).view(seq_o.shape[0], 1, seq_o.shape[2], 1)
            seq_o = seq_o * ck
            seq_e = seq_e * ck
        if crowd_keep is not None:
            mk = crowd_keep.to(seq_o.dtype).view(seq_o.shape[0], 1, seq_o.shape[2], 1)
            seq_o = seq_o * (1.0 - (1.0 - mk) * self._crowd_odd_exog_mask)
            seq_e = seq_e * (1.0 - (1.0 - mk) * self._crowd_even_exog_mask)
        if sign_b is not None:
            seq_o = seq_o * sign_b.to(seq_o.dtype).view(seq_o.shape[0], 1, 1, 1)
        return seq_o, seq_e


# ---------------------------------------------------------------------------
# 4. V18 Batched Generalization & Missing-OI Resilience Helpers (Opt-04 + Opt-13)
# ---------------------------------------------------------------------------

def apply_missing_oi_mask_torch(
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
    *,
    mask_prob_or_flag: torch.Tensor | float = 1.0,
    mask_brake_oi: bool = False,
    feature_mode: str = 'v18_universal',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly `0.00e+00` sign-odd/even Missing-OI mask preserving `PROTECTED_EVEN_FILM_IDX`."""
    B, N, D_o = s_odd.shape
    D_e = s_even.shape[-1]
    if isinstance(mask_prob_or_flag, (int, float)):
        if float(mask_prob_or_flag) <= 0.0:
            return s_odd, s_even
        drop_mask = torch.full((B, N, 1), float(min(max(mask_prob_or_flag, 0.0), 1.0)), dtype=s_odd.dtype, device=s_odd.device)
    else:
        drop_mask = mask_prob_or_flag.to(dtype=s_odd.dtype, device=s_odd.device)
        if drop_mask.ndim == 1:
            drop_mask = drop_mask.view(B, 1, 1)
        elif drop_mask.ndim == 2:
            drop_mask = drop_mask.unsqueeze(-1)

    keep_oi = 1.0 - drop_mask
    so = s_odd.clone()
    se = s_even.clone()
    oi_odd_blk = V18_CROWD_OI_ODD_BLOCK_UNIV if feature_mode == 'v18_universal' else V18_CROWD_OI_ODD_BLOCK_V17
    oi_even_blk = V18_CROWD_OI_EVEN_BLOCK_UNIV if feature_mode == 'v18_universal' else V18_CROWD_OI_EVEN_BLOCK_V17
    for ch in oi_odd_blk:
        if ch < D_o:
            so[:, :, ch : ch + 1] = so[:, :, ch : ch + 1] * keep_oi
    for ch in oi_even_blk:
        if ch < D_e and ch not in PROTECTED_EVEN_FILM_IDX:
            if (not mask_brake_oi) and ch == 32:
                continue
            se[:, :, ch : ch + 1] = se[:, :, ch : ch + 1] * keep_oi
    if D_e > 33:
        se[:, :, 33:34] = se[:, :, 33:34] * keep_oi
    return so, se


def _apply_v18_extra_gen_transforms(
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
    alive_eff: torch.Tensor,
    crowd_keep: torch.Tensor | None,
    *,
    feature_mode: str = 'v18_universal',
    recompute_v18_ranks: bool = True,
    mod_drop_enabled: bool = True,
    odd_channel_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V18 extension using Opt-04 R9 batched `sym_odd_rank_batched` (3x-6x faster, `0.00e+00` FP32!)."""
    D_o = int(s_odd.shape[-1])
    so = s_odd
    se = s_even
    if recompute_v18_ranks and D_o > V15_STATE_ODD_DIM:
        raw_chs = V18_EXTRA_ODD_RANK_CH_UNIV if feature_mode == 'v18_universal' else V18_EXTRA_ODD_RANK_CH_V17
        rank_chs = [ch for ch in raw_chs if ch < D_o]
        if rank_chs:
            so = so.clone()
            idx_t = torch.tensor(rank_chs, dtype=torch.long, device=so.device)
            sub_rk = sym_odd_rank_batched(so.index_select(-1, idx_t), alive_eff, scale_mode='core_env')
            so.index_copy_(-1, idx_t, sub_rk)
    if mod_drop_enabled and crowd_keep is not None and D_o > V15_STATE_ODD_DIM and feature_mode != 'v18_universal':
        ck = crowd_keep.to(so.dtype)
        if so is s_odd:
            so = so.clone()
        for ch in (57, 58):
            if ch < D_o:
                so[:, :, ch] = so[:, :, ch] * ck
    if odd_channel_mask is not None:
        so = so * odd_channel_mask
    return so, se


# ---------------------------------------------------------------------------
# 5. Live Native Post-Policy & Specialist Adapters (Opt-12, Opt-14, Opt-15, Opt-18)
# ---------------------------------------------------------------------------

def apply_static_bias_neutralizer_causal(
    weights_4h: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 168,
    strength: float = 0.25,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Native Opt-15 Causal Static-Bias Neutralizer (`coin_aligned_cap`, fixes pre-OOS zero-dilution, `0.00e+00` sign-odd & Hard C0)."""
    return np.asarray(
        _opt15_neutralize_static_bias(
            np.asarray(weights_4h, dtype=np.float64),
            np.asarray(alive, dtype=bool),
            window=int(window),
            strength=float(strength),
            max_coin=float(max_coin),
            max_net=float(max_net),
            max_gross=float(max_gross),
        ),
        dtype=np.float32,
    )


def apply_momentum_crash_shield_causal(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    cfg: MomentumCrashShieldConfig | None = None,
    ortho_backup_weights: np.ndarray | None = None,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Native Opt-12 Causal Momentum-Crash Shield (`0.00e+00` sign-odd, causal, Hard C0)."""
    return _opt12_crash_shield(
        bundle, weights_4h, cfg=cfg, ortho_backup_weights=ortho_backup_weights,
        max_coin=float(max_coin), max_net=float(max_net), max_gross=float(max_gross),
    ).astype(np.float32)


def apply_momentum_crash_pillar_rotation_v18(
    bundle: CryptoMarketBundle,
    pillars: dict[str, np.ndarray],
    *,
    pillar_roles: dict[str, str] | None = None,
    cfg: MomentumCrashShieldConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Native Opt-12 Multi-Pillar Momentum-Crash Rotation (rotates Mom -> Carry/NonBasis during crashes!)."""
    w_rot, diag = _opt12_pillar_rotation(bundle, pillars, pillar_roles=pillar_roles, cfg=cfg)
    return np.asarray(w_rot, dtype=np.float32), diag


def apply_scale_down_only_tail_control(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    cfg: TailShieldConfig | None = None,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Native Opt-18 Scale-Down-Only Tail Control (`m_t in [scale_floor, 1.0]`, NEVER levers up > 1.0x!)."""
    c = cfg or TailShieldConfig.balanced()
    w_out = _opt18_scale_down_tail(bundle, weights_4h, cfg=c, return_diagnostics=False)
    al = np.asarray(bundle.alive, dtype=bool)
    out = np.zeros_like(w_out, dtype=np.float32)
    for t in range(w_out.shape[0]):
        if np.any(al[t]) and float(np.sum(np.abs(w_out[t]))) > 1e-12:
            out[t] = project_c0_heavy_side_np(
                w_out[t], al[t], max_coin=max_coin, max_net=max_net, max_gross=max_gross
            ).astype(np.float32)
    return out


@torch.no_grad()
def build_opt14_carry_basis_specialist_pillar(
    bundle: CryptoMarketBundle,
    *,
    cfg: CarryBasisConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Native Opt-14 Zero-Price-Leakage Deterministic Carry/Basis Specialist Pillar (4h)."""
    enforce_exact_fp32_v18()
    c = cfg or CarryBasisConfig.for_4h()
    model = CanonicalCarryBasisSpecialist(c)
    hrs = torch.tensor([int(t.hour) for t in bundle.timestamps], dtype=torch.float32)
    res = rollout_carry_basis_specialist(
        model,
        X_odd=torch.from_numpy(np.asarray(bundle.X_odd, dtype=np.float32)),
        X_even=torch.from_numpy(np.asarray(bundle.X_even, dtype=np.float32)),
        vol_ref=torch.from_numpy(np.asarray(bundle.vol_ref, dtype=np.float32)),
        v6=torch.from_numpy(np.asarray(bundle.v6, dtype=np.float32)),
        alive=torch.from_numpy(np.asarray(bundle.alive, dtype=bool)),
        hours_utc=hrs,
        cfg=c,
        cov_shrunk=torch.from_numpy(np.asarray(bundle.cov_shrunk, dtype=np.float32)),
    )
    w = res['weights'].detach().cpu().numpy().astype(np.float32)
    diag = {
        'reb_rate': float(res['reb_flags'].float().mean().item()),
        'presettle_guard_rate': float(res['guard_flags'].float().mean().item()),
        'inv_cover_rate': float(res['inv_cover_flags'].float().mean().item()),
    }
    return w, diag


# ---------------------------------------------------------------------------
# 6. Configuration & Calibrated V18 Joint Regularization Budget
# ---------------------------------------------------------------------------

def build_v18_calibrated_gen_config(
    *,
    use_60_transfer: bool = True,
    hard_mask_crowd: bool = False,
    enable_sub_universe: bool = True,
    enable_modality_drop: bool = True,
    enable_vrex: bool = True,
    enable_equiv_aug: bool = True,
    enable_regime_sampler: bool = True,
    enable_ema_swa: bool = True,
) -> V17GeneralizationConfig:
    """Calibrated Supervisor-1 R22 + Opt-04 R5/R9 joint regularization budget."""
    if use_60_transfer:
        sub_cfg = SubUniverseDropoutConfig(
            enabled=bool(enable_sub_universe),
            p_drop_lo=0.20, p_drop_hi=0.35, min_active_coins=16, max_active_coins=36,
            recompute_ranks=True, recompute_broadcasts=True, recompute_zca_mask=True, recompute_veff_floor=True,
        )
    else:
        sub_cfg = SubUniverseDropoutConfig(
            enabled=bool(enable_sub_universe),
            p_drop_lo=0.08, p_drop_hi=0.15, min_active_coins=12, max_active_coins=0,
            recompute_ranks=True, recompute_broadcasts=True, recompute_zca_mask=True, recompute_veff_floor=True,
        )
    mod_cfg = StructuredModalityDropoutConfig(
        enabled=bool(enable_modality_drop and (not hard_mask_crowd)),
        p_crowd_episode_drop=0.20, p_crowd_coin_partial_prob=0.15, partial_coin_drop_frac=0.35,
        p_crowd_scale_jitter=0.12, crowd_jitter_lo=0.65, crowd_jitter_hi=1.35,
        availability_aware=True, target_avail_floor=0.45, mask_brake_oi=False,
    )
    aug_cfg = EquivariantAugConfig(
        enabled=bool(enable_equiv_aug), antithetic_sign_flip=True, sign_flip_mode='antithetic_noise',
        global_vol_scale_lo=0.85, global_vol_scale_hi=1.18, coin_vol_scale_lo=0.90, coin_vol_scale_hi=1.12,
        funding_vol_exp=0.50, ret_clip=0.35,
    )
    reg_cfg = RegimeSamplerConfig(
        enabled=bool(enable_regime_sampler), w_uniform=0.70, w_stress_trend=0.15, w_squeeze_vol=0.15,
        top_quantile=0.20, max_prob_mult=3.0,
    )
    w_cfg = WeightSpaceRegConfig(
        ema_decay=0.80, ema_start_frac=0.55 if enable_ema_swa else 1.0, swa_tail_frac=0.35, blend_ema_weight=0.50,
        spectral_penalty_coef=0.0020, spectral_target_odd=1.15, spectral_target_even=1.35,
        spectral_target_router=1.60, spectral_relative_to_init=True, spectral_power_iters=2,
        ortho_decorr_coef=0.0010, l2_init_anchor_coef=0.0001,
    )
    vrex_cfg = CrossUniverseVRExConfig(
        enabled=bool(enable_vrex), n_groups=4, beta_vrex_coin=0.020, beta_worst_group=0.015,
    )
    return V17GeneralizationConfig(
        sub_universe=sub_cfg, modality_drop=mod_cfg, equivariant_aug=aug_cfg,
        regime_sampler=reg_cfg, weight_reg=w_cfg, vrex_coin=vrex_cfg,
    )


@dataclass
class CVaRSHACConfigV18:
    """Full V18 Grand Synthesis training & architecture configuration."""

    feature_mode: str = 'v18_universal'      # 'v18_universal' (68o/43e) | 'v17_v4' (67o/42e)
    arch_mode: str = 'factor_isolated_v18'   # 'factor_isolated_v18' (Opt-06 V18) | 'v17_grand'
    odd_dim: int = V18_EXT_STATE_ODD_DIM
    even_dim: int = V18_EXT_STATE_EVEN_DIM
    # Opt-06 FactorIsolatedV18Actor dimensions
    d_stream: int = 16
    d_even: int = 40
    n_stream_heads: int = 2
    d_qk_stream: int = 4
    cap_mom: float = 0.45
    cap_carry: float = 0.65
    cap_nonbasis: float = 0.65
    cap_crowd: float = 0.50
    use_gram_schmidt_orth: bool = True
    # Shared / V17-Grand dimensions
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 12
    seq_len: int = 16
    use_temporal: bool = True
    n_heads: int = 4
    d_qk: int = 16
    tau_gate: float = 0.55
    price_mode: str = 'clean'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_nonbasis: bool = False
    hard_mask_crowd: bool = False
    use_inertial_head: bool = True
    inertial_mode: str = 'weight_space'
    inertia_g_max: float = 0.55
    use_layerscale: bool = True
    alpha_attn_init: float = 0.12
    alpha_temp_init: float = 0.18
    alpha_max: float = 0.75
    domain_shift_mask_idx: tuple[int, ...] = ()
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    num_envs: int = 24
    horizon: int = 24
    total_iters: int = 32
    critic_epochs: int = 3
    critic_step_stride: int = 1
    critic_w_mono: float = 0.50
    gamma: float = 0.985
    gae_lambda: float = 0.92
    lambda_cvar: float = 0.32
    lr_actor_base: float = 4.5e-4
    lr_actor_sub_mult: float = 4.0
    lr_actor_even_mult: float = 2.5
    lr_critic: float = 1.4e-3
    weight_decay: float = 1e-4
    polyak_tau: float = 0.10
    noise_std_start: float = 0.20
    noise_std_end: float = 0.06
    carry_dropout_p: float = 0.35
    missing_oi_stress_prob: float = 0.15
    gate_ent_coef: float = 0.015
    factor_orth_coef: float = 0.020
    w_static_bias_reg: float = 0.0025        # Opt-15 differentiable causal static-bias regularizer
    action_reg_coef: float = 0.0004
    max_grad_norm: float = 5.0
    use_v18_generalization: bool = True
    use_v18_domain_gen_v2: bool = True       # Opt-04 V18DomainGenCoordinator (ModV2 + RegimeInv)
    u16_equal_treatment: bool = True
    use_ema_swa_blend: bool = True
    gen_cfg: V17GeneralizationConfig = field(default_factory=build_v18_calibrated_gen_config)

    def to_v18_arch_cfg(self, *, odd_dim: int | None = None, even_dim: int | None = None) -> V18ArchConfig:
        pm = 'clean' if self.price_mode == 'ortho_nonbasis' else self.price_mode
        cm = 'basis_only' if self.carry_mode == 'basis_strict' else self.carry_mode
        return V18ArchConfig(
            odd_dim=int(odd_dim if odd_dim is not None else self.odd_dim),
            even_dim=int(even_dim if even_dim is not None else self.even_dim),
            price_mode=pm,
            carry_mode=cm,
            d_stream=int(self.d_stream),
            d_even=int(self.d_even),
            d_critic=int(self.d_critic),
            n_stream_heads=int(self.n_stream_heads),
            d_qk_stream=int(self.d_qk_stream),
            cap_mom=float(self.cap_mom),
            cap_carry=float(self.cap_carry),
            cap_nonbasis=float(self.cap_nonbasis),
            cap_crowd=float(self.cap_crowd),
            tau_gate=float(self.tau_gate),
            use_gram_schmidt_orth=bool(self.use_gram_schmidt_orth),
            hard_mask_mom=bool(self.hard_mask_price),
            hard_mask_carry=bool(self.hard_mask_carry),
            hard_mask_nonbasis=bool(self.hard_mask_nonbasis),
            hard_mask_crowd=bool(self.hard_mask_crowd),
            use_temporal=bool(self.use_temporal),
            d_temp=int(self.d_temp),
            temp_max_len=int(self.seq_len),
            use_inertial_head=bool(self.use_inertial_head),
            inertial_mode=str(self.inertial_mode),
            inertia_g_max=float(self.inertia_g_max),
        )

    def to_arch_cfg(self) -> V17ArchConfig:
        pm = 'clean' if self.price_mode == 'ortho_nonbasis' else self.price_mode
        cm = 'basis_only' if self.carry_mode == 'basis_strict' else self.carry_mode
        return V17ArchConfig(
            odd_dim=int(self.odd_dim), even_dim=int(self.even_dim),
            d_model=int(self.d_model), d_critic=int(self.d_critic),
            d_temp=int(self.d_temp), temp_max_len=int(self.seq_len),
            use_temporal=bool(self.use_temporal), n_heads=int(self.n_heads), d_qk=int(self.d_qk),
            tau_gate=float(self.tau_gate), price_mode=pm, carry_mode=cm,
            hard_mask_price=bool(self.hard_mask_price), hard_mask_carry=bool(self.hard_mask_carry),
            hard_mask_crowd=bool(self.hard_mask_crowd), use_inertial_head=bool(self.use_inertial_head),
            inertial_mode=str(self.inertial_mode), inertia_g_max=float(self.inertia_g_max),
            use_layerscale=bool(self.use_layerscale), alpha_attn_init=float(self.alpha_attn_init),
            alpha_temp_init=float(self.alpha_temp_init), alpha_max=float(self.alpha_max),
        )


def build_v18_actor(
    cfg: CVaRSHACConfigV18,
    *,
    device: torch.device | str = 'cpu',
    odd_dim: int | None = None,
    even_dim: int | None = None,
) -> FactorIsolatedV18Actor | EquivariantV18GrandActor:
    od = int(odd_dim if odd_dim is not None else cfg.odd_dim)
    ed = int(even_dim if even_dim is not None else cfg.even_dim)
    if cfg.arch_mode == 'factor_isolated_v18':
        lay = build_v18_universal_stream_layout(
            odd_dim=od, even_dim=ed, feature_mode=cfg.feature_mode,
            price_mode=cfg.price_mode, carry_mode=cfg.carry_mode,
        )
        ac = cfg.to_v18_arch_cfg(odd_dim=od, even_dim=ed)
        return FactorIsolatedV18Actor(ac, layout=lay).to(torch.device(device))
    ac17 = cfg.to_arch_cfg()
    ac17.price_mode = str(cfg.price_mode)
    ac17.carry_mode = str(cfg.carry_mode)
    return EquivariantV18GrandActor(ac17, odd_dim=od, even_dim=ed, feature_mode=cfg.feature_mode).to(torch.device(device))


def build_v18_critic(
    cfg: CVaRSHACConfigV18,
    *,
    device: torch.device | str = 'cpu',
    odd_dim: int | None = None,
    even_dim: int | None = None,
) -> MonotoneQuantileCriticV18 | EvenQuantileCritic10V18:
    od = int(odd_dim if odd_dim is not None else cfg.odd_dim)
    ed = int(even_dim if even_dim is not None else cfg.even_dim)
    if cfg.arch_mode == 'factor_isolated_v18':
        lay = build_v18_universal_stream_layout(
            odd_dim=od, even_dim=ed, feature_mode=cfg.feature_mode,
            price_mode=cfg.price_mode, carry_mode=cfg.carry_mode,
        )
        return MonotoneQuantileCriticV18(
            lay, d_critic=int(cfg.d_critic), d_odd_sub=max(12, int(cfg.d_critic) // 2)
        ).to(torch.device(device))
    return EvenQuantileCritic10V18(odd_dim=od, even_dim=ed, d_critic=int(cfg.d_critic)).to(torch.device(device))


# ---------------------------------------------------------------------------
# 7. Exact V18 Invariant Probe (Supports BOTH FactorIsolatedV18 & V17Grand + Opt-13!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_v18_grand_invariants(
    actor: FactorIsolatedV18Actor | EquivariantV18GrandActor,
    critic: MonotoneQuantileCriticV18 | EvenQuantileCritic10V18,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (6, 4),
    seq_len: int = 6,
    lambda_cvar: float = 0.32,
    feature_mode: str = 'v18_universal',
) -> dict[str, Any]:
    """Comprehensive bit-exact FP32 invariant probe incl. Opt-06 monotone critic & Opt-13 outage sanitizer."""
    enforce_exact_fp32_v18()
    dev = torch.device(device)
    was_a, was_c = actor.training, critic.training
    actor.eval()
    critic.eval()
    gen = torch.Generator(device='cpu').manual_seed(202618)

    is_fi = isinstance(actor, FactorIsolatedV18Actor)
    D_o = int(actor.layout.odd_dim) if is_fi else int(actor.odd_dim)
    D_e = int(actor.layout.even_dim) if is_fi else int(actor.even_dim)
    L = max(int(seq_len), 2)

    mu_odd_err = 0.0
    q10_even_err = 0.0
    cvar_even_err = 0.0
    q10_monotone_ok = True
    perm_err = 0.0
    causal_err = 0.0
    dead_actor_err = 0.0
    dead_critic_err = 0.0
    missing_oi_odd_err = 0.0
    missing_oi_finite = True
    opt13_sanitized_finite = True

    schema_13 = get_v17_modality_schema(odd_dim=D_o, even_dim=D_e)
    sanitizer_13 = ResilientFeatureSanitizer(schema=schema_13, cfg=SanitizerConfig())

    for N in n_coins_list:
        B = 2
        so = torch.randn((B, N, D_o), generator=gen, dtype=torch.float32).to(dev)
        se = torch.rand((B, N, D_e), generator=gen, dtype=torch.float32).to(dev) + 0.1
        alive = torch.ones((B, N), dtype=torch.float32, device=dev)
        if N >= 4:
            alive[:, -1] = 0.0
        af = alive.unsqueeze(-1)
        so = so * af
        se = se * af

        seq_o = torch.randn((B, L, N, D_o), generator=gen, dtype=torch.float32).to(dev) * alive.view(B, 1, N, 1)
        seq_e = (torch.rand((B, L, N, D_e), generator=gen, dtype=torch.float32).to(dev) + 0.1) * alive.view(B, 1, N, 1)

        # 1. Exact Sign-Odd Actor & Sign-Even Monotone Critic
        mu_p, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        mu_n, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
        mu_odd_err = max(mu_odd_err, float((mu_p + mu_n).abs().max().item()))

        q_p = critic(so, se)
        q_n = critic(-so, se)
        q10_even_err = max(q10_even_err, float((q_p - q_n).abs().max().item()))
        if isinstance(critic, MonotoneQuantileCriticV18):
            q10_monotone_ok = q10_monotone_ok and bool((q_p[:, 1:] >= q_p[:, :-1]).all().item())
        cv_p = critic.cvar_value(so, se, lambda_cvar=lambda_cvar)
        cv_n = critic.cvar_value(-so, se, lambda_cvar=lambda_cvar)
        cvar_even_err = max(cvar_even_err, float((cv_p - cv_n).abs().max().item()))

        # 2. Coin-Permutation Equivariance
        perm = torch.randperm(N, generator=gen).to(dev)
        inv_perm = torch.argsort(perm)
        mu_perm, _ = actor(so[:, perm], se[:, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
        perm_err = max(perm_err, float((mu_perm[:, inv_perm] - mu_p).abs().max().item()))

        # 3. Dead-Coin Masking under +-1e5 Poisoning
        if N >= 4:
            so_pois = so.clone()
            se_pois = se.clone()
            so_pois[:, -1, :] = 1e5
            se_pois[:, -1, :] = 0.0
            mu_pois, _ = actor(so_pois, se_pois, seq_odd=seq_o, seq_even=seq_e)
            dead_actor_err = max(dead_actor_err, float((mu_pois - mu_p).abs().max().item()))
            q_pois = critic(so_pois, se_pois)
            dead_critic_err = max(dead_critic_err, float((q_pois - q_p).abs().max().item()))

        # 4. Exact Temporal Causal Prefix Invariance
        if actor.temporal_enc is not None:
            T_c = max(L + 4, 8)
            so_all = torch.randn((T_c, N, D_o), generator=gen, dtype=torch.float32).to(dev)
            se_all = torch.rand((T_c, N, D_e), generator=gen, dtype=torch.float32).to(dev) + 0.1
            t_cut = T_c - 2
            so_fut = so_all.clone()
            se_fut = se_all.clone()
            so_fut[t_cut:] = -so_fut[t_cut:] * 3.0 + 2.0
            se_fut[t_cut:] = 9.0
            if is_fi:
                t1 = actor.precompute_block_isolated_temporal_features(so_all, se_all, seq_len=L, chunk_size=4)
                t2 = actor.precompute_block_isolated_temporal_features(so_fut, se_fut, seq_len=L, chunk_size=4)
            else:
                t1 = actor.precompute_full_temporal_features(so_all, se_all, chunk_size=4)
                t2 = actor.precompute_full_temporal_features(so_fut, se_fut, chunk_size=4)
            for a1, a2 in zip(t1, t2):
                causal_err = max(causal_err, float((a1[:t_cut] - a2[:t_cut]).abs().max().item()))

        # 5. Opt-13 Missing-OI Stress + NaN/Inf Outage Sanitizer Invariance
        so_nooi, se_nooi = apply_missing_oi_mask_torch(so, se, mask_prob_or_flag=1.0, mask_brake_oi=False, feature_mode=feature_mode)
        mu_nooi_p, _ = actor(so_nooi, se_nooi)
        mu_nooi_n, _ = actor(-so_nooi, se_nooi)
        missing_oi_finite = missing_oi_finite and bool(torch.isfinite(mu_nooi_p).all().item())
        missing_oi_odd_err = max(missing_oi_odd_err, float((mu_nooi_p + mu_nooi_n).abs().max().item()))

        so_deg, se_deg, _ = inject_feed_degradation(so.cpu(), se.cpu(), alive.cpu(), mode='full_micro_outage', schema=schema_13)
        so_san, se_san, _ = sanitizer_13.sanitize_sequence(so_deg, se_deg, alive.cpu())
        mu_san, _ = actor(so_san.to(dev), se_san.to(dev))
        opt13_sanitized_finite = opt13_sanitized_finite and bool(torch.isfinite(mu_san).all().item())

    actor.train(was_a)
    critic.train(was_c)
    exact_zero = (
        mu_odd_err == 0.0
        and q10_even_err == 0.0
        and cvar_even_err == 0.0
        and causal_err == 0.0
        and dead_actor_err == 0.0
        and dead_critic_err == 0.0
        and missing_oi_odd_err == 0.0
        and missing_oi_finite
        and opt13_sanitized_finite
        and q10_monotone_ok
    )
    return {
        'arch_type': type(actor).__name__,
        'critic_type': type(critic).__name__,
        'mu_sign_odd_max_err': mu_odd_err,
        'q10_sign_even_max_err': q10_even_err,
        'cvar_sign_even_max_err': cvar_even_err,
        'q10_monotone_non_crossing': q10_monotone_ok,
        'perm_max_err': perm_err,
        'causal_prefix_max_err': causal_err,
        'dead_coin_leak_actor_max_err': dead_actor_err,
        'dead_coin_leak_critic_max_err': dead_critic_err,
        'missing_oi_sign_odd_max_err': missing_oi_odd_err,
        'missing_oi_finite': missing_oi_finite,
        'opt13_sanitized_finite': opt13_sanitized_finite,
        'exact_fp32_zero': exact_zero,
    }


# ---------------------------------------------------------------------------
# 8. Deterministic V18 Rollout (Supports BOTH FactorIsolatedV18 & V17Grand + Opt-13)
# ---------------------------------------------------------------------------

@torch.no_grad()
def deterministic_rollout_v18_actor(
    actor: FactorIsolatedV18Actor | EquivariantV18GrandActor,
    env: FastV18CryptoEnv,
    t_start: int,
    t_end: int,
    *,
    cfg: CVaRSHACConfigV18,
    missing_oi_eval: bool = False,
    sanitize_oi_live: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run deterministic causal rollout on `[t_start, t_end)` using O(1) sparse temporal precomputation."""
    actor.eval()
    is_fi = isinstance(actor, FactorIsolatedV18Actor)
    dev = env.device
    N = env.N
    T_span = max(int(t_end) - int(t_start), 0)
    out = np.zeros((T_span, N), dtype=np.float32)
    if T_span == 0:
        return out, {'gate_mean': None, 'gate_std': None, 'mean_hold_frac': None}

    reb = max(int(env.env_cfg.rebalance_bars), 1)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    eq_dd = torch.zeros((1,), dtype=torch.float32, device=dev)
    port_vol_ann = torch.full((1,), float(env.env_cfg.target_vol_ann), dtype=torch.float32, device=dev)
    peak_eq = torch.ones((1,), dtype=torch.float32, device=dev)
    cur_eq = torch.ones((1,), dtype=torch.float32, device=dev)

    san13 = ResilientFeatureSanitizer(schema=get_v17_modality_schema(env.odd_dim, env.even_dim)) if sanitize_oi_live else None

    reb_bars = [t for i, t in enumerate(range(int(t_start), int(t_end))) if (i % reb == 0)]
    pre_temp_map: dict[int, tuple[torch.Tensor, ...]] = {}
    if actor.temporal_enc is not None and reb_bars:
        s_o_ex = env.S_odd_exog
        s_e_ex = env.S_even_exog
        if missing_oi_eval:
            s_o_ex, s_e_ex = apply_missing_oi_mask_torch(
                s_o_ex, s_e_ex, mask_prob_or_flag=1.0, mask_brake_oi=False, feature_mode=env.feature_mode
            )
        if is_fi:
            t_tup = actor.precompute_block_isolated_temporal_features(
                s_o_ex, s_e_ex, seq_len=cfg.seq_len, chunk_size=256, eval_indices=reb_bars
            )
            for idx_k, tb in enumerate(reb_bars):
                pre_temp_map[tb] = tuple(x[idx_k : idx_k + 1] for x in t_tup)
        else:
            hp_r, hn_r, he_r = actor.precompute_full_temporal_features(
                s_o_ex, s_e_ex, chunk_size=256, eval_indices=reb_bars
            )
            for idx_k, tb in enumerate(reb_bars):
                pre_temp_map[tb] = (hp_r[idx_k : idx_k + 1], hn_r[idx_k : idx_k + 1], he_r[idx_k : idx_k + 1])

    proj_fn = project_weights_v18_torch if is_fi else project_weights_v17_torch
    gates_log: list[np.ndarray] = []
    hold_fracs: list[float] = []
    for i, t in enumerate(range(int(t_start), int(t_end))):
        t_i = torch.tensor([t], dtype=torch.long, device=dev)
        alive_f = env.alive[t_i].to(torch.float32)
        if i % reb == 0:
            so, se = env.build_obs_fast(t_i, w_prev, dw_prev, eq_dd, port_vol_ann, i, apply_domain_mask=True)
            if missing_oi_eval:
                so, se = apply_missing_oi_mask_torch(
                    so, se, mask_prob_or_flag=1.0, mask_brake_oi=False, feature_mode=env.feature_mode
                )
            if san13 is not None:
                so_c, se_c, _ = san13.sanitize_sequence(so.cpu(), se.cpu(), alive_f.cpu())
                so, se = so_c.to(dev), se_c.to(dev)
            mu, _ = actor(so, se, precomputed_temp=pre_temp_map.get(t))  # type: ignore[arg-type]
            w_ex = proj_fn(
                mu, w_prev, alive_f, env.v_eff[t_i], env.cov_shrunk[t_i], env.p_corr[t_i],
                env.mkt_beta[t_i], eq_dd,
                env.X_odd[t_i, :, 3], env.X_odd[t_i, :, 4], env.X_even[t_i, :, 8], env.v_ratio[t_i],
                env.env_cfg,
                actor=actor,  # type: ignore[arg-type]
                brake_strength=cfg.brake_strength,
                ema_cover=cfg.ema_cover,
                rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut,
                m_mkt_t=env.m_mkt[t_i],
                apply_deadband=(i > 0),
            )
            if getattr(actor, 'last_simplex_w', None) is not None:
                gates_log.append(actor.last_simplex_w[0].detach().cpu().numpy().astype(np.float64))
            if getattr(actor, 'last_hold_frac', None) is not None:
                hold_fracs.append(float(actor.last_hold_frac))
        else:
            w_ex = _project_c0_v15_zc_torch(
                w_prev * alive_f, alive_f,
                max_coin=env.env_cfg.max_coin, max_net=0.05, max_gross=env.env_cfg.max_gross,
                rel_share_cap=0.0, zero_center=bool(env.env_cfg.zero_center),
            )
        w_ex = w_ex.to(torch.float32)

        out[i] = w_ex[0].detach().cpu().numpy().astype(np.float32)
        dw = w_ex - w_prev
        if t + 1 < env.T:
            ret_next = env.ret1[t + 1 : t + 2] * alive_f
            fnd_next = env.funding[t + 1 : t + 2] * alive_f
            cost_1x = (
                float(env.reward_cfg.fee_rate) * dw.abs().sum(dim=-1)
                + float(env.reward_cfg.impact_coef) * (env.vol_ref[t_i] * torch.pow(dw.abs() + 1e-12, 1.5) * alive_f).sum(dim=-1)
            )
            net_r = (w_ex * ret_next - w_ex * fnd_next).sum(dim=-1) - cost_1x
            cur_eq = cur_eq * torch.clamp(1.0 + net_r, min=0.2)
            peak_eq = torch.maximum(peak_eq, cur_eq)
            eq_dd = torch.clamp(1.0 - cur_eq / peak_eq.clamp(min=1e-6), min=0.0, max=0.95)
            pv = torch.einsum('bi,bij,bj->b', w_ex, env.cov_shrunk[t_i], w_ex).clamp(min=1e-12)
            port_vol_ann = torch.sqrt(pv) * math.sqrt(float(BARS_PER_YEAR))
        w_prev = w_ex
        dw_prev = dw

    diag = {
        'gate_mean': np.mean(gates_log, axis=0).tolist() if gates_log else None,
        'gate_std': np.std(gates_log, axis=0).tolist() if gates_log else None,
        'mean_hold_frac': float(np.mean(hold_fracs)) if hold_fracs else None,
    }
    return out, diag


# ---------------------------------------------------------------------------
# 9. V18 CVaR-SHAC Fold-Seed Trainer (Uniting Opt-03 + 04 + 05 + 06 + 13 + 15!)
# ---------------------------------------------------------------------------

def train_cvar_shac_v18_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: V18RewardConfig,
    cfg: CVaRSHACConfigV18,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: FastV18CryptoEnv | None = None,
    eval_env_cached: FastV18CryptoEnv | None = None,
) -> tuple[FactorIsolatedV18Actor | EquivariantV18GrandActor, MonotoneQuantileCriticV18 | EvenQuantileCritic10V18, dict[str, Any]]:
    """Train one V18 Grand Synthesis fold-seed with Opt-03/04/05/06/13/15 fully wired."""
    enforce_exact_fp32_v18()
    dev = torch.device(device)
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(seed))

    t_env = train_env_cached or FastV18CryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        feature_mode=cfg.feature_mode,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        domain_shift_mask_idx=cfg.domain_shift_mask_idx,
    )
    e_env = eval_env_cached or FastV18CryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        feature_mode=cfg.feature_mode,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        domain_shift_mask_idx=cfg.domain_shift_mask_idx,
    )

    actor = build_v18_actor(cfg, device=dev, odd_dim=t_env.odd_dim, even_dim=t_env.even_dim)
    critic = build_v18_critic(cfg, device=dev, odd_dim=t_env.odd_dim, even_dim=t_env.even_dim)
    target_critic = copy.deepcopy(critic).eval()

    is_fi = isinstance(actor, FactorIsolatedV18Actor)
    proj_fn = project_weights_v18_torch if is_fi else project_weights_v17_torch
    base_p, even_p, sub_p = actor.param_groups_v18() if is_fi else actor.param_groups_v17()

    opt_a = torch.optim.AdamW(
        [
            {'params': base_p, 'lr': float(cfg.lr_actor_base), 'weight_decay': float(cfg.weight_decay)},
            {'params': sub_p, 'lr': float(cfg.lr_actor_base * cfg.lr_actor_sub_mult), 'weight_decay': float(cfg.weight_decay)},
            {'params': even_p, 'lr': float(cfg.lr_actor_base * cfg.lr_actor_even_mult), 'weight_decay': float(cfg.weight_decay)},
        ]
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=float(cfg.lr_critic), weight_decay=float(cfg.weight_decay))

    tot_it = max(int(cfg.total_iters), 1)
    H = max(int(cfg.horizon), 1)
    B = max(int(cfg.num_envs), 2)
    if B % 2 == 1:
        B += 1
    half_B = B // 2
    N_tr = t_env.N
    reb = max(int(env_cfg.rebalance_bars), 1)

    t_lo = max(int(getattr(split, 'train_start', 0)) + 1, int(cfg.seq_len), 2)
    t_hi = max(int(split.train_end) - H - 2, t_lo + 1)

    gen_pipe: V17GeneralizationPipeline | None = None
    probs_t: torch.Tensor | None = None
    min_t_start = t_lo
    if cfg.use_v18_generalization and (t_hi - t_lo) >= 16 and N_tr >= 12:
        try:
            gen_pipe = V17GeneralizationPipeline(actor, total_iters=tot_it, cfg=cfg.gen_cfg)
            probs_t, min_t_start, _ = gen_pipe.prepare_fold_sampler(train_bundle, split, H, dev)
        except Exception:
            gen_pipe = None
            probs_t = None

    # Opt-04 V18DomainGenCoordinator (ModalityV2 + MomentumRegimeInvariance) & Opt-05 RewardHealthMonitor
    v18_dg_coord = V18DomainGenCoordinator(V18DomainGenConfig()) if cfg.use_v18_domain_gen_v2 else None
    health_mon = RewardHealthMonitor(HealthTripwireThresholds.for_4h())
    sb_cfg = StaticBiasConfig(halflife=126.0, window=max(H, 6), lag=1, apply_c0=False)

    cand_starts = np.arange(t_lo, max(t_hi, t_lo + 1), dtype=np.int64)
    rng_np = np.random.default_rng(int(seed) + 17)
    gen_th = torch.Generator(device='cpu').manual_seed(int(seed) + 31)
    gen_dev = torch.Generator(device=dev).manual_seed(int(seed) + 41)

    logs_iter: list[dict[str, float]] = []
    recomp_v18_rk = bool(gen_pipe is not None and gen_pipe.sub_drop.cfg.enabled and gen_pipe.sub_drop.cfg.recompute_ranks)
    mod_drop_on = bool(gen_pipe is not None and gen_pipe.mod_drop.cfg.enabled)

    for it in range(tot_it):
        progress = float(it) / max(float(tot_it - 1), 1.0)
        noise_std = float(cfg.noise_std_start) + progress * (float(cfg.noise_std_end) - float(cfg.noise_std_start))

        ep_state: dict[str, Any] | None = None
        if gen_pipe is not None and probs_t is not None:
            ep_state = gen_pipe.begin_episode(t_env, probs_t, min_t_start, B, generator=gen_dev)
            starts = ep_state['t_starts']
            sign_b = ep_state['sign_b'] if gen_pipe.aug.cfg.enabled else torch.ones(B, dtype=torch.float32, device=dev)
            coin_keep = ep_state.get('keep_mask')
            crowd_keep = ep_state.get('crowd_keep_bn') if mod_drop_on else None
        else:
            pick = rng_np.integers(0, len(cand_starts), size=half_B)
            starts_half = torch.tensor(cand_starts[pick], dtype=torch.long, device=dev)
            starts = torch.cat([starts_half, starts_half], dim=0)
            sign_b = torch.cat(
                [torch.ones(half_B, dtype=torch.float32, device=dev), -torch.ones(half_B, dtype=torch.float32, device=dev)],
                dim=0,
            )
            coin_keep = None
            crowd_keep = None

        # Opt-13 Explicit Missing-OI stress episodes (paired identically across antithetic twins!)
        if float(cfg.missing_oi_stress_prob) > 0.0 and (not cfg.hard_mask_crowd):
            oi_drop_half = (torch.rand((half_B, 1), generator=gen_th) < float(cfg.missing_oi_stress_prob)).to(
                device=dev, dtype=torch.float32
            )
            oi_keep_ep = 1.0 - torch.cat([oi_drop_half, oi_drop_half], dim=0).expand(B, N_tr)
            crowd_keep = oi_keep_ep if crowd_keep is None else (crowd_keep * oi_keep_ep)

        drop_carry_mask: torch.Tensor | None = None
        if float(cfg.carry_dropout_p) > 0.0 and (not cfg.hard_mask_carry):
            dc_half = (torch.rand((half_B,), generator=gen_th) < float(cfg.carry_dropout_p)).to(
                device=dev, dtype=torch.float32
            )
            drop_carry_mask = torch.cat([dc_half, dc_half], dim=0)

        actor.train()
        opt_a.zero_grad(set_to_none=True)

        w_prev = torch.zeros((B, N_tr), dtype=torch.float32, device=dev)
        dw_prev = torch.zeros((B, N_tr), dtype=torch.float32, device=dev)
        eq_dd = torch.zeros((B,), dtype=torch.float32, device=dev)
        port_vol_ann = torch.full((B,), float(env_cfg.target_vol_ann), dtype=torch.float32, device=dev)
        dd_init = torch.zeros((B,), dtype=torch.float32, device=dev)
        cum_coin_pnl = torch.zeros((B, N_tr), dtype=torch.float32, device=dev)
        discount = 1.0

        w_exec_list, w_prev_list = [], []
        ret_list, fund_list, vref_list, v6_list, beta_list, cov_list, alive_list, mmkt_list = (
            [], [], [], [], [], [], [], []
        )
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        gate_reg_acc = torch.zeros((), dtype=torch.float32, device=dev)
        n_reb_steps = 0

        for h in range(H):
            t_idx = torch.clamp(starts + h, max=t_env.T - 2)
            t_next = torch.clamp(t_idx + 1, max=t_env.T - 1)
            so_raw, se_raw = t_env.build_obs_fast(
                t_idx, w_prev, dw_prev, eq_dd, port_vol_ann, h, apply_domain_mask=False
            )
            if gen_pipe is not None and ep_state is not None:
                st = gen_pipe.transform_step(so_raw, se_raw, t_env, t_idx, t_next, ep_state)
                alive_eff = st['alive']
                so_sub, se_sub = st['s_odd'], st['s_even']
                if crowd_keep is not None:
                    so_sub, se_sub = apply_missing_oi_mask_torch(
                        so_sub, se_sub, mask_prob_or_flag=(1.0 - crowd_keep), mask_brake_oi=False,
                        feature_mode=t_env.feature_mode,
                    )
                so_step, se_step = _apply_v18_extra_gen_transforms(
                    so_sub, se_sub, alive_eff, crowd_keep,
                    feature_mode=t_env.feature_mode,
                    recompute_v18_ranks=recomp_v18_rk,
                    mod_drop_enabled=(crowd_keep is not None),
                    odd_channel_mask=t_env.odd_channel_mask if t_env.has_domain_mask else None,
                )
                v_eff_t, cov_t, p_corr_t, beta_t = st['v_eff'], st['cov'], st['p_corr'], st['mkt_beta']
                vref_t, v6_t, vr_t = st['vol_ref'], st['v6'], st['v_ratio']
                mom18_t, mom42_t, oi_d42_t = st['mom18'], st['mom42'], st['oi_d42']
                r_step, f_step = st['ret1'], st['funding']
            else:
                alive_eff = t_env.alive[t_idx].to(torch.float32)
                so_sub, se_sub = so_raw * alive_eff.unsqueeze(-1), se_raw * alive_eff.unsqueeze(-1)
                if crowd_keep is not None:
                    so_sub, se_sub = apply_missing_oi_mask_torch(
                        so_sub, se_sub, mask_prob_or_flag=(1.0 - crowd_keep), mask_brake_oi=False,
                        feature_mode=t_env.feature_mode,
                    )
                so_step, se_step = _apply_v18_extra_gen_transforms(
                    so_sub, se_sub, alive_eff, crowd_keep,
                    feature_mode=t_env.feature_mode,
                    recompute_v18_ranks=False,
                    mod_drop_enabled=(crowd_keep is not None),
                    odd_channel_mask=t_env.odd_channel_mask if t_env.has_domain_mask else None,
                )
                so_step = so_step * sign_b.view(B, 1, 1)
                v_eff_t, cov_t, p_corr_t, beta_t = t_env.v_eff[t_idx], t_env.cov_shrunk[t_idx], t_env.p_corr[t_idx], t_env.mkt_beta[t_idx]
                vref_t, v6_t, vr_t = t_env.vol_ref[t_idx], t_env.v6[t_idx], t_env.v_ratio[t_idx]
                mom18_t = t_env.X_odd[t_idx, :, 3] * sign_b.view(B, 1)
                mom42_t = t_env.X_odd[t_idx, :, 4] * sign_b.view(B, 1)
                oi_d42_t = t_env.X_even[t_idx, :, 8]
                r_step = t_env.ret1[t_next] * sign_b.view(B, 1)
                f_step = t_env.funding[t_next] * sign_b.view(B, 1)

            buf_odd.append(so_step.detach())
            buf_even.append(se_step.detach())

            if h % reb == 0:
                seq_o, seq_e = (None, None)
                if actor.temporal_enc is not None:
                    seq_o, seq_e = t_env.build_exogenous_window_fast(
                        t_idx, cfg.seq_len, coin_keep=coin_keep, crowd_keep=crowd_keep, sign_b=sign_b
                    )
                mu, _ = actor(so_step, se_step, seq_odd=seq_o, seq_even=seq_e, drop_carry_mask=drop_carry_mask)
                if gen_pipe is not None:
                    eps = gen_pipe.aug.sample_exploration_noise(mu.shape, mu.dtype, dev, generator=gen_dev) * noise_std
                else:
                    eps_half = torch.randn((half_B, N_tr), generator=gen_th, dtype=torch.float32).to(dev) * noise_std
                    eps = torch.cat([eps_half, eps_half], dim=0)
                score_act = mu + eps

                w_ex = proj_fn(
                    score_act, w_prev, alive_eff, v_eff_t, cov_t, p_corr_t,
                    beta_t, eq_dd, mom18_t, mom42_t, oi_d42_t, vr_t, env_cfg,
                    actor=actor,  # type: ignore[arg-type]
                    brake_strength=cfg.brake_strength,
                    ema_cover=cfg.ema_cover,
                    rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut,
                    m_mkt_t=t_env.m_mkt[t_idx],
                    ema_alpha_override=1.0 if h == 0 else None,
                    apply_deadband=(h > 0),
                )
                if is_fi:
                    gate_reg_acc = gate_reg_acc + v18_factor_diversity_and_orth_loss(
                        actor, w_ent=float(cfg.gate_ent_coef), w_orth=float(cfg.factor_orth_coef)
                    )
                elif (
                    float(cfg.gate_ent_coef) > 0.0
                    and getattr(actor, 'last_simplex_w', None) is not None
                    and getattr(actor, 'last_avail_mask', None) is not None
                ):
                    gate_reg_acc = gate_reg_acc + float(cfg.gate_ent_coef) * simplex_gate_entropy_loss_v15(
                        actor.last_simplex_w, actor.last_avail_mask
                    )
                n_reb_steps += 1
            else:
                w_ex = _project_c0_v15_zc_torch(
                    w_prev * alive_eff, alive_eff,
                    max_coin=env_cfg.max_coin, max_net=0.05, max_gross=env_cfg.max_gross,
                    rel_share_cap=0.0, zero_center=bool(env_cfg.zero_center),
                )
            w_ex = w_ex.to(torch.float32)

            w_prev_rew = w_ex.detach() if h == 0 else w_prev
            w_exec_list.append(w_ex)
            w_prev_list.append(w_prev_rew)
            ret_list.append(r_step)
            fund_list.append(f_step)
            vref_list.append(vref_t)
            v6_list.append(v6_t)
            beta_list.append(beta_t)
            cov_list.append(cov_t)
            alive_list.append(alive_eff)
            mmkt_list.append(t_env.m_mkt[t_idx])

            if gen_pipe is not None and gen_pipe.vrex.cfg.enabled:
                c_pnl_step = gen_pipe.vrex.step_coin_net_pnl(
                    w_ex, w_prev_rew, r_step, f_step, vref_t, alive_eff,
                    fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
                    funding_reward_mult=reward_cfg.funding_reward_mult, cost_mult_b=None,
                )
                cum_coin_pnl = cum_coin_pnl + discount * c_pnl_step

            discount *= float(cfg.gamma)
            dw_step = w_ex - w_prev
            with torch.no_grad():
                pv_s = torch.einsum('bi,bij,bj->b', w_ex.detach(), cov_t, w_ex.detach()).clamp(min=1e-12)
                port_vol_ann = torch.sqrt(pv_s) * math.sqrt(float(BARS_PER_YEAR))
            w_prev = w_ex
            dw_prev = dw_step

        w_exec_seq = torch.stack(w_exec_list, dim=1)
        w_prev_seq = torch.stack(w_prev_list, dim=1)
        ret_seq = torch.stack(ret_list, dim=1)
        fund_seq = torch.stack(fund_list, dim=1)
        vref_seq = torch.stack(vref_list, dim=1)
        v6_seq = torch.stack(v6_list, dim=1)
        beta_seq = torch.stack(beta_list, dim=1)
        cov_seq = torch.stack(cov_list, dim=1)
        alive_seq = torch.stack(alive_list, dim=1)
        mmkt_seq = torch.stack(mmkt_list, dim=1)

        spec_pen = gen_pipe.weight_penalty(actor) if gen_pipe is not None else torch.zeros((), dtype=torch.float32, device=dev)
        vrex_pen = (
            gen_pipe.vrex.episode_penalty(
                cum_coin_pnl, ep_state['vrex_groups'], target_vol_ann=reward_cfg.target_vol_ann, horizon=H
            )
            if (gen_pipe is not None and ep_state is not None and gen_pipe.vrex.cfg.enabled)
            else torch.zeros((), dtype=torch.float32, device=dev)
        )

        # Opt-15 Differentiable Causal Static-Bias Regularizer (discourages static coin overweights!)
        sb_pen = torch.zeros((), dtype=torch.float32, device=dev)
        if float(cfg.w_static_bias_reg) > 0.0 and H >= 4:
            sb_loss_b, _ = causal_static_bias_loss_torch(
                w_exec_seq.mean(dim=0), alive=alive_seq.mean(dim=0) > 0.5, cfg=sb_cfg
            )
            sb_pen = float(cfg.w_static_bias_reg) * sb_loss_b

        # Opt-04 V18DomainGenCoordinator Momentum Regime Invariance penalty (when enabled & H >= 4)
        dg2_pen = torch.zeros((), dtype=torch.float32, device=dev)
        if v18_dg_coord is not None and H >= 4 and B >= 4:
            try:
                ep_nr = ((w_exec_seq * ret_seq - w_exec_seq * fund_seq) * alive_seq).sum(dim=(1, 2))
                mkt_r = (ret_seq * alive_seq).sum(dim=2) / alive_seq.sum(dim=2).clamp(min=1.0)
                ep_mom = mkt_r.sum(dim=1)
                ep_tr = ep_mom.abs()
                ep_sq = (v6_seq / vref_seq.clamp(min=1e-4) * alive_seq).mean(dim=(1, 2))
                dg2_l, _ = v18_dg_coord.compute_v18_regularization_loss(
                    ep_net_ret=ep_nr, ep_mkt_mom_signed=ep_mom, ep_trend_mag=ep_tr, ep_squeeze_stress=ep_sq,
                    progress=progress, target_vol_ann=reward_cfg.target_vol_ann, horizon=H,
                )
                if torch.isfinite(dg2_l):
                    dg2_pen = dg2_l
            except Exception:
                dg2_pen = torch.zeros((), dtype=torch.float32, device=dev)

        tot_gate_reg = (gate_reg_acc / max(n_reb_steps, 1)) + spec_pen + vrex_pen + sb_pen + dg2_pen

        t_term = torch.clamp(starts + H, max=t_env.T - 1)

        def _build_term_obs(final_eq_dd_attached: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            so_t, se_t = t_env.build_obs_fast(
                t_term, w_prev, dw_prev, final_eq_dd_attached.to(torch.float32), port_vol_ann, H, apply_domain_mask=False
            )
            if gen_pipe is not None and ep_state is not None:
                so_t, se_t = gen_pipe.transform_terminal_obs(so_t, se_t, t_env, t_term, ep_state)
                al_term = ((t_env.alive[t_term] > 0.5) & (ep_state['keep_mask'] > 0.5)).to(so_t.dtype)
            else:
                al_term = t_env.alive[t_term].to(torch.float32)
                so_t = so_t * al_term.unsqueeze(-1) * sign_b.view(B, 1, 1)
                se_t = se_t * al_term.unsqueeze(-1)
            if crowd_keep is not None:
                so_t, se_t = apply_missing_oi_mask_torch(
                    so_t, se_t, mask_prob_or_flag=(1.0 - crowd_keep), mask_brake_oi=False,
                    feature_mode=t_env.feature_mode,
                )
            so_t, se_t = _apply_v18_extra_gen_transforms(
                so_t, se_t, al_term, crowd_keep,
                feature_mode=t_env.feature_mode,
                recompute_v18_ranks=recomp_v18_rk,
                mod_drop_enabled=(crowd_keep is not None),
                odd_channel_mask=t_env.odd_channel_mask if t_env.has_domain_mask else None,
            )
            return so_t, se_t

        step_stats = v18_cvar_shac_actor_critic_update(
            actor=actor,
            critic=critic,
            target_critic=target_critic,
            opt_a=opt_a,
            opt_c=opt_c,
            param_groups_clip=(base_p, sub_p, even_p),
            w_exec_seq=w_exec_seq,
            w_prev_seq=w_prev_seq,
            ret_seq=ret_seq,
            funding_seq=fund_seq,
            vol_ref_seq=vref_seq,
            v6_seq=v6_seq,
            mkt_beta_seq=beta_seq,
            cov_seq=cov_seq,
            alive_seq=alive_seq,
            dd_init=dd_init,
            buf_odd=buf_odd,
            buf_even=buf_even,
            build_term_obs_fn=_build_term_obs,
            v18_cfg=reward_cfg,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            lambda_cvar=cfg.lambda_cvar,
            critic_w_mono=cfg.critic_w_mono,
            critic_epochs=cfg.critic_epochs,
            critic_step_stride=cfg.critic_step_stride,
            polyak_tau=cfg.polyak_tau,
            max_grad_norm=cfg.max_grad_norm,
            m_mkt_seq=mmkt_seq,
            gate_reg=tot_gate_reg,
            action_reg_coef=cfg.action_reg_coef,
            progress=progress,
        )
        health_mon.record_step(it, step_stats)
        logs_iter.append(step_stats)

        if gen_pipe is not None:
            gen_pipe.step_end(actor, it)

    if gen_pipe is not None and cfg.use_ema_swa_blend:
        gen_pipe.finalize_actor(actor)

    w_val, _ = deterministic_rollout_v18_actor(actor, e_env, split.val_start, split.val_end, cfg=cfg)
    w_test, diag_test = deterministic_rollout_v18_actor(actor, e_env, split.test_start, split.test_end, cfg=cfg)

    fold_log: dict[str, Any] = {
        'refit': split.refit,
        'seed': int(seed),
        'feature_mode': cfg.feature_mode,
        'arch_mode': cfg.arch_mode,
        'odd_dim': int(t_env.odd_dim),
        'even_dim': int(t_env.even_dim),
        'actor_loss_end': round(float(logs_iter[-1]['actor_loss']), 5) if logs_iter else 0.0,
        'critic_loss_end': round(float(logs_iter[-1]['critic_loss']), 5) if logs_iter else 0.0,
        'critic_q_cross_rate_end': round(float(logs_iter[-1]['critic_q_cross_rate']), 5) if logs_iter else 0.0,
        'ann_to_est_end': round(float(logs_iter[-1]['ann_to_est_mean']), 3) if logs_iter else 0.0,
        'health_summary': health_mon.summarize(),
        'gate_mean': diag_test['gate_mean'],
        'gate_std': diag_test['gate_std'],
        'mean_hold_frac': diag_test['mean_hold_frac'],
        'w_val_oos': w_val,
        'w_test_oos': w_test,
    }
    return actor, critic, fold_log


__all__ = [
    'CARRY_V18_BASIS_DISLOC_IDX',
    'CARRY_V18_UNIV_BASIS_IDX',
    'CVaRSHACConfigV18',
    'CausalDGSeedGateConfig',
    'DOMAIN_SHIFT_MASK_7_IDX',
    'DOMAIN_SHIFT_MASK_MICRO4_IDX',
    'EquivariantV18GrandActor',
    'EvenQuantileCritic10V18',
    'FactorIsolatedV18Actor',
    'FastV18CryptoEnv',
    'MonotoneQuantileCriticV18',
    'PROTECTED_EVEN_FILM_IDX',
    'V18CarryBasisExpertAdapter',
    'V18RewardConfig',
    'V18_CROWD_OI_EVEN_BLOCK_IDX',
    'V18_CROWD_OI_ODD_BLOCK_IDX',
    'apply_missing_oi_mask_torch',
    'apply_momentum_crash_pillar_rotation_v18',
    'apply_momentum_crash_shield_causal',
    'apply_scale_down_only_tail_control',
    'apply_static_bias_neutralizer_causal',
    'build_opt14_carry_basis_specialist_pillar',
    'build_v18_actor',
    'build_v18_calibrated_gen_config',
    'build_v18_critic',
    'build_v18_universal_stream_layout',
    'compute_causal_dg_seed_weights',
    'compute_v18_physics_panels',
    'deterministic_rollout_v18_actor',
    'discover_v18_sibling_modules',
    'enforce_exact_fp32_v18',
    'probe_v18_grand_invariants',
    'resolve_v18_state_dims',
    'train_cvar_shac_v18_fold_seed',
]

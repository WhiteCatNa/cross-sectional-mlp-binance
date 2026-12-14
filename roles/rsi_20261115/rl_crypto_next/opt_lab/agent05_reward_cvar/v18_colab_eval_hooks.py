"""Colab GPU Evaluation & Variant-Registry Hooks for `Opt-16` (matches `colab_bench_spec.json`).

Provides lightweight, zero-heavy-import 1-call hooks for Colab L4/A100 execution of B1 (4h V18 vs V17.5 vs V15),
B2 (1h Mode B v2 vs v1), and B3 (u60 Variable-N & H=36/54 Cadence/Horizon ablations):
  1. `build_v18_benchmark_variant(name, rebalance_bars=6)`: returns unified variant bundle (config, adapter, val_gate, brake).
  2. `compute_oos_static_bias_diagnostics(w_oos, alive)`: exact OOS static-coin-bias telemetry (`static_r_signed_oos`,
     `static_abs_hhi_ratio_oos`, `max_coin_mean_share`, `max_coin_abs_drift_ratio`) in pure NumPy.
  3. `verify_v18_acceptance_gates(metrics, baseline_metrics, criteria)`: machine-verifiable PASS/FAIL gate audit.

ZERO edits to live-frozen V17 modules; strictly Cloud Rule V4 compliant!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import V17RewardConfig
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    v17_cvar_shac_actor_critic_update,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_val_gating import (
    compute_eb_condrg_v17_fold_weights,
    eval_val_v17_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_modeb_adapter import (
    ModeBV2Config,
    apply_1h_off_rebalance_brake_v2_torch,
    eval_modeb_v2_val_gating,
    modeb_v2_shac_actor_critic_update,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_shac_adapter import (
    v18_cvar_shac_actor_critic_update,
)


@dataclass(frozen=True)
class ColabVariantBundle:
    """Resolved reward/adapter/val-gating/brake bundle for `Opt-16` Colab execution."""

    name: str
    timeframe: str  # '4h' or '1h'
    reward_cfg: V17RewardConfig | V18RewardConfig
    modeb_cfg: ModeBV2Config | None
    update_fn: Callable[..., dict[str, float]]
    val_eval_fn: Callable[..., Any]
    val_weight_fn: Callable[..., Any]
    off_reb_brake_fn: Callable[..., Any] | None
    critic_w_mono: float


SUPPORTED_VARIANTS: tuple[str, ...] = (
    'V17p5_Frozen_4h',
    'V18_4h_SoftTO_StaticBias_Monotone',
    'V18_4h_SoftTO_NoStaticBias_Ablation',
    'V18_4h_HighBE_Monotone',
    'ModeB_v2_V18_Full',
)


def build_v18_benchmark_variant(name: str, *, rebalance_bars: int = 6) -> ColabVariantBundle:
    """Construct an exact, reproducible Colab variant bundle matching `colab_bench_spec.json`."""
    if name == 'V17p5_Frozen_4h':
        return ColabVariantBundle(
            name=name,
            timeframe='4h',
            reward_cfg=V17RewardConfig.for_4h(),
            modeb_cfg=None,
            update_fn=v17_cvar_shac_actor_critic_update,
            val_eval_fn=eval_val_v17_metrics_batch,
            val_weight_fn=compute_eb_condrg_v17_fold_weights,
            off_reb_brake_fn=None,
            critic_w_mono=0.0,
        )
    if name == 'V18_4h_SoftTO_StaticBias_Monotone':
        return ColabVariantBundle(
            name=name,
            timeframe='4h',
            reward_cfg=V18RewardConfig.for_4h_soft_to_v18(
                rebalance_bars=int(rebalance_bars),
                w_static_signed_bias=0.28,
                w_static_abs_bias=0.12,
                fund_pos_cap_z=0.25,
            ),
            modeb_cfg=None,
            update_fn=v18_cvar_shac_actor_critic_update,
            val_eval_fn=eval_val_v17_metrics_batch,
            val_weight_fn=compute_eb_condrg_v17_fold_weights,
            off_reb_brake_fn=None,
            critic_w_mono=2.5,
        )
    if name == 'V18_4h_SoftTO_NoStaticBias_Ablation':
        return ColabVariantBundle(
            name=name,
            timeframe='4h',
            reward_cfg=V18RewardConfig.for_4h_soft_to_v18(
                rebalance_bars=int(rebalance_bars),
                w_static_signed_bias=0.0,
                w_static_abs_bias=0.0,
                fund_pos_cap_z=0.25,
            ),
            modeb_cfg=None,
            update_fn=v18_cvar_shac_actor_critic_update,
            val_eval_fn=eval_val_v17_metrics_batch,
            val_weight_fn=compute_eb_condrg_v17_fold_weights,
            off_reb_brake_fn=None,
            critic_w_mono=2.5,
        )
    if name == 'V18_4h_HighBE_Monotone':
        return ColabVariantBundle(
            name=name,
            timeframe='4h',
            reward_cfg=V18RewardConfig.for_4h_high_be_v18(
                rebalance_bars=int(rebalance_bars),
                fund_pos_cap_z=0.25,
            ),
            modeb_cfg=None,
            update_fn=v18_cvar_shac_actor_critic_update,
            val_eval_fn=eval_val_v17_metrics_batch,
            val_weight_fn=compute_eb_condrg_v17_fold_weights,
            off_reb_brake_fn=None,
            critic_w_mono=2.5,
        )
    if name == 'ModeB_v2_V18_Full':
        mb_cfg = ModeBV2Config.default_1h(rebalance_bars=int(rebalance_bars), fund_pos_cap_z=0.25)
        return ColabVariantBundle(
            name=name,
            timeframe='1h',
            reward_cfg=mb_cfg.v18_cfg,
            modeb_cfg=mb_cfg,
            update_fn=modeb_v2_shac_actor_critic_update,
            val_eval_fn=eval_modeb_v2_val_gating,
            val_weight_fn=compute_eb_condrg_v17_fold_weights,
            off_reb_brake_fn=apply_1h_off_rebalance_brake_v2_torch,
            critic_w_mono=float(mb_cfg.critic_w_mono),
        )
    raise ValueError(f'Unknown Colab variant {name!r}; expected one of {SUPPORTED_VARIANTS}')


def compute_oos_static_bias_diagnostics(
    w_oos: np.ndarray,
    alive: np.ndarray | None = None,
    *,
    gross_floor: float = 1e-6,
) -> dict[str, float]:
    """Compute sign-even OOS static-coin-bias diagnostics on `[L, N]` portfolio weight trajectory.

    Metrics:
      - `static_r_signed_oos` in `[0, 1]`: `||mean_t(u_t)||_2^2 / mean_t(||u_t||_2^2)` where `u_t = w_t / gross_t`.
        Near 0 = genuine dynamic timing alpha; near 1 = persistent static directional coin bias!
      - `static_abs_hhi_ratio_oos` in `[1, N]`: `N_alive * sum_i (mean_t |u_{t,i}|)^2`.
        Near 1 = uniform cross-sectional utilization; >2 = chronic concentration in a few coins!
      - `max_coin_abs_share`: largest time-averaged gross share of any single coin.
      - `max_coin_signed_drift`: largest `|mean_t u_{t,i}| / mean_t |u_{t,i}|` directional tilt in `[0, 1]`.
    """
    w = np.asarray(w_oos, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f'Expected 2D [L, N] w_oos, got shape {w.shape}')
    L, N = w.shape
    al = np.ones((L, N), dtype=np.float64) if alive is None else (np.asarray(alive) > 0.5).astype(np.float64)
    w_al = w * al
    w_abs = np.abs(w_al)
    gross = np.sum(w_abs, axis=1, keepdims=True)
    active_t = gross[:, 0] > float(gross_floor)
    if not np.any(active_t):
        return {
            'static_r_signed_oos': 0.0,
            'static_abs_hhi_ratio_oos': 1.0,
            'max_coin_abs_share': 0.0,
            'max_coin_signed_drift': 0.0,
        }

    u = w_al[active_t] / gross[active_t]  # [L_act, N]
    s = w_abs[active_t] / gross[active_t]  # [L_act, N]
    al_act = al[active_t]
    al_cnt = np.sum(al_act, axis=0)
    ever_alive = al_cnt > 0.5
    n_ever = float(np.sum(ever_alive))

    u_mean = np.where(ever_alive, np.sum(u, axis=0) / np.maximum(al_cnt, 1.0), 0.0)
    s_mean = np.where(ever_alive, np.sum(s, axis=0) / np.maximum(al_cnt, 1.0), 0.0)
    s_norm = s_mean / max(float(np.sum(s_mean)), 1e-12)

    u_energy = float(np.mean(np.sum(u * u, axis=1)))
    r_signed = float(np.sum(u_mean * u_mean) / max(u_energy, 1e-12))
    abs_hhi_ratio = float(n_ever * np.sum(s_norm * s_norm))
    max_share = float(np.max(s_norm)) if n_ever > 0 else 0.0
    coin_tilt = np.where(s_mean > 1e-6, np.abs(u_mean) / np.maximum(s_mean, 1e-6), 0.0)
    max_drift = float(np.max(coin_tilt)) if n_ever > 0 else 0.0

    return {
        'static_r_signed_oos': round(min(max(r_signed, 0.0), 1.0), 4),
        'static_abs_hhi_ratio_oos': round(max(abs_hhi_ratio, 1.0), 4),
        'max_coin_abs_share': round(max_share, 4),
        'max_coin_signed_drift': round(min(max(max_drift, 0.0), 1.0), 4),
    }


def verify_v18_acceptance_gates(
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    criteria: dict[str, Any],
) -> dict[str, Any]:
    """Automated machine-checked acceptance gate verifier for `Opt-16` Colab runs."""
    checks: dict[str, bool] = {}
    if criteria.get('post_train_exact_fp32_zero'):
        checks['post_train_exact_fp32_zero'] = bool(metrics.get('post_train_exact_fp32_zero', False))
    if 'pos_folds_1x_min' in criteria:
        checks['pos_folds_1x_min'] = int(metrics.get('pos_folds_1x', 0)) >= int(criteria['pos_folds_1x_min'])
    if 'pos_folds_2x_min' in criteria:
        checks['pos_folds_2x_min'] = int(metrics.get('pos_folds_2x', 0)) >= int(criteria['pos_folds_2x_min'])
    if 'be_cost_mult_min' in criteria:
        checks['be_cost_mult_min'] = float(metrics.get('be_cost_mult', 0.0)) >= float(criteria['be_cost_mult_min'])
    if criteria.get('vm_mdd_strictly_better_than_v15'):
        # MDD is negative (e.g. -4.16% > -4.21% is strictly better!)
        checks['vm_mdd_strictly_better_than_v15'] = float(metrics['vm_mdd_pct']) > float(baseline_metrics['vm_mdd_pct'])
    if criteria.get('ex_kurt_strictly_lower_than_v15'):
        checks['ex_kurt_strictly_lower_than_v15'] = float(metrics['excess_kurt_1x']) < float(baseline_metrics['excess_kurt_1x'])
    if 'critic_q_cross_rate_max' in criteria:
        checks['critic_q_cross_rate_max'] = float(metrics.get('critic_q_cross_rate', 1.0)) <= float(criteria['critic_q_cross_rate_max'])
    if 'off_reb_brake_fire_pct_max' in criteria:
        checks['off_reb_brake_fire_pct_max'] = float(metrics.get('off_reb_brake_fire_pct', 100.0)) <= float(criteria['off_reb_brake_fire_pct_max'])
    if 'single_seed_ann_to_x_max' in criteria:
        checks['single_seed_ann_to_x_max'] = float(metrics.get('ann_to_x', 999.0)) <= float(criteria['single_seed_ann_to_x_max'])
    if criteria.get('sr_2x_strictly_positive'):
        checks['sr_2x_strictly_positive'] = float(metrics.get('sr_2x', -99.0)) > 0.0

    return {
        'all_passed': all(checks.values()) if checks else False,
        'n_passed': sum(1 for v in checks.values() if v),
        'n_total': len(checks),
        'checks': checks,
    }


__all__ = [
    'ColabVariantBundle',
    'SUPPORTED_VARIANTS',
    'build_v18_benchmark_variant',
    'compute_oos_static_bias_diagnostics',
    'verify_v18_acceptance_gates',
]

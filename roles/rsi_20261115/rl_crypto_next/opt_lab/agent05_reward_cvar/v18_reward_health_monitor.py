"""Zero-Overhead Live Colab Reward-Health Monitor & Anomaly Tripwires for V18 (4h) & Mode B v2 (1h).

Designed for `Opt-16` & Coordinator Colab GPU training loops to detect all 7 empirically audited RL reward-hacking
and stability pathologies in real time (zero extra forward/backward passes, pure scalar telemetry):
  1. `EXPOSURE_COLLAPSE_HACK`  : `vol_util_mean < 0.45` (catches `conv_gate` starvation!)
  2. `TURNOVER_EXPLOSION`      : `ann_to_est_mean > to_ceiling` (4h: 85x, 1h: 110x — catches 143x churn!)
  3. `TURNOVER_FREEZE`         : `ann_to_est_mean < to_floor` (<6x — catches over-tight budget freeze!)
  4. `STATIC_COIN_BIAS_DRIFT`  : `static_r_signed > 0.65` or `static_abs_hhi_ratio > 2.2`
  5. `CRITIC_QUANTILE_CROSSING`: `critic_q_cross_rate > 0.12` (after warmup)
  6. `NON_FINITE_OR_GRAD_ANOM` : NaN/Inf loss/grad, pre-clip grad > 500 (explosion) or < 1e-6 (dead actor)
  7. `BRAKE_OVERFIRE_1H`       : 1h `off_reb_brake_fire_pct > 18.0%` (catches misconfigured 4h thresholds!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HealthTripwireThresholds:
    """Calibrated tripwire thresholds for 4h V18 and 1h Mode B v2."""

    timeframe: str = '4h'
    warmup_iters: int = 3
    vol_util_min: float = 0.45
    ann_to_max: float = 85.0
    ann_to_min: float = 6.0
    static_r_signed_max: float = 0.65
    static_abs_hhi_max: float = 2.20
    critic_q_cross_max: float = 0.12
    preclip_grad_max: float = 500.0
    preclip_grad_min: float = 1e-6
    brake_fire_pct_max: float = 18.0

    @classmethod
    def for_4h(cls, **overrides) -> 'HealthTripwireThresholds':
        base = dict(timeframe='4h', ann_to_max=85.0, ann_to_min=6.0, vol_util_min=0.45)
        base.update(overrides)
        return cls(**base)

    @classmethod
    def for_1h(cls, **overrides) -> 'HealthTripwireThresholds':
        base = dict(timeframe='1h', ann_to_max=110.0, ann_to_min=10.0, vol_util_min=0.42, brake_fire_pct_max=18.0)
        base.update(overrides)
        return cls(**base)


@dataclass
class RewardHealthMonitor:
    """Lightweight per-iteration reward-health telemetry recorder and tripwire evaluator."""

    thresholds: HealthTripwireThresholds = field(default_factory=HealthTripwireThresholds.for_4h)
    history: list[dict[str, Any]] = field(default_factory=list)
    alert_counts: dict[str, int] = field(default_factory=dict)

    def record_step(self, step_idx: int, stats: dict[str, float]) -> list[str]:
        """Record one SHAC update stats dict and return any tripwire codes triggered on this iteration."""
        th = self.thresholds
        alerts: list[str] = []

        a_loss = float(stats.get('actor_loss', 0.0))
        c_loss = float(stats.get('critic_loss', 0.0))
        max_gn = float(stats.get('max_actor_preclip_grad', 1.0))
        if not (math.isfinite(a_loss) and math.isfinite(c_loss) and math.isfinite(max_gn)):
            alerts.append('NON_FINITE_LOSS_OR_GRAD')
        else:
            if max_gn > float(th.preclip_grad_max):
                alerts.append('GRAD_EXPLOSION')
            elif 'max_actor_preclip_grad' in stats and max_gn < float(th.preclip_grad_min):
                alerts.append('VANISHING_DEAD_ACTOR_GRAD')

        # Post-warmup structural reward-hack tripwires
        if int(step_idx) >= int(th.warmup_iters):
            if 'vol_util_mean' in stats and float(stats['vol_util_mean']) < float(th.vol_util_min):
                alerts.append('EXPOSURE_COLLAPSE_HACK')
            if 'ann_to_est_mean' in stats:
                to_v = float(stats['ann_to_est_mean'])
                if to_v > float(th.ann_to_max):
                    alerts.append('TURNOVER_EXPLOSION')
                elif to_v < float(th.ann_to_min):
                    alerts.append('TURNOVER_FREEZE')
            r_sig = float(stats.get('static_r_signed', 0.0))
            abs_hhi = float(stats.get('static_abs_hhi_ratio', 1.0))
            if r_sig > float(th.static_r_signed_max) or abs_hhi > float(th.static_abs_hhi_max):
                alerts.append('STATIC_COIN_BIAS_DRIFT')
            if 'critic_q_cross_rate' in stats and float(stats['critic_q_cross_rate']) > float(th.critic_q_cross_max):
                alerts.append('CRITIC_QUANTILE_CROSSING')
            if 'off_reb_brake_fire_pct' in stats and float(stats['off_reb_brake_fire_pct']) > float(th.brake_fire_pct_max):
                alerts.append('BRAKE_OVERFIRE_1H')

        for code in alerts:
            self.alert_counts[code] = self.alert_counts.get(code, 0) + 1
        self.history.append({'step': int(step_idx), 'alerts': alerts, **{k: round(float(v), 5) for k, v in stats.items()}})
        return alerts

    def summarize(self) -> dict[str, Any]:
        """Return compact JSON-serializable health summary (`HEALTHY`, `WARN`, or `CRITICAL`)."""
        n_steps = len(self.history)
        crit_codes = {'NON_FINITE_LOSS_OR_GRAD', 'GRAD_EXPLOSION', 'VANISHING_DEAD_ACTOR_GRAD', 'EXPOSURE_COLLAPSE_HACK'}
        has_crit = any(self.alert_counts.get(c, 0) > 0 for c in crit_codes)
        has_warn = any(v > 0 for v in self.alert_counts.values())
        status = 'CRITICAL' if has_crit else ('WARN' if has_warn else 'HEALTHY')

        def _tail_mean(key: str) -> float | None:
            vals = [h[key] for h in self.history[-5:] if key in h and math.isfinite(h[key])]
            return round(sum(vals) / len(vals), 4) if vals else None

        return {
            'timeframe': self.thresholds.timeframe,
            'status': status,
            'n_steps_recorded': n_steps,
            'alert_counts': dict(self.alert_counts),
            'tail5_means': {
                k: _tail_mean(k)
                for k in (
                    'actor_loss', 'critic_loss', 'critic_q_cross_rate', 'ann_to_est_mean',
                    'vol_util_mean', 'final_eq_dd_mean', 'static_r_signed', 'static_abs_hhi_ratio',
                )
                if _tail_mean(k) is not None
            },
        }


__all__ = ['HealthTripwireThresholds', 'RewardHealthMonitor']

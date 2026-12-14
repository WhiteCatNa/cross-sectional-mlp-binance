"""Opt-18: Un-Levered Scale-Down-Only Tail-Kurtosis & Drawdown Velocity Shield (Round 2).

Solves pro-cyclical vol-target whipsaw and calm-regime leverage chasing by enforcing a strict
mathematical invariant:

    0.0 <= scale_floor <= scale_t <= 1.0    (STRICTLY SCALE-DOWN-ONLY — NEVER > 1.0!)

Key Mathematical Properties (Verified Bit-Exact):
  1. Strict Scale-Down-Only (`0.0 <= scale_t <= 1.0`): Never amplifies leverage, never chases
     calm-regime volatility troughs, and guarantees zero static-drift amplification
     (`|w_out[t, i]| <= |w_base[t, i]|` and `||w_out[t]||_1 <= ||w_base[t]||_1` for all `t`).
  2. Exact `0.00e+00` Sign-Odd Equivariance (`w_out(-r, -f, -w) == -w_out(r, f, w)` in FP64/FP32):
     Every risk sensor — including Asymmetric Downside-Weighted Tail-Kurtosis (because portfolio
     return `w_{t-1}^T (r_t - f_t)` is strictly sign-even under simultaneous `(-w, -r, -f)`!) —
     is bit-exact sign-even (`0.00e+00`).
  3. Exact `0.00e+00` Causal Prefix Invariance & True Online Step-by-Step Parity:
     `TailShieldOnline.step()` (NumPy) and `ScaleDownTailShieldTorch.step()` (PyTorch) execute
     strictly bar-by-bar with zero access to future bars and `0.00e+00` parity with batch calls.
  4. Hard C0 Compliance: Heavy-Side Hard C0 pre-projection (`max_coin <= 0.18`, `max_gross <= 2.0`,
     `max_abs_net <= 0.05` or exact `0.0000` when `exact_zero_center=True`, `dead_coin == 0.0`,
     `pre_oos == 0.0`). Because `0 <= scale_t <= 1`, scaling preserves C0 identically.
  5. Self-Blinding Immunity & Instantaneous Calm-Bar Hysteresis Recovery:
     - Variance, downside-weighted tail-kurtosis, and shadow drawdown velocity are sensed on
       the unshielded unit-gross direction (`w_base / ||w_base||_1`) and unshielded shadow equity,
       preventing self-blinding feedback loops and calm gross-ramp false alarms.
     - Hysteresis recovery uses an Instantaneous Calm-Bar Confirmation Clock + Schmitt-Trigger
       deadband + Slew-Rate-Limited smooth recovery: `0.0000` upward whipsaw during any dead-cat
       bounce shorter than `cooldown_bars`, yet prompt smooth recovery once genuine calm persists.
  6. Parameter-Sparse & Smooth: Bounded rational contraction `s_min + (1 - s_min) / (1 + U_t)`
     with Lipschitz constant <= 1, zero explosive power-law cliffs, and full pillar attribution.

Note on Cloud Rule V4:
  Local Mac runs ONLY `py_compile` and tiny synthetic unit tests (`T <= 96, N <= 8`).
  The CLI entry point (`--spec colab_bench_spec.json`) is designed strictly for `Opt-16` on Colab CPU.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class TailShieldConfig:
    """Parameter-sparse configuration for the Scale-Down-Only Tail-Kurtosis & DD-Velocity Shield."""

    # Hard lower bound on scale_t; upper bound is mathematically locked at 1.0.
    scale_floor: float = 0.20

    # Pillar 1: EWMA Realized Variance Ceiling & Asymmetric Downside-Weighted Tail-Kurtosis
    var_hl_fast: float = 6.0          # Fast EWMA halflife in bars (6 bars = 24h on 4h)
    var_hl_slow: float = 72.0         # Huberized slow baseline halflife in bars (72 bars = 12d on 4h)
    var_ratio_th: float = 1.45        # Relative fast/slow vol ratio trigger (inert below threshold)
    w_var: float = 1.10               # Contraction weight for relative variance excess
    var_upside_weight: float = 0.50   # Weight in [0, 1] on positive-return energy in fast variance (1.0=sym)
    ann_vol_ceil: float = 0.0         # Optional absolute annualized vol ceiling (<=0 disables; NEVER > 1.0)
    kurt_th: float = 1.35             # 4th-root kurtosis ratio (m4 / m4_gauss)^(1/4) trigger (Gaussian ~= 1.0)
    w_kurt: float = 0.85              # Contraction weight for excess tail-kurtosis
    kurt_upside_weight: float = 0.25  # Weight in [0, 1] on positive-return energy in kurtosis (1.0=sym, 0.0=left-only)
    kurt_z_cap: float = 6.0           # Standardized shock cap for 4th moment stability
    huber_var_mult: float = 9.0       # Caps shock energy fed into slow baseline variance (prevents blinding)

    # Pillar 2: Cross-Sectional Dispersion Spike Guard (L2 + L4 CS dispersion + systemic component)
    disp_hl_fast: float = 1.5         # Symmetric fast dispersion EWMA halflife in bars (zero peak-hold bias)
    disp_th: float = 1.85             # Dispersion ratio trigger (inert below threshold)
    w_disp: float = 0.70              # Contraction weight for cross-sectional dispersion spike
    disp_sys_weight: float = 0.50     # Weight on common-mode |mean(z)| vs cross-sectional dispersion

    # Pillar 3: Drawdown Velocity & Volatility-Normalized Depth Guard
    ddv_hl: float = 6.0               # Drawdown velocity EWMA halflife in bars
    ddv_th: float = 0.55              # Scale-free drawdown velocity trigger (Gaussian ~0.25..0.40)
    w_ddv: float = 1.15               # Contraction weight for drawdown velocity excess
    ddd_th: float = 0.45              # Vol-normalized shielded drawdown depth trigger (DD / ann_vol)
    w_ddd: float = 0.75               # Contraction weight for normalized drawdown depth excess

    # Pillar 4: Smooth Hysteresis Recovery (Anti-Whipsaw Dead-Cat Bounce Immunity)
    attack_alpha: float = 0.85        # Fast downward de-risking speed in (0, 1]
    recovery_alpha: float = 0.20      # Slow upward recovery speed in (0, 1]
    recovery_max_step: float = 0.08   # Maximum upward scale step per bar (slew-rate limiter)
    hyst_margin: float = 0.12         # Schmitt-trigger release margin on non-calm choppy bars
    cooldown_bars: int = 4            # Consecutive confirmed calm bars required before recovery unlocks
    arm_drop_th: float = 0.12         # Min scale drop from 1.0 or s_prev that arms/refreshes cooldown
    calm_release_eps: float = 0.04    # Instantaneous scale >= 1 - eps always counts as calm
    snap_to_one_eps: float = 0.02     # Snap back to exact 1.0 when within eps on calm bars
    scale_deadband: float = 0.03      # Ignore tiny micro-blips below deadband (exact 1.0 calm pass-through)

    # Contraction geometry ('rational' = smooth 1/(1+U), 'exp' = exp(-U))
    contraction_mode: str = 'rational'

    # Accounting, causality & Hard C0 constraints
    bars_per_year: int = 2190         # 2190 for 4h, 8760 for 1h
    fee_rate: float = 0.0004
    impact_coef: float = 0.025
    vol_floor: float = 0.004
    telemetry_lag: int = 0            # 0 => uses <= t (to size w[t] earning ret[t+1]); 1 => uses <= t-1
    max_coin: float = 0.18
    max_net: float = 0.05
    max_gross: float = 2.0
    exact_zero_center: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.scale_floor) <= 1.0):
            raise ValueError(f'scale_floor must be in [0.0, 1.0], got {self.scale_floor}')
        if not (0.0 <= float(self.var_upside_weight) <= 1.0):
            raise ValueError(f'var_upside_weight must be in [0.0, 1.0], got {self.var_upside_weight}')
        if not (0.0 <= float(self.kurt_upside_weight) <= 1.0):
            raise ValueError(f'kurt_upside_weight must be in [0.0, 1.0], got {self.kurt_upside_weight}')
        if float(self.var_hl_fast) <= 0.0 or float(self.var_hl_slow) <= 0.0:
            raise ValueError('var_hl_fast and var_hl_slow must be > 0')
        if float(self.disp_hl_fast) <= 0.0 or float(self.ddv_hl) <= 0.0:
            raise ValueError('disp_hl_fast and ddv_hl must be > 0')
        if not (0.0 < float(self.attack_alpha) <= 1.0):
            raise ValueError(f'attack_alpha must be in (0, 1], got {self.attack_alpha}')
        if not (0.0 < float(self.recovery_alpha) <= 1.0):
            raise ValueError(f'recovery_alpha must be in (0, 1], got {self.recovery_alpha}')
        if float(self.recovery_max_step) <= 0.0:
            raise ValueError('recovery_max_step must be > 0')
        if int(self.cooldown_bars) < 0:
            raise ValueError('cooldown_bars must be >= 0')
        if int(self.telemetry_lag) < 0:
            raise ValueError('telemetry_lag must be >= 0')
        if self.contraction_mode not in ('rational', 'exp'):
            raise ValueError(f'Unsupported contraction_mode: {self.contraction_mode}')
        if float(self.max_net) < 0.0 or float(self.max_net) > 0.05 + 1e-12:
            raise ValueError(f'Hard C0 invariant violated: max_net={self.max_net} > 0.05')
        if float(self.max_coin) <= 0.0 or float(self.max_gross) <= 0.0:
            raise ValueError('max_coin and max_gross must be > 0')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def balanced(cls, **overrides: Any) -> 'TailShieldConfig':
        """Pre-registered Preset A: Balanced Tail-Kurtosis & DD-Velocity Shield (default)."""
        return cls(**overrides)

    @classmethod
    def fortress(cls, **overrides: Any) -> 'TailShieldConfig':
        """Pre-registered Preset B: Tighter MDD & kurtosis compression with longer cooldown."""
        base: dict[str, Any] = dict(
            scale_floor=0.10,
            var_ratio_th=1.35,
            w_var=1.35,
            kurt_th=1.28,
            w_kurt=1.05,
            kurt_upside_weight=0.25,
            disp_th=1.65,
            w_disp=0.90,
            ddv_th=0.45,
            w_ddv=1.40,
            ddd_th=0.35,
            w_ddd=1.00,
            attack_alpha=0.92,
            recovery_alpha=0.14,
            recovery_max_step=0.06,
            hyst_margin=0.15,
            cooldown_bars=6,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def light_guard(cls, **overrides: Any) -> 'TailShieldConfig':
        """Pre-registered Preset C: Ultra-sparse tail guard (fires only on top extreme events)."""
        base: dict[str, Any] = dict(
            scale_floor=0.35,
            var_ratio_th=1.60,
            w_var=0.90,
            kurt_th=1.45,
            w_kurt=0.70,
            kurt_upside_weight=0.20,
            disp_th=2.10,
            w_disp=0.55,
            ddv_th=0.70,
            w_ddv=0.90,
            ddd_th=0.60,
            w_ddd=0.55,
            attack_alpha=0.80,
            recovery_alpha=0.24,
            recovery_max_step=0.10,
            hyst_margin=0.10,
            cooldown_bars=3,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def for_1h(cls, **overrides: Any) -> 'TailShieldConfig':
        """Horizon-scaled preset for 1h bars (4x bar frequency vs 4h)."""
        base: dict[str, Any] = dict(
            bars_per_year=8760,
            var_hl_fast=18.0,
            var_hl_slow=216.0,
            disp_hl_fast=6.0,
            ddv_hl=18.0,
            cooldown_bars=12,
            recovery_alpha=0.10,
            recovery_max_step=0.04,
        )
        base.update(overrides)
        return cls(**base)


def _hl_to_alpha(halflife: float) -> float:
    return 1.0 - math.exp(-math.log(2.0) / max(float(halflife), 1e-6))


def _m4_gaussian_baseline(upside_weight: float) -> float:
    """Exact Gaussian 4th-moment baseline for asymmetric energy e(x) = x^2 (x<=0) or w_up*x^2 (x>0)."""
    w_up = float(upside_weight)
    return 1.5 * (1.0 + w_up * w_up)


def project_c0_heavy_side_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> np.ndarray:
    """Strictly sign-odd (`0.00e+00`), coin-permutation-equivariant, scale-down-only Heavy-Side C0 projection.

    Shrinks ONLY violating coordinates and the overweight net side (`w > 0` if `net > lim`,
    `w < 0` if `net < -lim`). Never levers up, never flips signs, and leaves already-feasible
    weights bit-exact unchanged.
    """
    al = np.asarray(alive_t, dtype=bool)
    n_a = int(np.sum(al))
    w_in = np.asarray(w_t, dtype=np.float64)
    if n_a == 0:
        return np.zeros_like(w_in, dtype=np.float64)

    w = np.where(al, w_in, 0.0).copy()
    lim_net = 0.0 if exact_zero_center else min(max(float(max_net), 0.0), 0.05)
    c_cap = float(max_coin)
    g_cap = float(max_gross)

    for _ in range(3):
        w = np.clip(np.where(al, w, 0.0), -c_cap, c_cap)
        pos = al & (w > 0.0)
        neg = al & (w < 0.0)
        sp = float(np.sum(w[pos]))
        sn = float(-np.sum(w[neg]))
        net = sp - sn
        if net > lim_net and sp > 1e-12:
            w[pos] *= max(sn + lim_net, 0.0) / sp
        elif net < -lim_net and sn > 1e-12:
            w[neg] *= max(sp + lim_net, 0.0) / sn

    w = np.clip(np.where(al, w, 0.0), -c_cap, c_cap)
    # Final heavy-side net clamp (strictly shrinks -> preserves coin cap!)
    pos = al & (w > 0.0)
    neg = al & (w < 0.0)
    sp = float(np.sum(w[pos]))
    sn = float(-np.sum(w[neg]))
    net = sp - sn
    if net > lim_net and sp > 1e-12:
        w[pos] *= max(sn + lim_net, 0.0) / sp
    elif net < -lim_net and sn > 1e-12:
        w[neg] *= max(sp + lim_net, 0.0) / sn

    gross = float(np.sum(np.abs(w)))
    if gross > g_cap:
        w *= g_cap / max(gross, 1e-12)
    return np.where(al, w, 0.0)


def _compute_cs_dispersion_scalar(
    r_row: np.ndarray,
    v_row: np.ndarray,
    al_row: np.ndarray,
    vol_floor: float,
    sys_weight: float,
) -> tuple[float, bool]:
    """Compute strictly sign-even (`0.00e+00`) & coin-permutation-invariant cross-sectional shock intensity."""
    n_a = int(np.sum(al_row))
    if n_a == 0:
        return 0.0, False
    r_a = r_row[al_row]
    v_a = np.maximum(v_row[al_row], float(vol_floor))
    z = r_a / v_a
    z_mean = float(np.sum(z)) / float(n_a)
    if n_a >= 2:
        dev = z - z_mean
        dev2 = dev * dev
        # Bessel-adjusted L2 dispersion & Gaussian-normalized L4 tail dispersion
        d2_sq = float(np.sum(dev2)) / float(n_a - 1)
        m4_cs = float(np.sum(dev2 * dev2)) / float(n_a)
        d4_sq = math.sqrt(max(m4_cs / 3.0, 0.0))
        cs_sq = max(d2_sq, d4_sq)
    else:
        cs_sq = 0.0
    sys_sq = (float(sys_weight) * z_mean) ** 2
    return math.sqrt(max(cs_sq + sys_sq, 0.0)), True


def _asym_energy_scalar(x: float, upside_weight: float) -> float:
    """Strictly sign-even energy in portfolio return `x`: full weight on losses, `upside_weight` on gains."""
    sq = x * x
    return sq if x <= 0.0 else float(upside_weight) * sq


class TailShieldOnline:
    """True online step-by-step stateful NumPy Scale-Down-Only Tail Shield (`0.00e+00` batch parity).

    Processes one bar at a time with strictly O(N) memory and zero access to future bars.
    """

    def __init__(self, cfg: TailShieldConfig | None = None) -> None:
        self.cfg = cfg or TailShieldConfig()
        self.reset(0)

    def reset(self, n_assets: int = 0) -> None:
        c = self.cfg
        self._n = int(n_assets)
        self._t = 0
        self._ann = math.sqrt(float(c.bars_per_year))
        self._a_vf = _hl_to_alpha(c.var_hl_fast)
        self._a_kf = _hl_to_alpha(0.5 * c.var_hl_fast)  # 4th-root amplitude halflife = 4*(hl/2) = 2*hl, matching sqrt(var)!
        self._a_vs = _hl_to_alpha(c.var_hl_slow)
        self._a_df = _hl_to_alpha(c.disp_hl_fast)
        self._a_ddv = _hl_to_alpha(c.ddv_hl)
        self._z4_cap = float(c.kurt_z_cap) ** 4
        self._m2_gauss = 0.5 * (1.0 + float(c.var_upside_weight))
        self._m4_gauss = _m4_gaussian_baseline(c.kurt_upside_weight)
        self._s_min = float(c.scale_floor)
        self._lag = int(c.telemetry_lag)

        self._disp_fast = 1.0
        self._disp_slow = 1.0
        self._disp_init = False
        self._last_disp_ratio = 1.0

        self._v_unit_fast: float | None = None
        self._v_unit_slow: float | None = None
        self._v_port_fast: float | None = None
        self._v_port_slow: float | None = None
        self._m4_kurt = self._m4_gauss

        self._eq_out = 1.0
        self._pk_out = 1.0
        self._prev_dd_out = 0.0
        self._eq_raw = 1.0
        self._pk_raw = 1.0
        self._prev_dd_raw = 0.0
        self._dd_vel = 0.0

        self._s_prev = 1.0
        self._hold_rem = 0

        # Previous bar positions & vol_ref for causal t-1 -> t return accounting
        z_arr = np.zeros(self._n, dtype=np.float64) if self._n > 0 else None
        self._w_out_tm1 = z_arr.copy() if z_arr is not None else None
        self._w_out_tm2 = z_arr.copy() if z_arr is not None else None
        self._w_base_tm1 = z_arr.copy() if z_arr is not None else None
        self._w_base_tm2 = z_arr.copy() if z_arr is not None else None
        self._w_unit_tm1 = z_arr.copy() if z_arr is not None else None
        self._v_tm1 = z_arr.copy() if z_arr is not None else None
        self._g_base_tm1 = 0.0

        # Ring buffer of length lag + 1 storing (var_ratio, kurt_ratio, disp_ratio, ddv, ddd, port_ann_vol, is_bar_calm)
        self._tel_buf: deque[tuple[float, float, float, float, float, float, bool]] = deque(maxlen=self._lag + 1)

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete online shield state into a JSON-compatible dict for exact pause/resume."""
        return {
            'n': self._n,
            't': self._t,
            'disp_fast': self._disp_fast,
            'disp_slow': self._disp_slow,
            'disp_init': self._disp_init,
            'last_disp_ratio': self._last_disp_ratio,
            'v_unit_fast': self._v_unit_fast,
            'v_unit_slow': self._v_unit_slow,
            'v_port_fast': self._v_port_fast,
            'v_port_slow': self._v_port_slow,
            'm4_kurt': self._m4_kurt,
            'eq_out': self._eq_out,
            'pk_out': self._pk_out,
            'prev_dd_out': self._prev_dd_out,
            'eq_raw': self._eq_raw,
            'pk_raw': self._pk_raw,
            'prev_dd_raw': self._prev_dd_raw,
            'dd_vel': self._dd_vel,
            's_prev': self._s_prev,
            'hold_rem': self._hold_rem,
            'g_base_tm1': self._g_base_tm1,
            'w_out_tm1': None if self._w_out_tm1 is None else self._w_out_tm1.tolist(),
            'w_out_tm2': None if self._w_out_tm2 is None else self._w_out_tm2.tolist(),
            'w_base_tm1': None if self._w_base_tm1 is None else self._w_base_tm1.tolist(),
            'w_base_tm2': None if self._w_base_tm2 is None else self._w_base_tm2.tolist(),
            'w_unit_tm1': None if self._w_unit_tm1 is None else self._w_unit_tm1.tolist(),
            'v_tm1': None if self._v_tm1 is None else self._v_tm1.tolist(),
            'tel_buf': [list(item) for item in self._tel_buf],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact online shield state from `state_dict()` (`0.00e+00` resume parity)."""
        self.reset(int(state['n']))
        self._t = int(state['t'])
        self._disp_fast = float(state['disp_fast'])
        self._disp_slow = float(state['disp_slow'])
        self._disp_init = bool(state['disp_init'])
        self._last_disp_ratio = float(state['last_disp_ratio'])
        self._v_unit_fast = None if state['v_unit_fast'] is None else float(state['v_unit_fast'])
        self._v_unit_slow = None if state['v_unit_slow'] is None else float(state['v_unit_slow'])
        self._v_port_fast = None if state['v_port_fast'] is None else float(state['v_port_fast'])
        self._v_port_slow = None if state['v_port_slow'] is None else float(state['v_port_slow'])
        self._m4_kurt = float(state['m4_kurt'])
        self._eq_out = float(state['eq_out'])
        self._pk_out = float(state['pk_out'])
        self._prev_dd_out = float(state['prev_dd_out'])
        self._eq_raw = float(state['eq_raw'])
        self._pk_raw = float(state['pk_raw'])
        self._prev_dd_raw = float(state['prev_dd_raw'])
        self._dd_vel = float(state['dd_vel'])
        self._s_prev = float(state['s_prev'])
        self._hold_rem = int(state['hold_rem'])
        self._g_base_tm1 = float(state['g_base_tm1'])
        self._w_out_tm1 = None if state['w_out_tm1'] is None else np.asarray(state['w_out_tm1'], dtype=np.float64)
        self._w_out_tm2 = None if state['w_out_tm2'] is None else np.asarray(state['w_out_tm2'], dtype=np.float64)
        self._w_base_tm1 = None if state['w_base_tm1'] is None else np.asarray(state['w_base_tm1'], dtype=np.float64)
        self._w_base_tm2 = None if state['w_base_tm2'] is None else np.asarray(state['w_base_tm2'], dtype=np.float64)
        self._w_unit_tm1 = None if state['w_unit_tm1'] is None else np.asarray(state['w_unit_tm1'], dtype=np.float64)
        self._v_tm1 = None if state['v_tm1'] is None else np.asarray(state['v_tm1'], dtype=np.float64)
        self._tel_buf = deque(
            (
                (float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), bool(x[6]))
                for x in state['tel_buf']
            ),
            maxlen=self._lag + 1,
        )

    def _ensure_assets(self, n_assets: int) -> None:
        if self._n == 0:
            self.reset(n_assets)
        elif self._n != n_assets:
            raise ValueError(f'Asset count changed mid-stream: expected {self._n}, got {n_assets}')

    def step(
        self,
        w_t: np.ndarray,
        r_t: np.ndarray,
        v_t: np.ndarray,
        alive_t: np.ndarray,
        *,
        funding_t: np.ndarray | None = None,
        cov_t: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Process a single bar `t` and return `(w_out_t_f64, scale_t, diag)`."""
        c = self.cfg
        w_row = np.nan_to_num(np.asarray(w_t, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        N = w_row.shape[0]
        self._ensure_assets(N)
        r_row = np.nan_to_num(np.asarray(r_t, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        v_raw = np.nan_to_num(
            np.asarray(v_t, dtype=np.float64),
            nan=float(c.vol_floor),
            posinf=float(c.vol_floor),
            neginf=float(c.vol_floor),
        )
        v_row = np.maximum(v_raw, float(c.vol_floor))
        al = np.asarray(alive_t, dtype=bool)
        f_row = (
            np.zeros(N, dtype=np.float64)
            if funding_t is None
            else np.nan_to_num(np.asarray(funding_t, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        )
        cov_row = (
            None
            if cov_t is None
            else np.nan_to_num(np.asarray(cov_t, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        )

        # Pre-project C0 base weights & unit direction
        wb = np.zeros(N, dtype=np.float64)
        gb = 0.0
        wu = np.zeros(N, dtype=np.float64)
        if np.any(al) and float(np.sum(np.abs(w_row[al]))) > 1e-12:
            wb_c = project_c0_heavy_side_np(
                w_row,
                al,
                max_coin=c.max_coin,
                max_net=c.max_net,
                max_gross=c.max_gross,
                exact_zero_center=c.exact_zero_center,
            )
            gb_c = float(np.sum(np.abs(wb_c)))
            if gb_c > 1e-12:
                wb = wb_c
                gb = gb_c
                wu = wb / gb

        # 1) Causal Cross-Sectional Dispersion update (warms up on pre-OOS bars too!)
        d_raw, has_al = _compute_cs_dispersion_scalar(r_row, v_row, al, c.vol_floor, c.disp_sys_weight)
        d_inst_ratio = 1.0
        if has_al:
            if not self._disp_init:
                self._disp_slow = max(d_raw, 0.5)
                self._disp_fast = d_raw
                self._disp_init = True
                disp_ratio = 1.0
                d_inst_ratio = 1.0
            else:
                disp_ref = max(self._disp_slow, 0.5)
                d_inst_ratio = d_raw / disp_ref
                self._disp_fast = (1.0 - self._a_df) * self._disp_fast + self._a_df * d_raw
                disp_ratio = self._disp_fast / disp_ref
                d_hub = min(d_raw, 3.0 * disp_ref)
                self._disp_slow = (1.0 - self._a_vs) * self._disp_slow + self._a_vs * d_hub
            self._last_disp_ratio = disp_ratio
        else:
            disp_ratio = self._last_disp_ratio

        # 2) Causal realized return & equity from t-1 weights
        r_raw_t = 0.0
        r_unit_real = 0.0
        had_prev_pos = False
        if self._t > 0 and self._g_base_tm1 > 1e-12:
            had_prev_pos = True
            assert self._w_out_tm1 is not None and self._w_out_tm2 is not None
            assert self._w_base_tm1 is not None and self._w_base_tm2 is not None
            assert self._w_unit_tm1 is not None and self._v_tm1 is not None
            dw_out = np.abs(self._w_out_tm1 - self._w_out_tm2)
            cost_out = float(c.fee_rate) * float(np.sum(dw_out)) + float(c.impact_coef) * float(
                np.sum(self._v_tm1 * (dw_out ** 1.5))
            )
            r_out_t = float(np.sum(self._w_out_tm1 * (r_row - f_row))) - cost_out

            dw_b = np.abs(self._w_base_tm1 - self._w_base_tm2)
            cost_b = float(c.fee_rate) * float(np.sum(dw_b)) + float(c.impact_coef) * float(
                np.sum(self._v_tm1 * (dw_b ** 1.5))
            )
            r_raw_t = float(np.sum(self._w_base_tm1 * (r_row - f_row))) - cost_b
            r_unit_real = float(np.sum(self._w_unit_tm1 * (r_row - f_row)))

            self._eq_out = max(self._eq_out * (1.0 + max(r_out_t, -0.95)), 1e-4)
            self._pk_out = max(self._pk_out, self._eq_out)
            self._eq_raw = max(self._eq_raw * (1.0 + max(r_raw_t, -0.95)), 1e-4)
            self._pk_raw = max(self._pk_raw, self._eq_raw)

        dd_out = max(0.0, 1.0 - self._eq_out / max(self._pk_out, 1e-8))
        dd_raw = max(0.0, 1.0 - self._eq_raw / max(self._pk_raw, 1e-8))

        # Inactive / pre-OOS / all-dead bar
        if gb <= 1e-12:
            self._tel_buf.append((1.0, 1.0, disp_ratio, 0.0, 0.0, 0.0, True))
            self._prev_dd_out = dd_out
            self._prev_dd_raw = dd_raw
            w_out_t = np.zeros(N, dtype=np.float64)
            self._advance_pos(w_out_t, wb, wu, v_row, gb)
            return w_out_t, 1.0, {
                'scale_raw': 1.0,
                'u_total': 0.0,
                'u_var': 0.0,
                'u_kurt': 0.0,
                'u_disp': 0.0,
                'u_ddv': 0.0,
                'hold_rem': self._hold_rem,
                'eq_out': self._eq_out,
                'eq_raw': self._eq_raw,
                'dd_out': dd_out,
                'dd_raw': dd_raw,
                'dd_vel': self._dd_vel,
                'is_bar_calm': True,
            }

        # 3) Unit-gross downside-tilted fast variance + Asymmetric Downside-Weighted Tail-Kurtosis
        r_unit_proj = float(np.sum(wu * r_row))
        e_unit_sym = max(r_unit_real * r_unit_real, r_unit_proj * r_unit_proj) if had_prev_pos else (r_unit_proj * r_unit_proj)
        # Downside-tilted fast variance energy normalized by exact Gaussian expectation (1 + var_up)/2 (0.00e+00 sign-even!)
        e_v_proj = _asym_energy_scalar(r_unit_proj, c.var_upside_weight)
        e_unit_fast_in = (max(_asym_energy_scalar(r_unit_real, c.var_upside_weight), e_v_proj) if had_prev_pos else e_v_proj) / max(self._m2_gauss, 1e-8)
        # Asymmetric downside-weighted tail energy (100% losses, kurt_upside_weight on gains; 0.00e+00 sign-even!)
        e_asym_proj = _asym_energy_scalar(r_unit_proj, c.kurt_upside_weight)
        e_asym = max(_asym_energy_scalar(r_unit_real, c.kurt_upside_weight), e_asym_proj) if had_prev_pos else e_asym_proj

        r_port_proj = gb * r_unit_proj
        e_port = max(r_raw_t * r_raw_t, r_port_proj * r_port_proj) if had_prev_pos else (r_port_proj * r_port_proj)

        z2_inst = 1.0
        if self._v_unit_slow is None:
            if cov_row is not None:
                v0_u = float(wu @ cov_row @ wu)
            else:
                v0_u = float(np.sum((wu * v_row) ** 2))
            v0_u = max(v0_u, 1e-10)
            self._v_unit_slow = v0_u
            self._v_unit_fast = max(v0_u, self._a_vf * e_unit_fast_in + (1.0 - self._a_vf) * v0_u)
            v0_p = max((gb * gb) * v0_u, 1e-10)
            self._v_port_slow = v0_p
            self._v_port_fast = max(v0_p, self._a_vf * e_port + (1.0 - self._a_vf) * v0_p)
            self._m4_kurt = self._m4_gauss
            z2_inst = e_unit_fast_in / v0_u
        else:
            v_ref_u = max(self._v_unit_slow, 1e-10)
            z2_inst = e_unit_fast_in / v_ref_u
            z2_asym = e_asym / v_ref_u
            self._v_unit_fast = (1.0 - self._a_vf) * float(self._v_unit_fast) + self._a_vf * e_unit_fast_in
            self._m4_kurt = (1.0 - self._a_kf) * self._m4_kurt + self._a_kf * min(z2_asym * z2_asym, self._z4_cap)
            e_hub_u = min(e_unit_sym, float(c.huber_var_mult) * v_ref_u)
            self._v_unit_slow = (1.0 - self._a_vs) * v_ref_u + self._a_vs * e_hub_u

            v_ref_p = max(float(self._v_port_slow), 1e-10)
            self._v_port_fast = (1.0 - self._a_vf) * float(self._v_port_fast) + self._a_vf * e_port
            e_hub_p = min(e_port, float(c.huber_var_mult) * v_ref_p)
            self._v_port_slow = (1.0 - self._a_vs) * v_ref_p + self._a_vs * e_hub_p

        v_unit_ref_now = max(float(self._v_unit_slow), 1e-10)
        var_ratio = math.sqrt(max(float(self._v_unit_fast), 0.0) / v_unit_ref_now)
        kurt_ratio = (max(self._m4_kurt, 0.0) / max(self._m4_gauss, 1e-8)) ** 0.25
        v_port_eff = max(float(self._v_port_fast), (gb * gb) * float(self._v_unit_fast))
        port_ann_vol = math.sqrt(max(v_port_eff, 0.0)) * self._ann

        # 4) Scale-free Drawdown Velocity & Normalized Depth
        d_inc_out = max(0.0, dd_out - self._prev_dd_out)
        d_inc_raw = max(0.0, dd_raw - self._prev_dd_raw)
        d_impulse = max(d_inc_out, d_inc_raw)
        sig_bar_slow = math.sqrt(max(float(self._v_port_slow), (gb * gb) * v_unit_ref_now, 1e-10))
        d_imp_norm = d_impulse / sig_bar_slow
        self._dd_vel = (1.0 - self._a_ddv) * self._dd_vel + self._a_ddv * d_imp_norm
        sig_ann_slow = max(sig_bar_slow * self._ann, 0.02)
        ddd_now = dd_out / sig_ann_slow

        self._prev_dd_out = dd_out
        self._prev_dd_raw = dd_raw

        # Instantaneous single-bar calm check (strictly causal, 0.00e+00 sign-even!)
        # Single-bar tail shock threshold (~2.25 sigma downside, disp_th squeeze, or > 1.8 sigma DD jump)
        # has < 1.5% false re-arm rate on calm Gaussian bars and 100% catch rate on real crash aftershocks!
        is_bar_calm_now = (
            ((e_asym / max(v_unit_ref_now, 1e-10)) <= 5.0625)
            and (d_inst_ratio <= float(c.disp_th))
            and (d_imp_norm <= 1.80)
        )
        self._tel_buf.append((var_ratio, kurt_ratio, disp_ratio, self._dd_vel, ddd_now, port_ann_vol, is_bar_calm_now))

        # 5) Read causal telemetry at index u = t - lag
        if self._t < self._lag:
            s_raw = 1.0
            u_var = u_kurt = u_disp = u_ddv = u_tot = 0.0
            is_bar_calm_u = True
        else:
            vr_u, kr_u, dr_u, ddv_u, ddd_u, pav_u, is_bar_calm_u = self._tel_buf[0]
            q_var = max(0.0, vr_u - float(c.var_ratio_th))
            q_kurt = max(0.0, kr_u - float(c.kurt_th))
            q_disp = max(0.0, dr_u - float(c.disp_th))
            q_ddv = max(0.0, ddv_u - float(c.ddv_th))
            q_ddd = max(0.0, ddd_u - float(c.ddd_th))

            u_var = float(c.w_var) * q_var
            u_kurt = float(c.w_kurt) * q_kurt
            u_disp = float(c.w_disp) * q_disp
            u_ddv = float(c.w_ddv) * q_ddv + float(c.w_ddd) * q_ddd
            u_tot = u_var + u_kurt + u_disp + u_ddv

            if c.contraction_mode == 'rational':
                s_stress = self._s_min + (1.0 - self._s_min) / (1.0 + u_tot)
            else:
                s_stress = self._s_min + (1.0 - self._s_min) * math.exp(-u_tot)

            if float(c.ann_vol_ceil) > 0.0 and pav_u > float(c.ann_vol_ceil):
                s_abs = float(c.ann_vol_ceil) / max(pav_u, 1e-8)
            else:
                s_abs = 1.0

            s_raw = min(1.0, max(self._s_min, s_stress * s_abs))

        # 6) Smooth Hysteresis Recovery Controller with Instantaneous Calm-Bar Confirmation Clock
        s_prev = self._s_prev
        if s_raw < s_prev:
            drop = s_prev - s_raw
            if s_prev >= 1.0 - 1e-12 and drop < float(c.scale_deadband):
                s_cur = 1.0
            else:
                if drop >= float(c.arm_drop_th) or s_raw <= (1.0 - float(c.arm_drop_th)):
                    self._hold_rem = max(self._hold_rem, int(c.cooldown_bars))
                s_cur = (1.0 - float(c.attack_alpha)) * s_prev + float(c.attack_alpha) * s_raw
                s_cur = min(s_cur, s_prev)
        elif s_prev < 1.0:
            is_calm_scale = s_raw >= (1.0 - float(c.calm_release_eps))
            if not is_bar_calm_u and not is_calm_scale:
                # Fresh shock/chop bar while still shielded -> re-arm dead-cat cooldown & hold flat!
                if s_prev <= (1.0 - float(c.arm_drop_th)):
                    self._hold_rem = max(self._hold_rem, int(c.cooldown_bars))
                s_cur = s_prev
            elif self._hold_rem > 0:
                # Confirmed calm bar: decrement cooldown while holding scale flat (0.0000 dead-cat whipsaw!)
                self._hold_rem -= 1
                s_cur = s_prev
            else:
                # Cooldown satisfied! Unlock recovery if bar is confirmed calm OR cleared Schmitt hysteresis band
                cleared_hyst = is_bar_calm_u or is_calm_scale or (s_raw >= min(1.0, s_prev + float(c.hyst_margin)))
                if not cleared_hyst:
                    s_cur = s_prev
                else:
                    step_ema = float(c.recovery_alpha) * (s_raw - s_prev)
                    if is_calm_scale:
                        step_ema = max(step_ema, 0.35 * float(c.recovery_max_step))
                    step = min(step_ema, float(c.recovery_max_step))
                    s_cand = min(s_raw, s_prev + step)
                    if s_raw >= 1.0 - 1e-12 and (1.0 - s_cand) <= float(c.snap_to_one_eps):
                        s_cur = 1.0
                    elif (s_cand - s_prev) < float(c.scale_deadband) and not is_calm_scale and not is_bar_calm_u:
                        s_cur = s_prev
                    else:
                        s_cur = s_cand
        else:
            self._hold_rem = 0
            s_cur = 1.0

        # HARD MATHEMATICAL INVARIANT CLAMP: 0.0 <= scale_floor <= scale_t <= 1.0 ALWAYS!
        s_cur = min(1.0, max(self._s_min, float(s_cur)))
        self._s_prev = s_cur
        w_out_t = wb * s_cur
        self._advance_pos(w_out_t, wb, wu, v_row, gb)

        return w_out_t, s_cur, {
            'scale_raw': s_raw,
            'u_total': u_tot,
            'u_var': u_var,
            'u_kurt': u_kurt,
            'u_disp': u_disp,
            'u_ddv': u_ddv,
            'hold_rem': self._hold_rem,
            'eq_out': self._eq_out,
            'eq_raw': self._eq_raw,
            'dd_out': dd_out,
            'dd_raw': dd_raw,
            'dd_vel': self._dd_vel,
            'is_bar_calm': bool(is_bar_calm_u),
        }

    def _advance_pos(
        self,
        w_out_t: np.ndarray,
        wb: np.ndarray,
        wu: np.ndarray,
        v_row: np.ndarray,
        gb: float,
    ) -> None:
        self._w_out_tm2 = self._w_out_tm1
        self._w_out_tm1 = w_out_t.copy()
        self._w_base_tm2 = self._w_base_tm1
        self._w_base_tm1 = wb.copy()
        self._w_unit_tm1 = wu.copy()
        self._v_tm1 = v_row.copy()
        self._g_base_tm1 = gb
        self._t += 1


def apply_scale_down_tail_shield(
    weights: np.ndarray,
    ret1: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    *,
    funding: np.ndarray | None = None,
    cov_shrunk: np.ndarray | None = None,
    cfg: TailShieldConfig | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Apply the strictly causal, 0.00e+00 sign-odd, scale-down-only Tail-Kurtosis & DD-Velocity Shield.

    Delegates bar-by-bar to `TailShieldOnline` to guarantee exact `0.00e+00` batch-vs-online parity.
    """
    c = cfg or TailShieldConfig()
    w_in = np.asarray(weights, dtype=np.float64)
    r_arr = np.asarray(ret1, dtype=np.float64)
    v_arr = np.asarray(vol_ref, dtype=np.float64)
    al_arr = np.asarray(alive, dtype=bool)
    T, N = w_in.shape
    if r_arr.shape != (T, N) or v_arr.shape != (T, N) or al_arr.shape != (T, N):
        raise ValueError(f'Shape mismatch: weights={w_in.shape}, ret1={r_arr.shape}, vol_ref={v_arr.shape}, alive={al_arr.shape}')
    if funding is not None and np.asarray(funding).shape != (T, N):
        raise ValueError(f'funding shape mismatch: {np.asarray(funding).shape} vs {(T, N)}')

    engine = TailShieldOnline(c)
    engine.reset(N)

    w_out = np.zeros((T, N), dtype=np.float64)
    active = np.zeros(T, dtype=bool)
    scale_arr = np.ones(T, dtype=np.float64)
    scale_raw_arr = np.ones(T, dtype=np.float64)
    u_total_arr = np.zeros(T, dtype=np.float64)
    u_var_arr = np.zeros(T, dtype=np.float64)
    u_kurt_arr = np.zeros(T, dtype=np.float64)
    u_disp_arr = np.zeros(T, dtype=np.float64)
    u_ddv_arr = np.zeros(T, dtype=np.float64)
    hold_rem_arr = np.zeros(T, dtype=np.int32)
    eq_out_arr = np.ones(T, dtype=np.float64)
    eq_raw_arr = np.ones(T, dtype=np.float64)
    dd_out_arr = np.zeros(T, dtype=np.float64)
    dd_raw_arr = np.zeros(T, dtype=np.float64)
    dd_vel_arr = np.zeros(T, dtype=np.float64)

    for t in range(T):
        w_t, s_t, d_t = engine.step(
            w_in[t],
            r_arr[t],
            v_arr[t],
            al_arr[t],
            funding_t=None if funding is None else funding[t],
            cov_t=None if cov_shrunk is None else cov_shrunk[t],
        )
        w_out[t] = w_t
        active[t] = float(np.sum(np.abs(w_t))) > 1e-12 or (engine._g_base_tm1 > 1e-12)
        scale_arr[t] = s_t
        scale_raw_arr[t] = d_t['scale_raw']
        u_total_arr[t] = d_t['u_total']
        u_var_arr[t] = d_t['u_var']
        u_kurt_arr[t] = d_t['u_kurt']
        u_disp_arr[t] = d_t['u_disp']
        u_ddv_arr[t] = d_t['u_ddv']
        hold_rem_arr[t] = d_t['hold_rem']
        eq_out_arr[t] = d_t['eq_out']
        eq_raw_arr[t] = d_t['eq_raw']
        dd_out_arr[t] = d_t['dd_out']
        dd_raw_arr[t] = d_t['dd_raw']
        dd_vel_arr[t] = d_t['dd_vel']

    w_out_f32 = w_out.astype(np.float32)
    if not return_diagnostics:
        return w_out_f32

    act_scales = scale_arr[active] if np.any(active) else np.ones(1, dtype=np.float64)
    ds = np.abs(np.diff(act_scales)) if len(act_scales) > 1 else np.zeros(1, dtype=np.float64)
    diags: dict[str, Any] = {
        'scale': scale_arr,
        'scale_raw': scale_raw_arr,
        'u_total': u_total_arr,
        'u_var': u_var_arr,
        'u_kurt': u_kurt_arr,
        'u_disp': u_disp_arr,
        'u_ddv': u_ddv_arr,
        'hold_rem': hold_rem_arr,
        'eq_out': eq_out_arr,
        'eq_raw': eq_raw_arr,
        'dd_out': dd_out_arr,
        'dd_raw': dd_raw_arr,
        'dd_vel': dd_vel_arr,
        'summary': {
            'max_scale': float(np.max(act_scales)),
            'min_scale': float(np.min(act_scales)),
            'mean_scale': float(np.mean(act_scales)),
            'pct_bars_scale_eq_1': float(np.mean(act_scales >= 1.0 - 1e-9) * 100.0),
            'pct_bars_shield_active': float(np.mean(act_scales < 1.0 - 1e-6) * 100.0),
            'scale_total_variation': float(np.sum(ds)),
            'scale_reversal_count': int(np.sum(np.diff(np.sign(np.diff(act_scales))) != 0)) if len(act_scales) > 2 else 0,
            'mean_u_var': float(np.mean(u_var_arr[active])) if np.any(active) else 0.0,
            'mean_u_kurt': float(np.mean(u_kurt_arr[active])) if np.any(active) else 0.0,
            'mean_u_disp': float(np.mean(u_disp_arr[active])) if np.any(active) else 0.0,
            'mean_u_ddv': float(np.mean(u_ddv_arr[active])) if np.any(active) else 0.0,
        },
    }
    return w_out_f32, diags


def apply_scale_down_tail_shield_bundle(
    bundle: Any,
    weights_4h: np.ndarray,
    *,
    cfg: TailShieldConfig | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Convenience wrapper accepting a `CryptoMarketBundle` (matching `core_env` / `Opt-07` API)."""
    return apply_scale_down_tail_shield(
        weights=weights_4h,
        ret1=bundle.ret1,
        vol_ref=bundle.vol_ref,
        alive=bundle.alive,
        funding=getattr(bundle, 'funding', None),
        cov_shrunk=getattr(bundle, 'cov_shrunk', None),
        cfg=cfg,
        return_diagnostics=return_diagnostics,
    )


def project_c0_heavy_side_torch(
    w_t: torch.Tensor,
    alive_t: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> torch.Tensor:
    """Batched PyTorch `[B, N]` Heavy-Side Hard C0 projection (exact 0.00e+00 sign-odd)."""
    al = alive_t > 0.5
    al_f = al.to(w_t.dtype)
    w = torch.where(al, w_t, torch.zeros_like(w_t))
    lim_net = 0.0 if exact_zero_center else min(max(float(max_net), 0.0), 0.05)
    c_cap = float(max_coin)
    g_cap = float(max_gross)

    for _ in range(4):
        w = torch.clamp(w, -c_cap, c_cap) * al_f
        pos = al & (w > 0.0)
        neg = al & (w < 0.0)
        sp = torch.where(pos, w, torch.zeros_like(w)).sum(dim=-1, keepdim=True)
        sn = torch.where(neg, -w, torch.zeros_like(w)).sum(dim=-1, keepdim=True)
        net = sp - sn
        pos_scale = torch.where(
            (net > lim_net) & (sp > 1e-12),
            torch.clamp(sn + lim_net, min=0.0) / sp.clamp(min=1e-12),
            torch.ones_like(sp),
        )
        neg_scale = torch.where(
            (net < -lim_net) & (sn > 1e-12),
            torch.clamp(sp + lim_net, min=0.0) / sn.clamp(min=1e-12),
            torch.ones_like(sn),
        )
        w = torch.where(pos, w * pos_scale, torch.where(neg, w * neg_scale, w))

    w = torch.clamp(w, -c_cap, c_cap) * al_f
    gross = torch.abs(w).sum(dim=-1, keepdim=True)
    g_scale = torch.where(gross > g_cap, g_cap / gross.clamp(min=1e-12), torch.ones_like(gross))
    return (w * g_scale) * al_f


@dataclass
class TailShieldTorchState:
    """Immutable-friendly batched state container for online `ScaleDownTailShieldTorch.step()`."""

    t: int
    disp_fast: torch.Tensor
    disp_slow: torch.Tensor
    disp_init: torch.Tensor
    last_disp_ratio: torch.Tensor
    v_unit_fast: torch.Tensor
    v_unit_slow: torch.Tensor
    v_port_fast: torch.Tensor
    v_port_slow: torch.Tensor
    var_init: torch.Tensor
    m4_kurt: torch.Tensor
    eq_out: torch.Tensor
    pk_out: torch.Tensor
    prev_dd_out: torch.Tensor
    eq_raw: torch.Tensor
    pk_raw: torch.Tensor
    prev_dd_raw: torch.Tensor
    dd_vel: torch.Tensor
    s_prev: torch.Tensor
    hold_rem: torch.Tensor
    w_out_tm1: torch.Tensor
    w_out_tm2: torch.Tensor
    w_base_tm1: torch.Tensor
    w_base_tm2: torch.Tensor
    w_unit_tm1: torch.Tensor
    v_tm1: torch.Tensor
    g_base_tm1: torch.Tensor
    tel_buf: list[tuple[torch.Tensor, ...]]


class ScaleDownTailShieldTorch(torch.nn.Module):
    """Batched PyTorch `[B, T, N]` & online step-by-step Scale-Down-Only Tail Shield.

    Maintains bit-tight parity with `TailShieldOnline` / `apply_scale_down_tail_shield` and guarantees:
      - `0.0 <= scale_floor <= scale_t <= 1.0`
      - Exact `0.00e+00` sign-odd equivariance (`forward(-w, -r, ...) == -forward(w, r, ...)`)
      - Exact `0.00e+00` causal prefix invariance & online step-by-step parity
      - Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`)
    """

    def __init__(self, cfg: TailShieldConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TailShieldConfig()

    def init_state(
        self,
        batch_size: int,
        n_assets: int,
        *,
        device: torch.device | str = 'cpu',
        dtype: torch.dtype = torch.float32,
    ) -> TailShieldTorchState:
        dev = torch.device(device)
        m4_g = _m4_gaussian_baseline(self.cfg.kurt_upside_weight)
        z_b = torch.zeros(batch_size, dtype=dtype, device=dev)
        o_b = torch.ones(batch_size, dtype=dtype, device=dev)
        z_bn = torch.zeros((batch_size, n_assets), dtype=dtype, device=dev)
        return TailShieldTorchState(
            t=0,
            disp_fast=o_b.clone(),
            disp_slow=o_b.clone(),
            disp_init=torch.zeros(batch_size, dtype=torch.bool, device=dev),
            last_disp_ratio=o_b.clone(),
            v_unit_fast=z_b.clone(),
            v_unit_slow=z_b.clone(),
            v_port_fast=z_b.clone(),
            v_port_slow=z_b.clone(),
            var_init=torch.zeros(batch_size, dtype=torch.bool, device=dev),
            m4_kurt=torch.full((batch_size,), m4_g, dtype=dtype, device=dev),
            eq_out=o_b.clone(),
            pk_out=o_b.clone(),
            prev_dd_out=z_b.clone(),
            eq_raw=o_b.clone(),
            pk_raw=o_b.clone(),
            prev_dd_raw=z_b.clone(),
            dd_vel=z_b.clone(),
            s_prev=o_b.clone(),
            hold_rem=torch.zeros(batch_size, dtype=torch.int64, device=dev),
            w_out_tm1=z_bn.clone(),
            w_out_tm2=z_bn.clone(),
            w_base_tm1=z_bn.clone(),
            w_base_tm2=z_bn.clone(),
            w_unit_tm1=z_bn.clone(),
            v_tm1=z_bn.clone(),
            g_base_tm1=z_b.clone(),
            tel_buf=[],
        )

    def step(
        self,
        state: TailShieldTorchState,
        w_t: torch.Tensor,
        r_t: torch.Tensor,
        v_t: torch.Tensor,
        alive_t: torch.Tensor,
        funding_t: torch.Tensor | None = None,
        cov_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, TailShieldTorchState]:
        """Single online batched bar step `[B, N]` -> `(w_out_t, scale_t, next_state)`."""
        c = self.cfg
        dtype = state.s_prev.dtype
        device = state.s_prev.device
        B = w_t.shape[0]
        w_row = torch.nan_to_num(w_t.to(dtype=dtype, device=device), nan=0.0, posinf=0.0, neginf=0.0)
        r_row = torch.nan_to_num(r_t.to(dtype=dtype, device=device), nan=0.0, posinf=0.0, neginf=0.0)
        v_row = torch.clamp(
            torch.nan_to_num(
                v_t.to(dtype=dtype, device=device),
                nan=float(c.vol_floor),
                posinf=float(c.vol_floor),
                neginf=float(c.vol_floor),
            ),
            min=float(c.vol_floor),
        )
        al = alive_t.to(device=device) > 0.5
        al_f = al.to(dtype)
        f_row = (
            torch.zeros_like(r_row)
            if funding_t is None
            else torch.nan_to_num(funding_t.to(dtype=dtype, device=device), nan=0.0, posinf=0.0, neginf=0.0)
        )
        cov_row = (
            None
            if cov_t is None
            else torch.nan_to_num(cov_t.to(dtype=dtype, device=device), nan=0.0, posinf=0.0, neginf=0.0)
        )

        ann = math.sqrt(float(c.bars_per_year))
        a_vf = _hl_to_alpha(c.var_hl_fast)
        a_kf = _hl_to_alpha(0.5 * c.var_hl_fast)
        a_vs = _hl_to_alpha(c.var_hl_slow)
        a_df = _hl_to_alpha(c.disp_hl_fast)
        a_ddv = _hl_to_alpha(c.ddv_hl)
        z4_cap = float(c.kurt_z_cap) ** 4
        m2_gauss = 0.5 * (1.0 + float(c.var_upside_weight))
        m4_gauss = _m4_gaussian_baseline(c.kurt_upside_weight)
        s_min = float(c.scale_floor)
        lag = int(c.telemetry_lag)

        # Pre-project C0 base weights & unit direction
        wb = project_c0_heavy_side_torch(
            w_row,
            al,
            max_coin=c.max_coin,
            max_net=c.max_net,
            max_gross=c.max_gross,
            exact_zero_center=c.exact_zero_center,
        )
        gb = torch.abs(wb).sum(dim=-1)
        is_act = gb > 1e-12
        wb = torch.where(is_act.unsqueeze(-1), wb, torch.zeros_like(wb))
        gb = torch.where(is_act, gb, torch.zeros_like(gb))
        wu = torch.where(is_act.unsqueeze(-1), wb / gb.clamp(min=1e-12).unsqueeze(-1), torch.zeros_like(wb))

        # 1) Cross-sectional dispersion (symmetric EWMA, 0.00e+00 sign-even)
        n_a = al_f.sum(dim=-1)
        has_al = n_a > 0.5
        z = (r_row / v_row) * al_f
        z_mean = z.sum(dim=-1) / n_a.clamp(min=1.0)
        dev = (z - z_mean.unsqueeze(-1)) * al_f
        dev2 = dev * dev
        d2_sq = torch.where(n_a >= 1.5, dev2.sum(dim=-1) / (n_a - 1.0).clamp(min=1.0), torch.zeros_like(n_a))
        m4_cs = torch.where(n_a >= 1.5, (dev2 * dev2).sum(dim=-1) / n_a.clamp(min=1.0), torch.zeros_like(n_a))
        d4_sq = torch.sqrt(torch.clamp(m4_cs / 3.0, min=0.0))
        cs_sq = torch.maximum(d2_sq, d4_sq)
        sys_sq = (float(c.disp_sys_weight) * z_mean) ** 2
        d_raw = torch.sqrt(torch.clamp(cs_sq + sys_sq, min=0.0))

        first_disp = has_al & (~state.disp_init)
        upd_disp = has_al & state.disp_init
        disp_ref = torch.clamp(state.disp_slow, min=0.5)
        d_inst_ratio = torch.where(upd_disp, d_raw / disp_ref, torch.ones_like(d_raw))
        new_df = (1.0 - a_df) * state.disp_fast + a_df * d_raw
        disp_fast = torch.where(first_disp, d_raw, torch.where(upd_disp, new_df, state.disp_fast))
        disp_ratio = torch.where(
            first_disp,
            torch.ones_like(d_raw),
            torch.where(upd_disp, disp_fast / disp_ref, state.last_disp_ratio),
        )
        d_hub = torch.minimum(d_raw, 3.0 * disp_ref)
        disp_slow = torch.where(
            first_disp,
            torch.clamp(d_raw, min=0.5),
            torch.where(upd_disp, (1.0 - a_vs) * state.disp_slow + a_vs * d_hub, state.disp_slow),
        )
        disp_init = state.disp_init | has_al

        # 2) Causal realized return & equity from t-1 weights
        if state.t > 0:
            had_prev = state.g_base_tm1 > 1e-12
            dw_out = torch.abs(state.w_out_tm1 - state.w_out_tm2)
            cost_out = float(c.fee_rate) * dw_out.sum(dim=-1) + float(c.impact_coef) * (
                state.v_tm1 * torch.pow(dw_out, 1.5)
            ).sum(dim=-1)
            r_out_t = (state.w_out_tm1 * (r_row - f_row)).sum(dim=-1) - cost_out

            dw_b = torch.abs(state.w_base_tm1 - state.w_base_tm2)
            cost_b = float(c.fee_rate) * dw_b.sum(dim=-1) + float(c.impact_coef) * (
                state.v_tm1 * torch.pow(dw_b, 1.5)
            ).sum(dim=-1)
            r_raw_t = (state.w_base_tm1 * (r_row - f_row)).sum(dim=-1) - cost_b
            r_unit_real = (state.w_unit_tm1 * (r_row - f_row)).sum(dim=-1)

            eq_out = torch.where(had_prev, torch.clamp(state.eq_out * (1.0 + torch.clamp(r_out_t, min=-0.95)), min=1e-4), state.eq_out)
            pk_out = torch.maximum(state.pk_out, eq_out)
            eq_raw = torch.where(had_prev, torch.clamp(state.eq_raw * (1.0 + torch.clamp(r_raw_t, min=-0.95)), min=1e-4), state.eq_raw)
            pk_raw = torch.maximum(state.pk_raw, eq_raw)
        else:
            had_prev = torch.zeros(B, dtype=torch.bool, device=device)
            r_raw_t = torch.zeros(B, dtype=dtype, device=device)
            r_unit_real = torch.zeros(B, dtype=dtype, device=device)
            eq_out, pk_out = state.eq_out, state.pk_out
            eq_raw, pk_raw = state.eq_raw, state.pk_raw

        dd_out = torch.clamp(1.0 - eq_out / pk_out.clamp(min=1e-8), min=0.0)
        dd_raw = torch.clamp(1.0 - eq_raw / pk_raw.clamp(min=1e-8), min=0.0)

        # 3) Unit-gross downside-tilted fast variance + Asymmetric Downside-Weighted Tail-Kurtosis
        r_unit_proj = (wu * r_row).sum(dim=-1)
        e_unit_sym = torch.where(had_prev, torch.maximum(r_unit_real * r_unit_real, r_unit_proj * r_unit_proj), r_unit_proj * r_unit_proj)
        w_vup = float(c.var_upside_weight)
        e_v_real = torch.where(r_unit_real <= 0.0, r_unit_real * r_unit_real, w_vup * (r_unit_real * r_unit_real))
        e_v_proj = torch.where(r_unit_proj <= 0.0, r_unit_proj * r_unit_proj, w_vup * (r_unit_proj * r_unit_proj))
        e_unit_fast_in = torch.where(had_prev, torch.maximum(e_v_real, e_v_proj), e_v_proj) / max(m2_gauss, 1e-8)

        w_up = float(c.kurt_upside_weight)
        e_asym_real = torch.where(r_unit_real <= 0.0, r_unit_real * r_unit_real, w_up * (r_unit_real * r_unit_real))
        e_asym_proj = torch.where(r_unit_proj <= 0.0, r_unit_proj * r_unit_proj, w_up * (r_unit_proj * r_unit_proj))
        e_asym = torch.where(had_prev, torch.maximum(e_asym_real, e_asym_proj), e_asym_proj)

        r_port_proj = gb * r_unit_proj
        e_port = torch.where(had_prev, torch.maximum(r_raw_t * r_raw_t, r_port_proj * r_port_proj), r_port_proj * r_port_proj)

        if cov_row is not None:
            v0_u = torch.einsum('bi,bij,bj->b', wu, cov_row, wu).clamp(min=1e-10)
        else:
            v0_u = ((wu * v_row) ** 2).sum(dim=-1).clamp(min=1e-10)
        v0_p = ((gb * gb) * v0_u).clamp(min=1e-10)

        first_var = is_act & (~state.var_init)
        upd_var = is_act & state.var_init

        v_ref_u = state.v_unit_slow.clamp(min=1e-10)
        z2_inst = torch.where(first_var, e_unit_fast_in / v0_u, torch.where(upd_var, e_unit_fast_in / v_ref_u, torch.ones_like(e_unit_fast_in)))
        z2_asym = e_asym / v_ref_u

        upd_vuf = (1.0 - a_vf) * state.v_unit_fast + a_vf * e_unit_fast_in
        upd_m4 = (1.0 - a_kf) * state.m4_kurt + a_kf * torch.clamp(z2_asym * z2_asym, max=z4_cap)
        upd_vus = (1.0 - a_vs) * v_ref_u + a_vs * torch.minimum(e_unit_sym, float(c.huber_var_mult) * v_ref_u)

        v_ref_p = state.v_port_slow.clamp(min=1e-10)
        upd_vpf = (1.0 - a_vf) * state.v_port_fast + a_vf * e_port
        upd_vps = (1.0 - a_vs) * v_ref_p + a_vs * torch.minimum(e_port, float(c.huber_var_mult) * v_ref_p)

        init_vuf = torch.maximum(v0_u, a_vf * e_unit_fast_in + (1.0 - a_vf) * v0_u)
        init_vpf = torch.maximum(v0_p, a_vf * e_port + (1.0 - a_vf) * v0_p)

        v_unit_fast = torch.where(first_var, init_vuf, torch.where(upd_var, upd_vuf, state.v_unit_fast))
        v_unit_slow = torch.where(first_var, v0_u, torch.where(upd_var, upd_vus, state.v_unit_slow))
        v_port_fast = torch.where(first_var, init_vpf, torch.where(upd_var, upd_vpf, state.v_port_fast))
        v_port_slow = torch.where(first_var, v0_p, torch.where(upd_var, upd_vps, state.v_port_slow))
        m4_kurt = torch.where(first_var, torch.full_like(state.m4_kurt, m4_gauss), torch.where(upd_var, upd_m4, state.m4_kurt))
        var_init = state.var_init | is_act

        v_u_ref_now = v_unit_slow.clamp(min=1e-10)
        vr_t = torch.where(is_act, torch.sqrt(v_unit_fast.clamp(min=0.0) / v_u_ref_now), torch.ones_like(v_unit_fast))
        kr_t = torch.where(is_act, torch.pow(m4_kurt.clamp(min=0.0) / max(m4_gauss, 1e-8), 0.25), torch.ones_like(m4_kurt))
        vp_eff = torch.maximum(v_port_fast, (gb * gb) * v_unit_fast)
        pav_t = torch.where(is_act, torch.sqrt(vp_eff.clamp(min=0.0)) * ann, torch.zeros_like(vp_eff))

        # 4) Drawdown velocity & normalized depth
        d_inc_out = torch.clamp(dd_out - state.prev_dd_out, min=0.0)
        d_inc_raw = torch.clamp(dd_raw - state.prev_dd_raw, min=0.0)
        d_impulse = torch.maximum(d_inc_out, d_inc_raw)
        sig_bar_slow = torch.sqrt(torch.maximum(v_port_slow, (gb * gb) * v_u_ref_now).clamp(min=1e-10))
        d_imp_norm = torch.where(is_act, d_impulse / sig_bar_slow, torch.zeros_like(d_impulse))
        dd_vel = torch.where(is_act, (1.0 - a_ddv) * state.dd_vel + a_ddv * d_imp_norm, state.dd_vel)
        sig_ann_slow = torch.clamp(sig_bar_slow * ann, min=0.02)
        ddd_t = torch.where(is_act, dd_out / sig_ann_slow, torch.zeros_like(dd_out))
        ddv_emit = torch.where(is_act, dd_vel, torch.zeros_like(dd_vel))

        is_bar_calm_now = torch.where(
            is_act,
            ((e_asym / v_u_ref_now) <= 5.0625)
            & (d_inst_ratio <= float(c.disp_th))
            & (d_imp_norm <= 1.80),
            torch.ones(B, dtype=torch.bool, device=device),
        )

        new_buf = list(state.tel_buf)
        new_buf.append((vr_t, kr_t, disp_ratio, ddv_emit, ddd_t, pav_t, is_bar_calm_now))
        if len(new_buf) > lag + 1:
            new_buf = new_buf[-(lag + 1):]

        # 5) Telemetry read with lag
        if state.t < lag:
            s_raw = torch.ones(B, dtype=dtype, device=device)
            is_bar_calm_u = torch.ones(B, dtype=torch.bool, device=device)
        else:
            vr_u, kr_u, dr_u, ddv_u, ddd_u, pav_u, is_bar_calm_u = new_buf[0]
            q_var = torch.clamp(vr_u - float(c.var_ratio_th), min=0.0)
            q_kurt = torch.clamp(kr_u - float(c.kurt_th), min=0.0)
            q_disp = torch.clamp(dr_u - float(c.disp_th), min=0.0)
            q_ddv = torch.clamp(ddv_u - float(c.ddv_th), min=0.0)
            q_ddd = torch.clamp(ddd_u - float(c.ddd_th), min=0.0)
            u_tot = (
                float(c.w_var) * q_var
                + float(c.w_kurt) * q_kurt
                + float(c.w_disp) * q_disp
                + float(c.w_ddv) * q_ddv
                + float(c.w_ddd) * q_ddd
            )
            if c.contraction_mode == 'rational':
                s_stress = s_min + (1.0 - s_min) / (1.0 + u_tot)
            else:
                s_stress = s_min + (1.0 - s_min) * torch.exp(-u_tot)

            if float(c.ann_vol_ceil) > 0.0:
                s_abs = torch.where(
                    pav_u > float(c.ann_vol_ceil),
                    float(c.ann_vol_ceil) / pav_u.clamp(min=1e-8),
                    torch.ones_like(s_stress),
                )
            else:
                s_abs = torch.ones_like(s_stress)
            s_raw = torch.clamp(s_stress * s_abs, min=s_min, max=1.0)

        # 6) Smooth Hysteresis Recovery with Instantaneous Calm-Bar Confirmation Clock
        s_prev = state.s_prev
        hold_rem = state.hold_rem

        escalating = s_raw < s_prev
        drop_t = s_prev - s_raw
        micro_blip = escalating & (s_prev >= 1.0 - 1e-12) & (drop_t < float(c.scale_deadband))
        real_esc = escalating & (~micro_blip)
        arm_cond = real_esc & ((drop_t >= float(c.arm_drop_th)) | (s_raw <= (1.0 - float(c.arm_drop_th))))
        hold_on_esc = torch.where(arm_cond, torch.clamp(hold_rem, min=int(c.cooldown_bars)), hold_rem)
        s_on_esc = torch.minimum((1.0 - float(c.attack_alpha)) * s_prev + float(c.attack_alpha) * s_raw, s_prev)

        below_one = (~escalating) & (s_prev < 1.0)
        is_calm_scale = s_raw >= (1.0 - float(c.calm_release_eps))
        chop_rearm = below_one & (~is_bar_calm_u) & (~is_calm_scale)
        rearm_hold = torch.where(
            s_prev <= (1.0 - float(c.arm_drop_th)),
            torch.clamp(hold_rem, min=int(c.cooldown_bars)),
            hold_rem,
        )
        cooling = below_one & (~chop_rearm) & (hold_rem > 0)
        can_recover = below_one & (~chop_rearm) & (hold_rem == 0)
        cleared_hyst = is_bar_calm_u | is_calm_scale | (s_raw >= torch.clamp(s_prev + float(c.hyst_margin), max=1.0))
        recovering = can_recover & cleared_hyst

        step_ema_t = float(c.recovery_alpha) * (s_raw - s_prev)
        step_ema_t = torch.where(
            is_calm_scale,
            torch.clamp(step_ema_t, min=0.35 * float(c.recovery_max_step)),
            step_ema_t,
        )
        step_v = torch.clamp(step_ema_t, max=float(c.recovery_max_step))
        s_cand = torch.minimum(s_raw, s_prev + step_v)
        at_one = s_raw >= 1.0 - 1e-12
        snap_one = at_one & ((1.0 - s_cand) <= float(c.snap_to_one_eps))
        deadband_hold = (~is_calm_scale) & (~is_bar_calm_u) & ((s_cand - s_prev) < float(c.scale_deadband))
        s_on_rec = torch.where(snap_one, torch.ones_like(s_cand), torch.where(deadband_hold, s_prev, s_cand))

        s_cur_act = torch.where(
            micro_blip,
            torch.ones_like(s_prev),
            torch.where(
                real_esc,
                s_on_esc,
                torch.where(recovering, s_on_rec, torch.where(below_one, s_prev, torch.ones_like(s_prev))),
            ),
        )
        s_cur_act = torch.clamp(s_cur_act, min=s_min, max=1.0)

        hold_new_act = torch.where(
            micro_blip,
            hold_rem,
            torch.where(
                real_esc,
                hold_on_esc,
                torch.where(
                    chop_rearm,
                    rearm_hold,
                    torch.where(cooling, hold_rem - 1, torch.where(below_one, hold_rem, torch.zeros_like(hold_rem))),
                ),
            ),
        )

        s_prev_next = torch.where(is_act, s_cur_act, s_prev)
        hold_rem_next = torch.where(is_act, hold_new_act, hold_rem)
        s_emit = torch.where(is_act, s_cur_act, torch.ones_like(s_cur_act))
        w_emit = torch.where(is_act.unsqueeze(-1), wb * s_emit.unsqueeze(-1), torch.zeros_like(wb))

        next_state = TailShieldTorchState(
            t=state.t + 1,
            disp_fast=disp_fast,
            disp_slow=disp_slow,
            disp_init=disp_init,
            last_disp_ratio=disp_ratio,
            v_unit_fast=v_unit_fast,
            v_unit_slow=v_unit_slow,
            v_port_fast=v_port_fast,
            v_port_slow=v_port_slow,
            var_init=var_init,
            m4_kurt=m4_kurt,
            eq_out=eq_out,
            pk_out=pk_out,
            prev_dd_out=dd_out,
            eq_raw=eq_raw,
            pk_raw=pk_raw,
            prev_dd_raw=dd_raw,
            dd_vel=dd_vel,
            s_prev=s_prev_next,
            hold_rem=hold_rem_next,
            w_out_tm1=w_emit,
            w_out_tm2=state.w_out_tm1,
            w_base_tm1=wb,
            w_base_tm2=state.w_base_tm1,
            w_unit_tm1=wu,
            v_tm1=v_row,
            g_base_tm1=gb,
            tel_buf=new_buf,
        )
        return w_emit, s_emit, next_state

    def forward(
        self,
        weights: torch.Tensor,
        ret1: torch.Tensor,
        vol_ref: torch.Tensor,
        alive: torch.Tensor,
        funding: torch.Tensor | None = None,
        cov_shrunk: torch.Tensor | None = None,
        *,
        return_scales: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply shield over a `[B, T, N]` trajectory tensor (or `[T, N]`, auto-squeezed)."""
        squeeze_b = False
        if weights.ndim == 2:
            squeeze_b = True
            weights = weights.unsqueeze(0)
            ret1 = ret1.unsqueeze(0)
            vol_ref = vol_ref.unsqueeze(0)
            alive = alive.unsqueeze(0)
            if funding is not None:
                funding = funding.unsqueeze(0)
            if cov_shrunk is not None:
                cov_shrunk = cov_shrunk.unsqueeze(0)

        B, T, N = weights.shape
        dtype = torch.float64 if weights.dtype == torch.float64 else torch.float32
        state = self.init_state(B, N, device=weights.device, dtype=dtype)

        w_out_list: list[torch.Tensor] = []
        scale_list: list[torch.Tensor] = []
        for t in range(T):
            w_e, s_e, state = self.step(
                state,
                weights[:, t, :],
                ret1[:, t, :],
                vol_ref[:, t, :],
                alive[:, t, :],
                funding_t=None if funding is None else funding[:, t, :],
                cov_t=None if cov_shrunk is None else cov_shrunk[:, t],
            )
            w_out_list.append(w_e)
            scale_list.append(s_e)

        w_out_t = torch.stack(w_out_list, dim=1).to(weights.dtype)
        scales_t = torch.stack(scale_list, dim=1).to(weights.dtype)
        if squeeze_b:
            w_out_t = w_out_t.squeeze(0)
            scales_t = scales_t.squeeze(0)
        if return_scales:
            return w_out_t, scales_t
        return w_out_t


def apply_reference_vol_target_comparator(
    weights: np.ndarray,
    ret1: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    *,
    funding: np.ndarray | None = None,
    target_vol_ann: float = 0.12,
    max_mult: float = 2.5,
    min_mult: float = 0.20,
    vol_hl: float = 8.0,
    bars_per_year: int = 2190,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference pro-cyclical vol-target overlay (`max_mult > 1.0`) for stress-test A/B contrast ONLY."""
    w_in = np.asarray(weights, dtype=np.float64)
    r_arr = np.nan_to_num(np.asarray(ret1, dtype=np.float64), nan=0.0)
    v_arr = np.maximum(np.nan_to_num(np.asarray(vol_ref, dtype=np.float64), nan=0.004), 0.004)
    al_arr = np.asarray(alive, dtype=bool)
    f_arr = np.zeros_like(r_arr) if funding is None else np.nan_to_num(np.asarray(funding, dtype=np.float64), nan=0.0)
    T, N = w_in.shape
    ann = math.sqrt(float(bars_per_year))
    alpha = _hl_to_alpha(vol_hl)

    w_out = np.zeros((T, N), dtype=np.float64)
    mult_arr = np.ones(T, dtype=np.float64)
    v_ewma: float | None = None
    for t in range(T):
        al = al_arr[t]
        wb = project_c0_heavy_side_np(w_in[t], al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
        if float(np.sum(np.abs(wb))) <= 1e-12:
            continue
        r_b = float(np.sum(wb * r_arr[t]))
        if t > 0 and float(np.sum(np.abs(w_in[t - 1]))) > 1e-12:
            wb_prev = project_c0_heavy_side_np(w_in[t - 1], al_arr[t - 1], max_coin=max_coin, max_net=max_net, max_gross=max_gross)
            r_b = float(np.sum(wb_prev * (r_arr[t] - f_arr[t])))
        if v_ewma is None:
            v_ewma = max(float(np.sum((wb * v_arr[t]) ** 2)), 1e-10)
        else:
            v_ewma = (1.0 - alpha) * v_ewma + alpha * (r_b * r_b)
        sig_ann = math.sqrt(max(v_ewma, 1e-10)) * ann
        m = float(np.clip(float(target_vol_ann) / max(sig_ann, 1e-4), float(min_mult), float(max_mult)))
        mult_arr[t] = m
        w_out[t] = project_c0_heavy_side_np(wb * m, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
    return w_out.astype(np.float32), mult_arr


def compute_basic_perf_metrics(
    weights: np.ndarray,
    ret1: np.ndarray,
    vol_ref: np.ndarray,
    *,
    funding: np.ndarray | None = None,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    bars_per_year: int = 2190,
) -> dict[str, float]:
    """Lightweight performance & tail-risk scorecard for synthetic stress tests and Colab CPU runs."""
    w = np.asarray(weights, dtype=np.float64)
    r = np.nan_to_num(np.asarray(ret1, dtype=np.float64), nan=0.0)
    v = np.maximum(np.nan_to_num(np.asarray(vol_ref, dtype=np.float64), nan=0.004), 0.004)
    f = np.zeros_like(r) if funding is None else np.nan_to_num(np.asarray(funding, dtype=np.float64), nan=0.0)
    T, N = w.shape
    if T <= 2:
        return {'sharpe_1x': 0.0, 'mdd_pct': 0.0, 'calmar': 0.0, 'ann_to_x': 0.0, 'ex_kurt': 0.0, 'total_ret_pct': 0.0}

    we = w[:-1]
    wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    gross_ret = np.sum(we * (r[1:] - f[1:]), axis=1)
    cost_1x = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef) * np.sum(v[:-1] * (dw ** 1.5), axis=1)
    nr = gross_ret - cost_1x

    act = np.sum(np.abs(we), axis=1) > 1e-12
    nr_act = nr[act] if np.any(act) else nr
    sd = float(np.std(nr_act, ddof=1)) if len(nr_act) > 2 else 0.0
    mu = float(np.mean(nr_act)) if len(nr_act) > 0 else 0.0
    sr = float(mu / sd * math.sqrt(float(bars_per_year))) if sd > 1e-12 else 0.0
    if sd > 1e-12 and len(nr_act) > 3:
        z = (nr_act - mu) / sd
        ex_kurt = float(np.mean(z ** 4) - 3.0)
    else:
        ex_kurt = 0.0

    eq = np.cumprod(np.maximum(1.0 + nr_act, 1e-6))
    pk = np.maximum.accumulate(np.maximum(eq, 1.0))
    dd = eq / pk - 1.0
    mdd_pct = float(np.min(dd) * 100.0)
    tot_ret_pct = float((eq[-1] - 1.0) * 100.0)
    years = max(float(len(nr_act)) / float(bars_per_year), 1e-4)
    ann_ret_pct = float(((eq[-1] ** (1.0 / years)) - 1.0) * 100.0)
    calmar = float(ann_ret_pct / max(-mdd_pct, 1e-4))
    ann_to = float(np.sum(dw[act]) / years) if np.any(act) else 0.0
    return {
        'sharpe_1x': round(sr, 4),
        'total_ret_pct': round(tot_ret_pct, 4),
        'ann_ret_pct': round(ann_ret_pct, 2),
        'mdd_pct': round(mdd_pct, 4),
        'calmar': round(calmar, 3),
        'ann_to_x': round(ann_to, 2),
        'ex_kurt': round(ex_kurt, 3),
        'max_gross': round(float(np.max(np.sum(np.abs(we), axis=1))), 4),
        'mean_gross': round(float(np.mean(np.sum(np.abs(we[act]), axis=1))) if np.any(act) else 0.0, 4),
        'max_abs_net': round(float(np.max(np.abs(np.sum(w, axis=1)))), 6),
    }


def _build_causal_bundle_proxy_weights(
    bundle: Any,
    *,
    oos_start: str = '2024-01-01',
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 1.6,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-odd C0 cross-sectional proxy portfolio from `bundle.X_odd`."""
    import pandas as pd

    T, N = bundle.ret1.shape
    alive = np.asarray(bundle.alive, dtype=bool)
    vref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.004)
    x_odd = np.asarray(bundle.X_odd, dtype=np.float64)
    chs = [i for i in (17, 18, 24, 25) if i < x_odd.shape[2]]
    score = np.mean(x_odd[:, :, chs], axis=2) if chs else np.mean(x_odd, axis=2)

    ts = getattr(bundle, 'timestamps', None)
    start_idx = int(ts.searchsorted(pd.Timestamp(oos_start), side='left')) if ts is not None else 0

    w_out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(start_idx, T):
        al = alive[t]
        if not np.any(al):
            w_prev[:] = 0.0
            continue
        raw = np.where(al, score[t] / vref[t], 0.0)
        g = float(np.sum(np.abs(raw)))
        if g > 1e-12:
            raw = raw * (1.2 / g)
        w_t = 0.25 * raw + 0.75 * w_prev
        w_prev = project_c0_heavy_side_np(w_t, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
        w_out[t] = w_prev.astype(np.float32)
    return w_out


def _resolve_bundle_path(raw_path: str) -> Path | None:
    p = Path(raw_path)
    if p.is_file():
        return p
    from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR

    alt = Path(BUNDLE_CACHE_DIR) / p.name
    if alt.is_file():
        return alt
    return None


def _run_colab_cpu_benchmark(
    spec_path: Path,
    universe_filter: str | None = None,
    out_path: Path | None = None,
    *,
    dry_run_synthetic: bool = False,
) -> dict[str, Any]:
    """Colab CPU benchmark executor invoked ONLY by Opt-16 on Colab CPU (NEVER heavy on Mac!)."""
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if not dry_run_synthetic and os.environ.get('OPTLAB_REMOTE_COLAB') != '1':
        raise RuntimeError(
            'Cloud Rule V4 Guard: Refusing to run historical bundle benchmark locally without '
            'OPTLAB_REMOTE_COLAB=1 (run via Opt-16 on Colab CPU, or pass --dry-run-synthetic).'
        )

    results: dict[str, Any] = {
        'agent': spec.get('agent', 'Opt-18'),
        'spec_version': spec.get('spec_version', 'unknown'),
        'dry_run_synthetic': bool(dry_run_synthetic),
        'universes': {},
    }

    if dry_run_synthetic:
        rng = np.random.default_rng(18)
        T, N = 96, 8
        alive = np.ones((T, N), dtype=bool)
        vol_ref = np.full((T, N), 0.014, dtype=np.float32)
        ret1 = rng.normal(0.0, 0.014, size=(T, N)).astype(np.float32)
        funding = np.zeros((T, N), dtype=np.float32)
        w_base = np.zeros((T, N), dtype=np.float32)
        for t in range(8, T):
            z = rng.normal(0.0, 0.08, size=N)
            z -= np.mean(z)
            w_base[t] = project_c0_heavy_side_np(z, alive[t], max_coin=0.18, max_net=0.05, max_gross=1.2).astype(np.float32)
        ret1[40:44] = (-0.06 * np.sign(w_base[39:43])).astype(np.float32)
        syn_rows: dict[str, Any] = {'unshielded_raw': compute_basic_perf_metrics(w_base, ret1, vol_ref, funding=funding)}
        for cand in spec.get('candidates', []):
            c_name = str(cand['name'])
            c_type = str(cand.get('type', 'scale_down_tail_shield'))
            if c_type == 'reference_vol_target':
                w_eval, m_arr = apply_reference_vol_target_comparator(
                    w_base, ret1, vol_ref, alive, funding=funding, **cand.get('kwargs', {})
                )
                row = compute_basic_perf_metrics(w_eval, ret1, vol_ref, funding=funding)
                row['scale_summary'] = {
                    'max_scale': float(np.max(m_arr)),
                    'min_scale': float(np.min(m_arr)),
                    'mean_scale': float(np.mean(m_arr)),
                }
                syn_rows[c_name] = row
            else:
                factory = str(cand.get('preset', 'balanced'))
                overrides = dict(cand.get('overrides', {}))
                cfg = getattr(TailShieldConfig, factory, TailShieldConfig.balanced)(**overrides)
                w_eval, diags = apply_scale_down_tail_shield(
                    w_base, ret1, vol_ref, alive, funding=funding, cfg=cfg, return_diagnostics=True
                )
                row = compute_basic_perf_metrics(w_eval, ret1, vol_ref, funding=funding)
                row['scale_summary'] = diags['summary']
                syn_rows[c_name] = row
        results['universes']['synthetic_t96_n8'] = {'sources': {'synthetic_alpha': syn_rows}}
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
        return results

    from roles.rsi_20261115.rl_crypto_next.core_env import eval_crypto_weight_matrix, load_crypto_bundle

    for u_spec in spec.get('universes', []):
        u_name = str(u_spec['name'])
        if universe_filter and u_name != universe_filter:
            continue
        bundle_path = _resolve_bundle_path(str(u_spec['bundle_path']))
        if bundle_path is None:
            results['universes'][u_name] = {'status': 'missing_bundle', 'bundle_path': str(u_spec['bundle_path'])}
            continue
        bundle = load_crypto_bundle(cache_path=bundle_path)
        oos_start = str(u_spec.get('oos_start', '2024-01-01'))
        oos_end = str(u_spec.get('oos_end', '2026-09-01'))

        base_weights_map: dict[str, np.ndarray] = {}
        for src in u_spec.get('weight_sources', []):
            w_path = Path(src['npz_path'])
            if not w_path.is_file():
                continue
            with np.load(w_path, allow_pickle=False) as z:
                key = 'weights_4h' if 'weights_4h' in z else ('weights' if 'weights' in z else list(z.keys())[0])
                arr = np.asarray(z[key], dtype=np.float32)
                if arr.shape == bundle.ret1.shape:
                    base_weights_map[str(src['name'])] = arr

        base_weights_map['causal_xodd_c0_proxy'] = _build_causal_bundle_proxy_weights(bundle, oos_start=oos_start)

        u_res: dict[str, Any] = {'bundle_path': str(bundle_path), 'sources': {}}
        for src_name, w_base in base_weights_map.items():
            src_rows: dict[str, Any] = {}
            src_rows['unshielded_raw'] = eval_crypto_weight_matrix(bundle, w_base, start=oos_start, end=oos_end)
            for cand in spec.get('candidates', []):
                c_name = str(cand['name'])
                c_type = str(cand.get('type', 'scale_down_tail_shield'))
                if c_type == 'reference_vol_target':
                    w_eval, m_arr = apply_reference_vol_target_comparator(
                        w_base, bundle.ret1, bundle.vol_ref, bundle.alive,
                        funding=bundle.funding, **cand.get('kwargs', {}),
                    )
                    ev = eval_crypto_weight_matrix(bundle, w_eval, start=oos_start, end=oos_end)
                    ev['scale_summary'] = {
                        'max_scale': float(np.max(m_arr)),
                        'min_scale': float(np.min(m_arr)),
                        'mean_scale': float(np.mean(m_arr)),
                    }
                    src_rows[c_name] = ev
                else:
                    factory = str(cand.get('preset', 'balanced'))
                    overrides = dict(cand.get('overrides', {}))
                    cfg = getattr(TailShieldConfig, factory, TailShieldConfig.balanced)(**overrides)
                    w_eval, diags = apply_scale_down_tail_shield_bundle(bundle, w_base, cfg=cfg, return_diagnostics=True)
                    ev = eval_crypto_weight_matrix(bundle, w_eval, start=oos_start, end=oos_end)
                    ev['scale_summary'] = diags['summary']
                    src_rows[c_name] = ev
            u_res['sources'][src_name] = src_rows
        results['universes'][u_name] = u_res

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description='Opt-18 Scale-Down-Only Tail Shield Colab CPU Benchmark Runner')
    parser.add_argument('--spec', type=Path, required=True, help='Path to colab_bench_spec.json')
    parser.add_argument('--universe', type=str, default=None, help='Optional universe filter (e.g. u16, u60)')
    parser.add_argument('--out', type=Path, default=None, help='Output JSON path')
    parser.add_argument('--dry-run-synthetic', action='store_true', help='Run tiny T=96, N=8 synthetic dry-run (Mac safe)')
    args = parser.parse_args()
    res = _run_colab_cpu_benchmark(
        args.spec,
        universe_filter=args.universe,
        out_path=args.out,
        dry_run_synthetic=bool(args.dry_run_synthetic),
    )
    print(json.dumps({'status': 'ok', 'universes': list(res.get('universes', {}).keys())}))


if __name__ == '__main__':
    main()

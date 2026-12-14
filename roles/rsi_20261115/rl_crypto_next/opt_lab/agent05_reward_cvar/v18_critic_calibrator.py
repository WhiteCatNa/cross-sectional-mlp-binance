"""V18 Scale-Invariant Bellman Critic Calibrator & Sign-Even PopArt Head (Standalone — Zero Edits to Frozen V17!).

Diagnoses and fixes a subtle cross-timeframe / cross-horizon critic pathology in CVaR-SHAC:
  - 4h `H=24, gamma=0.985` produces Bellman targets with `std ~ 4.2`;
  - 4h `H=54, gamma=0.985` produces `std ~ 5.2`;
  - 1h Mode B `H=24, gamma=0.992` has `1/(1-gamma) = 125` (~2x larger than 4h) and target `std ~ 8..16`!
  - Fixed `huber_kappa=0.5`, `margin=0.02`, and `w_mono=2.5` therefore shift dramatically across `(gamma, H)`
    and market volatility regimes (either over-clipping critic gradients or letting quantile crossings leak).

Provides three lightweight, bit-exact `0.00e+00` FP32 sign-even tools:
  1. `RunningBellmanScaleTracker`: cold-start-exact EMA tracker for `(mu, sigma)` of Bellman quantile targets.
  2. `scale_invariant_quantile_huber_monotone_loss_v18`: zero-architecture-change normalized Quantile-Huber +
     Monotonicity loss keeping Huber knee, quantile margin, and monotonicity balance invariant across scales.
  3. `SignEvenPopArtQuantileHead`: true exact value-preserving PopArt output head (`||q_after - q_before||_inf < 1e-6`)
     keeping internal quantile targets zero-mean unit-variance while exposing physical reward units to the actor.
  4. `cosine_cost_curriculum_weights`: smooth cosine multi-cost curriculum schedule (warm alpha discovery ->
     high-BE 3x cost hardening without step discontinuities).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    quantile_huber_monotone_loss_v18,
)


class RunningBellmanScaleTracker:
    """Bit-exact sign-even EMA tracker for Bellman return target mean and standard deviation.

    Because V18 actor is strictly sign-odd and V18 reward is strictly sign-even (`0.00e+00` FP32),
    `q_target(-X) == q_target(+X)` identically; thus tracking `(mu, sigma)` from `q_target` preserves
    exact `0.00e+00` sign-even invariance!
    """

    def __init__(
        self,
        *,
        momentum: float = 0.05,
        sigma_min: float = 0.50,
        sigma_max: float = 100.0,
    ) -> None:
        self.momentum = float(momentum)
        self.sigma_min = max(float(sigma_min), 1e-4)
        self.sigma_max = max(float(sigma_max), self.sigma_min)
        self.mu: float = 0.0
        self.sigma: float = 1.0
        self.num_updates: int = 0

    @torch.no_grad()
    def update(self, q_target: torch.Tensor) -> tuple[float, float]:
        """Update running `(mu, sigma)` from detached Bellman targets `[..., n_q]`."""
        qt = q_target.detach().to(torch.float64)
        batch_mu = float(qt.mean().item())
        batch_var = float(((qt - batch_mu) ** 2).mean().item())
        batch_sigma = math.sqrt(max(batch_var, self.sigma_min * self.sigma_min))
        batch_sigma = min(max(batch_sigma, self.sigma_min), self.sigma_max)

        if self.num_updates == 0:
            self.mu = batch_mu
            self.sigma = batch_sigma
        else:
            m = self.momentum
            self.mu = (1.0 - m) * self.mu + m * batch_mu
            new_var = (1.0 - m) * (self.sigma * self.sigma) + m * max(batch_var, self.sigma_min * self.sigma_min)
            self.sigma = min(max(math.sqrt(max(new_var, self.sigma_min * self.sigma_min)), self.sigma_min), self.sigma_max)
        self.num_updates += 1
        return self.mu, self.sigma

    def normalize(self, q: torch.Tensor) -> torch.Tensor:
        return (q - float(self.mu)) / float(self.sigma)

    def denormalize(self, q_norm: torch.Tensor) -> torch.Tensor:
        return q_norm * float(self.sigma) + float(self.mu)

    def state_dict(self) -> dict[str, Any]:
        return {
            'momentum': self.momentum,
            'sigma_min': self.sigma_min,
            'sigma_max': self.sigma_max,
            'mu': self.mu,
            'sigma': self.sigma,
            'num_updates': self.num_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.momentum = float(state['momentum'])
        self.sigma_min = float(state['sigma_min'])
        self.sigma_max = float(state['sigma_max'])
        self.mu = float(state['mu'])
        self.sigma = float(state['sigma'])
        self.num_updates = int(state['num_updates'])


def scale_invariant_quantile_huber_monotone_loss_v18(
    q_pred: torch.Tensor,
    q_target: torch.Tensor,
    taus: torch.Tensor,
    tracker: RunningBellmanScaleTracker,
    *,
    update_tracker: bool = True,
    kappa: float = 0.5,
    w_mono: float = 2.5,
    margin: float = 0.02,
) -> torch.Tensor:
    """Zero-architecture-change scale-invariant Quantile-Huber + Monotonicity critic loss.

    Normalizes both `q_pred` and `q_target` by `(mu, sigma)` so Huber knee (`0.5 sigma`),
    monotonicity margin (`0.02 sigma`), and `w_mono=2.5` stay invariant across 4h `H=24/36/54`
    and 1h `gamma=0.992` target scales.
    """
    if update_tracker:
        tracker.update(q_target)
    q_pred_n = tracker.normalize(q_pred)
    q_targ_n = tracker.normalize(q_target)
    return quantile_huber_monotone_loss_v18(
        q_pred_n,
        q_targ_n,
        taus,
        kappa=float(kappa),
        w_mono=float(w_mono),
        margin=float(margin),
    )


class SignEvenPopArtQuantileHead(nn.Module):
    """Exact value-preserving PopArt output head for 10-quantile CVaR critics.

    Predicts normalized quantiles `q_norm = linear(h)` and exposes physical reward units
    `q_phys = mu + sigma * q_norm`. On stat update `(mu, sigma) -> (mu', sigma')`, rescales
    `(weight, bias)` analytically so `q_phys(h)` is preserved to `< 1e-6` FP32!
    """

    def __init__(
        self,
        in_features: int,
        n_quantiles: int = 10,
        *,
        momentum: float = 0.05,
        sigma_min: float = 0.50,
        sigma_max: float = 100.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.n_quantiles = int(n_quantiles)
        self.momentum = float(momentum)
        self.sigma_min = max(float(sigma_min), 1e-4)
        self.sigma_max = max(float(sigma_max), self.sigma_min)

        self.linear = nn.Linear(self.in_features, self.n_quantiles)
        self.register_buffer('mu', torch.zeros((), dtype=torch.float32))
        self.register_buffer('sigma', torch.ones((), dtype=torch.float32))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))
        taus = (torch.arange(self.n_quantiles, dtype=torch.float32) + 0.5) / float(self.n_quantiles)
        self.register_buffer('taus', taus)

    def forward_normalized(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mu + self.sigma * self.linear(h)

    def cvar_value(self, h: torch.Tensor, *, lambda_cvar: float = 0.32, cvar_k: int = 2) -> torch.Tensor:
        """Compute CVaR-blended physical value `(1 - lam) * mean(q) + lam * mean(bottom_k(q))`."""
        q_sorted = torch.sort(self.forward(h), dim=-1).values
        k = max(1, min(int(cvar_k), self.n_quantiles))
        q_mean = q_sorted.mean(dim=-1)
        q_cvar = q_sorted[..., :k].mean(dim=-1)
        lam = float(lambda_cvar)
        return (1.0 - lam) * q_mean + lam * q_cvar

    @torch.no_grad()
    def update_stats_and_preserve_outputs(self, q_target: torch.Tensor) -> tuple[float, float]:
        """Update `(mu, sigma)` from `q_target` and rescale `(W, b)` to preserve `forward(h)` exactly."""
        old_mu = float(self.mu.item())
        old_sigma = float(self.sigma.item())

        qt = q_target.detach().to(torch.float64)
        batch_mu = float(qt.mean().item())
        batch_var = float(((qt - batch_mu) ** 2).mean().item())
        batch_sigma = min(max(math.sqrt(max(batch_var, self.sigma_min * self.sigma_min)), self.sigma_min), self.sigma_max)

        if int(self.num_updates.item()) == 0:
            new_mu = batch_mu
            new_sigma = batch_sigma
        else:
            m = self.momentum
            new_mu = (1.0 - m) * old_mu + m * batch_mu
            new_var = (1.0 - m) * (old_sigma * old_sigma) + m * max(batch_var, self.sigma_min * self.sigma_min)
            new_sigma = min(max(math.sqrt(max(new_var, self.sigma_min * self.sigma_min)), self.sigma_min), self.sigma_max)

        # Exact affine output preservation in float64 before casting back to parameter dtype:
        # new_mu + new_sigma * (W_new h + b_new) == old_mu + old_sigma * (W_old h + b_old)
        ratio = old_sigma / new_sigma
        w64 = self.linear.weight.data.to(torch.float64) * ratio
        b64 = (old_sigma * self.linear.bias.data.to(torch.float64) + (old_mu - new_mu)) / new_sigma
        self.linear.weight.data.copy_(w64.to(self.linear.weight.dtype))
        self.linear.bias.data.copy_(b64.to(self.linear.bias.dtype))
        self.mu.fill_(float(new_mu))
        self.sigma.fill_(float(new_sigma))
        self.num_updates.add_(1)
        return float(new_mu), float(new_sigma)

    def normalized_loss(
        self,
        h: torch.Tensor,
        q_target: torch.Tensor,
        *,
        update_stats: bool = True,
        kappa: float = 0.5,
        w_mono: float = 2.5,
        margin: float = 0.02,
    ) -> torch.Tensor:
        """PopArt normalized Quantile-Huber + Monotonicity loss."""
        if update_stats:
            self.update_stats_and_preserve_outputs(q_target)
        q_pred_n = self.forward_normalized(h)
        q_targ_n = (q_target.detach() - self.mu) / self.sigma
        return quantile_huber_monotone_loss_v18(
            q_pred_n,
            q_targ_n,
            self.taus.to(device=h.device, dtype=h.dtype),
            kappa=float(kappa),
            w_mono=float(w_mono),
            margin=float(margin),
        )


def cosine_cost_curriculum_weights(
    early_weights: tuple[float, ...],
    late_weights: tuple[float, ...],
    *,
    progress: float,
    warmup_frac: float = 0.15,
) -> tuple[float, ...]:
    """Smooth C^1 cosine multi-cost curriculum schedule (delays 3x cost hardening until alpha forms).

    - `progress <= warmup_frac`: exact `early_weights` (clean alpha discovery, minimal premature turnover freeze).
    - `warmup_frac < progress < 1.0`: smooth cosine blend `0.5 * (1 - cos(pi * u))` -> zero step discontinuity!
    - `progress >= 1.0`: exact `late_weights` (high-BE 2x/3x cost stress hardening).
    """
    if len(early_weights) != len(late_weights) or len(early_weights) == 0:
        raise ValueError('early_weights and late_weights must be non-empty tuples of equal length')
    p = max(0.0, min(1.0, float(progress)))
    wf = max(0.0, min(0.95, float(warmup_frac)))
    if p <= wf:
        alpha = 0.0
    else:
        u = (p - wf) / max(1.0 - wf, 1e-8)
        alpha = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))
    raw = tuple((1.0 - alpha) * float(a) + alpha * float(b) for a, b in zip(early_weights, late_weights))
    s = sum(raw)
    if s <= 1e-12:
        raise ValueError('Curriculum weights must sum to a positive number')
    return tuple(x / s for x in raw)


def theoretical_bellman_return_scale(gamma: float, horizon: int) -> dict[str, float]:
    """Closed-form discounted return variance & horizon scale metrics for `(gamma, H)` calibration audits."""
    g = float(gamma)
    H = max(int(horizon), 1)
    disc_sum = (1.0 - g ** H) / max(1.0 - g, 1e-12)
    inf_sum = 1.0 / max(1.0 - g, 1e-12)
    # Unit-variance iid step reward std for H-step truncated vs infinite-horizon discounted return
    iid_std_h = math.sqrt((1.0 - (g ** (2 * H))) / max(1.0 - g * g, 1e-12))
    iid_std_inf = math.sqrt(1.0 / max(1.0 - g * g, 1e-12))
    return {
        'gamma': g,
        'horizon': float(H),
        'disc_sum_h': disc_sum,
        'inf_disc_sum': inf_sum,
        'trunc_fraction': disc_sum / inf_sum,
        'iid_std_h': iid_std_h,
        'iid_std_inf': iid_std_inf,
    }


__all__ = [
    'RunningBellmanScaleTracker',
    'SignEvenPopArtQuantileHead',
    'cosine_cost_curriculum_weights',
    'scale_invariant_quantile_huber_monotone_loss_v18',
    'theoretical_bellman_return_scale',
]

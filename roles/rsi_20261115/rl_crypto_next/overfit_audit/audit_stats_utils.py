"""Shared statistical calibration, finite-sample uncertainty & clean-room provenance helpers
for the Quant Overfitting Audit Suite (`overfit_audit/`).

Strictly read-only / research-and-audit utilities:
- Zero external dependencies beyond Python stdlib + NumPy.
- Exact Phipson-Smyth finite-sample empirical p-values `(k + 1) / (n + 1)` (NEVER reporting `0/n` as `p = 0.0`).
- Exact Clopper-Pearson binomial confidence intervals via exact Binomial CDF inversion (bit-identical across macOS & Linux).
- Clean-room git metadata resolution (safe when `.git` is excluded from isolated Colab bundles).
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

FROZEN_GIT_HEAD_DEFAULT = 'aacb2f9049ceb2a10c4bbbb4f7910e0a1db2b546'
FROZEN_GIT_LOG1_DEFAULT = (
    'aacb2f9049ceb2a10c4bbbb4f7910e0a1db2b546 2026-12-05 15:43:06 +0800 '
    'v0.50: remove generative-AI declaration section per author decision'
)


def phipson_smyth_p(k: int, n: int) -> float:
    """Exact finite-sample empirical p-value `(k + 1) / (n + 1)` (Phipson & Smyth, 2010).

    Never returns 0.0 for finite `n`; e.g., `k=0, n=20` returns `1/21 = 0.047619`.
    """
    n_i = max(int(n), 1)
    k_i = min(max(int(k), 0), n_i)
    return float(k_i + 1) / float(n_i + 1)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(X <= k) for X ~ Binomial(n, p) using log-gamma terms for numerical stability."""
    if p <= 0.0:
        return 1.0 if k >= 0 else 0.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    lg_n = math.lgamma(n + 1)
    lp = math.log(p)
    lq = math.log(1.0 - p)
    total = 0.0
    for i in range(0, k + 1):
        log_pmf = lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        total += math.exp(log_pmf)
    return min(max(total, 0.0), 1.0)


def _binom_sf(k: int, n: int, p: float) -> float:
    """Exact P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lg_n = math.lgamma(n + 1)
    lp = math.log(p)
    lq = math.log(1.0 - p)
    total = 0.0
    for i in range(k, n + 1):
        log_pmf = lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        total += math.exp(log_pmf)
    return min(max(total, 0.0), 1.0)


def _bisect_upper_binom(k: int, n: int, tail_prob: float) -> float:
    """Solve P(Binomial(n, p) <= k) = tail_prob for p in (0, 1]."""
    if k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - (tail_prob ** (1.0 / float(n))))
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > tail_prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bisect_lower_binom(k: int, n: int, tail_prob: float) -> float:
    """Solve P(Binomial(n, p) >= k) = tail_prob for p in [0, 1)."""
    if k <= 0:
        return 0.0
    if k == n:
        return float(tail_prob ** (1.0 / float(n)))
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_sf(k, n, mid) < tail_prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> dict[str, Any]:
    """Exact Clopper-Pearson confidence bounds + Phipson-Smyth empirical p-value for k/n.

    For `k=0, n=20, alpha=0.05`:
    - `p_emp_phipson_smyth = 1/21 = 0.047619`
    - `cp_one_sided_upper = 1 - 0.05^(1/20) = 0.139108` (`13.91%`)
    - `cp_two_sided_ci = [0.0, 0.168433]` (`[0.00%, 16.84%]`)
    """
    n_i = max(int(n), 1)
    k_i = min(max(int(k), 0), n_i)
    one_up = _bisect_upper_binom(k_i, n_i, alpha)
    two_lo = _bisect_lower_binom(k_i, n_i, 0.5 * alpha)
    two_hi = _bisect_upper_binom(k_i, n_i, 0.5 * alpha)
    return {
        'count': k_i,
        'n': n_i,
        'raw_frac': round(float(k_i) / float(n_i), 4),
        'p_emp_phipson_smyth': round(phipson_smyth_p(k_i, n_i), 6),
        'cp95_one_sided_upper': round(float(one_up), 4),
        'cp95_two_sided_ci': [round(float(two_lo), 4), round(float(two_hi), 4)],
    }


def binomial_exceedance_summary(arr: np.ndarray, threshold: float, *, strict: bool = True, alpha: float = 0.05) -> dict[str, Any]:
    """Summarize exceedance counts `arr > threshold` (or `>=`) with finite-sample bounds."""
    x = np.asarray(arr, dtype=np.float64)
    n = int(len(x))
    k = int(np.sum(x > threshold)) if strict else int(np.sum(x >= threshold))
    return exact_clopper_pearson_ci(k, n, alpha=alpha)


def resolve_git_metadata(
    repo_root: Path,
    *,
    fallback_head: str = FROZEN_GIT_HEAD_DEFAULT,
    fallback_log1: str = FROZEN_GIT_LOG1_DEFAULT,
) -> tuple[str, str]:
    """Resolve frozen git HEAD & last commit safely (works in clean-room Colab without `.git`)."""
    env_head = os.environ.get('QUANT_FROZEN_GIT_HEAD', '').strip()
    env_log1 = os.environ.get('QUANT_FROZEN_GIT_LOG1', '').strip()
    if (repo_root / '.git').exists():
        try:
            head = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
            ).strip()
            log1 = subprocess.check_output(
                ['git', 'log', '-1', '--format=%H %ci %s'], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
            ).strip()
            if head:
                return head, (log1 or env_log1 or fallback_log1)
        except Exception:
            pass
    return (env_head or fallback_head), (env_log1 or fallback_log1)


def classify_blind_epistemic_status(ci95_lo: float, ci95_hi: float) -> str:
    """Strict uncertainty-first epistemic status based on 95% confidence interval."""
    if ci95_lo > 0.0:
        return 'BLIND_CI95_ABOVE_ZERO'
    if ci95_hi < 0.0:
        return 'BLIND_CI95_BELOW_ZERO'
    return 'ZERO_EFFECT_NOT_EXCLUDED_95CI'

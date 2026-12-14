"""Overfit Prosecutor 2 — True Blind Lockbox & Unseen-Coin Lie-Detector Audit.

Executes 4 ruthless, ZERO-retuning out-of-distribution tests + 2x2 Controlled Decomposition
+ Signal-Available vs Trade-Execution Time Causality Audit + Frozen SHA-256 Snapshot on the
completely untouched blind lockbox bundles & pre-computed blind V16 weights:
  - Lockbox A: u16 True Forward Blind (2026-09-01..2026-12-11, 102d, BTC -43.5% crash)
  - Lockbox B: Unseen-16 DOUBLE-BLIND (2026-09-01..2026-12-11, 16 brand-new coins x crash)
  - Lockbox C: Unseen-16 Full-Year Live OI/LSR (2025-09-01..2026-09-01, 365d)
  - Lockbox C-pre: Unseen-16 Pre-OI (2024-01-01..2025-09-01, 608d, price+funding only)
  - Lockbox D: Unseen-16 Full 2.67y (2024-01-01..2026-09-01, 974d)

STRICT ONE-WAY ISOLATION:
  - Read-only access to bundles, checkpoints, and frozen opt_lab modules.
  - Writes ONLY inside `roles/rsi_20261115/rl_crypto_next/overfit_audit/`.
  - ZERO RL training, ZERO hyperparameter retuning, exact frozen opt_lab defaults.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit import (
    BLIND_AUDIT_CKPT_DIR,
    BLIND_FORWARD_START,
    BLIND_RESULTS_JSON,
    RAW_U16_EXT_DIR,
    RAW_UNSEEN16_DIR,
    U16_FORWARD_BUNDLE_PATH,
    UNSEEN16_BUNDLE_PATH,
)
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit.run_blind_oos_gpu import (
    eval_blind_weight_matrix,
    load_unseen16_bundle_and_btc_ref,
)
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CorrSqueezeCryptoEnv,
    CryptoEnvConfig,
    CryptoMarketBundle,
    deterministic_rollout_v7_actor,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_invcorr_dd_blend,
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    signal_to_c0_weights,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    V17_NEW_ODD_NAMES,
    causal_even_gate_route_sleeves,
    compute_v17_new_physics_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    apply_causal_garch_dvol_tailcap_overlay,
    apply_coin_risk_parity_pre_deadband,
    build_prereg_40f_strongdd_autohier,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    apply_causal_trade_throttle,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    apply_causal_ema_c0,
    project_exact_c0_bar,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r4 import (
    apply_c0_heavy_side,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    LinearSignOddActor,
)
from roles.rsi_20261115.rl_crypto_next.overfit_audit.audit_stats_utils import (
    classify_blind_epistemic_status,
    resolve_git_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / 'PROSECUTOR_2_BLIND_LIE_DETECTOR.json'

V16_FAM_NAMES: tuple[str, ...] = (
    'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h',
    'V16_Fam2_GrandApex_u16_BasisOnly_24h',
    'V16_Fam3_GrandApex_u16_PriceBasis_Slow36h',
    'V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h',
)

# Exact frozen Opt-07 overlay presets copied verbatim from prereg_meta_opt.py (ZERO retuning!)
OPT07_R3_GARCH_BAL_LOWKURT_KW: dict[str, Any] = dict(
    stagger_bars=2, target_vol_ann=0.095, max_mult=2.4,
    garch_hl=4.0, garch_L=18, garch_mult=1.26, garch_convex_k=0.0,
    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
    cs_r1_thresh=2.6, cs_r1_k=1.4, vol_a_up=0.95, vol_a_dn=0.42,
    derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
)
OPT07_R4_CVXGARCH_TRIPLECROWN_KW: dict[str, Any] = dict(
    stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
    garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
    cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
)
OPT07_R4_CVXGARCH_LOWTO_BAL_KW: dict[str, Any] = dict(
    stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
    garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.4, garch_ratio_th=1.55,
    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
    cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
)

OPT08_NO_PARTCAP_CFG = dataclasses.replace(LOCKED_UNIFORM_R3_CFG, part_cap_aum=0.0)


# ---------------------------------------------------------------------------
# Frozen Snapshot & Helper Utilities
# ---------------------------------------------------------------------------

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def collect_frozen_snapshot() -> dict[str, Any]:
    git_head, _ = resolve_git_metadata(REPO_ROOT)
    tracked_files = [
        U16_FORWARD_BUNDLE_PATH,
        UNSEEN16_BUNDLE_PATH,
        BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz',
        BLIND_RESULTS_JSON,
        *[BLIND_AUDIT_CKPT_DIR / f'{fn}_blind_fwd_oos.npz' for fn in V16_FAM_NAMES],
        BLIND_AUDIT_CKPT_DIR / 'V16_Fam1_unseen16_wf6_oos.npz',
        *[NEXT_CKPT_ROOT / 'v16' / f'{fn}_oos.npz' for fn in V16_FAM_NAMES],
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/blind_oos_audit/run_blind_oos_gpu.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/forensics.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent02_mode_a_v2/mode_a_v2.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v17_physics_features.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/eval_harness.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/prereg_meta_opt.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/execution_opt.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/mech_audit_r2.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/mech_audit_r4.py',
        REPO_ROOT / 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/mech_audit_r5.py',
    ]
    hashes = {
        str(p.relative_to(REPO_ROOT)): _file_sha256(p)
        for p in tracked_files if p.is_file()
    }
    blind_1h_files = sorted(str(p.relative_to(REPO_ROOT)) for p in BLIND_AUDIT_CKPT_DIR.glob('*1h*.npz'))
    return {
        'git_head': git_head,
        'audit_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'blind_1h_bundles_present': blind_1h_files,
        'scope_note_1h': (
            'ZERO 1h blind bundles exist in checkpoints/rl_crypto_next/blind_oos_audit/. '
            'Therefore 1h overlays (Opt-02 v2.2 1h Brake, Opt-08 1h PreFund/TWAP) are strictly UNTESTED on blind lockboxes; '
            'all blind tests here audit exact 4h frozen modules (Opt-03, Opt-07, Opt-08 4h LOCKED_UNIFORM_R3_CFG, Opt-09).'
        ),
        'sha256': hashes,
    }


def _bar_1x_net_returns(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str,
    end: str,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> np.ndarray:
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    return (
        np.sum(we * r_oos - we * f_oos, axis=1)
        - float(fee_rate) * np.sum(dw, axis=1)
        - float(impact_coef) * np.sum(sig_oos * (dw ** 1.5), axis=1)
    )


def _fast_sr_1x_2x(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str,
    end: str,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> tuple[float, float]:
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    cost = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef) * np.sum(sig_oos * (dw ** 1.5), axis=1)
    ann = math.sqrt(float(BARS_PER_YEAR))

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
        return round(float(np.mean(x) / sd * ann), 3) if sd > 1e-12 else 0.0

    return _sr(gross - cost), _sr(gross - 2.0 * cost)


def _kurtosis_stats(nr: np.ndarray) -> dict[str, float]:
    x = np.asarray(nr, dtype=np.float64)
    sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
    if sd <= 1e-12:
        return {'pK4h': 3.0, 'exK4h': 0.0, 'skew4h': 0.0, 'max_abs_z4h': 0.0}
    z = (x - float(np.mean(x))) / sd
    pk = float(np.mean(z ** 4))
    return {
        'pK4h': round(pk, 2),
        'exK4h': round(pk - 3.0, 2),
        'skew4h': round(float(np.mean(z ** 3)), 3),
        'max_abs_z4h': round(float(np.max(np.abs(z))), 2),
    }


def _paired_boot_delta(
    nr_cand: np.ndarray,
    nr_base: np.ndarray,
    *,
    block_len: int = 42,
    n_boot: int = 1000,
    seed: int = 202699,
) -> dict[str, float]:
    a = np.asarray(nr_cand, dtype=np.float64)
    b = np.asarray(nr_base, dtype=np.float64)
    T = len(a)
    if T < 12:
        return {'delta_sr_1x': 0.0, 'p_beats_base': 0.5, 'ci95_lo': 0.0, 'ci95_hi': 0.0}
    ann = math.sqrt(float(BARS_PER_YEAR))

    def _sr(x: np.ndarray) -> float:
        s = float(np.std(x, ddof=1))
        return float(np.mean(x) / s * ann) if s > 1e-12 else 0.0

    pt_delta = _sr(a) - _sr(b)
    blk = min(max(int(block_len), 1), T)
    nb = int(math.ceil(float(T) / float(blk)))
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, T, size=(int(n_boot), nb))
    offs = np.arange(blk, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offs).reshape(int(n_boot), nb * blk)[:, :T] % T
    sa = a[idx]
    sb = b[idx]
    sra = np.where(np.std(sa, axis=1, ddof=1) > 1e-12, np.mean(sa, axis=1) / np.maximum(np.std(sa, axis=1, ddof=1), 1e-12) * ann, 0.0)
    srb = np.where(np.std(sb, axis=1, ddof=1) > 1e-12, np.mean(sb, axis=1) / np.maximum(np.std(sb, axis=1, ddof=1), 1e-12) * ann, 0.0)
    diff = sra - srb
    lo, hi = np.percentile(diff, [2.5, 97.5])
    nb_int = int(n_boot)
    k_beats = int(np.sum(diff > 0.0))
    pos_frac = round(float(k_beats) / float(nb_int), 4)
    return {
        'delta_sr_1x': round(float(pt_delta), 4),
        'ci95_lo': round(float(lo), 4),
        'ci95_hi': round(float(hi), 4),
        'delta_ci95_includes_zero': bool(float(lo) <= 0.0 <= float(hi)),
        'boot_pos_diff_frac': pos_frac,
        'p_beats_base': pos_frac,
        'n_boot': nb_int,
        'count_pos_diff': k_beats,
        'method_note': (
            'Paired 42-bar circular block bootstrap on observed sample: report delta_sr_1x and [ci95_lo, ci95_hi] '
            'as primary uncertainty estimate. boot_pos_diff_frac (= legacy p_beats_base) is ONLY the resample '
            'fraction with diff > 0 and is NOT a null-imposed permutation/hypothesis-test p-value.'
        ),
    }


def eval_pack(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str,
    end: str,
    btc_ret_override: np.ndarray | None = None,
    pre_oos_start: str | None = '2024-01-01',
    ref_nr_for_delta: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    m = eval_blind_weight_matrix(
        bundle,
        weights_4h,
        start=start,
        end=end,
        pre_oos_start=pre_oos_start,
        btc_ret_override=btc_ret_override,
    )
    nr = _bar_1x_net_returns(bundle, weights_4h, start=start, end=end)
    k = _kurtosis_stats(nr)
    c1, c2 = m['cost1'], m['cost2']
    sb, ra = m['stress_and_breadth'], m['risk_and_bias_audit']
    ci1 = m['block_bootstrap_42b_ci95']['cost1_sr4h']
    ci2 = m['block_bootstrap_42b_ci95']['cost2_sr4h']
    mdd_abs = abs(float(c1['mdd_pct']))
    calmar = round(float(c1['ann_ret_pct']) / max(mdd_abs, 1e-6), 2) if mdd_abs > 1e-4 else 0.0

    ci1_lo = round(float(ci1['ci95_lo']), 2)
    ci1_hi = round(float(ci1['ci95_hi']), 2)
    ci2_lo = round(float(ci2['ci95_lo']), 2)
    ci2_hi = round(float(ci2['ci95_hi']), 2)

    rec: dict[str, Any] = {
        'sr_0x': round(float(sb['sharpe_4h_0x']), 3),
        'sr_1x': round(float(c1['sharpe_4h']), 3),
        'sr_2x': round(float(c2['sharpe_4h']), 3),
        'sr_3x': round(float(sb['sharpe_4h_3x']), 3),
        'be_x': round(float(sb['break_even_x']), 2),
        'ci95_1x': [ci1_lo, ci1_hi],
        'p_gt_0_1x': round(float(ci1['prob_gt_0']), 4),
        'zero_effect_not_excluded_1x_95ci': bool(ci1_lo <= 0.0 <= ci1_hi),
        'epistemic_status_1x': classify_blind_epistemic_status(ci1_lo, ci1_hi),
        'ci95_2x': [ci2_lo, ci2_hi],
        'p_gt_0_2x': round(float(ci2['prob_gt_0']), 4),
        'zero_effect_not_excluded_2x_95ci': bool(ci2_lo <= 0.0 <= ci2_hi),
        'epistemic_status_2x': classify_blind_epistemic_status(ci2_lo, ci2_hi),
        'tot_ret_pct': round(float(c1['tot_ret_pct']), 2),
        'ann_ret_pct': round(float(c1['ann_ret_pct']), 2),
        'ann_vol_pct': round(float(c1['ann_vol_pct']), 2),
        'mdd_pct': round(float(c1['mdd_pct']), 2),
        'calmar': calmar,
        'to_yr': round(float(c1['ann_turnover_x']), 1),
        'beta_btc': round(float(c1['beta_btc']), 3),
        'pos_coins': int(sb['pos_coins']),
        'total_coins': int(sb['total_coins']),
        'max_net': round(float(ra['max_abs_net']), 4),
        'mean_gross': round(float(ra['mean_gross']), 4),
        'max_gross': round(float(ra['max_gross']), 4),
        'pK4h': k['pK4h'],
        'exK4h': k['exK4h'],
        'skew4h': k['skew4h'],
        'bars_4h': int(m['window']['bars_4h']),
    }
    if ref_nr_for_delta is not None and len(ref_nr_for_delta) == len(nr):
        sd_a = float(np.std(nr))
        sd_b = float(np.std(ref_nr_for_delta))
        corr = float(np.corrcoef(nr, ref_nr_for_delta)[0, 1]) if (sd_a > 1e-12 and sd_b > 1e-12) else 0.0
        rec['corr_vs_ref'] = round(corr, 4)
        rec['delta_vs_ref'] = _paired_boot_delta(nr, ref_nr_for_delta)
    return rec, nr


def _fmt_row(name: str, r: dict[str, Any]) -> str:
    ci = r['ci95_1x']
    d_s = ''
    if 'delta_vs_ref' in r:
        d = r['delta_vs_ref']
        d_s = f" | dSR={d['delta_sr_1x']:+.2f}(P={d['p_beats_base']*100:4.1f}%) r={r['corr_vs_ref']:+.2f}"
    return (
        f"  {name:44s} 0x={r['sr_0x']:+.2f} 1x={r['sr_1x']:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] "
        f"2x={r['sr_2x']:+.2f} 3x={r['sr_3x']:+.2f} Ret={r['tot_ret_pct']:+6.2f}% "
        f"MDD={r['mdd_pct']:+6.2f}% Calm={r['calmar']:+5.2f} TO={r['to_yr']:5.1f}x "
        f"beta={r['beta_btc']:+.2f} pos={r['pos_coins']:2d}/{r['total_coins']} "
        f"MaxNet={r['max_net']:.4f} pK4={r['pK4h']:5.1f}{d_s}"
    )


def compute_2x2_decomp(
    base: dict[str, Any],
    exec_only: dict[str, Any],
    risk_only: dict[str, Any],
    combined: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    """Exact 2x2 controlled decomposition on identical bars & cost basis (0x/1x/2x/3x)."""
    decomp: dict[str, Any] = {'label': label}
    for lvl in ('0x', '1x', '2x', '3x'):
        k = f'sr_{lvl}'
        b, e, r, c = base[k], exec_only[k], risk_only[k], combined[k]
        d_e = round(e - b, 4)
        d_r = round(r - b, 4)
        d_c = round(c - b, 4)
        inter = round(d_c - d_e - d_r, 4)
        decomp[f'cost_{lvl}'] = {
            'baseline': b,
            'exec_only': e,
            'risk_only': r,
            'combined': c,
            'delta_exec': d_e,
            'delta_risk': d_r,
            'delta_combined': d_c,
            'interaction_I': inter,
        }
    decomp['to_yr'] = {
        'baseline': base['to_yr'],
        'exec_only': exec_only['to_yr'],
        'risk_only': risk_only['to_yr'],
        'combined': combined['to_yr'],
    }
    decomp['pK4h'] = {
        'baseline': base['pK4h'],
        'exec_only': exec_only['pK4h'],
        'risk_only': risk_only['pK4h'],
        'combined': combined['pK4h'],
    }
    decomp['mdd_pct'] = {
        'baseline': base['mdd_pct'],
        'exec_only': exec_only['mdd_pct'],
        'risk_only': risk_only['mdd_pct'],
        'combined': combined['mdd_pct'],
    }
    return decomp


def apply_causal_ema_c0_clean_init(
    w_full: np.ndarray,
    alive: np.ndarray,
    *,
    ema_alpha: float = 0.25,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
) -> np.ndarray:
    T, N = w_full.shape
    out = np.zeros((T, N), dtype=np.float64)
    prev = np.zeros(N, dtype=np.float64)
    has_init = False
    a = float(ema_alpha)
    for t in range(T):
        wt = np.asarray(w_full[t], dtype=np.float64)
        if not np.any(np.abs(wt) > 1e-12):
            out[t] = 0.0
            prev[:] = 0.0
            has_init = False
            continue
        if not has_init:
            raw = wt
            has_init = True
        else:
            raw = a * wt + (1.0 - a) * prev
        cur = project_exact_c0_bar(raw, alive[t], max_coin=max_coin, max_gross=max_gross)
        out[t] = cur
        prev = cur
    return out


def rollout_zero_param_linear_continuous(
    bundle: CryptoMarketBundle,
    coef_40: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str,
    scale: float = 1.5,
) -> np.ndarray:
    env = CorrSqueezeCryptoEnv(bundle, env_cfg=CryptoEnvConfig(max_net=0.05), device='cpu')
    actor = LinearSignOddActor(coef_40, scale=scale)
    s_idx = int(bundle.timestamps.searchsorted(pd.Timestamp(start), side='left'))
    e_idx = int(bundle.timestamps.searchsorted(pd.Timestamp(end), side='left'))
    seg_start = max(s_idx - 1, 0)
    w_seg, _ = deterministic_rollout_v7_actor(env, actor, seg_start, e_idx, init_bar_offset=seg_start)
    w_full = np.zeros((bundle.ret1.shape[0], bundle.ret1.shape[1]), dtype=np.float32)
    w_full[seg_start:e_idx] = w_seg.astype(np.float32)
    return w_full


def run_signal_vs_execution_alignment_audit(
    u16: CryptoMarketBundle,
    unseen: CryptoMarketBundle,
    w_u16_cold: np.ndarray,
    w_u16_warm: np.ndarray,
    qv_u16: np.ndarray,
) -> dict[str, Any]:
    """Programmatically verify signal-ready time, execution time, return accrual, PURGE=42,
    and exact 0.00e+00 causal prefix invariance across the 2026-09-01 blind boundary."""
    ts_u16 = u16.timestamps
    cut = int(ts_u16.searchsorted(pd.Timestamp(BLIND_FORWARD_START), side='left'))

    # Read exact purge & train/val/test boundaries from blind checkpoint metadata
    with np.load(BLIND_AUDIT_CKPT_DIR / f'{V16_FAM_NAMES[0]}_blind_fwd_oos.npz', allow_pickle=False) as zb:
        meta = json.loads(str(zb['meta']))
    fs = meta['signature']['fwd_split']

    # Corrupt everything >= cut (2026-09-01) by 10x and test strict prefix invariance (< cut)
    u16_corrupt = copy.deepcopy(u16)
    u16_corrupt.X_odd[cut:] *= 10.0
    u16_corrupt.X_even[cut:] *= 10.0
    u16_corrupt.ret1[cut:] *= 10.0
    u16_corrupt.funding[cut:] *= 10.0
    u16_corrupt.vol_ref[cut:] *= 10.0
    u16_corrupt.v6[cut:] *= 10.0
    u16_corrupt.cov_shrunk[cut:] *= 10.0
    qv_corrupt = qv_u16.copy()
    qv_corrupt[cut:] *= 10.0

    # 1. Opt-03 prefix causality on u16_4h_blind_forward_202612
    do_a, _ = compute_v17_new_physics_panels(u16)
    do_b, _ = compute_v17_new_physics_panels(u16_corrupt)
    err_opt03 = float(np.max(np.abs(do_a[:cut] - do_b[:cut])))

    # 2. Opt-07 RP50 + CvxGARCH prefix causality
    rp_a = apply_coin_risk_parity_pre_deadband(u16, w_u16_warm, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    rp_b = apply_coin_risk_parity_pre_deadband(u16_corrupt, w_u16_warm, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    err_rp50 = float(np.max(np.abs(rp_a[:cut] - rp_b[:cut])))

    cvx_a = apply_causal_garch_dvol_tailcap_overlay(u16, rp_a, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    cvx_b = apply_causal_garch_dvol_tailcap_overlay(u16_corrupt, rp_b, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    err_cvx = float(np.max(np.abs(cvx_a[:cut] - cvx_b[:cut])))

    # 3. Opt-08 LOCKED_UNIFORM_R3_CFG prefix causality
    o8_a = apply_causal_trade_throttle(u16, w_u16_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    o8_b = apply_causal_trade_throttle(u16_corrupt, w_u16_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_corrupt)
    err_opt08 = float(np.max(np.abs(o8_a[:cut] - o8_b[:cut])))

    # 4. PreStagV6 prefix causality
    ps_a = apply_causal_prestagger_v6_volceil_v2(u16, w_u16_warm, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    ps_b = apply_causal_prestagger_v6_volceil_v2(u16_corrupt, w_u16_warm, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    err_ps = float(np.max(np.abs(ps_a[:cut] - ps_b[:cut])))

    return {
        'bar_indexing_contract': {
            'decision_bar_idx': 'oix[k] - 1 (open = ts[t-1], close = ts[t])',
            't_signal_ready': 'ts[t] (= bar close of oix[k]-1; all features X_odd/X_even/vol_ref/v6/cov_shrunk use strictly <= ts[t-1] close)',
            't_trade_exec': 'ts[t] (= open of oix[k]; executed weight we[k] = weights_4h[oix[k] - 1])',
            't_return_accrued': 'ts[t] + 4h (= close of oix[k]; return = ret1[oix[k]] - funding[oix[k]] - cost(|we[k] - we[k-1]|))',
            'cold_first_active_exec_bar': {
                'w_at_prev_idx_0_abs_sum': round(float(np.sum(np.abs(w_u16_cold[cut - 1]))), 8),
                'w_at_oix_0_abs_sum': round(float(np.sum(np.abs(w_u16_cold[cut]))), 8),
                'note': 'Cold-start checkpoints have weights_4h[12413]==0, so bar 0 (2026-09-01 00:00) is flat and first non-zero trade executes at 2026-09-01 04:00 UTC.',
            },
            'warm_first_active_exec_bar': {
                'w_at_prev_idx_0_abs_sum': round(float(np.sum(np.abs(w_u16_warm[cut - 1]))), 8),
                'note': 'Warm-stitched checkpoints carry strictly causal pre-2026-09-01 OOS weights at index 12413 (2026-08-31 20:00 close), executing seamlessly at 2026-09-01 00:00 UTC with ZERO post-Sep-1 leakage.',
            },
        },
        'double_purge_verification': {
            'train_end_idx': int(fs['train_end']),
            'train_end_utc': str(ts_u16[int(fs['train_end']) - 1]),
            'purge1_bars': int(fs['val_start']) - int(fs['train_end']),
            'val_start_utc': str(ts_u16[int(fs['val_start'])]),
            'val_end_utc': str(ts_u16[int(fs['val_end']) - 1]),
            'purge2_bars': int(fs['test_start']) - int(fs['val_end']),
            'test_start_utc': str(ts_u16[int(fs['test_start'])]),
            'test_end_utc': str(ts_u16[int(fs['test_end']) - 1]),
            'assert_purge_42_both': (int(fs['val_start']) - int(fs['train_end']) == 42) and (int(fs['test_start']) - int(fs['val_end']) == 42),
        },
        'prefix_causality_corrupt_post_20260901_10x': {
            'cut_idx': cut,
            'cut_utc': str(ts_u16[cut]),
            'opt03_v17_physics_max_abs_err': err_opt03,
            'opt07_rp50_max_abs_err': err_rp50,
            'opt07_cvxgarch_max_abs_err': err_cvx,
            'opt08_locked_uniform_r3_max_abs_err': err_opt08,
            'prestagger_v6_max_abs_err': err_ps,
            'all_exact_zero': max(err_opt03, err_rp50, err_cvx, err_opt08, err_ps) == 0.0,
        },
        'unseen16_zero_coin_overlap': {
            'n_overlap_with_u16': len(set(unseen.symbols) & set(u16.symbols)),
            'unseen16_symbols': list(unseen.symbols),
            'btc_ref_mode': 'external_read_only_btc_ref_ret1_never_traded',
        },
    }


# ---------------------------------------------------------------------------
# Main Audit Orchestrator
# ---------------------------------------------------------------------------

def main() -> dict[str, Any]:
    t0 = time.perf_counter()
    print('=== OVERFIT PROSECUTOR 2: TRUE BLIND LOCKBOX & UNSEEN-COIN LIE-DETECTOR ===', flush=True)

    snapshot = collect_frozen_snapshot()
    print(f"Frozen Snapshot: GIT_HEAD={snapshot['git_head'][:12]} | files hashed={len(snapshot['sha256'])} | blind_1h={snapshot['blind_1h_bundles_present']}", flush=True)

    # 1. Load blind bundles + real Binance 4h quote volume
    u16 = load_crypto_bundle(cache_path=U16_FORWARD_BUNDLE_PATH)
    unseen, unseen_btc_ref = load_unseen16_bundle_and_btc_ref(UNSEEN16_BUNDLE_PATH)
    unseen_with_btcref = copy.copy(unseen)
    try:
        object.__setattr__(unseen_with_btcref, 'btc_ref_ret1', unseen_btc_ref)
    except Exception:
        pass

    end_u16 = (u16.timestamps[-1] + pd.Timedelta(hours=4)).strftime('%Y-%m-%d %H:%M:%S')
    end_un = (unseen.timestamps[-1] + pd.Timedelta(hours=4)).strftime('%Y-%m-%d %H:%M:%S')
    assert end_u16 == end_un, (end_u16, end_un)

    print('Loading real Binance 4h quote_vol for Opt-08 LOCKED_UNIFORM_R3_CFG...', flush=True)
    qv_u16 = load_causal_4h_quote_vol(u16, data_dir=RAW_U16_EXT_DIR, end_exclusive='2026-12-12')
    qv_un = load_causal_4h_quote_vol(unseen, data_dir=RAW_UNSEEN16_DIR, end_exclusive='2026-12-12')
    print(f'Loaded quote_vol in {time.perf_counter()-t0:.1f}s', flush=True)

    # 2. Load ALL pre-computed blind V16 weights + pre-Sep-1 u16 OOS weights for warm stitching
    v16_pre_dir = NEXT_CKPT_ROOT / 'v16'
    u16_vg_cold, u16_eq_cold, u16_sh_cold = {}, {}, {}
    u16_vg_warm, u16_eq_warm, u16_sh_warm = {}, {}, {}
    un_vg_cold, un_eq_cold, un_sh_cold = {}, {}, {}

    for fn in V16_FAM_NAMES:
        with np.load(BLIND_AUDIT_CKPT_DIR / f'{fn}_blind_fwd_oos.npz', allow_pickle=False) as zb:
            w_u16_vg = np.asarray(zb['u16_val_gated_weights'], dtype=np.float32)
            w_u16_sw = np.asarray(zb['u16_seed_weights'], dtype=np.float32)
            w_un_vg = np.asarray(zb['unseen_val_gated_weights'], dtype=np.float32)
            w_un_sw = np.asarray(zb['unseen_seed_weights'], dtype=np.float32)
        w_u16_eq = np.mean(w_u16_sw, axis=0).astype(np.float32)
        w_un_eq = np.mean(w_un_sw, axis=0).astype(np.float32)
        u16_vg_cold[fn] = w_u16_vg
        u16_eq_cold[fn] = w_u16_eq
        u16_sh_cold[fn] = (0.5 * w_u16_eq + 0.5 * w_u16_vg).astype(np.float32)
        un_vg_cold[fn] = w_un_vg
        un_eq_cold[fn] = w_un_eq
        un_sh_cold[fn] = (0.5 * w_un_eq + 0.5 * w_un_vg).astype(np.float32)

        with np.load(v16_pre_dir / f'{fn}_oos.npz', allow_pickle=False) as zp:
            wp_vg = np.asarray(zp['val_gated_weights'], dtype=np.float32)
            wp_sw = np.asarray(zp['seed_weights'], dtype=np.float32)
        wp_eq = np.mean(wp_sw, axis=0).astype(np.float32)
        n_pre = len(wp_vg)
        assert n_pre == int(u16.timestamps.searchsorted(pd.Timestamp(BLIND_FORWARD_START), side='left'))
        ww_vg = w_u16_vg.copy(); ww_vg[:n_pre] = wp_vg
        ww_eq = w_u16_eq.copy(); ww_eq[:n_pre] = wp_eq
        u16_vg_warm[fn] = ww_vg
        u16_eq_warm[fn] = ww_eq
        u16_sh_warm[fn] = (0.5 * ww_eq + 0.5 * ww_vg).astype(np.float32)

    with np.load(BLIND_AUDIT_CKPT_DIR / 'V16_Fam1_unseen16_wf6_oos.npz', allow_pickle=False) as zwf:
        wf6_sw = np.asarray(zwf['unseen_seed_weights'], dtype=np.float32)
        wf6_vg = np.asarray(zwf['unseen_val_gated_weights'], dtype=np.float32)
    wf6_eq = np.mean(wf6_sw, axis=0).astype(np.float32)
    wf6_sh = (0.5 * wf6_eq + 0.5 * wf6_vg).astype(np.float32)

    un_sep1 = int(unseen.timestamps.searchsorted(pd.Timestamp(BLIND_FORWARD_START), side='left'))
    un_fam1_vg_warm = un_vg_cold[V16_FAM_NAMES[0]].copy()
    un_fam1_vg_warm[:un_sep1] = wf6_vg[:un_sep1]

    w_u16_raw_cold = np.mean(list(u16_vg_cold.values()), axis=0).astype(np.float32)
    w_u16_raw_warm = np.mean(list(u16_vg_warm.values()), axis=0).astype(np.float32)
    w_un_raw_cold = np.mean(list(un_vg_cold.values()), axis=0).astype(np.float32)

    # Programmatic Signal-Available vs Trade-Execution Time + Causality Audit
    print('\n=== SIGNAL-AVAILABLE vs TRADE-EXECUTION TIME & CAUSALITY AUDIT ===', flush=True)
    alignment_audit = run_signal_vs_execution_alignment_audit(u16, unseen, w_u16_raw_cold, w_u16_raw_warm, qv_u16)
    print(f"  Double-purge=42 verified: {alignment_audit['double_purge_verification']['assert_purge_42_both']} | 10x post-Sep1 corrupt prefix err all_zero: {alignment_audit['prefix_causality_corrupt_post_20260901_10x']['all_exact_zero']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    ref_A_rec, ref_A_nr = eval_pack(u16, w_u16_raw_cold, start=BLIND_FORWARD_START, end=end_u16, pre_oos_start=BLIND_FORWARD_START)
    ref_B_rec, ref_B_nr = eval_pack(unseen, w_un_raw_cold, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, pre_oos_start=BLIND_FORWARD_START)
    ref_C_rec, ref_C_nr = eval_pack(unseen, wf6_vg, start='2025-09-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, pre_oos_start='2024-01-01')
    ref_Cpre_rec, _ = eval_pack(unseen, wf6_vg, start='2024-01-01', end='2025-09-01', btc_ret_override=unseen_btc_ref, pre_oos_start='2024-01-01')
    ref_D_rec, ref_D_nr = eval_pack(unseen, wf6_vg, start='2024-01-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, pre_oos_start='2024-01-01')

    print(f"[Baseline Check] A={ref_A_rec['sr_1x']:+.2f} | B={ref_B_rec['sr_1x']:+.2f} | C={ref_C_rec['sr_1x']:+.2f} | Cpre={ref_Cpre_rec['sr_1x']:+.2f} | D={ref_D_rec['sr_1x']:+.2f}", flush=True)

    # =========================================================================
    # TEST 1: Opt-03 Pure-Physics Zero-RL Laws (v17_physics_features.py v4) COLD
    # =========================================================================
    print(f'\n=== TEST 1: Opt-03 Pure-Physics Zero-RL Laws (t={time.perf_counter()-t0:.1f}s) ===', flush=True)
    d_odd_u16, d_even_u16 = compute_v17_new_physics_panels(u16)
    d_odd_un, d_even_un = compute_v17_new_physics_panels(unseen_with_btcref)

    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    sig_u16 = {
        'Opt03_13Law_Core': np.mean(d_odd_u16, axis=-1),
        'Opt03_NonBas7': np.mean(d_odd_u16[:, :, nb7_idx], axis=-1),
        'Opt03_Basis4': np.mean(d_odd_u16[:, :, :4], axis=-1),
    }
    sig_u16['Opt03_Static50'] = 0.5 * sig_u16['Opt03_Basis4'] + 0.5 * sig_u16['Opt03_NonBas7']
    r_sig_u16, r_mult_u16 = causal_even_gate_route_sleeves(d_odd_u16, d_even_u16, u16.alive)
    sig_u16['Opt03_EvenGateRouted'] = r_sig_u16 * r_mult_u16

    sig_un = {
        'Opt03_13Law_Core': np.mean(d_odd_un, axis=-1),
        'Opt03_NonBas7': np.mean(d_odd_un[:, :, nb7_idx], axis=-1),
        'Opt03_Basis4': np.mean(d_odd_un[:, :, :4], axis=-1),
    }
    sig_un['Opt03_Static50'] = 0.5 * sig_un['Opt03_Basis4'] + 0.5 * sig_un['Opt03_NonBas7']
    r_sig_un, r_mult_un = causal_even_gate_route_sleeves(d_odd_un, d_even_un, unseen.alive)
    sig_un['Opt03_EvenGateRouted'] = r_sig_un * r_mult_un

    w_opt03_u16, w_opt03_un = {}, {}
    for sname in ('Opt03_13Law_Core', 'Opt03_NonBas7', 'Opt03_Basis4', 'Opt03_Static50', 'Opt03_EvenGateRouted'):
        for cad_lbl, reb in (('24h', 6), ('48h', 12)):
            if sname in ('Opt03_Basis4', 'Opt03_EvenGateRouted') and cad_lbl == '48h':
                continue
            w_opt03_u16[f'{sname}_{cad_lbl}'] = signal_to_c0_weights(u16, sig_u16[sname], start='2024-01-01', end=end_u16, rebalance_bars=reb)
            w_opt03_un[f'{sname}_{cad_lbl}'] = signal_to_c0_weights(unseen, sig_un[sname], start='2024-01-01', end=end_un, rebalance_bars=reb)

    test1_u16_dev_sanity: dict[str, Any] = {}
    for k in ('Opt03_13Law_Core_24h', 'Opt03_13Law_Core_48h', 'Opt03_NonBas7_24h', 'Opt03_NonBas7_48h'):
        test1_u16_dev_sanity[k], _ = eval_pack(u16, w_opt03_u16[k], start='2024-01-01', end='2026-09-01')

    def _opt03_blends(w_v16: np.ndarray, w_nb24: np.ndarray, w_nb48: np.ndarray, alive: np.ndarray) -> dict[str, np.ndarray]:
        return {
            'Blend_80V16_20NB7_VolMatch_24h': apply_c0_heavy_side(0.80 * w_v16 + 0.20 * 0.35 * w_nb24, alive, max_net=0.05).astype(np.float32),
            'Blend_80V16_20NB7_VolMatch_48h': apply_c0_heavy_side(0.80 * w_v16 + 0.20 * 0.35 * w_nb48, alive, max_net=0.05).astype(np.float32),
            'Blend_85V16_15NB7_Opt03R4_24h': apply_c0_heavy_side(0.85 * w_v16 + 0.15 * 0.35 * w_nb24, alive, max_net=0.05).astype(np.float32),
            'Blend_80V16_20NB7_RawUnscaled_24h': apply_c0_heavy_side(0.80 * w_v16 + 0.20 * w_nb24, alive, max_net=0.05).astype(np.float32),
        }

    t1_res: dict[str, dict[str, Any]] = {
        'u16_dev_2024_2026_sanity': test1_u16_dev_sanity,
        'lockbox_A_u16_fwd': {'V16_Blind_Raw_Ref': ref_A_rec},
        'lockbox_B_unseen16_fwd': {'V16_Blind_Raw_Ref': ref_B_rec},
        'lockbox_C_unseen16_25_26': {'V16_Fam1_ZeroShot_Ref': ref_C_rec},
        'lockbox_Cpre_unseen16_24_25': {'V16_Fam1_ZeroShot_Ref': ref_Cpre_rec},
        'lockbox_D_unseen16_24_26': {'V16_Fam1_ZeroShot_Ref': ref_D_rec},
    }

    for k, wm in w_opt03_u16.items():
        t1_res['lockbox_A_u16_fwd'][k], _ = eval_pack(u16, wm, start=BLIND_FORWARD_START, end=end_u16, ref_nr_for_delta=ref_A_nr)
    for k, wm in _opt03_blends(w_u16_raw_cold, w_opt03_u16['Opt03_NonBas7_24h'], w_opt03_u16['Opt03_NonBas7_48h'], u16.alive).items():
        t1_res['lockbox_A_u16_fwd'][k], _ = eval_pack(u16, wm, start=BLIND_FORWARD_START, end=end_u16, ref_nr_for_delta=ref_A_nr)

    for k, wm in w_opt03_un.items():
        t1_res['lockbox_B_unseen16_fwd'][k], _ = eval_pack(unseen, wm, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_B_nr)
        t1_res['lockbox_C_unseen16_25_26'][k], _ = eval_pack(unseen, wm, start='2025-09-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_C_nr)
        t1_res['lockbox_Cpre_unseen16_24_25'][k], _ = eval_pack(unseen, wm, start='2024-01-01', end='2025-09-01', btc_ret_override=unseen_btc_ref)
        t1_res['lockbox_D_unseen16_24_26'][k], _ = eval_pack(unseen, wm, start='2024-01-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_D_nr)

    for k, wm in _opt03_blends(w_un_raw_cold, w_opt03_un['Opt03_NonBas7_24h'], w_opt03_un['Opt03_NonBas7_48h'], unseen.alive).items():
        t1_res['lockbox_B_unseen16_fwd'][k], _ = eval_pack(unseen, wm, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_B_nr)
    for k, wm in _opt03_blends(wf6_vg, w_opt03_un['Opt03_NonBas7_24h'], w_opt03_un['Opt03_NonBas7_48h'], unseen.alive).items():
        t1_res['lockbox_C_unseen16_25_26'][k], _ = eval_pack(unseen, wm, start='2025-09-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_C_nr)
        t1_res['lockbox_Cpre_unseen16_24_25'][k], _ = eval_pack(unseen, wm, start='2024-01-01', end='2025-09-01', btc_ret_override=unseen_btc_ref)
        t1_res['lockbox_D_unseen16_24_26'][k], _ = eval_pack(unseen, wm, start='2024-01-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_D_nr)

    # Individual 13 V17 Laws Audit (24h) across ALL Lockboxes
    indiv_laws: dict[str, dict[str, Any]] = {}
    for li, lname in enumerate(V17_NEW_ODD_NAMES):
        w_l_u16 = signal_to_c0_weights(u16, d_odd_u16[:, :, li], start='2024-01-01', end=end_u16, rebalance_bars=6)
        w_l_un = signal_to_c0_weights(unseen, d_odd_un[:, :, li], start='2024-01-01', end=end_un, rebalance_bars=6)
        dev_1x, _ = _fast_sr_1x_2x(u16, w_l_u16, start='2024-01-01', end='2026-09-01')
        A_1x, A_2x = _fast_sr_1x_2x(u16, w_l_u16, start=BLIND_FORWARD_START, end=end_u16)
        B_1x, B_2x = _fast_sr_1x_2x(unseen, w_l_un, start=BLIND_FORWARD_START, end=end_un)
        C_1x, C_2x = _fast_sr_1x_2x(unseen, w_l_un, start='2025-09-01', end='2026-09-01')
        Cp_1x, _ = _fast_sr_1x_2x(unseen, w_l_un, start='2024-01-01', end='2025-09-01')
        D_1x, D_2x = _fast_sr_1x_2x(unseen, w_l_un, start='2024-01-01', end='2026-09-01')
        indiv_laws[f'ch{54+li}_{lname}'] = {
            'is_nonbas7': li in nb7_idx,
            'u16_dev_1x': dev_1x,
            'A_u16_fwd_1x': A_1x, 'A_2x': A_2x,
            'B_un16_fwd_1x': B_1x, 'B_2x': B_2x,
            'C_un16_25_26_1x': C_1x, 'C_2x': C_2x,
            'Cpre_un16_24_25_1x': Cp_1x,
            'D_un16_24_26_1x': D_1x, 'D_2x': D_2x,
        }
    t1_res['individual_13_laws_24h'] = indiv_laws

    for lb in ('u16_dev_2024_2026_sanity', 'lockbox_A_u16_fwd', 'lockbox_B_unseen16_fwd', 'lockbox_C_unseen16_25_26', 'lockbox_Cpre_unseen16_24_25', 'lockbox_D_unseen16_24_26'):
        print(f'\n  --- Test 1 [{lb}] ---', flush=True)
        for k, v in t1_res[lb].items():
            print(_fmt_row(k, v), flush=True)
    print('\n  --- Test 1 Individual 13 V17 Laws (1x SR) ---', flush=True)
    for k, v in indiv_laws.items():
        tag = '[NB7]' if v['is_nonbas7'] else '[BAS]'
        print(f"  {tag} {k:34s} | dev={v['u16_dev_1x']:+.2f} | A={v['A_u16_fwd_1x']:+.2f} | B={v['B_un16_fwd_1x']:+.2f} | C={v['C_un16_25_26_1x']:+.2f} | Cpre={v['Cpre_un16_24_25_1x']:+.2f} | D={v['D_un16_24_26_1x']:+.2f}", flush=True)

    # =========================================================================
    # TEST 2: Opt-07 / Opt-08 / Opt-09 COLD + 2x2 Controlled Decomposition
    # =========================================================================
    print(f'\n=== TEST 2: Opt-07 / Opt-08 / Opt-09 + 2x2 Controlled Decomposition (t={time.perf_counter()-t0:.1f}s) ===', flush=True)

    # --- Lockbox A (u16 Forward 2026-09..12) ---
    u16_inv_cold = apply_causal_invcorr_dd_blend(u16, u16_vg_cold, vol_window=84, corr_window=168, dd_k=30.0, rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False)
    u16_inv_warm = apply_causal_invcorr_dd_blend(u16, u16_vg_warm, vol_window=84, corr_window=168, dd_k=30.0, rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False)
    u16_ps_inv_cold = apply_causal_prestagger_v6_volceil_v2(u16, u16_inv_cold, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    u16_ps_inv_warm = apply_causal_prestagger_v6_volceil_v2(u16, u16_inv_warm, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    u16_ps_raw_warm = apply_causal_prestagger_v6_volceil_v2(u16, w_u16_raw_warm, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)

    u16_raw_eq_warm = np.mean(list(u16_eq_warm.values()), axis=0).astype(np.float32)
    u16_raw_sh_warm = np.mean(list(u16_sh_warm.values()), axis=0).astype(np.float32)
    u16_noclone_vg_warm = np.mean([u16_vg_warm[V16_FAM_NAMES[i]] for i in (0, 1, 2)], axis=0).astype(np.float32)
    u16_noclone_sh_warm = np.mean([u16_sh_warm[V16_FAM_NAMES[i]] for i in (0, 1, 2)], axis=0).astype(np.float32)
    u16_s0 = int(u16.timestamps.searchsorted(pd.Timestamp('2024-01-01'), side='left'))
    u16_fam2_vg_warm = u16_vg_warm[V16_FAM_NAMES[1]]
    u16_fam2_ema25_warm = apply_causal_ema_c0(u16_fam2_vg_warm, u16.alive, ema_alpha=0.25, oos_start_idx=u16_s0).astype(np.float32)
    u16_fam2_ema25_cold = apply_causal_ema_c0_clean_init(u16_vg_cold[V16_FAM_NAMES[1]], u16.alive, ema_alpha=0.25).astype(np.float32)
    u16_fam3_ema25_warm = apply_causal_ema_c0(u16_vg_warm[V16_FAM_NAMES[2]], u16.alive, ema_alpha=0.25, oos_start_idx=u16_s0).astype(np.float32)
    u16_raw_ema25_f23_warm = np.mean([u16_vg_warm[V16_FAM_NAMES[0]], u16_fam2_ema25_warm, u16_fam3_ema25_warm, u16_vg_warm[V16_FAM_NAMES[3]]], axis=0).astype(np.float32)
    u16_opt09_full_raw_warm = np.mean([
        u16_sh_warm[V16_FAM_NAMES[0]],
        apply_causal_ema_c0(u16_sh_warm[V16_FAM_NAMES[1]], u16.alive, ema_alpha=0.25, oos_start_idx=u16_s0),
        apply_causal_ema_c0(u16_sh_warm[V16_FAM_NAMES[2]], u16.alive, ema_alpha=0.25, oos_start_idx=u16_s0),
    ], axis=0).astype(np.float32)

    u16_rp50_raw_warm = apply_coin_risk_parity_pre_deadband(u16, w_u16_raw_warm, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    u16_rp50_inv_warm = apply_coin_risk_parity_pre_deadband(u16, u16_inv_warm, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    u16_rp50_fam2_warm = apply_coin_risk_parity_pre_deadband(u16, u16_fam2_vg_warm, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    u16_strongdd_rp50_warm, _ = build_prereg_40f_strongdd_autohier(
        u16, u16_eq_warm, n_clusters=2, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005, max_net=0.05,
    )
    u16_opt07_r3_garch_raw_warm = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_raw_warm, **OPT07_R3_GARCH_BAL_LOWKURT_KW)
    u16_opt07_r4_cvx_raw_warm = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_raw_warm, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    u16_opt07_r4_lowto_raw_warm = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_raw_warm, **OPT07_R4_CVXGARCH_LOWTO_BAL_KW)
    u16_opt07_r4_cvx_norp_warm = apply_causal_garch_dvol_tailcap_overlay(u16, w_u16_raw_warm, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    u16_opt07_r4_cvx_inv_warm = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_inv_warm, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    u16_opt07_r4_cvx_sdd_warm = apply_causal_garch_dvol_tailcap_overlay(u16, u16_strongdd_rp50_warm, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    u16_opt07_r4_cvx_fam2_warm = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_fam2_warm, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)

    u16_opt08_raw_warm = apply_causal_trade_throttle(u16, w_u16_raw_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_raw_nopc = apply_causal_trade_throttle(u16, w_u16_raw_warm, OPT08_NO_PARTCAP_CFG)
    u16_opt08_fam2_warm = apply_causal_trade_throttle(u16, u16_fam2_vg_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_fam2_ema25 = apply_causal_trade_throttle(u16, u16_fam2_ema25_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_ps_warm = apply_causal_trade_throttle(u16, u16_ps_inv_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_ps_raw_warm = apply_causal_trade_throttle(u16, u16_ps_raw_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_rp50_raw = apply_causal_trade_throttle(u16, u16_rp50_raw_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_cvx_raw = apply_causal_trade_throttle(u16, u16_opt07_r4_cvx_raw_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_cvx_raw_nopc = apply_causal_trade_throttle(u16, u16_opt07_r4_cvx_raw_warm, OPT08_NO_PARTCAP_CFG)
    u16_opt08_garch_raw = apply_causal_trade_throttle(u16, u16_opt07_r3_garch_raw_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)
    u16_opt08_opt09_combo = apply_causal_trade_throttle(u16, u16_opt09_full_raw_warm, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)

    t2_u16_dev_sanity: dict[str, Any] = {}
    for nm, wm in [
        ('u16_dev_V16_Raw', w_u16_raw_warm),
        ('u16_dev_V16_RP50', u16_rp50_raw_warm),
        ('u16_dev_V16_RP50_CvxGARCH_TC', u16_opt07_r4_cvx_raw_warm),
        ('u16_dev_V16_Opt08_R3_on_Raw', u16_opt08_raw_warm),
        ('u16_dev_V16_Fam2_VG', u16_fam2_vg_warm),
        ('u16_dev_V16_Fam2_EMA25', u16_fam2_ema25_warm),
    ]:
        t2_u16_dev_sanity[nm], _ = eval_pack(u16, wm, start='2024-01-01', end='2026-09-01')

    t2_A: dict[str, Any] = {}
    _, nr_A_fam2 = eval_pack(u16, u16_fam2_vg_warm, start=BLIND_FORWARD_START, end=end_u16)
    _, nr_A_raw_warm = eval_pack(u16, w_u16_raw_warm, start=BLIND_FORWARD_START, end=end_u16)
    for nm, wm, ref_nr in [
        ('Base_V16_Blind_Raw_Cold', w_u16_raw_cold, None),
        ('Base_V16_Blind_Raw_WarmStitched', w_u16_raw_warm, ref_A_nr),
        ('Base_V16_Blind_InvCorrDD_Cold', u16_inv_cold, ref_A_nr),
        ('Base_V16_Blind_InvCorrDD_Warm', u16_inv_warm, ref_A_nr),
        ('Base_V16_Blind_PreStagV6_Cold', u16_ps_inv_cold, ref_A_nr),
        ('Base_V16_Blind_PreStagV6_Warm', u16_ps_inv_warm, ref_A_nr),
        ('Base_V16_PreStagV6_on_Raw_Warm', u16_ps_raw_warm, nr_A_raw_warm),
        ('Base_V16_Fam2_VG_Warm', u16_fam2_vg_warm, None),
        ('Opt09_V16_Raw_EqWt6', u16_raw_eq_warm, nr_A_raw_warm),
        ('Opt09_V16_Raw_Shrink50', u16_raw_sh_warm, nr_A_raw_warm),
        ('Opt09_V16_NoClone_VG_DropFam4', u16_noclone_vg_warm, nr_A_raw_warm),
        ('Opt09_V16_NoClone_Shrink50', u16_noclone_sh_warm, nr_A_raw_warm),
        ('Opt09_Fam2_EMA25_Warm', u16_fam2_ema25_warm, nr_A_fam2),
        ('Opt09_Fam2_EMA25_ColdClean', u16_fam2_ema25_cold, nr_A_fam2),
        ('Opt09_Raw_EMA25_on_Fam23_Warm', u16_raw_ema25_f23_warm, nr_A_raw_warm),
        ('Opt09_Combo_Sh50_NoClone_EMA25', u16_opt09_full_raw_warm, nr_A_raw_warm),
        ('Opt07_RP50_on_Raw_Warm', u16_rp50_raw_warm, nr_A_raw_warm),
        ('Opt07_RP50_on_InvCorrDD_Warm', u16_rp50_inv_warm, nr_A_raw_warm),
        ('Opt07_RP50_on_Fam2_Warm', u16_rp50_fam2_warm, nr_A_fam2),
        ('Opt07_StrongDD_AutoHier_RP50_Warm', u16_strongdd_rp50_warm, nr_A_raw_warm),
        ('Opt07_CvxGARCH_TC_NoRP_on_Raw_Warm', u16_opt07_r4_cvx_norp_warm, nr_A_raw_warm),
        ('Opt07_RP50_R3_GARCH_BalLK_Raw_Warm', u16_opt07_r3_garch_raw_warm, nr_A_raw_warm),
        ('Opt07_RP50_R4_CvxGARCH_TC_Raw_Warm', u16_opt07_r4_cvx_raw_warm, nr_A_raw_warm),
        ('Opt07_RP50_R4_CvxGARCH_LowTO_Raw_Warm', u16_opt07_r4_lowto_raw_warm, nr_A_raw_warm),
        ('Opt07_RP50_R4_CvxGARCH_TC_Inv_Warm', u16_opt07_r4_cvx_inv_warm, nr_A_raw_warm),
        ('Opt07_RP50_R4_CvxGARCH_TC_SDD_Warm', u16_opt07_r4_cvx_sdd_warm, nr_A_raw_warm),
        ('Opt07_RP50_R4_CvxGARCH_TC_Fam2_Warm', u16_opt07_r4_cvx_fam2_warm, nr_A_fam2),
        ('Opt08_R3_Uniform_on_Raw_Warm', u16_opt08_raw_warm, nr_A_raw_warm),
        ('Opt08_R3_NoPartCap_on_Raw_Warm', u16_opt08_raw_nopc, nr_A_raw_warm),
        ('Opt08_R3_Uniform_on_Fam2_Warm', u16_opt08_fam2_warm, nr_A_fam2),
        ('Opt08_R3_Uniform_on_Fam2_EMA25', u16_opt08_fam2_ema25, nr_A_fam2),
        ('Opt08_R3_Uniform_on_PreStagV6_Inv_Warm', u16_opt08_ps_warm, nr_A_raw_warm),
        ('Opt08_R3_Uniform_on_PreStagV6_Raw_Warm', u16_opt08_ps_raw_warm, nr_A_raw_warm),
        ('Opt08_R3_Uniform_on_RP50_Raw', u16_opt08_rp50_raw, nr_A_raw_warm),
        ('Opt08_R3_Uniform_on_Opt07_CvxGARCH_Raw', u16_opt08_cvx_raw, nr_A_raw_warm),
        ('Opt08_R3_NoPartCap_on_Opt07_CvxGARCH_Raw', u16_opt08_cvx_raw_nopc, nr_A_raw_warm),
        ('Opt08_R3_Uniform_on_Opt07_GARCH_Raw', u16_opt08_garch_raw, nr_A_raw_warm),
        ('Opt08_R3_Uniform_on_Opt09_Combo', u16_opt08_opt09_combo, nr_A_raw_warm),
    ]:
        t2_A[nm], _ = eval_pack(u16, wm, start=BLIND_FORWARD_START, end=end_u16, ref_nr_for_delta=ref_nr)

    # Seed bagging per family on Lockbox A & B
    seed_bag_audit: dict[str, dict[str, Any]] = {'lockbox_A_u16_fwd': {}, 'lockbox_B_unseen16_fwd': {}}
    for i, fn in enumerate(V16_FAM_NAMES):
        short = f'V16_Fam{i+1}'
        for mode_lbl, wm in [('VG', u16_vg_cold[fn]), ('EqWt6', u16_eq_cold[fn]), ('Shrink50', u16_sh_cold[fn])]:
            seed_bag_audit['lockbox_A_u16_fwd'][f'{short}_{mode_lbl}'], _ = eval_pack(u16, wm, start=BLIND_FORWARD_START, end=end_u16, pre_oos_start=BLIND_FORWARD_START)
        for mode_lbl, wm in [('VG', un_vg_cold[fn]), ('EqWt6', un_eq_cold[fn]), ('Shrink50', un_sh_cold[fn])]:
            seed_bag_audit['lockbox_B_unseen16_fwd'][f'{short}_{mode_lbl}'], _ = eval_pack(unseen, wm, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, pre_oos_start=BLIND_FORWARD_START)

    # --- Lockbox B (Unseen-16 DOUBLE-BLIND 2026-09..12) ---
    un_inv_cold = apply_causal_invcorr_dd_blend(unseen, un_vg_cold, vol_window=84, corr_window=168, dd_k=30.0, rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False)
    un_ps_inv_cold = apply_causal_prestagger_v6_volceil_v2(unseen, un_inv_cold, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    un_ps_raw_cold = apply_causal_prestagger_v6_volceil_v2(unseen, w_un_raw_cold, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)

    un_raw_eq = np.mean(list(un_eq_cold.values()), axis=0).astype(np.float32)
    un_raw_sh = np.mean(list(un_sh_cold.values()), axis=0).astype(np.float32)
    un_noclone_vg = np.mean([un_vg_cold[V16_FAM_NAMES[i]] for i in (0, 1, 2)], axis=0).astype(np.float32)
    un_noclone_sh = np.mean([un_sh_cold[V16_FAM_NAMES[i]] for i in (0, 1, 2)], axis=0).astype(np.float32)
    un_fam2_vg = un_vg_cold[V16_FAM_NAMES[1]]
    un_fam2_ema25 = apply_causal_ema_c0_clean_init(un_fam2_vg, unseen.alive, ema_alpha=0.25).astype(np.float32)
    un_fam3_ema25 = apply_causal_ema_c0_clean_init(un_vg_cold[V16_FAM_NAMES[2]], unseen.alive, ema_alpha=0.25).astype(np.float32)
    un_raw_ema25_f23 = np.mean([un_vg_cold[V16_FAM_NAMES[0]], un_fam2_ema25, un_fam3_ema25, un_vg_cold[V16_FAM_NAMES[3]]], axis=0).astype(np.float32)
    un_opt09_full_raw = np.mean([
        un_sh_cold[V16_FAM_NAMES[0]],
        apply_causal_ema_c0_clean_init(un_sh_cold[V16_FAM_NAMES[1]], unseen.alive, ema_alpha=0.25),
        apply_causal_ema_c0_clean_init(un_sh_cold[V16_FAM_NAMES[2]], unseen.alive, ema_alpha=0.25),
    ], axis=0).astype(np.float32)

    un_rp50_raw = apply_coin_risk_parity_pre_deadband(unseen, w_un_raw_cold, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    un_rp50_inv = apply_coin_risk_parity_pre_deadband(unseen, un_inv_cold, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    un_rp50_fam2 = apply_coin_risk_parity_pre_deadband(unseen, un_fam2_vg, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    un_strongdd_rp50, _ = build_prereg_40f_strongdd_autohier(
        unseen, un_eq_cold, n_clusters=2, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005, max_net=0.05,
    )
    un_opt07_r3_garch_raw = apply_causal_garch_dvol_tailcap_overlay(unseen, un_rp50_raw, **OPT07_R3_GARCH_BAL_LOWKURT_KW)
    un_opt07_r4_cvx_raw = apply_causal_garch_dvol_tailcap_overlay(unseen, un_rp50_raw, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    un_opt07_r4_lowto_raw = apply_causal_garch_dvol_tailcap_overlay(unseen, un_rp50_raw, **OPT07_R4_CVXGARCH_LOWTO_BAL_KW)
    un_opt07_r4_cvx_norp = apply_causal_garch_dvol_tailcap_overlay(unseen, w_un_raw_cold, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    un_opt07_r4_cvx_inv = apply_causal_garch_dvol_tailcap_overlay(unseen, un_rp50_inv, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    un_opt07_r4_cvx_sdd = apply_causal_garch_dvol_tailcap_overlay(unseen, un_strongdd_rp50, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    un_opt07_r4_cvx_fam2 = apply_causal_garch_dvol_tailcap_overlay(unseen, un_rp50_fam2, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)

    un_opt08_raw = apply_causal_trade_throttle(unseen, w_un_raw_cold, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_raw_nopc = apply_causal_trade_throttle(unseen, w_un_raw_cold, OPT08_NO_PARTCAP_CFG)
    un_opt08_fam2 = apply_causal_trade_throttle(unseen, un_fam2_vg, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_fam2_nopc = apply_causal_trade_throttle(unseen, un_fam2_vg, OPT08_NO_PARTCAP_CFG)
    un_opt08_fam2_ema25 = apply_causal_trade_throttle(unseen, un_fam2_ema25, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_ps = apply_causal_trade_throttle(unseen, un_ps_inv_cold, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_ps_raw = apply_causal_trade_throttle(unseen, un_ps_raw_cold, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_rp50_raw = apply_causal_trade_throttle(unseen, un_rp50_raw, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_cvx_raw = apply_causal_trade_throttle(unseen, un_opt07_r4_cvx_raw, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_cvx_raw_nopc = apply_causal_trade_throttle(unseen, un_opt07_r4_cvx_raw, OPT08_NO_PARTCAP_CFG)
    un_opt08_garch_raw = apply_causal_trade_throttle(unseen, un_opt07_r3_garch_raw, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    un_opt08_opt09_combo = apply_causal_trade_throttle(unseen, un_opt09_full_raw, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)

    t2_B: dict[str, Any] = {}
    _, nr_B_fam2 = eval_pack(unseen, un_fam2_vg, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, pre_oos_start=BLIND_FORWARD_START)
    for nm, wm, ref_nr in [
        ('Base_V16_Blind_Raw_VG', w_un_raw_cold, None),
        ('Base_V16_Blind_InvCorrDD_Cold', un_inv_cold, ref_B_nr),
        ('Base_V16_Blind_PreStagV6_Cold', un_ps_inv_cold, ref_B_nr),
        ('Base_V16_PreStagV6_on_Raw_Cold', un_ps_raw_cold, ref_B_nr),
        ('Base_V16_Fam2_VG', un_fam2_vg, None),
        ('Opt09_V16_Raw_EqWt6', un_raw_eq, ref_B_nr),
        ('Opt09_V16_Raw_Shrink50', un_raw_sh, ref_B_nr),
        ('Opt09_V16_NoClone_VG_DropFam4', un_noclone_vg, ref_B_nr),
        ('Opt09_V16_NoClone_Shrink50', un_noclone_sh, ref_B_nr),
        ('Opt09_Fam2_EMA25_Clean', un_fam2_ema25, nr_B_fam2),
        ('Opt09_Raw_EMA25_on_Fam23', un_raw_ema25_f23, ref_B_nr),
        ('Opt09_Combo_Sh50_NoClone_EMA25', un_opt09_full_raw, ref_B_nr),
        ('Opt07_RP50_on_Raw', un_rp50_raw, ref_B_nr),
        ('Opt07_RP50_on_InvCorrDD', un_rp50_inv, ref_B_nr),
        ('Opt07_RP50_on_Fam2', un_rp50_fam2, nr_B_fam2),
        ('Opt07_StrongDD_AutoHier_RP50', un_strongdd_rp50, ref_B_nr),
        ('Opt07_CvxGARCH_TC_NoRP_on_Raw', un_opt07_r4_cvx_norp, ref_B_nr),
        ('Opt07_RP50_R3_GARCH_BalLK_Raw', un_opt07_r3_garch_raw, ref_B_nr),
        ('Opt07_RP50_R4_CvxGARCH_TC_Raw', un_opt07_r4_cvx_raw, ref_B_nr),
        ('Opt07_RP50_R4_CvxGARCH_LowTO_Raw', un_opt07_r4_lowto_raw, ref_B_nr),
        ('Opt07_RP50_R4_CvxGARCH_TC_Inv', un_opt07_r4_cvx_inv, ref_B_nr),
        ('Opt07_RP50_R4_CvxGARCH_TC_SDD', un_opt07_r4_cvx_sdd, ref_B_nr),
        ('Opt07_RP50_R4_CvxGARCH_TC_Fam2', un_opt07_r4_cvx_fam2, nr_B_fam2),
        ('Opt08_R3_Uniform_on_Raw', un_opt08_raw, ref_B_nr),
        ('Opt08_R3_NoPartCap_on_Raw', un_opt08_raw_nopc, ref_B_nr),
        ('Opt08_R3_Uniform_on_Fam2', un_opt08_fam2, nr_B_fam2),
        ('Opt08_R3_NoPartCap_on_Fam2', un_opt08_fam2_nopc, nr_B_fam2),
        ('Opt08_R3_Uniform_on_Fam2_EMA25', un_opt08_fam2_ema25, nr_B_fam2),
        ('Opt08_R3_Uniform_on_PreStagV6_Inv', un_opt08_ps, ref_B_nr),
        ('Opt08_R3_Uniform_on_PreStagV6_Raw', un_opt08_ps_raw, ref_B_nr),
        ('Opt08_R3_Uniform_on_RP50_Raw', un_opt08_rp50_raw, ref_B_nr),
        ('Opt08_R3_Uniform_on_Opt07_CvxGARCH', un_opt08_cvx_raw, ref_B_nr),
        ('Opt08_R3_NoPartCap_on_Opt07_CvxGARCH', un_opt08_cvx_raw_nopc, ref_B_nr),
        ('Opt08_R3_Uniform_on_Opt07_GARCH', un_opt08_garch_raw, ref_B_nr),
        ('Opt08_R3_Uniform_on_Opt09_Combo', un_opt08_opt09_combo, ref_B_nr),
    ]:
        t2_B[nm], _ = eval_pack(unseen, wm, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, pre_oos_start=BLIND_FORWARD_START, ref_nr_for_delta=ref_nr)

    # --- Lockbox C (Unseen-16 2025-09..2026-09), C-pre (2024-01..2025-09), D (2024-01..2026-09) ---
    wf6_ps = apply_causal_prestagger_v6_volceil_v2(unseen, wf6_vg, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    wf6_ps_hs = apply_c0_heavy_side(wf6_ps, unseen.alive, max_net=0.05).astype(np.float32)
    wf6_s0 = int(unseen.timestamps.searchsorted(pd.Timestamp('2024-01-01'), side='left'))
    wf6_ema25 = apply_causal_ema_c0(wf6_vg, unseen.alive, ema_alpha=0.25, oos_start_idx=wf6_s0).astype(np.float32)
    wf6_rp50 = apply_coin_risk_parity_pre_deadband(unseen, wf6_vg, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    wf6_cvx_norp = apply_causal_garch_dvol_tailcap_overlay(unseen, wf6_vg, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    wf6_garch_rp50 = apply_causal_garch_dvol_tailcap_overlay(unseen, wf6_rp50, **OPT07_R3_GARCH_BAL_LOWKURT_KW)
    wf6_cvx_rp50 = apply_causal_garch_dvol_tailcap_overlay(unseen, wf6_rp50, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    wf6_lowto_rp50 = apply_causal_garch_dvol_tailcap_overlay(unseen, wf6_rp50, **OPT07_R4_CVXGARCH_LOWTO_BAL_KW)

    wf6_opt08_vg = apply_causal_trade_throttle(unseen, wf6_vg, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    wf6_opt08_vg_nopc = apply_causal_trade_throttle(unseen, wf6_vg, OPT08_NO_PARTCAP_CFG)
    wf6_opt08_rp50 = apply_causal_trade_throttle(unseen, wf6_rp50, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    wf6_opt08_ps = apply_causal_trade_throttle(unseen, wf6_ps, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    wf6_opt08_cvx = apply_causal_trade_throttle(unseen, wf6_cvx_rp50, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)
    wf6_opt08_cvx_nopc = apply_causal_trade_throttle(unseen, wf6_cvx_rp50, OPT08_NO_PARTCAP_CFG)
    wf6_opt08_garch = apply_causal_trade_throttle(unseen, wf6_garch_rp50, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)

    wf6_variants = [
        ('Base_V16_Fam1_ZeroShot_VG', wf6_vg),
        ('Opt09_V16_Fam1_ZeroShot_EqWt6', wf6_eq),
        ('Opt09_V16_Fam1_ZeroShot_Shrink50', wf6_sh),
        ('Opt09_V16_Fam1_ZeroShot_EMA25', wf6_ema25),
        ('Base_V16_Fam1_PreStagV6_Bal8p5', wf6_ps),
        ('Opt09_V16_Fam1_PreStagV6_HeavySideC0', wf6_ps_hs),
        ('Opt07_RP50_on_Fam1_VG', wf6_rp50),
        ('Opt07_CvxGARCH_TC_NoRP_on_Fam1', wf6_cvx_norp),
        ('Opt07_RP50_R3_GARCH_BalLK', wf6_garch_rp50),
        ('Opt07_RP50_R4_CvxGARCH_TC', wf6_cvx_rp50),
        ('Opt07_RP50_R4_CvxGARCH_LowTO', wf6_lowto_rp50),
        ('Opt08_R3_Uniform_on_Fam1_VG', wf6_opt08_vg),
        ('Opt08_R3_NoPartCap_on_Fam1_VG', wf6_opt08_vg_nopc),
        ('Opt08_R3_Uniform_on_RP50', wf6_opt08_rp50),
        ('Opt08_R3_Uniform_on_PreStagV6', wf6_opt08_ps),
        ('Opt08_R3_Uniform_on_Opt07_CvxGARCH', wf6_opt08_cvx),
        ('Opt08_R3_NoPartCap_on_Opt07_CvxGARCH', wf6_opt08_cvx_nopc),
        ('Opt08_R3_Uniform_on_Opt07_GARCH', wf6_opt08_garch),
    ]
    t2_C, t2_Cpre, t2_D = {}, {}, {}
    for nm, wm in wf6_variants:
        t2_C[nm], _ = eval_pack(unseen, wm, start='2025-09-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=None if nm == 'Base_V16_Fam1_ZeroShot_VG' else ref_C_nr)
        t2_Cpre[nm], _ = eval_pack(unseen, wm, start='2024-01-01', end='2025-09-01', btc_ret_override=unseen_btc_ref)
        t2_D[nm], _ = eval_pack(unseen, wm, start='2024-01-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=None if nm == 'Base_V16_Fam1_ZeroShot_VG' else ref_D_nr)

    # Exact 2x2 Controlled Decompositions across ALL 4 Blind Lockboxes
    decomp_2x2: dict[str, Any] = {
        'Lockbox_A_u16_fwd': {
            'Opt07_CvxGARCH_x_Opt08_R3_on_RawWarm': compute_2x2_decomp(
                t2_A['Base_V16_Blind_Raw_WarmStitched'], t2_A['Opt08_R3_Uniform_on_Raw_Warm'],
                t2_A['Opt07_RP50_R4_CvxGARCH_TC_Raw_Warm'], t2_A['Opt08_R3_Uniform_on_Opt07_CvxGARCH_Raw'],
                label='Lockbox A (u16 26-09..12): V16_Raw_Warm x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_R3]',
            ),
            'Opt07_CvxGARCH_x_Opt08_NoPartCap_on_RawWarm': compute_2x2_decomp(
                t2_A['Base_V16_Blind_Raw_WarmStitched'], t2_A['Opt08_R3_NoPartCap_on_Raw_Warm'],
                t2_A['Opt07_RP50_R4_CvxGARCH_TC_Raw_Warm'], t2_A['Opt08_R3_NoPartCap_on_Opt07_CvxGARCH_Raw'],
                label='Lockbox A (u16 26-09..12): V16_Raw_Warm x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_R3_NoPartCap]',
            ),
            'Opt07_GARCH_x_Opt08_R3_on_RawWarm': compute_2x2_decomp(
                t2_A['Base_V16_Blind_Raw_WarmStitched'], t2_A['Opt08_R3_Uniform_on_Raw_Warm'],
                t2_A['Opt07_RP50_R3_GARCH_BalLK_Raw_Warm'], t2_A['Opt08_R3_Uniform_on_Opt07_GARCH_Raw'],
                label='Lockbox A (u16 26-09..12): V16_Raw_Warm x [Risk=Opt07_RP50+GARCH_R3, Exec=Opt08_R3]',
            ),
            'Opt07_RP50_x_Opt08_R3_on_RawWarm': compute_2x2_decomp(
                t2_A['Base_V16_Blind_Raw_WarmStitched'], t2_A['Opt08_R3_Uniform_on_Raw_Warm'],
                t2_A['Opt07_RP50_on_Raw_Warm'], t2_A['Opt08_R3_Uniform_on_RP50_Raw'],
                label='Lockbox A (u16 26-09..12): V16_Raw_Warm x [Risk=Opt07_RP50_Only, Exec=Opt08_R3]',
            ),
            'PreStagV6_x_Opt08_R3_on_RawWarm': compute_2x2_decomp(
                t2_A['Base_V16_Blind_Raw_WarmStitched'], t2_A['Opt08_R3_Uniform_on_Raw_Warm'],
                t2_A['Base_V16_PreStagV6_on_Raw_Warm'], t2_A['Opt08_R3_Uniform_on_PreStagV6_Raw_Warm'],
                label='Lockbox A (u16 26-09..12): V16_Raw_Warm x [Risk=PreStagV6_8p5, Exec=Opt08_R3]',
            ),
            'Opt09_Combo_x_Opt08_R3_on_RawWarm': compute_2x2_decomp(
                t2_A['Base_V16_Blind_Raw_WarmStitched'], t2_A['Opt08_R3_Uniform_on_Raw_Warm'],
                t2_A['Opt09_Combo_Sh50_NoClone_EMA25'], t2_A['Opt08_R3_Uniform_on_Opt09_Combo'],
                label='Lockbox A (u16 26-09..12): V16_Raw_Warm x [Risk=Opt09_Sh50+NoClone+EMA25, Exec=Opt08_R3]',
            ),
            'Opt09_EMA25_x_Opt08_R3_on_Fam2': compute_2x2_decomp(
                t2_A['Base_V16_Fam2_VG_Warm'], t2_A['Opt08_R3_Uniform_on_Fam2_Warm'],
                t2_A['Opt09_Fam2_EMA25_Warm'], t2_A['Opt08_R3_Uniform_on_Fam2_EMA25'],
                label='Lockbox A (u16 26-09..12): V16_Fam2_Warm x [Risk=Opt09_EMA25, Exec=Opt08_R3]',
            ),
        },
        'Lockbox_B_unseen16_fwd': {
            'Opt07_CvxGARCH_x_Opt08_R3_on_Raw': compute_2x2_decomp(
                t2_B['Base_V16_Blind_Raw_VG'], t2_B['Opt08_R3_Uniform_on_Raw'],
                t2_B['Opt07_RP50_R4_CvxGARCH_TC_Raw'], t2_B['Opt08_R3_Uniform_on_Opt07_CvxGARCH'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Raw x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_R3]',
            ),
            'Opt07_CvxGARCH_x_Opt08_NoPartCap_on_Raw': compute_2x2_decomp(
                t2_B['Base_V16_Blind_Raw_VG'], t2_B['Opt08_R3_NoPartCap_on_Raw'],
                t2_B['Opt07_RP50_R4_CvxGARCH_TC_Raw'], t2_B['Opt08_R3_NoPartCap_on_Opt07_CvxGARCH'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Raw x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_NoPartCap]',
            ),
            'Opt07_GARCH_x_Opt08_R3_on_Raw': compute_2x2_decomp(
                t2_B['Base_V16_Blind_Raw_VG'], t2_B['Opt08_R3_Uniform_on_Raw'],
                t2_B['Opt07_RP50_R3_GARCH_BalLK_Raw'], t2_B['Opt08_R3_Uniform_on_Opt07_GARCH'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Raw x [Risk=Opt07_RP50+GARCH_R3, Exec=Opt08_R3]',
            ),
            'Opt07_RP50_x_Opt08_R3_on_Raw': compute_2x2_decomp(
                t2_B['Base_V16_Blind_Raw_VG'], t2_B['Opt08_R3_Uniform_on_Raw'],
                t2_B['Opt07_RP50_on_Raw'], t2_B['Opt08_R3_Uniform_on_RP50_Raw'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Raw x [Risk=Opt07_RP50_Only, Exec=Opt08_R3]',
            ),
            'PreStagV6_x_Opt08_R3_on_Raw': compute_2x2_decomp(
                t2_B['Base_V16_Blind_Raw_VG'], t2_B['Opt08_R3_Uniform_on_Raw'],
                t2_B['Base_V16_PreStagV6_on_Raw_Cold'], t2_B['Opt08_R3_Uniform_on_PreStagV6_Raw'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Raw x [Risk=PreStagV6_8p5, Exec=Opt08_R3]',
            ),
            'Opt09_Combo_x_Opt08_R3_on_Raw': compute_2x2_decomp(
                t2_B['Base_V16_Blind_Raw_VG'], t2_B['Opt08_R3_Uniform_on_Raw'],
                t2_B['Opt09_Combo_Sh50_NoClone_EMA25'], t2_B['Opt08_R3_Uniform_on_Opt09_Combo'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Raw x [Risk=Opt09_Sh50+NoClone+EMA25, Exec=Opt08_R3]',
            ),
            'Opt09_EMA25_x_Opt08_R3_on_Fam2': compute_2x2_decomp(
                t2_B['Base_V16_Fam2_VG'], t2_B['Opt08_R3_Uniform_on_Fam2'],
                t2_B['Opt09_Fam2_EMA25_Clean'], t2_B['Opt08_R3_Uniform_on_Fam2_EMA25'],
                label='Lockbox B (Unseen-16 26-09..12): V16_Fam2 x [Risk=Opt09_EMA25, Exec=Opt08_R3]',
            ),
        },
        'Lockbox_C_unseen16_25_26': {
            'Opt07_CvxGARCH_x_Opt08_R3_on_Fam1': compute_2x2_decomp(
                t2_C['Base_V16_Fam1_ZeroShot_VG'], t2_C['Opt08_R3_Uniform_on_Fam1_VG'],
                t2_C['Opt07_RP50_R4_CvxGARCH_TC'], t2_C['Opt08_R3_Uniform_on_Opt07_CvxGARCH'],
                label='Lockbox C (Unseen-16 25-09..26-09): V16_Fam1 x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_R3]',
            ),
            'Opt07_CvxGARCH_x_Opt08_NoPartCap_on_Fam1': compute_2x2_decomp(
                t2_C['Base_V16_Fam1_ZeroShot_VG'], t2_C['Opt08_R3_NoPartCap_on_Fam1_VG'],
                t2_C['Opt07_RP50_R4_CvxGARCH_TC'], t2_C['Opt08_R3_NoPartCap_on_Opt07_CvxGARCH'],
                label='Lockbox C (Unseen-16 25-09..26-09): V16_Fam1 x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_NoPartCap]',
            ),
            'Opt07_GARCH_x_Opt08_R3_on_Fam1': compute_2x2_decomp(
                t2_C['Base_V16_Fam1_ZeroShot_VG'], t2_C['Opt08_R3_Uniform_on_Fam1_VG'],
                t2_C['Opt07_RP50_R3_GARCH_BalLK'], t2_C['Opt08_R3_Uniform_on_Opt07_GARCH'],
                label='Lockbox C (Unseen-16 25-09..26-09): V16_Fam1 x [Risk=Opt07_RP50+GARCH_R3, Exec=Opt08_R3]',
            ),
            'Opt07_RP50_x_Opt08_R3_on_Fam1': compute_2x2_decomp(
                t2_C['Base_V16_Fam1_ZeroShot_VG'], t2_C['Opt08_R3_Uniform_on_Fam1_VG'],
                t2_C['Opt07_RP50_on_Fam1_VG'], t2_C['Opt08_R3_Uniform_on_RP50'],
                label='Lockbox C (Unseen-16 25-09..26-09): V16_Fam1 x [Risk=Opt07_RP50_Only, Exec=Opt08_R3]',
            ),
            'PreStagV6_x_Opt08_R3_on_Fam1': compute_2x2_decomp(
                t2_C['Base_V16_Fam1_ZeroShot_VG'], t2_C['Opt08_R3_Uniform_on_Fam1_VG'],
                t2_C['Base_V16_Fam1_PreStagV6_Bal8p5'], t2_C['Opt08_R3_Uniform_on_PreStagV6'],
                label='Lockbox C (Unseen-16 25-09..26-09): V16_Fam1 x [Risk=PreStagV6_8p5, Exec=Opt08_R3]',
            ),
        },
        'Lockbox_D_unseen16_24_26': {
            'Opt07_CvxGARCH_x_Opt08_R3_on_Fam1': compute_2x2_decomp(
                t2_D['Base_V16_Fam1_ZeroShot_VG'], t2_D['Opt08_R3_Uniform_on_Fam1_VG'],
                t2_D['Opt07_RP50_R4_CvxGARCH_TC'], t2_D['Opt08_R3_Uniform_on_Opt07_CvxGARCH'],
                label='Lockbox D (Unseen-16 24-01..26-09): V16_Fam1 x [Risk=Opt07_RP50+CvxGARCH, Exec=Opt08_R3]',
            ),
            'PreStagV6_x_Opt08_R3_on_Fam1': compute_2x2_decomp(
                t2_D['Base_V16_Fam1_ZeroShot_VG'], t2_D['Opt08_R3_Uniform_on_Fam1_VG'],
                t2_D['Base_V16_Fam1_PreStagV6_Bal8p5'], t2_D['Opt08_R3_Uniform_on_PreStagV6'],
                label='Lockbox D (Unseen-16 24-01..26-09): V16_Fam1 x [Risk=PreStagV6_8p5, Exec=Opt08_R3]',
            ),
        },
    }

    for lbl, d_blk in [
        ('Test 2 [u16_dev_sanity]', t2_u16_dev_sanity),
        ('Test 2 [Lockbox A: u16 Forward 26-09..12]', t2_A),
        ('Test 2 [Lockbox B: Unseen-16 Double-Blind 26-09..12]', t2_B),
        ('Test 2 [Lockbox C: Unseen-16 Full-Yr Live OI 25-09..26-09]', t2_C),
        ('Test 2 [Lockbox D: Unseen-16 Full 2.67y 24-01..26-09]', t2_D),
    ]:
        print(f'\n  --- {lbl} ---', flush=True)
        for k, v in d_blk.items():
            print(_fmt_row(k, v), flush=True)

    print('\n  --- 2x2 Controlled Decomposition Summary (0x & 1x & 2x Interaction I) ---', flush=True)
    for lb_k, mats in decomp_2x2.items():
        for mk, mv in mats.items():
            c0, c1, c2 = mv['cost_0x'], mv['cost_1x'], mv['cost_2x']
            print(
                f"  [{lb_k}] {mk:42s} | 0x: B={c0['baseline']:+.2f} dE={c0['delta_exec']:+.2f} dR={c0['delta_risk']:+.2f} dC={c0['delta_combined']:+.2f} I={c0['interaction_I']:+.2f}"
                f" | 1x: B={c1['baseline']:+.2f} dE={c1['delta_exec']:+.2f} dR={c1['delta_risk']:+.2f} dC={c1['delta_combined']:+.2f} I={c1['interaction_I']:+.2f}"
                f" | 2x: dC={c2['delta_combined']:+.2f} I={c2['interaction_I']:+.2f}",
                flush=True,
            )

    # =========================================================================
    # TEST 3: Canonical Zero-Parameter 4-Law Linear Benchmark (Lin_Equal4Laws) vs Deep RL
    # =========================================================================
    print(f'\n=== TEST 3: Zero-Param 4-Law Linear Benchmark vs Deep RL (t={time.perf_counter()-t0:.1f}s) ===', flush=True)

    def _unit(d: dict[int, float]) -> np.ndarray:
        v = np.zeros(40, dtype=np.float64)
        for k, val in d.items():
            v[k] = val
        return v / max(float(np.linalg.norm(v)), 1e-12)

    c_carry = _unit({21: -0.5, 24: -0.5, 25: -0.5})
    c_basis = _unit({27: -0.5, 29: -0.5})
    c_crowd = _unit({32: -0.5, 34: -0.5})
    c_mom = _unit({5: 0.4, 12: 0.4, 17: 0.4, 18: 0.4})
    c_eq4 = c_carry + c_basis + c_crowd + c_mom
    c_eq4 = c_eq4 / float(np.linalg.norm(c_eq4))

    lin_u16: dict[str, np.ndarray] = {
        'Lin_Equal4Laws_RawExec': rollout_zero_param_linear_continuous(u16, c_eq4, start='2024-01-01', end=end_u16),
        'Lin_P_Carry': rollout_zero_param_linear_continuous(u16, c_carry, start='2024-01-01', end=end_u16),
        'Lin_P_Basis': rollout_zero_param_linear_continuous(u16, c_basis, start='2024-01-01', end=end_u16),
        'Lin_P_Crowd': rollout_zero_param_linear_continuous(u16, c_crowd, start='2024-01-01', end=end_u16),
        'Lin_P_IdioMom': rollout_zero_param_linear_continuous(u16, c_mom, start='2024-01-01', end=end_u16),
    }
    lin_u16['Lin_Equal4Laws_PreStag8p5'] = apply_causal_prestagger_v6_volceil_v2(u16, lin_u16['Lin_Equal4Laws_RawExec'], stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05)
    lin_u16['Lin_Equal4Laws_RP50'] = apply_coin_risk_parity_pre_deadband(u16, lin_u16['Lin_Equal4Laws_RawExec'], vol_gamma=0.50, deadband=0.005, max_net=0.05)
    lin_u16['Lin_Equal4Laws_RP50_CvxGARCH'] = apply_causal_garch_dvol_tailcap_overlay(u16, lin_u16['Lin_Equal4Laws_RP50'], **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    lin_u16['Lin_Equal4Laws_Opt08_R3'] = apply_causal_trade_throttle(u16, lin_u16['Lin_Equal4Laws_RawExec'], LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_u16)

    lin_un: dict[str, np.ndarray] = {
        'Lin_Equal4Laws_RawExec': rollout_zero_param_linear_continuous(unseen, c_eq4, start='2024-01-01', end=end_un),
        'Lin_P_Carry': rollout_zero_param_linear_continuous(unseen, c_carry, start='2024-01-01', end=end_un),
        'Lin_P_Basis': rollout_zero_param_linear_continuous(unseen, c_basis, start='2024-01-01', end=end_un),
        'Lin_P_Crowd': rollout_zero_param_linear_continuous(unseen, c_crowd, start='2024-01-01', end=end_un),
        'Lin_P_IdioMom': rollout_zero_param_linear_continuous(unseen, c_mom, start='2024-01-01', end=end_un),
    }
    lin_un['Lin_Equal4Laws_PreStag8p5'] = apply_causal_prestagger_v6_volceil_v2(unseen, lin_un['Lin_Equal4Laws_RawExec'], stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05)
    lin_un['Lin_Equal4Laws_RP50'] = apply_coin_risk_parity_pre_deadband(unseen, lin_un['Lin_Equal4Laws_RawExec'], vol_gamma=0.50, deadband=0.005, max_net=0.05)
    lin_un['Lin_Equal4Laws_RP50_CvxGARCH'] = apply_causal_garch_dvol_tailcap_overlay(unseen, lin_un['Lin_Equal4Laws_RP50'], **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    lin_un['Lin_Equal4Laws_Opt08_R3'] = apply_causal_trade_throttle(unseen, lin_un['Lin_Equal4Laws_RawExec'], LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv_un)

    t3_res: dict[str, dict[str, Any]] = {
        'u16_dev_2024_2026_sanity': {},
        'lockbox_A_u16_fwd': {'RL_V16_Blind_Raw_Ref': ref_A_rec},
        'lockbox_B_unseen16_fwd': {'RL_V16_Blind_Raw_Ref': ref_B_rec},
        'lockbox_C_unseen16_25_26': {'RL_V16_Fam1_ZeroShot_Ref': ref_C_rec},
        'lockbox_Cpre_unseen16_24_25': {'RL_V16_Fam1_ZeroShot_Ref': ref_Cpre_rec},
        'lockbox_D_unseen16_24_26': {'RL_V16_Fam1_ZeroShot_Ref': ref_D_rec},
    }
    for k, wm in lin_u16.items():
        if k in ('Lin_Equal4Laws_RawExec', 'Lin_Equal4Laws_PreStag8p5', 'Lin_P_Carry', 'Lin_P_Basis', 'Lin_P_Crowd', 'Lin_P_IdioMom'):
            t3_res['u16_dev_2024_2026_sanity'][k], _ = eval_pack(u16, wm, start='2024-01-01', end='2026-09-01')
        t3_res['lockbox_A_u16_fwd'][k], _ = eval_pack(u16, wm, start=BLIND_FORWARD_START, end=end_u16, ref_nr_for_delta=ref_A_nr)
    for k, wm in lin_un.items():
        t3_res['lockbox_B_unseen16_fwd'][k], _ = eval_pack(unseen, wm, start=BLIND_FORWARD_START, end=end_un, btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_B_nr)
        t3_res['lockbox_C_unseen16_25_26'][k], _ = eval_pack(unseen, wm, start='2025-09-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_C_nr)
        t3_res['lockbox_Cpre_unseen16_24_25'][k], _ = eval_pack(unseen, wm, start='2024-01-01', end='2025-09-01', btc_ret_override=unseen_btc_ref)
        t3_res['lockbox_D_unseen16_24_26'][k], _ = eval_pack(unseen, wm, start='2024-01-01', end='2026-09-01', btc_ret_override=unseen_btc_ref, ref_nr_for_delta=ref_D_nr)

    for lb in ('u16_dev_2024_2026_sanity', 'lockbox_A_u16_fwd', 'lockbox_B_unseen16_fwd', 'lockbox_C_unseen16_25_26', 'lockbox_Cpre_unseen16_24_25', 'lockbox_D_unseen16_24_26'):
        print(f'\n  --- Test 3 [{lb}] ---', flush=True)
        for k, v in t3_res[lb].items():
            print(_fmt_row(k, v), flush=True)

    # =========================================================================
    # TEST 4: Cold-Start vs Warm-History Ablation on PreStagV6 & Opt-07 GARCH/CvxGARCH
    # =========================================================================
    print(f'\n=== TEST 4: Cold-Start vs Warm-History Ablation (t={time.perf_counter()-t0:.1f}s) ===', flush=True)

    u16_ps_raw_cold = apply_causal_prestagger_v6_volceil_v2(u16, w_u16_raw_cold, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    u16_ps_grow_cold = apply_causal_prestagger_v6_volceil_v2(u16, u16_inv_cold, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5)
    u16_ps_grow_warm = apply_causal_prestagger_v6_volceil_v2(u16, u16_inv_warm, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5)
    u16_rp50_raw_cold = apply_coin_risk_parity_pre_deadband(u16, w_u16_raw_cold, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    u16_rp50_inv_cold = apply_coin_risk_parity_pre_deadband(u16, u16_inv_cold, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    u16_garch_raw_cold = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_raw_cold, **OPT07_R3_GARCH_BAL_LOWKURT_KW)
    u16_cvx_raw_cold = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_raw_cold, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    u16_cvx_inv_cold = apply_causal_garch_dvol_tailcap_overlay(u16, u16_rp50_inv_cold, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)

    un_fam1_vg_cold = un_vg_cold[V16_FAM_NAMES[0]]
    un_fam1_ps_cold = apply_causal_prestagger_v6_volceil_v2(unseen, un_fam1_vg_cold, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    un_fam1_ps_warm = apply_causal_prestagger_v6_volceil_v2(unseen, un_fam1_vg_warm, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    un_fam1_rp50_cold = apply_coin_risk_parity_pre_deadband(unseen, un_fam1_vg_cold, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    un_fam1_rp50_warm = apply_coin_risk_parity_pre_deadband(unseen, un_fam1_vg_warm, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    un_fam1_cvx_cold = apply_causal_garch_dvol_tailcap_overlay(unseen, un_fam1_rp50_cold, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    un_fam1_cvx_warm = apply_causal_garch_dvol_tailcap_overlay(unseen, un_fam1_rp50_warm, **OPT07_R4_CVXGARCH_TRIPLECROWN_KW)
    un_fam1_garch_cold = apply_causal_garch_dvol_tailcap_overlay(unseen, un_fam1_rp50_cold, **OPT07_R3_GARCH_BAL_LOWKURT_KW)
    un_fam1_garch_warm = apply_causal_garch_dvol_tailcap_overlay(unseen, un_fam1_rp50_warm, **OPT07_R3_GARCH_BAL_LOWKURT_KW)

    def _ablation_diag(
        bundle: CryptoMarketBundle,
        w_out: np.ndarray,
        w_base: np.ndarray,
        *,
        btc_override: np.ndarray | None,
        end_str: str,
    ) -> dict[str, Any]:
        ts = bundle.timestamps
        m_full, _ = eval_pack(bundle, w_out, start='2026-09-01', end=end_str, btc_ret_override=btc_override)
        m_early, _ = eval_pack(bundle, w_out, start='2026-09-01', end='2026-09-10', btc_ret_override=btc_override)
        m_post, _ = eval_pack(bundle, w_out, start='2026-09-10', end=end_str, btc_ret_override=btc_override)
        idx_e = np.flatnonzero((ts >= pd.Timestamp('2026-09-01')) & (ts < pd.Timestamp('2026-09-10')))
        idx_p = np.flatnonzero((ts >= pd.Timestamp('2026-09-10')) & (ts < pd.Timestamp(end_str)))
        g_out = np.sum(np.abs(w_out), axis=1)
        g_in = np.sum(np.abs(w_base), axis=1)
        ratio = np.where(g_in > 1e-8, g_out / np.maximum(g_in, 1e-8), 0.0)
        return {
            'full_Sep01_Dec11': m_full,
            'early_Sep01_Sep10': {
                'sr_1x': m_early['sr_1x'], 'ret_pct': m_early['tot_ret_pct'], 'mdd_pct': m_early['mdd_pct'],
                'to_yr': m_early['to_yr'], 'mean_gross': round(float(np.mean(g_out[idx_e])), 4),
                'max_mult_eff': round(float(np.max(ratio[idx_e])), 3), 'mean_mult_eff': round(float(np.mean(ratio[idx_e])), 3),
                'bars': int(len(idx_e)),
            },
            'post_Sep10_Dec11': {
                'sr_1x': m_post['sr_1x'], 'sr_2x': m_post['sr_2x'], 'ret_pct': m_post['tot_ret_pct'],
                'mdd_pct': m_post['mdd_pct'], 'to_yr': m_post['to_yr'],
                'mean_gross': round(float(np.mean(g_out[idx_p])), 4),
                'max_mult_eff': round(float(np.max(ratio[idx_p])), 3), 'mean_mult_eff': round(float(np.mean(ratio[idx_p])), 3),
                'pK4h': m_post['pK4h'], 'bars': int(len(idx_p)),
            },
        }

    t4_A: dict[str, Any] = {}
    for nm, wo, wb in [
        ('u16_Raw_Ref', w_u16_raw_cold, w_u16_raw_cold),
        ('u16_InvCorrDD_COLD', u16_inv_cold, w_u16_raw_cold),
        ('u16_InvCorrDD_WARM', u16_inv_warm, w_u16_raw_warm),
        ('u16_PreStagV6_Bal8p5_Inv_COLD', u16_ps_inv_cold, u16_inv_cold),
        ('u16_PreStagV6_Bal8p5_Inv_WARM', u16_ps_inv_warm, u16_inv_warm),
        ('u16_PreStagV6_Grow12_Inv_COLD', u16_ps_grow_cold, u16_inv_cold),
        ('u16_PreStagV6_Grow12_Inv_WARM', u16_ps_grow_warm, u16_inv_warm),
        ('u16_PreStagV6_Bal8p5_Raw_COLD', u16_ps_raw_cold, w_u16_raw_cold),
        ('u16_PreStagV6_Bal8p5_Raw_WARM', u16_ps_raw_warm, w_u16_raw_warm),
        ('u16_Opt07_GARCH_BalLK_Raw_COLD', u16_garch_raw_cold, u16_rp50_raw_cold),
        ('u16_Opt07_GARCH_BalLK_Raw_WARM', u16_opt07_r3_garch_raw_warm, u16_rp50_raw_warm),
        ('u16_Opt07_CvxGARCH_TC_Raw_COLD', u16_cvx_raw_cold, u16_rp50_raw_cold),
        ('u16_Opt07_CvxGARCH_TC_Raw_WARM', u16_opt07_r4_cvx_raw_warm, u16_rp50_raw_warm),
        ('u16_Opt07_CvxGARCH_TC_Inv_COLD', u16_cvx_inv_cold, u16_rp50_inv_cold),
        ('u16_Opt07_CvxGARCH_TC_Inv_WARM', u16_opt07_r4_cvx_inv_warm, u16_rp50_inv_warm),
    ]:
        t4_A[nm] = _ablation_diag(u16, wo, wb, btc_override=None, end_str=end_u16)

    t4_B: dict[str, Any] = {}
    for nm, wo, wb in [
        ('un16_Raw_Ref', w_un_raw_cold, w_un_raw_cold),
        ('un16_InvCorrDD_COLD', un_inv_cold, w_un_raw_cold),
        ('un16_PreStagV6_Bal8p5_Inv_COLD', un_ps_inv_cold, un_inv_cold),
        ('un16_PreStagV6_Bal8p5_Raw_COLD', un_ps_raw_cold, w_un_raw_cold),
        ('un16_Opt07_GARCH_BalLK_Raw_COLD', un_opt07_r3_garch_raw, un_rp50_raw),
        ('un16_Opt07_CvxGARCH_TC_Raw_COLD', un_opt07_r4_cvx_raw, un_rp50_raw),
        ('un16_Opt07_CvxGARCH_TC_Inv_COLD', un_opt07_r4_cvx_inv, un_rp50_inv),
        ('un16_Fam1_Raw_Ref', un_fam1_vg_cold, un_fam1_vg_cold),
        ('un16_Fam1_PreStagV6_COLD', un_fam1_ps_cold, un_fam1_vg_cold),
        ('un16_Fam1_PreStagV6_WARM_WF6', un_fam1_ps_warm, un_fam1_vg_warm),
        ('un16_Fam1_Opt07_GARCH_COLD', un_fam1_garch_cold, un_fam1_rp50_cold),
        ('un16_Fam1_Opt07_GARCH_WARM_WF6', un_fam1_garch_warm, un_fam1_rp50_warm),
        ('un16_Fam1_Opt07_CvxGARCH_COLD', un_fam1_cvx_cold, un_fam1_rp50_cold),
        ('un16_Fam1_Opt07_CvxGARCH_WARM_WF6', un_fam1_cvx_warm, un_fam1_rp50_warm),
    ]:
        t4_B[nm] = _ablation_diag(unseen, wo, wb, btc_override=unseen_btc_ref, end_str=end_un)

    for lbl, tbl in [('Test 4 [Lockbox A: u16]', t4_A), ('Test 4 [Lockbox B: Unseen-16]', t4_B)]:
        print(f'\n  --- {lbl} ---', flush=True)
        for nm, d in tbl.items():
            f, e, p = d['full_Sep01_Dec11'], d['early_Sep01_Sep10'], d['post_Sep10_Dec11']
            print(
                f"  {nm:36s} | FULL={f['sr_1x']:+.2f}({f['tot_ret_pct']:+5.2f}%,TO={f['to_yr']:4.1f}x) "
                f"| Sep01-10={e['sr_1x']:+.2f}({e['ret_pct']:+5.2f}%,m={e['mean_mult_eff']:.2f}/{e['max_mult_eff']:.2f}) "
                f"| Sep10-Dec11={p['sr_1x']:+.2f}({p['ret_pct']:+5.2f}%,m={p['mean_mult_eff']:.2f}/{p['max_mult_eff']:.2f},pK4={p['pK4h']:4.1f})",
                flush=True,
            )

    def _tally_zero_effect(sections: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
        tally: dict[str, dict[str, int]] = {}
        for lb_name, mapping in sections.items():
            total = 0
            inc0_1x = 0
            above0_1x = 0
            below0_1x = 0
            for rec in mapping.values():
                if isinstance(rec, dict) and 'zero_effect_not_excluded_1x_95ci' in rec:
                    total += 1
                    st = rec.get('epistemic_status_1x')
                    if st == 'ZERO_EFFECT_NOT_EXCLUDED_95CI':
                        inc0_1x += 1
                    elif st == 'BLIND_CI95_ABOVE_ZERO':
                        above0_1x += 1
                    elif st == 'BLIND_CI95_BELOW_ZERO':
                        below0_1x += 1
            tally[lb_name] = {
                'total_strategies': total,
                'ci95_includes_zero_1x': inc0_1x,
                'ci95_strictly_above_zero_1x': above0_1x,
                'ci95_strictly_below_zero_1x': below0_1x,
            }
        return tally

    blind_t2_tally = _tally_zero_effect({
        'lockbox_A_u16_fwd': t2_A,
        'lockbox_B_unseen16_fwd': t2_B,
        'lockbox_C_unseen16_25_26': t2_C,
        'lockbox_Cpre_unseen16_24_25': t2_Cpre,
        'lockbox_D_unseen16_24_26': t2_D,
    })

    elapsed = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        'auditor': 'Overfit-Prosecutor-2 (True Blind Lockbox & Unseen-Coin Lie-Detector)',
        'audit_revision': 'v2_calibrated_cleanroom',
        'elapsed_sec': elapsed,
        'frozen_version_snapshot': snapshot,
        'epistemic_governance': {
            'policy': (
                'Strict 3-tier epistemic separation: (1) reused u16 <= 2026-09 is EXPLORATORY ONLY and cannot '
                'confirm future performance; (2) unseen-coin / forward blind point estimates indicate relative '
                'robustness vs overfit modules; (3) wherever 95% CBB CI contains 0, the zero-effect null is NOT '
                'excluded at 95% confidence and NO deterministic live-return promise is permitted.'
            ),
            'window_overlap_and_dependence': {
                'warning': (
                    'Lockboxes A, B, C, C-pre, and D are NOT independent replications. Do NOT count overlapping '
                    'or same-time slices as independent confirmations.'
                ),
                'shared_time_windows': [
                    'Lockbox A (u16) and Lockbox B (Unseen-16) share the EXACT SAME 102-day time window (2026-09-01..2026-12-11, BTC -43.5% crash).',
                    'Lockboxes C, C-pre, and D (Unseen-16) share the EXACT SAME 2024-01-01..2026-09-01 macro calendar period as exploratory u16 and disjoint u44.',
                ],
                'nested_subset_slices': [
                    'Lockbox D (2024-01-01..2026-09-01, 5844 bars) is the EXACT union of Lockbox C-pre (2024-01-01..2025-09-01, 3654 bars) and Lockbox C (2025-09-01..2026-09-01, 2190 bars).',
                ],
                'distinct_axes_summary': {
                    'non_overlapping_time_regimes': 2,
                    'disjoint_coin_universes': 2,
                },
            },
            'bootstrap_interpretation_rule': (
                'Paired block bootstrap resamples the observed series without imposing H0: delta=0; '
                'use delta_sr_1x and [ci95_lo, ci95_hi] as primary inference and NEVER interpret '
                'boot_pos_diff_frac (or any +1 count adjustment) as a formal null-imposed p-value or true win rate.'
            ),
            'blind_test2_zero_effect_tally_1x': blind_t2_tally,
            'one_way_read_only_no_tuning_feedback': True,
        },
        'dataset_provenance_ledger': {
            'u16_le_2026_09': {
                'bundle': 'checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz',
                'epistemic_tier': 'EXPLORATORY_REUSED_SAMPLE',
                'status': 'EXPLORATORY / 探索性 (heavily reused across V7..V16 + Opt-01..Opt-10; NOT valid for independent future confirmation)',
                'historical_first_look': '2026-11 / V1..V16 development + Opt-01..Opt-10 multi-round optimization',
                'iterative_tuning_reuse_count': 'HIGH (747 distinct / 1,205 OOS / 1,817 grand cumulative)',
                'readonly_recompute_count': 2,
                'overlap_group': 'TIME_2024_2026_09 | COINS_U16',
            },
            'u16_fwd_2026_09_to_12': {
                'bundle': 'checkpoints/rl_crypto_next/blind_oos_audit/u16_4h_blind_forward_202612.npz',
                'epistemic_tier': 'BLIND_LOCKBOX_READ_ONLY',
                'status': 'BLIND LOCKBOX A (shares 2026-09..12 time window with Lockbox B; zero tuning)',
                'historical_first_look_v16': '2026-12-12T20:54 local / rl_crypto_blind_oos_audit_results.json (sha256=da5fbb488990f12a...)',
                'historical_first_look_opt_lab': '2026-12-13T00:29 local / v1 PROSECUTOR_2_BLIND_LIE_DETECTOR.json (sha256=bb9801b0d7760b42...)',
                'iterative_tuning_reuse_count': 0,
                'readonly_recompute_count_v16': 3,
                'readonly_recompute_count_opt_lab': 2,
                'overlap_group': 'TIME_2026_09_12 (SHARED WITH B) | COINS_U16',
            },
            'unseen16_fwd_2026_09_to_12': {
                'bundle': 'checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz',
                'epistemic_tier': 'DOUBLE_BLIND_LOCKBOX_READ_ONLY',
                'status': 'BLIND LOCKBOX B — DOUBLE-BLIND (shares 2026-09..12 time window with Lockbox A; 0/16 coin overlap with u16/u60; zero tuning)',
                'historical_first_look_v16': '2026-12-12T20:54 local / rl_crypto_blind_oos_audit_results.json (sha256=da5fbb488990f12a...)',
                'historical_first_look_opt_lab': '2026-12-13T00:29 local / v1 PROSECUTOR_2_BLIND_LIE_DETECTOR.json (sha256=bb9801b0d7760b42...)',
                'iterative_tuning_reuse_count': 0,
                'readonly_recompute_count_v16': 3,
                'readonly_recompute_count_opt_lab': 2,
                'overlap_group': 'TIME_2026_09_12 (SHARED WITH A) | COINS_UNSEEN16',
            },
            'unseen16_2025_09_to_2026_09': {
                'bundle': 'checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz',
                'epistemic_tier': 'BLIND_LOCKBOX_READ_ONLY',
                'status': 'BLIND LOCKBOX C — 1y Live OI/LSR slice (STRICT SUBSET OF D; shares 2025-09..2026-09 time window with u16; zero tuning)',
                'historical_first_look_v16': '2026-12-12T21:00 local / rl_crypto_blind_oos_audit_results.json (sha256=da5fbb488990f12a...)',
                'historical_first_look_opt_lab': '2026-12-13T00:29 local / v1 PROSECUTOR_2_BLIND_LIE_DETECTOR.json (sha256=bb9801b0d7760b42...)',
                'iterative_tuning_reuse_count': 0,
                'readonly_recompute_count_v16': 3,
                'readonly_recompute_count_opt_lab': 2,
                'overlap_group': 'TIME_2024_2026_09 (SUBSET OF D, SHARED TIME WITH u16/u44) | COINS_UNSEEN16',
            },
            'unseen16_2024_01_to_2025_09_pre_oi': {
                'bundle': 'checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz',
                'epistemic_tier': 'BLIND_LOCKBOX_DEGRADED_FEATURE_REGIME',
                'status': 'BLIND LOCKBOX C-pre — Pre-OI/LSR Degraded Slice (STRICT SUBSET OF D; Price+Funding only; zero tuning)',
                'historical_first_look_v16': '2026-12-12T21:00 local / rl_crypto_blind_oos_audit_results.json (sha256=da5fbb488990f12a...)',
                'historical_first_look_opt_lab': '2026-12-13T00:29 local / v1 PROSECUTOR_2_BLIND_LIE_DETECTOR.json (sha256=bb9801b0d7760b42...)',
                'iterative_tuning_reuse_count': 0,
                'readonly_recompute_count_v16': 3,
                'readonly_recompute_count_opt_lab': 2,
                'overlap_group': 'TIME_2024_2026_09 (SUBSET OF D, SHARED TIME WITH u16/u44) | COINS_UNSEEN16',
            },
            'unseen16_2024_01_to_2026_09_full': {
                'bundle': 'checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz',
                'epistemic_tier': 'BLIND_LOCKBOX_READ_ONLY',
                'status': 'BLIND LOCKBOX D — Full 2.67y Unseen-16 (EXACT UNION OF C-pre + C; shares 2024-01..2026-09 time window with u16/u44; zero tuning)',
                'historical_first_look_v16': '2026-12-12T21:00 local / rl_crypto_blind_oos_audit_results.json (sha256=da5fbb488990f12a...)',
                'historical_first_look_opt_lab': '2026-12-13T00:29 local / v1 PROSECUTOR_2_BLIND_LIE_DETECTOR.json (sha256=bb9801b0d7760b42...)',
                'iterative_tuning_reuse_count': 0,
                'readonly_recompute_count_v16': 3,
                'readonly_recompute_count_opt_lab': 2,
                'overlap_group': 'TIME_2024_2026_09 (UNION OF C-pre + C, SHARED TIME WITH u16/u44) | COINS_UNSEEN16',
            },
        },
        'signal_vs_execution_alignment_audit': alignment_audit,
        'lockboxes': {
            'A_u16_fwd': {'bundle': str(U16_FORWARD_BUNDLE_PATH.relative_to(REPO_ROOT)), 'window': [BLIND_FORWARD_START, end_u16], 'bars_4h': 612},
            'B_unseen16_fwd': {'bundle': str(UNSEEN16_BUNDLE_PATH.relative_to(REPO_ROOT)), 'window': [BLIND_FORWARD_START, end_un], 'bars_4h': 612},
            'C_unseen16_live_oi': {'bundle': str(UNSEEN16_BUNDLE_PATH.relative_to(REPO_ROOT)), 'window': ['2025-09-01', '2026-09-01'], 'bars_4h': 2190},
            'Cpre_unseen16_pre_oi': {'bundle': str(UNSEEN16_BUNDLE_PATH.relative_to(REPO_ROOT)), 'window': ['2024-01-01', '2025-09-01'], 'bars_4h': 3654},
            'D_unseen16_full_2p67y': {'bundle': str(UNSEEN16_BUNDLE_PATH.relative_to(REPO_ROOT)), 'window': ['2024-01-01', '2026-09-01'], 'bars_4h': 5844},
        },
        'test1_opt03_pure_physics': t1_res,
        'test2_opt07_08_09_transforms': {
            'u16_dev_2024_2026_sanity': t2_u16_dev_sanity,
            'seed_bagging_per_family': seed_bag_audit,
            'lockbox_A_u16_fwd': t2_A,
            'lockbox_B_unseen16_fwd': t2_B,
            'lockbox_C_unseen16_25_26': t2_C,
            'lockbox_Cpre_unseen16_24_25': t2_Cpre,
            'lockbox_D_unseen16_24_26': t2_D,
        },
        'controlled_2x2_decomposition': decomp_2x2,
        'test3_linear_4laws_vs_rl': t3_res,
        'test4_coldstart_vs_warm_ablation': {
            'lockbox_A_u16_fwd': t4_A,
            'lockbox_B_unseen16_fwd': t4_B,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding='utf-8')
    digest = _file_sha256(OUT_JSON)
    OUT_JSON.with_suffix('.json.sha256').write_text(f'{digest}  {OUT_JSON.name}\n', encoding='utf-8')
    print(f'\nWrote {OUT_JSON} (SHA-256 {digest}) in {elapsed:.2f}s', flush=True)
    return report


if __name__ == '__main__':
    main()

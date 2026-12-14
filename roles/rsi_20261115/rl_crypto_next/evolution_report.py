"""Unified RL Crypto Next (V1–V6 Anchors + Live V7/V8/V9) Evolution Report & Integrity Ledger."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, load_crypto_bundle

DEFAULT_SUMMARY_JSON = NEXT_RUNS_DIR / 'rl_crypto_next_evolution_summary.json'
COST_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
DSR_N_EFF: tuple[int, ...] = (20, 50, 100, 150, 300)
HAC_DEFAULT_LAGS: int = 6
HAC_BLOCK_LAGS: int = 42
BOOT_DEFAULT_BLOCK_BARS: int = 42
BOOT_DEFAULT_REPS: int = 2000
SPA_DEFAULT_MEAN_BLOCK: float = 42.0
SPA_DEFAULT_REPS: int = 5000
DEFAULT_STAT_SEED: int = 20261115

# Exact verified historical V1–V6 milestone anchors (from verified rl_crypto_evolution_summary.json SHA 08c40344...)
HISTORICAL_V1_V6_ANCHORS: list[dict] = [
    {
        'generation': 'V1', 'gen_num': 1, 'model': 'RL_Crypto_V1_OddSymPPO_CryptoReward',
        'algorithm': 'On-Policy PPO (V1–V3)', 'role': 'V1 Baseline (OddSym PPO)', 'is_anchor': True,
        'sr_0x': 0.81, 'sr_1x': -0.17, 'sr_2x': -1.15, 'sr_3x': -2.13, 'break_even_x': 0.83,
        'ex_btc_asr': -0.24, 'nw_t': -0.39, 'nw_p': 0.6981, 'calmar': -0.11, 'mdd_pct': -15.3,
        'ann_turnover_x': 185.6, 'ex_trx_1x_sr': None, 'ex_trx_2x_sr': None, 'xrp_pnl_pct': 0.83,
        'pos_coins': 9, 'total_coins': 16, 'pos_folds': None, 'total_folds': 6,
        'bear_sr': 0.30, 'jul_aug_2026_sr': None, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
    {
        'generation': 'V2', 'gen_num': 2, 'model': 'V2_WtEns_OddSym_12S',
        'algorithm': 'On-Policy PPO (V1–V3)', 'role': 'V2 Reward Calib. (12S)', 'is_anchor': True,
        'sr_0x': 2.03, 'sr_1x': 1.39, 'sr_2x': 0.75, 'sr_3x': 0.12, 'break_even_x': 3.18,
        'ex_btc_asr': 1.61, 'nw_t': 2.67, 'nw_p': 0.0078, 'calmar': 1.52, 'mdd_pct': -3.8,
        'ann_turnover_x': 62.2, 'ex_trx_1x_sr': None, 'ex_trx_2x_sr': None, 'xrp_pnl_pct': -4.42,
        'pos_coins': 10, 'total_coins': 16, 'pos_folds': None, 'total_folds': 6,
        'bear_sr': 1.74, 'jul_aug_2026_sr': None, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
    {
        'generation': 'V3', 'gen_num': 3, 'model': 'V3_WtEns_16S_CorrRetarget',
        'algorithm': 'On-Policy PPO (V1–V3)', 'role': 'V3 Cost+CorrRetarget (16S)', 'is_anchor': True,
        'sr_0x': 1.39, 'sr_1x': 1.25, 'sr_2x': 1.11, 'sr_3x': 0.97, 'break_even_x': 9.86,
        'ex_btc_asr': 1.41, 'nw_t': 2.23, 'nw_p': 0.0260, 'calmar': 1.26, 'mdd_pct': -8.8,
        'ann_turnover_x': 28.4, 'ex_trx_1x_sr': 0.87, 'ex_trx_2x_sr': 0.74, 'xrp_pnl_pct': -10.44,
        'pos_coins': 10, 'total_coins': 16, 'pos_folds': 5, 'total_folds': 6,
        'bear_sr': 1.38, 'jul_aug_2026_sr': -1.93, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
    {
        'generation': 'V4', 'gen_num': 4, 'model': 'V4_WtEns_16S_CorrRetarget',
        'algorithm': 'Diff. OddSym-SHAC (V4)', 'role': 'V4 SHAC+SAC CorrRetarget (16S)', 'is_anchor': True,
        'sr_0x': 1.86, 'sr_1x': 1.70, 'sr_2x': 1.54, 'sr_3x': 1.37, 'break_even_x': 11.52,
        'ex_btc_asr': 1.92, 'nw_t': 2.90, 'nw_p': 0.0039, 'calmar': 1.62, 'mdd_pct': -9.3,
        'ann_turnover_x': 31.8, 'ex_trx_1x_sr': 1.04, 'ex_trx_2x_sr': 0.90, 'xrp_pnl_pct': -9.21,
        'pos_coins': 10, 'total_coins': 16, 'pos_folds': 5, 'total_folds': 6,
        'bear_sr': 1.97, 'jul_aug_2026_sr': -3.17, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
    {
        'generation': 'V5', 'gen_num': 5, 'model': 'V5_WtEns_16S_Raw',
        'algorithm': '60->16 CVaR-SHAC (V5)', 'role': 'V5 1x / Ex-BTC Benchmark (Pure RL)', 'is_anchor': True,
        'sr_0x': 2.045, 'sr_1x': 1.825, 'sr_2x': 1.606, 'sr_3x': 1.386, 'break_even_x': 9.31,
        'ex_btc_asr': 2.1925, 'nw_t': 3.22, 'nw_p': 0.0013, 'calmar': 1.90, 'mdd_pct': -5.38,
        'ann_turnover_x': 28.2, 'ex_trx_1x_sr': 1.13, 'ex_trx_2x_sr': 0.93, 'xrp_pnl_pct': -4.09,
        'pos_coins': 11, 'total_coins': 16, 'pos_folds': 5, 'total_folds': 6,
        'bear_sr': 2.36, 'jul_aug_2026_sr': -3.70, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
    {
        'generation': 'GrandRL_V5', 'gen_num': 5, 'model': 'V2V3V4V5_GrandRL_WtEns_CorrRetarget',
        'algorithm': 'Cross-Gen V2-V5 (60S)', 'role': 'V5 2x/3x/Calmar Benchmark (60S)', 'is_anchor': True,
        'sr_0x': 1.878, 'sr_1x': 1.764, 'sr_2x': 1.650, 'sr_3x': 1.536, 'break_even_x': 16.47,
        'ex_btc_asr': 1.951, 'nw_t': 2.97, 'nw_p': 0.0030, 'calmar': 2.30, 'mdd_pct': -6.93,
        'ann_turnover_x': 22.9, 'ex_trx_1x_sr': 1.07, 'ex_trx_2x_sr': 0.96, 'xrp_pnl_pct': -12.85,
        'pos_coins': 9, 'total_coins': 16, 'pos_folds': 5, 'total_folds': 6,
        'bear_sr': 2.06, 'jul_aug_2026_sr': -3.07, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
    {
        'generation': 'V6', 'gen_num': 6, 'model': 'V6_Fam2_60to16_PriceCrowd_NoFunding_24h',
        'algorithm': 'Orthogonal + SG (V6)', 'role': 'V6 Squeeze Resilience (Mask Carry)', 'is_anchor': True,
        'sr_0x': 1.348, 'sr_1x': 1.073, 'sr_2x': 0.798, 'sr_3x': 0.52, 'break_even_x': 4.90,
        'ex_btc_asr': 1.31, 'nw_t': 2.15, 'nw_p': 0.0322, 'calmar': 0.94, 'mdd_pct': -4.5,
        'ann_turnover_x': 25.2, 'ex_trx_1x_sr': 0.36, 'ex_trx_2x_sr': 0.12, 'xrp_pnl_pct': -6.26,
        'pos_coins': 10, 'total_coins': 16, 'pos_folds': 4, 'total_folds': 6,
        'bear_sr': 1.66, 'jul_aug_2026_sr': -0.25, 'bars_4h': 5844, 'exact_fp32_zero': True,
    },
]

HISTORICAL_ALGO_STATS: list[dict] = [
    {'label': 'On-Policy\nPPO (V1–V3)', 'mean': 0.263, 'std': 0.7313, 'pos': 20, 'tot': 30, 'srs': None},
    {'label': 'Off-Policy\nSAC (V4)', 'mean': 0.4075, 'std': 0.8978, 'pos': 2, 'tot': 4, 'srs': None},
    {'label': 'Diff. SHAC\n(V4)', 'mean': 1.1663, 'std': 0.2648, 'pos': 12, 'tot': 12, 'srs': None},
    {'label': '60->16 CVaR\n(V5)', 'mean': 1.3522, 'std': 0.3326, 'pos': 16, 'tot': 16, 'srs': None},
    {
        'label': 'Orthog+SG\n(V6)', 'mean': 0.6180, 'std': 0.5213, 'pos': 14, 'tot': 16,
        'srs': [-0.3985, -0.1212, 0.1331, 0.2003, 0.0577, 0.7457, 1.3903, 0.903, 0.4538, 1.0503, 1.2354, 0.7598, 0.4846, 1.0468, 1.0431, 0.9033],
    },
]


def _extract_record(gen_num: int, model_name: str, entry: dict, kind: str) -> dict:
    m = entry['metrics']
    c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
    nw = c1.get('newey_west_ex_btc', {})
    sp = m.get('subperiods_6', {})
    jul_aug = sp.get('26JulAug', {}).get('sharpe_4h_1x')
    eq_probe = entry.get('equivariance_probe') or {}
    ss_vals = [float(x['sharpe_4h_1x']) for x in entry.get('per_seed_summary', [])]
    return {
        'generation': f'V{gen_num}',
        'gen_num': gen_num,
        'model': model_name,
        'kind': kind,
        'algorithm': f'RL Crypto V{gen_num}',
        'role': entry.get('primary_tag') or kind,
        'is_anchor': False,
        'sr_0x': round(float(sb['sharpe_4h_0x']), 4),
        'sr_1x': round(float(c1['sharpe_4h']), 4),
        'sr_2x': round(float(c2['sharpe_4h']), 4),
        'sr_3x': round(float(sb['sharpe_4h_3x']), 4),
        'break_even_x': round(float(sb['break_even_x']), 3),
        'ex_btc_asr': round(float(c1['ex_btc_alpha_sharpe_1d']), 4),
        'nw_t': round(float(nw.get('t_alpha_nw', 0.0)), 3),
        'nw_p': round(float(nw.get('p_alpha_nw', 1.0)), 6),
        'calmar': round(float(c1['calmar']), 3),
        'mdd_pct': round(float(c1['mdd_pct']), 2),
        'ann_ret_pct': round(float(c1['ann_ret_pct']), 2),
        'ann_vol_pct': round(float(c1['ann_vol_pct']), 2),
        'ann_turnover_x': round(float(c1['ann_turnover_x']), 2),
        'price_pnl_pct': round(float(c1['price_pnl_pct']), 2),
        'funding_pnl_pct': round(float(c1['funding_pnl_pct']), 2),
        'ex_trx_1x_sr': round(float(sb['ex_trx_1x_sr']), 4),
        'ex_trx_2x_sr': round(float(sb['ex_trx_2x_sr']), 4),
        'ex_top1_1x_sr': round(float(sb['ex_top1_1x_sr']), 4),
        'xrp_pnl_pct': round(float(sb['xrp_net_pnl_pct']), 2),
        'pos_coins': int(sb['pos_coins']),
        'total_coins': int(sb['total_coins']),
        'pos_folds': int(sb['pos_folds']),
        'total_folds': int(sb['total_folds']),
        'bear_sr': round(float(m['bear_sr_1x']), 4),
        'jul_aug_2026_sr': round(float(jul_aug), 4) if jul_aug is not None else None,
        'single_seed_values': ss_vals,
        'bars_4h': int(c1.get('bars_4h', 5844)),
        'exact_fp32_zero': bool(eq_probe.get('exact_fp32_zero', True)),
    }


def _extract_oos_cost_returns(
    bundle,
    weights_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1x/2x/3x 4h OOS net return series matching core_env._calc_metrics_for_cost."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_idx], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    gross = np.sum(
        we * np.asarray(bundle.ret1[oix], dtype=np.float64)
        - we * np.asarray(bundle.funding[oix], dtype=np.float64),
        axis=1,
    )
    cost = (
        float(fee_rate) * np.sum(dw, axis=1)
        + float(impact_coef) * np.sum(np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64) * (dw ** 1.5), axis=1)
    )
    return gross - cost, gross - 2.0 * cost, gross - 3.0 * cost


def load_live_oos_returns(
    records: list[dict],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_cache_path: Path | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load exact 1x/2x/3x OOS 4h net return arrays for every live record with a frozen checkpoint."""
    live_recs = [r for r in records if not r.get('is_anchor')]
    if not live_recs:
        return {}
    bpath = bundle_cache_path or (BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    if not bpath.is_file():
        return {}
    bundle = load_crypto_bundle(cache_path=bpath)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for r in live_recs:
        gen = int(r['gen_num'])
        mname = str(r['model'])
        p = ckpt_root / f'v{gen}' / f'{mname}_oos.npz'
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            if 'weights_4h' in z:
                w = np.asarray(z['weights_4h'], dtype=np.float32)
            elif 'val_gated_weights' in z:
                w = np.asarray(z['val_gated_weights'], dtype=np.float32)
            elif 'seed_weights' in z:
                w = np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
            else:
                continue
        out[mname] = _extract_oos_cost_returns(bundle, w)
    return out


def compute_gmm_hac_sharpe_moments(returns: np.ndarray, *, lags: int = HAC_DEFAULT_LAGS) -> dict:
    """W4_16: Exact 2-moment GMM Bartlett HAC non-normal Sharpe variance & empirical moments."""
    r = np.asarray(returns, dtype=np.float64)
    n = int(len(r))
    if n < 3:
        raise ValueError(f'Expected at least 3 observations, got {n}')
    lags_eff = max(0, min(int(lags), n - 2))
    mu = float(np.mean(r))
    sd_sample = float(np.std(r, ddof=1))
    sd_pop = float(np.std(r, ddof=0))
    sr_bar = mu / sd_sample if sd_sample > 1e-12 else 0.0
    sr_pop = mu / sd_pop if sd_pop > 1e-12 else 0.0
    denom = float(max(n - 1, 1))
    if sd_pop <= 1e-12:
        se0 = math.sqrt(1.0 / denom)
        return {
            'n_obs': n, 'lags': lags_eff, 'sr_bar': 0.0, 'sr_ann': 0.0,
            'skew': 0.0, 'kurt': 3.0, 'excess_kurt': 0.0, 'acf_lag1': 0.0,
            'omega_gauss': 1.0, 'omega_iid_nonnormal': 1.0, 'omega_hac': 1.0,
            'vr_hac_vs_gauss': 1.0, 'vr_hac_vs_nonnormal': 1.0,
            'se_gauss': se0, 'se_iid_nonnormal': se0, 'se_hac': se0,
        }
    z = (r - mu) / sd_pop
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    u = z - 0.5 * sr_pop * (z * z - 1.0)
    omega_nn = float(np.mean(u * u))
    omega_hac = omega_nn
    for lag in range(1, lags_eff + 1):
        w = 1.0 - float(lag) / float(lags_eff + 1)
        omega_hac += 2.0 * w * float(np.dot(u[lag:], u[:-lag]) / float(n))
    omega_gauss = 1.0 + 0.5 * (sr_bar ** 2)
    omega_hac = max(omega_hac, 1e-12)
    return {
        'n_obs': n, 'lags': lags_eff, 'sr_bar': sr_bar, 'sr_ann': sr_bar * math.sqrt(float(BARS_PER_YEAR)),
        'skew': skew, 'kurt': kurt, 'excess_kurt': kurt - 3.0,
        'acf_lag1': float(np.dot(z[1:], z[:-1]) / float(n)),
        'omega_gauss': omega_gauss, 'omega_iid_nonnormal': omega_nn, 'omega_hac': omega_hac,
        'vr_hac_vs_gauss': omega_hac / max(omega_gauss, 1e-12),
        'vr_hac_vs_nonnormal': omega_hac / max(omega_nn, 1e-12),
        'se_gauss': math.sqrt(max(omega_gauss, 1e-12) / denom),
        'se_iid_nonnormal': math.sqrt(max(omega_nn, 1e-12) / denom),
        'se_hac': math.sqrt(omega_hac / denom),
    }


def _dsr_probs_from_se(sr_bar: float, se: float, disp: float, n_eff_grid: tuple[int, ...]) -> dict[str, float]:
    normal = NormalDist()
    gamma_em = 0.5772156649015329
    probs: dict[str, float] = {}
    for n_eff in n_eff_grid:
        bench = disp * (
            (1.0 - gamma_em) * normal.inv_cdf(1.0 - 1.0 / n_eff)
            + gamma_em * normal.inv_cdf(1.0 - 1.0 / (math.e * n_eff))
        ) if (disp > 0.0 and n_eff > 1) else 0.0
        probs[str(n_eff)] = round(float(min(max(normal.cdf((sr_bar - bench) / max(se, 1e-12)), 0.0), 1.0)), 5)
    return probs


def compute_cumulative_dsr(
    records: list[dict],
    *,
    prior_trial_offset: int = 34,
    n_eff_grid: tuple[int, ...] = DSR_N_EFF,
    returns_by_model: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    hac_lags: int = HAC_DEFAULT_LAGS,
    block_hac_lags: int = HAC_BLOCK_LAGS,
) -> dict:
    """W4_16 Exact GMM Bartlett HAC non-normal DSR (Gaussian IID fallback for V1-V6 anchors without returns)."""
    ann = math.sqrt(float(BARS_PER_YEAR))
    bar_srs_all = [float(r['sr_1x']) / ann for r in records]
    disp_all = float(np.std(bar_srs_all, ddof=1)) if len(bar_srs_all) >= 2 else 0.0
    live_bar_srs = [float(r['sr_1x']) / ann for r in records if not r.get('is_anchor')]
    disp_live = float(np.std(live_bar_srs, ddof=1)) if len(live_bar_srs) >= 2 else disp_all
    bar_srs_2x_all = [float(r['sr_2x']) / ann for r in records]
    disp_2x_all = float(np.std(bar_srs_2x_all, ddof=1)) if len(bar_srs_2x_all) >= 2 else 0.0
    live_bar_srs_2x = [float(r['sr_2x']) / ann for r in records if not r.get('is_anchor')]
    disp_2x_live = float(np.std(live_bar_srs_2x, ddof=1)) if len(live_bar_srs_2x) >= 2 else disp_2x_all

    corr_meta: dict[str, float | int] = {}
    if returns_by_model and len(returns_by_model) >= 2:
        mat = np.vstack([np.asarray(v[0], dtype=np.float64) for v in returns_by_model.values()])
        cmat = np.corrcoef(mat)
        iu = np.triu_indices(cmat.shape[0], k=1)
        mean_rho = float(np.mean(cmat[iu]))
        eigs = np.maximum(np.linalg.eigvalsh(cmat), 0.0)
        pr = float((np.sum(eigs) ** 2) / max(float(np.sum(eigs ** 2)), 1e-12))
        corr_meta = {
            'n_live_return_models': int(mat.shape[0]),
            'mean_pairwise_corr': round(mean_rho, 4),
            'n_eff_corr': round(float(1.0 + (mat.shape[0] - 1) * (1.0 - mean_rho)), 2),
            'eigen_participation_ratio': round(pr, 2),
        }

    out: dict[str, dict] = {}
    for r in records:
        mname = r['model']
        sr_bar = float(r['sr_1x']) / ann
        n_obs = max(int(r.get('bars_4h') or 5844), 10)
        se_gauss = math.sqrt(max(1.0 + 0.5 * (sr_bar ** 2), 1e-12) / max(n_obs - 1, 1))
        if returns_by_model and mname in returns_by_model:
            r1, r2, _ = returns_by_model[mname]
            m6 = compute_gmm_hac_sharpe_moments(r1, lags=hac_lags)
            m42 = compute_gmm_hac_sharpe_moments(r1, lags=block_hac_lags)
            m6_2x = compute_gmm_hac_sharpe_moments(r2, lags=hac_lags)
            out[mname] = {
                'generation': r['generation'],
                'sr_1x': r['sr_1x'],
                'sr_2x': r['sr_2x'],
                'dsr_method': f'exact_gmm_hac_l{hac_lags}',
                'skew': round(m6['skew'], 4),
                'kurt': round(m6['kurt'], 2),
                'acf_lag1': round(m6['acf_lag1'], 4),
                'vr_hac6_vs_gauss': round(m6['vr_hac_vs_gauss'], 4),
                'vr_hac42_vs_gauss': round(m42['vr_hac_vs_gauss'], 4),
                'se_ann_gauss': round(m6['se_gauss'] * ann, 4),
                'se_ann_hac6': round(m6['se_hac'] * ann, 4),
                'se_ann_hac42': round(m42['se_hac'] * ann, 4),
                'dsr_by_n_eff': _dsr_probs_from_se(m6['sr_bar'], m6['se_hac'], disp_all, n_eff_grid),
                'dsr_by_n_eff_live_pool': _dsr_probs_from_se(m6['sr_bar'], m6['se_hac'], disp_live, n_eff_grid),
                'dsr_by_n_eff_hac42': _dsr_probs_from_se(m42['sr_bar'], m42['se_hac'], disp_all, n_eff_grid),
                'dsr_by_n_eff_2x': _dsr_probs_from_se(m6_2x['sr_bar'], m6_2x['se_hac'], disp_2x_all, n_eff_grid),
                'dsr_by_n_eff_2x_live_pool': _dsr_probs_from_se(m6_2x['sr_bar'], m6_2x['se_hac'], disp_2x_live, n_eff_grid),
                'dsr_by_n_eff_gaussian_iid': _dsr_probs_from_se(m6['sr_bar'], m6['se_gauss'], disp_all, n_eff_grid),
            }
        else:
            out[mname] = {
                'generation': r['generation'],
                'sr_1x': r['sr_1x'],
                'sr_2x': r['sr_2x'],
                'dsr_method': 'gaussian_iid_anchor_fallback',
                'dsr_by_n_eff': _dsr_probs_from_se(sr_bar, se_gauss, disp_all, n_eff_grid),
            }

    return {
        'n_eff_grid': list(n_eff_grid),
        'hac_lags': int(hac_lags),
        'block_hac_lags': int(block_hac_lags),
        'n_records': len(records),
        'prior_v1_v6_trials': prior_trial_offset,
        'per_bar_sr_dispersion': round(disp_all, 6),
        'per_bar_sr_dispersion_live_only': round(disp_live, 6),
        'per_bar_sr_dispersion_2x': round(disp_2x_all, 6),
        'per_bar_sr_dispersion_2x_live_only': round(disp_2x_live, 6),
        'correlation_structure': corr_meta,
        'models': out,
    }


def make_circular_block_indices(
    n_obs: int,
    *,
    block_bars: int = BOOT_DEFAULT_BLOCK_BARS,
    n_reps: int = BOOT_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    b = max(int(block_bars), 1)
    n_blocks = (int(n_obs) + b - 1) // b
    starts = rng.integers(0, int(n_obs), size=(int(n_reps), n_blocks))
    offsets = np.arange(b, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(int(n_reps), n_blocks * b)[:, :int(n_obs)] % int(n_obs)
    return idx.astype(np.int32)


def compute_circular_block_bootstrap_cis(
    returns_1x: np.ndarray,
    returns_2x: np.ndarray,
    *,
    block_bars: int = BOOT_DEFAULT_BLOCK_BARS,
    n_reps: int = BOOT_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
    indices: np.ndarray | None = None,
    chunk_size: int = 250,
) -> dict:
    r1 = np.asarray(returns_1x, dtype=np.float64)
    r2 = np.asarray(returns_2x, dtype=np.float64)
    n_obs = len(r1)
    idx = indices if indices is not None else make_circular_block_indices(n_obs, block_bars=block_bars, n_reps=n_reps, seed=seed)
    b_reps = int(idx.shape[0])
    ann = math.sqrt(float(BARS_PER_YEAR))
    years = float(n_obs) / float(BARS_PER_YEAR)
    log1p_r1 = np.log(np.maximum(1.0 + r1, 1e-6))

    sr1_b = np.empty(b_reps, dtype=np.float64)
    sr2_b = np.empty(b_reps, dtype=np.float64)
    ret_b = np.empty(b_reps, dtype=np.float64)
    mdd_b = np.empty(b_reps, dtype=np.float64)
    cal_b = np.empty(b_reps, dtype=np.float64)

    for s in range(0, b_reps, int(chunk_size)):
        e = min(s + int(chunk_size), b_reps)
        ix = idx[s:e]
        x1, x2 = r1[ix], r2[ix]
        sd1 = np.std(x1, axis=1, ddof=1)
        sd2 = np.std(x2, axis=1, ddof=1)
        sr1_b[s:e] = np.where(sd1 > 1e-12, np.mean(x1, axis=1) / np.where(sd1 > 1e-12, sd1, 1.0) * ann, 0.0)
        sr2_b[s:e] = np.where(sd2 > 1e-12, np.mean(x2, axis=1) / np.where(sd2 > 1e-12, sd2, 1.0) * ann, 0.0)
        leq = np.cumsum(log1p_r1[ix], axis=1)
        lpk = np.maximum.accumulate(leq, axis=1)
        mdd_c = np.expm1(np.min(leq - lpk, axis=1)) * 100.0
        ret_c = np.expm1(leq[:, -1] / max(years, 1e-4)) * 100.0
        ret_b[s:e] = ret_c
        mdd_b[s:e] = mdd_c
        cal_b[s:e] = ret_c / np.maximum(-mdd_c, 1e-4)

    def _pack(arr: np.ndarray, digits: int) -> dict:
        return {
            'boot_mean': round(float(np.mean(arr)), digits),
            'boot_se': round(float(np.std(arr, ddof=1)), digits),
            'ci95': [round(float(np.quantile(arr, 0.025)), digits), round(float(np.quantile(arr, 0.975)), digits)],
            'p_gt_0': round(float(np.mean(arr > 0.0)), 4),
        }

    return {
        'n_reps': b_reps, 'block_bars': int(block_bars),
        'sr_1x': _pack(sr1_b, 4), 'sr_2x': _pack(sr2_b, 4),
        'ann_ret_pct': _pack(ret_b, 2), 'mdd_pct': _pack(mdd_b, 2), 'calmar': _pack(cal_b, 3),
    }


def make_stationary_bootstrap_counts(
    n_obs: int,
    *,
    mean_block: float = SPA_DEFAULT_MEAN_BLOCK,
    n_reps: int = SPA_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
    chunk_size: int = 500,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    q = 1.0 / max(float(mean_block), 1.0)
    counts = np.zeros((int(n_reps), int(n_obs)), dtype=np.float64)
    for s in range(0, int(n_reps), int(chunk_size)):
        e = min(s + int(chunk_size), int(n_reps))
        b = e - s
        idx = np.empty((b, int(n_obs)), dtype=np.int32)
        idx[:, 0] = rng.integers(0, int(n_obs), size=b, dtype=np.int32)
        new_blk = rng.random((b, int(n_obs) - 1)) < q
        rand_starts = rng.integers(0, int(n_obs), size=(b, int(n_obs) - 1), dtype=np.int32)
        for t in range(1, int(n_obs)):
            idx[:, t] = np.where(new_blk[:, t - 1], rand_starts[:, t - 1], (idx[:, t - 1] + 1) % int(n_obs))
        rows = np.repeat(np.arange(b, dtype=np.int32), int(n_obs))
        np.add.at(counts[s:e], (rows, idx.ravel()), 1.0)
    return counts


def _hansen_stationary_bootstrap_omega(D: np.ndarray, mean_block: float) -> np.ndarray:
    _, n = D.shape
    q = 1.0 / max(float(mean_block), 1.0)
    dc = D - np.mean(D, axis=1, keepdims=True)
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(dc, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :n] / float(n)
    lags = np.arange(1, n, dtype=np.float64)
    one_m_q = 1.0 - q
    kappa = ((n - lags) / float(n)) * (one_m_q ** lags) + (lags / float(n)) * (one_m_q ** (n - lags))
    return np.sqrt(np.maximum(acf[:, 0] + 2.0 * (acf[:, 1:] @ kappa), 1e-18))


def compute_stationary_bootstrap_rc_spa(
    returns_matrix: np.ndarray,
    model_names: list[str],
    *,
    mean_block: float = SPA_DEFAULT_MEAN_BLOCK,
    n_reps: int = SPA_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
    counts: np.ndarray | None = None,
) -> dict:
    D = np.asarray(returns_matrix, dtype=np.float64)
    K, n = D.shape
    C = counts if counts is not None else make_stationary_bootstrap_counts(n, mean_block=mean_block, n_reps=n_reps, seed=seed)
    B = int(C.shape[0])
    sqrt_n = math.sqrt(float(n))
    ann = math.sqrt(float(BARS_PER_YEAR))

    d_bar = np.mean(D, axis=1)
    omega = _hansen_stationary_bootstrap_omega(D, mean_block=mean_block)
    t_stats = sqrt_n * d_bar / omega
    d_bar_star = (C @ D.T) / float(n)

    t_rc_obs = float(np.max(sqrt_n * d_bar))
    t_rc_star = np.max(sqrt_n * (d_bar_star - d_bar[None, :]), axis=1)
    p_rc = float(np.mean(t_rc_star > t_rc_obs))

    t_spa_obs = float(max(float(np.max(t_stats)), 0.0))
    thresh = -math.sqrt(2.0 * math.log(math.log(float(n))))

    def _p_spa(g_vec: np.ndarray) -> float:
        z_star = sqrt_n * (d_bar_star - g_vec[None, :]) / omega[None, :]
        return float(np.mean(np.maximum(np.max(z_star, axis=1), 0.0) > t_spa_obs))

    p_spa_l = _p_spa(np.maximum(d_bar, 0.0))
    p_spa_c = _p_spa(np.where(t_stats >= thresh, d_bar, 0.0))
    p_spa_u = _p_spa(d_bar)

    sd_obs = np.std(D, axis=1, ddof=1)
    sr_obs = np.where(sd_obs > 1e-12, d_bar / np.where(sd_obs > 1e-12, sd_obs, 1.0), 0.0)
    max_sr_obs = float(np.max(sr_obs))
    d0 = D - d_bar[:, None]
    mu0_star = (C @ d0.T) / float(n)
    m20_star = (C @ (d0 * d0).T) / float(n)
    var0_star = np.maximum((float(n) / float(n - 1)) * (m20_star - mu0_star * mu0_star), 1e-18)
    p_sr_rc = float(np.mean(np.max(mu0_star / np.sqrt(var0_star), axis=1) > max_sr_obs))

    return {
        'n_models': int(K), 'n_obs': int(n), 'n_reps': B, 'mean_block_bars': float(mean_block),
        'best_rc_model': model_names[int(np.argmax(d_bar))], 'p_white_rc': round(p_rc, 5),
        'best_spa_model': model_names[int(np.argmax(t_stats))], 't_spa_obs': round(t_spa_obs, 4),
        'p_spa_lower': round(p_spa_l, 5), 'p_spa_consistent': round(p_spa_c, 5), 'p_spa_upper': round(p_spa_u, 5),
        'best_sr_model': model_names[int(np.argmax(sr_obs))], 'max_sr_ann': round(max_sr_obs * ann, 4),
        'p_sharpe_rc': round(p_sr_rc, 5),
    }


def compute_statistical_rigor_suite(
    records: list[dict],
    returns_by_model: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    boot_block_bars: int = BOOT_DEFAULT_BLOCK_BARS,
    boot_reps: int = BOOT_DEFAULT_REPS,
    spa_mean_block: float = SPA_DEFAULT_MEAN_BLOCK,
    spa_reps: int = SPA_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
) -> dict:
    live_names = [r['model'] for r in records if (not r.get('is_anchor')) and (r['model'] in returns_by_model)]
    if not live_names:
        return {'enabled': False, 'reason': 'no_live_checkpoints'}

    n_obs = int(len(returns_by_model[live_names[0]][0]))
    boot_idx = make_circular_block_indices(n_obs, block_bars=boot_block_bars, n_reps=boot_reps, seed=seed)
    boot_cis = {
        m: compute_circular_block_bootstrap_cis(
            returns_by_model[m][0], returns_by_model[m][1], block_bars=boot_block_bars, indices=boot_idx,
        )
        for m in live_names
    }
    spa_counts = make_stationary_bootstrap_counts(n_obs, mean_block=spa_mean_block, n_reps=spa_reps, seed=seed)
    fam_names = [r['model'] for r in records if r.get('kind') == 'family' and r['model'] in returns_by_model]
    ens_names = [r['model'] for r in records if r.get('kind') == 'ensemble' and r['model'] in returns_by_model]

    spa_out: dict[str, dict] = {}
    for scope_lbl, nms in [('all_live', live_names), ('families_only', fam_names), ('ensembles_only', ens_names)]:
        if not nms:
            continue
        spa_out[scope_lbl] = {}
        for cost_idx, cost_lbl in [(0, '1x'), (1, '2x'), (2, '3x')]:
            mat = np.vstack([returns_by_model[m][cost_idx] for m in nms])
            spa_out[scope_lbl][cost_lbl] = compute_stationary_bootstrap_rc_spa(
                mat, nms, mean_block=spa_mean_block, counts=spa_counts,
            )

    return {
        'enabled': True, 'seed': int(seed), 'n_live_models_verified': len(live_names),
        'circular_block_bootstrap_95ci': {
            'block_bars': int(boot_block_bars), 'n_reps': int(boot_reps),
            'n_models_1x_ci_lo_gt_0': int(sum(1 for v in boot_cis.values() if v['sr_1x']['ci95'][0] > 0.0)),
            'n_models_2x_ci_lo_gt_0': int(sum(1 for v in boot_cis.values() if v['sr_2x']['ci95'][0] > 0.0)),
            'models': boot_cis,
        },
        'white_rc_hansen_spa': spa_out,
    }


def build_evolution_report(
    *,
    runs_dir: Path = NEXT_RUNS_DIR,
    out_json: Path = DEFAULT_SUMMARY_JSON,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_cache_path: Path | None = None,
    run_bootstrap_spa: bool = True,
    hac_lags: int = HAC_DEFAULT_LAGS,
    boot_reps: int = BOOT_DEFAULT_REPS,
    spa_reps: int = SPA_DEFAULT_REPS,
    stat_seed: int = DEFAULT_STAT_SEED,
) -> dict:
    source_ledger: dict[str, dict] = {}
    live_records: list[dict] = []
    live_gens: list[int] = []
    algo_stats = list(HISTORICAL_ALGO_STATS)
    data_shas: set[str] = set()

    for gen in range(7, 19):
        p = runs_dir / f'rl_crypto_v{gen}_results.json'
        if not p.is_file():
            continue
        live_gens.append(gen)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        sc = p.with_suffix('.json.sha256')
        sc_ok = (sc.read_text(encoding='utf-8').strip().split()[0] == digest) if sc.is_file() else False
        source_ledger[f'V{gen}'] = {'path': str(p), 'sha256': digest, 'sha256_sidecar_match': sc_ok}

        d = json.loads(p.read_text(encoding='utf-8'))
        if d.get('data_sha256'):
            data_shas.add(str(d['data_sha256']))
        if d.get('gpu_name'):
            source_ledger[f'V{gen}']['gpu_name'] = d['gpu_name']
            source_ledger[f'V{gen}']['device'] = d.get('device')

        gen_seed_srs: list[float] = []
        for fn, fe in d.get('families', {}).items():
            rec = _extract_record(gen, fn, fe, 'family')
            live_records.append(rec)
            gen_seed_srs.extend(rec['single_seed_values'])
        for en, ee in d.get('ensembles', {}).items():
            live_records.append(_extract_record(gen, en, ee, 'ensemble'))

        if gen_seed_srs:
            arr = np.asarray(gen_seed_srs, dtype=np.float64)
            pos_n = int(np.sum(arr > 0.0))
            lbl_map = {
                7: 'V7\nDualStrm',
                8: 'V8\nTempCnv',
                9: 'V9\nCPU Apex',
                10: 'V10\nGPU Q9',
                11: 'V11\nBagged',
                12: 'V12\nOrtho48h',
                13: 'V13\nFiLM+S36',
                14: 'V14\nMultiAlpha',
                15: 'V15\nRegimeOpt',
                16: 'V16\nGrandApex',
            }
            algo_stats.append({
                'label': lbl_map.get(gen, f'V{gen}\nGPU'),
                'mean': round(float(np.mean(arr)), 4),
                'std': round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
                'pos': pos_n,
                'tot': len(gen_seed_srs),
                'srs': [round(float(x), 4) for x in arr.tolist()],
            })

    all_records = list(HISTORICAL_V1_V6_ANCHORS) + live_records
    returns_by_model = load_live_oos_returns(all_records, ckpt_root=ckpt_root, bundle_cache_path=bundle_cache_path)
    dsr = compute_cumulative_dsr(all_records, returns_by_model=returns_by_model, hac_lags=hac_lags)
    stat_rigor = (
        compute_statistical_rigor_suite(all_records, returns_by_model, boot_reps=boot_reps, spa_reps=spa_reps, seed=stat_seed)
        if (run_bootstrap_spa and returns_by_model) else {'enabled': False}
    )
    best_1x = max(all_records, key=lambda r: r['sr_1x'])
    best_2x = max(all_records, key=lambda r: r['sr_2x'])
    best_3x = max(all_records, key=lambda r: r['sr_3x'])
    best_calmar = max(all_records, key=lambda r: r['calmar'])
    best_asr = max(all_records, key=lambda r: r['ex_btc_asr'])
    top_gen_num = max(live_gens) if live_gens else 6

    report = {
        'report_version': f'rl_crypto_next_v1_v{top_gen_num}',
        'live_generations': [f'V{g}' for g in live_gens],
        'data_sha256_consistent': len(data_shas) <= 1,
        'data_sha256_values': sorted(data_shas),
        'n_total_records': len(all_records),
        'source_ledger': source_ledger,
        'champions': {
            'best_1x_sr': {'model': best_1x['model'], 'generation': best_1x['generation'], 'sr_1x': best_1x['sr_1x'], 'sr_2x': best_1x['sr_2x']},
            'best_2x_sr': {'model': best_2x['model'], 'generation': best_2x['generation'], 'sr_1x': best_2x['sr_1x'], 'sr_2x': best_2x['sr_2x']},
            'best_3x_sr': {'model': best_3x['model'], 'generation': best_3x['generation'], 'sr_3x': best_3x['sr_3x']},
            'best_calmar': {'model': best_calmar['model'], 'generation': best_calmar['generation'], 'calmar': best_calmar['calmar'], 'mdd_pct': best_calmar['mdd_pct']},
            'best_ex_btc_asr': {'model': best_asr['model'], 'generation': best_asr['generation'], 'ex_btc_asr': best_asr['ex_btc_asr']},
        },
        'algorithm_stability': algo_stats,
        'cumulative_dsr_sensitivity': dsr,
        'statistical_rigor': stat_rigor,
        'records': all_records,
    }
    atomic_json_write(out_json, report)
    out_sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    out_json.with_suffix('.json.sha256').write_text(f'{out_sha}  {out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = out_sha
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto Next Evolution Report')
    parser.add_argument('--runs-dir', type=Path, default=NEXT_RUNS_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_SUMMARY_JSON)
    args = parser.parse_args(argv)
    rep = build_evolution_report(runs_dir=args.runs_dir, out_json=args.out_json)
    print(f'=== RL Crypto Next Evolution Summary ({len(rep["records"])} records, live={rep["live_generations"]}) ===')
    for r in rep['records']:
        d50 = rep['cumulative_dsr_sensitivity']['models'][r['model']]['dsr_by_n_eff']['50']
        print(
            f'{r["generation"]:10s} {r["model"]:42s} 1x={r["sr_1x"]:+.2f} 2x={r["sr_2x"]:+.2f} '
            f'3x={r["sr_3x"]:+.2f} BE={r["break_even_x"]:.1f}x aSR={r["ex_btc_asr"]:+.2f} '
            f'Calm={r["calmar"]:.2f} MDD={r["mdd_pct"]:+.1f}% XRP={r["xrp_pnl_pct"]:+.1f}% DSR50={d50:.3f}'
        )
    print(f'Wrote {args.out_json} (SHA-256 {rep["output_sha256"][:16]}...)')
    return rep


if __name__ == '__main__':
    main()

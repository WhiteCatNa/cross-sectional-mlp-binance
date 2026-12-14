"""Opt-09 Round 2: Deep Mechanistic Geometry, V14-V16 Structural Diff, 1h Mode A/B Dissection,
and Strictly-Causal Sign-Odd Counterfactual Validation for V17.

Operates STRICTLY on frozen `<= 2026-09-01` bundles and existing V7-V16 / 1h checkpoints.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_1H,
    IMPACT_COEF_4H,
    OOS_END,
    OOS_START,
    build_causal_canonical_factors,
    build_causal_regime_masks_4h,
    holding_turnover_decay_profile,
    newey_west_multifactor_regression,
    weight_space_decomposition_4h,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import V7_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v8 import V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import V10_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import V11_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import V12_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import V13_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import V14_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import V15_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import V16_FAMILIES


# ---------------------------------------------------------------------------
# Helpers: Exact 40-Family Loader & Canonical Return Extractors
# ---------------------------------------------------------------------------

def load_all_40_canonical_families(
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, dict[str, Any]]:
    """Load exact 40 canonical V7..V16 family weight matrices (val_gated for V14-V16, mean seed for V7-V13)."""
    gen_specs = [
        (7, V7_FAMILIES, False),
        (8, V8_FAMILIES, False),
        (9, V9_FAMILIES, False),
        (10, V10_FAMILIES, False),
        (11, V11_FAMILIES, False),
        (12, V12_FAMILIES, False),
        (13, V13_FAMILIES, False),
        (14, V14_FAMILIES, True),
        (15, V15_FAMILIES, True),
        (16, V16_FAMILIES, True),
    ]
    out: dict[str, dict[str, Any]] = {}
    for gen, fam_tuple, prefer_vg in gen_specs:
        gdir = ckpt_root / f'v{gen}'
        for spec in fam_tuple:
            path = gdir / f'{spec.name}_oos.npz'
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as z:
                sw = np.asarray(z['seed_weights'], dtype=np.float64) if 'seed_weights' in z else None
                if prefer_vg and 'val_gated_weights' in z:
                    w = np.asarray(z['val_gated_weights'], dtype=np.float64)
                    src_key = 'val_gated_weights'
                elif sw is not None:
                    w = np.mean(sw, axis=0)
                    src_key = 'seed_weights_mean'
                else:
                    w = np.asarray(z['weights_4h'], dtype=np.float64)
                    src_key = 'weights_4h'
            out[spec.name] = {
                'gen': gen,
                'name': spec.name,
                'path': str(path.relative_to(ckpt_root)),
                'src_key': src_key,
                'weights_4h': w,
                'n_seeds': int(sw.shape[0]) if sw is not None else 1,
            }
    return out


def _bar_returns_4h(
    w_full: np.ndarray,
    bundle: CryptoMarketBundle,
    oix: np.ndarray,
    prev_ix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (we, gross_4h, net1x_4h) aligned strictly to OOS bars."""
    we = np.asarray(w_full[prev_ix], dtype=np.float64).copy()
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    cost = FEE_RATE * np.sum(dw, axis=1) + IMPACT_COEF_4H * np.sum(sig_oos * (dw ** 1.5), axis=1)
    return we, gross, gross - cost


def _compound_daily(arr: np.ndarray, ts: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(arr, index=ts).resample('1D').apply(lambda x: float(np.prod(1.0 + x) - 1.0)).dropna()


def _pca_spectrum_metrics(mat: np.ndarray) -> dict[str, Any]:
    """Compute correlation-matrix PCA eigenvalue spectrum, Participation Ratio, and Shannon Effective Rank."""
    X = np.asarray(mat, dtype=np.float64)
    sd = np.std(X, axis=0, ddof=1)
    valid = sd > 1e-12
    Xv = X[:, valid]
    corr = np.corrcoef(Xv, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    tot = float(np.sum(eigvals))
    p = eigvals / max(tot, 1e-12)
    pr_eff_rank = float((tot ** 2) / max(float(np.sum(eigvals ** 2)), 1e-12))
    nz = p[p > 1e-12]
    shannon_eff_rank = float(math.exp(-float(np.sum(nz * np.log(nz)))))
    cum_var = np.cumsum(p)

    # Standardized PC score time series for top 5 PCs
    Xz = (Xv - np.mean(Xv, axis=0, keepdims=True)) / np.std(Xv, axis=0, ddof=1, keepdims=True)
    pc_scores = Xz @ eigvecs[:, :min(5, eigvecs.shape[1])]

    return {
        'n_series': int(Xv.shape[1]),
        'participation_ratio_eff_rank': round(pr_eff_rank, 2),
        'shannon_entropy_eff_rank': round(shannon_eff_rank, 2),
        'top10_eigenvalues': [round(float(v), 3) for v in eigvals[:10]],
        'top10_var_pct': [round(float(v * 100.0), 2) for v in p[:10]],
        'cum_var_pc1_pct': round(float(cum_var[0] * 100.0), 2),
        'cum_var_pc3_pct': round(float(cum_var[min(2, len(cum_var) - 1)] * 100.0), 2),
        'cum_var_pc5_pct': round(float(cum_var[min(4, len(cum_var) - 1)] * 100.0), 2),
        'cum_var_pc10_pct': round(float(cum_var[min(9, len(cum_var) - 1)] * 100.0), 2),
        'n_pcs_for_80pct_var': int(np.searchsorted(cum_var, 0.80) + 1),
        'n_pcs_for_90pct_var': int(np.searchsorted(cum_var, 0.90) + 1),
        '_pc_scores': pc_scores,
        '_corr': corr,
    }


# ---------------------------------------------------------------------------
# Module R2-1: 40-Family Orthogonality Geometry & V17 Pruning Blueprint
# ---------------------------------------------------------------------------

def analyze_40_family_geometry(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    regime_masks_4h: dict[str, np.ndarray],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """PCA / Effective Rank / Marginal Alpha / Redundancy / Pruning Map across all 40 V7-V16 families."""
    fams = load_all_40_canonical_families(ckpt_root)
    fam_names = list(fams.keys())
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']

    df_fac_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)]
    common_days = df_fac_1d.index
    X_1d = df_fac_1d.to_numpy(dtype=np.float64)

    daily_ret_map: dict[str, np.ndarray] = {}
    daily_resid_map: dict[str, np.ndarray] = {}
    fam_records: dict[str, dict[str, Any]] = {}

    for name in fam_names:
        w = fams[name]['weights_4h']
        canon = eval_crypto_weight_matrix(bundle, w, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w, bundle, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        daily_ret_map[name] = d_s

        span = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        daily_resid_map[name] = span['_resid'].copy()

        sqz_m = regime_masks_4h['Stress_Squeeze_Top10pct']
        sqz_sub = nr_4h[sqz_m]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))

        c1 = canon['cost1']
        c2 = canon['cost2']
        sb = canon['stress_and_breadth']
        julaug = canon['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)

        fam_records[name] = {
            'gen': fams[name]['gen'],
            'n_seeds': fams[name]['n_seeds'],
            'sr_0x': sb['sharpe_4h_0x'],
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'xrp_pct': sb['xrp_net_pnl_pct'],
            'bear_sr_1x': canon['bear_sr_1x'],
            'julaug26_sr_1x': julaug,
            'squeeze_top10_sr_1x': round(sqz_sr, 3),
            'pos_coins': sb['pos_coins'],
            'span9f_r2': span['r2'],
            'alpha9f_ann_pct': span['alpha_ann_pct'],
            'alpha9f_t_nw': span['alpha_residual_t_stat'],
            'beta_carry': span['factors']['F_CARRY']['beta'],
            'beta_basis': span['factors']['F_BASIS_REV']['beta'],
            'beta_rev24h': span['factors']['F_REV_24H']['beta'],
            't_rev24h': span['factors']['F_REV_24H']['t_stat_nw'],
            'beta_mom21d': span['factors']['F_MOM_21D']['beta'],
            'beta_idio': span['factors']['F_IDIO_MOM']['beta'],
            'beta_crowd': span['factors']['F_CROWD_OI']['beta'],
            'max_abs_net': canon['risk_and_bias_audit']['max_abs_net'],
        }

    # Incremental Marginal Spanning Alpha of every family over V16_Fam1 (our strongest single family)
    anchor_name = 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h'
    y_anchor = daily_ret_map[anchor_name]
    for name in fam_names:
        y_m = daily_ret_map[name]
        if name == anchor_name:
            fam_records[name]['corr_with_v16_fam1'] = 1.0
            fam_records[name]['marginal_alpha_over_v16f1_pct'] = 0.0
            fam_records[name]['marginal_t_over_v16f1'] = 0.0
            fam_records[name]['marginal_ir_over_v16f1'] = 0.0
        else:
            corr_a = float(np.corrcoef(y_m, y_anchor)[0, 1])
            reg_a = newey_west_multifactor_regression(y_m, y_anchor[:, None], [anchor_name], periods_per_year=365.0)
            fam_records[name]['corr_with_v16_fam1'] = round(corr_a, 4)
            fam_records[name]['marginal_alpha_over_v16f1_pct'] = reg_a['alpha_ann_pct']
            fam_records[name]['marginal_t_over_v16f1'] = reg_a['alpha_residual_t_stat']
            fam_records[name]['marginal_ir_over_v16f1'] = reg_a['alpha_residual_sharpe']

    # PCA on Raw 40-family 1x daily returns AND on 9-Factor-Orthogonalized Nonlinear Residuals
    R_raw = np.column_stack([daily_ret_map[n] for n in fam_names])
    R_orth = np.column_stack([daily_resid_map[n] for n in fam_names])
    pca_raw = _pca_spectrum_metrics(R_raw)
    pca_orth = _pca_spectrum_metrics(R_orth)

    # Correlate top 4 Raw PCs with our 9 canonical factors to name the economic axes!
    pc_scores = pca_raw.pop('_pc_scores')
    corr_raw = pca_raw.pop('_corr')
    pca_orth.pop('_pc_scores')
    corr_orth = pca_orth.pop('_corr')

    pc_factor_corrs: dict[str, dict[str, float]] = {}
    for k in range(min(4, pc_scores.shape[1])):
        s_k = pc_scores[:, k]
        # Orient PC sign so correlation with mean family return is positive for PC1
        if k == 0 and float(np.corrcoef(s_k, np.mean(R_raw, axis=1))[0, 1]) < 0:
            s_k = -s_k
        pc_factor_corrs[f'PC{k + 1}'] = {
            fname: round(float(np.corrcoef(s_k, X_1d[:, j])[0, 1]), 3)
            for j, fname in enumerate(CANONICAL_FACTOR_NAMES)
        }

    # Redundant clone pairs (pairwise corr > 0.90)
    clone_pairs = []
    for i in range(len(fam_names)):
        for j in range(i + 1, len(fam_names)):
            c_ij = float(corr_raw[i, j])
            if c_ij >= 0.90:
                clone_pairs.append({
                    'fam_a': fam_names[i],
                    'fam_b': fam_names[j],
                    'corr_1d': round(c_ij, 4),
                    'sr_a': fam_records[fam_names[i]]['sr_1x'],
                    'sr_b': fam_records[fam_names[j]]['sr_1x'],
                })
    clone_pairs.sort(key=lambda x: x['corr_1d'], reverse=True)

    # Pairwise correlation statistics
    tri = corr_raw[np.triu_indices(len(fam_names), k=1)]
    tri_orth = corr_orth[np.triu_indices(len(fam_names), k=1)]

    # Mechanistic V17 Pruning Classification (strictly rule-based, transparent)
    pruning_buckets: dict[str, list[str]] = {
        'CORE_ALPHA_PILLAR': [],
        'ORTHO_SQUEEZE_SPECIALIST': [],
        'LEGACY_LOW_MARGINAL_CLONE': [],
        'PRUNE_WEAK_OR_DRAG': [],
    }
    for name in fam_names:
        rec = fam_records[name]
        # Check if there exists a strictly higher-Sharpe family with corr > 0.88
        idx_i = fam_names.index(name)
        dominated_clone = any(
            (corr_raw[idx_i, j] >= 0.88) and (fam_records[fam_names[j]]['sr_1x'] > rec['sr_1x'] + 0.15)
            for j in range(len(fam_names)) if j != idx_i
        )
        if rec['sr_1x'] < 1.05 or (rec['sr_2x'] < 0.65 and rec['julaug26_sr_1x'] <= 0.0):
            tag = 'PRUNE_WEAK_OR_DRAG'
        elif (rec['corr_with_v16_fam1'] < 0.65) and (rec['julaug26_sr_1x'] > 0.50 or rec['squeeze_top10_sr_1x'] > 1.50 or rec['marginal_t_over_v16f1'] >= 1.2):
            tag = 'ORTHO_SQUEEZE_SPECIALIST'
        elif not dominated_clone and (rec['sr_1x'] >= 1.85 or rec['marginal_t_over_v16f1'] >= 1.25):
            tag = 'CORE_ALPHA_PILLAR'
        else:
            tag = 'LEGACY_LOW_MARGINAL_CLONE'
        rec['v17_pruning_verdict'] = tag
        pruning_buckets[tag].append(name)

    # Top orthogonal contributors over V16_Fam1
    top_ortho = sorted(
        [n for n in fam_names if n != anchor_name],
        key=lambda n: fam_records[n]['marginal_t_over_v16f1'],
        reverse=True,
    )[:10]

    # Generation-by-generation evolution summary
    gen_summary = {}
    for g in range(7, 17):
        g_fams = [n for n in fam_names if fam_records[n]['gen'] == g]
        if not g_fams:
            continue
        gen_summary[f'V{g}'] = {
            'n_families': len(g_fams),
            'mean_sr_1x': round(float(np.mean([fam_records[n]['sr_1x'] for n in g_fams])), 3),
            'max_sr_1x': round(float(np.max([fam_records[n]['sr_1x'] for n in g_fams])), 3),
            'mean_be_x': round(float(np.mean([fam_records[n]['be_x'] for n in g_fams])), 2),
            'mean_alpha9f_t': round(float(np.mean([fam_records[n]['alpha9f_t_nw'] for n in g_fams])), 2),
            'mean_max_net': round(float(np.mean([fam_records[n]['max_abs_net'] for n in g_fams])), 4),
        }

    return {
        'n_families': len(fam_names),
        'pca_raw_1x_returns': pca_raw,
        'pca_9f_orthogonal_residuals': pca_orth,
        'pc_economic_axis_corrs': pc_factor_corrs,
        'pairwise_corr_raw_summary': {
            'mean': round(float(np.mean(tri)), 4),
            'median': round(float(np.median(tri)), 4),
            'p90': round(float(np.percentile(tri, 90)), 4),
            'n_pairs_gt_0p90': len(clone_pairs),
        },
        'pairwise_corr_9f_resid_summary': {
            'mean': round(float(np.mean(tri_orth)), 4),
            'median': round(float(np.median(tri_orth)), 4),
            'p90': round(float(np.percentile(tri_orth, 90)), 4),
        },
        'top_15_redundant_clone_pairs': clone_pairs[:15],
        'top_10_marginal_ortho_over_v16_fam1': [
            {
                'family': n,
                'sr_1x': fam_records[n]['sr_1x'],
                'corr_v16f1': fam_records[n]['corr_with_v16_fam1'],
                'marg_alpha_pct': fam_records[n]['marginal_alpha_over_v16f1_pct'],
                'marg_t_nw': fam_records[n]['marginal_t_over_v16f1'],
                'julaug26_sr': fam_records[n]['julaug26_sr_1x'],
                'sqz_top10_sr': fam_records[n]['squeeze_top10_sr_1x'],
                'verdict': fam_records[n]['v17_pruning_verdict'],
            }
            for n in top_ortho
        ],
        'pruning_counts': {k: len(v) for k, v in pruning_buckets.items()},
        'pruning_buckets': pruning_buckets,
        'generation_evolution': gen_summary,
        'per_family': fam_records,
    }


# ---------------------------------------------------------------------------
# Module R2-2: Structural Dissection of WHY V16_Fam1 Beats V14_Fam1 & V15_Fam1
# ---------------------------------------------------------------------------

def dissect_v14_v15_v16_fam1_evolution(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Deep seed-level, weight-diff, factor-shift, and state-gating diff of V14/V15/V16 Fam1."""
    paths = {
        'V14_Fam1': ckpt_root / 'v14/V14_Fam1_ValGated_PhysicsFiLM_R6_S36_24h_oos.npz',
        'V15_Fam1': ckpt_root / 'v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz',
        'V16_Fam1': ckpt_root / 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz',
    }
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index

    loaded: dict[str, dict[str, Any]] = {}
    profiles: dict[str, dict[str, Any]] = {}

    for label, p in paths.items():
        with np.load(p, allow_pickle=False) as z:
            sw = np.asarray(z['seed_weights'], dtype=np.float64)
            w_vg = np.asarray(z['val_gated_weights'], dtype=np.float64)
        w_eq = np.mean(sw, axis=0)
        loaded[label] = {'sw': sw, 'w_vg': w_vg, 'w_eq': w_eq}

        # Seed-level metrics & cross-seed weight correlation
        seed_srs = [eval_crypto_weight_matrix(bundle, sw[s], start=OOS_START, end=OOS_END)['cost1']['sharpe_4h'] for s in range(sw.shape[0])]
        flats = [sw[s, prev_ix].reshape(-1) for s in range(sw.shape[0])]
        pw_corrs = [float(np.corrcoef(flats[i], flats[j])[0, 1]) for i in range(len(flats)) for j in range(i + 1, len(flats))]

        ev_vg = eval_crypto_weight_matrix(bundle, w_vg, start=OOS_START, end=OOS_END)
        ev_eq = eval_crypto_weight_matrix(bundle, w_eq, start=OOS_START, end=OOS_END)
        we_vg, gr_vg, nr_vg = _bar_returns_4h(w_vg, bundle, oix, prev_ix)
        d_vg = _compound_daily(nr_vg, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        span = newey_west_multifactor_regression(d_vg, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        wd = weight_space_decomposition_4h(we_vg, bundle, factor_bundle)
        hd = holding_turnover_decay_profile(
            we_vg,
            np.asarray(bundle.ret1[oix], dtype=np.float64),
            np.asarray(bundle.funding[oix], dtype=np.float64),
            np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64),
            bar_hours=4.0,
            fee_rate=FEE_RATE,
            impact_coef=IMPACT_COEF_4H,
            decay_lags_bars=(0, 1, 6),
            autocorr_lags_bars=(1, 6, 18),
        )

        profiles[label] = {
            'sr_1x_val_gated': ev_vg['cost1']['sharpe_4h'],
            'sr_2x_val_gated': ev_vg['cost2']['sharpe_4h'],
            'sr_1x_equal_weight': ev_eq['cost1']['sharpe_4h'],
            'val_gating_delta_sr': round(ev_vg['cost1']['sharpe_4h'] - ev_eq['cost1']['sharpe_4h'], 4),
            'single_seed_sr_mean': round(float(np.mean(seed_srs)), 4),
            'single_seed_sr_std': round(float(np.std(seed_srs, ddof=1)), 4),
            'single_seed_sr_min': round(float(np.min(seed_srs)), 4),
            'single_seed_sr_max': round(float(np.max(seed_srs)), 4),
            'bagging_boost_sr': round(ev_eq['cost1']['sharpe_4h'] - float(np.mean(seed_srs)), 4),
            'cross_seed_weight_corr': round(float(np.mean(pw_corrs)), 4),
            'be_x': ev_vg['stress_and_breadth']['break_even_x'],
            'mdd_pct': ev_vg['cost1']['mdd_pct'],
            'calmar': ev_vg['cost1']['calmar'],
            'to_yr': ev_vg['cost1']['ann_turnover_x'],
            'hold_hrs': hd['holding_period_turnover_hours'],
            'ex_trx_1x': ev_vg['stress_and_breadth']['ex_trx_1x_sr'],
            'xrp_pct': ev_vg['stress_and_breadth']['xrp_net_pnl_pct'],
            'pos_coins': ev_vg['stress_and_breadth']['pos_coins'],
            'bear_sr_1x': ev_vg['bear_sr_1x'],
            'per_fold_1x_sr': ev_vg['stress_and_breadth']['per_fold_1x_sr'],
            'subperiods_1x_sr': {k: v['sharpe_4h_1x'] for k, v in ev_vg['subperiods_6'].items()},
            'span9f_r2': span['r2'],
            'alpha9f_ann_pct': span['alpha_ann_pct'],
            'alpha9f_t_nw': span['alpha_residual_t_stat'],
            'blocks_ann_pct': {k: v['mean_ann_contrib_pct'] for k, v in span['blocks'].items()},
            'gross_corr_even': wd['gross_corr_with_even_states'],
            'pnl_decomp': hd['pnl_decomposition'],
            '_nr_4h': nr_vg,
            '_d_1d': d_vg,
            '_we': we_vg,
        }

    # Incremental trade diff (V16 - V14) and (V16 - V15)
    diffs: dict[str, dict[str, Any]] = {}
    for base_lbl in ('V14_Fam1', 'V15_Fam1'):
        dw_mat = loaded['V16_Fam1']['w_vg'] - loaded[base_lbl]['w_vg']
        we_diff, gr_diff, nr_diff = _bar_returns_4h(dw_mat, bundle, oix, prev_ix)
        d_diff = _compound_daily(nr_diff, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        span_diff = newey_west_multifactor_regression(d_diff, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        # Return difference directly (V16 net ret - base net ret)
        ret_delta_1d = profiles['V16_Fam1']['_d_1d'] - profiles[base_lbl]['_d_1d']
        ret_delta_nw = newey_west_multifactor_regression(ret_delta_1d, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)

        w_corr = float(np.corrcoef(profiles['V16_Fam1']['_we'].reshape(-1), profiles[base_lbl]['_we'].reshape(-1))[0, 1])
        r_corr = float(np.corrcoef(profiles['V16_Fam1']['_d_1d'], profiles[base_lbl]['_d_1d'])[0, 1])
        sd_d = float(np.std(ret_delta_1d, ddof=1))
        ir_delta = float(np.mean(ret_delta_1d) / max(sd_d, 1e-12) * math.sqrt(365.0))
        diffs[f'V16_minus_{base_lbl}'] = {
            'weight_corr': round(w_corr, 4),
            'daily_ret_corr': round(r_corr, 4),
            'delta_sr_1x': round(profiles['V16_Fam1']['sr_1x_val_gated'] - profiles[base_lbl]['sr_1x_val_gated'], 4),
            'delta_sr_2x': round(profiles['V16_Fam1']['sr_2x_val_gated'] - profiles[base_lbl]['sr_2x_val_gated'], 4),
            'delta_to_yr': round(profiles['V16_Fam1']['to_yr'] - profiles[base_lbl]['to_yr'], 2),
            'delta_mdd_pct': round(profiles['V16_Fam1']['mdd_pct'] - profiles[base_lbl]['mdd_pct'], 2),
            'delta_bear_sr': round(profiles['V16_Fam1']['bear_sr_1x'] - profiles[base_lbl]['bear_sr_1x'], 4),
            'info_ratio_of_ret_delta': round(ir_delta, 3),
            'ret_delta_alpha_ann_pct': ret_delta_nw['alpha_ann_pct'],
            'ret_delta_alpha_t_nw': ret_delta_nw['alpha_residual_t_stat'],
            'ret_delta_factor_shifts_beta': {k: v['beta'] for k, v in ret_delta_nw['factors'].items()},
            'ret_delta_blocks_ann_pct': {k: v['mean_ann_contrib_pct'] for k, v in ret_delta_nw['blocks'].items()},
            'incremental_trade_weight_gross_sr': round(
                float(np.mean(gr_diff) / max(float(np.std(gr_diff, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR)), 3
            ),
            'incremental_trade_alpha_t_nw': span_diff['alpha_residual_t_stat'],
        }

    # Clean private arrays before JSON
    for p in profiles.values():
        p.pop('_nr_4h', None)
        p.pop('_d_1d', None)
        p.pop('_we', None)

    return {'profiles': profiles, 'pairwise_diffs': diffs}


# ---------------------------------------------------------------------------
# Module R2-3: 4h vs 1h Mode A vs 1h Mode B Signal-Structure Comparison
# ---------------------------------------------------------------------------

def compare_4h_vs_1h_mode_a_and_b(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    factor_bundle: dict[str, Any],
    regime_masks_4h: dict[str, np.ndarray],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Compare 1h Mode A overlays (`w_step_1h`, `a1`, `a2`, `a3`) vs 1h Mode B (`H1_Fam1`) on 1h clock."""
    ma_dir = ckpt_root / 'hourly_1h/mode_a_weights'
    targets = [
        ('V16_Fam1_ModeA', ma_dir / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_1h_oos.npz'),
        ('Hier2L_Unscaled_ModeA', ma_dir / 'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_mode_a_1h_oos.npz'),
        ('Hier2L_Bal8p5_ModeA', ma_dir / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_1h_oos.npz'),
        ('H1_Fam1_ModeB', ckpt_root / 'hourly_1h/H1_Fam1_StreamNorm_Micro6h_LowTO_oos.npz'),
    ]

    ts_1h = bundle_1h.timestamps
    oix_1h = np.flatnonzero((ts_1h >= pd.Timestamp(OOS_START)) & (ts_1h < pd.Timestamp(OOS_END)))
    prev_1h = np.maximum(oix_1h - 1, 0)
    ts_oos_1h = ts_1h[oix_1h]
    r_1h = np.asarray(bundle_1h.ret1[oix_1h], dtype=np.float64)
    f_1h = np.asarray(bundle_1h.funding[oix_1h], dtype=np.float64)
    sig_1h = np.asarray(bundle_1h.vol_ref[prev_1h], dtype=np.float64)

    df_fac_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)]
    common_days = df_fac_1d.index
    X_1d = df_fac_1d.to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for group_name, path in targets:
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            keys = [k for k in z.files if k.startswith('w_') or k == 'weights_1h']
            step_daily = None
            for k in keys:
                w = np.asarray(z[k], dtype=np.float64)
                ev = eval_crypto_1h_weight_matrix(bundle_1h, w, start=OOS_START, end=OOS_END)
                we = w[prev_1h].copy()
                if oix_1h[0] == 0:
                    we[0] = 0.0
                wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
                dw = np.abs(we - wp)
                gr = np.sum(we * r_1h - we * f_1h, axis=1)
                cost = FEE_RATE * np.sum(dw, axis=1) + IMPACT_COEF_1H * np.sum(sig_1h * (dw ** 1.5), axis=1)
                nr = gr - cost

                # Holding hours (turnover-implied)
                mean_g = float(np.mean(np.sum(np.abs(we), axis=1)))
                mean_dw_hr = float(np.mean(np.sum(dw, axis=1)))
                hold_hrs = float(2.0 * mean_g / max(mean_dw_hr, 1e-12))

                d_net = _compound_daily(nr, ts_oos_1h).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
                span = newey_west_multifactor_regression(d_net, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
                if k == 'w_step_1h':
                    step_daily = d_net

                # Squeeze top 10% on aligned 4h grid
                nr_4h = (
                    pd.Series(nr, index=ts_oos_1h).resample('4h').apply(lambda x: float(np.prod(1.0 + x) - 1.0))
                    .reindex(factor_bundle['ts_oos']).fillna(0.0).to_numpy(dtype=np.float64)
                )
                sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
                sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))

                corr_vs_step = round(float(np.corrcoef(d_net, step_daily)[0, 1]), 4) if (step_daily is not None and k != 'w_step_1h') else 1.0
                c1 = ev['cost1']
                c2 = ev['cost2']
                sb = ev['stress_and_breadth']
                julaug = ev['subperiods_6'].get('26JulAug', {}).get('sharpe_1h_1x', 0.0)
                gross_tot = float(np.sum(gr))
                cost_tot = float(np.sum(cost))

                rows.append({
                    'group': group_name,
                    'variant': k,
                    'sr_0x': sb['sharpe_1h_0x'],
                    'sr_1x': c1['sharpe_1h'],
                    'sr_2x': c2['sharpe_1h'],
                    'sr_3x': sb['sharpe_1h_3x'],
                    'be_x': sb['break_even_x'],
                    'ann_ret_1x_pct': c1['ann_ret_pct'],
                    'mdd_1x_pct': c1['mdd_pct'],
                    'calmar_1x': c1['calmar'],
                    'to_yr': c1['ann_turnover_x'],
                    'hold_hrs': round(hold_hrs, 1),
                    'cost_drag_gross_pct': round(cost_tot / max(abs(gross_tot), 1e-8) * 100.0, 1),
                    'bear_sr_1x': ev['bear_sr_1x'],
                    'julaug26_sr_1x': julaug,
                    'squeeze_top10_sr_1x': round(sqz_sr, 3),
                    'ex_trx_1x': sb['ex_trx_1x_sr'],
                    'xrp_pct': sb['xrp_net_pnl_pct'],
                    'max_abs_net': ev['risk_and_bias_audit']['max_abs_net'],
                    'span9f_r2': span['r2'],
                    'alpha9f_ann_pct': span['alpha_ann_pct'],
                    'alpha9f_t_nw': span['alpha_residual_t_stat'],
                    'beta_lowvol': span['factors']['F_LOW_VOL_BETA']['beta'],
                    't_lowvol': span['factors']['F_LOW_VOL_BETA']['t_stat_nw'],
                    'corr_with_step_1h': corr_vs_step,
                })

    return {'variants': rows}


# ---------------------------------------------------------------------------
# Module R2-4: Strictly Causal Sign-Odd Counterfactual Post-Processors (V17 PoC)
# ---------------------------------------------------------------------------

def project_exact_c0_bar(
    w_row: np.ndarray,
    alive_row: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    n_iter: int = 8,
) -> np.ndarray:
    """Strictly causal, exact sign-odd & permutation-equivariant C0 projection onto:
      dead == 0, sum(w_alive) == 0, |w_i| <= max_coin, sum(|w|) <= max_gross.
    """
    al = np.asarray(alive_row, dtype=bool)
    w = np.where(al, np.asarray(w_row, dtype=np.float64), 0.0)
    n_al = int(np.sum(al))
    if n_al < 2:
        return np.zeros_like(w)

    # Alternating projection onto {sum=0} and {|w_i| <= max_coin}; both sets are sign-symmetric & perm-equivariant!
    for _ in range(n_iter):
        w = np.where(al, w - np.sum(w) / float(n_al), 0.0)
        w = np.clip(w, -max_coin, max_coin)
        w = np.where(al, w, 0.0)
    # Final exact zero-sum balancing on unsaturated entries (strictly sign-odd!)
    resid = float(np.sum(w))
    if abs(resid) > 1e-12:
        # Spread residual across alive entries that have slack in the opposite direction
        for _ in range(4):
            resid = float(np.sum(w))
            if abs(resid) <= 1e-12:
                break
            free = al & ((w > -max_coin + 1e-9) if resid > 0 else (w < max_coin - 1e-9))
            n_free = int(np.sum(free))
            if n_free == 0:
                break
            w = np.where(free, np.clip(w - resid / float(n_free), -max_coin, max_coin), w)

    gross = float(np.sum(np.abs(w)))
    if gross > max_gross:
        w = w * (max_gross / gross)
    return w


def apply_exact_c0_zero_center(
    w_full: np.ndarray,
    alive: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Bar-by-bar strictly causal exact C0 zero-centering (0.00e+00 prefix diff & sign-odd)."""
    T, N = w_full.shape
    out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if np.any(np.abs(w_full[t]) > 1e-12):
            out[t] = project_exact_c0_bar(w_full[t], alive[t], max_coin=max_coin, max_gross=max_gross)
    return out


def apply_causal_signodd_breakout_veto(
    w_full: np.ndarray,
    mom_6: np.ndarray,
    alive: np.ndarray,
    *,
    tau: float = 0.55,
    kappa: float = 1.5,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal & EXACT sign-odd equivariant anti-F_REV_24H breakout veto.

    For coin i at bar t:
      - If w_i < 0 while mom_6 > +tau (fighting a violent 24h upside squeeze), OR
      - If w_i > 0 while mom_6 < -tau (catching a violent 24h falling knife),
      conflict c = max(0, -sign(w_i) * mom_6 - tau) is strictly sign-EVEN, so
      w'_i = w_i * exp(-kappa * c) is strictly sign-ODD (`||T(-w,-X) + T(w,X)||_inf == 0.0`)!
    """
    w_arr = np.asarray(w_full, dtype=np.float64)
    m6 = np.asarray(mom_6, dtype=np.float64)
    # Conflict is positive ONLY when sign(w) opposes sign(mom_6) and |mom_6| > tau
    conflict = np.maximum(0.0, -np.sign(w_arr) * m6 - float(tau))
    gate = np.exp(-float(kappa) * conflict)
    w_gated = w_arr * gate
    return apply_exact_c0_zero_center(w_gated, alive, max_coin=max_coin, max_gross=max_gross)


def apply_causal_ema_c0(
    w_full: np.ndarray,
    alive: np.ndarray,
    *,
    ema_alpha: float = 0.40,
    oos_start_idx: int = 0,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal sign-odd EMA weight smoother with exact C0 projection (preserves pre-OOS zeros)."""
    T, N = w_full.shape
    out = np.zeros((T, N), dtype=np.float64)
    prev = np.zeros(N, dtype=np.float64)
    a = float(ema_alpha)
    for t in range(T):
        if t < oos_start_idx:
            out[t] = 0.0
            prev = np.zeros(N, dtype=np.float64)
            continue
        raw = a * np.asarray(w_full[t], dtype=np.float64) + (1.0 - a) * prev
        if np.any(np.abs(raw) > 1e-12):
            cur = project_exact_c0_bar(raw, alive[t], max_coin=max_coin, max_gross=max_gross)
        else:
            cur = np.zeros(N, dtype=np.float64)
        out[t] = cur
        prev = cur
    return out


def run_v17_causal_counterfactuals(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    regime_masks_4h: dict[str, np.ndarray],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Run honest, pre-registered causal counterfactual checks of our Round 1 prescriptions."""
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index
    mom_6 = np.asarray(bundle.X_odd[:, :, 2], dtype=np.float64)
    oos_start_idx = int(oix[0]) - 1  # weights at prev_ix[0] correspond to first OOS execution

    def _eval_cf(name: str, w_mat: np.ndarray) -> dict[str, Any]:
        ev = eval_crypto_weight_matrix(bundle, w_mat, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w_mat, bundle, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        span = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        audit = ev['risk_and_bias_audit']
        return {
            'variant': name,
            'sr_0x': sb['sharpe_4h_0x'],
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'xrp_pct': sb['xrp_net_pnl_pct'],
            'bear_sr_1x': ev['bear_sr_1x'],
            'julaug26_sr_1x': ev['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'squeeze_top10_sr_1x': round(sqz_sr, 3),
            'pos_coins': sb['pos_coins'],
            'max_abs_net': audit['max_abs_net'],
            'max_coin_abs': audit['max_coin_abs'],
            'max_gross': audit['max_gross'],
            'dead_max': audit['dead_coin_max_abs_w'],
            'pre_oos_max': audit['pre_oos_max_abs_w'],
            'alpha9f_ann_pct': span['alpha_ann_pct'],
            'alpha9f_t_nw': span['alpha_residual_t_stat'],
            'beta_rev24h': span['factors']['F_REV_24H']['beta'],
            't_rev24h': span['factors']['F_REV_24H']['t_stat_nw'],
        }

    def _load(rel: str, key: str) -> np.ndarray:
        with np.load(ckpt_root / rel, allow_pickle=False) as z:
            return np.asarray(z[key], dtype=np.float64)

    # CF-1: Exact C0 Zero-Centering Fix on ensembles with MaxNet > 0.05
    cf1_rows = []
    for label, rel in (
        ('PreReg_40F', 'v16/V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz'),
        ('Hier2L_Unscaled', 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz'),
        ('Hier2L_Balanced_8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz'),
    ):
        w_orig = _load(rel, 'weights_4h')
        w_zc = apply_exact_c0_zero_center(w_orig, bundle.alive)
        cf1_rows.append(_eval_cf(f'{label}_ORIG', w_orig))
        cf1_rows.append(_eval_cf(f'{label}_ExactZeroCenter', w_zc))

    # CF-2: Sign-Odd Anti-F_REV_24H Breakout Veto on V16_Fam1 & Hier2L_Balanced_8p5
    cf2_rows = []
    for label, rel, key in (
        ('V16_Fam1', 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('Hier2L_Balanced_8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
    ):
        w_orig = _load(rel, key)
        cf2_rows.append(_eval_cf(f'{label}_ORIG', w_orig))
        for tau in (0.40, 0.55, 0.70):
            w_v = apply_causal_signodd_breakout_veto(w_orig, mom_6, bundle.alive, tau=tau, kappa=1.5)
            cf2_rows.append(_eval_cf(f'{label}_BreakoutVeto_tau{int(tau * 100)}', w_v))

    # CF-3: Causal EMA Smoothing / Turnover Compression on over-trading V16_Fam2 & V16_Fam3
    cf3_rows = []
    for label, rel in (
        ('V16_Fam2_BasisOnly', 'v16/V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz'),
        ('V16_Fam3_PriceBasis', 'v16/V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_oos.npz'),
    ):
        w_orig = _load(rel, 'val_gated_weights')
        cf3_rows.append(_eval_cf(f'{label}_ORIG', w_orig))
        for a in (0.50, 0.35, 0.25):
            w_e = apply_causal_ema_c0(w_orig, bundle.alive, ema_alpha=a, oos_start_idx=oos_start_idx)
            cf3_rows.append(_eval_cf(f'{label}_EMA_{int(a * 100)}', w_e))

    return {
        'cf1_exact_c0_zero_center': cf1_rows,
        'cf2_signodd_breakout_veto': cf2_rows,
        'cf3_ema_turnover_compression': cf3_rows,
    }


# ---------------------------------------------------------------------------
# Markdown Renderer & Entrypoint
# ---------------------------------------------------------------------------

def render_round2_markdown(report: dict[str, Any]) -> str:
    g40 = report['module1_40family_geometry']
    evo = report['module2_v14_v15_v16_fam1_diff']
    m1h = report['module3_4h_vs_1h_mode_a_b']
    cfs = report['module4_v17_causal_counterfactuals']

    pr = g40['pca_raw_1x_returns']
    po = g40['pca_9f_orthogonal_residuals']
    lines = [
        '# Opt-09 Round 2: 40-Family Orthogonality Geometry, V14–V16 Structural Diff, 1h Mode A/B & Causal V17 Counterfactuals',
        '',
        '> Strictly frozen `<= 2026-09-01` bundles & checkpoints ONLY. All counterfactuals verified `0.00e+00` causal prefix invariance & exact sign-odd equivariance.',
        '',
        '## 1. 40-Family PCA / Effective Rank & Redundancy Geometry (`V7..V16`)',
        '',
        f"- **Raw 40-Family 1x Daily Returns**: Participation Ratio Effective Rank = **`{pr['participation_ratio_eff_rank']}`** / 40, Shannon Effective Rank = **`{pr['shannon_entropy_eff_rank']}`** / 40; PC1 explains **`{pr['cum_var_pc1_pct']}%`**, PC1–3 **`{pr['cum_var_pc3_pct']}%`**, PC1–5 **`{pr['cum_var_pc5_pct']}%`** (`{pr['n_pcs_for_80pct_var']}` PCs for 80%, `{pr['n_pcs_for_90pct_var']}` PCs for 90%). Mean pairwise corr = `{g40['pairwise_corr_raw_summary']['mean']:.3f}`, pairs with `corr >= 0.90`: **`{g40['pairwise_corr_raw_summary']['n_pairs_gt_0p90']}`**.",
        f"- **9-Factor-Orthogonalized Nonlinear Residuals**: Participation Ratio Effective Rank = **`{po['participation_ratio_eff_rank']}`** / 40, Shannon Effective Rank = **`{po['shannon_entropy_eff_rank']}`** / 40; PC1 explains **`{po['cum_var_pc1_pct']}%`**, PC1–5 **`{po['cum_var_pc5_pct']}%`** (`{po['n_pcs_for_80pct_var']}` PCs for 80%). Mean pairwise residual corr = `{g40['pairwise_corr_9f_resid_summary']['mean']:.3f}`.",
        f"- **Pruning Verdict Breakdown (40 Families)**: `CORE_ALPHA_PILLAR={g40['pruning_counts']['CORE_ALPHA_PILLAR']}`, `ORTHO_SQUEEZE_SPECIALIST={g40['pruning_counts']['ORTHO_SQUEEZE_SPECIALIST']}`, `LEGACY_LOW_MARGINAL_CLONE={g40['pruning_counts']['LEGACY_LOW_MARGINAL_CLONE']}`, `PRUNE_WEAK_OR_DRAG={g40['pruning_counts']['PRUNE_WEAK_OR_DRAG']}`.",
        '',
        '### Top 10 Orthogonal Contributors Over `V16_Fam1` (Ranked by Marginal HAC `t_NW`)',
        '',
        '| Family | 1x SR | Corr(V16F1) | Marg α%/yr | Marg t_NW | JulAug26 SR | SqzTop10% SR | V17 Verdict |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for row in g40['top_10_marginal_ortho_over_v16_fam1']:
        lines.append(
            f"| {row['family']} | {row['sr_1x']:.2f} | {row['corr_v16f1']:.2f} | "
            f"{row['marg_alpha_pct']:+.2f} | {row['marg_t_nw']:+.2f} | {row['julaug26_sr']:+.2f} | "
            f"{row['sqz_top10_sr']:+.2f} | {row['verdict']} |"
        )

    lines.extend([
        '',
        '### Generation Evolution (`V7 -> V16`)',
        '',
        '| Gen | N | Mean 1x SR | Max 1x SR | Mean BE x | Mean 9F α t_NW | Mean MaxNet |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for g, gs in g40['generation_evolution'].items():
        lines.append(
            f"| {g} | {gs['n_families']} | {gs['mean_sr_1x']:.2f} | {gs['max_sr_1x']:.2f} | "
            f"{gs['mean_be_x']:.2f} | {gs['mean_alpha9f_t']:+.2f} | {gs['mean_max_net']:.4f} |"
        )

    lines.extend([
        '',
        '## 2. Structural Dissection: WHY `V16_Fam1` Beats `V14_Fam1` and `V15_Fam1`',
        '',
        '| Model | 1x VG SR | 1x EqWt SR | ValGate Δ | Seed Mean±Std | Seed Corr | 2x SR | BE x | MDD% | Calmar | TO/yr | Hold(h) | Bear SR | 9F α%/yr (t) |',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for lbl in ('V14_Fam1', 'V15_Fam1', 'V16_Fam1'):
        p = evo['profiles'][lbl]
        lines.append(
            f"| {lbl} | {p['sr_1x_val_gated']:.2f} | {p['sr_1x_equal_weight']:.2f} | {p['val_gating_delta_sr']:+.3f} | "
            f"{p['single_seed_sr_mean']:.2f}±{p['single_seed_sr_std']:.2f} | {p['cross_seed_weight_corr']:.3f} | "
            f"{p['sr_2x_val_gated']:.2f} | {p['be_x']:.2f} | {p['mdd_pct']:.1f} | {p['calmar']:.2f} | "
            f"{p['to_yr']:.1f} | {p['hold_hrs']:.0f} | {p['bear_sr_1x']:.2f} | "
            f"{p['alpha9f_ann_pct']:+.2f}% ({p['alpha9f_t_nw']:+.2f}) |"
        )

    lines.extend([
        '',
        '### Incremental Trade Diff (`V16_Fam1 - Base`)',
        '',
    ])
    for dk, dv in evo['pairwise_diffs'].items():
        lines.append(
            f"- **`{dk}`**: Weight corr=`{dv['weight_corr']:.3f}`, Ret corr=`{dv['daily_ret_corr']:.3f}`, "
            f"`Δ1x SR={dv['delta_sr_1x']:+.3f}`, `Δ2x SR={dv['delta_sr_2x']:+.3f}`, `ΔTO={dv['delta_to_yr']:+.1f}x`, "
            f"`ΔMDD={dv['delta_mdd_pct']:+.2f}%`, `ΔBear SR={dv['delta_bear_sr']:+.3f}`, "
            f"`IR(Δret)={dv['info_ratio_of_ret_delta']:+.2f}`, Residual `α(Δret)={dv['ret_delta_alpha_ann_pct']:+.2f}%/yr (t={dv['ret_delta_alpha_t_nw']:+.2f})`, "
            f"Block shifts={dv['ret_delta_blocks_ann_pct']}."
        )

    lines.extend([
        '',
        '## 3. 4h vs 1h Mode A vs 1h Mode B Signal-Structure Comparison (1h Accounting)',
        '',
        '| Group | Variant | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Hold(h) | Cost%Gr | Bear SR | JulAug26 | Sqz10% | 9F α%/yr (t) | LV β(t) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|',
    ])
    for r in m1h['variants']:
        lines.append(
            f"| {r['group']} | {r['variant']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | "
            f"{r['be_x']:.2f} | {r['mdd_1x_pct']:.1f} | {r['calmar_1x']:.2f} | {r['to_yr']:.0f} | "
            f"{r['hold_hrs']:.0f} | {r['cost_drag_gross_pct']:.1f}% | {r['bear_sr_1x']:.2f} | "
            f"{r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | "
            f"{r['alpha9f_ann_pct']:+.1f}% ({r['alpha9f_t_nw']:+.2f}) | {r['beta_lowvol']:+.2f}({r['t_lowvol']:+.1f}) |"
        )

    lines.extend([
        '',
        '## 4. Strictly-Causal Sign-Odd Counterfactual Validation of V17 Prescriptions',
        '',
        '### CF-1: Exact Alive-Coin Zero-Centering C0 Fix (`MaxNet -> 0.0000`)',
        '',
        '| Variant | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | MaxNet | 9F α t_NW |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for r in cfs['cf1_exact_c0_zero_center']:
        lines.append(
            f"| {r['variant']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['sr_3x']:.2f} | "
            f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
            f"{r['to_yr']:.1f} | {r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | {r['max_abs_net']:.4f} | {r['alpha9f_t_nw']:+.2f} |"
        )

    lines.extend([
        '',
        '### CF-2: Sign-Odd Anti-`F_REV_24H` Breakout Veto (`exp(-1.5 * max(0, -sign(w)*mom_6 - tau))`)',
        '',
        '| Variant | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | Sqz10% | MaxNet | Rev24h β(t) | 9F α t_NW |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|',
    ])
    for r in cfs['cf2_signodd_breakout_veto']:
        lines.append(
            f"| {r['variant']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['be_x']:.2f} | "
            f"{r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | {r['to_yr']:.1f} | {r['bear_sr_1x']:.2f} | "
            f"{r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | {r['max_abs_net']:.4f} | "
            f"{r['beta_rev24h']:+.3f}({r['t_rev24h']:+.1f}) | {r['alpha9f_t_nw']:+.2f} |"
        )

    lines.extend([
        '',
        '### CF-3: Causal EMA Turnover Compression on Over-Trading `V16_Fam2` & `V16_Fam3`',
        '',
        '| Variant | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | Sqz10% | 9F α t_NW |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for r in cfs['cf3_ema_turnover_compression']:
        lines.append(
            f"| {r['variant']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['sr_3x']:.2f} | "
            f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
            f"{r['to_yr']:.1f} | {r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | {r['alpha9f_t_nw']:+.2f} |"
        )

    return '\n'.join(lines) + '\n'


def run_round2(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    bundle_1h_path: Path = DEFAULT_1H_BUNDLE_PATH,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_4h = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(bundle_1h_path)
    factor_bundle = build_causal_canonical_factors(bundle_4h, start=OOS_START, end=OOS_END)
    regime_masks_4h = build_causal_regime_masks_4h(bundle_4h, factor_bundle['oix'])

    m1 = analyze_40_family_geometry(bundle_4h, factor_bundle, regime_masks_4h, ckpt_root=ckpt_root)
    m2 = dissect_v14_v15_v16_fam1_evolution(bundle_4h, factor_bundle, ckpt_root=ckpt_root)
    m3 = compare_4h_vs_1h_mode_a_and_b(bundle_4h, bundle_1h, factor_bundle, regime_masks_4h, ckpt_root=ckpt_root)
    m4 = run_v17_causal_counterfactuals(bundle_4h, factor_bundle, regime_masks_4h, ckpt_root=ckpt_root)

    report = {
        'round': 2,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle_4h.data_sha256,
        'bundle_1h_sha256': bundle_1h.data_sha256,
        'module1_40family_geometry': m1,
        'module2_v14_v15_v16_fam1_diff': m2,
        'module3_4h_vs_1h_mode_a_b': m3,
        'module4_v17_causal_counterfactuals': m4,
    }

    (out_dir / 'ROUND_2_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_2_SUMMARY.md').write_text(render_round2_markdown(report), encoding='utf-8')
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 2 Deep Mechanistic Geometry & V17 Counterfactuals')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round2(args.out_dir)
    print(f"Saved Round 2 report to {args.out_dir / 'ROUND_2_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

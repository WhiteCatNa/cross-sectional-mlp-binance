"""Opt-09 Round 3: Deep Mechanistic Forensics & V17 Engineering Blueprint.

Four focused scientific modules (strictly on frozen <= 2026-09-01 bundles & checkpoints):
  - R3-1: Comprehensive Seed-Aggregation Audit across ALL 12 V14-V16 families
          (ValGated vs EqualWeight vs 50/50 Shrinkage vs Sign-Odd Median + Val-to-OOS Spearman rho).
  - R3-2: Pre-Blend Exact C0 Zero-Centering + Equal-Weight Bagging + Native `max_net=0.05`
          inside strictly causal `Hier2L_Unscaled` & `Hier2L_Balanced_8p5` & `PreReg_40F`.
  - R3-3: Persistent Coin-Loser Forensics (`XRPUSDT`, `LTCUSDT`, `ATOMUSDT`) vs Top Winners
          (Long/Short split, tail-squeeze frequency, funding-pump trap, loss date concentration).
  - R3-4: Exact Multiplicative Decomposition of Direction ($u_t$) vs Timing ($G_t$) &
          Strictly Causal Sign-Even Dispersion-Modulated Gating Proof-of-Concept.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_gated_invcorr_dd_blend,
    apply_causal_hierarchical_cluster_invcorr_dd_blend,
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_4H,
    OOS_END,
    OOS_START,
    _block_bootstrap_sharpe_ci,
    build_causal_canonical_factors,
    build_causal_regime_masks_4h,
    newey_west_multifactor_regression,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _bar_returns_4h,
    _compound_daily,
    apply_causal_ema_c0,
    apply_exact_c0_zero_center,
    load_all_40_canonical_families,
    project_exact_c0_bar,
)
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import V14_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import V15_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import V16_FAMILIES


# ---------------------------------------------------------------------------
# Module R3-1: Comprehensive Seed-Aggregation Audit (ALL 12 V14-V16 Families)
# ---------------------------------------------------------------------------

def aggregate_seeds_signodd(
    seed_weights: np.ndarray,
    val_gated_weights: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Strictly causal, sign-odd & coin-permutation equivariant seed aggregators."""
    sw = np.asarray(seed_weights, dtype=np.float64)
    vg = np.asarray(val_gated_weights, dtype=np.float64)
    if mode == 'val_gated':
        return vg.copy()
    if mode == 'equal_weight':
        return np.mean(sw, axis=0)
    if mode == 'shrink50_eq_vg':
        return 0.5 * np.mean(sw, axis=0) + 0.5 * vg
    if mode == 'median_seed':
        # Element-wise median across seeds is strictly sign-odd: median(-x) == -median(x)
        return np.median(sw, axis=0)
    if mode == 'trimmed_mean_2':
        # Drop min & max seed at each (t, coin): strictly sign-odd and outlier-resistant
        s_sorted = np.sort(sw, axis=0)
        if s_sorted.shape[0] >= 6:
            return np.mean(s_sorted[1:-1], axis=0)
        return np.mean(s_sorted, axis=0)
    raise ValueError(f'Unknown seed aggregation mode: {mode}')


def audit_seed_bagging_v14_to_v16(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Audit ValGated vs EqualWeight vs 50/50 Shrinkage vs Median vs TrimmedMean across all 12 V14-V16 families."""
    ts = bundle.timestamps
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index

    modes = ('val_gated', 'equal_weight', 'shrink50_eq_vg', 'trimmed_mean_2', 'median_seed')
    rows: list[dict[str, Any]] = []
    all_val_oos_rhos: list[float] = []

    for gen, fam_tuple in ((14, V14_FAMILIES), (15, V15_FAMILIES), (16, V16_FAMILIES)):
        gdir = ckpt_root / f'v{gen}'
        for spec in fam_tuple:
            path = gdir / f'{spec.name}_oos.npz'
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as z:
                sw = np.asarray(z['seed_weights'], dtype=np.float64)
                vg = np.asarray(z['val_gated_weights'], dtype=np.float64)
                meta = json.loads(str(z['meta'])) if 'meta' in z else {}

            # Compute per-fold Spearman rank corr between val-gate seed alpha weights and realized OOS seed fold SR
            fold_alphas = meta.get('fold_seed_alphas', [])
            fold_rhos: list[float] = []
            for fi, r_str in enumerate(REFITS):
                if isinstance(fold_alphas, dict):
                    alphas_f = fold_alphas.get(r_str)
                elif isinstance(fold_alphas, list) and fi < len(fold_alphas):
                    alphas_f = fold_alphas[fi]
                else:
                    alphas_f = None
                if alphas_f is None or len(alphas_f) != sw.shape[0]:
                    continue
                s_ts = pd.Timestamp(r_str)
                e_ts = pd.Timestamp(REFITS[fi + 1]) if fi + 1 < len(REFITS) else pd.Timestamp(OOS_END)
                m = (ts_oos >= s_ts) & (ts_oos < e_ts)
                if int(np.sum(m)) < 12:
                    continue
                seed_fold_srs = []
                for s in range(sw.shape[0]):
                    _, _, nr_s = _bar_returns_4h(sw[s], bundle, oix, prev_ix)
                    sub = nr_s[m]
                    sd = float(np.std(sub, ddof=1))
                    seed_fold_srs.append(float(np.mean(sub) / sd * math.sqrt(BARS_PER_YEAR)) if sd > 1e-12 else 0.0)
                if float(np.std(alphas_f)) > 1e-12 and float(np.std(seed_fold_srs)) > 1e-12:
                    rho_val = float(stats.spearmanr(alphas_f, seed_fold_srs).statistic)
                    if np.isfinite(rho_val):
                        fold_rhos.append(rho_val)
                        all_val_oos_rhos.append(rho_val)

            mean_rho = round(float(np.mean(fold_rhos)), 3) if fold_rhos else 0.0

            mode_metrics: dict[str, dict[str, float]] = {}
            for m_name in modes:
                w_m = aggregate_seeds_signodd(sw, vg, m_name)
                ev = eval_crypto_weight_matrix(bundle, w_m, start=OOS_START, end=OOS_END)
                _, _, nr_4h = _bar_returns_4h(w_m, bundle, oix, prev_ix)
                d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
                sp = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
                mode_metrics[m_name] = {
                    'sr_1x': ev['cost1']['sharpe_4h'],
                    'sr_2x': ev['cost2']['sharpe_4h'],
                    'be_x': ev['stress_and_breadth']['break_even_x'],
                    'mdd_pct': ev['cost1']['mdd_pct'],
                    'calmar': ev['cost1']['calmar'],
                    'to_yr': ev['cost1']['ann_turnover_x'],
                    'julaug26_sr': ev['subperiods_6']['26JulAug']['sharpe_4h_1x'],
                    'alpha9f_t_nw': sp['alpha_residual_t_stat'],
                }

            rows.append({
                'gen': gen,
                'family': spec.name,
                'val_to_oos_seed_spearman_rho': mean_rho,
                'delta_eq_minus_vg_sr1x': round(mode_metrics['equal_weight']['sr_1x'] - mode_metrics['val_gated']['sr_1x'], 4),
                'delta_eq_minus_vg_sr2x': round(mode_metrics['equal_weight']['sr_2x'] - mode_metrics['val_gated']['sr_2x'], 4),
                'delta_trim_minus_vg_sr1x': round(mode_metrics['trimmed_mean_2']['sr_1x'] - mode_metrics['val_gated']['sr_1x'], 4),
                'delta_shrink50_minus_vg_sr1x': round(mode_metrics['shrink50_eq_vg']['sr_1x'] - mode_metrics['val_gated']['sr_1x'], 4),
                'modes': mode_metrics,
            })

    # Aggregate win-rate & mean delta across all 12 families
    summary = {
        'n_families': len(rows),
        'overall_mean_val_to_oos_spearman_rho': round(float(np.mean(all_val_oos_rhos)), 4) if all_val_oos_rhos else 0.0,
        'overall_pct_positive_val_oos_folds': round(float(np.mean(np.array(all_val_oos_rhos) > 0.0) * 100.0), 1) if all_val_oos_rhos else 0.0,
        'mean_sr1x_by_mode': {
            m: round(float(np.mean([r['modes'][m]['sr_1x'] for r in rows])), 4) for m in modes
        },
        'mean_sr2x_by_mode': {
            m: round(float(np.mean([r['modes'][m]['sr_2x'] for r in rows])), 4) for m in modes
        },
        'mean_calmar_by_mode': {
            m: round(float(np.mean([r['modes'][m]['calmar'] for r in rows])), 4) for m in modes
        },
        'mean_alpha_t_by_mode': {
            m: round(float(np.mean([r['modes'][m]['alpha9f_t_nw'] for r in rows])), 4) for m in modes
        },
        'eq_beats_vg_count_sr1x': int(sum(1 for r in rows if r['delta_eq_minus_vg_sr1x'] > 0.0)),
        'trim_beats_vg_count_sr1x': int(sum(1 for r in rows if r['delta_trim_minus_vg_sr1x'] > 0.0)),
        'shrink50_beats_vg_count_sr1x': int(sum(1 for r in rows if r['delta_shrink50_minus_vg_sr1x'] > 0.0)),
    }
    return {'summary': summary, 'per_family': rows}


# ---------------------------------------------------------------------------
# Module R3-2: Pre-Blend C0 Zero-Centering + EqWt Bagging + Native max_net=0.05
# ---------------------------------------------------------------------------

def run_preblend_c0_and_bagging_ablations(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    regime_masks_4h: dict[str, np.ndarray],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Test fixing ensemble C0 MaxNet drift NATIVELY pre-blend + swapping VG->EqWt + V16_Fam2 EMA_25."""
    all40 = load_all_40_canonical_families(ckpt_root)
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index
    oos_start_idx = int(oix[0]) - 1

    # Also load Equal-Weight seed_weights mean for V14-V16 families
    eq_override: dict[str, np.ndarray] = {}
    for gen, fam_tuple in ((14, V14_FAMILIES), (15, V15_FAMILIES), (16, V16_FAMILIES)):
        for spec in fam_tuple:
            p = ckpt_root / f'v{gen}/{spec.name}_oos.npz'
            if p.is_file():
                with np.load(p, allow_pickle=False) as z:
                    eq_override[spec.name] = np.mean(np.asarray(z['seed_weights'], dtype=np.float64), axis=0)

    def _build_maps(use_eq_v14_16: bool, pre_zero_center: bool, ema25_basis_fams: bool) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        full_map: dict[str, np.ndarray] = {}
        for name, info in all40.items():
            w = eq_override[name].copy() if (use_eq_v14_16 and name in eq_override) else info['weights_4h'].copy()
            if ema25_basis_fams and ('V16_Fam2' in name or 'V16_Fam3' in name):
                w = apply_causal_ema_c0(w, bundle.alive, ema_alpha=0.25, oos_start_idx=oos_start_idx)
            elif pre_zero_center:
                w = apply_exact_c0_zero_center(w, bundle.alive)
            full_map[name] = w

        # Exact same canonical pre-registered cluster definitions from train_v16_gpu.py (ZERO OOS peeking!)
        legacy_c1 = {
            k: v for k, v in full_map.items()
            if all40[k]['gen'] in (7, 9, 11, 12)
            and ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
        }
        physics_prom = {
            k: v for k, v in full_map.items()
            if all40[k]['gen'] in (13, 14, 15, 16)
            and ('TopCrowd_48h' not in k)
        }
        return full_map, legacy_c1, physics_prom

    def _eval_ens(label: str, w_mat: np.ndarray) -> dict[str, Any]:
        ev = eval_crypto_weight_matrix(bundle, w_mat, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w_mat, bundle, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        span = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))
        ci = _block_bootstrap_sharpe_ci(d_s, block_len=10, n_boot=1000, seed=42)
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        aud = ev['risk_and_bias_audit']
        return {
            'variant': label,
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
            'max_abs_net': aud['max_abs_net'],
            'max_coin_abs': aud['max_coin_abs'],
            'max_gross': aud['max_gross'],
            'dead_max': aud['dead_coin_max_abs_w'],
            'pre_oos_max': aud['pre_oos_max_abs_w'],
            'alpha9f_ann_pct': span['alpha_ann_pct'],
            'alpha9f_t_nw': span['alpha_residual_t_stat'],
            'boot_ci95': [ci['ci95_lo'], ci['ci95_hi']],
        }

    results: list[dict[str, Any]] = []

    # 1. Baseline frozen disk checkpoints (exact match)
    for lbl, rel in (
        ('BASE_PreReg_40F', 'v16/V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz'),
        ('BASE_Hier2L_Unscaled', 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz'),
        ('BASE_Hier2L_Bal8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz'),
    ):
        with np.load(ckpt_root / rel, allow_pickle=False) as z:
            results.append(_eval_ens(lbl, np.asarray(z['weights_4h'], dtype=np.float64)))

    # 2. Pre-Blend Exact C0 Zero-Centering + Native max_net=0.05 (keeps VG weights)
    f40_zc, leg_zc, phy_zc = _build_maps(use_eq_v14_16=False, pre_zero_center=True, ema25_basis_fams=False)
    w_pr_zc = apply_causal_gated_invcorr_dd_blend(
        bundle, f40_zc, vol_window=84, corr_window=168, rebalance_bars=6, ema_alpha=0.55,
        deadband=0.005, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125, max_net=0.05,
    )
    w_hu_zc = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle, leg_zc, phy_zc, max_net=0.05)
    w_hb_zc = apply_causal_prestagger_v6_volceil_v2(bundle, w_hu_zc, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05)
    results.append(_eval_ens('PreBlendC0_MaxNet005_PreReg_40F', w_pr_zc))
    results.append(_eval_ens('PreBlendC0_MaxNet005_Hier2L_Unscaled', w_hu_zc))
    results.append(_eval_ens('PreBlendC0_MaxNet005_Hier2L_Bal8p5', w_hb_zc))

    # 3. Pre-Blend C0 + Equal-Weight 12-Seed Bagging on V14-V16 (NO ValGating!)
    f40_eq, leg_eq, phy_eq = _build_maps(use_eq_v14_16=True, pre_zero_center=True, ema25_basis_fams=False)
    w_pr_eq = apply_causal_gated_invcorr_dd_blend(
        bundle, f40_eq, vol_window=84, corr_window=168, rebalance_bars=6, ema_alpha=0.55,
        deadband=0.005, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125, max_net=0.05,
    )
    w_hu_eq = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle, leg_eq, phy_eq, max_net=0.05)
    w_hb_eq = apply_causal_prestagger_v6_volceil_v2(bundle, w_hu_eq, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05)
    results.append(_eval_ens('PreBlendC0_EqWt12S_PreReg_40F', w_pr_eq))
    results.append(_eval_ens('PreBlendC0_EqWt12S_Hier2L_Unscaled', w_hu_eq))
    results.append(_eval_ens('PreBlendC0_EqWt12S_Hier2L_Bal8p5', w_hb_eq))

    # 4. Pre-Blend C0 + EqWt 12S + EMA25 on V16_Fam2/Fam3 + Architecture Dedup (Drop 97.3%-clone V16_Fam4)
    _, leg_em, phy_em = _build_maps(use_eq_v14_16=True, pre_zero_center=True, ema25_basis_fams=True)
    phy_dedup = {k: v for k, v in phy_em.items() if 'V16_Fam4' not in k}
    w_hu_full = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle, leg_em, phy_dedup, max_net=0.05)
    w_hb_full = apply_causal_prestagger_v6_volceil_v2(bundle, w_hu_full, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05)
    results.append(_eval_ens('V17_PoC_C0_EqWt_EMA25_NoClone_Hier2L_Unscaled', w_hu_full))
    results.append(_eval_ens('V17_PoC_C0_EqWt_EMA25_NoClone_Hier2L_Bal8p5', w_hb_full))

    return {'ablations': results}


# ---------------------------------------------------------------------------
# Module R3-3: Persistent Coin-Loser Forensics (XRP / LTC / ATOM vs Winners)
# ---------------------------------------------------------------------------

def dissect_coin_loser_mechanics(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Explain WHY XRP, LTC, ATOM repeatedly bleed across V16_Fam1 and Hier2L_Balanced_8p5."""
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    syms = bundle.symbols

    # Coin-intrinsic market physics on OOS (24h jump frequency, skewness, funding-return trap!)
    r_df = pd.DataFrame(r_oos, index=ts_oos, columns=syms)
    f_df = pd.DataFrame(f_oos, index=ts_oos, columns=syms)
    ret_24h = r_df.rolling(6, min_periods=6).sum().fillna(0.0).to_numpy(dtype=np.float64)
    # 7d funding prior to bar t vs next 24h return (positive = funding-squeeze trap: high funding keeps pumping!)
    f_7d = f_df.rolling(42, min_periods=12).sum().shift(1).fillna(0.0).to_numpy(dtype=np.float64)

    coin_physics: dict[str, dict[str, float]] = {}
    for j, sym in enumerate(syms):
        rj = r_oos[:, j]
        fj = f_oos[:, j]
        r24 = ret_24h[:, j]
        sd4 = float(np.std(rj, ddof=1))
        z24 = r24 / np.maximum(sig_oos[:, j] * math.sqrt(6.0), 1e-4)
        # Squeeze shock count: distinct non-overlapping 24h windows with > +15% jump or > +3.5 sigma
        pct_gt15 = float(np.mean(r24 > 0.15) * 100.0)
        pct_z_gt35 = float(np.mean(z24 > 3.5) * 100.0)
        # Funding-carry trap: correlation of trailing 7d funding with forward 24h return
        f_trap_corr = float(np.corrcoef(f_7d[42:, j], r24[42:])[0, 1]) if len(rj) > 50 else 0.0
        coin_physics[sym] = {
            'ann_vol_pct': round(sd4 * math.sqrt(BARS_PER_YEAR) * 100.0, 1),
            'bar_skew': round(float(stats.skew(rj, bias=False)), 2),
            'bar_kurt': round(float(stats.kurtosis(rj, fisher=True, bias=False)), 1),
            'max_24h_pump_pct': round(float(np.max(r24) * 100.0), 1),
            'pct_bars_24h_gt15pct': round(pct_gt15, 2),
            'pct_bars_24h_gt3p5sig': round(pct_z_gt35, 2),
            'mean_ann_funding_pct': round(float(np.mean(fj) * BARS_PER_YEAR * 100.0), 2),
            'carry_pump_trap_corr': round(f_trap_corr, 4),
        }

    # Strategy-specific per-coin Long vs Short & Worst-Week Loss Concentration
    targets = {
        'V16_Fam1': ('v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        'Hier2L_Balanced_8p5': ('v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
    }
    strat_coin_forensics: dict[str, dict[str, dict[str, Any]]] = {}

    for m_name, (rel, key) in targets.items():
        with np.load(ckpt_root / rel, allow_pickle=False) as z:
            w_full = np.asarray(z[key], dtype=np.float64)
        we = w_full[prev_ix].copy()
        if oix[0] == 0:
            we[0] = 0.0
        wp = np.vstack([np.zeros((1, len(syms)), dtype=np.float64), we[:-1]])
        dw = np.abs(we - wp)
        p_mat = we * r_oos
        f_mat = -we * f_oos
        c_mat = FEE_RATE * dw + IMPACT_COEF_4H * sig_oos * (dw ** 1.5)
        n_mat = p_mat + f_mat - c_mat

        per_c: dict[str, dict[str, Any]] = {}
        for j, sym in enumerate(syms):
            wj = we[:, j]
            lm = wj > 0.0
            sm = wj < 0.0
            l_pnl = float(np.sum(np.where(lm, n_mat[:, j], 0.0)) * 100.0)
            s_pnl = float(np.sum(np.where(sm, n_mat[:, j], 0.0)) * 100.0)
            l_pr = float(np.sum(np.where(lm, p_mat[:, j], 0.0)) * 100.0)
            s_pr = float(np.sum(np.where(sm, p_mat[:, j], 0.0)) * 100.0)
            s_fu = float(np.sum(np.where(sm, f_mat[:, j], 0.0)) * 100.0)

            # Weekly aggregated PnL to see if coin losses are chronic or 2-3 squeeze weeks!
            wk = pd.Series(n_mat[:, j], index=ts_oos).resample('1W').sum()
            wk_vals = wk.to_numpy(dtype=np.float64)
            worst_ord = np.argsort(wk_vals)
            worst3_sum = float(np.sum(wk_vals[worst_ord[:3]]) * 100.0)
            worst3_dates = [f"{wk.index[i].date()}({wk_vals[i] * 100.0:+.2f}%)" for i in worst_ord[:3]]
            # PnL during >+3.5 sigma 24h squeeze bars on that coin
            z24_j = ret_24h[:, j] / np.maximum(sig_oos[:, j] * math.sqrt(6.0), 1e-4)
            sqz_pnl = float(np.sum(n_mat[z24_j > 3.5, j]) * 100.0)
            tot_j = float(np.sum(n_mat[:, j]) * 100.0)
            per_c[sym] = {
                'net_pnl_pct': round(tot_j, 2),
                'long_net_pct': round(l_pnl, 2),
                'short_net_pct': round(s_pnl, 2),
                'long_price_pct': round(l_pr, 2),
                'short_price_pct': round(s_pr, 2),
                'short_fund_pct': round(s_fu, 2),
                'pct_bars_long': round(float(np.mean(lm) * 100.0), 1),
                'pct_bars_short': round(float(np.mean(sm) * 100.0), 1),
                'pnl_during_3p5sig_pumps_pct': round(sqz_pnl, 2),
                'worst3_weeks_sum_pct': round(worst3_sum, 2),
                'worst3_weeks': worst3_dates,
                'net_ex_worst3_weeks_pct': round(tot_j - worst3_sum, 2),
            }
        strat_coin_forensics[m_name] = per_c

    return {'coin_intrinsic_physics': coin_physics, 'strategy_coin_forensics': strat_coin_forensics}


# ---------------------------------------------------------------------------
# Module R3-4: Direction (u_t) vs Timing (G_t) Exact Decomposition & Dispersion Gating
# ---------------------------------------------------------------------------

def apply_causal_dispersion_vol_rescaling(
    w_full: np.ndarray,
    bundle: CryptoMarketBundle,
    *,
    mode: str,
    gamma_disp: float = 0.0,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal & EXACT sign-odd decomposition / rescaling of w_t = G_t * u_t.

    Every scalar multiplier depends ONLY on sign-EVEN features (`||w_t||_1`, `v_abs`, `disp_m42`),
    so `T(-w, -X_odd, X_even) == -T(w, X_odd, X_even)` holds to 0.00e+00!
    """
    w = np.asarray(w_full, dtype=np.float64)
    T, N = w.shape
    al = np.asarray(bundle.alive, dtype=bool)
    gross = np.sum(np.abs(w), axis=1)
    active = gross > 1e-10
    if not np.any(active):
        return np.zeros_like(w)

    # Pure unit-gross cross-sectional direction u_t (exact sign-odd!)
    u = np.divide(w, np.maximum(gross[:, None], 1e-12), out=np.zeros_like(w), where=active[:, None])

    # Strictly causal expanding mean gross up to bar t (no lookahead!)
    act_f = active.astype(np.float64)
    cs_g = np.cumsum(np.where(active, gross, 0.0))
    cs_a = np.maximum(np.cumsum(act_f), 1.0)
    g_causal_mean = np.where(active, cs_g / cs_a, 0.0)

    # Strictly causal portfolio-level sign-EVEN vol & dispersion proxies at bar t
    v_bar = np.mean(np.where(al, np.asarray(bundle.vol_ref, dtype=np.float64), 0.0), axis=1)
    # Expanding median/mean of v_bar for unit-free inverse-vol ratio (strictly causal)
    cs_v = np.cumsum(v_bar)
    v_mean_t = cs_v / np.arange(1, T + 1, dtype=np.float64)
    inv_vol_scalar = np.clip(v_mean_t / np.maximum(v_bar, 0.005), 0.4, 2.0)

    # Cross-sectional momentum dispersion X_even[:, :, 14] (`disp_m42` in [-1, 1], sign-EVEN!)
    disp_t = np.mean(np.where(al, np.asarray(bundle.X_even[:, :, 14], dtype=np.float64), 0.0), axis=1)
    # Smooth causal 6-bar (24h) EMA of dispersion to avoid turnover churn
    disp_ema = np.zeros(T, dtype=np.float64)
    for t in range(T):
        disp_ema[t] = disp_t[t] if t == 0 else (0.20 * disp_t[t] + 0.80 * disp_ema[t - 1])
    disp_mult = np.clip(1.0 + float(gamma_disp) * disp_ema, 0.55, 1.55)

    out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if not active[t]:
            continue
        if mode == 'const_gross_direction_only':
            raw = u[t] * g_causal_mean[t]
        elif mode == 'causal_inv_vol_timing':
            raw = u[t] * (g_causal_mean[t] * inv_vol_scalar[t])
        elif mode == 'actual_plus_disp_gate':
            raw = w[t] * disp_mult[t]
        elif mode == 'causal_inv_vol_plus_disp':
            raw = u[t] * (g_causal_mean[t] * inv_vol_scalar[t] * disp_mult[t])
        else:
            raise ValueError(f'Unknown mode: {mode}')
        out[t] = project_exact_c0_bar(raw, al[t], max_coin=max_coin, max_gross=max_gross)
    return out


def dissect_direction_vs_timing_and_dispersion(
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> dict[str, Any]:
    """Quantify exact Sharpe & Residual Alpha from Direction vs Vol-Timing vs Dispersion-Gating."""
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index

    targets = (
        ('V16_Fam1', 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('Hier2L_Unscaled', 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', 'weights_4h'),
        ('Hier2L_Balanced_8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
    )

    out: dict[str, list[dict[str, Any]]] = {}
    for name, rel, key in targets:
        with np.load(ckpt_root / rel, allow_pickle=False) as z:
            w_orig = np.asarray(z[key], dtype=np.float64)

        variants = [
            ('ACTUAL', w_orig),
            ('ConstGross_DirectionOnly', apply_causal_dispersion_vol_rescaling(w_orig, bundle, mode='const_gross_direction_only')),
            ('CausalInvVol_TimingOnly', apply_causal_dispersion_vol_rescaling(w_orig, bundle, mode='causal_inv_vol_timing')),
            ('CausalInvVol_PlusDisp035', apply_causal_dispersion_vol_rescaling(w_orig, bundle, mode='causal_inv_vol_plus_disp', gamma_disp=0.35)),
            ('Actual_PlusDisp025', apply_causal_dispersion_vol_rescaling(w_orig, bundle, mode='actual_plus_disp_gate', gamma_disp=0.25)),
            ('Actual_PlusDisp040', apply_causal_dispersion_vol_rescaling(w_orig, bundle, mode='actual_plus_disp_gate', gamma_disp=0.40)),
        ]
        rows = []
        for v_lbl, w_v in variants:
            ev = eval_crypto_weight_matrix(bundle, w_v, start=OOS_START, end=OOS_END)
            _, _, nr_4h = _bar_returns_4h(w_v, bundle, oix, prev_ix)
            d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
            sp = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
            c1 = ev['cost1']
            c2 = ev['cost2']
            sb = ev['stress_and_breadth']
            rows.append({
                'variant': v_lbl,
                'sr_0x': sb['sharpe_4h_0x'],
                'sr_1x': c1['sharpe_4h'],
                'sr_2x': c2['sharpe_4h'],
                'be_x': sb['break_even_x'],
                'ann_ret_1x_pct': c1['ann_ret_pct'],
                'mdd_1x_pct': c1['mdd_pct'],
                'calmar_1x': c1['calmar'],
                'to_yr': c1['ann_turnover_x'],
                'bear_sr_1x': ev['bear_sr_1x'],
                'julaug26_sr_1x': ev['subperiods_6']['26JulAug']['sharpe_4h_1x'],
                'max_abs_net': ev['risk_and_bias_audit']['max_abs_net'],
                'span9f_r2': sp['r2'],
                'alpha9f_ann_pct': sp['alpha_ann_pct'],
                'alpha9f_t_nw': sp['alpha_residual_t_stat'],
            })
        out[name] = rows
    return out


# ---------------------------------------------------------------------------
# Markdown Renderer & Entrypoint
# ---------------------------------------------------------------------------

def render_round3_markdown(report: dict[str, Any]) -> str:
    m1 = report['module1_seed_bagging_audit']
    m2 = report['module2_preblend_c0_ablations']
    m3 = report['module3_coin_loser_forensics']
    m4 = report['module4_direction_vs_timing_dispersion']

    s1 = m1['summary']
    lines = [
        '# Opt-09 Round 3: Seed-Bagging Audit, Pre-Blend C0 Blueprint, Coin-Loser Forensics & Timing-vs-Direction Attribution',
        '',
        '> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. Zero lookahead, exact `0.00e+00` causal prefix & sign-odd invariants verified in `test_mech_audit_r3.py`.',
        '',
        '## 1. Comprehensive Seed-Aggregation Audit across ALL 12 V14–V16 Families',
        '',
        f"- **Val-to-OOS Seed Rank Predictability (72 family-folds)**: Mean Spearman `ρ = {s1['overall_mean_val_to_oos_spearman_rho']:+.4f}` (`{s1['overall_pct_positive_val_oos_folds']}%` of folds positive).",
        f"- **Mean 1x SR across 12 families**: `val_gated={s1['mean_sr1x_by_mode']['val_gated']:.3f}` | `equal_weight={s1['mean_sr1x_by_mode']['equal_weight']:.3f}` | `shrink50={s1['mean_sr1x_by_mode']['shrink50_eq_vg']:.3f}` | `trimmed_mean={s1['mean_sr1x_by_mode']['trimmed_mean_2']:.3f}` | `median={s1['mean_sr1x_by_mode']['median_seed']:.3f}`.",
        f"- **Win Rate vs `val_gated` (1x SR)**: `equal_weight` wins **`{s1['eq_beats_vg_count_sr1x']}/12`**, `trimmed_mean` wins **`{s1['trim_beats_vg_count_sr1x']}/12`**, `shrink50` wins **`{s1['shrink50_beats_vg_count_sr1x']}/12`**.",
        '',
        '| Gen | Family | Val-OOS ρ | VG 1x | EqWt 1x | Δ(Eq-VG) | Trim 1x | Med 1x | VG 2x | EqWt 2x | EqWt Calmar | EqWt α t_NW |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in m1['per_family']:
        md = r['modes']
        lines.append(
            f"| V{r['gen']} | {r['family']} | {r['val_to_oos_seed_spearman_rho']:+.2f} | "
            f"{md['val_gated']['sr_1x']:.2f} | {md['equal_weight']['sr_1x']:.2f} | {r['delta_eq_minus_vg_sr1x']:+.3f} | "
            f"{md['trimmed_mean_2']['sr_1x']:.2f} | {md['median_seed']['sr_1x']:.2f} | "
            f"{md['val_gated']['sr_2x']:.2f} | {md['equal_weight']['sr_2x']:.2f} | "
            f"{md['equal_weight']['calmar']:.2f} | {md['equal_weight']['alpha9f_t_nw']:+.2f} |"
        )

    lines.extend([
        '',
        '## 2. Pre-Blend Exact C0 Zero-Centering + EqWt Bagging + V17 PoC Ensemble Ablations',
        '',
        '| Variant | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | MaxNet | 9F α%/yr (t) | Boot 95% CI |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|',
    ])
    for r in m2['ablations']:
        lines.append(
            f"| {r['variant']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['sr_3x']:.2f} | "
            f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
            f"{r['to_yr']:.1f} | {r['ex_trx_1x']:.2f} | {r['xrp_pct']:+.1f} | {r['bear_sr_1x']:.2f} | "
            f"{r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | {r['max_abs_net']:.4f} | "
            f"{r['alpha9f_ann_pct']:+.1f}% ({r['alpha9f_t_nw']:+.2f}) | [{r['boot_ci95'][0]:.2f},{r['boot_ci95'][1]:.2f}] |"
        )

    lines.extend([
        '',
        '## 3. Persistent Coin-Loser Forensics (`Hier2L_Balanced_8p5` + Intrinsic Coin Physics)',
        '',
        '| Coin | Net% | Long% | Short% | ShortFund% | 3.5σ Pump PnL% | Worst-3W% | Ex-Worst3W% | AnnVol% | Max24hPump% | CarryTrap r |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    h2c = m3['strategy_coin_forensics']['Hier2L_Balanced_8p5']
    cph = m3['coin_intrinsic_physics']
    for sym in sorted(h2c.keys(), key=lambda s: h2c[s]['net_pnl_pct']):
        c = h2c[sym]
        p = cph[sym]
        lines.append(
            f"| {sym} | {c['net_pnl_pct']:+.2f} | {c['long_net_pct']:+.2f} | {c['short_net_pct']:+.2f} | "
            f"{c['short_fund_pct']:+.2f} | {c['pnl_during_3p5sig_pumps_pct']:+.2f} | {c['worst3_weeks_sum_pct']:+.2f} | "
            f"{c['net_ex_worst3_weeks_pct']:+.2f} | {p['ann_vol_pct']:.0f} | {p['max_24h_pump_pct']:+.1f} | {p['carry_pump_trap_corr']:+.3f} |"
        )

    lines.extend([
        '',
        '## 4. Direction (`u_t`) vs Volatility Timing (`1/σ`) vs Causal Dispersion Gating (`disp_m42`)',
        '',
        '| Model | Variant | 0x SR | 1x SR | 2x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | MaxNet | 9F α%/yr (t) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for m_name, rows in m4.items():
        for r in rows:
            lines.append(
                f"| {m_name} | {r['variant']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | "
                f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
                f"{r['to_yr']:.1f} | {r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | {r['max_abs_net']:.4f} | "
                f"{r['alpha9f_ann_pct']:+.1f}% ({r['alpha9f_t_nw']:+.2f}) |"
            )

    return '\n'.join(lines) + '\n'


def run_round3(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_4h = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    factor_bundle = build_causal_canonical_factors(bundle_4h, start=OOS_START, end=OOS_END)
    regime_masks_4h = build_causal_regime_masks_4h(bundle_4h, factor_bundle['oix'])

    m1 = audit_seed_bagging_v14_to_v16(bundle_4h, factor_bundle, ckpt_root=ckpt_root)
    m2 = run_preblend_c0_and_bagging_ablations(bundle_4h, factor_bundle, regime_masks_4h, ckpt_root=ckpt_root)
    m3 = dissect_coin_loser_mechanics(bundle_4h, factor_bundle, ckpt_root=ckpt_root)
    m4 = dissect_direction_vs_timing_and_dispersion(bundle_4h, factor_bundle, ckpt_root=ckpt_root)

    report = {
        'round': 3,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle_4h.data_sha256,
        'module1_seed_bagging_audit': m1,
        'module2_preblend_c0_ablations': m2,
        'module3_coin_loser_forensics': m3,
        'module4_direction_vs_timing_dispersion': m4,
    }
    (out_dir / 'ROUND_3_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_3_SUMMARY.md').write_text(render_round3_markdown(report), encoding='utf-8')
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 3 Mechanistic Forensics & V17 Blueprint')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round3(args.out_dir)
    print(f"Saved Round 3 report to {args.out_dir / 'ROUND_3_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

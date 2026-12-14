"""Opt-09 Round 12: Anti-Overfit 2D Parameter-Plateau Stability Audit (`shrink_lambda` x `ema_alpha`)
and `max_net` C0 Tightness Pareto Curve (`0.00 .. 0.05`) for our Strict-C0 Champion.

Strictly operates ONLY on frozen `<= 2026-09-01` bundle & checkpoints.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    _apply_deadband_c0_np,
    _causal_invcorr_dd_raw_blend,
    apply_causal_prestagger_v6_volceil_v2,
    apply_causal_squeeze_brake_and_share_cap,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    OOS_END,
    OOS_START,
    _psr_and_dsr,
    build_causal_canonical_factors,
    build_causal_regime_masks_4h,
    newey_west_multifactor_regression,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _bar_returns_4h,
    _compound_daily,
    apply_causal_ema_c0,
    load_all_40_canonical_families,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r4 import (
    apply_c0_heavy_side,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r6 import (
    load_v14_to_v16_seed_cache,
)


def precompute_legacy_c1_exact(
    bundle: CryptoMarketBundle,
    all40: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Precompute Cluster-1 (Legacy V7/V9/V11/V12) bit-identical to `apply_causal_hierarchical_cluster_invcorr_dd_blend`."""
    leg = {
        k: apply_c0_heavy_side(info['weights_4h'], bundle.alive, max_net=0.05)
        for k, info in all40.items()
        if info['gen'] in (7, 9, 11, 12)
        and ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
    }
    c1_raw, _ = _causal_invcorr_dd_raw_blend(
        bundle, leg, vol_window=84, corr_window=168,
        corr_gamma=1.0, dd_k=50.0, dd_vol_norm=False, vol_floor_ann=0.03, alloc_ema=1.0,
    )
    return apply_causal_squeeze_brake_and_share_cap(
        bundle, c1_raw, rebalance_bars=6, ema_alpha=0.55,
        deadband=0.005, brake_strength=0.35, rel_share_cap=0.125,
        max_coin=0.18, max_net=0.50, max_gross=2.0,
    )


def build_plateau_point_exact(
    bundle: CryptoMarketBundle,
    w_c1: np.ndarray,
    all40: dict[str, dict[str, Any]],
    v14_16_seeds: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    shrink_lambda: float,
    ema_alpha: float,
    oos_start_idx: int,
    max_net: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact `(w_unscaled, w_bal8p5)` at `(shrink_lambda, ema_alpha, max_net)` bit-identical to Round 6."""
    lam = float(shrink_lambda)
    a = float(ema_alpha)
    phy: dict[str, np.ndarray] = {}
    for name, info in all40.items():
        if info['gen'] not in (13, 14, 15, 16):
            continue
        if 'TopCrowd_48h' in name or 'V16_Fam4' in name:
            continue
        if name in v14_16_seeds:
            sw, vg = v14_16_seeds[name]
            w = (1.0 - lam) * vg + lam * np.mean(sw, axis=0)
        else:
            w = info['weights_4h'].copy()

        if a < 0.999 and ('V16_Fam2' in name or 'V16_Fam3' in name):
            w = apply_causal_ema_c0(w, bundle.alive, ema_alpha=a, oos_start_idx=oos_start_idx)
        elif info['gen'] in (13, 14):
            w = apply_c0_heavy_side(w, bundle.alive, max_net=0.05)
        phy[name] = w

    c2_raw, _ = _causal_invcorr_dd_raw_blend(
        bundle, phy, vol_window=84, corr_window=168,
        corr_gamma=0.5, dd_k=1.5, dd_vol_norm=True, vol_floor_ann=0.0, alloc_ema=0.15,
    )
    w_c2 = _apply_deadband_c0_np(
        bundle, c2_raw, deadband=0.005, max_coin=0.18, max_net=0.50, max_gross=2.0, rel_share_cap=None,
    )
    l2_raw, _ = _causal_invcorr_dd_raw_blend(
        bundle, {'C1_Legacy': w_c1, 'C2_Ortho': w_c2}, vol_window=84, corr_window=168,
        corr_gamma=0.0, dd_k=1.5, dd_vol_norm=True, vol_floor_ann=0.0, alloc_ema=0.15,
    )
    w_hu_raw = _apply_deadband_c0_np(
        bundle, l2_raw, deadband=0.005, max_coin=0.18, max_net=0.50, max_gross=2.0, rel_share_cap=None,
    )
    w_hu = apply_c0_heavy_side(w_hu_raw, bundle.alive, max_net=max_net)
    w_hb_raw = apply_causal_prestagger_v6_volceil_v2(
        bundle, w_hu, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.50,
    )
    w_hb = apply_c0_heavy_side(w_hb_raw, bundle.alive, max_net=max_net)
    return w_hu, w_hb


def run_round12(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    factor_bundle = build_causal_canonical_factors(bundle, start=OOS_START, end=OOS_END)
    regime_masks_4h = build_causal_regime_masks_4h(bundle, factor_bundle['oix'])
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index
    oos_start_idx = int(oix[0]) - 1

    all40 = load_all_40_canonical_families(ckpt_root)
    v14_16_seeds = load_v14_to_v16_seed_cache(ckpt_root)
    w_c1 = precompute_legacy_c1_exact(bundle, all40)

    def _eval_pt(w_mat: np.ndarray, extra: dict[str, Any]) -> dict[str, Any]:
        ev = eval_crypto_weight_matrix(bundle, w_mat, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w_mat, bundle, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        sp = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        aud = ev['risk_and_bias_audit']
        return {
            **extra,
            'sr_0x': sb['sharpe_4h_0x'],
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'bear_sr_1x': ev['bear_sr_1x'],
            'julaug26_sr_1x': ev['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'squeeze_top10_sr_1x': round(sqz_sr, 3),
            'max_abs_net': aud['max_abs_net'],
            'alpha9f_t_nw': sp['alpha_residual_t_stat'],
            'dsr_neff132': _psr_and_dsr(d_s, n_trials=132)['dsr_n40'],
            'dsr_nnom266': _psr_and_dsr(d_s, n_trials=266)['dsr_n40'],
        }

    # 1. 5x5 Anti-Overfit Plateau Surface
    lambdas = (0.00, 0.25, 0.50, 0.75, 1.00)
    alphas = (0.20, 0.25, 0.35, 0.50, 1.00)
    grid_rows: list[dict[str, Any]] = []
    sr1_mat = np.zeros((len(lambdas), len(alphas)), dtype=np.float64)
    sr2_mat = np.zeros((len(lambdas), len(alphas)), dtype=np.float64)

    for i, lam in enumerate(lambdas):
        for j, a in enumerate(alphas):
            _, w_hb = build_plateau_point_exact(
                bundle, w_c1, all40, v14_16_seeds,
                shrink_lambda=lam, ema_alpha=a, oos_start_idx=oos_start_idx, max_net=0.05,
            )
            row = _eval_pt(w_hb, {'shrink_lambda': lam, 'ema_alpha': a, 'max_net_cap': 0.05})
            grid_rows.append(row)
            sr1_mat[i, j] = row['sr_1x']
            sr2_mat[i, j] = row['sr_2x']

    # Quantitative Plateau Stability Metrics around (lam=0.50 [i=2], alpha=0.25 [j=1])
    center_sr1 = float(sr1_mat[2, 1])
    interior = sr1_mat[1:4, 0:3]  # lam in [0.25..0.75], alpha in [0.20..0.35] (9 cells)
    interior_2x = sr2_mat[1:4, 0:3]
    neighbors = [
        float(sr1_mat[ii, jj])
        for ii in (1, 2, 3) for jj in (0, 1, 2)
        if not (ii == 2 and jj == 1)
    ]
    plateau_summary = {
        'center_point': {'shrink_lambda': 0.50, 'ema_alpha': 0.25, 'sr_1x': round(center_sr1, 4), 'sr_2x': round(float(sr2_mat[2, 1]), 4)},
        'all_25_mean_sr_1x': round(float(np.mean(sr1_mat)), 4),
        'all_25_std_sr_1x': round(float(np.std(sr1_mat, ddof=1)), 4),
        'all_25_min_sr_1x': round(float(np.min(sr1_mat)), 4),
        'all_25_max_sr_1x': round(float(np.max(sr1_mat)), 4),
        'pct_all_25_gt_base_2p61': round(float(np.mean(sr1_mat > 2.61) * 100.0), 1),
        'interior_3x3_mean_sr_1x': round(float(np.mean(interior)), 4),
        'interior_3x3_std_sr_1x': round(float(np.std(interior, ddof=1)), 4),
        'interior_3x3_min_sr_1x': round(float(np.min(interior)), 4),
        'interior_3x3_mean_sr_2x': round(float(np.mean(interior_2x)), 4),
        'max_neighbor_drop_around_center': round(center_sr1 - min(neighbors), 4),
    }

    # 2. 1D max_net C0 Tightness Pareto Curve at (lam=0.50, alpha=0.25)
    net_pareto: list[dict[str, Any]] = []
    for mn in (0.00, 0.01, 0.02, 0.03, 0.04, 0.05):
        _, w_mn = build_plateau_point_exact(
            bundle, w_c1, all40, v14_16_seeds,
            shrink_lambda=0.50, ema_alpha=0.25, oos_start_idx=oos_start_idx, max_net=mn,
        )
        net_pareto.append(_eval_pt(w_mn, {'shrink_lambda': 0.50, 'ema_alpha': 0.25, 'max_net_cap': mn}))

    report = {
        'round': 12,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle.data_sha256,
        'lambdas': list(lambdas),
        'alphas': list(alphas),
        'sr1_matrix': [[round(float(x), 4) for x in r] for r in sr1_mat],
        'sr2_matrix': [[round(float(x), 4) for x in r] for r in sr2_mat],
        'plateau_summary': plateau_summary,
        'grid_25_rows': grid_rows,
        'max_net_pareto': net_pareto,
    }
    (out_dir / 'ROUND_12_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_12_SUMMARY.md').write_text(render_round12_markdown(report), encoding='utf-8')
    return report


def render_round12_markdown(report: dict[str, Any]) -> str:
    ps = report['plateau_summary']
    lams = report['lambdas']
    alps = report['alphas']
    sr1 = report['sr1_matrix']
    sr2 = report['sr2_matrix']

    lines = [
        '# Opt-09 Round 12: Anti-Overfit 2D Parameter-Plateau Stability & `max_net` C0 Pareto Audit',
        '',
        '> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. Bit-exact equivalence with Round 6 verified in `test_mech_audit_r12.py`.',
        '',
        '## 1. Anti-Overfit Plateau Certification (`shrink_lambda` x `ema_alpha`, ALL Strict `MaxNet <= 0.0500`)',
        '',
        f"- **Champion Center (`λ=0.50, α=0.25`)**: `1x SR = {ps['center_point']['sr_1x']:.4f}`, `2x SR = {ps['center_point']['sr_2x']:.4f}`.",
        f"- **3×3 Interior Plateau (`λ ∈ [0.25, 0.75], α ∈ [0.20, 0.35]`, 9 cells)**: Mean `1x SR = {ps['interior_3x3_mean_sr_1x']:.4f} ± {ps['interior_3x3_std_sr_1x']:.4f}`, Min = **`{ps['interior_3x3_min_sr_1x']:.4f}`**, Mean `2x SR = {ps['interior_3x3_mean_sr_2x']:.4f}`, Max immediate neighbor drop = **`{ps['max_neighbor_drop_around_center']:.4f}`**.",
        f"- **Full 5×5 Grid (25 cells, incl. un-smoothed `α=1.0` & pure `λ=0/1`)**: Mean = `{ps['all_25_mean_sr_1x']:.4f} ± {ps['all_25_std_sr_1x']:.4f}`, Range = `[{ps['all_25_min_sr_1x']:.4f}, {ps['all_25_max_sr_1x']:.4f}]`, **`{ps['pct_all_25_gt_base_2p61']}%` of cells beat frozen `Hier2L_Bal8p5_ORIG (2.61)` while obeying `MaxNet <= 0.05`!**",
        '',
        '### 2D Surface — `1x Net Sharpe` (`2x Net Sharpe` in parentheses)',
        '',
        '| `shrink_λ \\ ema_α` | ' + ' | '.join(f'`α={a:.2f}`' for a in alps) + ' |',
        '|---|' + '|'.join('---:' for _ in alps) + '|',
    ]
    for i, lam in enumerate(lams):
        cells = [f"{sr1[i][j]:.2f} ({sr2[i][j]:.2f})" for j in range(len(alps))]
        lines.append(f"| `λ={lam:.2f}` | " + ' | '.join(cells) + ' |')

    lines.extend([
        '',
        '## 2. `max_net` C0 Tightness Pareto Curve (`0.00 -> 0.05` at `λ=0.50, α=0.25`, Heavy-Side C0)',
        '',
        '| `max_net` Cap | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | Sqz10% | Realized MaxNet | 9F α t | DSR(132/266) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for r in report['max_net_pareto']:
        lines.append(
            f"| {r['max_net_cap']:.2f} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['sr_3x']:.2f} | "
            f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
            f"{r['to_yr']:.1f} | {r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | "
            f"{r['max_abs_net']:.4f} | {r['alpha9f_t_nw']:+.2f} | {r['dsr_neff132']:.3f}/{r['dsr_nnom266']:.3f} |"
        )

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 12 2D Plateau & max_net Pareto Audit')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round12(args.out_dir)
    print(f"Saved Round 12 report to {args.out_dir / 'ROUND_12_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

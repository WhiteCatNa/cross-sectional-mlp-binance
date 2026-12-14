"""Opt-09 Round 10: Worst-5 Drawdown Episode Forensic Autopsy, Crisis-Alpha / Crash-Contagion
Audit, and Underwater / CVaR Tail-Risk Profile.

Strictly operates ONLY on frozen `<= 2026-09-01` bundle & checkpoints.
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
    CryptoEnvConfig,
    CryptoMarketBundle,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_4H,
    OOS_END,
    OOS_START,
    build_causal_canonical_factors,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _compound_daily,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    rollout_linear_actor_walkforward,
)


# ---------------------------------------------------------------------------
# 1. Exact Non-Overlapping Drawdown Episode Extractor
# ---------------------------------------------------------------------------

def extract_drawdown_episodes(
    nr_bar: np.ndarray,
    ts: pd.DatetimeIndex,
    *,
    top_k: int = 5,
    min_depth_pct: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Extract all distinct non-overlapping peak-to-trough-to-recovery episodes and underwater stats."""
    r = np.asarray(nr_bar, dtype=np.float64)
    T = len(r)
    eq = np.cumprod(np.maximum(1.0 + r, 1e-6))
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0  # <= 0.0

    # Walk through equity curve to segment distinct underwater episodes
    episodes: list[dict[str, Any]] = []
    in_dd = False
    peak_idx = 0
    trough_idx = 0
    trough_dd = 0.0

    for t in range(T):
        if dd[t] < -1e-12:
            if not in_dd:
                in_dd = True
                peak_idx = max(t - 1, 0)
                trough_idx = t
                trough_dd = float(dd[t])
            else:
                if dd[t] < trough_dd:
                    trough_dd = float(dd[t])
                    trough_idx = t
        else:
            if in_dd:
                episodes.append({
                    'peak_idx': int(peak_idx),
                    'trough_idx': int(trough_idx),
                    'recovery_idx': int(t),
                    'recovered': True,
                    'depth_pct': round(trough_dd * 100.0, 2),
                    'peak_date': str(ts[peak_idx].date()),
                    'trough_date': str(ts[trough_idx].date()),
                    'recovery_date': str(ts[t].date()),
                    'days_to_trough': round(float((ts[trough_idx] - ts[peak_idx]).total_seconds() / 86400.0), 1),
                    'days_underwater': round(float((ts[t] - ts[peak_idx]).total_seconds() / 86400.0), 1),
                })
                in_dd = False
    if in_dd:
        episodes.append({
            'peak_idx': int(peak_idx),
            'trough_idx': int(trough_idx),
            'recovery_idx': int(T - 1),
            'recovered': False,
            'depth_pct': round(trough_dd * 100.0, 2),
            'peak_date': str(ts[peak_idx].date()),
            'trough_date': str(ts[trough_idx].date()),
            'recovery_date': 'UNRECOVERED',
            'days_to_trough': round(float((ts[trough_idx] - ts[peak_idx]).total_seconds() / 86400.0), 1),
            'days_underwater': round(float((ts[T - 1] - ts[peak_idx]).total_seconds() / 86400.0), 1),
        })

    # Underwater & Tail Risk Summary
    ulcer_index_pct = float(math.sqrt(float(np.mean((dd * 100.0) ** 2))))
    years = float(T) / float(BARS_PER_YEAR)
    ann_ret_pct = float(((eq[-1] ** (1.0 / max(years, 1e-6))) - 1.0) * 100.0)
    martin_ratio = ann_ret_pct / max(ulcer_index_pct, 1e-6)
    max_uw_days = max((e['days_underwater'] for e in episodes), default=0.0)
    mean_uw_days = float(np.mean([e['days_underwater'] for e in episodes])) if episodes else 0.0

    # Daily tail metrics (CVaR 95/99, Omega, Gain-to-Pain)
    d_ret = _compound_daily(r, ts).to_numpy(dtype=np.float64)
    q05 = float(np.percentile(d_ret, 5.0))
    q01 = float(np.percentile(d_ret, 1.0))
    cvar95 = float(np.mean(d_ret[d_ret <= q05]) * 100.0) if np.any(d_ret <= q05) else 0.0
    cvar99 = float(np.mean(d_ret[d_ret <= q01]) * 100.0) if np.any(d_ret <= q01) else 0.0
    pos_sum = float(np.sum(np.maximum(d_ret, 0.0)))
    neg_sum = float(np.sum(np.maximum(-d_ret, 0.0)))
    gain_to_pain = float(np.sum(d_ret) / max(neg_sum, 1e-12))
    omega = float(pos_sum / max(neg_sum, 1e-12))

    uw_stats = {
        'mdd_pct': round(float(np.min(dd) * 100.0), 2),
        'ulcer_index_pct': round(ulcer_index_pct, 3),
        'martin_ratio': round(martin_ratio, 2),
        'max_underwater_days': round(max_uw_days, 1),
        'mean_underwater_days': round(mean_uw_days, 1),
        'pct_bars_at_new_high': round(float(np.mean(dd >= -1e-12) * 100.0), 1),
        'daily_var95_pct': round(q05 * 100.0, 3),
        'daily_cvar95_pct': round(cvar95, 3),
        'daily_cvar99_pct': round(cvar99, 3),
        'daily_omega_ratio': round(omega, 3),
        'daily_gain_to_pain': round(gain_to_pain, 3),
        'n_episodes_gt_1pct': int(sum(1 for e in episodes if e['depth_pct'] <= -1.0)),
    }

    filtered = [e for e in episodes if e['depth_pct'] <= -float(min_depth_pct)]
    filtered.sort(key=lambda e: e['depth_pct'])  # most negative first
    return filtered[:top_k], uw_stats


def autopsy_model_drawdowns_and_crisis(
    w_full: np.ndarray,
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Full Worst-5 Drawdown Episode Autopsy + Crisis-Alpha / BTC-Crash Contagion Audit."""
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    we = np.asarray(w_full[prev_ix], dtype=np.float64).copy()
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    net_mat = we * (r_oos - f_oos) - (FEE_RATE * dw + IMPACT_COEF_4H * sig_oos * (dw ** 1.5))
    nr_bar = np.sum(net_mat, axis=1)
    gross_bar = np.sum(np.abs(we), axis=1)
    syms = bundle.symbols

    top5, uw_stats = extract_drawdown_episodes(nr_bar, ts_oos, top_k=5, min_depth_pct=0.25)

    # Enrich each top-5 episode with exact coin & factor offenders + gross-throttle telemetry!
    df_fac4h = factor_bundle['df_4h_gross']
    enriched_episodes: list[dict[str, Any]] = []
    for ep in top5:
        s_i = ep['peak_idx'] + 1
        e_i = ep['trough_idx'] + 1
        sl = slice(s_i, max(e_i, s_i + 1))

        # Top 3 offending coins during peak -> trough
        coin_pnl = np.sum(net_mat[sl], axis=0) * 100.0
        coin_mean_w = np.mean(we[sl], axis=0)
        worst_c = np.argsort(coin_pnl)[:3]
        offending_coins = [
            {
                'symbol': syms[j],
                'pnl_pct': round(float(coin_pnl[j]), 2),
                'mean_w': round(float(coin_mean_w[j]), 4),
                'side': 'LONG' if coin_mean_w[j] > 0 else 'SHORT',
            }
            for j in worst_c
        ]

        # Canonical factor cumulative returns during exact episode window
        fac_cum = {
            fn: round(float(np.sum(df_fac4h[fn].to_numpy()[sl]) * 100.0), 2)
            for fn in CANONICAL_FACTOR_NAMES
        }
        worst_facs = sorted(fac_cum.items(), key=lambda kv: kv[1])[:3]

        # Gross exposure response: start vs min/end of drawdown (did VolCeil/SqueezeGuard de-risk?)
        g_peak = float(gross_bar[ep['peak_idx']])
        g_trough = float(gross_bar[ep['trough_idx']])
        g_min = float(np.min(gross_bar[sl]))
        enriched_episodes.append({
            **{k: v for k, v in ep.items() if not k.endswith('_idx')},
            'gross_at_peak': round(g_peak, 3),
            'gross_at_trough': round(g_trough, 3),
            'gross_min_in_dd': round(g_min, 3),
            'gross_change_pct': round((g_trough / max(g_peak, 1e-6) - 1.0) * 100.0, 1),
            'top3_offending_coins': offending_coins,
            'worst3_canonical_factors_pct': worst_facs,
            'btc_ret_in_dd_pct': fac_cum['BTC_MKT'],
        })

    # Crisis-Alpha & Tail-Event Contagion Audit (Daily Returns)
    d_strat = _compound_daily(nr_bar, ts_oos)
    btc_4h = r_oos[:, bundle.btc_idx] - f_oos[:, bundle.btc_idx]
    al_oos = bundle.alive[oix]
    alt_mask = np.ones(len(syms), dtype=bool)
    alt_mask[bundle.btc_idx] = False
    ew_alt_4h = np.sum(np.where(al_oos[:, alt_mask], r_oos[:, alt_mask], 0.0), axis=1) / np.maximum(
        np.sum(al_oos[:, alt_mask], axis=1), 1.0
    )
    d_btc = _compound_daily(btc_4h, ts_oos).reindex(d_strat.index).fillna(0.0)
    d_alt = _compound_daily(ew_alt_4h, ts_oos).reindex(d_strat.index).fillna(0.0)

    ys = d_strat.to_numpy(dtype=np.float64)
    yb = d_btc.to_numpy(dtype=np.float64)
    ya = d_alt.to_numpy(dtype=np.float64)

    def _event_slice(ref_arr: np.ndarray, idx_sel: np.ndarray) -> dict[str, float]:
        s_sub = ys[idx_sel]
        r_sub = ref_arr[idx_sel]
        return {
            'ref_mean_pct': round(float(np.mean(r_sub) * 100.0), 2),
            'strat_mean_pct': round(float(np.mean(s_sub) * 100.0), 3),
            'strat_sum_pct': round(float(np.sum(s_sub) * 100.0), 2),
            'strat_min_pct': round(float(np.min(s_sub) * 100.0), 2),
            'strat_win_rate_pct': round(float(np.mean(s_sub > 0.0) * 100.0), 1),
        }

    ord_btc = np.argsort(yb)
    ord_alt = np.argsort(ya)
    crisis_audit = {
        'btc_worst_10_crash_days': _event_slice(yb, ord_btc[:10]),
        'btc_best_10_meltup_days': _event_slice(yb, ord_btc[-10:]),
        'alt_worst_10_liq_days': _event_slice(ya, ord_alt[:10]),
        'alt_best_10_squeeze_days': _event_slice(ya, ord_alt[-10:]),
        'down_market_beta_btc_lt_neg2pct': round(
            float(np.cov(ys[yb < -0.02], yb[yb < -0.02])[0, 1] / max(float(np.var(yb[yb < -0.02])), 1e-12))
            if int(np.sum(yb < -0.02)) > 5 else 0.0, 4
        ),
        'up_market_beta_btc_gt_pos2pct': round(
            float(np.cov(ys[yb > 0.02], yb[yb > 0.02])[0, 1] / max(float(np.var(yb[yb > 0.02])), 1e-12))
            if int(np.sum(yb > 0.02)) > 5 else 0.0, 4
        ),
    }

    return {
        'underwater_and_tail_stats': uw_stats,
        'worst_5_drawdown_episodes': enriched_episodes,
        'crisis_alpha_and_contagion': crisis_audit,
    }


def run_round10(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    factor_bundle = build_causal_canonical_factors(bundle, start=OOS_START, end=OOS_END)

    # Also build matched-exec Lin_Equal4Laws_PreStag8p5 for direct tail-risk comparison
    def _unit(d: dict[int, float]) -> np.ndarray:
        v = np.zeros(40, dtype=np.float64)
        for k, val in d.items():
            v[k] = val
        return v / max(float(np.linalg.norm(v)), 1e-12)

    c_eq4 = (
        _unit({21: -0.5, 24: -0.5, 25: -0.5})
        + _unit({27: -0.5, 29: -0.5})
        + _unit({32: -0.5, 34: -0.5})
        + _unit({5: 0.4, 12: 0.4, 17: 0.4, 18: 0.4})
    )
    c_eq4 = c_eq4 / float(np.linalg.norm(c_eq4))
    w_lin_raw = rollout_linear_actor_walkforward(bundle, [c_eq4] * 6, env_cfg=CryptoEnvConfig(max_net=0.05), scale=1.5)
    w_lin_ps = apply_causal_prestagger_v6_volceil_v2(
        bundle, w_lin_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
    )

    targets: dict[str, np.ndarray] = {'Lin_Equal4Laws_PreStag8p5': w_lin_ps}
    for name, path, key in (
        ('V16_Fam1', ckpt_root / 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('Hier2L_Bal8p5_ORIG', ckpt_root / 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
        ('V17_Champ_StrictC0_Bal8p5', out_dir / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz', 'weights_4h'),
    ):
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                targets[name] = np.asarray(z[key], dtype=np.float64)

    out_models = {name: autopsy_model_drawdowns_and_crisis(w, bundle, factor_bundle) for name, w in targets.items()}
    report = {
        'round': 10,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle.data_sha256,
        'models': out_models,
    }
    (out_dir / 'ROUND_10_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_10_SUMMARY.md').write_text(render_round10_markdown(report), encoding='utf-8')
    return report


def render_round10_markdown(report: dict[str, Any]) -> str:
    models = report['models']
    lines = [
        '# Opt-09 Round 10: Worst-5 Drawdown Episode Forensic Autopsy & Crisis-Alpha / Contagion Audit',
        '',
        '> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. Compares our strict-C0 Deep-RL champion directly against `Hier2L_Bal8p5_ORIG`, `V16_Fam1`, and matched-execution `Lin_Equal4Laws_PreStag8p5`.',
        '',
        '## 1. Underwater, Ulcer Index, CVaR & Tail-Risk Profile',
        '',
        '| Model | MDD% | Ulcer% | Martin | MaxUW(d) | MeanUW(d) | DDs>1% | VaR95% | CVaR95% | CVaR99% | Omega | Gain/Pain |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, d in models.items():
        u = d['underwater_and_tail_stats']
        lines.append(
            f"| {name} | {u['mdd_pct']:.2f} | {u['ulcer_index_pct']:.3f} | {u['martin_ratio']:.2f} | "
            f"{u['max_underwater_days']:.0f} | {u['mean_underwater_days']:.1f} | {u['n_episodes_gt_1pct']} | "
            f"{u['daily_var95_pct']:.3f} | {u['daily_cvar95_pct']:.3f} | {u['daily_cvar99_pct']:.3f} | "
            f"{u['daily_omega_ratio']:.2f} | {u['daily_gain_to_pain']:.2f} |"
        )

    lines.extend([
        '',
        '## 2. Crisis-Alpha & Crash-Contagion Audit (BTC Worst-10 Crashes & Alt Best-10 Short Squeezes)',
        '',
        '| Model | BTC Worst-10 Crash Mean% (Win%) | BTC Best-10 Melt-Up Mean% (Win%) | Alt Worst-10 Liq Mean% (Win%) | Alt Best-10 Squeeze Mean% (Win%) | Down-BTC β | Up-BTC β |',
        '|---|---|---|---|---|---:|---:|',
    ])
    for name, d in models.items():
        c = d['crisis_alpha_and_contagion']
        bw = c['btc_worst_10_crash_days']
        bb = c['btc_best_10_meltup_days']
        aw = c['alt_worst_10_liq_days']
        ab = c['alt_best_10_squeeze_days']
        lines.append(
            f"| {name} | {bw['strat_mean_pct']:+.3f}% ({bw['strat_win_rate_pct']:.0f}%) | "
            f"{bb['strat_mean_pct']:+.3f}% ({bb['strat_win_rate_pct']:.0f}%) | "
            f"{aw['strat_mean_pct']:+.3f}% ({aw['strat_win_rate_pct']:.0f}%) | "
            f"{ab['strat_mean_pct']:+.3f}% ({ab['strat_win_rate_pct']:.0f}%) | "
            f"{c['down_market_beta_btc_lt_neg2pct']:+.4f} | {c['up_market_beta_btc_gt_pos2pct']:+.4f} |"
        )

    lines.extend([
        '',
        '## 3. Worst-5 Drawdown Episode Autopsy (`V17_Champ_StrictC0_Bal8p5`)',
        '',
        '| # | Peak -> Trough -> Recovery | Depth% | UW(d) | Gross (Peak→Tr) | Top-2 Offending Coins | Worst Factor(s) in Episode | BTC% |',
        '|---|---|---:|---:|---|---|---|---:|',
    ])
    if 'V17_Champ_StrictC0_Bal8p5' in models:
        for i, ep in enumerate(models['V17_Champ_StrictC0_Bal8p5']['worst_5_drawdown_episodes'], start=1):
            c_str = ', '.join(f"{x['symbol'].replace('USDT','')}({x['side'][0]}:{x['pnl_pct']:+.2f}%)" for x in ep['top3_offending_coins'][:2])
            f_str = ', '.join(f"{fn}({v:+.1f}%)" for fn, v in ep['worst3_canonical_factors_pct'][:2])
            lines.append(
                f"| {i} | {ep['peak_date']} → {ep['trough_date']} → {ep['recovery_date']} | "
                f"{ep['depth_pct']:.2f}% | {ep['days_underwater']:.0f} | "
                f"{ep['gross_at_peak']:.2f}→{ep['gross_at_trough']:.2f} ({ep['gross_change_pct']:+.0f}%) | "
                f"{c_str} | {f_str} | {ep['btc_ret_in_dd_pct']:+.1f}% |"
            )

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 10 Worst-5 Drawdown & Crisis-Alpha Audit')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round10(args.out_dir)
    print(f"Saved Round 10 report to {args.out_dir / 'ROUND_10_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

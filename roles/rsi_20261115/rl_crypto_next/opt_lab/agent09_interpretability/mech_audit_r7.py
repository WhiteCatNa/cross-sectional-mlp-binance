"""Opt-09 Round 7: Cross-Universe Economic-Law Universality Audit (U16 vs Disjoint U44 vs U60)
and Exact `u60 -> u16` Feature Domain-Shift Forensics for V17 Training.

Strictly operates ONLY on frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` &
`u60_binance_4h_bundle.npz`) explicitly sanctioned by Charter Rule 2.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    EVEN_CHANNEL_NAMES,
    FEE_RATE,
    IMPACT_COEF_4H,
    ODD_CHANNEL_NAMES,
    OOS_END,
    OOS_START,
    _cross_sectional_ls_weights,
    build_causal_canonical_factors,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _bar_returns_4h,
    _compound_daily,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    rollout_linear_actor_walkforward,
)

PRE_OOS_START = '2021-01-01'
PRE_OOS_END = '2024-01-01'


def slice_bundle_by_indices(
    bundle: CryptoMarketBundle,
    col_indices: list[int],
    *,
    btc_idx_override: int = 0,
) -> CryptoMarketBundle:
    """Create a strictly aligned sub-universe CryptoMarketBundle from a parent bundle."""
    idx = np.asarray(col_indices, dtype=np.int64)
    syms = [bundle.symbols[i] for i in col_indices]
    btc_idx = syms.index('BTCUSDT') if 'BTCUSDT' in syms else btc_idx_override
    return CryptoMarketBundle(
        timestamps=bundle.timestamps,
        symbols=syms,
        btc_idx=btc_idx,
        alive=bundle.alive[:, idx].copy(),
        ret1=bundle.ret1[:, idx].copy(),
        funding=bundle.funding[:, idx].copy(),
        vol_ref=bundle.vol_ref[:, idx].copy(),
        v6=bundle.v6[:, idx].copy(),
        btc_beta=bundle.btc_beta[:, idx].copy(),
        cov_shrunk=bundle.cov_shrunk[:, idx, :][:, :, idx].copy(),
        X_odd=bundle.X_odd[:, idx, :].copy(),
        X_even=bundle.X_even[:, idx, :].copy(),
        data_sha256=f'{bundle.data_sha256[:16]}_sub{len(syms)}',
    )


def compute_causal_factor_table_for_window(
    bundle: CryptoMarketBundle,
    start: str,
    end: str,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Compute strictly causal 8 cross-sectional canonical factor stats & daily gross series on [start, end)."""
    fb = build_causal_canonical_factors(bundle, start=start, end=end)
    cs_names = [n for n in CANONICAL_FACTOR_NAMES if n != 'BTC_MKT']
    stats_out = {n: fb['factor_stats'][n] for n in cs_names}
    return stats_out, fb['df_1d_gross'][cs_names]


def compute_cross_sectional_feature_ic_comparison(
    b_u16: CryptoMarketBundle,
    b_u44: CryptoMarketBundle,
    *,
    start: str = OOS_START,
    end: str = OOS_END,
    horizons: tuple[int, ...] = (1, 6, 42),
) -> dict[str, Any]:
    """Compare strictly causal forward cross-sectional IC of all 40 X_odd channels in U16 vs disjoint U44.

    Reveals exact transfer-invariant vs domain-shifted / sign-flipped features between U44 small/mid caps
    and U16 liquid execution coins!
    """
    def _ic_for_bundle(b: CryptoMarketBundle) -> dict[int, np.ndarray]:
        ts = b.timestamps
        oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
        T, N = b.ret1.shape
        tot_r = np.asarray(b.ret1, dtype=np.float64) - np.asarray(b.funding, dtype=np.float64)
        vol = np.maximum(np.asarray(b.vol_ref, dtype=np.float64), 0.005)
        al = np.asarray(b.alive, dtype=bool)
        Xo = np.asarray(b.X_odd, dtype=np.float64)

        cs = np.zeros((T + 1, N), dtype=np.float64)
        cs[1:] = np.cumsum(tot_r, axis=0)

        out_h: dict[int, np.ndarray] = {}
        for h in horizons:
            valid_t = oix[oix + h < T]
            fwd = (cs[valid_t + 1 + h] - cs[valid_t + 1]) / (vol[valid_t] * math.sqrt(float(h)))
            al_v = al[valid_t]
            # Demean forward return cross-sectionally per bar
            cnt = np.maximum(np.sum(al_v, axis=1, keepdims=True).astype(np.float64), 1.0)
            y = np.where(al_v, fwd, 0.0)
            y = np.where(al_v, y - np.sum(y, axis=1, keepdims=True) / cnt, 0.0)
            y_sd = np.sqrt(np.maximum(np.sum(y * y, axis=1) / cnt[:, 0], 1e-12))

            ics = np.zeros(40, dtype=np.float64)
            for ch in range(40):
                x = np.where(al_v, Xo[valid_t, :, ch], 0.0)
                x = np.where(al_v, x - np.sum(x, axis=1, keepdims=True) / cnt, 0.0)
                x_sd = np.sqrt(np.maximum(np.sum(x * x, axis=1) / cnt[:, 0], 1e-12))
                cov = np.sum(x * y, axis=1) / cnt[:, 0]
                bar_ic = np.divide(cov, x_sd * y_sd, out=np.zeros_like(cov), where=(x_sd > 1e-8) & (y_sd > 1e-8))
                # Mean IC across bars (in bps = * 10000 for readability, or raw corr)
                ics[ch] = float(np.mean(bar_ic))
            out_h[h] = ics
        return out_h

    ic_16 = _ic_for_bundle(b_u16)
    ic_44 = _ic_for_bundle(b_u44)

    # Focus on 24h (h=6) and 7d (h=42) horizons for feature-level transfer audit
    feature_rows = []
    for ch, cname in enumerate(ODD_CHANNEL_NAMES):
        c16_4h, c44_4h = float(ic_16[1][ch]), float(ic_44[1][ch])
        c16_24h, c44_24h = float(ic_16[6][ch]), float(ic_44[6][ch])
        c16_7d, c44_7d = float(ic_16[42][ch]), float(ic_44[42][ch])
        sign_match_24h = (c16_24h * c44_24h) > 0.0
        sign_match_7d = (c16_7d * c44_7d) > 0.0
        # Flag dangerous sign-flip features where U44 has opposite sign to U16 at 24h or 7d
        if (not sign_match_24h) and abs(c16_24h - c44_24h) > 0.008:
            transfer_tag = 'DOMAIN_SIGN_FLIP_24H'
        elif (not sign_match_7d) and abs(c16_7d - c44_7d) > 0.012:
            transfer_tag = 'DOMAIN_SIGN_FLIP_7D'
        elif sign_match_24h and sign_match_7d and (abs(c16_7d) >= 0.015 and abs(c44_7d) >= 0.015):
            transfer_tag = 'UNIVERSAL_STRONG_LAW'
        elif sign_match_24h and sign_match_7d:
            transfer_tag = 'TRANSFER_CONSISTENT'
        else:
            transfer_tag = 'WEAK_OR_NOISY'
        feature_rows.append({
            'ch': ch,
            'feature': cname,
            'ic_4h_u16': round(c16_4h, 4),
            'ic_4h_u44': round(c44_4h, 4),
            'ic_24h_u16': round(c16_24h, 4),
            'ic_24h_u44': round(c44_24h, 4),
            'ic_7d_u16': round(c16_7d, 4),
            'ic_7d_u44': round(c44_7d, 4),
            'gap_24h_u16_minus_u44': round(c16_24h - c44_24h, 4),
            'gap_7d_u16_minus_u44': round(c16_7d - c44_7d, 4),
            'transfer_tag': transfer_tag,
        })

    # Overall cross-feature IC correlation between U16 and U44
    ic_corr_4h = float(np.corrcoef(ic_16[1], ic_44[1])[0, 1])
    ic_corr_24h = float(np.corrcoef(ic_16[6], ic_44[6])[0, 1])
    ic_corr_7d = float(np.corrcoef(ic_16[42], ic_44[42])[0, 1])

    # Universe microstructure physics comparison (vol, 3.5-sigma squeeze rate, funding dispersion)
    def _univ_physics(b: CryptoMarketBundle) -> dict[str, float]:
        oix = np.flatnonzero((b.timestamps >= pd.Timestamp(start)) & (b.timestamps < pd.Timestamp(end)))
        al = b.alive[oix]
        r = np.asarray(b.ret1[oix], dtype=np.float64)
        f = np.asarray(b.funding[oix], dtype=np.float64)
        v = np.asarray(b.vol_ref[oix], dtype=np.float64)
        # 24h cumulative return z-score
        r_df = pd.DataFrame(np.where(al, r, np.nan))
        r24 = r_df.rolling(6, min_periods=6).sum().fillna(0.0).to_numpy(dtype=np.float64)
        z24 = np.where(al, r24 / np.maximum(v * math.sqrt(6.0), 1e-4), 0.0)
        return {
            'n_coins': int(b.ret1.shape[1]),
            'mean_alive_coins': round(float(np.mean(np.sum(al, axis=1))), 1),
            'median_ann_vol_pct': round(float(np.median(v[al]) * math.sqrt(BARS_PER_YEAR) * 100.0), 1),
            'mean_abs_funding_ann_pct': round(float(np.mean(np.abs(f[al])) * BARS_PER_YEAR * 100.0), 2),
            'pct_coin_bars_z24_gt_3p5': round(float(np.mean(z24[al] > 3.5) * 100.0), 3),
            'mean_disp_m42': round(float(np.mean(b.X_even[oix, :, 14][al])), 4),
            'mean_btc_corr': round(float(np.mean(b.X_even[oix, :, 16][al])), 4),
        }

    return {
        'ic_profile_corr_u16_vs_u44': {
            'horizon_4h': round(ic_corr_4h, 4),
            'horizon_24h': round(ic_corr_24h, 4),
            'horizon_7d': round(ic_corr_7d, 4),
        },
        'universe_physics': {
            'U16': _univ_physics(b_u16),
            'U44_Disjoint': _univ_physics(b_u44),
        },
        'tag_counts': {
            tag: int(sum(1 for r in feature_rows if r['transfer_tag'] == tag))
            for tag in ('UNIVERSAL_STRONG_LAW', 'TRANSFER_CONSISTENT', 'DOMAIN_SIGN_FLIP_24H', 'DOMAIN_SIGN_FLIP_7D', 'WEAK_OR_NOISY')
        },
        'features': feature_rows,
    }


def run_round7(
    out_dir: Path,
    *,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b16 = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    b60 = load_crypto_bundle(cache_path=bundle_dir / 'u60_binance_4h_bundle.npz')

    u16_set = set(b16.symbols)
    u44_indices = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    assert len(u44_indices) == len(b60.symbols) - len(b16.symbols)
    b44 = slice_bundle_by_indices(b60, u44_indices, btc_idx_override=0)

    # 1. All 8 Cross-Sectional Economic Laws across (U16, U44_Disjoint, U60_Full) x (PreOOS 2021-2023 vs OOS 2024-2026)
    factor_universality: dict[str, Any] = {}
    daily_oos_by_univ: dict[str, pd.DataFrame] = {}
    for u_lbl, b_u in (('U16', b16), ('U44_Disjoint', b44), ('U60_Full', b60)):
        st_pre, _ = compute_causal_factor_table_for_window(b_u, PRE_OOS_START, PRE_OOS_END)
        st_oos, df_oos = compute_causal_factor_table_for_window(b_u, OOS_START, OOS_END)
        factor_universality[u_lbl] = {'pre_oos_2021_2023': st_pre, 'oos_2024_2026': st_oos}
        daily_oos_by_univ[u_lbl] = df_oos

    # Cross-universe factor return correlation between U16 and completely disjoint U44!
    cs_names = [n for n in CANONICAL_FACTOR_NAMES if n != 'BTC_MKT']
    common_d = daily_oos_by_univ['U16'].index.intersection(daily_oos_by_univ['U44_Disjoint'].index)
    u16_vs_u44_fac_corr = {
        fn: round(float(np.corrcoef(
            daily_oos_by_univ['U16'].loc[common_d, fn].to_numpy(),
            daily_oos_by_univ['U44_Disjoint'].loc[common_d, fn].to_numpy(),
        )[0, 1]), 4)
        for fn in cs_names
    }

    # 2. Zero-Parameter `Lin_Equal4Laws` Matched-Execution Benchmark across U16, U44_Disjoint, U60_Full!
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

    lin4_by_univ: dict[str, Any] = {}
    lin4_daily: dict[str, np.ndarray] = {}
    for u_lbl, b_u in (('U16', b16), ('U44_Disjoint', b44), ('U60_Full', b60)):
        cfg = CryptoEnvConfig(max_net=0.05)
        w_raw = rollout_linear_actor_walkforward(b_u, [c_eq4] * 6, env_cfg=cfg, scale=1.5)
        w_ps = apply_causal_prestagger_v6_volceil_v2(
            b_u, w_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
        )
        ev_raw = eval_crypto_weight_matrix(b_u, w_raw, start=OOS_START, end=OOS_END)
        ev_ps = eval_crypto_weight_matrix(b_u, w_ps, start=OOS_START, end=OOS_END)

        oix = np.flatnonzero((b_u.timestamps >= pd.Timestamp(OOS_START)) & (b_u.timestamps < pd.Timestamp(OOS_END)))
        _, _, nr_ps = _bar_returns_4h(w_ps, b_u, oix, np.maximum(oix - 1, 0))
        lin4_daily[u_lbl] = _compound_daily(nr_ps, b_u.timestamps[oix]).reindex(common_d).fillna(0.0).to_numpy(dtype=np.float64)

        lin4_by_univ[u_lbl] = {
            'raw_exec': {
                'sr_0x': ev_raw['stress_and_breadth']['sharpe_4h_0x'],
                'sr_1x': ev_raw['cost1']['sharpe_4h'],
                'sr_2x': ev_raw['cost2']['sharpe_4h'],
                'be_x': ev_raw['stress_and_breadth']['break_even_x'],
                'mdd_pct': ev_raw['cost1']['mdd_pct'],
                'calmar': ev_raw['cost1']['calmar'],
                'to_yr': ev_raw['cost1']['ann_turnover_x'],
                'bear_sr': ev_raw['bear_sr_1x'],
                'pos_coins': f"{ev_raw['stress_and_breadth']['pos_coins']}/{ev_raw['stress_and_breadth']['total_coins']}",
            },
            'prestag_8p5': {
                'sr_0x': ev_ps['stress_and_breadth']['sharpe_4h_0x'],
                'sr_1x': ev_ps['cost1']['sharpe_4h'],
                'sr_2x': ev_ps['cost2']['sharpe_4h'],
                'be_x': ev_ps['stress_and_breadth']['break_even_x'],
                'ann_ret_pct': ev_ps['cost1']['ann_ret_pct'],
                'mdd_pct': ev_ps['cost1']['mdd_pct'],
                'calmar': ev_ps['cost1']['calmar'],
                'to_yr': ev_ps['cost1']['ann_turnover_x'],
                'bear_sr': ev_ps['bear_sr_1x'],
                'julaug26_sr': ev_ps['subperiods_6']['26JulAug']['sharpe_4h_1x'],
                'pos_coins': f"{ev_ps['stress_and_breadth']['pos_coins']}/{ev_ps['stress_and_breadth']['total_coins']}",
            },
        }

    lin4_corr_u16_u44 = round(float(np.corrcoef(lin4_daily['U16'], lin4_daily['U44_Disjoint'])[0, 1]), 4)

    # 3. Feature-by-Feature 40 X_odd Transfer IC Audit (U16 vs Disjoint U44)
    domain_shift = compute_cross_sectional_feature_ic_comparison(b16, b44, start=OOS_START, end=OOS_END)

    report = {
        'round': 7,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'pre_oos_window': {'start': PRE_OOS_START, 'end_exclusive': PRE_OOS_END},
        'bundle_u16_sha256': b16.data_sha256,
        'bundle_u60_sha256': b60.data_sha256,
        'n_disjoint_u44_coins': len(u44_indices),
        'factor_universality': factor_universality,
        'factor_corr_u16_vs_u44_oos': u16_vs_u44_fac_corr,
        'lin_equal4laws_cross_universe': lin4_by_univ,
        'lin_equal4laws_corr_u16_vs_u44': lin4_corr_u16_u44,
        'domain_shift_u60_to_u16': domain_shift,
    }
    (out_dir / 'ROUND_7_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_7_SUMMARY.md').write_text(render_round7_markdown(report), encoding='utf-8')
    return report


def render_round7_markdown(report: dict[str, Any]) -> str:
    fu = report['factor_universality']
    fc = report['factor_corr_u16_vs_u44_oos']
    l4 = report['lin_equal4laws_cross_universe']
    ds = report['domain_shift_u60_to_u16']
    cs_names = [n for n in CANONICAL_FACTOR_NAMES if n != 'BTC_MKT']

    lines = [
        '# Opt-09 Round 7: Cross-Universe Economic-Law Universality (`U16` vs Disjoint `U44` vs `U60`) & `u60 -> u16` Domain-Shift Audit',
        '',
        '> Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` & `u60_binance_4h_bundle.npz`, Charter Rule 2 compliant). `U44_Disjoint = U60 \\ U16` shares **ZERO coins** with `U16`!',
        '',
        '## 1. Are These Universal Binance Perp Market Laws (or Just a 16-Coin Fluke)?',
        '',
        '| Factor | U16 21–23 (0x/1x) | U44 21–23 (0x/1x) | U16 24–26 (0x/1x) | U44 24–26 (0x/1x) | U60 24–26 (0x/1x) | Corr(U16, U44) |',
        '|---|---|---|---|---|---|---:|',
    ]
    for fn in cs_names:
        u16_p = fu['U16']['pre_oos_2021_2023'][fn]
        u44_p = fu['U44_Disjoint']['pre_oos_2021_2023'][fn]
        u16_o = fu['U16']['oos_2024_2026'][fn]
        u44_o = fu['U44_Disjoint']['oos_2024_2026'][fn]
        u60_o = fu['U60_Full']['oos_2024_2026'][fn]
        lines.append(
            f"| {fn} | {u16_p['sharpe_4h_0x']:+.2f}/{u16_p['sharpe_4h_1x']:+.2f} | "
            f"{u44_p['sharpe_4h_0x']:+.2f}/{u44_p['sharpe_4h_1x']:+.2f} | "
            f"{u16_o['sharpe_4h_0x']:+.2f}/{u16_o['sharpe_4h_1x']:+.2f} | "
            f"{u44_o['sharpe_4h_0x']:+.2f}/{u44_o['sharpe_4h_1x']:+.2f} | "
            f"{u60_o['sharpe_4h_0x']:+.2f}/{u60_o['sharpe_4h_1x']:+.2f} | {fc[fn]:+.3f} |"
        )

    lines.extend([
        '',
        '## 2. Zero-Parameter `Lin_Equal4Laws_PreStag8p5` Executed Across Disjoint Universes (`2024-01 .. 2026-08`)',
        '',
        f"- Cross-universe daily return correlation between `U16` and completely disjoint `U44`: **`{report['lin_equal4laws_corr_u16_vs_u44']:+.3f}`**.",
        '',
        '| Universe | 0x SR | 1x SR | 2x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Bear SR | JulAug26 | PosCoins |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for u_lbl in ('U16', 'U44_Disjoint', 'U60_Full'):
        r = l4[u_lbl]['prestag_8p5']
        lines.append(
            f"| {u_lbl} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['be_x']:.2f} | "
            f"{r['ann_ret_pct']:+.1f} | {r['mdd_pct']:.2f} | {r['calmar']:.2f} | {r['to_yr']:.1f} | "
            f"{r['bear_sr']:.2f} | {r['julaug26_sr']:+.2f} | {r['pos_coins']} |"
        )

    ic_c = ds['ic_profile_corr_u16_vs_u44']
    up16 = ds['universe_physics']['U16']
    up44 = ds['universe_physics']['U44_Disjoint']
    lines.extend([
        '',
        '## 3. `u60 -> u16` Feature Domain-Shift Forensics (40 `X_odd` Channels)',
        '',
        f"- **40-Channel Cross-Sectional IC Profile Correlation (`U16` vs `U44`)**: 4h = **`{ic_c['horizon_4h']:+.3f}`**, 24h = **`{ic_c['horizon_24h']:+.3f}`**, 7d = **`{ic_c['horizon_7d']:+.3f}`**.",
        f"- **Universe Microstructure Shift**: `U16` median ann vol = `{up16['median_ann_vol_pct']}%`, 3.5σ squeeze rate = `{up16['pct_coin_bars_z24_gt_3p5']}%`, BTC corr = `{up16['mean_btc_corr']}`; `U44_Disjoint` median ann vol = `{up44['median_ann_vol_pct']}%`, 3.5σ squeeze rate = `{up44['pct_coin_bars_z24_gt_3p5']}%`, BTC corr = `{up44['mean_btc_corr']}`.",
        f"- **Transfer Tag Counts**: `{ds['tag_counts']}`.",
        '',
        '### Top Domain-Shifted / Sign-Flipped Features (`|IC_U16 - IC_U44|` Largest at 24h)',
        '',
        '| Feature | IC 4h (U16 / U44) | IC 24h (U16 / U44) | IC 7d (U16 / U44) | Gap 24h | Transfer Verdict |',
        '|---|---|---|---|---:|---|',
    ])
    sorted_gap = sorted(ds['features'], key=lambda r: abs(r['gap_24h_u16_minus_u44']), reverse=True)[:12]
    for r in sorted_gap:
        lines.append(
            f"| {r['feature']} | {r['ic_4h_u16']:+.4f} / {r['ic_4h_u44']:+.4f} | "
            f"{r['ic_24h_u16']:+.4f} / {r['ic_24h_u44']:+.4f} | "
            f"{r['ic_7d_u16']:+.4f} / {r['ic_7d_u44']:+.4f} | {r['gap_24h_u16_minus_u44']:+.4f} | {r['transfer_tag']} |"
        )

    lines.extend([
        '',
        '### Strongest Universal Transfer-Invariant Laws (`UNIVERSAL_STRONG_LAW`, Ranked by `|IC_7d_U16| + |IC_7d_U44|`)',
        '',
        '| Feature | IC 24h (U16 / U44) | IC 7d (U16 / U44) | Transfer Verdict |',
        '|---|---|---|---|',
    ])
    univ_laws = sorted(
        [r for r in ds['features'] if r['transfer_tag'] == 'UNIVERSAL_STRONG_LAW'],
        key=lambda r: abs(r['ic_7d_u16']) + abs(r['ic_7d_u44']),
        reverse=True,
    )[:12]
    for r in univ_laws:
        lines.append(
            f"| {r['feature']} | {r['ic_24h_u16']:+.4f} / {r['ic_24h_u44']:+.4f} | "
            f"{r['ic_7d_u16']:+.4f} / {r['ic_7d_u44']:+.4f} | {r['transfer_tag']} |"
        )

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 7 Cross-Universe Universality & Domain-Shift Audit')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round7(args.out_dir)
    print(f"Saved Round 7 report to {args.out_dir / 'ROUND_7_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

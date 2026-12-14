"""Opt-09 Round 14: Intraday 24-Hour UTC & Binance 8h Funding-Settlement Microstructure Audit
+ Strictly Causal 1h Execution Offset & TWAP Slicing (`TWAP-2`, `TWAP-4`) Verification.

Strictly operates ONLY on frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz` &
`u16_binance_1h_bundle.npz`) and existing checkpoints inside `agent09_interpretability/`.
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
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    FEE_RATE,
    IMPACT_COEF_1H,
    OOS_END,
    OOS_START,
    _psr_and_dsr,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _compound_daily,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r6 import (
    step_4h_weights_to_1h_causal,
)


# ---------------------------------------------------------------------------
# 1. Strictly Causal 1h Execution Delay & TWAP Slicers (Exact Sign-Odd!)
# ---------------------------------------------------------------------------

def apply_causal_1h_delay(w_1h: np.ndarray, delay_hours: int) -> np.ndarray:
    """Strictly causal +k hour execution delay (`out[t] = w_1h[t - k]`, 0 for `t < k`)."""
    k = int(delay_hours)
    if k <= 0:
        return np.asarray(w_1h, dtype=np.float64).copy()
    w = np.asarray(w_1h, dtype=np.float64)
    out = np.zeros_like(w)
    if k < len(w):
        out[k:] = w[:-k]
    return out


def apply_causal_1h_twap(w_1h: np.ndarray, twap_hours: int) -> np.ndarray:
    """Strictly causal K-hour equal-slice TWAP (`out[t] = mean(w_1h[max(0, t-K+1) : t+1])`).

    For a 4h step-held target weight `w_1h`, a `K=4` causal moving average splits every 4h rebalance
    into 4 exact equal 1h slices (0.25, 0.50, 0.75, 1.00), cutting `dw^1.5` market impact by ~50%
    while preserving exact `0.00e+00` causal prefix invariance, `0.00e+00` sign-odd equivariance,
    and hard C0 convexity (`|w| <= 0.18`, `gross <= 2.0`, `|net| <= 0.05`)!
    """
    K = max(int(twap_hours), 1)
    w = np.asarray(w_1h, dtype=np.float64)
    if K == 1:
        return w.copy()
    T, N = w.shape
    cs = np.zeros((T + 1, N), dtype=np.float64)
    cs[1:] = np.cumsum(w, axis=0)
    idx = np.arange(T)
    st = np.maximum(0, idx - K + 1)
    # Divide by K (zero-padded pre-start) so pre-OOS zeros smoothly ramp in cleanly without jumps
    return (cs[idx + 1] - cs[st]) / float(K)


# ---------------------------------------------------------------------------
# 2. Intraday 24h UTC & 8h Funding-Cycle Microstructure Dissection
# ---------------------------------------------------------------------------

def intraday_utc_and_funding_cycle_audit(
    w_1h: np.ndarray,
    bundle_1h: HourlyMarketBundle,
) -> dict[str, Any]:
    """Dissect 1h PnL, volatility, costs, and funding across 00..23 UTC, trading sessions, and 8h funding phase."""
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    prev = np.maximum(oix - 1, 0)
    we = np.asarray(w_1h[prev], dtype=np.float64).copy()
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev], dtype=np.float64)
    ts_oos = ts[oix]

    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(we * f_oos, axis=1)
    fee_bar = FEE_RATE * np.sum(dw, axis=1)
    imp_bar = IMPACT_COEF_1H * np.sum(sig_oos * (dw ** 1.5), axis=1)
    net_bar = price_bar + fund_bar - fee_bar - imp_bar
    hours = ts_oos.hour.to_numpy()

    def _bucket_stats(mask: np.ndarray) -> dict[str, float]:
        n = int(np.sum(mask))
        if n < 5:
            return {'n_bars': n, 'price_pnl_pct': 0.0, 'fund_pnl_pct': 0.0, 'cost_pct': 0.0, 'net_pnl_pct': 0.0, 'sr_1h': 0.0, 'vol_bps': 0.0}
        nb = net_bar[mask]
        sd = float(np.std(nb, ddof=1))
        sr = float(np.mean(nb) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0
        return {
            'n_bars': n,
            'price_pnl_pct': round(float(np.sum(price_bar[mask]) * 100.0), 2),
            'fund_pnl_pct': round(float(np.sum(fund_bar[mask]) * 100.0), 2),
            'fee_pct': round(float(np.sum(fee_bar[mask]) * 100.0), 2),
            'impact_pct': round(float(np.sum(imp_bar[mask]) * 100.0), 2),
            'net_pnl_pct': round(float(np.sum(nb) * 100.0), 2),
            'sr_1h': round(sr, 2),
            'vol_bps': round(sd * 10000.0, 2),
        }

    # 1. Exact 8-Hour Binance Funding Cycle Phase (h % 8: 0 = 00/08/16 UTC settlement bar)
    phase_8h = {f'phase_{p}h_post_settle': _bucket_stats((hours % 8) == p) for p in range(8)}

    # 2. Global Trading Sessions (UTC)
    sessions = {
        'Asia_00_07_UTC': _bucket_stats((hours >= 0) & (hours < 8)),
        'Europe_08_12_UTC': _bucket_stats((hours >= 8) & (hours < 13)),
        'US_Open_13_17_UTC': _bucket_stats((hours >= 13) & (hours < 18)),
        'US_Close_18_23_UTC': _bucket_stats((hours >= 18) & (hours < 24)),
    }

    # 3. Per-hour 00..23 UTC summary
    by_hour = {f'{h:02d}_UTC': _bucket_stats(hours == h) for h in range(24)}

    return {
        'funding_8h_cycle_phase': phase_8h,
        'global_sessions_utc': sessions,
        'by_hour_utc': by_hour,
    }


def run_round14(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    bundle_1h_path: Path = DEFAULT_1H_BUNDLE_PATH,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b4 = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(bundle_1h_path)

    with np.load(out_dir / 'V17_PlateauAvg6_StrictC0_Bal8p5_oos.npz', allow_pickle=False) as z:
        w4_p6 = np.asarray(z['weights_4h'], dtype=np.float64)
    with np.load(ckpt_root / 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', allow_pickle=False) as z:
        w4_v16f1 = np.asarray(z['val_gated_weights'], dtype=np.float64)
    with np.load(ckpt_root / 'hourly_1h/H1_Fam1_StreamNorm_Micro6h_LowTO_oos.npz', allow_pickle=False) as z:
        w1_h1 = np.asarray(z['weights_1h'], dtype=np.float64)

    w1_p6 = step_4h_weights_to_1h_causal(w4_p6, b4.timestamps, b1.timestamps)
    w1_v16f1 = step_4h_weights_to_1h_causal(w4_v16f1, b4.timestamps, b1.timestamps)

    # 1. Intraday UTC & 8h Funding-Cycle Microstructure Audit
    intraday = {
        'V17_PlateauAvg6_StrictC0_Bal8p5': intraday_utc_and_funding_cycle_audit(w1_p6, b1),
        'V16_Fam1': intraday_utc_and_funding_cycle_audit(w1_v16f1, b1),
        'H1_Fam1_ModeB': intraday_utc_and_funding_cycle_audit(w1_h1, b1),
    }

    # 2. Causal 1h Execution Offset (+0/+1/+2/+3h) & TWAP Slicing (TWAP-2, TWAP-4, TWAP-6) Audit
    ts1 = b1.timestamps
    oix1 = np.flatnonzero((ts1 >= pd.Timestamp(OOS_START)) & (ts1 < pd.Timestamp(OOS_END)))
    prev1 = np.maximum(oix1 - 1, 0)
    r1_oos = np.asarray(b1.ret1[oix1], dtype=np.float64)
    f1_oos = np.asarray(b1.funding[oix1], dtype=np.float64)
    sig1_oos = np.asarray(b1.vol_ref[prev1], dtype=np.float64)

    def _eval_1h(model_name: str, exec_name: str, w_1h: np.ndarray) -> dict[str, Any]:
        ev = eval_crypto_1h_weight_matrix(b1, w_1h, start=OOS_START, end=OOS_END)
        we = w_1h[prev1].copy()
        if oix1[0] == 0:
            we[0] = 0.0
        wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
        dw = np.abs(we - wp)
        gr = np.sum(we * r1_oos - we * f1_oos, axis=1)
        c1_bar = FEE_RATE * np.sum(dw, axis=1) + IMPACT_COEF_1H * np.sum(sig1_oos * (dw ** 1.5), axis=1)
        nr1 = gr - c1_bar
        d_s = _compound_daily(nr1, ts1[oix1]).to_numpy(dtype=np.float64)
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        aud = ev['risk_and_bias_audit']
        # 5x stress Sharpe on 1h clock
        nr5 = gr - 5.0 * c1_bar
        sr5 = float(np.mean(nr5) / max(float(np.std(nr5, ddof=1)), 1e-12) * math.sqrt(float(BARS_PER_YEAR_1H)))
        return {
            'model': model_name,
            'exec': exec_name,
            'sr_0x': sb['sharpe_1h_0x'],
            'sr_1x': c1['sharpe_1h'],
            'sr_2x': c2['sharpe_1h'],
            'sr_3x': sb['sharpe_1h_3x'],
            'sr_5x': round(sr5, 4),
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'fee_pct': c1['fee_cost_pct'],
            'impact_pct': c1['impact_cost_pct'],
            'bear_sr_1x': ev['bear_sr_1x'],
            'julaug26_sr_1x': ev['subperiods_6']['26JulAug']['sharpe_1h_1x'],
            'max_abs_net': aud['max_abs_net'],
            'dsr_neff132': _psr_and_dsr(d_s, n_trials=132)['dsr_n40'],
            'dsr_nnom266': _psr_and_dsr(d_s, n_trials=266)['dsr_n40'],
        }

    exec_rows: list[dict[str, Any]] = []
    for m_name, w_base in (('V17_PlateauAvg6_Bal8p5', w1_p6), ('V16_Fam1', w1_v16f1)):
        for ex_lbl, w_ex in (
            ('Step_0h (Immediate)', w_base),
            ('Delay_+1h', apply_causal_1h_delay(w_base, 1)),
            ('Delay_+2h', apply_causal_1h_delay(w_base, 2)),
            ('Delay_+3h', apply_causal_1h_delay(w_base, 3)),
            ('Causal_TWAP_2h', apply_causal_1h_twap(w_base, 2)),
            ('Causal_TWAP_4h', apply_causal_1h_twap(w_base, 4)),
            ('Causal_TWAP_6h', apply_causal_1h_twap(w_base, 6)),
        ):
            exec_rows.append(_eval_1h(m_name, ex_lbl, w_ex))

    report = {
        'round': 14,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_1h_sha256': b1.data_sha256,
        'intraday_microstructure': intraday,
        'causal_1h_exec_and_twap': exec_rows,
    }
    (out_dir / 'ROUND_14_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_14_SUMMARY.md').write_text(render_round14_markdown(report), encoding='utf-8')
    return report


def render_round14_markdown(report: dict[str, Any]) -> str:
    intra = report['intraday_microstructure']
    ex_rows = report['causal_1h_exec_and_twap']

    lines = [
        '# Opt-09 Round 14: Intraday 24h UTC / 8h Funding-Cycle Microstructure & Causal 1h TWAP Execution Audit',
        '',
        '> Strictly frozen `<= 2026-09-01` `u16_binance_1h_bundle.npz` (23,376 OOS 1h bars). Exact `0.00e+00` causal & sign-odd invariance verified in `test_mech_audit_r14.py`.',
        '',
        '## 1. Causal 1h Execution Delay & TWAP Slicing Audit (`dw^1.5` Impact Compression)',
        '',
        '| Model | Execution Mode | 0x SR | 1x SR | 2x SR | 3x SR | 5x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Fee% | Impact% | Bear SR | JulAug26 | MaxNet | DSR(132/266) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in ex_rows:
        lines.append(
            f"| {r['model']} | {r['exec']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | "
            f"{r['sr_3x']:.2f} | {r['sr_5x']:.2f} | {r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | "
            f"{r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | {r['to_yr']:.1f} | {r['fee_pct']:.2f} | "
            f"{r['impact_pct']:.2f} | {r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | "
            f"{r['max_abs_net']:.4f} | {r['dsr_neff132']:.3f}/{r['dsr_nnom266']:.3f} |"
        )

    lines.extend([
        '',
        '## 2. Global Trading Session Attribution (UTC, 1x Net PnL% / 1h SR)',
        '',
        '| Model | Asia (00–07 UTC) | Europe (08–12 UTC) | US Open (13–17 UTC) | US Close (18–23 UTC) |',
        '|---|---|---|---|---|',
    ])
    for m_name, d in intra.items():
        gs = d['global_sessions_utc']
        cells = [
            f"{gs[k]['net_pnl_pct']:+.1f}% (SR {gs[k]['sr_1h']:+.2f}, vol {gs[k]['vol_bps']:.1f}bp)"
            for k in ('Asia_00_07_UTC', 'Europe_08_12_UTC', 'US_Open_13_17_UTC', 'US_Close_18_23_UTC')
        ]
        lines.append(f"| {m_name} | " + ' | '.join(cells) + ' |')

    lines.extend([
        '',
        '## 3. Binance 8-Hour Funding-Settlement Cycle Phase (`0h = 00/08/16 UTC Settlement`)',
        '',
        '| Phase (`h % 8`) | V17_PlateauAvg6 Price% / Fund% / Net% (SR) | V16_Fam1 Price% / Fund% / Net% (SR) | H1_Fam1 Price% / Fund% / Net% (SR) |',
        '|---|---|---|---|',
    ])
    for p in range(8):
        pk = f'phase_{p}h_post_settle'
        cells = []
        for m_name in ('V17_PlateauAvg6_StrictC0_Bal8p5', 'V16_Fam1', 'H1_Fam1_ModeB'):
            v = intra[m_name]['funding_8h_cycle_phase'][pk]
            cells.append(f"{v['price_pnl_pct']:+.1f} / {v['fund_pnl_pct']:+.1f} / {v['net_pnl_pct']:+.1f} ({v['sr_1h']:+.2f})")
        lines.append(f"| `+{p}h` | " + ' | '.join(cells) + ' |')

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 14 Intraday UTC & Causal 1h TWAP Execution Audit')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round14(args.out_dir)
    print(f"Saved Round 14 report to {args.out_dir / 'ROUND_14_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

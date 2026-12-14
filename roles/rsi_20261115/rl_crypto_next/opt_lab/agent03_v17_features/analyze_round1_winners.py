"""Round 1 Train-Sharpe Sign-Locking & Even-Gate Diagnostics.

Strictly locks economic sign (+1/-1) using ONLY pre-2024 TRAIN (2021-03-01..2023-12-31)
gross/net C0 portfolio Sharpe on BOTH u16 & u60 (avoiding right-skew Spearman IC sign inversion),
then evaluates untouched OOS (2024-01-01..2026-08-31) on u16 & u60 + even-gate regime separation.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import compute_round1_candidates
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_feature_full,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    signal_to_c0_weights,
)


def main() -> None:
    t0 = time.perf_counter()
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    odd16, even16 = compute_round1_candidates(b16)
    odd60, even60 = compute_round1_candidates(b60)

    # Phase 1: Lock signs strictly by TRAIN 0x Sharpe (linear economic expectation) on BOTH u16 & u60
    print('=== TRAIN-SHARPE (0x) STRICT SIGN LOCKING (2021-03..2023-12) ===')
    shortlist = []
    for k in odd16:
        w16_p = signal_to_c0_weights(b16, odd16[k], start=TRAIN_START, end=TRAIN_END)
        w60_p = signal_to_c0_weights(b60, odd60[k], start=TRAIN_START, end=TRAIN_END)
        m16_p = eval_window_sharpe_fast(b16, w16_p, start=TRAIN_START, end=TRAIN_END)
        m60_p = eval_window_sharpe_fast(b60, w60_p, start=TRAIN_START, end=TRAIN_END)
        # Note: because signal_to_c0_weights is strictly sign-odd, sr_0x(-w) == -sr_0x(+w)
        s16_0 = m16_p['sr_0x']
        s60_0 = m60_p['sr_0x']
        agree_0x = (s16_0 * s60_0) > 0.0
        sgn = 1.0 if (s16_0 + s60_0) >= 0.0 else -1.0
        # Compute exact 1x train Sharpe at locked sign
        w16_l = sgn * w16_p
        w60_l = sgn * w60_p
        m16_l = eval_window_sharpe_fast(b16, w16_l, start=TRAIN_START, end=TRAIN_END)
        m60_l = eval_window_sharpe_fast(b60, w60_l, start=TRAIN_START, end=TRAIN_END)
        pass_tr = agree_0x and (m16_l['sr_0x'] >= 0.35) and (m60_l['sr_0x'] >= 0.35) and (m16_l['sr_1x'] > 0.0) and (m60_l['sr_1x'] > 0.0)
        mark = 'KEEP_TR' if pass_tr else '       '
        print(
            f"  {mark} {k:25s} | sgn={int(sgn):+d} agree={str(agree_0x):5s} "
            f"| tr0x(16/60)={m16_l['sr_0x']:+.2f}/{m60_l['sr_0x']:+.2f} "
            f"| tr1x(16/60)={m16_l['sr_1x']:+.2f}/{m60_l['sr_1x']:+.2f}"
        )
        if pass_tr:
            shortlist.append((k, sgn, m16_l, m60_l))

    print(f'\n=== UNTOUCHED OOS EVALUATION OF {len(shortlist)} TRAIN-PASSED CANDIDATES ===')
    kept_oos = {}
    for k, sgn, m16_tr, m60_tr in shortlist:
        ev = eval_feature_full(b16, b60, sgn * odd16[k], sgn * odd60[k], v16_rets_1x, v15_odd16)
        ev['locked_sign'] = int(sgn)
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c1 = ev['v16_oos_return_corr'].get('V16_Fam1', 0.0)
        c2 = ev['v16_oos_return_corr'].get('V16_Fam2', 0.0)
        c3 = ev['v16_oos_return_corr'].get('V16_Fam3', 0.0)
        bd = ev['blend_with_v16_fam1']
        print(
            f"  {k:25s} ({int(sgn):+d}) | u16 0x/1x/2x={p16['sr_0x']:+.2f}/{p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f} "
            f"Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} MDD={p16['mdd_pct']:+.1f}% "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} "
            f"| corr(F1/F2/F3)={c1:+.2f}/{c2:+.2f}/{c3:+.2f} maxV15={ev['max_abs_corr_v15_odd']:.2f} "
            f"| dSR(85/15)={bd.get('delta_sr_1x', 0.0):+.3f} JA_mix={bd.get('mix85_15_julaug_sr', 0.0):+.2f}"
        )
        kept_oos[k] = ev

    # Phase 2: Evaluate Sign-Even Regime Gates on OOS V16_Fam1 returns & volatility!
    print('\n=== SIGN-EVEN REGIME GATES DIAGNOSTIC (OOS V16_Fam1 CONDITIONAL SHARPE & VOL) ===')
    ts = b16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    prev_ix = np.maximum(oix - 1, 0)
    r_f1 = v16_rets_1x['V16_Fam1']
    r_mkt_abs = np.mean(np.abs(b16.ret1[oix]), axis=1)
    even_diag = {}
    for ek, earr in even16.items():
        # Cross-sectional mean of even gate at bar t-1 predicting bar t V16_Fam1 return & market turbulence
        al_p = b16.alive[prev_ix].astype(np.float64)
        g = (earr[prev_ix].astype(np.float64) * al_p).sum(axis=1) / np.maximum(al_p.sum(axis=1), 1.0)
        q33, q67 = np.quantile(g, [1.0 / 3.0, 2.0 / 3.0])
        lo = g <= q33
        hi = g >= q67
        def _sr(a):
            s = float(np.std(a, ddof=1))
            return round(float(np.mean(a) / s * math.sqrt(float(BARS_PER_YEAR))), 3) if s > 1e-12 else 0.0
        sr_lo = _sr(r_f1[lo])
        sr_hi = _sr(r_f1[hi])
        # Also evaluate on V16_Fam2 (BasisOnly) to see regime rotation!
        r_f2 = v16_rets_1x['V16_Fam2']
        sr2_lo = _sr(r_f2[lo])
        sr2_hi = _sr(r_f2[hi])
        vol_lo = round(float(np.mean(r_mkt_abs[lo]) * 100.0), 3)
        vol_hi = round(float(np.mean(r_mkt_abs[hi]) * 100.0), 3)
        # Check correlation with V15 existing even channels (37 channels)
        even_diag[ek] = {
            'f1_sr_low_tercile': sr_lo, 'f1_sr_high_tercile': sr_hi, 'f1_sr_spread': round(sr_hi - sr_lo, 3),
            'f2_sr_low_tercile': sr2_lo, 'f2_sr_high_tercile': sr2_hi, 'f2_sr_spread': round(sr2_hi - sr2_lo, 3),
            'mkt_abs_ret_pct_lo': vol_lo, 'mkt_abs_ret_pct_hi': vol_hi,
        }
        print(
            f"  {ek:20s} | F1 SR(lo/hi)={sr_lo:+.2f}/{sr_hi:+.2f} (d={sr_hi-sr_lo:+.2f}) "
            f"| F2 SR(lo/hi)={sr2_lo:+.2f}/{sr2_hi:+.2f} (d={sr2_hi-sr2_lo:+.2f}) "
            f"| mkt|r|%(lo/hi)={vol_lo:.3f}/{vol_hi:.3f}"
        )

    out_dir = Path(__file__).resolve().parent
    (out_dir / 'round1_train_locked_eval.json').write_text(json.dumps({
        'train_passed_count': len(shortlist),
        'candidates': kept_oos,
        'even_gates': even_diag,
    }, indent=2))
    print(f'\nDone in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

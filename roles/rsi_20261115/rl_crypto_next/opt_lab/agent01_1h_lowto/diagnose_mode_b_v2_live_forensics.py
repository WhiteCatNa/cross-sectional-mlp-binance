"""Round 5 Read-Only Forensic Dissection of Landed NVIDIA L4 Mode B v2 Checkpoints (`hourly_1h_v2/`).

Strictly read-only diagnostics on landed `<= 2026-09-01` checkpoints & JSON.
NEVER tunes/selects hyperparameters on 2024-2026 OOS; diagnoses structural physics (gross/vol damping,
seed coherence, val-gate vs equal-weight bagging, per-fold/per-coin breadth, 26JulAug, and correlation vs Mode A / V16).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    DEFAULT_FEE_RATE_1H,
    DEFAULT_IMPACT_COEF_1H,
)

OPT_DIR = Path(__file__).resolve().parent
V2_JSON = NEXT_RUNS_DIR / 'rl_crypto_1h_mode_b_v2_results.json'
V2_CKPT_DIR = NEXT_CKPT_ROOT / 'hourly_1h_v2'


def _net_1h_series(bundle, w: np.ndarray, oix: np.ndarray, cost_mult: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(w[prev_ix], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    gr = np.sum(we * r - we * f, axis=1)
    c1 = DEFAULT_FEE_RATE_1H * np.sum(dw, axis=1) + DEFAULT_IMPACT_COEF_1H * np.sum(sig * (dw ** 1.5), axis=1)
    return gr - cost_mult * c1, gr, np.sum(dw, axis=1)


def _kurtosis(x: np.ndarray) -> float:
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-12:
        return 0.0
    return float(np.mean(((x - m) / s) ** 4) - 3.0)


def main() -> None:
    rep = json.loads(V2_JSON.read_text())
    bundle = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    hrs = ts[oix].hour.to_numpy(np.int64)
    years = float(len(oix)) / float(BARS_PER_YEAR_1H)

    out: dict = {'families': {}, 'ensembles': {}, 'mtf_correlations': {}}

    print('=== 1. MODE B v2 LIVE L4 FAMILIES: VAL-GATED vs EQUAL-WEIGHT + SEED COHERENCE + GROSS/LAG ===')
    fam_ret_map: dict[str, np.ndarray] = {}
    fam_eq_ret_map: dict[str, np.ndarray] = {}
    fam_vg_w_map: dict[str, np.ndarray] = {}
    fam_eq_w_map: dict[str, np.ndarray] = {}

    for fn, fe in rep['families'].items():
        m = fe['metrics']
        me = fe['metrics_equal_weight']
        c1, c1e = m['cost1'], me['cost1']
        sb, sbe = m['stress_and_breadth'], me['stress_and_breadth']
        ja = m.get('subwindows', {}).get('jul_aug_2026', {})
        jae = me.get('subwindows', {}).get('jul_aug_2026', {})

        ckpt = np.load(V2_CKPT_DIR / f'{fn}_oos.npz', allow_pickle=False)
        sw = np.asarray(ckpt['seed_weights'], dtype=np.float32)  # [S, T, N]
        w_vg = np.asarray(ckpt['val_gated_weights'], dtype=np.float32)
        w_eq = np.mean(sw, axis=0).astype(np.float32)
        fam_vg_w_map[fn] = w_vg
        fam_eq_w_map[fn] = w_eq

        # Cross-seed cosine similarity & weight-cancellation factor on OOS!
        sw_o = sw[:, oix, :]
        vecs = [sw_o[s].reshape(-1) / max(float(np.linalg.norm(sw_o[s])), 1e-12) for s in range(sw.shape[0])]
        S = sw.shape[0]
        cos_mat = [float(np.dot(vecs[i], vecs[j])) for i in range(S) for j in range(S) if i != j]
        seed_cos = float(np.mean(cos_mat))
        mean_seed_gross = float(np.mean(np.sum(np.abs(sw_o), axis=2)))
        ens_vg_gross = float(np.mean(np.sum(np.abs(w_vg[oix]), axis=1)))
        ens_eq_gross = float(np.mean(np.sum(np.abs(w_eq[oix]), axis=1)))
        mean_seed_to = float(np.mean([ps['ann_turnover_x'] for ps in fe['per_seed_summary']]))
        cancel_ratio = ens_eq_gross / max(mean_seed_gross, 1e-9)

        # Effective weight autocorrelation / holding half-life & hourly turnover concentration
        w_o = w_vg[oix]
        ac1 = float(np.sum(w_o[:-1] * w_o[1:]) / max(np.sum(w_o[:-1] ** 2), 1e-12))
        ac24 = float(np.sum(w_o[:-24] * w_o[24:]) / max(np.sum(w_o[:-24] ** 2), 1e-12))
        ac168 = float(np.sum(w_o[:-168] * w_o[168:]) / max(np.sum(w_o[:-168] ** 2), 1e-12))
        nr_vg, gr_vg, dw_vg = _net_1h_series(bundle, w_vg, oix, 1.0)
        nr_eq, _, _ = _net_1h_series(bundle, w_eq, oix, 1.0)
        fam_ret_map[fn] = nr_vg
        fam_eq_ret_map[fn] = nr_eq
        kurt_1h = _kurtosis(nr_vg)
        # 4h aggregated excess kurtosis (apples-to-apples with Opt-08/Opt-10 K4 gate!)
        n4 = (len(nr_vg) // 4) * 4
        nr_4h = np.prod(1.0 + nr_vg[:n4].reshape(-1, 4), axis=1) - 1.0
        kurt_4h = _kurtosis(nr_4h)

        # Delay degradation (+1h, +4h, +12h)
        def _sr_delay(k_lag: int) -> float:
            w_sh = np.zeros_like(w_vg)
            w_sh[k_lag:] = w_vg[:-k_lag]
            r_d, _, _ = _net_1h_series(bundle, w_sh, oix, 1.0)
            sd = float(np.std(r_d, ddof=1))
            return round(float(np.mean(r_d) / sd * math.sqrt(BARS_PER_YEAR_1H)), 3) if sd > 1e-12 else 0.0

        # Active rebalance bar fraction (bars where dw > 1e-4)
        active_bar_frac = float(np.mean(dw_vg > 1e-4))
        to_by_h8 = {int(h): round(float(dw_vg[hrs % 8 == h].sum() / max(dw_vg.sum(), 1e-12) * 100.0), 1) for h in range(8)}
        seed_srs = [round(float(ps['sharpe_1h_1x']), 3) for ps in fe['per_seed_summary']]
        seed_tos = [round(float(ps['ann_turnover_x']), 1) for ps in fe['per_seed_summary']]

        # Check gross PnL vs price vs funding attribution
        rec = {
            'val_gated': {
                'sr_0x': c1['sharpe_1h'] + (m['cost0']['sharpe_1h'] - c1['sharpe_1h']),
                'sr_1x': c1['sharpe_1h'],
                'sr_2x': m['cost2']['sharpe_1h'],
                'sr_3x': sb['sharpe_1h_3x'],
                'be_x': sb['break_even_x'],
                'ann_ret_pct': c1['ann_ret_pct'],
                'ann_vol_pct': c1['ann_vol_pct'],
                'mdd_pct': c1['mdd_pct'],
                'calmar': c1['calmar'],
                'to_x': c1['ann_turnover_x'],
                'price_pnl_pct': c1['price_pnl_pct'],
                'fund_pnl_pct': c1['funding_pnl_pct'],
                'fee_pct': c1['fee_cost_pct'],
                'impact_pct': c1['impact_cost_pct'],
                'ex_trx_1x': sb['ex_trx_1x_sr'],
                'trx_pnl_pct': sb['trx_net_pnl_pct'],
                'xrp_pnl_pct': sb['xrp_net_pnl_pct'],
                'top1': f"{sb['top1_coin']} ({sb['top1_net_pnl_pct']:+.2f}%, exTop1={sb['ex_top1_1x_sr']:+.3f})",
                'pos_coins': f"{sb['pos_coins']}/{sb['total_coins']}",
                'pos_folds': f"{sb['pos_folds']}/{sb['total_folds']}",
                'per_fold_1x': sb['per_fold_1x_sr'],
                'bear_1x': m['bear_sr_1x'],
                'ja26_1x': ja.get('sharpe_1h_1x'),
                'kurt_1h': round(kurt_1h, 2),
                'kurt_4h': round(kurt_4h, 2),
                'delay_1h': _sr_delay(1),
                'delay_4h': _sr_delay(4),
                'delay_12h': _sr_delay(12),
            },
            'equal_weight': {
                'sr_1x': c1e['sharpe_1h'],
                'sr_2x': me['cost2']['sharpe_1h'],
                'sr_3x': sbe['sharpe_1h_3x'],
                'be_x': sbe['break_even_x'],
                'ann_ret_pct': c1e['ann_ret_pct'],
                'ann_vol_pct': c1e['ann_vol_pct'],
                'mdd_pct': c1e['mdd_pct'],
                'to_x': c1e['ann_turnover_x'],
                'ex_trx_1x': sbe['ex_trx_1x_sr'],
                'pos_coins': f"{sbe['pos_coins']}/{sbe['total_coins']}",
                'pos_folds': f"{sbe['pos_folds']}/{sbe['total_folds']}",
                'per_fold_1x': sbe['per_fold_1x_sr'],
                'bear_1x': me['bear_sr_1x'],
                'ja26_1x': jae.get('sharpe_1h_1x'),
            },
            'seed_dynamics': {
                'seed_1x_srs': seed_srs,
                'seed_pos_cnt': sum(1 for x in seed_srs if x > 0),
                'seed_mean_1x': round(float(np.mean(seed_srs)), 3),
                'seed_to_xs': seed_tos,
                'mean_seed_to_x': round(mean_seed_to, 1),
                'seed_cos': round(seed_cos, 4),
                'mean_seed_gross': round(mean_seed_gross, 4),
                'ens_vg_gross': round(ens_vg_gross, 4),
                'ens_eq_gross': round(ens_eq_gross, 4),
                'gross_cancel_ratio': round(cancel_ratio, 3),
                'w_ac_1h': round(ac1, 4),
                'w_ac_24h': round(ac24, 4),
                'w_ac_168h': round(ac168, 4),
                'active_bar_frac': round(active_bar_frac, 4),
                'to_by_h8_pct': to_by_h8,
                'gate_mean': fe.get('gate_mean_price_carry_crowd'),
                'off_reb_brake_frac': fe.get('off_reb_brake_bar_frac_mean'),
                'micro_to_macro_rms': fe.get('micro_to_macro_rms_mean'),
            },
        }
        out['families'][fn] = rec
        vg, eq, sd_ = rec['val_gated'], rec['equal_weight'], rec['seed_dynamics']
        print(f'\n  {fn}:')
        print(
            f"    VG : 1x={vg['sr_1x']:+.3f} 2x={vg['sr_2x']:+.3f} 3x={vg['sr_3x']:+.3f} BE={vg['be_x']:.2f}x "
            f"| Ret={vg['ann_ret_pct']:+.2f}% Vol={vg['ann_vol_pct']:.2f}% MDD={vg['mdd_pct']:.2f}% Cal={vg['calmar']:.2f} TO={vg['to_x']:.1f}x"
        )
        print(
            f"    EQ : 1x={eq['sr_1x']:+.3f} 2x={eq['sr_2x']:+.3f} 3x={eq['sr_3x']:+.3f} BE={eq['be_x']:.2f}x "
            f"| Ret={eq['ann_ret_pct']:+.2f}% Vol={eq['ann_vol_pct']:.2f}% MDD={eq['mdd_pct']:.2f}% TO={eq['to_x']:.1f}x (VG-EQ={vg['sr_1x']-eq['sr_1x']:+.3f})"
        )
        print(
            f"    BRD: exTRX={vg['ex_trx_1x']:+.3f} XRP={vg['xrp_pnl_pct']:+.2f}% Top1={vg['top1']} "
            f"| Coins={vg['pos_coins']} Folds={vg['pos_folds']} | Bear={vg['bear_1x']:+.3f} JA26={vg['ja26_1x']} | K4={vg['kurt_4h']}"
        )
        print(
            f"    DYN: seed_cos={sd_['seed_cos']:+.3f} ({sd_['seed_pos_cnt']}/6 pos, mean={sd_['seed_mean_1x']:+.3f}, seeds={sd_['seed_1x_srs']}) "
            f"| gross(seed={sd_['mean_seed_gross']:.2f} -> ens={sd_['ens_eq_gross']:.2f}, keep={sd_['gross_cancel_ratio']:.2f}) "
            f"| w_ac(24h={sd_['w_ac_24h']:.3f}, 168h={sd_['w_ac_168h']:.3f}) | +1h/+4h/+12h={vg['delay_1h']}/{vg['delay_4h']}/{vg['delay_12h']}"
        )
        print(f"    FLD: per_fold_VG={vg['per_fold_1x']} | price={vg['price_pnl_pct']:+.2f}% fund={vg['fund_pnl_pct']:+.2f}% fee={vg['fee_pct']:.2f}%")
        print(f"    TO%h8: {sd_['to_by_h8_pct']} | gate={sd_['gate_mean']} | offReb={sd_['off_reb_brake_frac']} | mic/mac={sd_['micro_to_macro_rms']}")

    print('\n=== 2. MODE B v2 ENSEMBLES & MTF 4h+1h CORRELATION ===')
    ens_ret_map: dict[str, np.ndarray] = {}
    for en, ew in rep['ensembles'].items():
        m = ew['metrics']
        c1, sb = m['cost1'], m['stress_and_breadth']
        ja = m.get('subwindows', {}).get('jul_aug_2026', {})
        w_e = np.asarray(np.load(V2_CKPT_DIR / f'{en}_oos.npz', allow_pickle=False)['weights_1h'], dtype=np.float32)
        nr_e, _, _ = _net_1h_series(bundle, w_e, oix, 1.0)
        ens_ret_map[en] = nr_e
        n4 = (len(nr_e) // 4) * 4
        k4 = _kurtosis(np.prod(1.0 + nr_e[:n4].reshape(-1, 4), axis=1) - 1.0)
        e_rec = {
            'sr_0x': m['cost0']['sharpe_1h'],
            'sr_1x': c1['sharpe_1h'],
            'sr_2x': m['cost2']['sharpe_1h'],
            'sr_3x': sb['sharpe_1h_3x'],
            'be_x': sb['break_even_x'],
            'ann_ret_pct': c1['ann_ret_pct'],
            'ann_vol_pct': c1['ann_vol_pct'],
            'mdd_pct': c1['mdd_pct'],
            'calmar': c1['calmar'],
            'to_x': c1['ann_turnover_x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'xrp_pnl_pct': sb['xrp_net_pnl_pct'],
            'pos_coins': f"{sb['pos_coins']}/{sb['total_coins']}",
            'pos_folds': f"{sb['pos_folds']}/{sb['total_folds']}",
            'per_fold_1x': sb['per_fold_1x_sr'],
            'bear_1x': m['bear_sr_1x'],
            'ja26_1x': ja.get('sharpe_1h_1x'),
            'kurt_4h': round(k4, 2),
            'gross_mean': round(float(np.mean(np.sum(np.abs(w_e[oix]), axis=1))), 4),
        }
        out['ensembles'][en] = e_rec
        print(
            f"  {en:40s} | 1x={e_rec['sr_1x']:+.3f} 2x={e_rec['sr_2x']:+.3f} 3x={e_rec['sr_3x']:+.3f} BE={e_rec['be_x']:.2f}x "
            f"| Ret={e_rec['ann_ret_pct']:+.2f}% Vol={e_rec['ann_vol_pct']:.2f}% MDD={e_rec['mdd_pct']:.2f}% Cal={e_rec['calmar']:.2f} TO={e_rec['to_x']:.1f}x "
            f"| exTRX={e_rec['ex_trx_1x']:+.3f} XRP={e_rec['xrp_pnl_pct']:+.2f}% Bear={e_rec['bear_1x']:+.3f} JA26={e_rec['ja26_1x']} K4={e_rec['kurt_4h']} G={e_rec['gross_mean']:.2f}"
        )

    # Also check ModeB_V2_Eq4_EqualWeight (using equal-weight seed averages instead of val-gated!)
    w_eq4_eqseed = np.mean(list(fam_eq_w_map.values()), axis=0).astype(np.float32)
    nr_eq4_es, _, dw_eq4_es = _net_1h_series(bundle, w_eq4_eqseed, oix, 1.0)
    sr1_eq4_es = float(np.mean(nr_eq4_es) / max(np.std(nr_eq4_es, ddof=1), 1e-12) * math.sqrt(BARS_PER_YEAR_1H))
    nr_eq4_2x, _, _ = _net_1h_series(bundle, w_eq4_eqseed, oix, 2.0)
    sr2_eq4_es = float(np.mean(nr_eq4_2x) / max(np.std(nr_eq4_2x, ddof=1), 1e-12) * math.sqrt(BARS_PER_YEAR_1H))
    to_eq4_es = float(dw_eq4_es.sum() / years)
    print(f"  [DIAG] ModeB_V2_Eq4_EqualWeightSeeds     | 1x={sr1_eq4_es:+.3f} 2x={sr2_eq4_es:+.3f} | TO={to_eq4_es:.1f}x")
    out['diag_eq4_equal_weight_seeds'] = {'sr_1x': round(sr1_eq4_es, 3), 'sr_2x': round(sr2_eq4_es, 3), 'to_x': round(to_eq4_es, 1)}

    # Correlation between Mode A 4h Baseline and each Mode B v2 family + Mode B v2 ensemble!
    if 'ModeA_4h_Baseline_1hEval' in ens_ret_map:
        r_ma = ens_ret_map['ModeA_4h_Baseline_1hEval']
        print('\n=== 3. CORRELATION OF MODE B v2 vs 4h MODE A BASELINE (1h & 4h COMPOUNDED) ===')
        n4 = (len(r_ma) // 4) * 4
        r_ma_4h = np.prod(1.0 + r_ma[:n4].reshape(-1, 4), axis=1) - 1.0
        for name, rv in list(fam_ret_map.items()) + [
            ('ModeB_V2_1h_WtEns_24S_ValGated_Raw', ens_ret_map.get('ModeB_V2_1h_WtEns_24S_ValGated_Raw')),
            ('ModeB_V2_1h_WtEns_24S_CausalInvCorrDD', ens_ret_map.get('ModeB_V2_1h_WtEns_24S_CausalInvCorrDD')),
        ]:
            if rv is None:
                continue
            c1h = float(np.corrcoef(r_ma, rv)[0, 1])
            rv_4h = np.prod(1.0 + rv[:n4].reshape(-1, 4), axis=1) - 1.0
            c4h = float(np.corrcoef(r_ma_4h, rv_4h)[0, 1])
            out['mtf_correlations'][name] = {'corr_1h_vs_ModeA': round(c1h, 4), 'corr_4h_vs_ModeA': round(c4h, 4)}
            print(f'  {name:42s} vs ModeA_4h: corr_1h={c1h:+.4f} | corr_4h={c4h:+.4f}')

    # Also check correlation vs Opt-07 / Opt-08 1h Triple-Agent champion if present!
    t1h_dir = OPT_DIR.parent / 'agent08_execution_stress' / 'candidates_r4_triple_1h'
    if t1h_dir.is_dir():
        for p in sorted(t1h_dir.glob('*UltraLowKurt*.npz'))[:1]:
            z = np.load(p, allow_pickle=False)
            k_w = 'weights_1h' if 'weights_1h' in z else list(z.keys())[0]
            w_t = np.asarray(z[k_w], dtype=np.float32)
            if w_t.shape == bundle.ret1.shape:
                r_t, _, _ = _net_1h_series(bundle, w_t, oix, 1.0)
                r_mb = ens_ret_map['ModeB_V2_1h_WtEns_24S_CausalInvCorrDD']
                c_t = float(np.corrcoef(r_t, r_mb)[0, 1])
                print(f'  ModeB_V2_CausalInvCorrDD vs {p.stem}: corr_1h={c_t:+.4f}')
                out['mtf_correlations'][f'vs_{p.stem}'] = {'corr_1h': round(c_t, 4)}

    (OPT_DIR / 'round5_live_v2_forensics.json').write_text(json.dumps(out, indent=2) + '\n')
    print('\nSaved round5_live_v2_forensics.json')


if __name__ == '__main__':
    main()

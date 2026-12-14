"""Round 3B: Strictly Causal Prior-Fold Seed-Gating Benchmark on REAL Frozen GPU Multi-Seed Checkpoints (<= 2026-09-01).

Compares 3 seed-gating methods strictly out-of-sample across Folds 1..5 (`2024-07-01 .. 2026-09-01`, 2.17 yr)
on ALL 11 frozen GPU multi-seed families (4 V15 x 12S, 4 V16 x 12S, 3 Mode B 1h x 6S):
  1. `EqualWeight`       : uniform 1/S seed average
  2. `R6_J_EB_CondRG`    : existing V14/V15/V16/ModeB `eval_val_r6_metrics_batch` + `compute_eb_condrg_fold_weights`
  3. `V17_J_EB_CondRG`   : V17 `eval_val_v17_metrics_batch` (MRAR + multi-cost 1x/2x/3x + unclamped left-tail CVaR/Ulcer)
                           + time-scale-exact `compute_eb_condrg_v17_fold_weights` (fixes 4x BARS_PER_YEAR bug on 1h!)

Zero lookahead: for each fold `fi in {1..5}`, seed weights are computed STRICTLY from prior fold purged window
`[splits[fi-1].test_start, splits[fi-1].test_end - purge)` (42 bars = 7d on 4h; 168 bars = 7d on 1h).
Reports full honest scorecard: 0x/1x/2x/3x SR, BE, Ann Ret, Ann Vol, rawMDD, vmMDD, Calmar, Ulcer, TO, Skew, ExKurt,
L4, ex-TRX SR, XRP PnL share, Bear SR, JulAug26 SR, and negative-Sharpe bug inversion counts!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
CHECKPOINT_DIR = BUNDLE_CACHE_DIR.parent
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    compute_crypto_fold_splits,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    compute_eb_condrg_fold_weights,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_val_gating import (
    compute_eb_condrg_v17_fold_weights,
    eval_val_v17_metrics_batch,
)


def _eval_r6_generic(
    w_val_batch: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    v6: np.ndarray,
    val_start: int,
    val_end: int,
    *,
    bars_per_year: float,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    funding_reward_mult: float = 0.85,
    w_cost_extra: float = 1.00,
    target_vol_ann: float = 0.14,
) -> dict[str, np.ndarray]:
    """Exact replica of `eval_val_r6_metrics_batch` parameterized for both 4h and 1h."""
    S, L, N = w_val_batch.shape
    idx = np.arange(int(val_start), int(val_end) - 1)
    t_ret = idx + 1
    we = np.asarray(w_val_batch, dtype=np.float64)
    wp = np.concatenate([np.zeros((S, 1, N), dtype=np.float64), we[:, :-1, :]], axis=1)
    dw = np.abs(we - wp)
    r = np.asarray(ret1[t_ret], dtype=np.float64)[None, :, :]
    f = np.asarray(funding[t_ret], dtype=np.float64)[None, :, :]
    vr = np.asarray(vol_ref[idx], dtype=np.float64)[None, :, :]
    v6_s = np.asarray(v6[idx], dtype=np.float64)[None, :, :]

    price_pnl = np.sum(we * r, axis=2)
    raw_fund_coin = -we * f
    fund_pnl_raw = np.sum(raw_fund_coin, axis=2)
    cost_1x = float(fee_rate) * np.sum(dw, axis=2) + float(impact_coef) * np.sum(vr * (dw ** 1.5), axis=2)
    nr1 = price_pnl + fund_pnl_raw - cost_1x
    nr2 = price_pnl + fund_pnl_raw - 2.0 * cost_1x

    def _sr(x: np.ndarray) -> np.ndarray:
        sd = np.std(x, axis=1, ddof=1)
        return np.where(sd > 1e-12, np.mean(x, axis=1) / sd * math.sqrt(float(bars_per_year)), 0.0)

    sr1, sr2 = _sr(nr1), _sr(nr2)
    years = float(L) / float(bars_per_year)
    eq2 = np.cumprod(np.maximum(1.0 + nr2, 1e-6), axis=1)
    pk2 = np.maximum.accumulate(np.maximum(eq2, 1.0), axis=1)
    mdd2 = np.max(np.maximum(0.0, 1.0 - eq2 / np.maximum(pk2, 1e-6)), axis=1)
    calmar2 = ((eq2[:, -1] ** (1.0 / max(years, 1e-4))) - 1.0) / np.maximum(mdd2, 0.02)

    bar_vt = float(target_vol_ann) / math.sqrt(float(bars_per_year))
    v_ratio = v6_s / np.maximum(vr, 1e-4)
    sq_disc = 1.0 / (1.0 + 2.0 * np.maximum(v_ratio - 1.25, 0.0) ** 2)
    fund_eff = np.sum(
        float(funding_reward_mult) * np.maximum(raw_fund_coin, 0.0) * sq_disc - np.maximum(-raw_fund_coin, 0.0),
        axis=2,
    )
    nr_r6 = price_pnl + fund_eff - cost_1x
    r_bud = np.clip(nr_r6 / bar_vt, -6.0, 6.0)
    eq_r6 = np.cumprod(np.maximum(1.0 + nr_r6, 0.05), axis=1)
    pk_r6 = np.maximum.accumulate(np.maximum(eq_r6, 1.0), axis=1)
    dd_r6 = np.maximum(0.0, 1.0 - eq_r6 / np.maximum(pk_r6, 1e-4))
    prev_dd = np.concatenate([np.zeros((S, 1)), dd_r6[:, :-1]], axis=1)
    dd_inc = np.maximum(0.0, dd_r6 - prev_dd)
    r6_step = (
        r_bud
        - 0.008 * (r_bud ** 2)
        - 0.015 * (np.maximum(-r_bud - 0.25, 0.0) ** 2)
        - 0.060 * (dd_inc / bar_vt) * (dd_r6 / 0.04)
        - float(w_cost_extra) * (cost_1x / bar_vt)
    )
    r6_sr = _sr(r6_step)
    j_score = 0.55 * np.clip(r6_sr, -3.5, 3.5) + 0.35 * np.clip(sr2, -3.5, 3.5) + 0.10 * np.clip(calmar2, -2.5, 3.5)
    return {'sr1': sr1, 'sr2': sr2, 'mdd2': mdd2, 'calmar2': calmar2, 'r6_sr': r6_sr, 'J': j_score, 'nr2': nr2}


def _score_oos_full(
    w_oos: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    symbols: list[str],
    idx_eval: np.ndarray,
    julaug_mask: np.ndarray,
    *,
    bars_per_year: float,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    vol_match_target: float | None = None,
) -> dict[str, float]:
    """Full honest OOS scorecard over `idx_eval` (strictly Folds 1..5, <= 2026-09-01)."""
    t_ret = np.minimum(idx_eval + 1, ret1.shape[0] - 1)
    we = w_oos[idx_eval].astype(np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r = ret1[t_ret].astype(np.float64)
    f = funding[t_ret].astype(np.float64)
    vr = vol_ref[idx_eval].astype(np.float64)

    coin_gross = we * r - we * f
    coin_cost = float(fee_rate) * dw + float(impact_coef) * vr * (dw ** 1.5)
    coin_net1 = coin_gross - coin_cost

    gross = coin_gross.sum(axis=1)
    cost = coin_cost.sum(axis=1)
    nr0 = gross
    nr1 = gross - cost
    nr2 = gross - 2.0 * cost
    nr3 = gross - 3.0 * cost

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1))
        return float(np.mean(x) / sd * math.sqrt(float(bars_per_year))) if sd > 1e-12 else 0.0

    sr0, sr1, sr2, sr3 = _sr(nr0), _sr(nr1), _sr(nr2), _sr(nr3)
    be = float(np.mean(gross) / max(float(np.mean(cost)), 1e-12))
    years = len(nr1) / float(bars_per_year)
    eq1 = np.cumprod(np.maximum(1.0 + nr1, 1e-6))
    pk1 = np.maximum.accumulate(np.maximum(eq1, 1.0))
    dd1 = np.maximum(0.0, 1.0 - eq1 / np.maximum(pk1, 1e-6))
    ann_ret = float(eq1[-1] ** (1.0 / max(years, 1e-4)) - 1.0)
    ann_vol = float(np.std(nr1, ddof=1) * math.sqrt(float(bars_per_year)))
    raw_mdd = -float(np.max(dd1))
    raw_ulcer = float(np.sqrt(np.mean(dd1 * dd1)))
    calmar = ann_ret / max(-raw_mdd, 0.01)
    ann_to = float(np.mean(np.sum(dw, axis=1)) * float(bars_per_year))

    # Vol-matched MDD/Ulcer vs EqualWeight baseline
    if vol_match_target is not None and ann_vol > 1e-6:
        sc = float(vol_match_target) / ann_vol
        eq_vm = np.cumprod(np.maximum(1.0 + nr1 * sc, 1e-6))
        pk_vm = np.maximum.accumulate(np.maximum(eq_vm, 1.0))
        dd_vm = np.maximum(0.0, 1.0 - eq_vm / np.maximum(pk_vm, 1e-6))
        vm_mdd = -float(np.max(dd_vm))
        vm_ulcer = float(np.sqrt(np.mean(dd_vm * dd_vm)))
        vm_calmar = float((eq_vm[-1] ** (1.0 / max(years, 1e-4)) - 1.0) / max(-vm_mdd, 0.01))
    else:
        vm_mdd, vm_ulcer, vm_calmar = raw_mdd, raw_ulcer, calmar

    z = (nr1 - np.mean(nr1)) / max(float(np.std(nr1, ddof=1)), 1e-12)
    skew = float(np.mean(z ** 3))
    ex_kurt = float(np.mean(z ** 4) - 3.0)
    l4 = float(np.mean(np.where(z < 0.0, z ** 4, 0.0)))

    # Concentration & regime slices: ex-TRX, XRP PnL share, Bear SR (BTC 30d trailing ret < 0), JulAug26
    sym_idx = {s: i for i, s in enumerate(symbols)}
    trx_i = sym_idx.get('TRXUSDT', -1)
    xrp_i = sym_idx.get('XRPUSDT', -1)
    btc_i = sym_idx.get('BTCUSDT', 0)

    if trx_i >= 0:
        nr1_extrx = nr1 - coin_net1[:, trx_i]
        sr1_extrx = _sr(nr1_extrx)
    else:
        sr1_extrx = sr1

    tot_net = float(np.sum(nr1))
    xrp_share = float(np.sum(coin_net1[:, xrp_i]) / tot_net * 100.0) if (xrp_i >= 0 and abs(tot_net) > 1e-8) else 0.0

    # BTC 30d trailing cumulative return (180 4h bars or 720 1h bars)
    win_30d = int(round(30.0 * float(bars_per_year) / 365.0))
    btc_r = ret1[:, btc_i].astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(np.log1p(np.clip(btc_r, -0.95, 5.0)))])
    btc_30d = cs[idx_eval] - cs[np.maximum(idx_eval - win_30d, 0)]
    bear_mask = btc_30d < 0.0
    bear_sr1 = _sr(nr1[bear_mask]) if int(bear_mask.sum()) > 20 else 0.0
    julaug_sr1 = _sr(nr1[julaug_mask]) if int(julaug_mask.sum()) > 20 else 0.0

    return {
        'sr_0x': round(sr0, 3),
        'sr_1x': round(sr1, 3),
        'sr_2x': round(sr2, 3),
        'sr_3x': round(sr3, 3),
        'be_cost_mult': round(be, 2),
        'ann_ret_pct': round(ann_ret * 100.0, 2),
        'ann_vol_pct': round(ann_vol * 100.0, 2),
        'raw_mdd_pct': round(raw_mdd * 100.0, 2),
        'vm_mdd_pct': round(vm_mdd * 100.0, 2),
        'calmar_1x': round(calmar, 2),
        'vm_calmar_1x': round(vm_calmar, 2),
        'raw_ulcer_pct': round(raw_ulcer * 100.0, 3),
        'vm_ulcer_pct': round(vm_ulcer * 100.0, 3),
        'ann_to_x': round(ann_to, 1),
        'skew_1x': round(skew, 3),
        'excess_kurt_1x': round(ex_kurt, 2),
        'left_tail_m4': round(l4, 2),
        'ex_trx_sr1': round(sr1_extrx, 3),
        'xrp_pnl_share_pct': round(xrp_share, 1),
        'bear_sr1': round(bear_sr1, 3),
        'julaug26_sr1': round(julaug_sr1, 3),
    }


def eval_family_group(
    group_name: str,
    specs: list[tuple[str, Path, int]],
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    v6: np.ndarray,
    symbols: list[str],
    splits,
    *,
    bars_per_year: float,
    purge_bars: int,
    impact_coef: float,
    w_cost_extra_r6: float,
) -> dict:
    """Evaluate EqualWeight vs R6_J vs V17_J strictly causally on Folds 1..5 (`2024-07-01..2026-09-01`)."""
    t_eval_start = int(splits[1].test_start)
    t_eval_end = int(splits[-1].test_end) - 1
    idx_eval = np.arange(t_eval_start, t_eval_end)
    julaug_mask = idx_eval >= int(splits[-1].test_start)

    T, N = ret1.shape
    agg_w = {m: np.zeros((T, N), dtype=np.float64) for m in ('EqualWeight', 'R6_J_EB_CondRG', 'V17_J_EB_CondRG')}
    per_fam = {}
    neg_sr_bug_folds = 0
    total_folds = 0
    neff_r6, neff_v17 = [], []

    for fam_name, npz_path, reb in specs:
        z = np.load(npz_path, allow_pickle=True)
        sw = np.asarray(z['seed_weights'], dtype=np.float64)  # [S, T, N]
        S = sw.shape[0]
        w_m = {m: np.zeros((T, N), dtype=np.float64) for m in agg_w}

        for fi in range(1, len(splits)):
            sp_prev = splits[fi - 1]
            sp_cur = splits[fi]
            # Strictly causal prior-fold purged validation window: ZERO overlap with sp_cur!
            v_start = int(sp_prev.test_start)
            v_end = int(sp_prev.test_end) - int(purge_bars)
            w_val = sw[:, v_start : v_end - 1, :]  # [S, L, N]

            # 1. Equal weight
            p_eq = np.full(S, 1.0 / S, dtype=np.float64)

            # 2. Existing R6_J + compute_eb_condrg_fold_weights (NOTE: faithfully reproduces hardcoded BARS_PER_YEAR!)
            m_r6 = _eval_r6_generic(
                w_val, ret1, funding, vol_ref, v6, v_start, v_end,
                bars_per_year=bars_per_year, impact_coef=impact_coef, w_cost_extra=w_cost_extra_r6,
            )
            p_r6, d_r6 = compute_eb_condrg_fold_weights(w_val, m_r6, rebalance_bars=reb)

            # 3. V17_J + time-scale-exact compute_eb_condrg_v17_fold_weights
            m_v17 = eval_val_v17_metrics_batch(
                w_val, ret1, funding, vol_ref, v6, v_start, v_end,
                bars_per_year=bars_per_year, impact_coef=impact_coef,
            )
            p_v17, d_v17 = compute_eb_condrg_v17_fold_weights(
                w_val, m_v17, bars_per_year=bars_per_year, rebalance_bars=reb
            )

            neff_r6.append(d_r6['n_eff'])
            neff_v17.append(d_v17['n_eff'])
            total_folds += 1
            if int(np.sum(m_r6['sr2'] < 0.0)) >= 2:
                neg_sr_bug_folds += 1

            sl = slice(int(sp_cur.test_start), int(sp_cur.test_end))
            w_m['EqualWeight'][sl] = np.tensordot(p_eq, sw[:, sl, :], axes=(0, 0))
            w_m['R6_J_EB_CondRG'][sl] = np.tensordot(p_r6, sw[:, sl, :], axes=(0, 0))
            w_m['V17_J_EB_CondRG'][sl] = np.tensordot(p_v17, sw[:, sl, :], axes=(0, 0))

        eq_sc = _score_oos_full(
            w_m['EqualWeight'], ret1, funding, vol_ref, symbols, idx_eval, julaug_mask,
            bars_per_year=bars_per_year, impact_coef=impact_coef,
        )
        v_tgt = eq_sc['ann_vol_pct'] / 100.0
        per_fam[fam_name] = {
            'EqualWeight': eq_sc,
            'R6_J_EB_CondRG': _score_oos_full(
                w_m['R6_J_EB_CondRG'], ret1, funding, vol_ref, symbols, idx_eval, julaug_mask,
                bars_per_year=bars_per_year, impact_coef=impact_coef, vol_match_target=v_tgt,
            ),
            'V17_J_EB_CondRG': _score_oos_full(
                w_m['V17_J_EB_CondRG'], ret1, funding, vol_ref, symbols, idx_eval, julaug_mask,
                bars_per_year=bars_per_year, impact_coef=impact_coef, vol_match_target=v_tgt,
            ),
        }
        for m in agg_w:
            agg_w[m] += w_m[m] / float(len(specs))

    eq_agg = _score_oos_full(
        agg_w['EqualWeight'], ret1, funding, vol_ref, symbols, idx_eval, julaug_mask,
        bars_per_year=bars_per_year, impact_coef=impact_coef,
    )
    v_agg = eq_agg['ann_vol_pct'] / 100.0
    agg_res = {
        'EqualWeight': eq_agg,
        'R6_J_EB_CondRG': _score_oos_full(
            agg_w['R6_J_EB_CondRG'], ret1, funding, vol_ref, symbols, idx_eval, julaug_mask,
            bars_per_year=bars_per_year, impact_coef=impact_coef, vol_match_target=v_agg,
        ),
        'V17_J_EB_CondRG': _score_oos_full(
            agg_w['V17_J_EB_CondRG'], ret1, funding, vol_ref, symbols, idx_eval, julaug_mask,
            bars_per_year=bars_per_year, impact_coef=impact_coef, vol_match_target=v_agg,
        ),
    }
    return {
        'group': group_name,
        'neg_sr2_bug_exposed_folds': f'{neg_sr_bug_folds}/{total_folds}',
        'mean_neff_r6': round(float(np.mean(neff_r6)), 2),
        'mean_neff_v17': round(float(np.mean(neff_v17)), 2),
        'aggregate': agg_res,
        'families': per_fam,
    }


def main() -> None:
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)

    v15_specs = [
        ('V15_Fam1', CHECKPOINT_DIR / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz', 6),
        ('V15_Fam2', CHECKPOINT_DIR / 'v15' / 'V15_Fam2_u16Native_UltraSlow72h_Trend_H54_oos.npz', 18),
        ('V15_Fam3', CHECKPOINT_DIR / 'v15' / 'V15_Fam3_u16Native_BasisOnly_Slow36h_oos.npz', 9),
        ('V15_Fam4', CHECKPOINT_DIR / 'v15' / 'V15_Fam4_u16Native_TopCrowd_UltraSlow72h_oos.npz', 18),
    ]
    v16_specs = [
        ('V16_Fam1', CHECKPOINT_DIR / 'v16' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 6),
        ('V16_Fam2', CHECKPOINT_DIR / 'v16' / 'V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz', 6),
        ('V16_Fam3', CHECKPOINT_DIR / 'v16' / 'V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_oos.npz', 9),
        ('V16_Fam4', CHECKPOINT_DIR / 'v16' / 'V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h_oos.npz', 6),
    ]
    h1_specs = [
        ('H1_Fam1', CHECKPOINT_DIR / 'hourly_1h' / 'H1_Fam1_StreamNorm_Micro6h_LowTO_oos.npz', 6),
        ('H1_Fam2', CHECKPOINT_DIR / 'hourly_1h' / 'H1_Fam2_BasisPrem_FundingWin_4h_oos.npz', 4),
        ('H1_Fam3', CHECKPOINT_DIR / 'hourly_1h' / 'H1_Fam3_PurePriceTaker_Slow12h_oos.npz', 12),
    ]

    res = {
        'V15_4h_48S': eval_family_group(
            'V15_4h_48S', v15_specs, b16.ret1, b16.funding, b16.vol_ref, b16.v6, list(b16.symbols), splits4,
            bars_per_year=float(BARS_PER_YEAR), purge_bars=42, impact_coef=0.025, w_cost_extra_r6=1.00,
        ),
        'V16_4h_48S': eval_family_group(
            'V16_4h_48S', v16_specs, b16.ret1, b16.funding, b16.vol_ref, b16.v6, list(b16.symbols), splits4,
            bars_per_year=float(BARS_PER_YEAR), purge_bars=42, impact_coef=0.025, w_cost_extra_r6=1.00,
        ),
        'ModeB_1h_18S': eval_family_group(
            'ModeB_1h_18S', h1_specs, b1h.ret1, b1h.funding, b1h.vol_ref, b1h.v6, list(b1h.symbols), splits1,
            bars_per_year=float(BARS_PER_YEAR_1H), purge_bars=168, impact_coef=0.050, w_cost_extra_r6=1.20,
        ),
    }

    out_path = Path(__file__).resolve().parent / 'benchmark_r3_val_gating.json'
    out_path.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('=== Round 3B: Strictly Causal Prior-Fold Seed-Gating on REAL Frozen GPU Checkpoints (Folds 1..5, <=2026-09-01) ===')
    for gname, gd in res.items():
        print(f"\n[{gname}] neg-SR2 bug folds={gd['neg_sr2_bug_exposed_folds']} | mean N_eff: R6={gd['mean_neff_r6']} vs V17={gd['mean_neff_v17']}")
        for mname, sc in gd['aggregate'].items():
            print(
                f"  AGG {mname:16s}: 1x={sc['sr_1x']:+.3f} 2x={sc['sr_2x']:+.3f} 3x={sc['sr_3x']:+.3f} BE={sc['be_cost_mult']:4.1f}x"
                f" Ret={sc['ann_ret_pct']:+5.1f}% rawMDD={sc['raw_mdd_pct']:+5.2f}% vmMDD={sc['vm_mdd_pct']:+5.2f}% vmCalm={sc['vm_calmar_1x']:4.2f}"
                f" TO={sc['ann_to_x']:5.1f}x ExK={sc['excess_kurt_1x']:5.1f} L4={sc['left_tail_m4']:4.1f}"
                f" exTRX={sc['ex_trx_sr1']:+.2f} XRP={sc['xrp_pnl_share_pct']:+4.1f}% Bear={sc['bear_sr1']:+.2f} JA26={sc['julaug26_sr1']:+.2f}"
            )
        for fname, fd in gd['families'].items():
            r6, v17 = fd['R6_J_EB_CondRG'], fd['V17_J_EB_CondRG']
            print(
                f"    {fname:10s} R6->V17: 1x {r6['sr_1x']:+.2f}->{v17['sr_1x']:+.2f} | 2x {r6['sr_2x']:+.2f}->{v17['sr_2x']:+.2f}"
                f" | BE {r6['be_cost_mult']:.1f}->{v17['be_cost_mult']:.1f}x | vmMDD {r6['vm_mdd_pct']:+.2f}%->{v17['vm_mdd_pct']:+.2f}%"
                f" | TO {r6['ann_to_x']:.1f}->{v17['ann_to_x']:.1f}x | ExK {r6['excess_kurt_1x']:.1f}->{v17['excess_kurt_1x']:.1f}"
            )
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()

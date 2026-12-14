"""Causal Low-Turnover Post-Processing Benchmark on Landed Mode B (`H1_*`) OOS Weights.

Tests strictly causal, 0.00e+00 sign-odd, hard-C0-compliant turnover throttling operators:
  1. Cadence downsampling (12h / 24h / funding-window hour%8==6).
  2. Slow causal EMA smoothing.
  3. Hard No-Trade Deadzone vs L1 Proximal Soft-Thresholding (Garleanu-Pedersen / Davis-Norman).
  4. Active-set zero-centered L1 Proximal (prevents deadzone leakage across frozen coins!).
  5. Combined Cadence + Slow EMA + L1 Proximal applied to ValGated, EqWeight, and Per-Seed->Blend.
  6. Strict 168-bar future-poison causality check + sign-odd equivariance check + hard C0 audit.

Strictly uses frozen `<= 2026-09-01` 1h bundle & landed checkpoints ONLY.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115 import ROOT
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    DEFAULT_1H_BUNDLE_PATH,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import _project_c0_1h_np

OPT_DIR = Path(__file__).resolve().parent
CKPT_1H_DIR = ROOT / 'checkpoints' / 'rl_crypto_next' / 'hourly_1h'
FEE_RATE = 0.0004
IMPACT_COEF_1H = 0.05


def _zero_center_active_delta(dw: np.ndarray, active: np.ndarray, alive_f: np.ndarray) -> np.ndarray:
    """Zero-center trade delta ONLY over active traded coins so frozen inside-deadband coins have 0.00 turnover."""
    act = (active & (alive_f > 0.5)).astype(np.float64)
    n_act = float(np.sum(act))
    if n_act >= 2.0:
        mean_dw = float(np.sum(dw * act)) / n_act
        return (dw - mean_dw) * act
    return np.zeros_like(dw)


def apply_causal_lowto_filter_np(
    w_raw: np.ndarray,
    alive: np.ndarray,
    timestamps: pd.DatetimeIndex,
    *,
    mode: str = 'l1_prox',              # 'cadence' | 'ema' | 'hard_db' | 'l1_prox' | 'l1_prox_ema' | 'funding_gate'
    rebalance_bars: int = 1,            # trade only every reb hours (or on funding_hours_mod8)
    funding_hours_mod8: tuple[int, ...] | None = None,
    ema_alpha: float = 1.0,             # 1.0 = no EMA; < 1.0 = causal slow EMA before deadband
    deadband: float = 0.0,              # fixed threshold in weight units (scaled by 16/n_alive)
    vol_ref: np.ndarray | None = None,  # optional [T, N] for vol-adaptive deadband
    vol_db_mult: float = 0.0,           # if > 0, db_i = deadband + vol_db_mult * vol_ref_i
    rel_gross_db: float = 0.0,          # if > 0, db += rel_gross_db * prev_gross / n_alive
    active_set_zc: bool = True,         # zero-center dw on active coins only (prevents micro-churn on frozen coins!)
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal (<= t), sign-odd, hard-C0 low-turnover execution filter on [T, N] weights."""
    T, N = w_raw.shape
    out = np.zeros((T, N), dtype=np.float64)
    w_prev = np.zeros(N, dtype=np.float64)
    w_ema = np.zeros(N, dtype=np.float64)
    ema_init = False
    hrs_mod8 = timestamps.hour.to_numpy(np.int64) % 8
    reb = max(int(rebalance_bars), 1)
    f_set = set(funding_hours_mod8) if funding_hours_mod8 is not None else None

    for t in range(T):
        al_t = np.asarray(alive[t], dtype=bool)
        af = al_t.astype(np.float64)
        n_al = float(np.sum(af))
        if n_al < 1.0:
            w_prev = np.zeros(N, dtype=np.float64)
            out[t] = 0.0
            continue

        wt_raw = np.asarray(w_raw[t], dtype=np.float64) * af
        is_zero_raw = float(np.max(np.abs(wt_raw))) <= 1e-12
        # Preserve exact pre-OOS zero weights (no bleed before OOS starts!)
        if is_zero_raw and float(np.max(np.abs(w_prev))) <= 1e-12:
            out[t] = 0.0
            continue

        # Update causal EMA state on active bars
        if ema_alpha < 1.0:
            if not ema_init:
                w_ema = wt_raw.copy()
                ema_init = True
            else:
                w_ema = float(ema_alpha) * wt_raw + (1.0 - float(ema_alpha)) * (w_ema * af)
            w_tgt = w_ema.copy()
        else:
            w_tgt = wt_raw

        # Zero dead coins in held portfolio cleanly
        w_held = w_prev * af

        # Determine if bar t is an eligible trading bar
        if f_set is not None:
            can_trade = int(hrs_mod8[t]) in f_set
        else:
            can_trade = (t % reb) == 0
        # Always allow initial ramp when transitioning from flat (prev == 0, raw != 0)
        if float(np.max(np.abs(w_held))) <= 1e-12 and not is_zero_raw:
            can_trade = True

        if not can_trade:
            # Hold previous alive weights; only project if C0 violated (e.g. a coin just died)
            if (
                abs(float(np.sum(w_held))) <= max_net + 1e-9
                and float(np.max(np.abs(w_held))) <= max_coin + 1e-9
                and float(np.sum(np.abs(w_held))) <= max_gross + 1e-9
            ):
                w_new = w_held
            else:
                w_new = _project_c0_1h_np(w_held, al_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, zero_center=True)
        else:
            # Compute per-coin sign-even deadband threshold
            scale_n = 16.0 / max(n_al, 1.0)
            db_vec = np.full(N, float(deadband) * scale_n, dtype=np.float64)
            if vol_db_mult > 0.0 and vol_ref is not None:
                db_vec = db_vec + float(vol_db_mult) * np.maximum(np.asarray(vol_ref[t], dtype=np.float64), 0.002)
            if rel_gross_db > 0.0:
                g_ref = max(float(np.sum(np.abs(w_held))), float(np.sum(np.abs(w_tgt))))
                db_vec = db_vec + float(rel_gross_db) * (g_ref / max(n_al, 1.0))

            diff = (w_tgt - w_held) * af
            abs_d = np.abs(diff)
            if mode == 'hard_db':
                active = abs_d >= db_vec
                dw = np.where(active, diff, 0.0)
            elif mode in ('l1_prox', 'l1_prox_ema', 'funding_gate'):
                active = abs_d > db_vec
                dw = np.sign(diff) * np.maximum(abs_d - db_vec, 0.0)
            else:
                active = al_t
                dw = diff

            if active_set_zc and (mode in ('hard_db', 'l1_prox', 'l1_prox_ema', 'funding_gate')) and np.any(db_vec > 0.0):
                if np.sum(active & al_t) == 0:
                    w_cand = w_held
                else:
                    dw_zc = _zero_center_active_delta(dw, active, af)
                    w_cand = w_held + dw_zc
            else:
                w_cand = w_held + dw

            # Only invoke full C0 projection if bounds/net violated (preserves 0.00 turnover on no-trade bars!)
            if (
                abs(float(np.sum(w_cand))) <= max_net - 1e-9
                and float(np.max(np.abs(w_cand))) <= max_coin - 1e-9
                and float(np.sum(np.abs(w_cand))) <= max_gross - 1e-9
            ):
                w_new = w_cand * af
            else:
                w_new = _project_c0_1h_np(w_cand, al_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, zero_center=True)

        out[t] = w_new
        w_prev = w_new

    return out.astype(np.float32)


def _compact_row(label: str, m: dict) -> dict:
    sb = m['stress_and_breadth']
    aud = m['risk_and_bias_audit']
    return {
        'label': label,
        'sr_0x': m['cost0']['sharpe_1h'],
        'sr_1x': m['cost1']['sharpe_1h'],
        'sr_2x': m['cost2']['sharpe_1h'],
        'sr_3x': sb['sharpe_1h_3x'],
        'be_x': sb['break_even_x'],
        'ann_ret_1x_pct': m['cost1']['ann_ret_pct'],
        'ann_vol_pct': m['cost1']['ann_vol_pct'],
        'mdd_1x_pct': m['cost1']['mdd_pct'],
        'calmar_1x': m['cost1']['calmar'],
        'ann_to_x': m['cost1']['ann_turnover_x'],
        'price_pnl_pct': m['cost1']['price_pnl_pct'],
        'funding_pnl_pct': m['cost1']['funding_pnl_pct'],
        'fee_cost_pct': m['cost1']['fee_cost_pct'],
        'impact_cost_pct': m['cost1']['impact_cost_pct'],
        'ex_trx_1x_sr': sb['ex_trx_1x_sr'],
        'xrp_net_pnl_pct': sb['xrp_net_pnl_pct'],
        'bear_sr_1x': m['bear_sr_1x'],
        'julaug26_sr_1x': m['subperiods_6'].get('26JulAug', {}).get('sharpe_1h_1x'),
        'pos_coins': sb['pos_coins'],
        'pos_folds': sb['pos_folds'],
        'per_fold_1x_sr': sb['per_fold_1x_sr'],
        'c0_ok': (
            aud['max_coin_abs'] <= 0.18 + 1e-5
            and aud['max_gross'] <= 2.0 + 1e-5
            and aud['max_abs_net'] <= 0.05 + 1e-5
            and aud['dead_coin_max_abs_w'] == 0.0
            and aud['pre_oos_max_abs_w'] == 0.0
        ),
        'mean_gross': aud['mean_gross'],
        'max_abs_net': aud['max_abs_net'],
    }


def main() -> None:
    bundle = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    ckpt_p = CKPT_1H_DIR / 'H1_Fam1_StreamNorm_Micro6h_LowTO_oos.npz'
    with np.load(ckpt_p, allow_pickle=False) as z:
        sw = np.asarray(z['seed_weights'], dtype=np.float32)
        wg = np.asarray(z['val_gated_weights'], dtype=np.float32)
    w_eq = np.mean(sw, axis=0).astype(np.float32)

    configs = [
        ('Baseline_H1_Fam1_ValGated', None),
        ('Cadence_12h', dict(mode='cadence', rebalance_bars=12)),
        ('Cadence_24h', dict(mode='cadence', rebalance_bars=24)),
        ('Cadence_48h', dict(mode='cadence', rebalance_bars=48)),
        ('FundingWin_hr6_8h', dict(mode='funding_gate', funding_hours_mod8=(6,), deadband=0.0)),
        ('SlowEMA_a0.15_1h', dict(mode='ema', rebalance_bars=1, ema_alpha=0.15)),
        ('SlowEMA_a0.05_1h', dict(mode='ema', rebalance_bars=1, ema_alpha=0.05)),
        ('SlowEMA_a0.03_1h', dict(mode='ema', rebalance_bars=1, ema_alpha=0.03)),
        ('HardDB_0.008_6h', dict(mode='hard_db', rebalance_bars=6, deadband=0.008)),
        ('HardDB_0.015_6h', dict(mode='hard_db', rebalance_bars=6, deadband=0.015)),
        ('L1Prox_0.006_6h', dict(mode='l1_prox', rebalance_bars=6, deadband=0.006)),
        ('L1Prox_0.010_6h', dict(mode='l1_prox', rebalance_bars=6, deadband=0.010)),
        ('L1Prox_0.015_6h', dict(mode='l1_prox', rebalance_bars=6, deadband=0.015)),
        ('L1Prox_0.010_12h', dict(mode='l1_prox', rebalance_bars=12, deadband=0.010)),
        ('L1Prox_0.012_24h', dict(mode='l1_prox', rebalance_bars=24, deadband=0.012)),
        ('L1Prox_VolAdapt_1.0_12h', dict(mode='l1_prox', rebalance_bars=12, deadband=0.0, vol_db_mult=1.0)),
        ('L1Prox_RelGross_0.45_12h', dict(mode='l1_prox', rebalance_bars=12, deadband=0.0, rel_gross_db=0.45)),
        ('L1Prox_RelGross_0.60_24h', dict(mode='l1_prox', rebalance_bars=24, deadband=0.0, rel_gross_db=0.60)),
        ('FundWin6_L1Prox_0.010', dict(mode='funding_gate', funding_hours_mod8=(6,), deadband=0.010)),
        ('FundWin6_EMA0.08_L1Prox_0.008', dict(mode='funding_gate', funding_hours_mod8=(6,), ema_alpha=0.08, deadband=0.008)),
        ('Combo_EMA0.06_L1Prox0.008_12h', dict(mode='l1_prox_ema', rebalance_bars=12, ema_alpha=0.06, deadband=0.008)),
        ('Combo_EMA0.04_L1Prox0.008_24h', dict(mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.04, deadband=0.008)),
        ('Combo_EMA0.03_L1Prox0.010_24h', dict(mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.03, deadband=0.010)),
    ]

    rows = []
    for label, kw in configs:
        if kw is None:
            w_eval = wg
        else:
            w_eval = apply_causal_lowto_filter_np(
                wg, bundle.alive, bundle.timestamps, vol_ref=bundle.vol_ref, **kw
            )
        m = eval_crypto_1h_weight_matrix(bundle, w_eval, fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)
        rows.append(_compact_row(label, m))

    # Also test EqWeight baseline + best physics-derived low-TO filter (no cherry-picking: standard 24h + EMA0.04 + L1Prox0.008)
    m_eq0 = eval_crypto_1h_weight_matrix(bundle, w_eq, fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)
    rows.append(_compact_row('Baseline_H1_Fam1_EqWeight', m_eq0))
    w_eq_filt = apply_causal_lowto_filter_np(
        w_eq, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.04, deadband=0.008, vol_ref=bundle.vol_ref
    )
    rows.append(_compact_row('EqWeight_EMA0.04_L1Prox0.008_24h', eval_crypto_1h_weight_matrix(bundle, w_eq_filt, fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)))

    # Per-seed filtering -> then equal-weight blend (checks single-seed improvement consistency!)
    per_seed_before = []
    per_seed_after = []
    sw_filt = np.zeros_like(sw)
    for si in range(sw.shape[0]):
        m_b = eval_crypto_1h_weight_matrix(bundle, sw[si], fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)
        sw_filt[si] = apply_causal_lowto_filter_np(
            sw[si], bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.04, deadband=0.010, vol_ref=bundle.vol_ref
        )
        m_a = eval_crypto_1h_weight_matrix(bundle, sw_filt[si], fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)
        per_seed_before.append({'seed_idx': si, 'sr_0x': m_b['cost0']['sharpe_1h'], 'sr_1x': m_b['cost1']['sharpe_1h'], 'to': m_b['cost1']['ann_turnover_x']})
        per_seed_after.append({'seed_idx': si, 'sr_0x': m_a['cost0']['sharpe_1h'], 'sr_1x': m_a['cost1']['sharpe_1h'], 'to': m_a['cost1']['ann_turnover_x']})
    w_perseed_ens = np.mean(sw_filt, axis=0).astype(np.float32)
    rows.append(_compact_row('PerSeed_EMA0.04_L1Prox0.010_24h_EqBlend', eval_crypto_1h_weight_matrix(bundle, w_perseed_ens, fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)))

    # Strict causality (168-bar future poison) & sign-odd equivariance check on Combo filter
    cut = len(bundle.timestamps) - 168
    wg_poison = wg.copy()
    rng = np.random.default_rng(42)
    wg_poison[cut:] = rng.uniform(-0.1, 0.1, size=wg_poison[cut:].shape).astype(np.float32)
    vr_poison = bundle.vol_ref.copy()
    vr_poison[cut:] = rng.uniform(0.01, 0.5, size=vr_poison[cut:].shape).astype(np.float32)
    f_clean = apply_causal_lowto_filter_np(wg, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.04, deadband=0.008, vol_ref=bundle.vol_ref)
    f_pois = apply_causal_lowto_filter_np(wg_poison, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.04, deadband=0.008, vol_ref=vr_poison)
    f_neg = apply_causal_lowto_filter_np(-wg, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=24, ema_alpha=0.04, deadband=0.008, vol_ref=bundle.vol_ref)
    causal_err = float(np.max(np.abs(f_clean[:cut] - f_pois[:cut])))
    odd_err = float(np.max(np.abs(f_clean + f_neg)))

    out = {
        'invariants': {
            'causal_168bar_poison_max_err': causal_err,
            'sign_odd_max_err': odd_err,
        },
        'benchmark_table': rows,
        'per_seed_before': per_seed_before,
        'per_seed_after': per_seed_after,
    }
    (OPT_DIR / 'round1_postproc_benchmark.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')

    print(f'Invariants: causal_err={causal_err:.2e}, sign_odd_err={odd_err:.2e}')
    print(f"{'Label':40s} | {'0x':>6s} {'1x':>6s} {'2x':>6s} {'3x':>6s} {'BE':>5s} | {'TO':>6s} {'Fee%':>5s} {'MDD%':>6s} {'Cal':>6s} | {'Bear':>6s} {'JA26':>6s} {'F+':>2s} {'C+':>2s} {'C0'}")
    print('-' * 135)
    for r in rows:
        print(
            f"{r['label']:40s} | {r['sr_0x']:+6.3f} {r['sr_1x']:+6.3f} {r['sr_2x']:+6.3f} {r['sr_3x']:+6.3f} {r['be_x']:5.2f} "
            f"| {r['ann_to_x']:6.1f} {r['fee_cost_pct']:5.2f} {r['mdd_1x_pct']:6.2f} {r['calmar_1x']:+6.3f} "
            f"| {r['bear_sr_1x']:+6.3f} {r['julaug26_sr_1x']:+6.3f} {r['pos_folds']:2d} {r['pos_coins']:2d} {r['c0_ok']}"
        )
    print('\nPer-seed before vs after (EMA0.04 + L1Prox0.010 + 24h):')
    for b, a in zip(per_seed_before, per_seed_after):
        print(f"  seed{b['seed_idx']}: 0x {b['sr_0x']:+.3f}->{a['sr_0x']:+.3f} | 1x {b['sr_1x']:+.3f}->{a['sr_1x']:+.3f} | TO {b['to']:6.1f}x->{a['to']:5.1f}x")


if __name__ == '__main__':
    main()

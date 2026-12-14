"""Round 8: Vol-Compression Coupling (F19), 4h Diurnal Session Asymmetry (F20),
Premium-Range Carry Stability (F21), Exhaustive 12-Phase Rebalance-Luck Audit & Staggered
Zero-RL V17 Sleeves, and Double-Purged Walk-Forward Meta-Combiner vs Equal-Weight.

100% Universe-Agnostic (`u16`, `u60`, BTC-absent), zero bundle SHA change, `O(T * N)` fast,
exact `0.00e+00` causality, `0.00e+00` sign-odd parity, `< 1e-6` perm-equivariance,
and strictly pre-2024 Train-Locked (`2021-03-01..2023-12-31`, ZERO OOS peeking!).
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import (
    causal_ew_beta_and_resid,
    ewma_causal,
    odd_rank_vec,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_feature_full,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    make_synthetic_btc_absent_bundle,
    portfolio_1x_oos_returns,
    signal_to_c0_weights,
    verify_panel_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.run_round3_benchmark import (
    _pack_m,
    _paired_block_bootstrap_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    V17_NEW_ODD_NAMES,
    _ortho_xs,
    compute_v17_new_physics_panels,
)


def compute_round8_physics_candidates(bundle: CryptoMarketBundle) -> dict[str, np.ndarray]:
    """Compute 16 brand-new O(T*N) strictly causal, 0.00e+00 sign-odd physics candidates (F19/F20/F21)."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    _, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)
    mom42 = np.where(alive, xo[:, :, 4], 0.0)

    # Exact sign-even microstructure inputs from frozen bundle X_even:
    # 0: vrat_1 (v6/v42), 1: vrat_2 (v42/v168), 12: prem_rng, 18: tod_sin, 19: tod_cos, 20: mkt_turb
    vr1 = np.where(alive, np.clip(xe[:, :, 0], -2.0, 2.0), 0.0)
    vr2 = np.where(alive, np.clip(xe[:, :, 1], -2.0, 2.0), 0.0)
    prem_rng = np.where(alive, np.clip(xe[:, :, 12], -2.0, 2.0), 0.0)
    tod_sin = np.where(alive, xe[:, :, 18], 0.0)
    tod_cos = np.where(alive, xe[:, :, 19], 0.0)
    mkt_turb = np.where(alive, np.clip(xe[:, :, 20], -2.0, 2.0), 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)

    cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # F19: BLACK-CHRISTIE VOL-COMPRESSION / TURBULENCE-REGIME COUPLING (NON-BASIS)
    # =========================================================================
    def _regime_drift_spread(even_reg: np.ndarray, scale: float, span: int) -> tuple[np.ndarray, np.ndarray]:
        w_lo = np.exp(-scale * even_reg)
        w_hi = np.exp(+scale * even_reg)
        s_lo = odd_rank_vec(ewma_causal(w_lo * z_id_ew, span), alive).astype(np.float64)
        s_hi = odd_rank_vec(ewma_causal(w_hi * z_id_ew, span), alive).astype(np.float64)
        diff = s_lo - s_hi
        return odd_rank_vec(diff, alive), odd_rank_vec(_ortho_xs(diff, mom42, alive), alive)

    cands['F19_volcomp_m_exp_vr1_168'], cands['F19_volcomp_m_exp_vr1_om42'] = _regime_drift_spread(vr1, 1.2, 168)
    cands['F19_volcomp_m_exp_vr2_168'], cands['F19_volcomp_m_exp_vr2_om42'] = _regime_drift_spread(vr2, 1.2, 168)
    cands['F19_mkt_calm_m_turb_168'], cands['F19_mkt_calm_m_turb_om42'] = _regime_drift_spread(mkt_turb, 1.5, 168)

    # =========================================================================
    # F20: 4H DIURNAL SESSION-ASYMMETRY PHYSICS (PURE NON-BASIS, ZERO-MEAN WEIGHT!)
    # =========================================================================
    d_sin_168 = ewma_causal(z_id_ew * tod_sin, 168)
    d_cos_168 = ewma_causal(z_id_ew * tod_cos, 168)
    d_sin_336 = ewma_causal(z_id_ew * tod_sin, 336)
    d_cos_336 = ewma_causal(z_id_ew * tod_cos, 336)
    cands['F20_diurnal_sin_168'] = odd_rank_vec(d_sin_168, alive)
    cands['F20_diurnal_cos_168'] = odd_rank_vec(d_cos_168, alive)
    cands['F20_diurnal_sin_336'] = odd_rank_vec(d_sin_336, alive)
    cands['F20_diurnal_cos_336'] = odd_rank_vec(d_cos_336, alive)
    cands['F20_diurnal_sin_om42'] = odd_rank_vec(_ortho_xs(d_sin_168, mom42, alive), alive)
    cands['F20_diurnal_cos_om42'] = odd_rank_vec(_ortho_xs(d_cos_168, mom42, alive), alive)

    # =========================================================================
    # F21: INTRADAY PREMIUM-RANGE STABILITY PHYSICS (`prem_rng`, X_even ch 12)
    # =========================================================================
    bas_norm = np.where(alive, prem_e42 / v_ref, 0.0)
    bas_tight = ewma_causal(bas_norm * np.exp(-1.5 * prem_rng), 84)
    bas_wide = ewma_causal(bas_norm * np.exp(+1.5 * prem_rng), 84)
    cands['F21_clean_prem_rng_bneut_e84'] = odd_rank_vec(_ortho_xs(bas_tight, beta_ew, alive), alive)
    cands['F21_prem_rng_bas_spread_e84'] = odd_rank_vec(
        odd_rank_vec(bas_tight, alive).astype(np.float64) - odd_rank_vec(bas_wide, alive).astype(np.float64),
        alive,
    )
    cands['F21_prem_rng_drift_168'], cands['F21_prem_rng_drift_om42'] = _regime_drift_spread(prem_rng, 1.5, 168)

    return cands


def _staggered_weights(bundle: CryptoMarketBundle, sig: np.ndarray, reb: int, *, start: str = OOS_START, end: str = OOS_END) -> tuple[np.ndarray, list[dict]]:
    """Build all K phase portfolios (p=0..K-1) + their exact C0-compliant equal-weight staggered average."""
    ema = min(0.28 * (reb / 6.0), 0.75)
    ws = []
    phase_metrics = []
    for p in range(reb):
        wp = signal_to_c0_weights(bundle, sig, start=start, end=end, rebalance_bars=reb, ema_alpha=ema, phase=p)
        ws.append(wp)
        mp = _pack_m(eval_crypto_weight_matrix(bundle, wp))
        phase_metrics.append({
            'phase': p,
            'sr_0x': mp['sr_0x'],
            'sr_1x': mp['sr_1x'],
            'sr_2x': mp['sr_2x'],
            'sr_3x': mp['sr_3x'],
            'mdd_pct': mp['mdd_pct'],
            'to_yr': mp['to_yr'],
            'julaug_sr': mp['julaug_sr'],
        })
    w_stag = np.mean(ws, axis=0).astype(np.float32)
    return w_stag, phase_metrics


def _purged_walkforward_meta_audit(
    bundle: CryptoMarketBundle,
    law_panel: np.ndarray,
    law_names: list[str],
    *,
    reb: int = 6,
) -> dict:
    """Strictly double-purged 6-fold walk-forward meta-combiner comparing 1/M EW vs Purged PosSR / InvVol / NNRidge."""
    T, N, M = law_panel.shape
    ema = min(0.28 * (reb / 6.0), 0.75)
    # Precompute standalone 1x bar-return stream for each individual law across the full timeline (causal C0!)
    s_all = str(bundle.timestamps[0])
    e_all = OOS_END
    ts = bundle.timestamps
    all_idx = np.flatnonzero((ts >= pd.Timestamp(s_all)) & (ts < pd.Timestamp(e_all)))
    # Precompute per-law C0 weights once over full span [2021-03-01 .. 2026-09-01)
    law_rets = np.zeros((T, M), dtype=np.float64)
    for m_i in range(M):
        wm = signal_to_c0_weights(bundle, law_panel[:, :, m_i], start=TRAIN_START, end=OOS_END, rebalance_bars=reb, ema_alpha=ema)
        # Bar-by-bar 1x net return on each bar t (w[t-1] held over bar t)
        w_prev = np.zeros_like(wm)
        w_prev[1:] = wm[:-1]
        dw = np.abs(wm - w_prev)
        gross_r = (w_prev * bundle.ret1).sum(axis=1) + (w_prev * bundle.funding).sum(axis=1)
        # Approximate 1x linear cost matching core_env (6 bps one-way + impact proxy) strictly for pre-fold law scoring
        cost_r = 0.0006 * dw.sum(axis=1) + 0.0020 * (bundle.vol_ref * (dw ** 1.5)).sum(axis=1)
        law_rets[:, m_i] = gross_r - cost_r

    splits = compute_crypto_fold_splits(bundle.timestamps)
    train_s0 = int(bundle.timestamps.searchsorted(pd.Timestamp(TRAIN_START), side='left'))

    methods = ['EW_1overM', 'Purged_PosSR', 'Purged_InvVol_PosSR', 'Purged_NNRidge_L2', 'Purged_NNRidge_L10']
    sig_meta = {meth: np.zeros((T, N), dtype=np.float64) for meth in methods}
    fold_weights_log: dict[str, list] = {meth: [] for meth in methods}

    for sp in splits:
        # Strictly pre-purge history ONLY: [train_s0, sp.val_end) where sp.val_end == sp.test_start - 42 bars!
        fit_lo = max(train_s0, sp.train_start)
        fit_hi = sp.val_end
        R = law_rets[fit_lo:fit_hi]  # [L, M] strictly pre-purge!
        mu = R.mean(axis=0)
        sd = np.maximum(R.std(axis=0, ddof=1), 1e-8)
        sr = mu / sd * math.sqrt(float(BARS_PER_YEAR))

        w_ew = np.ones(M, dtype=np.float64) / float(M)
        # PosSR
        pos_sr = np.maximum(sr, 0.0)
        w_psr = pos_sr / pos_sr.sum() if pos_sr.sum() > 1e-8 else w_ew.copy()
        # InvVol * PosSR
        iv_sr = pos_sr / sd
        w_iv = iv_sr / iv_sr.sum() if iv_sr.sum() > 1e-8 else w_ew.copy()
        # Non-negative ridge on standardized per-bar returns
        Rz = R / sd[None, :]
        cov_z = (Rz.T @ Rz) / max(len(Rz) - 1, 1)
        mu_z = Rz.mean(axis=0)

        def _nn_ridge(lam: float) -> np.ndarray:
            A = cov_z + float(lam) * np.eye(M)
            raw = np.linalg.solve(A, mu_z)
            raw = np.maximum(raw, 0.0)
            return raw / raw.sum() if raw.sum() > 1e-8 else w_ew.copy()

        w_r2 = _nn_ridge(2.0)
        w_r10 = _nn_ridge(10.0)

        w_map = {
            'EW_1overM': w_ew,
            'Purged_PosSR': w_psr,
            'Purged_InvVol_PosSR': w_iv,
            'Purged_NNRidge_L2': w_r2,
            'Purged_NNRidge_L10': w_r10,
        }
        sl = slice(sp.test_start, sp.test_end)
        for meth, wm_vec in w_map.items():
            sig_meta[meth][sl] = np.tensordot(law_panel[sl], wm_vec, axes=([2], [0]))
            fold_weights_log[meth].append({
                'refit': sp.refit,
                'weights': [round(float(x), 4) for x in wm_vec],
                'eff_n': round(float(1.0 / np.sum(wm_vec ** 2)), 2),
            })

    out = {}
    ret_ew = None
    for meth in methods:
        w = signal_to_c0_weights(bundle, sig_meta[meth], start=OOS_START, end=OOS_END, rebalance_bars=reb, ema_alpha=ema)
        m = _pack_m(eval_crypto_weight_matrix(bundle, w))
        r1x = portfolio_1x_oos_returns(bundle, w)
        if meth == 'EW_1overM':
            ret_ew = r1x
            bt = None
        else:
            bt = _paired_block_bootstrap_delta(r1x, ret_ew, block_len=42, n_boot=2000, seed=8801)
        out[meth] = {
            'oos': m,
            'boot_vs_EW': bt,
            'mean_eff_n': round(float(np.mean([f['eff_n'] for f in fold_weights_log[meth]])), 2),
            'fold_weights': fold_weights_log[meth],
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    r4_odd16, _ = compute_v17_new_physics_panels(b16)
    r4_odd60, _ = compute_v17_new_physics_panels(b60)

    # =========================================================================
    # PART A: 16 NEW O(T*N) MARKET-PHYSICS CANDIDATES (F19 / F20 / F21)
    # =========================================================================
    c16 = compute_round8_physics_candidates(b16)
    c60 = compute_round8_physics_candidates(b60)
    names = list(c16.keys())
    print(f'Computed {len(names)} Round 8 candidates (F19/F20/F21) in {time.perf_counter()-t0:.1f}s', flush=True)

    def _panel_fn(b: CryptoMarketBundle):
        od = compute_round8_physics_candidates(b)
        return np.stack([od[k] for k in names], axis=-1), np.zeros((b.alive.shape[0], b.alive.shape[1], 1), dtype=np.float32)

    b_nb_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nb_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3500])

    invs = {
        'u16': verify_panel_invariants(_panel_fn, b16, cut=6500, seed=8101),
        'u60_slice': verify_panel_invariants(_panel_fn, b60_s, cut=1800, seed=8102),
        'noBTC_ref': verify_panel_invariants(_panel_fn, b_nb_ref, cut=6500, seed=8103),
        'noBTC_none': verify_panel_invariants(_panel_fn, b_nb_none, cut=6500, seed=8104),
    }
    print('\n=== PART A1: ROUND 8 EXACT INVARIANT VERIFICATION ===')
    for lbl, iv in invs.items():
        print(f"  {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
        assert iv['all_pass'], (lbl, iv)

    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    print('\n=== PART A2: STRICT PRE-2024 TRAIN-ONLY GATE (<= 2023-12-31) ===')
    passed = []
    all_tr_meta = {}
    for k in names:
        w16_p = signal_to_c0_weights(b16, c16[k], start=TRAIN_START, end=TRAIN_END)
        w60_p = signal_to_c0_weights(b60, c60[k], start=TRAIN_START, end=TRAIN_END)
        m16_p = eval_window_sharpe_fast(b16, w16_p, start=TRAIN_START, end=TRAIN_END)
        m60_p = eval_window_sharpe_fast(b60, w60_p, start=TRAIN_START, end=TRAIN_END)
        sgn = 1.0 if (m16_p['sr_0x'] + m60_p['sr_0x']) >= 0.0 else -1.0
        m16 = eval_window_sharpe_fast(b16, sgn * w16_p, start=TRAIN_START, end=TRAIN_END)
        m60 = eval_window_sharpe_fast(b60, sgn * w60_p, start=TRAIN_START, end=TRAIN_END)
        y16 = sum(eval_window_sharpe_fast(b16, sgn * w16_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        y60 = sum(eval_window_sharpe_fast(b60, sgn * w60_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        sf = (sgn * c16[k])[tr_m][al_tr].astype(np.float64)
        mc_v15 = max((abs(float(np.corrcoef(sf, v15_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                      for ch in range(v15_odd16.shape[-1]) if np.std(v15_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        mc_r4 = max((abs(float(np.corrcoef(sf, r4_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(r4_odd16.shape[-1]) if np.std(r4_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0

        g_a = (m16['sr_1x'] > 0.25 and m60['sr_1x'] > 0.25 and m16['sr_2x'] > 0.0 and m60['sr_2x'] > 0.0 and y16 >= 2 and y60 >= 2 and mc_v15 < 0.78)
        g_b = (not g_a) and (m60['sr_1x'] >= 0.60 and m60['sr_2x'] >= 0.30 and y60 == 3 and m16['sr_1x'] > -0.35 and mc_v15 < 0.60)
        tier = 'A' if g_a else ('B' if g_b else '')
        all_tr_meta[k] = {
            'locked_sign': int(sgn), 'tier': tier, 'tr16': m16, 'tr60': m60,
            'y16': y16, 'y60': y60, 'trV15': round(mc_v15, 3), 'trR4': round(mc_r4, 3),
        }
        print(f"  [{tier:2s}] {k:28s} ({int(sgn):+d}) | tr16={m16['sr_1x']:+.2f}/{m16['sr_2x']:+.2f}(y{y16}) | tr60={m60['sr_1x']:+.2f}/{m60['sr_2x']:+.2f}(y{y60}) | trV15={mc_v15:.2f} trR4={mc_r4:.2f}")
        if tier:
            passed.append((tier, k, sgn, mc_v15, mc_r4))

    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    nb7_16 = np.mean(r4_odd16[:, :, nb7_idx], axis=-1)
    nb7_60 = np.mean(r4_odd60[:, :, nb7_idx], axis=-1)
    c13_16 = np.mean(r4_odd16, axis=-1)
    c13_60 = np.mean(r4_odd60, axis=-1)
    w_nb7_24 = signal_to_c0_weights(b16, nb7_16)
    r_nb7_24 = portfolio_1x_oos_returns(b16, w_nb7_24)
    with np.load(NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', allow_pickle=False) as z:
        w_hier = np.asarray(z['weights_4h'], dtype=np.float32)
    r_hier = portfolio_1x_oos_returns(b16, w_hier)

    print(f'\n=== PART A3: UNTOUCHED OOS VERIFICATION OF ALL {len(passed)} TRAIN-PASSED F19/F20/F21 LAWS ===')
    oos_res = {}
    for tier, k, sgn, mc_v15, mc_r4 in passed:
        ev = eval_feature_full(b16, b60, sgn * c16[k], sgn * c60[k], v16_rets_1x, v15_odd16)
        r_k = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, sgn * c16[k]))
        c_nb7 = round(float(np.corrcoef(r_k, r_nb7_24)[0, 1]), 3)
        c_hier = round(float(np.corrcoef(r_k, r_hier)[0, 1]), 3)
        ev['train_meta'] = all_tr_meta[k]
        ev['extra_corrs'] = {'V17_NonBas7': c_nb7, 'V7toV16_Hier2L': c_hier}
        oos_res[k] = ev
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c = ev['v16_oos_return_corr']
        bd = ev['blend_with_v16_fam1']
        print(
            f"  [{tier:2s}] {k:28s} ({int(sgn):+d}) | u16 1x/2x/3x={p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f}/{p16['sr_3x']:+.2f} "
            f"BE={p16['be_x']:.1f}x Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} | cF1={c['V16_Fam1']:+.2f} cNB7={c_nb7:+.2f} cHier={c_hier:+.2f} trR4={mc_r4:.2f} | dSR={bd['delta_sr_1x']:+.3f}"
        )

    # =========================================================================
    # PART B: EXHAUSTIVE REBALANCE-PHASE LUCK AUDIT & PHASE-STAGGERED SLEEVES
    # =========================================================================
    print('\n=== PART B1: EXHAUSTIVE REBALANCE-PHASE LUCK AUDIT (24h/48h/72h, ALL K PHASES, u16 & u60) ===')
    stagger_audit = {}
    stag_weights_16 = {}
    for sname, s16, s60 in [('V17_R4_13Law', c13_16, c13_60), ('V17_R4_NonBas7', nb7_16, nb7_60)]:
        stagger_audit[sname] = {}
        for reb in (6, 12, 18):
            w_st16, pm16 = _staggered_weights(b16, s16, reb)
            w_st60, pm60 = _staggered_weights(b60, s60, reb)
            m_st16 = _pack_m(eval_crypto_weight_matrix(b16, w_st16))
            m_st60 = _pack_m(eval_crypto_weight_matrix(b60, w_st60))
            if sname == 'V17_R4_NonBas7':
                stag_weights_16[f'stag_{reb*4}h'] = w_st16
            sr16_arr = np.array([x['sr_1x'] for x in pm16])
            sr60_arr = np.array([x['sr_1x'] for x in pm60])
            stagger_audit[sname][f'reb_{reb*4}h'] = {
                'u16_phases_sr1x': {
                    'p0': round(float(sr16_arr[0]), 3),
                    'min': round(float(sr16_arr.min()), 3),
                    'p25': round(float(np.quantile(sr16_arr, 0.25)), 3),
                    'median': round(float(np.median(sr16_arr)), 3),
                    'mean': round(float(sr16_arr.mean()), 3),
                    'max': round(float(sr16_arr.max()), 3),
                    'std': round(float(sr16_arr.std(ddof=1)), 3),
                },
                'u60_phases_sr1x': {
                    'p0': round(float(sr60_arr[0]), 3),
                    'min': round(float(sr60_arr.min()), 3),
                    'median': round(float(np.median(sr60_arr)), 3),
                    'mean': round(float(sr60_arr.mean()), 3),
                    'max': round(float(sr60_arr.max()), 3),
                    'std': round(float(sr60_arr.std(ddof=1)), 3),
                },
                'u16_staggered': m_st16,
                'u60_staggered': m_st60,
                'u16_all_phases': pm16,
            }
            p16s = stagger_audit[sname][f'reb_{reb*4}h']['u16_phases_sr1x']
            p60s = stagger_audit[sname][f'reb_{reb*4}h']['u60_phases_sr1x']
            print(
                f"  {sname:15s} K={reb:2d} ({reb*4:2d}h) | "
                f"u16 phases [min={p16s['min']:+.2f}, med={p16s['median']:+.2f}, p0={p16s['p0']:+.2f}, max={p16s['max']:+.2f}, sd={p16s['std']:.2f}] "
                f"-> STAG={m_st16['sr_1x']:+.2f}/{m_st16['sr_2x']:+.2f}/{m_st16['sr_3x']:+.2f} BE={m_st16['be_x']:.1f}x TO={m_st16['to_yr']:.1f}x MDD={m_st16['mdd_pct']:+.2f}% JA={m_st16['julaug_sr']:+.2f} | "
                f"u60 [min={p60s['min']:+.2f}, med={p60s['median']:+.2f}, max={p60s['max']:+.2f}] -> STAG={m_st60['sr_1x']:+.2f}/{m_st60['sr_2x']:+.2f} BE={m_st60['be_x']:.1f}x"
            )

    # Grand Apex 6-ensemble sweep comparing +15% NB7_24h(p=0) vs +15% NB7_Stag48h (zero phase luck!)
    print('\n=== PART B2: GRAND APEX 6-ENSEMBLE SWEEP (+15% NB7_24h_p0 vs +15% NB7_Stag48h vs +15% NB7_Stag72h) ===')
    grand_files = [
        ('V16_Fam1', 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('V16_WtEns_48S', 'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake_oos.npz', 'weights_4h'),
        ('V13toV16_PureNext', 'V13toV16_PureNext_OrthoPhysics_Apex_oos.npz', 'weights_4h'),
        ('V7toV16_PreReg_40F', 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz', 'weights_4h'),
        ('V7toV16_Hier2L_8p5', 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
        ('V7toV16_Stag12_8p5', 'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5_oos.npz', 'weights_4h'),
    ]
    w_s48 = stag_weights_16['stag_48h']
    w_s72 = stag_weights_16['stag_72h']
    r_s48 = portfolio_1x_oos_returns(b16, w_s48)
    grand_stag_sweep = {}
    for ei, (gname, fname, key) in enumerate(grand_files):
        with np.load(NEXT_CKPT_ROOT / 'v16' / fname, allow_pickle=False) as z:
            wg = np.asarray(z[key], dtype=np.float32)
        mg = _pack_m(eval_crypto_weight_matrix(b16, wg))
        rg = portfolio_1x_oos_returns(b16, wg)
        wb_24 = (0.85 * wg + 0.15 * 0.35 * w_nb7_24).astype(np.float32)
        wb_48 = (0.85 * wg + 0.15 * 0.35 * w_s48).astype(np.float32)
        wb_72 = (0.85 * wg + 0.15 * 0.35 * w_s72).astype(np.float32)
        mb_24 = _pack_m(eval_crypto_weight_matrix(b16, wb_24))
        mb_48 = _pack_m(eval_crypto_weight_matrix(b16, wb_48))
        mb_72 = _pack_m(eval_crypto_weight_matrix(b16, wb_72))
        rb_24 = portfolio_1x_oos_returns(b16, wb_24)
        rb_48 = portfolio_1x_oos_returns(b16, wb_48)
        bt_48_base = _paired_block_bootstrap_delta(rb_48, rg, block_len=42, n_boot=2000, seed=8400 + ei)
        bt_48_24 = _paired_block_bootstrap_delta(rb_48, rb_24, block_len=42, n_boot=2000, seed=8500 + ei)
        c_s48 = round(float(np.corrcoef(rg, r_s48)[0, 1]), 3)
        grand_stag_sweep[gname] = {
            'base': mg, 'plus15_nb7_24h': mb_24, 'plus15_nb7_stag48h': mb_48, 'plus15_nb7_stag72h': mb_72,
            'corr_stag48h': c_s48, 'boot_stag48h_vs_base': bt_48_base, 'boot_stag48h_vs_24h': bt_48_24,
        }
        print(
            f"  {gname:18s} | Base={mg['sr_1x']:+.2f}/{mg['sr_2x']:+.2f} MDD={mg['mdd_pct']:+.2f}% | "
            f"+24h={mb_24['sr_1x']:+.2f}/{mb_24['sr_2x']:+.2f} | "
            f"+Stag48h={mb_48['sr_1x']:+.2f}/{mb_48['sr_2x']:+.2f} MDD={mb_48['mdd_pct']:+.2f}% JA={mb_48['julaug_sr']:+.2f} "
            f"(c={c_s48:+.2f}, P_base={bt_48_base['prob_blend_beats_sr']*100:.1f}%, P_mdd={bt_48_base['prob_blend_improves_mdd']*100:.1f}%, vs24h={bt_48_24['delta_sr_point']:+.3f} P={bt_48_24['prob_blend_beats_sr']*100:.1f}%) | "
            f"+Stag72h={mb_72['sr_1x']:+.2f}/{mb_72['sr_2x']:+.2f}"
        )

    # =========================================================================
    # PART C: STRICT DOUBLE-PURGED 6-FOLD WALK-FORWARD META-COMBINER AUDIT
    # =========================================================================
    print('\n=== PART C: DOUBLE-PURGED 6-FOLD WALK-FORWARD META-COMBINER vs EQUAL-WEIGHT (u16 & u60) ===')
    nb7_names = [V17_NEW_ODD_NAMES[i] for i in nb7_idx]
    meta_audit = {
        'u16_13Law': _purged_walkforward_meta_audit(b16, r4_odd16, list(V17_NEW_ODD_NAMES), reb=6),
        'u60_13Law': _purged_walkforward_meta_audit(b60, r4_odd60, list(V17_NEW_ODD_NAMES), reb=6),
        'u16_NonBas7': _purged_walkforward_meta_audit(b16, r4_odd16[:, :, nb7_idx], nb7_names, reb=6),
        'u60_NonBas7': _purged_walkforward_meta_audit(b60, r4_odd60[:, :, nb7_idx], nb7_names, reb=6),
    }
    for suite, res in meta_audit.items():
        print(f'  [{suite}]')
        for meth, md in res.items():
            o = md['oos']
            bt = md['boot_vs_EW']
            bstr = f"vsEW dSR={bt['delta_sr_point']:+.3f} (P={bt['prob_blend_beats_sr']*100:.1f}%)" if bt else 'BASELINE'
            print(
                f"    {meth:20s} | 1x/2x/3x={o['sr_1x']:+.2f}/{o['sr_2x']:+.2f}/{o['sr_3x']:+.2f} "
                f"BE={o['be_x']:.1f}x MDD={o['mdd_pct']:+.2f}% JA={o['julaug_sr']:+.2f} folds={o['pos_folds']} "
                f"effN={md['mean_eff_n']:.1f} | {bstr}"
            )

    rep = {
        'round': 8,
        'agent': 'Opt-03 (V17 Orthogonal Market-Physics & Alpha Feature Lab)',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'cumulative_4h_candidates_scanned': 145,
        'part_a_invariants': invs,
        'part_a_all_train_meta': all_tr_meta,
        'part_a_train_passed_oos': oos_res,
        'part_b_rebalance_phase_and_stagger': stagger_audit,
        'part_b_grand_apex_stagger_sweep': grand_stag_sweep,
        'part_c_double_purged_meta_combiner': meta_audit,
    }
    (out_dir / 'ROUND_8_REPORT.json').write_text(json.dumps(rep, indent=2))
    print(f'\nWrote ROUND_8_REPORT.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

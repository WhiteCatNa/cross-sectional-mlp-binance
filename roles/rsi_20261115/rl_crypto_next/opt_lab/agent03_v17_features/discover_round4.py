"""Round 4 Physics Lab: Low-TO Rectified OI, Calm-Leader Residual, Value-Mom Spread & Full V7-to-V16 Ensemble Audit.

Strictly Pre-2024 Train-Locked (`2021-03-01..2023-12-31`, ZERO OOS peeking):
  - F13_LOWTO_OI: Rectified slow OI-build (`relu(+oi_d42)`) vs liquidation-unwind (`relu(-oi_d42)`),
                  OI-volume divergence, OI-gated jump trap, and medium-slow OI×Idio42 low-TO upgrades.
  - F14_DISP_CROSS: Inverse-Vol Calm-Leader Market Factor (`r_lv`), Carry-orthogonalized slow trend,
                    Momentum-orthogonalized carry, Signed Vol-of-Vol drift (`vofv`), and Jensen concave-return residual.
  - Also audits full multi-generation ensemble diversification against V13-V16 & V7-V16 Grand Apex checkpoints!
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
from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, CryptoMarketBundle, eval_crypto_weight_matrix
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import (
    causal_ew_beta_and_resid,
    ewma_causal,
    ewma_masked_causal,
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
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    _ortho_xs,
    causal_even_gate_route_sleeves,
    compute_v17_new_physics_panels,
)


def _causal_lv_beta_and_resid(r1: np.ndarray, v_ref: np.ndarray, alive: np.ndarray, window: int = 126) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance Calm-Leader market factor residual (100% perm-equivariant, zero BTC hardcoding!)."""
    T, N = r1.shape
    af = alive.astype(np.float64)
    w_iv = np.where(alive, 1.0 / np.maximum(v_ref * v_ref, 1e-4), 0.0)
    w_iv = w_iv / np.maximum(w_iv.sum(axis=1, keepdims=True), 1e-12)
    r_lv = (r1 * w_iv).sum(axis=1, keepdims=True)  # [T, 1] strictly sign-odd, perm-invariant

    cs_a = np.vstack([np.zeros((1, N)), np.cumsum(af, axis=0)])
    cs_r = np.vstack([np.zeros((1, N)), np.cumsum(r1 * af, axis=0)])
    cs_m = np.vstack([np.zeros((1, N)), np.cumsum(r_lv * af, axis=0)])
    cs_rm = np.vstack([np.zeros((1, N)), np.cumsum(r1 * r_lv * af, axis=0)])
    cs_m2 = np.vstack([np.zeros((1, N)), np.cumsum((r_lv * r_lv) * af, axis=0)])
    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
    mr = (cs_r[idx + 1] - cs_r[st]) / cnt
    mm = (cs_m[idx + 1] - cs_m[st]) / cnt
    cov_rm = (cs_rm[idx + 1] - cs_rm[st]) / cnt - mr * mm
    var_m = np.maximum((cs_m2[idx + 1] - cs_m2[st]) / cnt - mm * mm, 1e-8)
    beta_lv = np.where(alive & (cnt >= 24.0), np.clip(cov_rm / var_m, -0.5, 3.0), np.where(alive, 1.0, 0.0))
    return beta_lv, np.where(alive, r1 - beta_lv * r_lv, 0.0)


def compute_round4_candidates(bundle: CryptoMarketBundle) -> dict[str, np.ndarray]:
    """Compute Round 4 low-TO rectified OI & dispersion-leader sign-odd candidates."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    T, N = alive.shape

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    _, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)

    beta_lv, r_id_lv = _causal_lv_beta_and_resid(r1, v_ref, alive, window=126)
    z_id_lv = np.clip(np.where(alive, r_id_lv / v_ref, 0.0), -4.0, 4.0)

    vofv = np.where(alive, xe[:, :, 4], 0.0)
    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    oi_d6 = np.where(alive, xe[:, :, 7], 0.0)
    oi_d42 = np.where(alive, xe[:, :, 8], 0.0)
    oi_avail = alive & (np.abs(oi_d42) > 1e-8)

    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)

    z_jmp = np.sign(z_id_ew) * np.maximum(np.abs(z_id_ew) - 1.5, 0.0)
    z_cont_lv = np.clip(z_id_lv, -1.5, 1.5)
    z_jmp_lv = np.sign(z_id_lv) * np.maximum(np.abs(z_id_lv) - 1.5, 0.0)

    cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # F13: LOW-TURNOVER RECTIFIED OI-BUILD / OI-UNWIND PHYSICS
    # =========================================================================
    oi_pos = np.maximum(oi_d42, 0.0)
    oi_neg = np.maximum(-oi_d42, 0.0)
    cands['F13_oi_pos_z_e84'] = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, z_id_ew * oi_pos, 0.0), oi_avail, 84), alive)
    cands['F13_oi_neg_z_e84'] = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, z_id_ew * oi_neg, 0.0), oi_avail, 84), alive)
    rk_oi_neg = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, z_id_ew * oi_neg, 0.0), oi_avail, 84), alive).astype(np.float64)
    rk_oi_pos = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, z_id_ew * oi_pos, 0.0), oi_avail, 84), alive).astype(np.float64)
    cands['F13_oi_unwind_m_build_e84'] = odd_rank_vec(rk_oi_neg - rk_oi_pos, alive)
    cands['F13_oi_qv_div_e84'] = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, z_id_ew * (oi_d42 - 0.5 * qv_z), 0.0), oi_avail, 84), alive)
    cands['F13_oi_pos_jump_e84'] = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, z_jmp * oi_pos, 0.0), oi_avail, 84), alive)
    cands['F13_oi_pos_id42_e42'] = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, xo[:, :, 12] * oi_pos, 0.0), oi_avail, 42), alive)
    cands['F13_oi_neg_id42_e42'] = odd_rank_vec(ewma_masked_causal(np.where(oi_avail, xo[:, :, 12] * oi_neg, 0.0), oi_avail, 42), alive)

    # =========================================================================
    # F14: CALM-LEADER RESIDUAL, CARRY-ORTH TREND, VOFV DRIFT & JENSEN TAIL
    # =========================================================================
    # 14a. Inverse-Vol Calm-Leader Residual Smooth-minus-Jump & Amihud-orth
    ls_lv = np.where(alive, np.log((ewma_causal(np.maximum(z_cont_lv, 0.0) ** 2, 168) + 0.05) / (ewma_causal(np.maximum(-z_cont_lv, 0.0) ** 2, 168) + 0.05)), 0.0)
    ja_lv = np.where(alive, ewma_causal(np.maximum(z_jmp_lv, 0.0) ** 2 - np.maximum(-z_jmp_lv, 0.0) ** 2, 168) / (ewma_causal(z_id_lv * z_id_lv, 168) + 0.1), 0.0)
    cands['F14_lv_smooth_m_jmp_168'] = odd_rank_vec(odd_rank_vec(ls_lv, alive).astype(np.float64) - odd_rank_vec(ja_lv, alive).astype(np.float64), alive)
    inv_qv = np.exp(-0.5 * np.clip(qv_z, -3.0, 3.0))
    ami_lv = np.where(alive, np.log((ewma_causal(inv_qv * np.maximum(z_id_lv, 0.0), 168) + 0.05) / (ewma_causal(inv_qv * np.maximum(-z_id_lv, 0.0), 168) + 0.05)), 0.0)
    cands['F14_lv_amihud168_orth'] = odd_rank_vec(_ortho_xs(ami_lv, ewma_causal(z_id_lv, 168), alive), alive)

    # 14b. Carry-Orthogonalized Slow Trend & Momentum-Orthogonalized Carry (Value-Momentum decoupling!)
    prem_fip = ewma_causal(np.where(alive, np.tanh(prem_cur / (0.04 * v_ref)), 0.0), 168)
    cands['F14_trend252_orth_basis'] = odd_rank_vec(_ortho_xs(ewma_causal(z_id_ew, 252), prem_fip, alive), alive)
    cands['F14_carry168_orth_mom42'] = odd_rank_vec(_ortho_xs(_ortho_xs(prem_fip, beta_ew, alive), xo[:, :, 4], alive), alive)

    # 14c. Signed Vol-of-Vol Drift & Stealth Low-VofV Trend (vofv unused in V15 odd!)
    cands['F14_vofv_drift_168'] = odd_rank_vec(ewma_causal(z_id_ew * vofv, 168), alive)
    calm_vofv = ewma_causal(z_id_ew * np.exp(-np.clip(vofv, -1.0, 2.0)), 168)
    cands['F14_calm_vofv_orth_m42'] = odd_rank_vec(_ortho_xs(calm_vofv, xo[:, :, 4], alive), alive)

    # 14d. Jensen Concave Log-Return Residual (sign(z)*log(1+|z|) minus linear z -> pure tail-damping residual!)
    jensen_bar = np.sign(z_id_ew) * np.log1p(np.abs(z_id_ew)) - 0.55 * z_id_ew
    cands['F14_jensen_concave_84'] = odd_rank_vec(ewma_causal(jensen_bar, 84), alive)
    cands['F14_jensen_concave_168'] = odd_rank_vec(ewma_causal(jensen_bar, 168), alive)

    return cands


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    r3_odd16, r3_even16 = compute_v17_new_physics_panels(b16)

    c16 = compute_round4_candidates(b16)
    c60 = compute_round4_candidates(b60)
    names = list(c16.keys())
    print(f'Computed {len(names)} Round 4 candidates in {time.perf_counter()-t0:.1f}s', flush=True)

    # 1. Exact invariant verification BEFORE any alpha evaluation
    def _panel_fn(b: CryptoMarketBundle):
        od = compute_round4_candidates(b)
        return np.stack([od[k] for k in names], axis=-1), np.zeros((b.alive.shape[0], b.alive.shape[1], 1), dtype=np.float32)

    b_nb_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nb_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3500])

    invs = {
        'u16': verify_panel_invariants(_panel_fn, b16, cut=6500, seed=4101),
        'u60_slice': verify_panel_invariants(_panel_fn, b60_s, cut=1800, seed=4102),
        'noBTC_ref': verify_panel_invariants(_panel_fn, b_nb_ref, cut=6500, seed=4103),
        'noBTC_none': verify_panel_invariants(_panel_fn, b_nb_none, cut=6500, seed=4104),
    }
    print('\n=== ROUND 4 INVARIANT VERIFICATION ===')
    for lbl, iv in invs.items():
        print(f"  {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
        assert iv['all_pass'], (lbl, iv)

    # 2. STRICT PRE-2024 TRAIN-ONLY MECHANICAL GATE
    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    print('\n=== PHASE A: STRICT PRE-2024 TRAIN-ONLY GATE (<= 2023-12-31) ===')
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
        m16_22 = eval_window_sharpe_fast(b16, sgn * w16_p, start='2022-01-01', end=TRAIN_END)
        m60_22 = eval_window_sharpe_fast(b60, sgn * w60_p, start='2022-01-01', end=TRAIN_END)
        sf = (sgn * c16[k])[tr_m][al_tr].astype(np.float64)
        mc_v15 = max((abs(float(np.corrcoef(sf, v15_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                      for ch in range(v15_odd16.shape[-1]) if np.std(v15_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        mc_r3 = max((abs(float(np.corrcoef(sf, r3_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(r3_odd16.shape[-1]) if np.std(r3_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0

        g_a = (m16['sr_1x'] > 0.25 and m60['sr_1x'] > 0.25 and m16['sr_2x'] > 0.0 and m60['sr_2x'] > 0.0 and y16 >= 2 and y60 >= 2 and mc_v15 < 0.78)
        g_b = (not g_a) and (m60['sr_1x'] >= 0.60 and m60['sr_2x'] >= 0.30 and y60 == 3 and m16['sr_1x'] > -0.35 and mc_v15 < 0.60)
        g_c = (not g_a and not g_b) and ('_oi_' in k and m16_22['sr_1x'] > 0.45 and m60_22['sr_1x'] > 0.20 and m16_22['sr_2x'] > 0.20 and m60_22['sr_2x'] > 0.0 and mc_v15 < 0.35)
        tier = 'A' if g_a else ('B' if g_b else ('C_OI' if g_c else ''))
        all_tr_meta[k] = {
            'locked_sign': int(sgn), 'tier': tier,
            'tr16': m16, 'tr60': m60, 'tr16_22': m16_22, 'tr60_22': m60_22,
            'y16': y16, 'y60': y60, 'trV15': round(mc_v15, 3), 'trR3': round(mc_r3, 3),
        }
        print(
            f"  [{tier:4s}] {k:27s} ({int(sgn):+d}) | tr16={m16['sr_1x']:+.2f}/{m16['sr_2x']:+.2f}(y{y16}) "
            f"| tr60={m60['sr_1x']:+.2f}/{m60['sr_2x']:+.2f}(y{y60}) | trV15={mc_v15:.2f} trR3={mc_r3:.2f}"
        )
        if tier:
            passed.append((tier, k, sgn, mc_v15, mc_r3))

    # 3. UNTOUCHED OOS VERIFICATION OF ALL TRAIN-PASSED CANDIDATES
    print(f'\n=== PHASE B: UNTOUCHED OOS VERIFICATION OF ALL {len(passed)} TRAIN-PASSED CANDIDATES ===')
    oos_res = {}
    for tier, k, sgn, mc_v15, mc_r3 in passed:
        ev = eval_feature_full(b16, b60, sgn * c16[k], sgn * c60[k], v16_rets_1x, v15_odd16)
        ev['train_meta'] = all_tr_meta[k]
        oos_res[k] = ev
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c = ev['v16_oos_return_corr']
        bd = ev['blend_with_v16_fam1']
        print(
            f"  [{tier:4s}] {k:27s} ({int(sgn):+d}) | u16 0x/1x/2x/3x={p16['sr_0x']:+.2f}/{p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f}/{p16['sr_3x']:+.2f} "
            f"BE={p16['be_x']:.1f}x TO={p16['to_yr']:.0f}x Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} | cF1={c['V16_Fam1']:+.2f} cF2={c['V16_Fam2']:+.2f} trR3={mc_r3:.2f} | dSR={bd['delta_sr_1x']:+.3f}"
        )

    # 4. FULL V7-TO-V16 GRAND APEX MULTI-ENSEMBLE DIVERSIFICATION AUDIT
    print('\n=== PHASE C: FULL V7-TO-V16 GRAND APEX ENSEMBLE DIVERSIFICATION AUDIT ===')
    v16_dir = NEXT_CKPT_ROOT / 'v16'
    ens_ckpts = [
        ('V16_Fam1', 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('V16_WtEns_48S_InvCorrDD', 'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake_oos.npz', 'weights_4h'),
        ('V13toV16_PureNext_Apex', 'V13toV16_PureNext_OrthoPhysics_Apex_oos.npz', 'weights_4h'),
        ('V7toV16_PreReg_AllInc_40F', 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz', 'weights_4h'),
        ('V7toV16_Hier2L_Bal_8p5', 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
        ('V7toV16_Stag12_Bal_8p5', 'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5_oos.npz', 'weights_4h'),
    ]
    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    nb7_sig = np.mean(r3_odd16[:, :, nb7_idx], axis=-1)
    st50_sig = 0.5 * np.mean(r3_odd16[:, :, :4], axis=-1) + 0.5 * nb7_sig
    w_nb7 = signal_to_c0_weights(b16, nb7_sig)
    w_st50 = signal_to_c0_weights(b16, st50_sig)
    r_nb7 = portfolio_1x_oos_returns(b16, w_nb7)
    r_st50 = portfolio_1x_oos_returns(b16, w_st50)

    ens_audit = {}
    for ename, fname, key in ens_ckpts:
        p = v16_dir / fname
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            we = np.asarray(z[key], dtype=np.float32)
        re = portfolio_1x_oos_returns(b16, we)
        me = eval_crypto_weight_matrix(b16, we)
        c_nb7 = round(float(np.corrcoef(re, r_nb7)[0, 1]), 4)
        c_st50 = round(float(np.corrcoef(re, r_st50)[0, 1]), 4)
        # Causal 85/15 weight-space blend scaled by fixed vol-envelope factor (ann_vol_ens / 14% * 0.85 -> actually use fixed 0.35 for ~5-8% vol ensembles!)
        # Keep strictly fixed scale = 0.30 (zero OOS peeking!)
        wb_nb7 = (0.85 * we + 0.15 * 0.35 * w_nb7).astype(np.float32)
        wb_st50 = (0.85 * we + 0.15 * 0.35 * w_st50).astype(np.float32)
        mb_nb7 = eval_crypto_weight_matrix(b16, wb_nb7)
        mb_st50 = eval_crypto_weight_matrix(b16, wb_st50)
        ens_audit[ename] = {
            'base_1x': me['cost1']['sharpe_4h'], 'base_2x': me['cost2']['sharpe_4h'],
            'base_mdd': me['cost1']['mdd_pct'], 'base_ja': me['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'corr_NonBas7': c_nb7, 'corr_Static50': c_st50,
            'blend_NB7_1x': mb_nb7['cost1']['sharpe_4h'], 'blend_NB7_2x': mb_nb7['cost2']['sharpe_4h'],
            'blend_NB7_mdd': mb_nb7['cost1']['mdd_pct'], 'blend_NB7_ja': mb_nb7['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'blend_St50_1x': mb_st50['cost1']['sharpe_4h'], 'blend_St50_2x': mb_st50['cost2']['sharpe_4h'],
            'blend_St50_mdd': mb_st50['cost1']['mdd_pct'], 'blend_St50_ja': mb_st50['subperiods_6']['26JulAug']['sharpe_4h_1x'],
        }
        print(
            f"  {ename:26s} | Base 1x/2x={me['cost1']['sharpe_4h']:+.2f}/{me['cost2']['sharpe_4h']:+.2f} MDD={me['cost1']['mdd_pct']:+.2f}% JA={me['subperiods_6']['26JulAug']['sharpe_4h_1x']:+.2f} "
            f"| corr(NB7/St50)={c_nb7:+.2f}/{c_st50:+.2f} "
            f"| +15% NB7: 1x={mb_nb7['cost1']['sharpe_4h']:+.2f} 2x={mb_nb7['cost2']['sharpe_4h']:+.2f} MDD={mb_nb7['cost1']['mdd_pct']:+.2f}% JA={mb_nb7['subperiods_6']['26JulAug']['sharpe_4h_1x']:+.2f} "
            f"| +15% St50: 1x={mb_st50['cost1']['sharpe_4h']:+.2f} 2x={mb_st50['cost2']['sharpe_4h']:+.2f} MDD={mb_st50['cost1']['mdd_pct']:+.2f}% JA={mb_st50['subperiods_6']['26JulAug']['sharpe_4h_1x']:+.2f}"
        )

    (out_dir / 'round4_raw_scan.json').write_text(json.dumps({
        'invariants': invs,
        'all_train_meta': all_tr_meta,
        'train_passed_oos': oos_res,
        'grand_apex_ensemble_audit': ens_audit,
    }, indent=2))
    print(f'\nSaved round4_raw_scan.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

"""Round 7 Deep Head-to-Head, Lag-Decay, Marginal Bootstrap & Spectral Gate Audit.

Strictly evaluates all 7 Train-locked Round 7 spectral laws (ZERO OOS selection!) against their
exact V17_R4 EW-beta counterparts, builds Train-locked spectral composites (`R7_Spec_NonBas5`,
`R7_Spec_GateA5`, `R7_Spec_All7`, `V17_NB7_plus_R7NB5`, `V17_R4_plus_R7Spec`), runs:
  1. Direct Pairwise Head-to-Head: EW-Beta (V17_R4) vs ZCA / Graph-Laplacian / Centrality (Train + OOS, u16 + u60).
  2. Standalone composites at reb=24h and reb=48h across u16 and u60, plus +24h/+48h execution lag-decay.
  3. Paired 42-bar Block Bootstrap (B=2000) testing marginal lift over V17_R4_NonBas7, V17_R4_13Law,
     and all 6 Grand Apex V7-V16 ensembles (including Hier2L + NonBas7).
  4. Sign-Even Regime Gate Head-to-Head: E7_eig_entropy vs existing v17_e_pc1_absorb (ch 37).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, eval_crypto_weight_matrix
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round7_spectral import (
    compute_round7_spectral_candidates,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    portfolio_1x_oos_returns,
    signal_to_c0_weights,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.run_round3_benchmark import (
    _pack_m,
    _paired_block_bootstrap_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    V17_NEW_EVEN_NAMES,
    V17_NEW_ODD_NAMES,
    compute_v17_new_physics_panels,
)


def _eval_sig(bundle, sig: np.ndarray, *, reb: int = 6, lag_bars: int = 0) -> dict:
    if lag_bars > 0:
        s_use = np.zeros_like(sig)
        s_use[lag_bars:] = sig[:-lag_bars]
    else:
        s_use = sig
    ema = min(0.28 * (reb / 6.0), 0.75)
    w = signal_to_c0_weights(bundle, s_use, rebalance_bars=reb, ema_alpha=ema)
    m = eval_crypto_weight_matrix(bundle, w)
    out = _pack_m(m)
    out['ret_1x'] = portfolio_1x_oos_returns(bundle, w)
    out['weights'] = w
    return out


def _eval_train_sig(bundle, sig: np.ndarray, *, reb: int = 6) -> dict:
    w = signal_to_c0_weights(bundle, sig, start=TRAIN_START, end=TRAIN_END, rebalance_bars=reb)
    return eval_window_sharpe_fast(bundle, w, start=TRAIN_START, end=TRAIN_END)


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ('ret_1x', 'weights')}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    rep7 = json.loads((out_dir / 'ROUND_7_REPORT.json').read_text())
    tr_meta = rep7['all_train_meta']

    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    r4_odd16, r4_ev16 = compute_v17_new_physics_panels(b16)
    r4_odd60, r4_ev60 = compute_v17_new_physics_panels(b60)
    od16, ev16 = compute_round7_spectral_candidates(b16)
    od60, ev60 = compute_round7_spectral_candidates(b60)

    # Apply strictly Train-locked signs from Phase A
    r7_signed16 = {k: float(tr_meta[k]['locked_sign']) * od16[k] for k in od16}
    r7_signed60 = {k: float(tr_meta[k]['locked_sign']) * od60[k] for k in od60}

    # 1. DIRECT PAIRWISE HEAD-TO-HEAD: EW-Beta (V17_R4) vs Spectral (R7)
    r4_idx = {name: i for i, name in enumerate(V17_NEW_ODD_NAMES)}
    pairs = [
        ('v17_basis_fip168_bneut', 'F16_cent_neut_basis168'),
        ('v17_basis_fip168_bneut', 'F18_lap_basis_fip_168'),
        ('v17_wyckoff_ami_qv_om42', 'F17_zca_wyckoff_168_om42'),
        ('v17_core_minus_es_168', 'F17_zca_core_m_es_168'),
        ('v17_jensen_concave_168', 'F17_zca_jensen_168_om42'),
        ('v17_jensen_concave_168', 'F18_lap_hp_jensen_168'),
        ('v17_smooth_minus_jump84', 'F18_lap_hp_smj_84'),
    ]
    print('=== 1. HEAD-TO-HEAD: V17_R4 (EW-Beta) vs ROUND 7 SPECTRAL (Train + OOS, u16 + u60) ===')
    h2h_rows = []
    for base_name, spec_name in pairs:
        bi = r4_idx[base_name]
        b_tr16 = _eval_train_sig(b16, r4_odd16[:, :, bi])
        b_tr60 = _eval_train_sig(b60, r4_odd60[:, :, bi])
        s_tr16 = _eval_train_sig(b16, r7_signed16[spec_name])
        s_tr60 = _eval_train_sig(b60, r7_signed60[spec_name])

        b_o16 = _eval_sig(b16, r4_odd16[:, :, bi])
        b_o60 = _eval_sig(b60, r4_odd60[:, :, bi])
        s_o16 = _eval_sig(b16, r7_signed16[spec_name])
        s_o60 = _eval_sig(b60, r7_signed60[spec_name])
        ret_corr_16 = round(float(np.corrcoef(b_o16['ret_1x'], s_o16['ret_1x'])[0, 1]), 3)
        ret_corr_60 = round(float(np.corrcoef(b_o60['ret_1x'], s_o60['ret_1x'])[0, 1]), 3)

        # 50/50 blend of base + spectral
        m_o16 = _eval_sig(b16, 0.5 * r4_odd16[:, :, bi] + 0.5 * r7_signed16[spec_name])
        m_o60 = _eval_sig(b60, 0.5 * r4_odd60[:, :, bi] + 0.5 * r7_signed60[spec_name])
        row = {
            'base': base_name,
            'spectral': spec_name,
            'tier': tr_meta[spec_name]['tier'],
            'tr16_base_vs_spec': [b_tr16['sr_1x'], s_tr16['sr_1x']],
            'tr60_base_vs_spec': [b_tr60['sr_1x'], s_tr60['sr_1x']],
            'oos16_1x_base_spec_5050': [b_o16['sr_1x'], s_o16['sr_1x'], m_o16['sr_1x']],
            'oos16_2x_base_spec_5050': [b_o16['sr_2x'], s_o16['sr_2x'], m_o16['sr_2x']],
            'oos60_1x_base_spec_5050': [b_o60['sr_1x'], s_o60['sr_1x'], m_o60['sr_1x']],
            'oos60_2x_base_spec_5050': [b_o60['sr_2x'], s_o60['sr_2x'], m_o60['sr_2x']],
            'oos_ret_corr_u16': ret_corr_16,
            'oos_ret_corr_u60': ret_corr_60,
        }
        h2h_rows.append(row)
        print(
            f"  {base_name:24s} vs {spec_name:24s} | "
            f"TR16 {b_tr16['sr_1x']:+.2f}->{s_tr16['sr_1x']:+.2f} TR60 {b_tr60['sr_1x']:+.2f}->{s_tr60['sr_1x']:+.2f} | "
            f"OOS16(1x) {b_o16['sr_1x']:+.2f} / {s_o16['sr_1x']:+.2f} / 50:50={m_o16['sr_1x']:+.2f} | "
            f"OOS60(1x) {b_o60['sr_1x']:+.2f} / {s_o60['sr_1x']:+.2f} / 50:50={m_o60['sr_1x']:+.2f} | "
            f"rCorr16={ret_corr_16:.2f} rCorr60={ret_corr_60:.2f}"
        )

    # 2. STRICTLY TRAIN-LOCKED COMPOSITES (ZERO OOS SELECTION!)
    nb7_idx = [4, 5, 6, 7, 9, 10, 11]  # V17_R4 Non-Basis 7
    r7_all7_names = [k for k in od16 if tr_meta[k]['tier'] in ('A', 'B')]
    r7_gateA5_names = [k for k in od16 if tr_meta[k]['tier'] == 'A']
    r7_nb5_names = [k for k in r7_all7_names if 'basis' not in k]
    r7_nb_gateA3_names = [k for k in r7_gateA5_names if 'basis' not in k]

    sigs16 = {
        'V17_R4_13Law': np.mean(r4_odd16, axis=-1),
        'V17_R4_NonBas7': np.mean(r4_odd16[:, :, nb7_idx], axis=-1),
        'R7_Spec_GateA5': np.mean([r7_signed16[k] for k in r7_gateA5_names], axis=0),
        'R7_Spec_All7': np.mean([r7_signed16[k] for k in r7_all7_names], axis=0),
        'R7_Spec_NonBas5': np.mean([r7_signed16[k] for k in r7_nb5_names], axis=0),
        'R7_Spec_NonBas_GateA3': np.mean([r7_signed16[k] for k in r7_nb_gateA3_names], axis=0),
    }
    sigs16['V17_R4_plus_R7All7_5050'] = 0.5 * sigs16['V17_R4_13Law'] + 0.5 * sigs16['R7_Spec_All7']
    sigs16['V17_NB7_plus_R7NB5_5050'] = 0.5 * sigs16['V17_R4_NonBas7'] + 0.5 * sigs16['R7_Spec_NonBas5']
    sigs16['V17_NB7_plus_R7NB3A_5050'] = 0.5 * sigs16['V17_R4_NonBas7'] + 0.5 * sigs16['R7_Spec_NonBas_GateA3']

    sigs60 = {
        'V17_R4_13Law': np.mean(r4_odd60, axis=-1),
        'V17_R4_NonBas7': np.mean(r4_odd60[:, :, nb7_idx], axis=-1),
        'R7_Spec_GateA5': np.mean([r7_signed60[k] for k in r7_gateA5_names], axis=0),
        'R7_Spec_All7': np.mean([r7_signed60[k] for k in r7_all7_names], axis=0),
        'R7_Spec_NonBas5': np.mean([r7_signed60[k] for k in r7_nb5_names], axis=0),
        'R7_Spec_NonBas_GateA3': np.mean([r7_signed60[k] for k in r7_nb_gateA3_names], axis=0),
    }
    sigs60['V17_R4_plus_R7All7_5050'] = 0.5 * sigs60['V17_R4_13Law'] + 0.5 * sigs60['R7_Spec_All7']
    sigs60['V17_NB7_plus_R7NB5_5050'] = 0.5 * sigs60['V17_R4_NonBas7'] + 0.5 * sigs60['R7_Spec_NonBas5']
    sigs60['V17_NB7_plus_R7NB3A_5050'] = 0.5 * sigs60['V17_R4_NonBas7'] + 0.5 * sigs60['R7_Spec_NonBas_GateA3']

    print('\n=== 2. TRAIN-LOCKED COMPOSITES (u16 & u60, reb=24h & reb=48h, +24h/+48h Lag Retention) ===')
    comp_res = {}
    eval_cache_16 = {}
    eval_cache_60 = {}
    for name in sigs16:
        tr16 = _eval_train_sig(b16, sigs16[name], reb=6)
        tr60 = _eval_train_sig(b60, sigs60[name], reb=6)
        e16_24 = _eval_sig(b16, sigs16[name], reb=6, lag_bars=0)
        e60_24 = _eval_sig(b60, sigs60[name], reb=6, lag_bars=0)
        e16_48 = _eval_sig(b16, sigs16[name], reb=12, lag_bars=0)
        e60_48 = _eval_sig(b60, sigs60[name], reb=12, lag_bars=0)
        e16_l24 = _eval_sig(b16, sigs16[name], reb=6, lag_bars=6)
        e16_l48 = _eval_sig(b16, sigs16[name], reb=6, lag_bars=12)
        ret24 = round(e16_l24['sr_0x'] / max(e16_24['sr_0x'], 1e-6), 3)
        ret48 = round(e16_l48['sr_0x'] / max(e16_24['sr_0x'], 1e-6), 3)
        c_f1 = round(float(np.corrcoef(e16_24['ret_1x'], v16_rets_1x['V16_Fam1'])[0, 1]), 3)
        c_f2 = round(float(np.corrcoef(e16_24['ret_1x'], v16_rets_1x['V16_Fam2'])[0, 1]), 3)
        eval_cache_16[name] = e16_24
        eval_cache_60[name] = e60_24
        comp_res[name] = {
            'train_u16': tr16,
            'train_u60': tr60,
            'u16_reb24h': _strip(e16_24),
            'u60_reb24h': _strip(e60_24),
            'u16_reb48h': _strip(e16_48),
            'u60_reb48h': _strip(e60_48),
            'lag24h_gross_ret': ret24,
            'lag48h_gross_ret': ret48,
            'corr_F1': c_f1,
            'corr_F2': c_f2,
        }
        print(
            f"  {name:25s} | TR16/60={tr16['sr_1x']:+.2f}/{tr60['sr_1x']:+.2f} | "
            f"u16(24h)={e16_24['sr_1x']:+.2f}/{e16_24['sr_2x']:+.2f}/{e16_24['sr_3x']:+.2f} MDD={e16_24['mdd_pct']:+.2f}% JA={e16_24['julaug_sr']:+.2f} | "
            f"u60(24h)={e60_24['sr_1x']:+.2f}/{e60_24['sr_2x']:+.2f} | "
            f"u16/60(48h)={e16_48['sr_1x']:+.2f}/{e60_48['sr_1x']:+.2f} | lag24/48={ret24*100:.0f}%/{ret48*100:.0f}% | cF1={c_f1:+.2f}"
        )

    # 3. PAIRED 42-BAR BLOCK BOOTSTRAP (B=2000): MARGINAL LIFT OF SPECTRAL OVER V17_R4 & GRAND APEX
    print('\n=== 3. PAIRED 42-BAR BLOCK BOOTSTRAP (B=2000): MARGINAL SPECTRAL LIFT ===')
    boot_tests = {}
    # 3a. Standalone upgrade tests (u16 & u60)
    for tag, cand, base, cache in [
        ('u16: NB7+R7NB5 vs NB7', 'V17_NB7_plus_R7NB5_5050', 'V17_R4_NonBas7', eval_cache_16),
        ('u60: NB7+R7NB5 vs NB7', 'V17_NB7_plus_R7NB5_5050', 'V17_R4_NonBas7', eval_cache_60),
        ('u16: R4+R7All7 vs R4', 'V17_R4_plus_R7All7_5050', 'V17_R4_13Law', eval_cache_16),
        ('u60: R4+R7All7 vs R4', 'V17_R4_plus_R7All7_5050', 'V17_R4_13Law', eval_cache_60),
        ('u16: R7_Spec_NonBas5 vs NB7', 'R7_Spec_NonBas5', 'V17_R4_NonBas7', eval_cache_16),
        ('u60: R7_Spec_NonBas5 vs NB7', 'R7_Spec_NonBas5', 'V17_R4_NonBas7', eval_cache_60),
    ]:
        bt = _paired_block_bootstrap_delta(cache[cand]['ret_1x'], cache[base]['ret_1x'], block_len=42, n_boot=2000, seed=7701)
        corr_cb = round(float(np.corrcoef(cache[cand]['ret_1x'], cache[base]['ret_1x'])[0, 1]), 3)
        bt['corr'] = corr_cb
        boot_tests[tag] = bt
        print(
            f"  {tag:30s} | dSR={bt['delta_sr_point']:+.3f} (P={bt['prob_blend_beats_sr']*100:.1f}%, CI=[{bt['delta_sr_ci95_lo']:+.3f},{bt['delta_sr_ci95_hi']:+.3f}]) | "
            f"P(MDD+)={bt['prob_blend_improves_mdd']*100:.1f}% | corr={corr_cb:.3f}"
        )

    # 3b. All 6 Grand Apex V7-V16 ensembles + 15% R7_Spec_NonBas5 & + 15% V17_NB7_plus_R7NB5_5050 vs +15% V17_R4_NonBas7
    grand_files = [
        ('V16_Fam1', 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('V16_WtEns_48S', 'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake_oos.npz', 'weights_4h'),
        ('V13toV16_PureNext', 'V13toV16_PureNext_OrthoPhysics_Apex_oos.npz', 'weights_4h'),
        ('V7toV16_PreReg_40F', 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz', 'weights_4h'),
        ('V7toV16_Hier2L_8p5', 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
        ('V7toV16_Stag12_8p5', 'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5_oos.npz', 'weights_4h'),
    ]
    print('\n=== 4. GRAND APEX 6-ENSEMBLE DIVERSIFICATION SWEEP (+15% vol-matched 0.35x: NB7 vs R7_Spec_NB5 vs NB7+R7NB5) ===')
    grand_sweep = {}
    w_nb7 = eval_cache_16['V17_R4_NonBas7']['weights']
    w_r7nb5 = eval_cache_16['R7_Spec_NonBas5']['weights']
    w_combo = eval_cache_16['V17_NB7_plus_R7NB5_5050']['weights']
    r_r7nb5 = eval_cache_16['R7_Spec_NonBas5']['ret_1x']
    r_combo = eval_cache_16['V17_NB7_plus_R7NB5_5050']['ret_1x']

    for gname, fname, key in grand_files:
        with np.load(NEXT_CKPT_ROOT / 'v16' / fname, allow_pickle=False) as z:
            wg = np.asarray(z[key], dtype=np.float32)
        mg = _pack_m(eval_crypto_weight_matrix(b16, wg))
        rg = portfolio_1x_oos_returns(b16, wg)

        w_g_nb7 = (0.85 * wg + 0.15 * 0.35 * w_nb7).astype(np.float32)
        w_g_r7 = (0.85 * wg + 0.15 * 0.35 * w_r7nb5).astype(np.float32)
        w_g_cb = (0.85 * wg + 0.15 * 0.35 * w_combo).astype(np.float32)
        m_g_nb7 = _pack_m(eval_crypto_weight_matrix(b16, w_g_nb7))
        m_g_r7 = _pack_m(eval_crypto_weight_matrix(b16, w_g_r7))
        m_g_cb = _pack_m(eval_crypto_weight_matrix(b16, w_g_cb))
        r_g_nb7 = portfolio_1x_oos_returns(b16, w_g_nb7)
        r_g_r7 = portfolio_1x_oos_returns(b16, w_g_r7)
        r_g_cb = portfolio_1x_oos_returns(b16, w_g_cb)

        bt_r7_vs_g = _paired_block_bootstrap_delta(r_g_r7, rg, block_len=42, n_boot=2000, seed=7710)
        bt_cb_vs_g = _paired_block_bootstrap_delta(r_g_cb, rg, block_len=42, n_boot=2000, seed=7711)
        bt_cb_vs_nb7 = _paired_block_bootstrap_delta(r_g_cb, r_g_nb7, block_len=42, n_boot=2000, seed=7712)
        c_g_r7 = round(float(np.corrcoef(rg, r_r7nb5)[0, 1]), 3)
        c_g_cb = round(float(np.corrcoef(rg, r_combo)[0, 1]), 3)

        grand_sweep[gname] = {
            'base': mg,
            'plus15_nb7': m_g_nb7,
            'plus15_r7nb5': m_g_r7,
            'plus15_nb7_r7nb5': m_g_cb,
            'corr_r7nb5': c_g_r7,
            'corr_combo': c_g_cb,
            'boot_r7_vs_base': bt_r7_vs_g,
            'boot_combo_vs_base': bt_cb_vs_g,
            'boot_combo_vs_nb7': bt_cb_vs_nb7,
        }
        print(
            f"  {gname:18s} | Base={mg['sr_1x']:+.2f}/{mg['sr_2x']:+.2f} MDD={mg['mdd_pct']:+.2f}% | "
            f"+NB7={m_g_nb7['sr_1x']:+.2f}/{m_g_nb7['sr_2x']:+.2f} | "
            f"+R7NB5={m_g_r7['sr_1x']:+.2f}/{m_g_r7['sr_2x']:+.2f} (c={c_g_r7:+.2f}, P={bt_r7_vs_g['prob_blend_beats_sr']*100:.1f}%) | "
            f"+Combo={m_g_cb['sr_1x']:+.2f}/{m_g_cb['sr_2x']:+.2f} MDD={m_g_cb['mdd_pct']:+.2f}% JA={m_g_cb['julaug_sr']:+.2f} "
            f"(vsBase P={bt_cb_vs_g['prob_blend_beats_sr']*100:.1f}%, vsNB7 dSR={bt_cb_vs_nb7['delta_sr_point']:+.3f} P={bt_cb_vs_nb7['prob_blend_beats_sr']*100:.1f}%)"
        )

    # 5. SIGN-EVEN GATE COMPARISON: E7_eig_entropy vs v17_e_pc1_absorb (ch 37) on Train + OOS
    print('\n=== 5. SIGN-EVEN GATE COMPARISON: E7_eig_entropy vs v17_e_pc1_absorb (ch 37) ===')
    ts = b16.timestamps
    tix = np.flatnonzero((ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END)))
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    v15_odd16 = get_v15_odd_panel(b16)
    r_bas_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, -v15_odd16[:, :, 40], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    r_mom_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, v15_odd16[:, :, 16], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    r_nb7_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, sigs16['V17_R4_NonBas7'], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    r_nb7_oos = eval_cache_16['V17_R4_NonBas7']['ret_1x']

    def _sr(a):
        sd = float(np.std(a, ddof=1))
        return round(float(np.mean(a) / sd * math.sqrt(float(BARS_PER_YEAR))), 3) if sd > 1e-12 else 0.0

    gate_panels = {
        'v17_e_pc1_absorb (ch37)': r4_ev16[:, :, 0],
        'E7_eig_entropy': ev16['E7_eig_entropy'],
        'E7_cent_dispersion': ev16['E7_cent_dispersion'],
    }
    # Check correlation between scalar gate time series
    gate_ts_tr = {}
    gate_ts_oos = {}
    gate_cmp = {}
    for gname, garr in gate_panels.items():
        e64 = garr.astype(np.float64)
        al_tp = b16.alive[np.maximum(tix - 1, 0)].astype(np.float64)
        gt = (e64[np.maximum(tix - 1, 0)] * al_tp).sum(axis=1) / np.maximum(al_tp.sum(axis=1), 1.0)
        al_op = b16.alive[np.maximum(oix - 1, 0)].astype(np.float64)
        go = (e64[np.maximum(oix - 1, 0)] * al_op).sum(axis=1) / np.maximum(al_op.sum(axis=1), 1.0)
        gate_ts_tr[gname] = gt
        gate_ts_oos[gname] = go
        qt1, qt2 = np.quantile(gt, [1/3, 2/3])
        qo1, qo2 = np.quantile(go, [1/3, 2/3])
        d = {
            'tr_mom_lo_hi': [_sr(r_mom_tr[gt <= qt1]), _sr(r_mom_tr[gt >= qt2])],
            'tr_bas_lo_hi': [_sr(r_bas_tr[gt <= qt1]), _sr(r_bas_tr[gt >= qt2])],
            'tr_nb7_lo_hi': [_sr(r_nb7_tr[gt <= qt1]), _sr(r_nb7_tr[gt >= qt2])],
            'oos_f1_lo_hi': [_sr(v16_rets_1x['V16_Fam1'][go <= qo1]), _sr(v16_rets_1x['V16_Fam1'][go >= qo2])],
            'oos_f2_lo_hi': [_sr(v16_rets_1x['V16_Fam2'][go <= qo1]), _sr(v16_rets_1x['V16_Fam2'][go >= qo2])],
            'oos_nb7_lo_hi': [_sr(r_nb7_oos[go <= qo1]), _sr(r_nb7_oos[go >= qo2])],
        }
        gate_cmp[gname] = d
        print(
            f"  {gname:24s} | TR Bas={d['tr_bas_lo_hi']} NB7={d['tr_nb7_lo_hi']} | "
            f"OOS F1={d['oos_f1_lo_hi']} F2={d['oos_f2_lo_hi']} (spread={d['oos_f2_lo_hi'][1]-d['oos_f2_lo_hi'][0]:+.2f}) NB7={d['oos_nb7_lo_hi']}"
        )

    c_pc1_ent_tr = round(float(np.corrcoef(gate_ts_tr['v17_e_pc1_absorb (ch37)'], gate_ts_tr['E7_eig_entropy'])[0, 1]), 3)
    c_pc1_ent_oos = round(float(np.corrcoef(gate_ts_oos['v17_e_pc1_absorb (ch37)'], gate_ts_oos['E7_eig_entropy'])[0, 1]), 3)
    c_pc1_cd_tr = round(float(np.corrcoef(gate_ts_tr['v17_e_pc1_absorb (ch37)'], gate_ts_tr['E7_cent_dispersion'])[0, 1]), 3)
    c_pc1_cd_oos = round(float(np.corrcoef(gate_ts_oos['v17_e_pc1_absorb (ch37)'], gate_ts_oos['E7_cent_dispersion'])[0, 1]), 3)
    print(f"  Gate Corrs vs pc1_absorb: E7_eig_entropy TR={c_pc1_ent_tr:+.3f} OOS={c_pc1_ent_oos:+.3f} | E7_cent_dispersion TR={c_pc1_cd_tr:+.3f} OOS={c_pc1_cd_oos:+.3f}")

    # Save enriched benchmark JSON
    out = {
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'head_to_head_ew_vs_spectral': h2h_rows,
        'composites': comp_res,
        'marginal_bootstrap_standalone': boot_tests,
        'grand_apex_6ens_sweep': grand_sweep,
        'even_gate_comparison': gate_cmp,
        'even_gate_correlations': {
            'pc1_vs_eig_entropy_tr': c_pc1_ent_tr,
            'pc1_vs_eig_entropy_oos': c_pc1_ent_oos,
            'pc1_vs_cent_dispersion_tr': c_pc1_cd_tr,
            'pc1_vs_cent_dispersion_oos': c_pc1_cd_oos,
        },
    }
    (out_dir / 'ROUND_7_BENCHMARK.json').write_text(json.dumps(out, indent=2))
    print(f'\nWrote ROUND_7_BENCHMARK.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

"""Round 6 Cross-Frequency 1h -> 4h Intrabar Microstructure Physics Lab.

Uses ONLY the authorized frozen `<= 2026-09-01` hourly bundle
(`checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz`) aligned with exact `1.16e-10`
zero-lookahead block correspondence: 4h bar `k` == hourly bars `[4*k, 4*k+1, 4*k+2, 4*k+3]`.

Discovers intrabar microstructure physics fundamentally invisible to 4h close-to-close OHLCV:
  - 1h High-Frequency Realized Semi-Variance Skew & 1h Flash-Jump Asymmetry (4x higher sampling freq)
  - 1h Intrabar Candlestick Wick-Rejection Physics (`bot_wick - top_wick`, exact 0.00e+00 sign-odd!)
  - 1h Intrabar Late-vs-Early Momentum Acceleration (`(r2+r3) - (r0+r1)`)
  - 1h VWAP Anchor Displacement (`p_vwap_dev6h`, absent from 4h bundle!)
  - 1h Top-Trader Whale Size Skew (`k_ls_top_pos - k_ls_top_acc`, absent from 4h bundle!)
  - 1h Pre-Settlement Funding Pressure & 1h-Sampled Basis Intrabar Skew
  - 1h Intrabar Sign-EVEN Stress Gates (intrabar choppiness & 1h/4h realized-vol ratio)

Strict Anti-Overfit Protocol (Auditor 1 Guardrail):
  - All signs and selection are locked STRICTLY on pre-2024 TRAIN (`2021-03-01..2023-12-31`).
  - Untouched OOS (`2024-01-01..2026-08-31`) evaluates EVERY train-passed law honestly, checking
    orthogonality to V15, V16_Fam1..4, V17_NonBas7, and V7toV16_Hier2L_Bal_8p5!
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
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
    eval_ic_window,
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
    _ortho_xs,
    compute_v17_new_physics_panels,
)


def load_1h_arrays() -> dict[str, np.ndarray]:
    """Load frozen <= 2026-09-01 u16 1h bundle arrays."""
    p = NEXT_CKPT_ROOT / 'hourly_1h' / 'u16_binance_1h_bundle.npz'
    with np.load(p, allow_pickle=False) as z:
        return {
            'timestamps_ns': np.asarray(z['timestamps_ns']),
            'symbols': [str(s) for s in z['symbols'].tolist()],
            'alive': np.asarray(z['alive'], dtype=bool),
            'ret1': np.asarray(z['ret1'], dtype=np.float32),
            'vol_ref': np.asarray(z['vol_ref'], dtype=np.float32),
            'X_odd': np.asarray(z['X_odd'], dtype=np.float32),
            'X_even': np.asarray(z['X_even'], dtype=np.float32),
        }


def compute_1h_to_4h_physics(b4: CryptoMarketBundle, d1h: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute strictly causal 1h -> 4h aggregated intrabar microstructure features on 4h grid [T4, N].

    Exact causal correspondence verified to 1.16e-10: 4h bar `k` aggregates 1h bars `[4*k .. 4*k+3]`.
    All sign-odd signals flip cleanly under simultaneous sign flip of `(b4.X_odd, d1h['X_odd'], d1h['ret1'])`.
    """
    T4, N = b4.alive.shape
    T1 = d1h['ret1'].shape[0]
    assert T1 == 4 * T4, f'Expected T1 == 4*T4, got {T1} vs {4*T4}'
    alive4 = np.asarray(b4.alive, dtype=bool)
    xo4 = np.asarray(b4.X_odd, dtype=np.float64)
    v_ref4 = np.maximum(np.asarray(b4.vol_ref, dtype=np.float64), 0.005)

    # Reshape 1h arrays into [T4, 4, N] (strictly causal intrabar blocks <= bar k close!)
    al1 = d1h['alive'].reshape(T4, 4, N)
    r1h = np.where(al1, np.nan_to_num(d1h['ret1'].astype(np.float64), nan=0.0).reshape(T4, 4, N), 0.0)
    xo1 = np.nan_to_num(d1h['X_odd'].astype(np.float64), nan=0.0).reshape(T4, 4, N, -1)
    xe1 = np.nan_to_num(d1h['X_even'].astype(np.float64), nan=0.0).reshape(T4, 4, N, -1)

    # Compute 1h EW-market idiosyncratic sub-returns inside each 4h bar (0.00e+00 perm-equivariant & sign-odd!)
    # Use 4h causal EW beta (reconstructed strictly from b4.X_odd[0]) so beta is strictly sign-even!
    r4_rec = np.where(alive4, 2.0 * v_ref4 * np.arctanh(np.clip(xo4[:, :, 0], -0.999, 0.999)), 0.0)
    _, beta_ew4, _ = causal_ew_beta_and_resid(r4_rec, alive4, window=126)

    al1_f = al1.astype(np.float64)
    na1 = np.maximum(al1_f.sum(axis=2, keepdims=True), 1.0)
    r_ew_1h = (r1h * al1_f).sum(axis=2, keepdims=True) / na1  # [T4, 4, 1]
    r_id_1h = np.where(al1, r1h - beta_ew4[:, None, :] * r_ew_1h, 0.0)
    v_1h_scale = v_ref4[:, None, :] * 0.5  # sqrt(1/4) = 0.5
    z_1h = np.clip(np.where(al1, r_id_1h / v_1h_scale, 0.0), -4.5, 4.5)  # [T4, 4, N]

    odd_cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # 1. 1h HIGH-FREQUENCY REALIZED SEMI-VARIANCE & FLASH-JUMP ASYMMETRY
    # =========================================================================
    rv_up_1h = np.sum(np.maximum(z_1h, 0.0) ** 2, axis=1)   # [T4, N]
    rv_dn_1h = np.sum(np.maximum(-z_1h, 0.0) ** 2, axis=1)  # [T4, N]
    rv_tot_1h = rv_up_1h + rv_dn_1h

    z1_cont = np.clip(z_1h, -1.5, 1.5)
    z1_jmp = np.sign(z_1h) * np.maximum(np.abs(z_1h) - 1.5, 0.0)
    j_up_1h = np.sum(np.maximum(z1_jmp, 0.0) ** 2, axis=1)
    j_dn_1h = np.sum(np.maximum(-z1_jmp, 0.0) ** 2, axis=1)
    c_up_1h = np.sum(np.maximum(z1_cont, 0.0) ** 2, axis=1)
    c_dn_1h = np.sum(np.maximum(-z1_cont, 0.0) ** 2, axis=1)

    hf_rsj_84 = np.where(alive4, np.log((ewma_causal(rv_up_1h, 84) + 0.1) / (ewma_causal(rv_dn_1h, 84) + 0.1)), 0.0)
    hf_rsj_168 = np.where(alive4, np.log((ewma_causal(rv_up_1h, 168) + 0.1) / (ewma_causal(rv_dn_1h, 168) + 0.1)), 0.0)
    hf_jmp_84 = np.where(alive4, ewma_causal(j_up_1h - j_dn_1h, 84) / (ewma_causal(rv_tot_1h, 84) + 0.2), 0.0)
    hf_jmp_168 = np.where(alive4, ewma_causal(j_up_1h - j_dn_1h, 168) / (ewma_causal(rv_tot_1h, 168) + 0.2), 0.0)
    hf_sm_84 = np.where(alive4, np.log((ewma_causal(c_up_1h, 84) + 0.1) / (ewma_causal(c_dn_1h, 84) + 0.1)), 0.0)

    odd_cands['CF_1h_log_rsj_84'] = odd_rank_vec(_ortho_xs(hf_rsj_84, xo4[:, :, 4], alive4), alive4)
    odd_cands['CF_1h_log_rsj_168'] = odd_rank_vec(_ortho_xs(hf_rsj_168, xo4[:, :, 5], alive4), alive4)
    odd_cands['CF_1h_jump_asym_84'] = odd_rank_vec(hf_jmp_84, alive4)
    odd_cands['CF_1h_jump_asym_168'] = odd_rank_vec(hf_jmp_168, alive4)
    odd_cands['CF_1h_smooth_m_jmp_84'] = odd_rank_vec(
        odd_rank_vec(hf_sm_84, alive4).astype(np.float64) - odd_rank_vec(hf_jmp_84, alive4).astype(np.float64),
        alive4,
    )

    # =========================================================================
    # 2. INTRABAR CANDLESTICK WICK-REJECTION & LATE-VS-EARLY ACCELERATION
    # =========================================================================
    # Cumulative 1h idiosyncratic path inside each 4h bar: [0, p1, p2, p3, p4]
    p_cum = np.concatenate([np.zeros((T4, 1, N), dtype=np.float64), np.cumsum(r_id_1h, axis=1)], axis=1)  # [T4, 5, N]
    p_end = p_cum[:, 4, :]
    p_hi = np.max(p_cum, axis=1)
    p_lo = np.min(p_cum, axis=1)
    top_wick = np.maximum(p_hi - np.maximum(0.0, p_end), 0.0)
    bot_wick = np.maximum(np.minimum(0.0, p_end) - p_lo, 0.0)
    # Exact 0.00e+00 sign-odd: under r -> -r, top_wick <-> bot_wick!
    wick_bar = np.where(alive4, (bot_wick - top_wick) / v_ref4, 0.0)
    odd_cands['CF_1h_wick_rej_42'] = odd_rank_vec(ewma_causal(wick_bar, 42), alive4)
    odd_cands['CF_1h_wick_rej_168'] = odd_rank_vec(ewma_causal(wick_bar, 168), alive4)
    odd_cands['CF_1h_wick_orth_m42'] = odd_rank_vec(_ortho_xs(ewma_causal(wick_bar, 168), xo4[:, :, 4], alive4), alive4)

    # Intrabar Late-vs-Early Momentum: (h2 + h3) - (h0 + h1) normalized by vol_ref
    late_early = np.where(alive4, (r_id_1h[:, 2, :] + r_id_1h[:, 3, :] - r_id_1h[:, 0, :] - r_id_1h[:, 1, :]) / v_ref4, 0.0)
    odd_cands['CF_1h_late_m_early_42'] = odd_rank_vec(ewma_causal(late_early, 42), alive4)
    odd_cands['CF_1h_late_m_early_168'] = odd_rank_vec(ewma_causal(late_early, 168), alive4)

    # =========================================================================
    # 3. 1h-EXCLUSIVE SIGNALS: VWAP DISPLACEMENT, PRE-SETTLE FUNDING, WHALE SKEW
    # =========================================================================
    # 1h p_vwap_dev6h (ch 16 in 1h X_odd) averaged over the 4 sub-bars (absent from 4h bundle!)
    vwap_4h = np.where(alive4, np.mean(xo1[:, :, :, 16], axis=1), 0.0)
    odd_cands['CF_1h_vwap_dev_e42'] = odd_rank_vec(ewma_causal(vwap_4h, 42), alive4)
    odd_cands['CF_1h_vwap_dev_e168_om42'] = odd_rank_vec(_ortho_xs(ewma_causal(vwap_4h, 168), xo4[:, :, 4], alive4), alive4)

    # 1h c_fund_pre_settle (ch 22) & c_basis_z168h (ch 29) & 1h-sampled basis semi-variance
    f_pre = np.where(alive4, np.mean(xo1[:, :, :, 22], axis=1), 0.0)
    odd_cands['CF_1h_fund_presettle_e42'] = odd_rank_vec(_ortho_xs(ewma_causal(f_pre, 42), beta_ew4, alive4), alive4)
    bz_1h = np.where(alive4, np.mean(xo1[:, :, :, 29], axis=1), 0.0)
    odd_cands['CF_1h_basis_z168_bn_e42'] = odd_rank_vec(_ortho_xs(ewma_causal(bz_1h, 42), beta_ew4, alive4), alive4)

    # 1h Whale Size Skew: k_ls_top_pos (ch 30) minus k_ls_top_acc (ch 31) (absent from 4h bundle!)
    top_pos_4h = np.where(alive4, np.mean(xo1[:, :, :, 30], axis=1), 0.0)
    top_acc_4h = np.where(alive4, np.mean(xo1[:, :, :, 31], axis=1), 0.0)
    whale_av = alive4 & (np.abs(top_pos_4h) > 1e-8) & (np.abs(top_acc_4h) > 1e-8)
    whale_skew = np.where(whale_av, top_pos_4h - top_acc_4h, 0.0)
    odd_cands['CF_1h_whale_size_skew_e42'] = odd_rank_vec(ewma_masked_causal(whale_skew, whale_av, 42), alive4)
    odd_cands['CF_1h_whale_size_skew_e168'] = odd_rank_vec(ewma_masked_causal(whale_skew, whale_av, 168), alive4)

    # 1h Intrabar Volume-Weighted Drift (1h ret * exp(0.5 * 1h_qv_z), ch 10 in 1h X_even)
    qv1 = np.clip(xe1[:, :, :, 10], -3.0, 3.0)
    inv_qv1 = np.exp(-0.5 * qv1)
    ami1_up = np.sum(inv_qv1 * np.maximum(z_1h, 0.0), axis=1)
    ami1_dn = np.sum(inv_qv1 * np.maximum(-z_1h, 0.0), axis=1)
    hf_ami_168 = np.where(alive4, np.log((ewma_causal(ami1_up, 168) + 0.1) / (ewma_causal(ami1_dn, 168) + 0.1)), 0.0)
    odd_cands['CF_1h_amihud168_orth_m42'] = odd_rank_vec(_ortho_xs(hf_ami_168, xo4[:, :, 4], alive4), alive4)

    # =========================================================================
    # SIGN-EVEN 1h INTRABAR STRESS GATES
    # =========================================================================
    even_cands: dict[str, np.ndarray] = {}
    path_abs = np.sum(np.abs(r_id_1h), axis=1)
    net_abs = np.abs(p_end)
    chop_ratio = np.where(alive4, path_abs / (net_abs + 0.25 * v_ref4), 0.0)
    even_cands['E_1h_intrabar_chop'] = np.where(alive4, np.tanh((ewma_causal(chop_ratio, 18) - 1.4) * 1.5), 0.0).astype(np.float32)
    rv_ratio_1h = np.where(alive4, np.sqrt(np.sum(r1h * r1h, axis=1) + 1e-10) / v_ref4, 0.0)
    even_cands['E_1h_rv_surge'] = np.where(alive4, np.tanh(np.log(np.maximum(ewma_causal(rv_ratio_1h, 12), 0.1))), 0.0).astype(np.float32)

    return odd_cands, even_cands


def verify_crossfreq_invariants(b4: CryptoMarketBundle, d1h: dict[str, np.ndarray], cut4: int = 6500) -> dict:
    """Verify exact 0.00e+00 causality (corrupting 1h >= 4*cut4 & 4h >= cut4), sign parity, perm, dead."""
    od0, ev0 = compute_1h_to_4h_physics(b4, d1h)
    onames, enames = list(od0.keys()), list(ev0.keys())
    A_odd = np.stack([od0[k] for k in onames], axis=-1)
    A_even = np.stack([ev0[k] for k in enames], axis=-1)

    # 1. Dead & finite
    finite_ok = bool(np.all(np.isfinite(A_odd)) and np.all(np.isfinite(A_even)))
    dead_err = max(
        float(np.max(np.abs(A_odd[~b4.alive]))) if np.any(~b4.alive) else 0.0,
        float(np.max(np.abs(A_even[~b4.alive]))) if np.any(~b4.alive) else 0.0,
    )

    # 2. Sign flip parity (flip all sign-odd inputs in both 4h & 1h!)
    b4_n = copy.copy(b4)
    b4_n.X_odd = -b4.X_odd
    b4_n.ret1 = -b4.ret1
    d1h_n = {k: v for k, v in d1h.items()}
    d1h_n['ret1'] = -d1h['ret1']
    d1h_n['X_odd'] = -d1h['X_odd']
    od_n, ev_n = compute_1h_to_4h_physics(b4_n, d1h_n)
    odd_err = float(np.max(np.abs(A_odd + np.stack([od_n[k] for k in onames], axis=-1))))
    even_err = float(np.max(np.abs(A_even - np.stack([ev_n[k] for k in enames], axis=-1))))

    # 3. Causality: extreme corruption on 4h >= cut4 AND 1h >= 4*cut4
    rng = np.random.default_rng(6001)
    b4_c = copy.copy(b4)
    b4_c.X_odd = b4.X_odd.copy()
    b4_c.X_odd[cut4:] = np.clip(rng.normal(0.0, 0.8, size=b4_c.X_odd[cut4:].shape), -0.99, 0.99).astype(np.float32)
    b4_c.vol_ref = b4.vol_ref.copy()
    b4_c.vol_ref[cut4:] = rng.uniform(0.01, 0.2, size=b4_c.vol_ref[cut4:].shape).astype(np.float32)
    d1h_c = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d1h.items()}
    c1 = 4 * cut4
    d1h_c['ret1'][c1:] = rng.normal(0.0, 0.08, size=d1h_c['ret1'][c1:].shape).astype(np.float32)
    d1h_c['X_odd'][c1:] = np.clip(rng.normal(0.0, 0.8, size=d1h_c['X_odd'][c1:].shape), -0.99, 0.99).astype(np.float32)
    d1h_c['X_even'][c1:] = rng.normal(0.0, 1.0, size=d1h_c['X_even'][c1:].shape).astype(np.float32)
    od_c, ev_c = compute_1h_to_4h_physics(b4_c, d1h_c)
    caus_err = max(
        float(np.max(np.abs(A_odd[:cut4] - np.stack([od_c[k] for k in onames], axis=-1)[:cut4]))),
        float(np.max(np.abs(A_even[:cut4] - np.stack([ev_c[k] for k in enames], axis=-1)[:cut4]))),
    )

    # 4. Permutation equivariance
    perm = rng.permutation(len(b4.symbols))
    b4_p = copy.copy(b4)
    b4_p.alive = b4.alive[:, perm]
    b4_p.X_odd = b4.X_odd[:, perm, :]
    b4_p.vol_ref = b4.vol_ref[:, perm]
    d1h_p = {
        'timestamps_ns': d1h['timestamps_ns'],
        'symbols': [d1h['symbols'][i] for i in perm],
        'alive': d1h['alive'][:, perm],
        'ret1': d1h['ret1'][:, perm],
        'vol_ref': d1h['vol_ref'][:, perm],
        'X_odd': d1h['X_odd'][:, perm, :],
        'X_even': d1h['X_even'][:, perm, :],
    }
    od_p, ev_p = compute_1h_to_4h_physics(b4_p, d1h_p)
    perm_err = max(
        float(np.max(np.abs(A_odd[:, perm, :] - np.stack([od_p[k] for k in onames], axis=-1)))),
        float(np.max(np.abs(A_even[:, perm, :] - np.stack([ev_p[k] for k in enames], axis=-1)))),
    )

    return {
        'finite_ok': finite_ok, 'caus_err': caus_err, 'odd_err': odd_err,
        'even_err': even_err, 'perm_err': perm_err, 'dead_err': dead_err,
        'all_pass': bool(finite_ok and caus_err == 0.0 and odd_err == 0.0 and even_err == 0.0 and perm_err < 1e-6 and dead_err == 0.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    _, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    d1h = load_1h_arrays()
    v15_odd16 = get_v15_odd_panel(b16)
    r4_odd16, _ = compute_v17_new_physics_panels(b16)

    # 1. Exact invariants BEFORE any alpha evaluation
    inv = verify_crossfreq_invariants(b16, d1h, cut4=6500)
    print(f"=== ROUND 6 CROSS-FREQ 1h->4h INVARIANTS ===\n  pass={inv['all_pass']} caus={inv['caus_err']:.2e} odd={inv['odd_err']:.2e} even={inv['even_err']:.2e} perm={inv['perm_err']:.2e} dead={inv['dead_err']:.2e}", flush=True)
    assert inv['all_pass'], inv

    odd_cf, even_cf = compute_1h_to_4h_physics(b16, d1h)
    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    # 2. STRICT PRE-2024 TRAIN-ONLY MECHANICAL SELECTION (<= 2023-12-31, ZERO OOS PEEKING!)
    print('\n=== PHASE A: STRICT PRE-2024 TRAIN-ONLY GATE (1h->4h u16, <= 2023-12-31) ===', flush=True)
    passed = []
    all_tr = {}
    for k, arr in odd_cf.items():
        w_p = signal_to_c0_weights(b16, arr, start=TRAIN_START, end=TRAIN_END)
        m_p = eval_window_sharpe_fast(b16, w_p, start=TRAIN_START, end=TRAIN_END)
        sgn = 1.0 if m_p['sr_0x'] >= 0.0 else -1.0
        m_l = eval_window_sharpe_fast(b16, sgn * w_p, start=TRAIN_START, end=TRAIN_END)
        y16 = sum(eval_window_sharpe_fast(b16, sgn * w_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        sf = (sgn * arr)[tr_m][al_tr].astype(np.float64)
        mc_v15 = max((abs(float(np.corrcoef(sf, v15_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                      for ch in range(v15_odd16.shape[-1]) if np.std(v15_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        mc_r4 = max((abs(float(np.corrcoef(sf, r4_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(r4_odd16.shape[-1]) if np.std(r4_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        # Strict Pre-2024 Train Gate for u16 cross-freq: tr1x >= 0.50, tr2x >= 0.25, y16 >= 2/3, trV15 < 0.70, trR4 < 0.70 (genuinely NEW beyond 4h V15 & V17!)
        keep = (m_l['sr_1x'] >= 0.50 and m_l['sr_2x'] >= 0.25 and y16 >= 2 and mc_v15 < 0.70 and mc_r4 < 0.70 and 'whale' not in k)
        # Note: whale_size_skew uses top_pos/top_acc (42% train avail < 70%, same pre-2024 raw availability rule!)
        all_tr[k] = {'locked_sign': int(sgn), 'pass_train': bool(keep), 'tr16': m_l, 'y16': y16, 'trV15': round(mc_v15, 3), 'trR4': round(mc_r4, 3)}
        tag = 'PASS' if keep else '    '
        print(f"  [{tag}] {k:27s} ({int(sgn):+d}) | tr16 0x/1x/2x={m_l['sr_0x']:+.2f}/{m_l['sr_1x']:+.2f}/{m_l['sr_2x']:+.2f} y={y16}/3 | trV15={mc_v15:.2f} trR4={mc_r4:.2f}")
        if keep:
            passed.append((k, sgn))

    # 3. UNTOUCHED OOS VERIFICATION OF EVERY SINGLE TRAIN-PASSED 1h->4h CANDIDATE!
    print(f'\n=== PHASE B: UNTOUCHED OOS VERIFICATION OF ALL {len(passed)} TRAIN-PASSED 1h->4h LAWS ===', flush=True)
    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    w_nb7 = signal_to_c0_weights(b16, np.mean(r4_odd16[:, :, nb7_idx], axis=-1))
    r_nb7 = portfolio_1x_oos_returns(b16, w_nb7)

    with np.load(NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', allow_pickle=False) as z:
        w_hier = np.asarray(z['weights_4h'], dtype=np.float32)
    r_hier = portfolio_1x_oos_returns(b16, w_hier)

    oos_res = {}
    cf_sigs = []
    for k, sgn in passed:
        sig = sgn * odd_cf[k]
        cf_sigs.append(sig)
        w = signal_to_c0_weights(b16, sig)
        m = eval_crypto_weight_matrix(b16, w)
        pk = _pack_m(m)
        r = portfolio_1x_oos_returns(b16, w)
        c_f1 = round(float(np.corrcoef(r, v16_rets_1x['V16_Fam1'])[0, 1]), 3)
        c_f2 = round(float(np.corrcoef(r, v16_rets_1x['V16_Fam2'])[0, 1]), 3)
        c_nb7 = round(float(np.corrcoef(r, r_nb7)[0, 1]), 3)
        c_hier = round(float(np.corrcoef(r, r_hier)[0, 1]), 3)
        # +24h lag retention
        w_l6 = np.zeros_like(w); w_l6[6:] = w[:-6]; w_l6[ts < pd.Timestamp(OOS_START)] = 0.0
        sr0_l6 = eval_crypto_weight_matrix(b16, w_l6)['stress_and_breadth']['sharpe_4h_0x']
        ret24 = round(sr0_l6 / max(abs(pk['sr_0x']), 1e-6) * 100.0, 1) if pk['sr_0x'] > 0 else 0.0
        oos_res[k] = {
            'train_meta': all_tr[k], 'oos': pk, 'lag24h_gross_retention_pct': ret24,
            'corrs': {'V16_Fam1': c_f1, 'V16_Fam2': c_f2, 'V17_NonBas7': c_nb7, 'V7toV16_Hier2L': c_hier},
        }
        print(
            f"  {k:27s} ({int(sgn):+d}) | 0x/1x/2x/3x={pk['sr_0x']:+.2f}/{pk['sr_1x']:+.2f}/{pk['sr_2x']:+.2f}/{pk['sr_3x']:+.2f} "
            f"BE={pk['be_x']:.1f}x TO={pk['to_yr']:.0f}x Bear={pk['bear_sr']:+.2f} JA={pk['julaug_sr']:+.2f} exTRX={pk['ex_trx_1x']:+.2f} "
            f"lag24={ret24:.0f}% | corr(F1/F2/NB7/Hier)={c_f1:+.2f}/{c_f2:+.2f}/{c_nb7:+.2f}/{c_hier:+.2f}"
        )

    # Composite of ALL train-passed 1h->4h laws + test adding on TOP of Hier2L + NonBas7!
    comp_cf_res = {}
    if cf_sigs:
        comp_cf = np.mean(cf_sigs, axis=0)
        w_cf = signal_to_c0_weights(b16, comp_cf)
        m_cf = eval_crypto_weight_matrix(b16, w_cf)
        r_cf = portfolio_1x_oos_returns(b16, w_cf)
        # Blend test: Hier2L baseline vs Hier2L+15%NB7 vs Hier2L+10%NB7+10%CF1h
        w_h_nb7 = (0.85 * w_hier + 0.15 * 0.35 * w_nb7).astype(np.float32)
        w_h_both = (0.80 * w_hier + 0.12 * 0.35 * w_nb7 + 0.08 * 0.35 * w_cf).astype(np.float32)
        m_h0 = eval_crypto_weight_matrix(b16, w_hier)
        m_h1 = eval_crypto_weight_matrix(b16, w_h_nb7)
        m_h2 = eval_crypto_weight_matrix(b16, w_h_both)
        pb_h2_vs_h0 = _paired_block_bootstrap_delta(portfolio_1x_oos_returns(b16, w_h_both), r_hier, seed=6101)
        pb_h2_vs_h1 = _paired_block_bootstrap_delta(portfolio_1x_oos_returns(b16, w_h_both), portfolio_1x_oos_returns(b16, w_h_nb7), seed=6102)
        comp_cf_res = {
            'CF_Unfiltered_Composite': _pack_m(m_cf),
            'corrs': {
                'V16_Fam1': round(float(np.corrcoef(r_cf, v16_rets_1x['V16_Fam1'])[0, 1]), 4),
                'V17_NonBas7': round(float(np.corrcoef(r_cf, r_nb7)[0, 1]), 4),
                'V7toV16_Hier2L': round(float(np.corrcoef(r_cf, r_hier)[0, 1]), 4),
            },
            'Hier2L_Base': _pack_m(m_h0),
            'Hier2L_plus_15pct_NB7': _pack_m(m_h1),
            'Hier2L_plus_12pct_NB7_plus_8pct_CF1h': _pack_m(m_h2),
            'paired_boot_Both_vs_Hier2L': pb_h2_vs_h0,
            'paired_boot_Both_vs_Hier2L_NB7': pb_h2_vs_h1,
        }
        print('\n=== PHASE C: 1h->4h COMPOSITE & MARGINAL VALUE ON TOP OF HIER2L + NONBAS7 ===')
        for lbl, pk in [
            ('CF 1h->4h Unfiltered Comp', _pack_m(m_cf)),
            ('Hier2L Base', _pack_m(m_h0)),
            ('Hier2L + 15% NB7', _pack_m(m_h1)),
            ('Hier2L + 12% NB7 + 8% CF1h', _pack_m(m_h2)),
        ]:
            print(f"  {lbl:28s} | 1x/2x/3x={pk['sr_1x']:+.2f}/{pk['sr_2x']:+.2f}/{pk['sr_3x']:+.2f} MDD={pk['mdd_pct']:+.2f}% Cal={pk['calmar']:.2f} JA={pk['julaug_sr']:+.2f}")
        print('  CF corrs:', comp_cf_res['corrs'])
        print('  Paired Both vs Hier2L:', pb_h2_vs_h0)
        print('  Paired Both vs Hier2L+NB7:', pb_h2_vs_h1)

    # 4. 1h Even Gates Diagnostic (Train & OOS)
    print('\n=== PHASE D: 1h INTRABAR SIGN-EVEN GATES (TRAIN & OOS) ===')
    tix = np.flatnonzero((ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END)))
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    r_bas_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, -v15_odd16[:, :, 40], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    r_mom_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, v15_odd16[:, :, 16], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    def _sr(a):
        sd = float(np.std(a, ddof=1))
        return round(float(np.mean(a)/sd*math.sqrt(float(BARS_PER_YEAR))), 3) if sd > 1e-12 else 0.0
    even_diag = {}
    for ek, earr in even_cf.items():
        e64 = earr.astype(np.float64)
        al_tp = b16.alive[np.maximum(tix - 1, 0)].astype(np.float64)
        g_t = (e64[np.maximum(tix - 1, 0)] * al_tp).sum(axis=1) / np.maximum(al_tp.sum(axis=1), 1.0)
        q33_t, q67_t = np.quantile(g_t, [1/3, 2/3])
        al_op = b16.alive[np.maximum(oix - 1, 0)].astype(np.float64)
        g_o = (e64[np.maximum(oix - 1, 0)] * al_op).sum(axis=1) / np.maximum(al_op.sum(axis=1), 1.0)
        q33_o, q67_o = np.quantile(g_o, [1/3, 2/3])
        even_diag[ek] = {
            'tr_mom_lo_hi': [_sr(r_mom_tr[g_t <= q33_t]), _sr(r_mom_tr[g_t >= q67_t])],
            'tr_bas_lo_hi': [_sr(r_bas_tr[g_t <= q33_t]), _sr(r_bas_tr[g_t >= q67_t])],
            'oos_f1_lo_hi': [_sr(v16_rets_1x['V16_Fam1'][g_o <= q33_o]), _sr(v16_rets_1x['V16_Fam1'][g_o >= q67_o])],
            'oos_f2_lo_hi': [_sr(v16_rets_1x['V16_Fam2'][g_o <= q33_o]), _sr(v16_rets_1x['V16_Fam2'][g_o >= q67_o])],
        }
        print(f"  {ek:20s} | TR Mom={even_diag[ek]['tr_mom_lo_hi']} Bas={even_diag[ek]['tr_bas_lo_hi']} | OOS F1={even_diag[ek]['oos_f1_lo_hi']} F2={even_diag[ek]['oos_f2_lo_hi']}")

    rep = {
        'round': 6,
        'agent': 'Opt-03 (V17 Orthogonal Market-Physics & Alpha Feature Lab)',
        'scope_note': 'u16-native optional Cross-Frequency 1h->4h enrichment (does NOT alter u60-compatible 4h core v17_physics_features.py)',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'invariants': inv,
        'train_meta_all_17': all_tr,
        'train_passed_oos': oos_res,
        'composite_and_hier2l_check': comp_cf_res,
        'even_gates_1h': even_diag,
    }
    (out_dir / 'ROUND_6_REPORT.json').write_text(json.dumps(rep, indent=2))
    print(f'\nWrote ROUND_6_REPORT.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

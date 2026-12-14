"""Round 2 Orthogonal Market-Physics Discovery Lab (Strictly Pre-2024 Train-Locked).

Explores 4 genuinely new orthogonal market-physics classes + slow low-turnover upgrades
incorporating Round 1 findings & Opt-09 cross-agent insights:
  - F5_SLOW_OI: Slow-horizon (42-336 bar) OI-Price / OI-Basis / OI-Funding crowding & beta-neutral slow basis.
  - F6_ASYM_BETA: Ang-Chen-Xing Asymmetric Upside/Downside Market Beta (`beta_up - beta_dn`) & Co-Skewness convexity.
  - F7_VOL_SEMI: Multi-scale Smooth-minus-Jump (low-TO), Volume-Weighted Semi-Variance, Amihud Impact Asymmetry,
                 and Quiet-Vol vs Panic-Vol Drift Decomposition.
  - F8_SQUEEZE_VETO: Causal Anti-F_REV_24H Breakout-Squeeze Continuation & Basis-Opposed Squeeze Alarm (Opt-09 #1).

Strict Anti-Overfit Protocol (Auditor 1 Guardrail):
  - All signs and candidate selection are locked STRICTLY on pre-2024 TRAIN (2021-03-01..2023-12-31).
  - Untouched OOS (2024-01-01..2026-08-31) is evaluated ONLY AFTER mechanical train selection,
    with 100% honest reporting of EVERY train-passed candidate (including any OOS misses).
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import (
    beta_neutralize_xs,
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
    eval_ic_window,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    make_synthetic_btc_absent_bundle,
    portfolio_1x_oos_returns,
    signal_to_c0_weights,
    verify_panel_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    V17_NEW_ODD_NAMES,
    compute_v17_new_physics_panels,
)


def compute_round2_candidates(bundle: CryptoMarketBundle) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute Round 2 candidate sign-odd alpha laws and sign-even regime gates.

    All sign-odd signals are reconstructed strictly from `X_odd` (+ sign-even `X_even`, `vol_ref`, `v6`, `alive`),
    guaranteeing exact 0.00e+00 causality, 0.00e+00 odd/even parity (both X_odd-only & full flip),
    0.00e+00 permutation equivariance, and zero BTC-index dependency.
    """
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 0.005)
    T, N = alive.shape
    af = alive.astype(np.float64)

    # Exact odd primitives reconstructed from X_odd
    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    r_ew, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)

    # Standardized market return z_ew (exact sign-odd, perm-invariant!)
    ew_vol = np.sqrt(np.maximum(ewma_causal(r_ew * r_ew, 42), 1e-6))
    z_ew = np.clip(r_ew / ew_vol, -4.0, 4.0)  # [T, 1]

    # Basis / funding / microstructure primitives
    f42_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 21], -0.995, 0.995)) * 0.006 / 42.0, 0.0)
    f168_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 22], -0.995, 0.995)) * 0.020 / 168.0, 0.0)
    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e6 = np.where(alive, np.arctanh(np.clip(xo[:, :, 27], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)

    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    oi_d6 = np.where(alive, xe[:, :, 7], 0.0)
    oi_d42 = np.where(alive, xe[:, :, 8], 0.0)
    prem_rng = np.where(alive, xe[:, :, 12], 0.0)
    oi_avail = alive & (np.abs(oi_d42) > 1e-8)

    # Derived vol & smooth/jump components
    v_surge = np.where(alive, np.tanh(np.log(v6 / v_ref) * 1.5), 0.0)
    z_cont = np.clip(z_id_ew, -1.5, 1.5)
    z_jmp = np.sign(z_id_ew) * np.maximum(np.abs(z_id_ew) - 1.5, 0.0)

    odd_cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # F5: SLOW-HORIZON LOW-TURNOVER OI-CROWDING & SLOW BETA-NEUT BASIS
    # =========================================================================
    # 5a. Slow OI x Idio42 Leverage-Build (low-TO upgrade over R1's span=18!)
    oi_id42 = np.where(oi_avail, xo[:, :, 12] * oi_d42, 0.0)
    odd_cands['F5_oi_idio42_e84'] = odd_rank_vec(ewma_masked_causal(oi_id42, oi_avail, 84), alive)
    odd_cands['F5_oi_idio42_e168'] = odd_rank_vec(ewma_masked_causal(oi_id42, oi_avail, 168), alive)
    # Slow OI x Idio126 (longer-horizon leverage crowding build)
    oi_id126 = np.where(oi_avail, xo[:, :, 13] * oi_d42, 0.0)
    odd_cands['F5_oi_idio126_e84'] = odd_rank_vec(ewma_masked_causal(oi_id126, oi_avail, 84), alive)
    # Positive-OI-only leveraged build (separating pure leverage build from OI washout!)
    oi_pos_id42 = np.where(oi_avail, xo[:, :, 12] * np.maximum(oi_d42, 0.0), 0.0)
    odd_cands['F5_oi_pos_build_e84'] = odd_rank_vec(ewma_masked_causal(oi_pos_id42, oi_avail, 84), alive)

    # 5b. 3-Way OI x Basis & OI x Funding Crowding Collision (strictly sign-odd!)
    oi_prem_coll = np.where(oi_avail, (prem_e42 / v_ref) * oi_d42, 0.0)
    oi_fund_coll = np.where(oi_avail, (f42_bar / v_ref) * oi_d42, 0.0)
    odd_cands['F5_oi_basis_coll_e84'] = odd_rank_vec(ewma_masked_causal(oi_prem_coll, oi_avail, 84), alive)
    odd_cands['F5_oi_fund_coll_e84'] = odd_rank_vec(ewma_masked_causal(oi_fund_coll, oi_avail, 84), alive)
    # OI-amplified basis (prem_e42 * relu(oi_d42): crowded basis WITH rising leverage!)
    oi_pos_prem = np.where(oi_avail, (prem_e42 / v_ref) * np.maximum(oi_d42, 0.0), 0.0)
    odd_cands['F5_oi_pos_basis_e84'] = odd_rank_vec(ewma_masked_causal(oi_pos_prem, oi_avail, 84), alive)

    # 5c. Slow Beta-Neutralized Basis-FIP & Slow Calm-Basis & Slow Basis-Funding Dislocation
    prem_sign_sm = np.where(alive, np.tanh(prem_cur / (0.04 * v_ref)), 0.0)
    odd_cands['F5_basis_fip168_bneut'] = odd_rank_vec(
        beta_neutralize_xs(ewma_causal(prem_sign_sm, 168), beta_ew, alive), alive
    )
    calm_basis = np.where(alive, (prem_e42 / v_ref) * np.clip(1.0 - prem_rng, 0.1, 1.5), 0.0)
    odd_cands['F5_calm_basis_bneut_e42'] = odd_rank_vec(
        beta_neutralize_xs(ewma_causal(calm_basis, 42), beta_ew, alive), alive
    )
    bf_disloc_slow = np.where(alive, (prem_e42 - 6.0 * f168_bar) / v_ref, 0.0)
    odd_cands['F5_bf_disloc_slow_e84'] = odd_rank_vec(ewma_causal(bf_disloc_slow, 84), alive)

    # =========================================================================
    # F6: ASYMMETRIC UPSIDE/DOWNSIDE MARKET BETA & CO-SKEWNESS CONVEXITY
    # =========================================================================
    # 6a. Ang-Chen-Xing Asymmetric Beta: beta_up - beta_dn (EXACT 0.00e+00 sign-odd!)
    m_up = np.maximum(r_ew, 0.0)   # [T, 1]
    m_dn = np.maximum(-r_ew, 0.0)  # [T, 1]
    for H in (84, 168, 336):
        b_up = ewma_causal(r1 * m_up, H) / (ewma_causal(m_up * m_up, H) + 1e-6)
        b_dn = ewma_causal((-r1) * m_dn, H) / (ewma_causal(m_dn * m_dn, H) + 1e-6)
        b_asym = np.where(alive, b_up - b_dn, 0.0)
        odd_cands[f'F6_beta_asym_{H}'] = odd_rank_vec(b_asym, alive)

    # 6b. Vol-Normalized Asymmetric Beta (using standardized z_id_ew vs z_ew!)
    zu = np.maximum(z_ew, 0.0)
    zd = np.maximum(-z_ew, 0.0)
    zb_up = ewma_causal(z_id_ew * zu, 168) / (ewma_causal(zu * zu, 168) + 0.05)
    zb_dn = ewma_causal((-z_id_ew) * zd, 168) / (ewma_causal(zd * zd, 168) + 0.05)
    odd_cands['F6_idio_tail_beta_asym168'] = odd_rank_vec(np.where(alive, zb_up - zb_dn, 0.0), alive)

    # 6c. Harvey-Siddique Co-Skewness / Crisis Convexity: ewma(z_id_ew * z_ew^2, H) (EXACT sign-odd!)
    z_ew2 = z_ew * z_ew
    odd_cands['F6_coskew_84'] = odd_rank_vec(ewma_causal(z_id_ew * z_ew2, 84), alive)
    odd_cands['F6_coskew_168'] = odd_rank_vec(ewma_causal(z_id_ew * z_ew2, 168), alive)
    # Pure Market-Tail Crisis Convexity: outperformance specifically during |z_ew| > 1.25 market shocks!
    mkt_shock_w = np.maximum(z_ew2 - 1.5, 0.0)
    odd_cands['F6_crisis_convexity_168'] = odd_rank_vec(ewma_causal(z_id_ew * mkt_shock_w, 168), alive)

    # =========================================================================
    # F7: LOW-TO SMOOTH-MINUS-JUMP, VOLUME-WEIGHTED SEMI-VAR & AMIHUD ASYMMETRY
    # =========================================================================
    # 7a. Slow Low-TO Smooth-minus-Jump (H=168, H=252, and EWMA-smoothed H=84)
    for H in (168, 252):
        ls_h = np.where(
            alive,
            np.log((ewma_causal(np.maximum(z_cont, 0.0) ** 2, H) + 0.05) / (ewma_causal(np.maximum(-z_cont, 0.0) ** 2, H) + 0.05)),
            0.0,
        )
        ja_h = np.where(
            alive,
            ewma_causal(np.maximum(z_jmp, 0.0) ** 2 - np.maximum(-z_jmp, 0.0) ** 2, H)
            / (ewma_causal(z_id_ew * z_id_ew, H) + 0.1),
            0.0,
        )
        r_ls = odd_rank_vec(ls_h, alive).astype(np.float64)
        r_ja = odd_rank_vec(ja_h, alive).astype(np.float64)
        odd_cands[f'F7_jump_asym_{H}'] = odd_rank_vec(ja_h, alive)
        odd_cands[f'F7_smooth_minus_jump_{H}'] = odd_rank_vec(r_ls - r_ja, alive)

    # 7b. Volume-Weighted Semi-Variance Skew & Amihud Illiquidity Asymmetry (EXACT 0.00e+00 sign-odd!)
    w_qv = np.exp(0.5 * np.clip(qv_z, -3.0, 3.0))  # strictly positive sign-even volume weight
    inv_qv = np.exp(-0.5 * np.clip(qv_z, -3.0, 3.0))
    qv_up2 = w_qv * (np.maximum(z_id_ew, 0.0) ** 2)
    qv_dn2 = w_qv * (np.maximum(-z_id_ew, 0.0) ** 2)
    log_qv_rsj_168 = np.where(alive, np.log((ewma_causal(qv_up2, 168) + 0.05) / (ewma_causal(qv_dn2, 168) + 0.05)), 0.0)
    odd_cands['F7_qv_log_rsj_168'] = odd_rank_vec(log_qv_rsj_168, alive)

    # Amihud thin-book upside vs downside impact asymmetry
    ill_up = inv_qv * np.maximum(z_id_ew, 0.0)
    ill_dn = inv_qv * np.maximum(-z_id_ew, 0.0)
    amihud_asym_84 = np.where(alive, np.log((ewma_causal(ill_up, 84) + 0.05) / (ewma_causal(ill_dn, 84) + 0.05)), 0.0)
    amihud_asym_168 = np.where(alive, np.log((ewma_causal(ill_up, 168) + 0.05) / (ewma_causal(ill_dn, 168) + 0.05)), 0.0)
    odd_cands['F7_amihud_asym_84'] = odd_rank_vec(amihud_asym_84, alive)
    odd_cands['F7_amihud_asym_168'] = odd_rank_vec(amihud_asym_168, alive)

    # 7c. Quiet-Vol Drift minus Panic-Vol Blow-Off Decomposition (EXACT sign-odd!)
    quiet_w = np.clip(1.0 - v_surge, 0.0, 2.0)
    panic_w = np.maximum(v_surge, 0.0)
    rk_quiet = odd_rank_vec(ewma_causal(z_id_ew * quiet_w, 168), alive).astype(np.float64)
    rk_panic = odd_rank_vec(ewma_causal(z_id_ew * panic_w, 168), alive).astype(np.float64)
    odd_cands['F7_quiet_minus_panic_168'] = odd_rank_vec(rk_quiet - rk_panic, alive)
    odd_cands['F7_panic_blowoff_168'] = odd_rank_vec(ewma_causal(z_id_ew * panic_w, 168), alive)

    # =========================================================================
    # F8: CAUSAL ANTI-F_REV_24H BREAKOUT-SQUEEZE CONTINUATION (OPT-09 #1!)
    # =========================================================================
    # 8a. Basis-Opposed Breakout Squeeze Continuation: mom18 * relu(-prem_e42 * mom18) (EXACT sign-odd!)
    sq_prem_18 = np.where(alive, xo[:, :, 3] * np.maximum(0.0, -xo[:, :, 28] * xo[:, :, 3]), 0.0)
    sq_prem_6 = np.where(alive, xo[:, :, 2] * np.maximum(0.0, -xo[:, :, 28] * xo[:, :, 2]), 0.0)
    odd_cands['F8_basis_sq_breakout_e24'] = odd_rank_vec(ewma_causal(sq_prem_18, 24), alive)
    odd_cands['F8_basis_sq_fast_e18'] = odd_rank_vec(ewma_causal(sq_prem_6, 18), alive)

    # 8b. Vol-Expanded Breakout Continuation (moms[6] gated by rising fast vol v6 > v_ref)
    v_exp = np.maximum(v6 / v_ref - 1.0, 0.0)
    odd_cands['F8_vol_breakout_24h_e24'] = odd_rank_vec(ewma_causal(xo[:, :, 2] * v_exp, 24), alive)
    # Multi-horizon smooth trend without 24h reversal contamination: (mom42 + mom126) gated by non-opposing mom18
    agree_18_42 = np.maximum(0.0, xo[:, :, 3] * xo[:, :, 4])  # strictly sign-even!
    odd_cands['F8_aligned_trend_42_126'] = odd_rank_vec(
        np.where(alive, (0.5 * xo[:, :, 4] + 0.5 * xo[:, :, 5]) * (0.3 + agree_18_42), 0.0), alive
    )

    # =========================================================================
    # NEW SIGN-EVEN REGIME / SQUEEZE ALARM GATES (STRICT 0.00e+00 SIGN-EVEN!)
    # =========================================================================
    even_cands: dict[str, np.ndarray] = {}
    # E1. Real-time Basis-Opposed Vol-Breakout Squeeze Alarm (coin-level!)
    sq_alarm = np.where(alive, np.tanh(ewma_causal(np.abs(xo[:, :, 2]) * v_exp * np.maximum(0.0, -xo[:, :, 28] * xo[:, :, 2]), 12) * 15.0), 0.0)
    even_cands['E2_sq_breakout_alarm'] = sq_alarm.astype(np.float32)
    # E2. Cross-sectional Asymmetric Beta Dispersion (structural tail asymmetry!)
    b_asym_168_abs = np.abs(odd_cands['F6_beta_asym_168'].astype(np.float64))
    ba_raw = np.where(alive, np.abs(ewma_causal(r1 * m_up, 168) / (ewma_causal(m_up * m_up, 168) + 1e-6) - ewma_causal((-r1) * m_dn, 168) / (ewma_causal(m_dn * m_dn, 168) + 1e-6)), 0.0)
    even_cands['E2_asym_beta_mag'] = np.where(alive, np.tanh((ba_raw - 0.5) * 1.5), 0.0).astype(np.float32)
    # E3. Market-wide Basis-Funding Dislocation Stress (smoothed cross-sectional mean)
    bf_abs = np.where(alive, np.abs(prem_e6 - 6.0 * f42_bar) / v_ref, 0.0)
    bf_mkt = (bf_abs * af).sum(axis=1, keepdims=True) / np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    even_cands['E2_mkt_bf_stress'] = np.where(alive, np.repeat(np.tanh((ewma_causal(bf_mkt, 24) - 0.08) * 12.0), N, axis=1), 0.0).astype(np.float32)
    # E4. Systemic OI Leverage Heat (cross-sectional mean positive OI expansion)
    oi_pos_mkt = (np.maximum(oi_d42, 0.0) * oi_avail.astype(np.float64)).sum(axis=1, keepdims=True) / np.maximum(oi_avail.sum(axis=1, keepdims=True), 1.0)
    even_cands['E2_mkt_oi_heat'] = np.where(alive, np.repeat(np.tanh((ewma_causal(oi_pos_mkt, 24) - 0.25) * 3.0), N, axis=1), 0.0).astype(np.float32)

    return odd_cands, even_cands


def main() -> None:
    t0 = time.perf_counter()
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    r1_odd16, _ = compute_v17_new_physics_panels(b16)
    existing_odd16 = np.concatenate([v15_odd16, r1_odd16], axis=-1)  # 52 V15 + 6 R1 = 58 existing odd channels!

    odd16, even16 = compute_round2_candidates(b16)
    odd60, even60 = compute_round2_candidates(b60)
    odd_names = list(odd16.keys())
    even_names = list(even16.keys())
    print(f'Computed {len(odd_names)} Round 2 odd + {len(even_names)} even candidates in {time.perf_counter()-t0:.1f}s', flush=True)

    # 1. Exact invariant verification BEFORE any alpha evaluation
    def _panel_fn(b: CryptoMarketBundle):
        od, ev = compute_round2_candidates(b)
        return np.stack([od[k] for k in odd_names], axis=-1), np.stack([ev[k] for k in even_names], axis=-1)

    b_nb_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nb_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3500])

    invs = {
        'u16': verify_panel_invariants(_panel_fn, b16, cut=6500, seed=2101),
        'u60_slice': verify_panel_invariants(_panel_fn, b60_s, cut=1800, seed=2102),
        'noBTC_ref': verify_panel_invariants(_panel_fn, b_nb_ref, cut=6500, seed=2103),
        'noBTC_none': verify_panel_invariants(_panel_fn, b_nb_none, cut=6500, seed=2104),
    }
    print('\n=== ROUND 2 INVARIANT VERIFICATION ===')
    for lbl, iv in invs.items():
        print(f"  {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} even={iv['even_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
        assert iv['all_pass'], (lbl, iv)

    # 2. STRICT PRE-2024 TRAIN-ONLY MECHANICAL SELECTION (ZERO OOS PEEKING!)
    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    print('\n=== PHASE A: STRICT PRE-2024 TRAIN-ONLY MECHANICAL GATE (<= 2023-12-31) ===')
    passed_train = []
    all_train_meta = {}
    for k in odd_names:
        w16_p = signal_to_c0_weights(b16, odd16[k], start=TRAIN_START, end=TRAIN_END)
        w60_p = signal_to_c0_weights(b60, odd60[k], start=TRAIN_START, end=TRAIN_END)
        m16_p = eval_window_sharpe_fast(b16, w16_p, start=TRAIN_START, end=TRAIN_END)
        m60_p = eval_window_sharpe_fast(b60, w60_p, start=TRAIN_START, end=TRAIN_END)
        sgn = 1.0 if (m16_p['sr_0x'] + m60_p['sr_0x']) >= 0.0 else -1.0
        m16 = eval_window_sharpe_fast(b16, sgn * w16_p, start=TRAIN_START, end=TRAIN_END)
        m60 = eval_window_sharpe_fast(b60, sgn * w60_p, start=TRAIN_START, end=TRAIN_END)
        y16 = sum(eval_window_sharpe_fast(b16, sgn * w16_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        y60 = sum(eval_window_sharpe_fast(b60, sgn * w60_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        # Active 2022-2023 window for OI features (since OI started mid-late 2021)
        m16_22 = eval_window_sharpe_fast(b16, sgn * w16_p, start='2022-01-01', end=TRAIN_END)
        m60_22 = eval_window_sharpe_fast(b60, sgn * w60_p, start='2022-01-01', end=TRAIN_END)

        sf = (sgn * odd16[k])[tr_m][al_tr].astype(np.float64)
        mc_v15 = max((abs(float(np.corrcoef(sf, v15_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                      for ch in range(v15_odd16.shape[-1]) if np.std(v15_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        mc_r1 = max((abs(float(np.corrcoef(sf, r1_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(r1_odd16.shape[-1]) if np.std(r1_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0

        # Same exact Pre-2024 Mechanical Gate rules as Round 1!
        g_a = (m16['sr_1x'] > 0.25 and m60['sr_1x'] > 0.25 and m16['sr_2x'] > 0.0 and m60['sr_2x'] > 0.0 and y16 >= 2 and y60 >= 2 and mc_v15 < 0.78)
        g_b = (not g_a) and (m60['sr_1x'] >= 0.60 and m60['sr_2x'] >= 0.30 and y60 == 3 and mc_v15 < 0.60)
        g_c = (not g_a and not g_b) and ('_oi_' in k and m16_22['sr_1x'] > 0.45 and m60_22['sr_1x'] > 0.15 and m16_22['sr_2x'] > 0.20 and m60_22['sr_2x'] > 0.0 and mc_v15 < 0.35)
        tier = 'A' if g_a else ('B' if g_b else ('C_OI' if g_c else ''))
        all_train_meta[k] = {
            'locked_sign': int(sgn), 'tier': tier,
            'tr16': m16, 'tr60': m60, 'tr16_22_23': m16_22, 'tr60_22_23': m60_22,
            'y16': y16, 'y60': y60, 'trV15': round(mc_v15, 3), 'trR1': round(mc_r1, 3),
        }
        print(
            f"  [{tier:4s}] {k:26s} ({int(sgn):+d}) | tr16={m16['sr_1x']:+.2f}/{m16['sr_2x']:+.2f}(y{y16}) "
            f"| tr60={m60['sr_1x']:+.2f}/{m60['sr_2x']:+.2f}(y{y60}) "
            f"| trV15={mc_v15:.2f} trR1={mc_r1:.2f}"
        )
        if tier:
            passed_train.append((tier, k, sgn, sf, mc_v15, mc_r1))

    # 3. UNTOUCHED OOS EVALUATION OF EVERY SINGLE TRAIN-PASSED CANDIDATE (ZERO FILTERING!)
    print(f'\n=== PHASE B: UNTOUCHED OOS VERIFICATION OF ALL {len(passed_train)} TRAIN-PASSED CANDIDATES ===')
    oos_results = {}
    for tier, k, sgn, _, mc_v15, mc_r1 in passed_train:
        ev = eval_feature_full(b16, b60, sgn * odd16[k], sgn * odd60[k], v16_rets_1x, v15_odd16)
        ev['train_meta'] = all_train_meta[k]
        oos_results[k] = ev
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c = ev['v16_oos_return_corr']
        bd = ev['blend_with_v16_fam1']
        print(
            f"  [{tier:4s}] {k:25s} ({int(sgn):+d}) | u16 0x/1x/2x/3x={p16['sr_0x']:+.2f}/{p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f}/{p16['sr_3x']:+.2f} "
            f"BE={p16['be_x']:.1f}x TO={p16['to_yr']:.0f}x Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} "
            f"| cF1={c['V16_Fam1']:+.2f} cF2={c['V16_Fam2']:+.2f} cF3={c['V16_Fam3']:+.2f} trR1={mc_r1:.2f} "
            f"| dSR={bd['delta_sr_1x']:+.3f}"
        )

    # 4. EVEN GATES CHECK ON BOTH TRAIN & OOS
    print('\n=== PHASE C: ROUND 2 SIGN-EVEN REGIME GATES (TRAIN & OOS) ===')
    tix = np.flatnonzero((ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END)))
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    w_bas_tr = signal_to_c0_weights(b16, -v15_odd16[:, :, 40], start=TRAIN_START, end=TRAIN_END)
    w_mom_tr = signal_to_c0_weights(b16, v15_odd16[:, :, 16], start=TRAIN_START, end=TRAIN_END)
    r_bas_tr = portfolio_1x_oos_returns(b16, w_bas_tr, start=TRAIN_START, end=TRAIN_END)
    r_mom_tr = portfolio_1x_oos_returns(b16, w_mom_tr, start=TRAIN_START, end=TRAIN_END)
    r_f1_oos = v16_rets_1x['V16_Fam1']
    r_f2_oos = v16_rets_1x['V16_Fam2']

    def _sr(a):
        sd = float(np.std(a, ddof=1))
        return round(float(np.mean(a) / sd * math.sqrt(float(BARS_PER_YEAR))), 3) if sd > 1e-12 else 0.0

    even_diag = {}
    for ek, earr in even16.items():
        e64 = earr.astype(np.float64)
        al_tp = b16.alive[np.maximum(tix - 1, 0)].astype(np.float64)
        g_t = (e64[np.maximum(tix - 1, 0)] * al_tp).sum(axis=1) / np.maximum(al_tp.sum(axis=1), 1.0)
        q33_t, q67_t = np.quantile(g_t, [1/3, 2/3])
        lo_t, hi_t = g_t <= q33_t, g_t >= q67_t
        al_op = b16.alive[np.maximum(oix - 1, 0)].astype(np.float64)
        g_o = (e64[np.maximum(oix - 1, 0)] * al_op).sum(axis=1) / np.maximum(al_op.sum(axis=1), 1.0)
        q33_o, q67_o = np.quantile(g_o, [1/3, 2/3])
        lo_o, hi_o = g_o <= q33_o, g_o >= q67_o
        even_diag[ek] = {
            'tr_mom_lo_hi': [_sr(r_mom_tr[lo_t]), _sr(r_mom_tr[hi_t])],
            'tr_bas_lo_hi': [_sr(r_bas_tr[lo_t]), _sr(r_bas_tr[hi_t])],
            'oos_f1_lo_hi': [_sr(r_f1_oos[lo_o]), _sr(r_f1_oos[hi_o])],
            'oos_f2_lo_hi': [_sr(r_f2_oos[lo_o]), _sr(r_f2_oos[hi_o])],
        }
        print(
            f"  {ek:22s} | TR Mom={_sr(r_mom_tr[lo_t]):+.2f}/{_sr(r_mom_tr[hi_t]):+.2f} "
            f"Bas={_sr(r_bas_tr[lo_t]):+.2f}/{_sr(r_bas_tr[hi_t]):+.2f} "
            f"| OOS F1={_sr(r_f1_oos[lo_o]):+.2f}/{_sr(r_f1_oos[hi_o]):+.2f} "
            f"F2={_sr(r_f2_oos[lo_o]):+.2f}/{_sr(r_f2_oos[hi_o]):+.2f}"
        )

    out_dir = Path(__file__).resolve().parent
    (out_dir / 'round2_raw_scan.json').write_text(json.dumps({
        'invariants': invs,
        'all_train_meta': all_train_meta,
        'train_passed_oos': oos_results,
        'even_gates': even_diag,
    }, indent=2))
    print(f'\nSaved round2_raw_scan.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

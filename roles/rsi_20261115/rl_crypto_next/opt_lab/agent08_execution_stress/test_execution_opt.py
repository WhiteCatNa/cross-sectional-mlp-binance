"""Comprehensive Pytest Verification Suite for Opt-08 Execution Microstructure & Trade-Throttling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import load_weights_4h_from_npz
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    LOCKED_UNIFORM_R3_CFG,
    TradeThrottleConfig,
    apply_1h_prefund_entry_deferral,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    deflated_sharpe_ratio,
    eval_1h_maker_taker_execution,
    eval_adverse_impact_and_aum,
    eval_latency_decay_curve,
    export_candidate_npz,
    hac_deflated_sharpe_ratio,
    load_causal_4h_quote_vol,
    paired_block_bootstrap_sharpe_delta,
    project_c0_strict,
    verify_execution_invariants,
    zero_center_weight_matrix,
)


@pytest.fixture(scope='module')
def bundle_4h() -> CryptoMarketBundle:
    return load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')


@pytest.fixture(scope='module')
def bundle_1h():
    return load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)


@pytest.fixture(scope='module')
def quote_vol_4h(bundle_4h: CryptoMarketBundle) -> np.ndarray:
    return load_causal_4h_quote_vol(bundle_4h)


def test_causal_rolling_median_and_ewma_zero_lookahead() -> None:
    rng = np.random.default_rng(12345)
    T, N = 600, 16
    arr = np.exp(rng.normal(0.0, 0.4, size=(T, N)))
    alive = np.ones((T, N), dtype=bool)
    alive[:20, 3] = False

    t_cut = 350
    arr_poison = arr.copy()
    arr_poison[t_cut + 1:] *= 100.0

    m_clean = compute_causal_rolling_median(arr, alive, window=200, min_periods=20, floor=1e-4)
    m_poison = compute_causal_rolling_median(arr_poison, alive, window=200, min_periods=20, floor=1e-4)
    assert float(np.max(np.abs(m_clean[:t_cut + 1] - m_poison[:t_cut + 1]))) == 0.0

    e_clean = compute_causal_ewma_pos(arr, alive, span=6, floor=1e-4)
    e_poison = compute_causal_ewma_pos(arr_poison, alive, span=6, floor=1e-4)
    assert float(np.max(np.abs(e_clean[:t_cut + 1] - e_poison[:t_cut + 1]))) == 0.0


def test_project_c0_strict_invariants_and_exact_oddness() -> None:
    rng = np.random.default_rng(777)
    for trial in range(50):
        w = rng.normal(0.04, 0.14, size=16)
        alive = np.ones(16, dtype=bool)
        if trial % 5 == 0:
            alive[trial % 16] = False
        for zc in (False, True):
            p = project_c0_strict(w, alive, max_coin=0.18, max_net=0.05, max_gross=2.0, zero_center=zc)
            p_neg = project_c0_strict(-w, alive, max_coin=0.18, max_net=0.05, max_gross=2.0, zero_center=zc)
            assert float(np.max(np.abs(p.astype(np.float32) + p_neg.astype(np.float32)))) == 0.0
            assert float(np.max(np.abs(p[~alive]))) == 0.0 if np.any(~alive) else True
            assert float(np.max(np.abs(p))) <= 0.18 + 1e-7
            assert float(np.sum(np.abs(p))) <= 2.0 + 1e-6
            net_lim = 1e-7 if zc else 0.05 + 1e-6
            assert abs(float(np.sum(p))) <= net_lim

            # Coin permutation equivariance
            perm = rng.permutation(16)
            inv_perm = np.argsort(perm)
            p_perm = project_c0_strict(w[perm], alive[perm], max_coin=0.18, max_net=0.05, max_gross=2.0, zero_center=zc)
            assert float(np.max(np.abs(p - p_perm[inv_perm]))) < 1e-12

    # Fast no-op check when already strictly inside C0
    w_valid = np.array([0.05, -0.05, 0.03, -0.02] + [0.0] * 12, dtype=np.float64)
    p_noop = project_c0_strict(w_valid, np.ones(16, dtype=bool), max_coin=0.18, max_net=0.05, max_gross=2.0)
    assert float(np.max(np.abs(p_noop - w_valid))) == 0.0


@pytest.mark.parametrize(
    'cfg',
    [
        TradeThrottleConfig(band_mode='hard', scale_mode='gross', tau=0.30, gamma=1.0, max_net=0.05),
        TradeThrottleConfig(band_mode='prox', scale_mode='gross', tau=0.35, gamma=1.0, max_net=0.05),
        TradeThrottleConfig(band_mode='firm', scale_mode='gross', tau=0.35, gamma=1.0, firm_ratio=2.0, derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90, max_net=0.05, zero_center_target=True),
        TradeThrottleConfig(band_mode='firm_blend', scale_mode='gross', tau=0.35, gamma=0.80, firm_ratio=2.0, derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90, max_net=0.05, zero_center_target=True),
        TradeThrottleConfig(band_mode='prox_blend', scale_mode='gross', tau=0.25, gamma=0.65, max_net=0.05),
        TradeThrottleConfig(band_mode='hard_blend', scale_mode='abs', tau=0.008, gamma=0.70, max_net=0.05),
        TradeThrottleConfig(band_mode='prox_blend', scale_mode='gross', tau=0.25, gamma=0.70, port_tau=0.20, max_net=0.05),
        TradeThrottleConfig(band_mode='firm_blend', scale_mode='vol_gross', tau=0.30, gamma=0.80, vol_band_power=0.5, max_net=0.05, zero_center_target=True),
    ],
)
def test_trade_throttle_hard_invariants_on_real_champions(
    bundle_4h: CryptoMarketBundle,
    cfg: TradeThrottleConfig,
) -> None:
    # Test on Hier2L_Growth_12p0 (high gross & baseline max_abs_net=0.179 > 0.05) and V16_WtEns (100% nz bars)
    for cname in ('Hier2L_Growth_12p0', 'V16_WtEns'):
        w4 = load_weights_4h_from_npz(CHAMPION_PATHS[cname])
        inv = verify_execution_invariants(bundle_4h, w4, cfg)
        assert inv['passed'], f'{cname} failed invariant check for {cfg}: {inv}'
        assert inv['causal_prefix_max_err'] == 0.0
        assert inv['sign_odd_fp32_max_err'] == 0.0
        assert inv['coin_perm_max_err'] < 1e-5
        assert inv['dead_coin_max_abs_w'] == 0.0
        assert inv['pre_oos_max_abs_w'] == 0.0
        assert inv['max_coin_abs'] <= 0.18 + 1e-6
        assert inv['max_gross'] <= 2.0 + 1e-6
        assert inv['max_abs_net'] <= 0.05 + 1e-6


def test_latency_decay_and_aum_capacity_monotonicity(
    bundle_4h: CryptoMarketBundle,
    bundle_1h,
    quote_vol_4h: np.ndarray,
) -> None:
    oix = (bundle_4h.timestamps >= pd.Timestamp('2024-01-01')) & (bundle_4h.timestamps < pd.Timestamp('2026-09-01'))
    assert np.isfinite(quote_vol_4h[oix]).all()
    assert float(np.min(quote_vol_4h[oix])) > 0.0

    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['V16_Fam1'])
    m_ref = eval_crypto_weight_matrix(bundle_4h, w4)
    lat = eval_latency_decay_curve(bundle_4h, bundle_1h, w4, delays_4h=(0, 1), delays_1h=(0, 1))
    assert lat['grid_4h']['+0h']['sr_1x'] == pytest.approx(m_ref['cost1']['sharpe_4h'], abs=1e-4)

    imp = eval_adverse_impact_and_aum(bundle_4h, quote_vol_4h, w4, aum_grid=(1e6, 5e6, 2.5e7))
    ac = imp['aum_capacity_curve']
    # Higher AUM must strictly increase annualized impact drag and max participation
    d1 = ac['$1M']['std_y070']['ann_impact_drag_pct']
    d5 = ac['$5M']['std_y070']['ann_impact_drag_pct']
    d25 = ac['$25M']['std_y070']['ann_impact_drag_pct']
    assert 0.0 < d1 < d5 < d25
    assert ac['$25M']['crash_y120']['ann_impact_drag_pct'] > d25
    assert ac['$1M']['max_bar_participation_pct'] < ac['$5M']['max_bar_participation_pct'] < ac['$25M']['max_bar_participation_pct']


def test_bootstrap_and_dsr_sanity() -> None:
    rng = np.random.default_rng(42)
    r_base = rng.normal(0.0005, 0.005, size=2000)
    b_same = paired_block_bootstrap_sharpe_delta(r_base, r_base, n_boot=500)
    assert b_same['delta_sr'] == 0.0

    r_better = r_base + 0.0005
    b_up = paired_block_bootstrap_sharpe_delta(r_base, r_better, n_boot=500)
    assert b_up['delta_sr'] > 2.0
    assert b_up['ci95_lo'] > 1.0
    assert b_up['p_gt_zero'] > 0.99

    d1 = deflated_sharpe_ratio(r_better, n_trials=1)
    d50 = deflated_sharpe_ratio(r_better, n_trials=50)
    assert d1['dsr_prob'] >= d50['dsr_prob']
    assert 0.0 <= d50['dsr_prob'] <= 1.0


def test_vol_adaptive_and_participation_cap_invariants(
    bundle_4h: CryptoMarketBundle,
    quote_vol_4h: np.ndarray,
) -> None:
    cfg = TradeThrottleConfig(
        band_mode='firm_blend',
        scale_mode='vol_gross',
        tau=0.35,
        gamma=0.85,
        firm_ratio=2.0,
        derisk_band_mult=0.30,
        sign_flip_bypass=True,
        gross_cut_bypass=0.90,
        vol_band_power=0.35,
        part_cap_aum=25e6,
        part_cap_frac=0.10,
        max_net=0.05,
        zero_center_target=True,
    )
    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0'])
    inv = verify_execution_invariants(bundle_4h, w4, cfg, quote_vol_4h=quote_vol_4h)
    assert inv['passed'], inv
    assert inv['causal_prefix_max_err'] == 0.0
    assert inv['sign_odd_fp32_max_err'] == 0.0
    assert inv['coin_perm_max_err'] < 1e-5
    assert inv['max_abs_net'] <= 0.05 + 1e-6

    # Verify participation cap genuinely cuts peak participation at $25M AUM
    w_cap = apply_causal_trade_throttle(bundle_4h, w4, cfg, quote_vol_4h=quote_vol_4h)
    imp_base = eval_adverse_impact_and_aum(bundle_4h, quote_vol_4h, w4, aum_grid=(2.5e7,))
    imp_cap = eval_adverse_impact_and_aum(bundle_4h, quote_vol_4h, w_cap, aum_grid=(2.5e7,))
    assert imp_cap['aum_capacity_curve']['$25M']['max_bar_participation_pct'] < 0.5 * imp_base['aum_capacity_curve']['$25M']['max_bar_participation_pct']


def test_heavy_side_c0_and_vol_norm_kurtosis_fix(
    bundle_4h: CryptoMarketBundle,
    quote_vol_4h: np.ndarray,
) -> None:
    # 1. Heavy-side projection preserves exact 0.00e+00 sign-oddness, causality, and JA26 > 0 on Hier2L_Balanced_8p5
    cfg_hs = TradeThrottleConfig(
        band_mode='firm_blend', scale_mode='vol_gross', tau=0.35, gamma=0.85,
        firm_ratio=2.0, derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
        vol_band_power=0.35, part_cap_aum=25e6, part_cap_frac=0.10,
        net_proj_mode='heavy_side', max_net=0.05, zero_center_target=False,
    )
    w_bal = load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5'])
    inv_hs = verify_execution_invariants(bundle_4h, w_bal, cfg_hs, quote_vol_4h=quote_vol_4h)
    assert inv_hs['passed'], inv_hs
    w_bal_hs = apply_causal_trade_throttle(bundle_4h, w_bal, cfg_hs, quote_vol_4h=quote_vol_4h)
    m_bal = eval_crypto_weight_matrix(bundle_4h, w_bal_hs)
    assert m_bal['subperiods_6']['26JulAug']['sharpe_4h_1x'] > 0.0
    assert m_bal['risk_and_bias_audit']['max_abs_net'] <= 0.05 + 1e-6

    # 2. Ex-ante vol normalization on V16_WtEns preserves 0.00e+00 invariants AND slashes kurtosis < 50!
    cfg_vn = TradeThrottleConfig(
        band_mode='firm_blend', scale_mode='vol_gross', tau=0.35, gamma=0.80,
        firm_ratio=2.0, derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
        vol_band_power=0.35, part_cap_aum=25e6, part_cap_frac=0.10,
        ex_ante_vol_norm_ann=0.04, net_proj_mode='heavy_side', max_net=0.05, zero_center_target=False,
    )
    w_wt = load_weights_4h_from_npz(CHAMPION_PATHS['V16_WtEns'])
    inv_vn = verify_execution_invariants(bundle_4h, w_wt, cfg_vn, quote_vol_4h=quote_vol_4h)
    assert inv_vn['passed'], inv_vn
    w_wt_vn = apply_causal_trade_throttle(bundle_4h, w_wt, cfg_vn, quote_vol_4h=quote_vol_4h)
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import _net_4h_series
    r1 = _net_4h_series(bundle_4h, w_wt_vn, cost_mult=1.0)
    z = (r1 - np.mean(r1)) / np.std(r1, ddof=1)
    kurt = float(np.mean(z ** 4) - 3.0)
    assert kurt < 45.0, f'Expected kurt < 45, got {kurt}'


def test_zero_center_matrix_invariants(bundle_4h: CryptoMarketBundle) -> None:
    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0'])
    w_zc = zero_center_weight_matrix(w4, bundle_4h.alive)
    w_zc_neg = zero_center_weight_matrix((-w4).astype(np.float32), bundle_4h.alive)
    assert float(np.max(np.abs(w_zc + w_zc_neg))) == 0.0
    assert float(np.max(np.abs(np.sum(w_zc, axis=1)))) < 1e-5
    assert float(np.max(np.abs(w_zc[~bundle_4h.alive]))) == 0.0


def test_1h_prefund_deferral_and_maker_taker_symmetry(
    bundle_4h: CryptoMarketBundle,
    bundle_1h,
    tmp_path,
) -> None:
    import dataclasses
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal

    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['V16_Fam1'])
    w1_full = upsample_4h_weights_causal(w4, bundle_4h.timestamps, bundle_1h.timestamps)

    # Slice 2000 1h bars inside OOS for fast exact causality, odd-symmetry, and perm check
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2024-06-01'), side='left'))
    s1 = s0 + 2000
    sub_b1 = dataclasses.replace(
        bundle_1h,
        timestamps=bundle_1h.timestamps[s0:s1],
        X_odd=bundle_1h.X_odd[s0:s1].copy(),
        X_even=bundle_1h.X_even[s0:s1].copy(),
        ret1=bundle_1h.ret1[s0:s1].copy(),
        funding=bundle_1h.funding[s0:s1].copy(),
        v6=bundle_1h.v6[s0:s1].copy(),
        vol_ref=bundle_1h.vol_ref[s0:s1].copy(),
        cov_shrunk=bundle_1h.cov_shrunk[s0:s1].copy(),
        alive=bundle_1h.alive[s0:s1].copy(),
    )
    sub_w1 = w1_full[s0:s1].copy()

    w_clean = apply_1h_prefund_entry_deferral(sub_b1, sub_w1, defer_thresh=0.20, max_net=0.05)

    # Prefix causality: poison strictly after t_cut
    t_cut = 1200
    sub_b1_p = dataclasses.replace(sub_b1, X_odd=sub_b1.X_odd.copy())
    sub_b1_p.X_odd[t_cut + 1:] = 0.99
    sub_w1_p = sub_w1.copy()
    sub_w1_p[t_cut + 1:] = -sub_w1_p[t_cut + 1:]
    w_poison = apply_1h_prefund_entry_deferral(sub_b1_p, sub_w1_p, defer_thresh=0.20, max_net=0.05)
    assert float(np.max(np.abs(w_clean[:t_cut + 1] - w_poison[:t_cut + 1]))) == 0.0

    # Exact FP32 sign-odd equivariance
    sub_b1_flip = dataclasses.replace(
        sub_b1,
        X_odd=(-sub_b1.X_odd).astype(np.float32),
        ret1=(-sub_b1.ret1).astype(np.float32),
        funding=(-sub_b1.funding).astype(np.float32),
    )
    w_flip = apply_1h_prefund_entry_deferral(sub_b1_flip, (-sub_w1).astype(np.float32), defer_thresh=0.20, max_net=0.05)
    assert float(np.max(np.abs(w_clean + w_flip))) == 0.0
    assert float(np.max(np.abs(np.sum(w_clean, axis=1)))) <= 0.05 + 1e-6

    # Maker/Taker sign-evenness: flipping weights + market returns/funding/X_odd gives identical Sharpe!
    b1_flip_full = dataclasses.replace(
        bundle_1h,
        X_odd=(-bundle_1h.X_odd).astype(np.float32),
        ret1=(-bundle_1h.ret1).astype(np.float32),
        funding=(-bundle_1h.funding).astype(np.float32),
    )
    m_orig = eval_1h_maker_taker_execution(bundle_1h, w1_full, mode='maker_contra', dt_min=5.0)
    m_flip = eval_1h_maker_taker_execution(b1_flip_full, (-w1_full).astype(np.float32), mode='maker_contra', dt_min=5.0)
    assert m_orig['sr_1x'] == pytest.approx(m_flip['sr_1x'], abs=1e-4)
    assert m_orig['maker_fill_share_pct'] == pytest.approx(m_flip['maker_fill_share_pct'], abs=1e-2)

    # Candidate export helper test
    meta_out = export_candidate_npz(tmp_path / 'test_cand.npz', w4, bundle_4h, {'test': True})
    assert (tmp_path / 'test_cand.npz').is_file()
    assert (tmp_path / 'test_cand.npz.sha256').is_file()
    with np.load(tmp_path / 'test_cand.npz', allow_pickle=False) as z:
        assert 'weights' in z and 'weights_4h' in z and 'data_sha256' in z
        assert z['weights'].shape == w4.shape
    assert meta_out['max_abs_net'] <= 0.05 + 1e-6


def test_locked_uniform_r3_config_and_hac_dsr(
    bundle_4h: CryptoMarketBundle,
    quote_vol_4h: np.ndarray,
) -> None:
    # Verify single locked Round-3 config satisfies all hard invariants on Hier2L_Growth_12p0
    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0'])
    inv = verify_execution_invariants(bundle_4h, w4, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=quote_vol_4h)
    assert inv['passed'], inv
    assert inv['causal_prefix_max_err'] == 0.0
    assert inv['sign_odd_fp32_max_err'] == 0.0
    assert inv['coin_perm_max_err'] < 1e-5
    assert inv['max_abs_net'] <= 0.05 + 1e-6

    # Verify HAC-DSR behaves monotonically with n_trials and positive autocorrelation
    rng = np.random.default_rng(20260808)
    eps = rng.normal(0.0005, 0.005, size=3000)
    ar1 = np.zeros_like(eps)
    for t in range(1, len(eps)):
        ar1[t] = 0.35 * ar1[t - 1] + eps[t]
    h_140 = hac_deflated_sharpe_ratio(ar1, n_trials=140, max_lag=6)
    h_282 = hac_deflated_sharpe_ratio(ar1, n_trials=282, max_lag=6)
    assert h_140['hac_lr_ratio'] > 1.2
    assert h_140['hac_dsr_prob'] <= h_140['dsr_prob'] + 1e-6
    assert h_140['hac_dsr_prob'] >= h_282['hac_dsr_prob'] - 1e-6



"""Tiny Synthetic Unit & Invariant Tests for Opt-08 V18 Adaptive Execution Layer (Cloud Rule V4 Compliant).

Strictly synthetic tensors (`T4 <= 24, T1 <= 96, N <= 8`, < 1s on Mac, ZERO real bundle loads!).
Verifies:
1. Bit-exact `0.00e+00` prefix causality across all V18 stages.
2. Bit-exact `0.00e+00` FP32 sign-odd equivariance (flipping w AND signed funding/ret1, keeping vol/qvol positive).
3. Bit-exact `0.00e+00` coin-permutation equivariance (order-independent sorted summation + median).
4. Hard C0 (`max_coin<=0.18, max_gross<=2.0, max_abs_net<=0.05, dead==0`) AND exact `MaxP <= 100.00%` POV box.
5. Midcap Non-Crushing Proof: V18 relative liquidity budget vs legacy hardcoded $25M cap on heterogeneous u44-like toy book.
6. Exact `+3h` 4h->1h causal timestamp alignment (zero lookahead).
7. Dual-clock `sr_1x_4h_equiv` & Lo-MacKinlay `VR(4h / 4*1h)` mathematical accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
    LOCKED_V18_DEFAULT_25M_CFG,
    LOCKED_V18_INST_100M_CFG,
    LOCKED_V18_RETAIL_5M_CFG,
    V18AdaptiveExecConfig,
    apply_v18_causal_4h_throttle,
    compute_dual_clock_metrics,
    map_4h_qvol_to_1h_causal_v18,
    run_v18_pure_exec_pipeline,
    upsample_4h_to_1h_causal_v18,
)


def _make_synthetic_market(seed: int = 20260808, T4: int = 24, N: int = 8):
    """Build tiny synthetic 4h & 1h market tensors (`T4=24, T1=96, N=8`, heterogeneous liquidity 200:1)."""
    rng = np.random.default_rng(seed)
    ts_4h = pd.date_range('2024-01-01 00:00:00', periods=T4, freq='4h')
    ts_1h = pd.date_range('2024-01-01 00:00:00', periods=T4 * 4, freq='1h')

    alive_4h = np.ones((T4, N), dtype=bool)
    alive_4h[:3, -1] = False  # Simulate late listing on coin N-1
    alive_4h[-2:, -2] = False  # Simulate delisting on coin N-2
    alive_1h = np.repeat(alive_4h, 4, axis=0)

    # Heterogeneous liquidity: 2 mega-caps ($200M/4h), 4 midcaps ($2M/4h), 2 thin coins ($0.5M/4h)
    base_liq = np.array([200e6, 150e6, 3.0e6, 2.0e6, 1.5e6, 1.2e6, 0.6e6, 0.5e6][:N], dtype=np.float64)
    qv_4h = base_liq[None, :] * np.exp(rng.normal(0.0, 0.35, size=(T4, N)))
    qv_4h = np.where(alive_4h, qv_4h, 0.0)

    vol_ref_4h = np.clip(0.02 + np.abs(rng.normal(0.0, 0.015, size=(T4, N))), 0.005, 0.15)
    vol_ref_1h = np.repeat(vol_ref_4h * 0.5, 4, axis=0)

    # Generate realistic raw target weights with an emergency 50% gross cut at bar t=14
    raw = rng.normal(0.0, 0.09, size=(T4, N))
    raw[:2] = 0.0  # Pre-OOS warmup zeros
    raw[14] *= 0.35  # Sharp emergency de-risking cut
    w_4h = np.where(alive_4h, np.clip(raw, -0.18, 0.18), 0.0).astype(np.float32)

    c_fund_1h = np.where(alive_1h, rng.normal(0.0, 0.35, size=(T4 * 4, N)), 0.0).astype(np.float32)
    ret1_1h = np.where(alive_1h, rng.normal(0.0, 0.01, size=(T4 * 4, N)), 0.0).astype(np.float32)
    fund_1h = np.where(alive_1h, rng.normal(0.0, 0.0002, size=(T4 * 4, N)), 0.0).astype(np.float32)
    return ts_4h, ts_1h, alive_4h, alive_1h, qv_4h, vol_ref_4h, vol_ref_1h, w_4h, c_fund_1h, ret1_1h, fund_1h


def test_v18_bit_exact_causality_sign_odd_and_permutation():
    ts_4h, ts_1h, al4, al1, qv4, vr4, _, w4, cf1, _, _ = _make_synthetic_market()
    cfg = LOCKED_V18_INST_100M_CFG

    clean = run_v18_pure_exec_pipeline(w4, al4, vr4, qv4, ts_4h, al1, ts_1h, cf1, cfg)

    # 1. Prefix causality: poison everything strictly after cut4=12 (=> cut1 = 12*4 + 3 = 51)
    cut4 = 12
    cut1 = cut4 * 4 + 3
    w4_p = w4.copy()
    w4_p[cut4 + 1:] = -2.0 * w4_p[cut4 + 1:] + 0.07
    vr4_p = vr4.copy()
    vr4_p[cut4 + 1:] *= 4.0
    qv4_p = qv4.copy()
    qv4_p[cut4 + 1:] *= 0.05
    cf1_p = cf1.copy()
    cf1_p[cut1 + 1:] = 0.99
    poison = run_v18_pure_exec_pipeline(w4_p, al4, vr4_p, qv4_p, ts_4h, al1, ts_1h, cf1_p, cfg)

    assert float(np.max(np.abs(clean['w4_stage1_throttle'][:cut4 + 1] - poison['w4_stage1_throttle'][:cut4 + 1]))) == 0.0
    for k in ('w1_stage2_step_hold', 'w1_stage3_prefund', 'w1_stage4_twap_pov'):
        assert float(np.max(np.abs(clean[k][:cut1 + 1] - poison[k][:cut1 + 1]))) == 0.0, f'Causality leak in {k}'

    # 2. Exact 0.00e+00 FP32 sign-odd equivariance (flip w AND signed funding; keep vol/qvol positive)
    flipped = run_v18_pure_exec_pipeline((-w4).astype(np.float32), al4, vr4, qv4, ts_4h, al1, ts_1h, (-cf1).astype(np.float32), cfg)
    for k in clean:
        err_odd = float(np.max(np.abs(clean[k] + flipped[k])))
        assert err_odd == 0.0, f'Sign-odd error {err_odd} in {k}'

    # 3. Exact 0.00e+00 coin-permutation equivariance
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3], dtype=np.int64)
    inv = np.argsort(perm)
    permed = run_v18_pure_exec_pipeline(
        w4[:, perm], al4[:, perm], vr4[:, perm], qv4[:, perm], ts_4h, al1[:, perm], ts_1h, cf1[:, perm], cfg
    )
    for k in clean:
        err_perm = float(np.max(np.abs(clean[k] - permed[k][:, inv])))
        assert err_perm == 0.0, f'Permutation error {err_perm} in {k}'


def test_v18_hard_c0_and_exact_maxp_le_100pct_at_100m():
    ts_4h, ts_1h, al4, al1, qv4, vr4, _, w4, cf1, _, _ = _make_synthetic_market(seed=20260809)
    cfg = LOCKED_V18_INST_100M_CFG
    res = run_v18_pure_exec_pipeline(w4, al4, vr4, qv4, ts_4h, al1, ts_1h, cf1, cfg)

    w1 = res['w1_stage4_twap_pov']
    assert float(np.max(np.abs(w1[~al1]))) == 0.0
    assert float(np.max(np.abs(w1))) <= cfg.max_coin + 1e-6
    assert float(np.max(np.sum(np.abs(w1), axis=1))) <= cfg.max_gross + 1e-6
    assert float(np.max(np.abs(np.sum(w1, axis=1)))) <= cfg.max_net + 1e-5

    # Verify exact MaxP@100M <= 100.05% on EVERY alive post-cold-start bar!
    v1 = map_4h_qvol_to_1h_causal_v18(qv4, al4, ts_4h, ts_1h, span=cfg.qvol_ewma_span, floor_4h=cfg.qvol_floor_4h)
    active = np.sum(np.abs(w1), axis=1) > 1e-9
    first_act = int(np.flatnonzero(active)[0])
    dw = np.abs(w1[first_act + 1:] - w1[first_act:-1])
    al_post = al1[first_act + 1:] & al1[first_act:-1] & active[first_act + 1:, None]
    part = (cfg.target_aum_usd * dw) / v1[first_act + 1:]
    max_part_pct = float(np.max(part[al_post]) * 100.0)
    assert max_part_pct <= 100.05, f'POV100 violated on synthetic 200:1 heterogeneous book: {max_part_pct:.2f}%'


def test_v18_midcap_non_crushing_vs_hardcoded_25m_cap():
    """Prove V18 scale-adaptive budget preserves midcap tracking agility at $5M AUM vs legacy flat $25M 10% cap."""
    ts_4h, _, al4, _, qv4, vr4, _, w4, _, _, _ = _make_synthetic_market(seed=20260810, T4=24, N=8)
    # Give midcaps (indices 2..7) a strong step target from bar 4 onward
    w4_mid = np.zeros_like(w4)
    w4_mid[3] = np.array([0.08, -0.08, 0.03, -0.03, 0.03, -0.03, 0.02, -0.02], dtype=np.float32)
    w4_mid[4:] = np.array([0.08, -0.08, -0.06, 0.06, -0.06, 0.06, -0.05, 0.05], dtype=np.float32)
    w4_mid = np.where(al4, w4_mid, 0.0).astype(np.float32)

    # Legacy hardcoded $25M 10% cap (no relative midcap floor)
    cfg_legacy = V18AdaptiveExecConfig(target_aum_usd=25e6, soft_part_frac=0.10, midcap_step_floor_frac=0.0, max_part_hard_4h=0.10)
    w_leg = apply_v18_causal_4h_throttle(w4_mid, al4, vr4, qv4, cfg_legacy)

    # V18 Scale-Adaptive at $5M AUM (midcaps get full relative liquidity bandwidth!)
    w_v18 = apply_v18_causal_4h_throttle(w4_mid, al4, vr4, qv4, LOCKED_V18_RETAIL_5M_CFG)

    # Measure immediate tracking error on thin midcaps (cols 2..5) right after regime flip at bar 4
    err_leg = float(np.mean(np.abs(w_leg[4, 2:6] - w4_mid[4, 2:6])))
    err_v18 = float(np.mean(np.abs(w_v18[4, 2:6] - w4_mid[4, 2:6])))
    assert err_v18 < err_leg * 0.50, f'Expected V18 to cut midcap lag by >50%: leg={err_leg:.4f} vs v18={err_v18:.4f}'


def test_v18_exact_plus_3h_alignment_and_dual_clock_variance_ratio():
    ts_4h, ts_1h, _, _, _, _, vr1, _, _, _, fund1 = _make_synthetic_market(T4=24, N=8)

    # 1. Exact +3h alignment proof on unique per-bar sentinel
    w4_probe = np.arange(len(ts_4h), dtype=np.float32)[:, None] * np.ones((1, 8), dtype=np.float32)
    w1_probe = upsample_4h_to_1h_causal_v18(w4_probe, ts_4h, ts_1h)
    for k in range(1, 20):
        idx = np.flatnonzero(w1_probe[:, 0] == float(k))
        assert len(idx) == 4
        assert ts_1h[idx[0]] == ts_4h[k] + pd.Timedelta(hours=3)
        assert ts_1h[idx[0] + 1] == ts_4h[k] + pd.Timedelta(hours=4)

    # 2. Dual-clock Variance Ratio VR(4h / 4*1h) mathematical check:
    # Construct constant unit long weight on coin 0, zero elsewhere, with alternating mean-reverting vs trending 1h returns
    T1 = len(ts_1h)
    w1_const = np.zeros((T1, 8), dtype=np.float32)
    w1_const[:, 0] = 0.10
    z_fund = np.zeros((T1, 8), dtype=np.float32)

    # Mean-reverting (+, -, +, -) + positive drift => VR < 1 => 4h noise cancels => SR_4h_equiv > SR_1h!
    r_mr = np.zeros((T1, 8), dtype=np.float64)
    r_mr[:, 0] = 0.002 + 0.015 * np.where(np.arange(T1) % 2 == 0, 1.0, -1.0)
    m_mr = compute_dual_clock_metrics(w1_const, r_mr, z_fund, vr1, ts_1h)
    assert m_mr['vr_4h_over_4x1h'] < 0.40
    assert m_mr['sr_1x_4h_equiv'] > m_mr['sr_1x_1h'] * 1.25

    # Trending blocks (+, +, +, +, -, -, -, -) + positive drift => VR > 1 => SR_1h OVERSTATES SR_4h_equiv by ~sqrt(VR)!
    r_tr = np.zeros((T1, 8), dtype=np.float64)
    block_sign = np.where((np.arange(T1) // 4) % 2 == 0, 1.0, -1.0)
    r_tr[:, 0] = 0.002 + 0.010 * block_sign
    m_tr = compute_dual_clock_metrics(w1_const, r_tr, z_fund, vr1, ts_1h)
    assert m_tr['vr_4h_over_4x1h'] > 2.50
    assert m_tr['sr_1x_1h'] > m_tr['sr_1x_4h_equiv'] * 1.25
    # Verify Lo-MacKinlay identity: SR_1h / SR_4h_equiv ≈ sqrt(VR)
    assert abs(m_tr['clock_sr_ratio_1h_over_4h'] - np.sqrt(m_tr['vr_4h_over_4x1h'])) < 0.25


def test_v18_pre_delisting_winddown_targets_only_collapsed_coins_and_keeps_invariants():
    """Verify Stage 0 wind-down smoothly unwinds a dying pre-delisting coin while leaving healthy midcaps 100% untouched."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
        apply_v18_delisting_winddown,
        make_v18_4h_opt10_callable,
        make_v18_1h_opt10_callable,
    )
    from types import SimpleNamespace

    ts_4h, ts_1h, al4, al1, qv4, vr4, _, w4, cf1, _, _ = _make_synthetic_market(seed=20260811, T4=24, N=8)
    # Healthy midcap (col 3): steady $2M/4h with a 1-bar quiet dip to $100k at bar 10 (must NOT false-trigger!)
    # Dying coin (col 6): $2M/4h -> collapses to $30k/4h on bars 18..23!
    qv4_test = qv4.copy()
    qv4_test[:, 3] = 2.0e6
    qv4_test[10, 3] = 1.0e5
    qv4_test[:18, 6] = 2.0e6
    qv4_test[18:, 6] = 3.0e4
    w4_test = np.zeros((24, 8), dtype=np.float32)
    w4_test[2:] = np.array([0.08, -0.08, 0.05, -0.05, 0.05, -0.05, 0.06, -0.06], dtype=np.float32)
    w4_test = np.where(al4, w4_test, 0.0).astype(np.float32)

    w_wd, diag = apply_v18_delisting_winddown(w4_test, al4, qv4_test, LOCKED_V18_DEFAULT_25M_CFG, return_diagnostics=True)
    assert diag['n_winddown_coin_bars'] > 0
    # Dying coin col 6 must smoothly unwind toward 0 at bar 21 (before delisting!)
    assert abs(float(w_wd[21, 6])) < abs(float(w4_test[21, 6])) * 0.55
    # Healthy midcap col 3 must remain completely untouched even on its 1-bar quiet dip at bar 10!
    assert abs(float(w_wd[10, 3]) - float(w4_test[10, 3])) < 1e-6
    # Exact 0.00e+00 prefix causality on Stage 0 wind-down
    qv4_fut = qv4_test.copy()
    qv4_fut[16:] = 1.0e3
    w_wd_fut = apply_v18_delisting_winddown(w4_test, al4, qv4_fut, LOCKED_V18_DEFAULT_25M_CFG)
    assert float(np.max(np.abs(w_wd[:16] - w_wd_fut[:16]))) == 0.0

    # Verify exact 0.00e+00 sign-odd & 0.00e+00 coin-perm on Opt-10 live-callable adapters!
    syms = [f'COIN{i}USDT' for i in range(8)]
    b4_mock = SimpleNamespace(symbols=syms, alive=al4, vol_ref=vr4, timestamps=ts_4h)
    b1_mock = SimpleNamespace(
        symbols=syms, alive=al1, timestamps=ts_1h,
        odd_names=['c_fund_last'], X_odd=cf1[:, :, None],
    )
    fn4 = make_v18_4h_opt10_callable(qv4_test, syms, LOCKED_V18_INST_100M_CFG)
    fn1 = make_v18_1h_opt10_callable(b4_mock, qv4_test, LOCKED_V18_INST_100M_CFG)

    w4_a = fn4(b4_mock, w4_test)
    w4_f = fn4(b4_mock, (-w4_test).astype(np.float32))
    assert float(np.max(np.abs(w4_a + w4_f))) == 0.0

    w1_in = upsample_4h_to_1h_causal_v18(w4_a, ts_4h, ts_1h)
    w1_a = fn1(b1_mock, w1_in)
    b1_flip = SimpleNamespace(
        symbols=syms, alive=al1, timestamps=ts_1h,
        odd_names=['c_fund_last'], X_odd=(-cf1[:, :, None]).astype(np.float32),
    )
    w1_f = fn1(b1_flip, (-w1_in).astype(np.float32))
    assert float(np.max(np.abs(w1_a + w1_f))) == 0.0

    perm = np.array([3, 7, 1, 5, 0, 6, 2, 4], dtype=np.int64)
    inv = np.argsort(perm)
    b1_perm = SimpleNamespace(
        symbols=[syms[i] for i in perm], alive=al1[:, perm], timestamps=ts_1h,
        odd_names=['c_fund_last'], X_odd=cf1[:, perm, None],
    )
    w1_p = fn1(b1_perm, w1_in[:, perm])
    assert float(np.max(np.abs(w1_a - w1_p[:, inv]))) == 0.0


def test_v18_bundle_quote_vol_reconstruction_and_opt11_hook():
    """Verify bundle-native X_even quote_vol fallback (for Colab without data/ CSVs) & Opt-11 drop-in hook."""
    from types import SimpleNamespace
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
        apply_v18_for_opt11,
        make_v18_4h_opt10_callable,
        resolve_causal_4h_quote_vol,
    )

    rng = np.random.default_rng(20260824)
    ts_4h, _, al4, _, _, vr4, _, w4, _, _, _ = _make_synthetic_market(seed=20260824, T4=24, N=8)
    x_even = np.zeros((24, 8, 24), dtype=np.float32)
    x_even[:, :, 5] = rng.uniform(-0.8, 0.8, size=(24, 8)).astype(np.float32)  # qv_z
    x_even[:, :, 6] = np.linspace(1.0, -1.0, 8, dtype=np.float32)[None, :]    # qv_rk (BTC -> thin alt)
    syms = [f'COIN{i}USDT' for i in range(8)]
    b4 = SimpleNamespace(symbols=syms, alive=al4, vol_ref=vr4, X_even=x_even, timestamps=ts_4h)

    qv, src = resolve_causal_4h_quote_vol(b4, data_dir='/nonexistent_colab_sandbox_dir')
    assert src == 'bundle_X_even_qv_rk_qv_z_proxy'
    assert qv.shape == (24, 8) and float(np.mean(qv[:, 0])) > float(np.mean(qv[:, 7])) * 10.0

    # Opt-11 drop-in hook works cleanly without raw CSVs and preserves 0.00e+00 sign-odd & Hard C0
    w_a, src_a = apply_v18_for_opt11(b4, w4, quote_vol_4h=None, target_aum_usd=25e6)
    w_f, _ = apply_v18_for_opt11(b4, (-w4).astype(np.float32), quote_vol_4h=None, target_aum_usd=25e6)
    assert src_a == 'bundle_X_even_qv_rk_qv_z_proxy'
    assert float(np.max(np.abs(w_a + w_f))) == 0.0
    assert float(np.max(np.abs(np.sum(w_a.astype(np.float64), axis=1)))) <= 0.05 + 1e-6

    # Prefix-slice safety on make_v18_4h_opt10_callable (both with qv_ref=None and qv_ref provided)
    fn4_auto = make_v18_4h_opt10_callable(None, syms, LOCKED_V18_DEFAULT_25M_CFG)
    w_full = fn4_auto(b4, w4)
    w_half = fn4_auto(b4, w4[:12])
    assert float(np.max(np.abs(w_full[:12] - w_half))) == 0.0


def test_v18_notional_weighted_twap_prevents_single_outlier_drag_and_legacy_colab_fallback():
    """Verify 1 thin midcap outlier does not drag 7 liquid coins into K=4 TWAP, while obeying MaxP<=100% & Colab fallback."""
    from types import SimpleNamespace
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
        load_causal_4h_quote_vol,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
        apply_v18_1h_scale_adaptive_twap_pov,
    )

    T1, N = 32, 8
    ts_1h = pd.date_range('2024-01-01 00:00:00', periods=T1, freq='1h')
    al1 = np.ones((T1, N), dtype=bool)
    # 7 ultra-liquid coins ($50M/1h) + 1 ultra-thin coin ($150k/1h)
    v1 = np.tile(np.array([50e6] * 7 + [1.5e5], dtype=np.float64), (T1, 1))
    # Construct a C0-valid step change at bar 7 (hr=7, 4h boundary)
    w1 = np.zeros((T1, N), dtype=np.float32)
    w1[3:7] = np.array([0.08, -0.08, 0.08, -0.08, 0.08, -0.08, 0.01, -0.01], dtype=np.float32)
    w1[7:] = np.array([-0.08, 0.08, -0.08, 0.08, -0.08, 0.08, -0.005, 0.005], dtype=np.float32)

    cfg_nw = V18AdaptiveExecConfig(target_aum_usd=5e6, twap_use_notional_weighted_part=True)
    cfg_mx = V18AdaptiveExecConfig(target_aum_usd=5e6, twap_use_notional_weighted_part=False)
    w_nw, diag_nw = apply_v18_1h_scale_adaptive_twap_pov(w1, al1, ts_1h, v1, cfg_nw, return_diagnostics=True)
    w_mx, diag_mx = apply_v18_1h_scale_adaptive_twap_pov(w1, al1, ts_1h, v1, cfg_mx, return_diagnostics=True)

    # Legacy max_part drags all 8 coins into K=4 because coin 7 has p = 5M*0.015/150k = 0.50 >= 0.06;
    # V18 notional-weighted eff_part keeps the 7 liquid coins on fast K=1 while clamping coin 7 individually!
    assert diag_mx['k_histogram'].get('4', 0) >= 1
    assert diag_nw['k_histogram'].get('1', 0) >= 1 and diag_nw['k_histogram'].get('4', 0) == 0
    # Verify exact MaxP <= 100.00% on ALL bars including Day-1 cold-start ramp-in AND exact 0.00e+00 sign-odd!
    wp_all = np.vstack([np.zeros((1, N), dtype=np.float64), w_nw[:-1].astype(np.float64)])
    dw_all = np.abs(w_nw.astype(np.float64) - wp_all)
    assert float(np.max((5e6 * dw_all) / v1) * 100.0) <= 100.05
    w_nw_f = apply_v18_1h_scale_adaptive_twap_pov((-w1).astype(np.float32), al1, ts_1h, v1, cfg_nw)
    assert float(np.max(np.abs(w_nw + w_nw_f))) == 0.0

    # Verify legacy execution_opt.load_causal_4h_quote_vol cleanly falls back when data_dir is absent (Colab Phase 1!)
    x_even = np.zeros((12, 8, 24), dtype=np.float32)
    x_even[:, :, 6] = np.linspace(1.0, -1.0, 8, dtype=np.float32)[None, :]
    b_mock = SimpleNamespace(symbols=[f'C{i}USDT' for i in range(8)], alive=np.ones((12, 8), dtype=bool), X_even=x_even)
    qv_fb = load_causal_4h_quote_vol(b_mock, data_dir='/nonexistent_colab_dir')
    assert qv_fb.shape == (12, 8) and float(np.min(qv_fb)) >= 5e4

    # Verify all 7 acceptance_assertions in colab_bench_spec.json evaluate cleanly against exact report schema!
    import json
    from pathlib import Path
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.run_v18_colab_bench import (
        verify_colab_report,
    )

    spec_p = Path(__file__).with_name('colab_bench_spec.json')
    spec = json.loads(spec_p.read_text(encoding='utf-8'))
    mock_report = {
        'version': 'v18_adaptive_exec',
        'job1_u16_dual_clock_matrix': {
            'MockModel': {
                'pure_opt08_v18__aum100M': {
                    'stage_attribution': {'w1_stage4_twap_pov': {'sr_1x_4h_equiv': 2.5, 'vr_4h_over_4x1h': 1.0}},
                    'capacity_split_ac': {'aum_curve': {'$100M': {'max_1h_part_pct': 99.8}}},
                }
            }
        },
        'job2_u44_u60_scale_adaptive_audit': {
            'benchmarks': {
                'u44_liq2m_from_u60__v18_adaptive_5M': {'sr_1x': 2.4},
                'u44_liq2m_from_u60__legacy_hardcoded25m': {'sr_1x': 2.1},
            }
        },
        'job3_plateau_and_stress': {'u44_3x3_scale_adaptive_plateau': [{'sr_1x_4h': 2.3}] * 9},
        'job4_live_operational_and_opt10_cert': {
            'opt10_live_callable_cert': {
                'stage4h_odd_diff': 0.0,
                'stage4h_prefix_causality_diff': 0.0,
                'stage1h_odd_diff': 0.0,
                'stage1h_perm_diff': 0.0,
            }
        },
    }
    ver = verify_colab_report(mock_report, spec)
    assert ver['all_passed'] and ver['n_passed'] == len(spec['acceptance_assertions']) == 7




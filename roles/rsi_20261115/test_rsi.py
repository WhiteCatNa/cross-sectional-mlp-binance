"""Contract, causality, MPS, and Pandas-3 verification tests for the RSI engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from roles.rsi_20261115 import ROOT
from roles.rsi_20261115.causal_data import CausalDynamicMarket, build_or_load_cache, verify_prefix_invariance
from roles.rsi_20261115.diagnostics import signal_health_report
from roles.rsi_20261115.knowledge_base import KnowledgeBase
from roles.rsi_20261115.models_rsi import (
    CausalCrossTFT,
    CausalDualScaleITransformer,
    CausalSmoothITransformer,
    CrossSectionalGatedMLP,
    causal_daily_score_ema,
    causal_ewma_3d,
    causal_online_meta_ensemble,
    causal_recursive_residual_corrector,
)
from roles.rsi_20261115.registry import register_generation, verify_generation_seal


def test_causal_market_enforces_lag2_and_prefix_invariance():
    with pytest.raises(ValueError, match='extras_lag_days=2'):
        CausalDynamicMarket(['BTCUSDT', 'ETHUSDT'], data_dir=ROOT / 'data', extras=True, extras_lag_days=0)
    res = verify_prefix_invariance()
    assert res['status'] == 'passed'
    assert len(res['checks']) == 2


def test_cache_and_strict_future_perturbation_invariance():
    cache = build_or_load_cache(forward=False)
    T, N, _ = cache['F24_v2'].shape
    rng = np.random.default_rng(7)
    s1 = rng.normal(size=(T, N))
    s2 = rng.normal(size=(T, N))
    t_cut = 1350  # Well inside M after >120 settled days.

    # Original causal run.
    b_orig, w_orig, _ = causal_online_meta_ensemble({'m1': s1, 'm2': s2}, cache, min_settled=60)
    c_orig = causal_recursive_residual_corrector(b_orig, [s1, s2], cache, min_settled=60)

    # Perturb everything strictly not yet settled at t_cut:
    # Any u with label_end1[u] > ts[t_cut] or label_end7[u] > ts[t_cut], plus features >= t_cut + 1.
    ts_cut = int(cache['timestamps_ns'][t_cut])
    unsettled_1 = cache['label_end1_ns'] > ts_cut
    unsettled_7 = cache['label_end7_ns'] > ts_cut

    f24_pert = np.array(cache['F24_v2'], copy=True)
    f24_pert[t_cut + 1:] = 9.0
    fwd1_pert = np.array(cache['fwd1'], copy=True)
    fwd1_pert[unsettled_1] = -0.99
    fwd7_pert = np.array(cache['fwd7'], copy=True)
    fwd7_pert[unsettled_7] = 5.0
    yz_pert = np.array(cache['Yz'], copy=True)
    yz_pert[unsettled_7] = -3.0

    cache_pert = dict(cache)
    cache_pert.update({'F24_v2': f24_pert, 'fwd1': fwd1_pert, 'fwd7': fwd7_pert, 'Yz': yz_pert})
    s1_p = s1.copy()
    s2_p = s2.copy()
    s1_p[t_cut + 1:] = 4.0
    s2_p[t_cut + 1:] = -4.0

    b_pert, w_pert, _ = causal_online_meta_ensemble({'m1': s1_p, 'm2': s2_p}, cache_pert, min_settled=60)
    c_pert = causal_recursive_residual_corrector(b_pert, [s1_p, s2_p], cache_pert, min_settled=60)

    assert np.array_equal(w_orig[:t_cut + 1], w_pert[:t_cut + 1])
    assert np.array_equal(b_orig[:t_cut + 1], b_pert[:t_cut + 1], equal_nan=True)
    assert np.array_equal(c_orig[:t_cut + 1], c_pert[:t_cut + 1], equal_nan=True)

    # Verify hybrid top-k + anchor mode and self-gated corrector invariance too.
    bh_orig, wh_orig, _ = causal_online_meta_ensemble(
        {'m1': s1, 'm2': s2}, cache, min_settled=60, eval_mode='hybrid', anchor_name='m1', anchor_floor=0.4,
    )
    ch_orig = causal_recursive_residual_corrector(bh_orig, [s1, s2], cache, min_settled=60, self_gate=True)
    bh_pert, wh_pert, _ = causal_online_meta_ensemble(
        {'m1': s1_p, 'm2': s2_p}, cache_pert, min_settled=60, eval_mode='hybrid', anchor_name='m1', anchor_floor=0.4,
    )
    ch_pert = causal_recursive_residual_corrector(bh_pert, [s1_p, s2_p], cache_pert, min_settled=60, self_gate=True)
    assert np.array_equal(wh_orig[:t_cut + 1], wh_pert[:t_cut + 1])
    assert np.array_equal(bh_orig[:t_cut + 1], bh_pert[:t_cut + 1], equal_nan=True)
    assert np.array_equal(ch_orig[:t_cut + 1], ch_pert[:t_cut + 1], equal_nan=True)


def test_rsi_models_forward_backward_on_active_device():
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    B, N, L, C = 8, 60, 63, 24
    x = torch.randn(B, N, L, C, device=dev)
    m = torch.ones(B, N, dtype=torch.bool, device=dev)
    m[:, -5:] = False

    itrans = CausalDualScaleITransformer(C, d_model=32, heads=4, layers=2).to(dev)
    out = itrans(x, m)
    assert out.shape == (B, N, 7)
    assert torch.isfinite(out).all()
    out.square().mean().backward()

    # Zero-variance constant sequences (e.g. forward-filled) must still yield finite gradients.
    itrans.zero_grad()
    x_const = torch.zeros(B, N, L, C, device=dev)
    out_c = itrans(x_const, m)
    out_c.square().mean().backward()
    for p in itrans.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    mlp = CrossSectionalGatedMLP(48, hidden=64).to(dev)
    xm = torch.randn(B, N, 48, device=dev)
    out_m = mlp(xm, m)
    assert out_m.shape == (B, N, 7)
    assert torch.isfinite(out_m).all()
    out_m.square().mean().backward()

    smooth_it = CausalSmoothITransformer(C, seq_len=L, d_model=32, heads=4, layers=2).to(dev)
    out_s = smooth_it(x, m)
    assert out_s.shape == (B, N, 7)
    assert torch.isfinite(out_s).all()
    out_s.square().mean().backward()

    ctft = CausalCrossTFT(C, d_model=16, d_var=8, heads=4).to(dev)
    out_ct = ctft(x, m)
    assert out_ct.shape == (B, N, 7)
    assert torch.isfinite(out_ct).all()
    out_ct.square().mean().backward()
    for p in ctft.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    cache = build_or_load_cache(forward=False)
    rng = np.random.default_rng(19)
    raw = np.where(cache['mask'], rng.normal(size=cache['mask'].shape), np.nan)
    raw_pert = raw.copy()
    cut = 1500
    raw_pert[cut + 1:] += 3.0
    e1 = causal_daily_score_ema(raw, cache['mask'], cache['timestamps'], 0.40)
    e2 = causal_daily_score_ema(raw_pert, cache['mask'], cache['timestamps'], 0.40)
    np.testing.assert_allclose(e1[:cut + 1], e2[:cut + 1], rtol=0, atol=1e-12, equal_nan=True)


def test_diagnostics_pandas3_safe():
    import json
    cache = build_or_load_cache(forward=False)
    rng = np.random.default_rng(11)
    scores = np.where(cache['mask'], rng.normal(size=cache['mask'].shape), np.nan)
    rep = signal_health_report(scores, cache, ref_scores=scores, name='random_smoke')
    assert 'M_all' in rep['regimes']
    assert np.isfinite(rep['regimes']['M_all']['ic16_7d'])
    json.dumps(rep, allow_nan=False)


def test_registry_and_kb_roundtrip(tmp_path):
    kb = KnowledgeBase(root=tmp_path)
    assert kb.kb_path.is_file() and kb.md_path.is_file()
    reg = register_generation('test_gen', 99, 'smoke hypothesis', {'a': 1}, 'cid', root=tmp_path)
    assert 'protocol_sha256' in reg
    verified = verify_generation_seal('test_gen', root=tmp_path)
    assert verified['protocol_sha256'] == reg['protocol_sha256']
    kb.record_generation({'gen_num': 1, 'gen_id': 'test_gen', 'decision': 'KEEP_INSIGHT',
                          'hypothesis': 'smoke', 'summary': {'neural_1x_sharpe': 1.7}, 'finding': 'ok'})
    assert (tmp_path / 'generations.jsonl').is_file()


def test_causal_ewma_3d_prefix_invariance():
    rng = np.random.default_rng(7)
    arr = rng.normal(size=(120, 12, 8)).astype(np.float32)
    pert = arr.copy()
    cut = 75
    pert[cut + 1:] += 5.0
    e1 = causal_ewma_3d(arr, 3.0)
    e2 = causal_ewma_3d(pert, 3.0)
    np.testing.assert_allclose(e1[:cut + 1], e2[:cut + 1], rtol=0, atol=1e-7)


def test_net_neutral_risk_controls_strictly_causal_and_neutral():
    from roles.rsi_20261115.evaluators import ExecutionHarness, audit_replay, replay_with_risk_controls
    cache = build_or_load_cache(forward=False)
    h = ExecutionHarness(cache)
    w16_10 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g10.npy', allow_pickle=False)
    w16_ex = h.to_exec(w16_10)
    spec = {'neural_weights': {'w16': 1.0}, 'factor_key': None, 'neural_fraction': 1.0}
    rep_dn = replay_with_risk_controls(
        h.exec_market, h.exec_data, {'w16': w16_ex}, spec, '2024-01-01', '2024-04-01',
        cost_multiplier=1, cov_halflife=25, cov_shrink=0.25, band=0.005,
        net_neutral_mode='dollar_neutral',
    )
    aud = audit_replay(rep_dn, 1, list(h.exec_market.symbols), h.canon, '2024-01-01')
    assert aud['max_ex_ante_vol'] <= 0.05 + 1e-9
    # True dollar neutrality cuts mean absolute net exposure drastically below baseline's ~+0.08
    assert abs(float(rep_dn.decisions['net'].mean())) < 0.02

    rep_bear = replay_with_risk_controls(
        h.exec_market, h.exec_data, {'w16': w16_ex}, spec, '2024-01-01', '2024-04-01',
        cost_multiplier=1, cov_halflife=25, cov_shrink=0.25, band=0.005,
        net_neutral_mode='bear_vol_cut', bear_ma_days=50, bear_tvol=0.030,
    )
    aud_b = audit_replay(rep_bear, 1, list(h.exec_market.symbols), h.canon, '2024-01-01')
    assert aud_b['max_ex_ante_vol'] <= 0.05 + 1e-9


def test_gen10_conviction_and_smooth_neutral_causality_and_caps():
    import pandas as pd
    from roles.rsi_20261115.evaluators import ExecutionHarness, audit_replay, replay_with_risk_controls
    cache = build_or_load_cache(forward=False)
    h = ExecutionHarness(cache)
    w16_08 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g08.npy', allow_pickle=False)
    w16_ex = h.to_exec(w16_08)
    scores = {'w16': w16_ex, 'w16_s': w16_ex, 'struct': h.struct_exec}
    spec = {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60}
    emas = {'w16': 0.45, 'w16_s': 0.25}

    for nmode, smode in [
        ('dual_ma_neutral', 'no_reinflate'),
        ('cont_trend_neutral', 'conviction_gate'),
        ('dollar_neutral', 'no_reinflate'),
    ]:
        rep = replay_with_risk_controls(
            h.exec_market, h.exec_data, scores, spec, '2024-01-01', '2024-04-01',
            cost_multiplier=1, cov_halflife=25, cov_shrink=0.25, band=0.007,
            score_ema_alphas=emas, net_neutral_mode=nmode, sleeve_combine_mode=smode,
        )
        aud = audit_replay(rep, 1, list(h.exec_market.symbols), h.canon, '2024-01-01')
        assert aud['status'] == 'passed'
        assert aud['max_ex_ante_vol'] <= 0.05 + 1e-9

    # Strict causality check: mutating future BTC closes after 2024-02-15 must produce identical weights <= 2024-02-15
    rep_ref = replay_with_risk_controls(
        h.exec_market, h.exec_data, scores, spec, '2024-01-01', '2024-03-01',
        cost_multiplier=1, cov_halflife=25, cov_shrink=0.25, band=0.007,
        score_ema_alphas=emas, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='no_reinflate',
    )
    orig_close = h.exec_market.close.copy()
    cut_ts = pd.Timestamp('2024-02-15 00:00:00')
    cut_idx = int(h.exec_market.index.searchsorted(cut_ts))
    try:
        h.exec_market.close[cut_idx + 1:] *= 0.25
        rep_mut = replay_with_risk_controls(
            h.exec_market, h.exec_data, scores, spec, '2024-01-01', '2024-03-01',
            cost_multiplier=1, cov_halflife=25, cov_shrink=0.25, band=0.007,
            score_ema_alphas=emas, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='no_reinflate',
        )
    finally:
        h.exec_market.close[:] = orig_close
    syms = list(h.exec_market.symbols)
    w_cols = [f'w_{s}' for s in syms]
    d1 = rep_ref.decisions
    d2 = rep_mut.decisions
    mask = pd.to_datetime(d1['signal_time']) <= cut_ts
    np.testing.assert_allclose(d1.loc[mask, w_cols].to_numpy(float), d2.loc[mask, w_cols].to_numpy(float), rtol=0, atol=1e-12)


def test_gen11_dual_universe_causality_tiered_slippage_and_caps():
    import pandas as pd
    from institutional_signals import structured_carry_momentum_scores
    from roles.rsi_20261115.causal_data import load_execution_market, map_panel_to_exec, protocol_metadata
    from roles.rsi_20261115.evaluators import replay_dual_universe

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    td_set = set(td_syms)
    cache = build_or_load_cache(forward=False)
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    w16_08 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g08.npy', allow_pickle=False)
    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_08)
    struct_60 = structured_carry_momentum_scores(mkt60)

    # 1. C0 caps + tiered slippage + dollar neutrality check
    rep = replay_dual_universe(
        mkt60, data60, w16_60, struct_60, td_syms, '2024-01-01', '2024-03-01',
        cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
    )
    syms = list(mkt60.symbols)
    w_cols = [f'w_{s}' for s in syms]
    w_mat = rep.decisions[w_cols].to_numpy(float)
    assert float(np.abs(w_mat).sum(axis=1).max()) <= 3.0 + 1e-9
    assert float(np.abs(w_mat.sum(axis=1)).max()) <= 0.5 + 1e-9
    assert float(np.abs(w_mat).max()) <= 0.2 + 1e-9
    assert float(rep.decisions['ex_ante_vol'].max()) <= 0.05 + 1e-9
    assert ((rep.decisions['execution_time'] - rep.decisions['signal_time']) == pd.Timedelta(hours=4)).all()

    # 2. Tier-1 neural isolation check: with broad_struct_weight=0.0, all non-Tier-1 weights must be strictly 0
    rep_t1 = replay_dual_universe(
        mkt60, data60, w16_60, struct_60, td_syms, '2024-01-01', '2024-02-01',
        cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='canonical', broad_struct_weight=0.0,
    )
    non_t1_cols = [f'w_{s}' for s in syms if s not in td_set]
    assert float(np.abs(rep_t1.decisions[non_t1_cols].to_numpy(float)).max()) == 0.0

    # 3. Strict causality check: mutating all 60 coins' closes after 2024-02-01 must not affect weights <= 2024-02-01
    orig_close = mkt60.close.copy()
    cut_ts = pd.Timestamp('2024-02-01 00:00:00')
    cut_idx = int(mkt60.index.searchsorted(cut_ts))
    try:
        mkt60.close[cut_idx + 1:] *= 0.30
        rep_mut = replay_dual_universe(
            mkt60, data60, w16_60, struct_60, td_syms, '2024-01-01', '2024-03-01',
            cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
            sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
        )
    finally:
        mkt60.close[:] = orig_close
    d1, d2 = rep.decisions, rep_mut.decisions
    mask = pd.to_datetime(d1['signal_time']) <= cut_ts
    np.testing.assert_allclose(d1.loc[mask, w_cols].to_numpy(float), d2.loc[mask, w_cols].to_numpy(float), rtol=0, atol=1e-12)


def test_gen12_sota_architectures_finite_and_causal():
    import torch
    from roles.rsi_20261115.models_rsi import (
        CausalMambaStock, CausalTimeMixer, CrossSectionalTabM, MarketGuidedMASTER,
    )
    torch.set_num_threads(2)
    B, N, L63, L21, C, F72 = 3, 12, 63, 21, 14, 72
    m = torch.ones(B, N, dtype=torch.bool)
    m[:, -2:] = False

    for model, x in [
        (CrossSectionalTabM(F72, hidden=32, k=4), torch.randn(B, N, F72)),
        (MarketGuidedMASTER(C, d_model=16, heads=4), torch.randn(B, N, L21, C)),
        (CausalTimeMixer(C, seq_len=L63, d_model=16), torch.randn(B, N, L63, C)),
        (CausalMambaStock(C, d_model=16, d_state=4), torch.randn(B, N, L21, C)),
    ]:
        model.zero_grad()
        out = model(x, m)
        assert out.shape == (B, N, 7)
        assert torch.isfinite(out).all()
        out.square().mean().backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_gen13_smooth_cross_mamba_causality():
    from roles.rsi_20261115.models_rsi import CausalSmoothCrossMamba, _build_grid_inputs, _select_device

    dev = _select_device('auto')
    B, N, L, C = 4, 16, 21, 72
    model = CausalSmoothCrossMamba(C, d_model=24, d_state=8, heads=4, dropout=0.25).to(dev)
    with torch.no_grad():
        # Exercise non-zero cross_alpha to verify cross-coin mask isolation even when gate is active
        model.cross_alpha.fill_(0.5)
    model.eval()

    x = torch.randn(B, N, L, C, device=dev)
    m = torch.ones(B, N, dtype=torch.bool, device=dev)
    m[:, -3:] = False

    out = model(x, m)
    assert out.shape == (B, N, 7)
    assert torch.isfinite(out).all()

    # 1. Masked coin isolation: perturbing masked coins must not alter valid coins' predictions
    x_mask_pert = x.clone()
    x_mask_pert[:, -3:, :, :] = 99.0
    out_mp = model(x_mask_pert, m)
    assert torch.allclose(out[:, :-3, :], out_mp[:, :-3, :], rtol=0, atol=1e-5)

    # 2. Training forward/backward finiteness including zero-variance sequence
    model.train()
    model.zero_grad()
    out_tr = model(x, m)
    out_tr.square().mean().backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    model.zero_grad()
    out_zero = model(torch.zeros_like(x), m)
    out_zero.square().mean().backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # 3. F24_sm72 prefix causality invariance under future feature perturbation
    cache = build_or_load_cache(forward=False)
    _, seq_orig, n_ch = _build_grid_inputs(cache, is_sequence=True, feature_key='F24_sm72')
    assert n_ch == 72
    cut = 1400
    f24_pert = np.array(cache['F24_v2'], copy=True)
    f24_pert[cut + 1:] = 7.5
    cache_pert = dict(cache)
    cache_pert['F24_v2'] = f24_pert
    _, seq_pert, _ = _build_grid_inputs(cache_pert, is_sequence=True, feature_key='F24_sm72')
    np.testing.assert_allclose(seq_orig[:cut + 1], seq_pert[:cut + 1], rtol=0, atol=1e-7)


def test_gen14_causal_ridge_prefix_invariance():
    from roles.rsi_20261115.models_rsi import causal_walkforward_ridge_panel

    cache = build_or_load_cache(forward=False)
    r10_orig, r08_orig = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)

    ts = cache['timestamps']
    cut_ts = pd.Timestamp('2025-01-01')
    m2024 = (ts >= pd.Timestamp('2024-01-01')) & (ts < cut_ts)
    assert int(m2024.sum()) > 300
    assert np.isfinite(r10_orig[m2024][cache['mask'][m2024]]).all()

    cut_ns = int(cut_ts.value)
    unsettled = (cache['timestamps_ns'] >= cut_ns) | (cache['label_end7_ns'] >= cut_ns)
    x38_pert = np.array(cache['X38'], copy=True)
    x38_pert[ts >= cut_ts] = 2.5
    f24_pert = np.array(cache['F24_v2'], copy=True)
    f24_pert[ts >= cut_ts] = -2.5
    yz_pert = np.array(cache['Yz'], copy=True)
    yz_pert[unsettled] = 4.0

    cache_pert = dict(cache)
    cache_pert.update({'X38': x38_pert, 'F24_v2': f24_pert, 'Yz': yz_pert})
    r10_pert, r08_pert = causal_walkforward_ridge_panel(cache_pert, feature_key='X_sm72', alpha=300.0)

    np.testing.assert_allclose(r10_orig[m2024], r10_pert[m2024], rtol=0, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(r08_orig[m2024], r08_pert[m2024], rtol=0, atol=1e-6, equal_nan=True)


def test_gen15_dual_universe_multi_arch_causality_and_caps():
    from institutional_signals import structured_carry_momentum_scores
    from roles.rsi_20261115.causal_data import load_execution_market, map_panel_to_exec, protocol_metadata
    from roles.rsi_20261115.evaluators import replay_dual_universe
    from roles.rsi_20261115.models_rsi import causal_walkforward_ridge_panel

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    td_set = set(td_syms)
    cache = build_or_load_cache(forward=False)
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')

    w16_08 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g08.npy', allow_pickle=False)
    _, ridge_08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_08)
    ridge_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, ridge_08)
    struct_60 = structured_carry_momentum_scores(mkt60)

    n_dict = {'w16': w16_60, 'w16_s': w16_60, 'ridge': ridge_60}
    n_wts = {'w16': 1.2, 'w16_s': 0.6, 'ridge': 0.4}
    n_emas = {'w16': 0.45, 'w16_s': 0.25, 'ridge': 0.50}

    rep = replay_dual_universe(
        mkt60, data60, n_dict, struct_60, td_syms, '2024-01-01', '2024-03-01',
        cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='no_reinflate', non_tier1_slippage=0.0009,
        neural_weights=n_wts, neural_ema_alphas=n_emas,
        dd_trigger=-0.015, corr_trigger=0.72, intra_neural_mode='no_reinflate',
    )
    syms = list(mkt60.symbols)
    w_cols = [f'w_{s}' for s in syms]
    w_mat = rep.decisions[w_cols].to_numpy(float)
    assert float(np.abs(w_mat).sum(axis=1).max()) <= 3.0 + 1e-9
    assert float(np.abs(w_mat.sum(axis=1)).max()) <= 0.5 + 1e-9
    assert float(np.abs(w_mat).max()) <= 0.2 + 1e-9
    assert float(rep.decisions['ex_ante_vol'].max()) <= 0.05 + 1e-9
    assert ((rep.decisions['execution_time'] - rep.decisions['signal_time']) == pd.Timedelta(hours=4)).all()

    # Tier-1 isolation when broad_struct_weight=0.0
    rep_t1 = replay_dual_universe(
        mkt60, data60, n_dict, struct_60, td_syms, '2024-01-01', '2024-02-01',
        cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='canonical', broad_struct_weight=0.0,
        neural_weights=n_wts, neural_ema_alphas=n_emas,
    )
    non_t1_cols = [f'w_{s}' for s in syms if s not in td_set]
    assert float(np.abs(rep_t1.decisions[non_t1_cols].to_numpy(float)).max()) == 0.0

    # Strict causality check against future closes perturbation
    orig_close = mkt60.close.copy()
    cut_ts = pd.Timestamp('2024-02-01 00:00:00')
    cut_idx = int(mkt60.index.searchsorted(cut_ts))
    try:
        mkt60.close[cut_idx + 1:] *= 0.25
        rep_mut = replay_dual_universe(
            mkt60, data60, n_dict, struct_60, td_syms, '2024-01-01', '2024-03-01',
            cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
            sleeve_combine_mode='no_reinflate', non_tier1_slippage=0.0009,
            neural_weights=n_wts, neural_ema_alphas=n_emas,
            dd_trigger=-0.015, corr_trigger=0.72, intra_neural_mode='no_reinflate',
        )
    finally:
        mkt60.close[:] = orig_close
    d1, d2 = rep.decisions, rep_mut.decisions
    mask = pd.to_datetime(d1['signal_time']) <= cut_ts
    np.testing.assert_allclose(d1.loc[mask, w_cols].to_numpy(float), d2.loc[mask, w_cols].to_numpy(float), rtol=0, atol=1e-12)


def test_gen16_causal_invvol_weights_prefix_invariance():
    from roles.rsi_20261115.causal_data import protocol_metadata
    from roles.rsi_20261115.evaluators import ExecutionHarness, audit_replay, replay_with_risk_controls
    from roles.rsi_20261115.models_rsi import causal_settled_invvol_weights

    cache = build_or_load_cache(forward=False)
    T, N = cache['mask'].shape
    rng = np.random.default_rng(42)
    s1 = rng.normal(size=(T, N))
    s2 = rng.normal(size=(T, N))
    t_cut = 1350
    ts_cut = int(cache['timestamps_ns'][t_cut])

    w_orig, names = causal_settled_invvol_weights(
        {'m1': s1, 'm2': s2}, cache, prior_weights={'m1': 0.7, 'm2': 0.3},
        halflife=60.0, prior_mix=0.35, min_settled=60,
    )
    assert names == ['m1', 'm2']
    assert np.allclose(w_orig.sum(axis=1), 1.0, atol=1e-9)
    assert np.all((w_orig >= 0.0) & (w_orig <= 1.0))

    unsettled_1 = cache['label_end1_ns'] > ts_cut
    fwd1_pert = np.array(cache['fwd1'], copy=True)
    fwd1_pert[unsettled_1] = -0.88
    cache_pert = dict(cache)
    cache_pert['fwd1'] = fwd1_pert
    s1_p = s1.copy()
    s2_p = s2.copy()
    s1_p[t_cut + 1:] = 5.0
    s2_p[t_cut + 1:] = -5.0

    w_pert, _ = causal_settled_invvol_weights(
        {'m1': s1_p, 'm2': s2_p}, cache_pert, prior_weights={'m1': 0.7, 'm2': 0.3},
        halflife=60.0, prior_mix=0.35, min_settled=60,
    )
    np.testing.assert_array_equal(w_orig[:t_cut + 1], w_pert[:t_cut + 1])

    # Verify replay_with_risk_controls accepts dynamic_neural_weights & enforces C0 caps + future invariance
    h = ExecutionHarness(cache)
    w16_08 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g08.npy', allow_pickle=False)
    w16_ex = h.to_exec(w16_08)
    offsets = h.exec_market.index.get_indexer(cache['timestamps'])
    dw1 = np.full(len(h.exec_market.index), np.nan, dtype=float)
    dw2 = np.full(len(h.exec_market.index), np.nan, dtype=float)
    dw1[offsets] = w_orig[:, 0]
    dw2[offsets] = w_orig[:, 1]
    rep = replay_with_risk_controls(
        h.exec_market, h.exec_data, {'m1': w16_ex, 'm2': w16_ex, 'struct': h.struct_exec},
        {'neural_weights': {'m1': 0.7, 'm2': 0.3}, 'factor_key': 'struct', 'neural_fraction': 0.60},
        '2024-01-01', '2024-03-01', cost_multiplier=1,
        cov_halflife=25, cov_shrink=0.25, band=0.007,
        net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate',
        dynamic_neural_weights={'m1': dw1, 'm2': dw2},
    )
    aud = audit_replay(rep, 1, list(h.exec_market.symbols), h.canon, '2024-01-01')
    assert aud['status'] == 'passed'
    assert aud['max_ex_ante_vol'] <= 0.05 + 1e-9


def test_gen17_orthogonal_prune_causality():
    from institutional_signals import structured_carry_momentum_scores
    from roles.rsi_20261115.causal_data import load_execution_market, map_panel_to_exec, protocol_metadata
    from roles.rsi_20261115.evaluators import replay_dual_universe
    from roles.rsi_20261115.models_rsi import causal_walkforward_ridge_panel

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    cache = build_or_load_cache(forward=False)
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')

    w16_08 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g08.npy', allow_pickle=False)
    _, ridge_08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_08)
    ridge_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, ridge_08)
    struct_60 = structured_carry_momentum_scores(mkt60)

    n_dict = {'w16': w16_60, 'w16_s': w16_60, 'ridge': ridge_60}
    n_wts = {'w16': 1.4, 'w16_s': 0.7, 'ridge': 0.3}
    n_emas = {'w16': 0.45, 'w16_s': 0.25, 'ridge': 0.25}

    rep_ref = replay_dual_universe(
        mkt60, data60, n_dict, struct_60, td_syms, '2024-01-01', '2024-03-01',
        cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
        neural_weights=n_wts, neural_ema_alphas=n_emas,
        dd_trigger=-0.015, corr_trigger=0.72,
    )
    cut_ts = pd.Timestamp('2024-02-01 00:00:00')
    cut_idx = int(mkt60.index.searchsorted(cut_ts))
    orig_close = mkt60.close.copy()
    try:
        mkt60.close[cut_idx + 1:] *= 0.40
        rep_mut = replay_dual_universe(
            mkt60, data60, n_dict, struct_60, td_syms, '2024-01-01', '2024-03-01',
            cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
            sleeve_combine_mode='conviction_gate', non_tier1_slippage=0.0009,
            neural_weights=n_wts, neural_ema_alphas=n_emas,
            dd_trigger=-0.015, corr_trigger=0.72,
        )
    finally:
        mkt60.close[:] = orig_close
    w_cols = [f'w_{s}' for s in mkt60.symbols]
    mask = pd.to_datetime(rep_ref.decisions['signal_time']) <= cut_ts
    np.testing.assert_allclose(
        rep_ref.decisions.loc[mask, w_cols].to_numpy(float),
        rep_mut.decisions.loc[mask, w_cols].to_numpy(float),
        rtol=0, atol=1e-12,
    )


def test_gen18_dual_no_reinflate_causality():
    """Verify dual no-reinflate (intra_neural + outer sleeve) obeys C0 caps, variance damping, and causality."""
    from institutional_signals import structured_carry_momentum_scores
    from roles.rsi_20261115.causal_data import load_execution_market, map_panel_to_exec, protocol_metadata
    from roles.rsi_20261115.evaluators import replay_dual_universe, replay_with_risk_controls
    from roles.rsi_20261115.models_rsi import causal_walkforward_ridge_panel

    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    cache = build_or_load_cache(forward=False)
    mkt16, data16 = load_execution_market(td_syms, ROOT / 'data', '2026-09-01')
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')

    w16_08 = np.load(ROOT / 'roles/rsi_20261115/runs/scores/width16_g08.npy', allow_pickle=False)
    _, ridge_08 = causal_walkforward_ridge_panel(cache, feature_key='X_sm72', alpha=300.0)
    struct_16 = structured_carry_momentum_scores(mkt16)
    struct_60 = structured_carry_momentum_scores(mkt60)

    n_wts = {'w16': 0.55, 'w16_s': 0.25, 'ridge': 0.20}
    n_emas = {'w16': 0.45, 'w16_s': 0.25, 'ridge': 0.25}
    w16_16 = map_panel_to_exec(cache['timestamps'], td_syms, mkt16, w16_08)
    ridge_16 = map_panel_to_exec(cache['timestamps'], td_syms, mkt16, ridge_08)
    sc_16 = {'w16': w16_16, 'w16_s': w16_16, 'ridge': ridge_16, 'struct': struct_16}
    spec_16 = {'neural_weights': n_wts, 'factor_key': 'struct', 'neural_fraction': 0.60}

    rep16_canon = replay_with_risk_controls(
        mkt16, data16, sc_16, spec_16, '2024-01-01', '2024-03-01',
        cov_halflife=25, cov_shrink=0.25, band=0.007, score_ema_alphas=n_emas,
        sleeve_combine_mode='canonical', intra_neural_mode='canonical',
    )
    rep16_dnr = replay_with_risk_controls(
        mkt16, data16, sc_16, spec_16, '2024-01-01', '2024-03-01',
        cov_halflife=25, cov_shrink=0.25, band=0.007, score_ema_alphas=n_emas,
        sleeve_combine_mode='no_reinflate', intra_neural_mode='no_reinflate',
    )
    assert rep16_dnr.decisions['ex_ante_vol'].max() <= 0.05 + 1e-6
    assert rep16_dnr.decisions['gross'].max() <= 3.0 + 1e-6
    assert rep16_dnr.decisions['net'].abs().max() <= 0.5 + 1e-6
    assert float(rep16_dnr.decisions['ex_ante_vol'].mean()) < float(rep16_canon.decisions['ex_ante_vol'].mean())

    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_08)
    ridge_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, ridge_08)
    n_dict_60 = {'w16': w16_60, 'w16_s': w16_60, 'ridge': ridge_60}
    rep60_ref = replay_dual_universe(
        mkt60, data60, n_dict_60, struct_60, td_syms, '2024-01-01', '2024-03-01',
        cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
        sleeve_combine_mode='no_reinflate', intra_neural_mode='no_reinflate',
        non_tier1_slippage=0.0009, neural_weights=n_wts, neural_ema_alphas=n_emas,
        dd_trigger=-0.015, corr_trigger=0.72,
    )
    cut_ts = pd.Timestamp('2024-02-01 00:00:00')
    cut_16 = int(mkt16.index.searchsorted(cut_ts))
    cut_60 = int(mkt60.index.searchsorted(cut_ts))
    orig16, orig60 = mkt16.close.copy(), mkt60.close.copy()
    try:
        mkt16.close[cut_16 + 1:] *= 0.35
        mkt60.close[cut_60 + 1:] *= 0.35
        rep16_mut = replay_with_risk_controls(
            mkt16, data16, sc_16, spec_16, '2024-01-01', '2024-03-01',
            cov_halflife=25, cov_shrink=0.25, band=0.007, score_ema_alphas=n_emas,
            sleeve_combine_mode='no_reinflate', intra_neural_mode='no_reinflate',
        )
        rep60_mut = replay_dual_universe(
            mkt60, data60, n_dict_60, struct_60, td_syms, '2024-01-01', '2024-03-01',
            cost_multiplier=1, min_dqv=20e6, net_neutral_mode='dollar_neutral',
            sleeve_combine_mode='no_reinflate', intra_neural_mode='no_reinflate',
            non_tier1_slippage=0.0009, neural_weights=n_wts, neural_ema_alphas=n_emas,
            dd_trigger=-0.015, corr_trigger=0.72,
        )
    finally:
        mkt16.close[:] = orig16
        mkt60.close[:] = orig60

    w16_cols = [f'w_{s}' for s in mkt16.symbols]
    m16 = pd.to_datetime(rep16_dnr.decisions['signal_time']) <= cut_ts
    np.testing.assert_allclose(
        rep16_dnr.decisions.loc[m16, w16_cols].to_numpy(float),
        rep16_mut.decisions.loc[m16, w16_cols].to_numpy(float),
        rtol=0, atol=1e-12,
    )
    w60_cols = [f'w_{s}' for s in mkt60.symbols]
    m60 = pd.to_datetime(rep60_ref.decisions['signal_time']) <= cut_ts
    np.testing.assert_allclose(
        rep60_ref.decisions.loc[m60, w60_cols].to_numpy(float),
        rep60_mut.decisions.loc[m60, w60_cols].to_numpy(float),
        rtol=0, atol=1e-12,
    )


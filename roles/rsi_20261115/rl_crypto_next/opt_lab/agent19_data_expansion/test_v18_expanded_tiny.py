"""Tiny synthetic Mac unit tests (`T<=64, N<=8`, <3s, ZERO network / real data loads) for Agent 19."""
from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.colab_v18_expand_launcher import (
    build_remote_runner_source,
    pack_pure_code_tar,
    verify_clean_import_closure,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.expanded_data_builder import (
    RESERVED_EXCLUDED_SYMBOLS,
    U16_SYMBOLS,
    XM_EVEN_DIM,
    XM_ODD_DIM,
    build_dvol_scale_down_throttle_1d,
    compile_expanded_bundle_and_xm_panels,
    filter_valid_crypto_perp_symbols,
    partition_expanded_universe,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.train_v18_expanded_gpu import (
    DEFAULT_4_ARMS,
    ExpandedArmSpec,
    build_expanded_v18_layout,
    build_market_feature_tensors,
    probe_arm_exact_invariants,
    _train_single_fold_seed,
    _rollout_actor_on_segment,
)


def _make_synth_raw(T: int = 56, N: int = 8, seed: int = 7):
    rng = np.random.default_rng(seed)
    syms = list(U16_SYMBOLS[:N])
    ts = pd.date_range('2023-01-01', periods=T, freq='4h')
    r = rng.normal(0.0, 0.015, size=(T, N))
    close = 100.0 * np.exp(np.cumsum(r, axis=0))
    # Simulate one coin delisting at T-8 and one listing at bar 10
    close[:10, -1] = np.nan
    close[T - 8:, -2] = np.nan
    qvol = rng.uniform(1e6, 5e7, size=(T, N))
    tbr = rng.uniform(0.3, 0.7, size=(T, N))
    tbq = qvol * tbr
    prem = rng.normal(0.0, 0.001, size=(T, N))
    fund = np.zeros((T, N))
    fund[::2] = rng.normal(0.0, 0.0002, size=(len(fund[::2]), N))

    # Spot available on first N-2 coins (last 2 are perp-only -> tests missing-spot zero-poisoning!)
    sp_basis = rng.normal(0.0, 0.0015, size=(T, N))
    sp_close = close * np.exp(-sp_basis)
    sp_close[:, -2:] = np.nan
    sp_qvol = rng.uniform(5e5, 3e7, size=(T, N))
    sp_tbr = rng.uniform(0.3, 0.7, size=(T, N))
    sp_tbq = sp_qvol * sp_tbr
    sp_qvol[:, -2:] = np.nan
    sp_tbq[:, -2:] = np.nan

    # OKX funding on first 4 coins only
    okx_f = np.full((T, N), np.nan)
    okx_f[::2, :4] = fund[::2, :4] + rng.normal(0.0, 0.0001, size=(len(fund[::2]), 4))

    dvol_btc = 55.0 + 8.0 * np.sin(np.linspace(0, 6, T))
    dvol_eth = dvol_btc + 6.0 + 3.0 * np.cos(np.linspace(0, 4, T))
    stable_usd = 1.5e11 * np.exp(np.linspace(0.0, 0.04, T))
    return dict(
        symbols=syms, timestamps=ts, close_raw=close, qvol_raw=qvol, tbq_raw=tbq,
        prem_raw=prem, fund_raw=fund, sp_close_raw=sp_close, sp_qvol_raw=sp_qvol,
        sp_tbq_raw=sp_tbq, okx_fund_raw=okx_f, dvol_btc_1d=dvol_btc,
        dvol_eth_1d=dvol_eth, stable_usd_1d=stable_usd,
    )


def test_partition_firewall_excludes_reserved_and_isolates_holdout32():
    fake = {s: ['2022-01', '2024-01', '2024-06', '2025-01', '2026-01'] * 4 for s in U16_SYMBOLS}
    # Add reserved symbols + stock tokens + 60 synthetic new coins
    for s in RESERVED_EXCLUDED_SYMBOLS:
        fake[s] = ['2024-01'] * 24
    for s in ('AAPLUSDT', 'USDCUSDT', 'BTCUSDT_240628'):
        fake[s] = ['2024-01'] * 24
    for k in range(60):
        fake[f'NEW{k:03d}USDT'] = [f'2024-{m:02d}' for m in range(1, 13)] + [f'2025-{m:02d}' for m in range(1, 13)]

    valid = filter_valid_crypto_perp_symbols(list(fake.keys()))
    assert len(set(valid) & RESERVED_EXCLUDED_SYMBOLS) == 0
    assert 'AAPLUSDT' not in valid and 'USDCUSDT' not in valid and 'BTCUSDT_240628' not in valid

    parts = partition_expanded_universe(
        {s: fake[s] for s in valid},
        target_total_coins=60,
        holdout_n=12,
        min_months_new=18,
        min_oos_months_holdout=18,
    )
    assert len(parts['holdout32']) == 12
    assert len(set(parts['train_wide']) & set(parts['holdout32'])) == 0
    assert len(set(parts['all_symbols']) & RESERVED_EXCLUDED_SYMBOLS) == 0


def test_expanded_features_exact_causality_and_sign_symmetry():
    raw = _make_synth_raw(T=56, N=8, seed=11)
    b1, do1, de1, xo1, xe1 = compile_expanded_bundle_and_xm_panels(**raw)
    assert xo1.shape == (56, 8, XM_ODD_DIM) and xe1.shape == (56, 8, XM_EVEN_DIM)
    assert np.isfinite(xo1).all() and np.isfinite(xe1).all()

    # 1. Exact prefix causality: corrupt future bars >= 36
    raw_fut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    raw_fut['close_raw'][36:] *= 1.9
    raw_fut['sp_close_raw'][36:] *= 0.6
    raw_fut['fund_raw'][36:] += 0.01
    raw_fut['okx_fund_raw'][36:] -= 0.01
    raw_fut['dvol_btc_1d'][36:] = 150.0
    raw_fut['stable_usd_1d'][36:] *= 2.0
    b2, do2, de2, xo2, xe2 = compile_expanded_bundle_and_xm_panels(**raw_fut)
    assert float(np.max(np.abs(b1.X_odd[:36] - b2.X_odd[:36]))) == 0.0
    assert float(np.max(np.abs(xo1[:36] - xo2[:36]))) == 0.0
    assert float(np.max(np.abs(xe1[:36] - xe2[:36]))) == 0.0

    # 2. Exact sign-odd & sign-even under simultaneous sign flip
    raw_neg = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    # Negate log returns while keeping identical alive mask & vol
    lc = np.log(np.maximum(raw['close_raw'], 1e-12))
    r_orig = np.diff(lc, axis=0, prepend=lc[:1])
    raw_neg['close_raw'] = np.where(np.isfinite(raw['close_raw']), 100.0 * np.exp(np.cumsum(-np.nan_to_num(r_orig), axis=0)), np.nan)
    sp_basis = np.log(np.maximum(raw['close_raw'], 1e-12) / np.maximum(raw['sp_close_raw'], 1e-12))
    raw_neg['sp_close_raw'] = np.where(np.isfinite(raw['sp_close_raw']), raw_neg['close_raw'] * np.exp(sp_basis), np.nan)
    raw_neg['tbq_raw'] = raw['qvol_raw'] - raw['tbq_raw']
    raw_neg['sp_tbq_raw'] = raw['sp_qvol_raw'] - raw['sp_tbq_raw']
    raw_neg['prem_raw'] = -raw['prem_raw']
    raw_neg['fund_raw'] = -raw['fund_raw']
    raw_neg['okx_fund_raw'] = -raw['okx_fund_raw']

    bn, don, den, xon, xen = compile_expanded_bundle_and_xm_panels(**raw_neg)
    assert float(np.max(np.abs(xo1 + xon))) < 1e-5
    assert float(np.max(np.abs(xe1 - xen))) < 1e-5
    assert float(np.max(np.abs(xo1[:, -2:, :10]))) == 0.0  # missing spot -> exact zero!

    # 3. DVOL throttle strictly scale-down-only in [0.45, 1.0]
    th = build_dvol_scale_down_throttle_1d(xe1[:, 0, :])
    assert float(th.min()) >= 0.45 - 1e-9 and float(th.max()) <= 1.0 + 1e-9


def test_all_4_arms_exact_fp32_invariants_and_tiny_train_step():
    dev = torch.device('cpu')
    for spec in DEFAULT_4_ARMS:
        inv = probe_arm_exact_invariants(spec, dev)
        assert inv['mu_odd_err'] == 0.0, f'{spec.name} mu_odd_err={inv["mu_odd_err"]}'
        assert inv['w_proj_odd_err'] == 0.0, f'{spec.name} w_proj_odd_err={inv["w_proj_odd_err"]}'
        assert inv['q_even_err'] == 0.0, f'{spec.name} q_even_err={inv["q_even_err"]}'
        assert inv['dead_err'] == 0.0
        assert inv['xm_missing_poison_err'] == 0.0
        assert inv['min_q_gap'] > 0.0

    # Tiny 2-iter synthetic training + rollout smoke on CrossMkt Arm2
    raw = _make_synth_raw(T=48, N=6, seed=3)
    b, do, de, xo, xe = compile_expanded_bundle_and_xm_panels(**raw)
    mo, me = build_market_feature_tensors(b, do, de, xo, xe, use_crossmkt=True)
    tiny_spec = ExpandedArmSpec(
        name='TinyArm2', description='smoke', train_universe='u60', train_start_iso='2023-01-01',
        use_crossmkt=True, d_stream=8, d_even=16, d_critic=24, n_stream_heads=2, d_qk_stream=4,
        sub_universe_n=6, horizon=8, num_envs=4, total_iters=2,
    )
    actor = _train_single_fold_seed(
        spec=tiny_spec, seed=7,
        mkt_o_tr=torch.from_numpy(mo), mkt_e_tr=torch.from_numpy(me),
        ret1_tr=torch.from_numpy(b.ret1), fund_tr=torch.from_numpy(b.funding),
        vref_tr=torch.from_numpy(b.vol_ref), v6_tr=torch.from_numpy(b.v6),
        alive_tr=torch.from_numpy(b.alive.astype(np.float32)),
        train_start=12, train_end=36, device=dev,
    )
    w_oos = _rollout_actor_on_segment(
        actor, mkt_o=mo, mkt_e=me, bundle=b, start_idx=36, end_idx=48,
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, device=dev,
    )
    assert w_oos.shape == (12, 6) and np.isfinite(w_oos).all()
    assert float(np.max(np.abs(w_oos))) <= 0.18 + 1e-5
    assert float(np.max(np.abs(w_oos.sum(axis=1)))) <= 0.05 + 1e-4


def test_colab_launcher_compile_and_clean_closure():
    src = build_remote_runner_source(
        code_tar_name='agent19_code.tar.gz', target_coins=220, holdout_n=32,
        okx_top_n=48, fetch_workers=40, gpu_workers=3, n_seeds=6, iters=28,
        out_tar_name='agent19_expanded_outputs.tar.gz',
    )
    compile(src, '<remote_test>', 'exec')
    with tempfile.TemporaryDirectory(prefix='agent19_test_tar_') as td:
        tar_p, n_files = pack_pure_code_tar(Path(td) / 'code.tar.gz')
        assert n_files >= 15
        assert tar_p.stat().st_size < 5_000_000
        verify_clean_import_closure(tar_p)


def test_honest_evaluator_on_btc_absent_bundle_with_opt18_and_opt15():
    from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle, CryptoFoldSplit
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.train_v18_expanded_gpu import (
        _evaluate_weight_matrix_honest,
    )
    # Tiny T=60 spanning all 6 REFITS so canonical eval_crypto_weight_matrix exercises every fold
    ts = pd.DatetimeIndex(
        list(pd.date_range('2023-12-25', periods=12, freq='4h'))
        + list(pd.date_range('2024-01-01', periods=8, freq='4h'))
        + list(pd.date_range('2024-07-01', periods=8, freq='4h'))
        + list(pd.date_range('2025-01-01', periods=8, freq='4h'))
        + list(pd.date_range('2025-07-01', periods=8, freq='4h'))
        + list(pd.date_range('2026-01-01', periods=8, freq='4h'))
        + list(pd.date_range('2026-07-01', periods=8, freq='4h'))
    )
    T, N = len(ts), 6
    rng = np.random.default_rng(19)
    b = CryptoMarketBundle(
        timestamps=ts, symbols=['AAAUSDT', 'BBBUSDT', 'CCCUSDT', 'DDDUSDT', 'EEEUSDT', 'FFFUSDT'],
        btc_idx=0, alive=np.ones((T, N), bool),
        ret1=rng.normal(0.0, 0.012, (T, N)).astype(np.float32),
        funding=np.zeros((T, N), np.float32),
        vol_ref=np.full((T, N), 0.015, np.float32),
        v6=np.full((T, N), 0.015, np.float32),
        btc_beta=np.ones((T, N), np.float32),
        cov_shrunk=None,
        X_odd=np.zeros((T, N, 40), np.float32),
        X_even=np.zeros((T, N, 24), np.float32),
        data_sha256='btc_absent_smoke',
    )
    oos_i = int(np.searchsorted(ts, pd.Timestamp('2024-01-01')))
    splits = [CryptoFoldSplit('2024-01-01', 0, oos_i - 2, oos_i - 1, oos_i, oos_i, T, 1)]
    w = np.zeros((T, N), dtype=np.float32)
    w[oos_i:] = rng.normal(0.0, 0.04, (T - oos_i, N)).astype(np.float32)
    w[oos_i:] -= w[oos_i:].mean(axis=1, keepdims=True)
    dvol_sc = np.full(T, 0.85, dtype=np.float64)
    res_raw = _evaluate_weight_matrix_honest(b, w, splits, dvol_scale_1d=None, apply_opt18_shield=False)
    res_sh = _evaluate_weight_matrix_honest(b, w, splits, dvol_scale_1d=dvol_sc, apply_opt18_shield=True)
    assert np.isfinite(res_raw['sr_1x']) and np.isfinite(res_sh['sr_1x'])
    assert 'cbb_95ci_1x' in res_raw and 'static_pnl_share' in res_raw


def test_chunked_peer_pc1_matches_v18_exact():
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
        causal_robust_peer_pc1_cent,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.expanded_data_builder import (
        _chunked_causal_robust_peer_pc1_cent,
    )
    rng = np.random.default_rng(77)
    T, N = 135, 8
    z = rng.normal(0.0, 1.5, (T, N))
    alive = np.ones((T, N), dtype=bool)
    alive[:25, 6] = False
    alive[100:, 7] = False
    r_ref = causal_robust_peer_pc1_cent(z, alive, window=36, huber_k=2.5, min_pair_obs=10)
    r_chk = _chunked_causal_robust_peer_pc1_cent(z, alive, window=36, huber_k=2.5, min_pair_obs=10, chunk=19)
    for a, b in zip(r_ref, r_chk):
        assert float(np.max(np.abs(a - b))) < 1e-12


def test_gpu_seed_worker_end_to_end_on_tiny_synthetic_npz():
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.train_v18_expanded_gpu import (
        DEFAULT_4_ARMS,
        ExpandedArmSpec,
        _gpu_seed_worker,
    )
    # Build tiny synthetic npz covering 2020..2026 fold anchors (68 bars total, 6 coins)
    ts = pd.DatetimeIndex(
        list(pd.date_range('2020-01-01', periods=8, freq='4h'))
        + list(pd.date_range('2021-01-01', periods=12, freq='4h'))
        + list(pd.date_range('2023-12-20', periods=10, freq='4h'))
        + list(pd.date_range('2024-01-01', periods=6, freq='4h'))
        + list(pd.date_range('2024-07-01', periods=6, freq='4h'))
        + list(pd.date_range('2025-01-01', periods=6, freq='4h'))
        + list(pd.date_range('2025-07-01', periods=6, freq='4h'))
        + list(pd.date_range('2026-01-01', periods=6, freq='4h'))
        + list(pd.date_range('2026-07-01', periods=8, freq='4h'))
    )
    T, N = len(ts), 6
    syms = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'AAAUSDT', 'BBBUSDT']
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory(prefix='agent19_worker_smoke_') as td:
        npz_p = Path(td) / 'tiny_bundle.npz'
        np.savez(
            npz_p,
            symbols=np.array(syms, dtype=object),
            timestamps_ns=ts.as_unit('ns').asi8,
            ret1=rng.normal(0.0, 0.01, (T, N)).astype(np.float32),
            funding=np.zeros((T, N), np.float32),
            vol_ref=np.full((T, N), 0.015, np.float32),
            v6=np.full((T, N), 0.015, np.float32),
            btc_beta=np.ones((T, N), np.float32),
            alive=np.ones((T, N), bool),
            X_odd=rng.normal(0.0, 0.2, (T, N, 40)).astype(np.float32),
            X_even=np.abs(rng.normal(0.0, 0.2, (T, N, 24))).astype(np.float32),
            d_odd_v18=rng.normal(0.0, 0.2, (T, N, 14)).astype(np.float32),
            d_even_v18=np.abs(rng.normal(0.0, 0.2, (T, N, 6))).astype(np.float32),
            xm_odd=rng.normal(0.0, 0.2, (T, N, 12)).astype(np.float32),
            xm_even=np.abs(rng.normal(0.0, 0.2, (T, N, 10))).astype(np.float32),
            btc_idx=np.array([0], dtype=np.int64),
            data_sha256=np.array(['tiny_worker_smoke'], dtype=object),
        )
        parts = {'u60': syms[:4], 'train_wide': syms[:4], 'u16': syms[:4], 'holdout32': syms[2:]}
        tiny_spec = ExpandedArmSpec(
            **{**DEFAULT_4_ARMS[2].to_dict(), 'total_iters': 1, 'num_envs': 2, 'horizon': 4, 'sub_universe_n': 4}
        )
        seed_out, w_map = _gpu_seed_worker((tiny_spec.to_dict(), 19101, str(npz_p), parts, ('u16', 'holdout32')))
        assert seed_out == 19101
        assert set(w_map.keys()) == {'u16', 'holdout32'}
        for u, w in w_map.items():
            assert np.isfinite(w).all() and float(np.max(np.abs(w.sum(axis=1)))) <= 0.05 + 1e-4




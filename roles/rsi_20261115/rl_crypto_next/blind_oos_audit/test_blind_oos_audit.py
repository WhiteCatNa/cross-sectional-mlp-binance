"""Fast (<20s) causal, zero-overlap, equivariance, C0, and launcher verification suite for `blind_oos_audit`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit import (
    BLIND_FORWARD_START,
    U16_FORWARD_BUNDLE_PATH,
    UNSEEN16_BUNDLE_PATH,
)
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit.colab_blind_launcher import build_remote_blind_script
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit.run_blind_oos_gpu import (
    compute_derived_physics_v15_panels_with_btc_ref,
    compute_forward_blind_split,
    eval_blind_weight_matrix,
    load_unseen16_bundle_and_btc_ref,
    main as blind_gpu_main,
)
from roles.rsi_20261115.rl_crypto_next.core_env import MARKET_EVEN_DIM, MARKET_ODD_DIM, PURGE_BARS, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import compute_derived_physics_v15_panels


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def test_u16_forward_bundle_causal_prefix_and_blind_bars() -> None:
    """Dataset A prefix (< 2026-09-01) must match frozen u16 bundle (< 1e-5) with >= 550 finite blind bars."""
    assert U16_FORWARD_BUNDLE_PATH.is_file(), f'Missing {U16_FORWARD_BUNDLE_PATH}'
    sha_p = U16_FORWARD_BUNDLE_PATH.with_name(f'{U16_FORWARD_BUNDLE_PATH.name}.sha256')
    assert sha_p.is_file()
    assert sha_p.read_text(encoding='utf-8').strip().split()[0] == _sha256_file(U16_FORWARD_BUNDLE_PATH)

    frz = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    ext = load_crypto_bundle(cache_path=U16_FORWARD_BUNDLE_PATH)

    T_frz = len(frz.timestamps)
    assert ext.symbols == frz.symbols
    assert ext.X_odd.shape[1:] == (16, MARKET_ODD_DIM)
    assert ext.X_even.shape[1:] == (16, MARKET_EVEN_DIM)
    assert ext.timestamps[:T_frz].equals(frz.timestamps)
    assert np.array_equal(ext.alive[:T_frz], frz.alive)

    for field in ('X_odd', 'X_even', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk'):
        a_ext = np.asarray(getattr(ext, field))
        a_frz = np.asarray(getattr(frz, field))
        assert np.isfinite(a_ext).all(), f'Non-finite values in ext.{field}'
        err = float(np.max(np.abs(a_ext[:T_frz].astype(np.float64) - a_frz.astype(np.float64))))
        assert err < 1e-5, f'Causal prefix mismatch in {field}: {err:.3e}'

    n_fwd = int(np.sum(ext.timestamps >= pd.Timestamp(BLIND_FORWARD_START)))
    assert n_fwd >= 550, f'Expected >= 550 blind forward bars, got {n_fwd}'
    assert ext.timestamps[T_frz] == pd.Timestamp(BLIND_FORWARD_START)


def test_unseen16_bundle_zero_overlap_and_schema() -> None:
    """Dataset B must have 0 overlap with u60 & u16, exact 40-odd/24-even dims, external BTC ref, and zero NaNs."""
    assert UNSEEN16_BUNDLE_PATH.is_file(), f'Missing {UNSEEN16_BUNDLE_PATH}'
    sha_p = UNSEEN16_BUNDLE_PATH.with_name(f'{UNSEEN16_BUNDLE_PATH.name}.sha256')
    assert sha_p.is_file()
    assert sha_p.read_text(encoding='utf-8').strip().split()[0] == _sha256_file(UNSEEN16_BUNDLE_PATH)

    u60 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz')
    u16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    unseen, btc_ref = load_unseen16_bundle_and_btc_ref(UNSEEN16_BUNDLE_PATH)

    assert len(unseen.symbols) == 16
    assert len(set(unseen.symbols)) == 16
    assert set(unseen.symbols).isdisjoint(set(u60.symbols)), f'Overlap with u60: {set(unseen.symbols) & set(u60.symbols)}'
    assert set(unseen.symbols).isdisjoint(set(u16.symbols)), f'Overlap with u16: {set(unseen.symbols) & set(u16.symbols)}'
    assert 'BTCUSDT' not in unseen.symbols

    T = len(unseen.timestamps)
    assert unseen.X_odd.shape == (T, 16, MARKET_ODD_DIM)
    assert unseen.X_even.shape == (T, 16, MARKET_EVEN_DIM)
    assert btc_ref.shape == (T,)
    assert np.isfinite(btc_ref).all()
    for field in ('X_odd', 'X_even', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk'):
        assert np.isfinite(np.asarray(getattr(unseen, field))).all(), f'Non-finite in unseen.{field}'

    assert unseen.timestamps[0] <= pd.Timestamp('2023-07-01')
    assert int(np.sum(unseen.timestamps >= pd.Timestamp(BLIND_FORWARD_START))) >= 550
    alive_since_jul23 = float(np.mean(unseen.alive[unseen.timestamps >= pd.Timestamp('2023-07-01')]))
    assert alive_since_jul23 >= 0.99, f'Low alive fraction on Unseen-16: {alive_since_jul23:.4f}'

    # P1 safety check: eval_blind_weight_matrix must refuse Unseen-16 if btc_ret_override is omitted!
    zero_w = np.zeros((T, 16), dtype=np.float32)
    with pytest.raises(ValueError, match='btc_ret_override'):
        eval_blind_weight_matrix(unseen, zero_w, start=BLIND_FORWARD_START, end='2026-12-12')


def test_derived_v15_external_btc_parity() -> None:
    """External-BTC V15 derived physics helper must match built-in panel on u16 and be sign-equivariant on Unseen-16."""
    frz = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    # Sub-slice last 600 bars for <0.5s check
    do_ref, de_ref = compute_derived_physics_v15_panels(frz)
    # Reconstruct r_btc identically in float64 from X_odd[:,:,0] on BTC col to confirm exact formula match
    v_ref_btc = np.maximum(frz.vol_ref[:, frz.btc_idx].astype(np.float64), 0.005)
    xo_btc0 = frz.X_odd[:, frz.btc_idx, 0].astype(np.float64)
    r_btc_rec = np.where(frz.alive[:, frz.btc_idx], 2.0 * v_ref_btc * np.arctanh(np.clip(xo_btc0, -0.999, 0.999)), 0.0)
    do_ext, de_ext = compute_derived_physics_v15_panels_with_btc_ref(frz, btc_ref_ret1=r_btc_rec)
    assert float(np.max(np.abs(do_ref - do_ext))) == 0.0
    assert float(np.max(np.abs(de_ref - de_ext))) == 0.0

    unseen, btc_ref = load_unseen16_bundle_and_btc_ref(UNSEEN16_BUNDLE_PATH)
    do_u, de_u = compute_derived_physics_v15_panels_with_btc_ref(unseen, btc_ref_ret1=btc_ref)
    assert do_u.shape == (len(unseen.timestamps), 16, 12)
    assert de_u.shape == (len(unseen.timestamps), 16, 7)
    assert np.isfinite(do_u).all() and np.isfinite(de_u).all()

    # Exact 0.00e+00 sign-flip equivariance on Unseen-16 under simultaneous (-X_odd, -btc_ref_ret1)
    from dataclasses import replace
    unseen_flip = replace(unseen, X_odd=-unseen.X_odd)
    do_neg, de_neg = compute_derived_physics_v15_panels_with_btc_ref(unseen_flip, btc_ref_ret1=-btc_ref)
    assert float(np.max(np.abs(do_u + do_neg))) == 0.0
    assert float(np.max(np.abs(de_u - de_neg))) == 0.0


def test_run_blind_oos_smoke_cpu(tmp_path: Path) -> None:
    """Fast CPU smoke test of run_blind_oos_gpu --smoke verifying 0.00e+00 FP32 equivariance, purge & hard C0."""
    out_json = tmp_path / 'blind_smoke.json'
    rep = blind_gpu_main([
        '--smoke',
        '--device', 'cpu',
        '--ckpt-dir', str(tmp_path / 'ckpts'),
        '--out-json', str(out_json),
    ])
    assert out_json.is_file()
    assert out_json.with_suffix('.json.sha256').is_file()
    assert rep['allow_tf32_disabled'] is True
    assert rep['data_integrity']['unseen16_overlap_with_u60_or_u16'] == []

    # Exact 0.00e+00 FP32 equivariance check
    eq = rep['equivariance_probe']
    assert eq['exact_fp32_zero'] is True
    assert eq['mu_sign_odd_max_err'] == 0.0
    assert eq['q10_sign_even_max_err'] == 0.0
    assert eq['cvar_sign_even_max_err'] == 0.0

    # Strict double-purge check on forward split
    fs = rep['data_integrity']['forward_split']
    assert fs['train_end'] + PURGE_BARS <= fs['val_start']
    assert fs['val_end'] + PURGE_BARS <= fs['test_start']
    assert pd.Timestamp(rep['data_integrity']['forward_val_window_utc'][1]) < pd.Timestamp(BLIND_FORWARD_START)

    # Hard C0 audit across Exp 1, Exp 2b, and Exp 2a
    for exp_key in ('experiment_1_u16_true_forward_blind', 'experiment_2b_unseen16_double_blind_forward'):
        exp = rep[exp_key]
        for grp in ('families', 'ensembles'):
            for name, entry in exp[grp].items():
                aud = entry['metrics']['risk_and_bias_audit']
                assert aud['dead_coin_max_abs_w'] == 0.0, f'{exp_key}/{name} dead_coin leak'
                assert aud['pre_oos_max_abs_w'] == 0.0, f'{exp_key}/{name} pre_oos leak'
                assert aud['max_coin_abs'] <= 0.1801, f'{exp_key}/{name} max_coin={aud["max_coin_abs"]}'
                assert aud['max_gross'] <= 2.001, f'{exp_key}/{name} max_gross={aud["max_gross"]}'
                assert aud['max_abs_net'] <= 0.501, f'{exp_key}/{name} max_abs_net={aud["max_abs_net"]}'
        if exp_key == 'experiment_2b_unseen16_double_blind_forward':
            # TRXUSDT is absent from Unseen-16 => ex_trx_1x_sr must be cleanly None!
            for entry in exp['ensembles'].values():
                assert entry['metrics']['stress_and_breadth']['ex_trx_1x_sr'] is None

    exp2a = rep['experiment_2a_unseen16_wf6_zeroshot_2024_2026']
    assert exp2a['skipped'] is False
    for name, entry in exp2a['strategies'].items():
        aud = entry['metrics']['risk_and_bias_audit']
        assert aud['dead_coin_max_abs_w'] == 0.0, f'exp2a/{name} dead_coin leak'
        assert aud['pre_oos_max_abs_w'] == 0.0, f'exp2a/{name} pre_oos leak'
        assert aud['max_coin_abs'] <= 0.1801
        assert aud['max_gross'] <= 2.001
        assert aud['max_abs_net'] <= 0.501
        assert entry['metrics']['stress_and_breadth']['ex_trx_1x_sr'] is None


def test_colab_blind_launcher_remote_script_safety() -> None:
    """Remote Colab script must compile cleanly and enforce __main__ guard, .part_* reassembly & allow_tf32=False."""
    src = build_remote_blind_script(up_tar_name='rl_crypto_blind_oos_full_upload.tar.gz', gpu_workers=4)
    compile(src, '<colab_blind_remote>', 'exec')
    assert "if __name__ == '__main__':" in src
    assert ".part_*" in src
    assert "torch.backends.cuda.matmul.allow_tf32 = False" in src
    assert "torch.backends.cudnn.allow_tf32 = False" in src

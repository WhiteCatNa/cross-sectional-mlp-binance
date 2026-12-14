"""End-to-end CLI smoke, --only-family, --assemble-from-ckpts, Mode A MTF blend, and TF32 tests for train_1h_v2_gpu.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import save_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.test_hourly_1h_mode_b import _make_synthetic_1h_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu import (
    main as train_1h_v2_main,
)


def test_train_1h_v2_cli_smoke_mode_a_blend_and_resume(tmp_path: Path) -> None:
    """Verify full CLI --smoke + Mode A MTF blend + atomic .json/.sha256 + --assemble-from-ckpts resume."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=707)
    bpath = tmp_path / 'synth_u16_1h_v2.npz'
    save_hourly_bundle(bundle, bpath)

    rng = np.random.default_rng(29)
    w_a3 = np.where(bundle.alive, rng.normal(0.0, 0.03, size=(260, 16)), 0.0).astype(np.float32)
    w_a3 = w_a3 - np.where(bundle.alive, np.mean(w_a3, axis=1, keepdims=True), 0.0).astype(np.float32)
    mode_a_path = tmp_path / 'mode_a_1h_oos.npz'
    np.savez_compressed(mode_a_path, w_a3_full_hybrid=w_a3, data_sha256_1h=np.array(bundle.data_sha256))

    ckpt_dir = tmp_path / 'ckpts_1h_v2'
    out_json = tmp_path / 'mode_b_v2_smoke.json'
    rep = train_1h_v2_main([
        '--device', 'cpu',
        '--smoke',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
        '--mode-a-npz', str(mode_a_path),
    ])
    assert out_json.is_file() and out_json.with_suffix('.json.sha256').is_file()
    assert rep['allow_tf32_disabled'] is True
    assert len(rep['families']) == 2
    for fe in rep['families'].values():
        assert fe['equivariance_probe']['exact_fp32_zero'] is True
        assert fe['equivariance_probe']['mu_sign_odd_max_err'] == 0.0
        assert fe['equivariance_probe']['tau_mult_sign_even_max_err'] == 0.0
        assert fe['equivariance_probe']['q10_sign_even_max_err'] == 0.0
        assert fe['equivariance_probe']['perm_max_err'] < 1e-5
        aud = fe['metrics']['risk_and_bias_audit']
        assert aud['dead_coin_max_abs_w'] == 0.0
        assert aud['max_coin_abs'] <= 0.18 + 1e-5
        assert aud['max_gross'] <= 2.0 + 1e-5
        assert aud['max_abs_net'] <= 0.05 + 1e-5

    assert 'ModeA_4h_Baseline_1hEval' in rep['ensembles']
    assert 'MTF_4hModeA_1hModeBV2_Eq50_50' in rep['ensembles']
    assert 'MTF_4hModeA_1hModeBV2_CausalInvCorrDD' in rep['ensembles']

    # Verify clean --assemble-from-ckpts resume path
    rep_res = train_1h_v2_main([
        '--device', 'cpu',
        '--smoke',
        '--assemble-from-ckpts',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(tmp_path / 'mode_b_v2_resumed.json'),
        '--mode-a-npz', str(mode_a_path),
    ])
    assert rep_res['data_sha256'] == rep['data_sha256']
    assert len(rep_res['families']) == 2
    assert 'MTF_4hModeA_1hModeBV2_CausalInvCorrDD' in rep_res['ensembles']


def test_train_1h_v2_only_family_flag(tmp_path: Path) -> None:
    """Verify --only-family 3 (H1V2_Fam4 PurePriceTaker Slow24h) runs standalone & writes atomic checkpoint."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=808)
    bpath = tmp_path / 'synth_u16_1h_f4.npz'
    save_hourly_bundle(bundle, bpath)
    ckpt_dir = tmp_path / 'ckpts_f4'
    out_json = tmp_path / 'f4_smoke.json'

    rep = train_1h_v2_main([
        '--device', 'cpu',
        '--smoke',
        '--only-family', '3',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
    ])
    assert list(rep['families'].keys()) == ['H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1']
    assert (ckpt_dir / 'H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1_oos.npz').is_file()
    assert rep['allow_tf32_disabled'] is True


def test_train_1h_v23_preset_cli_smoke(tmp_path: Path) -> None:
    """Verify opt-in --v23-preset runs end-to-end (CrashGuard + Antithetic + Bellman + V-REx) with 0.00e+00 eq & C0."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=909)
    bpath = tmp_path / 'synth_u16_1h_v23.npz'
    save_hourly_bundle(bundle, bpath)
    ckpt_dir = tmp_path / 'ckpts_v23'
    out_json = tmp_path / 'v23_smoke.json'

    rep = train_1h_v2_main([
        '--device', 'cpu',
        '--smoke',
        '--only-family', '0',
        '--v23-preset',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
    ])
    fe = rep['families']['H1V2_Fam1_Macro24h_ProxL1_12hReb']
    assert fe['spec']['firm_upper_mult'] == 2.5
    assert fe['spec']['use_antithetic_envs'] is True
    assert fe['spec']['use_bellman_step_credit'] is True
    assert fe['spec']['use_risk_share_hhi'] is True
    assert fe['spec']['w_vrex_coin'] > 0.0
    assert any(d.get('eq_blend_floor') == 0.5 for d in fe['val_gate_diags'])
    assert fe['equivariance_probe']['exact_fp32_zero'] is True
    aud = fe['metrics']['risk_and_bias_audit']
    assert aud['dead_coin_max_abs_w'] == 0.0
    assert aud['max_coin_abs'] <= 0.18 + 1e-5
    assert aud['max_gross'] <= 2.0 + 1e-5
    assert aud['max_abs_net'] <= 0.05 + 1e-5

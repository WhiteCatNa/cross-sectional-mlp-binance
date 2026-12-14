"""Unit & smoke CLI verification for RL Crypto V11 Multi-GPU Bagged Engine."""
from __future__ import annotations

import hashlib

import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import STATE_EVEN_DIM, STATE_ODD_DIM
from roles.rsi_20261115.rl_crypto_next.models_v10_gpu import EvenQuantileCritic9, probe_v10_equivariance
from roles.rsi_20261115.rl_crypto_next.models_v11_gpu import ApexDualStreamV11Actor
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import main as v11_main


def test_v11_apex_rms_exact_fp32_equivariance():
    for use_rms in (True, False):
        torch.manual_seed(1111)
        actor = ApexDualStreamV11Actor(STATE_ODD_DIM, STATE_EVEN_DIM, d_model=64, use_even_rms_norm=use_rms)
        critic = EvenQuantileCritic9(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=64)
        probe = probe_v10_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16), lambda_cvar=0.30)
        assert probe['exact_fp32_zero'] is True, (use_rms, probe)
        assert probe['mu_sign_odd_max_err'] == 0.0
        assert probe['std_sign_even_max_err'] == 0.0
        assert probe['q9_sign_even_max_err'] == 0.0
        assert probe['cvar_sign_even_max_err'] == 0.0
        assert probe['perm_max_err'] < 1e-5


def test_v11_smoke_cli_and_family_sharding(tmp_path):
    out_json = tmp_path / 'v11_smoke.json'
    rep = v11_main([
        '--device', 'cpu',
        '--ckpt-dir', str(tmp_path / 'ckpts_v11'),
        '--v7-ckpt-dir', str(tmp_path / 'empty_v7'),
        '--v8-ckpt-dir', str(tmp_path / 'empty_v8'),
        '--v9-ckpt-dir', str(tmp_path / 'empty_v9'),
        '--v10-ckpt-dir', str(tmp_path / 'empty_v10'),
        '--bundle-dir', str(BUNDLE_CACHE_DIR),
        '--out-json', str(out_json),
        '--only-family', '0',
        '--smoke',
    ])
    assert out_json.is_file()
    assert len(rep['families']) == 1
    sha_f = out_json.with_suffix('.json.sha256')
    assert hashlib.sha256(out_json.read_bytes()).hexdigest() == sha_f.read_text().strip().split()[0]
    for fam in rep['families'].values():
        assert fam['equivariance_probe']['exact_fp32_zero'] is True
        audit = fam['metrics']['risk_and_bias_audit']
        assert audit['dead_coin_max_abs_w'] == 0.0
        assert audit['pre_oos_max_abs_w'] == 0.0
        assert audit['max_coin_abs'] <= 0.1801
        assert audit['max_gross'] <= 2.001
        assert audit['max_abs_net'] <= 0.501

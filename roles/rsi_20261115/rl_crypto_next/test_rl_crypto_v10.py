"""Unit & smoke CLI verification for RL Crypto V10 GPU-Apex Architecture."""
from __future__ import annotations

import hashlib

import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import STATE_EVEN_DIM, STATE_ODD_DIM
from roles.rsi_20261115.rl_crypto_next.models_v10_gpu import (
    EvenQuantileCritic9,
    ResDualStreamOddSymActor,
    probe_v10_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import main as v10_main


def test_v10_res_dual_stream_exact_fp32_equivariance():
    torch.manual_seed(1010)
    actor = ResDualStreamOddSymActor(STATE_ODD_DIM, STATE_EVEN_DIM, d_model=64)
    critic = EvenQuantileCritic9(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=64)
    probe = probe_v10_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16), lambda_cvar=0.30)
    assert probe['exact_fp32_zero'] is True, probe
    assert probe['mu_sign_odd_max_err'] == 0.0
    assert probe['std_sign_even_max_err'] == 0.0
    assert probe['q9_sign_even_max_err'] == 0.0
    assert probe['cvar_sign_even_max_err'] == 0.0
    assert probe['perm_max_err'] < 1e-5
    assert actor.last_gates is not None and actor.last_gates.shape[-1] == 3


def test_v10_smoke_cli_end_to_end(tmp_path):
    out_json = tmp_path / 'v10_smoke.json'
    rep = v10_main([
        '--device', 'cpu',
        '--ckpt-dir', str(tmp_path / 'ckpts_v10'),
        '--v7-ckpt-dir', str(tmp_path / 'empty_v7'),
        '--v8-ckpt-dir', str(tmp_path / 'empty_v8'),
        '--v9-ckpt-dir', str(tmp_path / 'empty_v9'),
        '--bundle-dir', str(BUNDLE_CACHE_DIR),
        '--out-json', str(out_json),
        '--smoke',
    ])
    assert out_json.is_file()
    sha_f = out_json.with_suffix('.json.sha256')
    assert hashlib.sha256(out_json.read_bytes()).hexdigest() == sha_f.read_text().strip().split()[0]
    for fam in rep['families'].values():
        assert fam['equivariance_probe']['exact_fp32_zero'] is True
        assert fam['gate_mean_price_carry_crowd'] is not None
        assert fam['gate_std_price_carry_crowd'] is not None
        audit = fam['metrics']['risk_and_bias_audit']
        assert audit['dead_coin_max_abs_w'] == 0.0
        assert audit['pre_oos_max_abs_w'] == 0.0
        assert audit['max_coin_abs'] <= 0.1801
        assert audit['max_gross'] <= 2.001
        assert audit['max_abs_net'] <= 0.501


def test_v10_colab_launcher_script_and_shell():
    import subprocess
    from roles.rsi_20261115.rl_crypto_next import PKG_DIR
    from roles.rsi_20261115.rl_crypto_next.colab_launcher import build_remote_runner_script

    src = build_remote_runner_script(10)
    assert 'allow_tf32 = False' in src
    assert 'train_v10_gpu' in src
    assert '[Remote Colab ALL DONE]' in src

    sh_path = PKG_DIR / 'run_colab_cli.sh'
    assert sh_path.is_file()
    p = subprocess.run(['bash', '-n', str(sh_path)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr

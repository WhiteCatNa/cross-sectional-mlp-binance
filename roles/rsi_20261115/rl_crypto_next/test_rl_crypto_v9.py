"""Unit & smoke CLI verification for RL Crypto V9 GPU-Scale Architecture."""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import STATE_EVEN_DIM, STATE_ODD_DIM
from roles.rsi_20261115.rl_crypto_next.models_v7 import EvenQuantileCritic
from roles.rsi_20261115.rl_crypto_next.models_v9_gpu import (
    ApexAttnTemporalDualOddSymActor,
    probe_v9_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import main as v9_main


def test_v9_apex_attn_exact_fp32_equivariance():
    torch.manual_seed(99)
    actor = ApexAttnTemporalDualOddSymActor(STATE_ODD_DIM, STATE_EVEN_DIM, d_model=64, hist_len=8, n_heads=4)
    critic = EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=64)
    probe = probe_v9_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16))
    assert probe['exact_fp32_zero'] is True, probe
    assert probe['mu_sign_odd_max_err'] == 0.0
    assert probe['std_sign_even_max_err'] == 0.0
    assert probe['q5_sign_even_max_err'] == 0.0
    assert probe['cvar_sign_even_max_err'] == 0.0
    assert probe['perm_max_err'] < 1e-5


def test_v9_smoke_cli_end_to_end(tmp_path):
    out_json = tmp_path / 'v9_smoke.json'
    rep = v9_main([
        '--device', 'cpu',
        '--ckpt-dir', str(tmp_path / 'ckpts_v9'),
        '--v7-ckpt-dir', str(tmp_path / 'empty_v7'),
        '--v8-ckpt-dir', str(tmp_path / 'empty_v8'),
        '--bundle-dir', str(BUNDLE_CACHE_DIR),
        '--out-json', str(out_json),
        '--smoke',
    ])
    assert out_json.is_file()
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

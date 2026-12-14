"""Unit & smoke verification for RL Crypto V16 Grand Apex Runner."""
from __future__ import annotations

import hashlib

from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import SEEDS_V15_GPU
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import SEEDS_V16_GPU, V16_FAMILIES, main as v16_main


def test_v16_seeds_disjoint_and_family_orthogonality():
    assert len(SEEDS_V16_GPU) == 12
    assert len(set(SEEDS_V16_GPU)) == 12
    assert set(SEEDS_V16_GPU).isdisjoint(set(SEEDS_V15_GPU))
    assert len(V16_FAMILIES) == 4
    # Fam2 must be strictly sealed BasisOnly (price+crowd hard masked) and u16-native
    assert V16_FAMILIES[1].hard_mask_price and V16_FAMILIES[1].hard_mask_crowd
    assert V16_FAMILIES[1].carry_mode == 'basis_only' and not V16_FAMILIES[1].use_60_transfer
    # Fam3 must be strictly crowd-free 36h Price+Basis
    assert V16_FAMILIES[2].hard_mask_crowd and V16_FAMILIES[2].rebalance_bars == 9


def test_v16_cpu_smoke_end_to_end(tmp_path):
    ckpt_dir = tmp_path / 'v16_ckpts'
    out_json = tmp_path / 'v16_smoke.json'
    rep = v16_main([
        '--device', 'cpu',
        '--smoke',
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
    ])
    assert out_json.is_file()
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    assert out_json.with_suffix('.json.sha256').read_text().strip().split()[0] == sha
    assert rep['version'] == 'rl_crypto_v16'
    assert rep['allow_tf32_disabled'] is True
    for fname, entry in rep['families'].items():
        eq = entry['equivariance_probe']
        assert eq['mu_sign_odd_max_err'] == 0.0, (fname, eq)
        assert eq['q10_sign_even_max_err'] == 0.0, (fname, eq)
        assert eq['perm_max_err'] < 1e-5, (fname, eq)

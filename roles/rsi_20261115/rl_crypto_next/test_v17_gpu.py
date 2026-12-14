"""Comprehensive Unit, Invariance, BTC-Absent, Clean-Import & CPU Smoke Verification for RL Crypto V17."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from roles.rsi_20261115.rl_crypto_next.colab_v17_launcher import (
    V17_OPT_LAB_DIRS,
    _sha256_file,
    prepare_v17_colab_artifacts,
)
from roles.rsi_20261115.rl_crypto_next.core_env import (
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    _bundle_sha256,
    _rolling_shrunk_cov,
)
from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import (
    CARRY_V17_FULL_IDX,
    CVaRSHACConfigV17,
    DOMAIN_SHIFT_MASK_7_IDX,
    DOMAIN_SHIFT_MASK_MICRO4_IDX,
    FastV17CryptoEnv,
    V17RewardConfig,
    V17_STATE_EVEN_DIM,
    V17_STATE_ODD_DIM,
    _apply_v17_extra_gen_transforms,
    build_v17_actor,
    build_v17_critic,
    compute_v17_physics_panels,
    deterministic_rollout_v17_actor,
    enforce_exact_fp32_v17,
    probe_v17_grand_invariants,
    train_cvar_shac_v17_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    SubUniverseCoinDropout,
    SubUniverseDropoutConfig,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    apply_causal_garch_dvol_tailcap_overlay,
    build_prereg_40f_strongdd_autohier,
)
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import SEEDS_V15_GPU
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import SEEDS_V16_GPU
from roles.rsi_20261115.rl_crypto_next.train_v17_gpu import (
    SEEDS_V17_GPU,
    V17_FAMILIES,
    _apply_opt08_uniform_r3,
    apply_heavy_side_c0_panel,
    main as v17_main,
)


def _make_synthetic_bundle(*, T: int = 240, N: int = 12, btc_absent: bool = False, seed: int = 1701) -> CryptoMarketBundle:
    """Create a deterministic, self-consistent synthetic 4h CryptoMarketBundle (optionally BTC-absent)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2023-06-01', periods=T, freq='4h', tz='UTC')
    syms = [f'ALT{i:02d}USDT' for i in range(N)] if btc_absent else (['BTCUSDT'] + [f'ALT{i:02d}USDT' for i in range(1, N)])
    btc_idx = -1 if btc_absent else 0

    alive = np.ones((T, N), dtype=bool)
    alive[:30, -1] = False  # Simulate newly listed coin!
    alive[:, -2] = False    # Simulate permanently dead coin!

    ret1 = np.where(alive, rng.normal(0.0, 0.018, size=(T, N)), 0.0).astype(np.float32)
    funding = np.where(alive, rng.normal(0.0, 0.0003, size=(T, N)), 0.0).astype(np.float32)
    vol_ref = np.where(alive, np.clip(rng.uniform(0.012, 0.035, size=(T, N)), 0.005, 0.25), 0.015).astype(np.float32)
    v6 = np.where(alive, np.clip(vol_ref * rng.uniform(0.75, 1.45, size=(T, N)), 0.005, 0.35), 0.015).astype(np.float32)
    btc_beta = np.where(alive, rng.uniform(0.5, 1.6, size=(T, N)), 1.0).astype(np.float32)
    if not btc_absent:
        btc_beta[:, 0] = 1.0

    X_odd = np.where(alive[:, :, None], np.tanh(rng.normal(0.0, 0.6, size=(T, N, MARKET_ODD_DIM))), 0.0).astype(np.float32)
    # Align X_odd[:, :, 0] with ret1 / (2 * vol_ref)
    X_odd[:, :, 0] = np.where(alive, np.tanh(ret1 / (2.0 * np.maximum(vol_ref, 0.005))), 0.0).astype(np.float32)
    X_even = np.where(alive[:, :, None], rng.uniform(0.05, 0.9, size=(T, N, MARKET_EVEN_DIM)), 0.0).astype(np.float32)
    cov_shrunk = _rolling_shrunk_cov(np.where(alive, ret1.astype(np.float64), np.nan), window=42, shrink=0.35)
    sha = _bundle_sha256(ts, syms, ret1, funding, X_odd, X_even)

    bundle = CryptoMarketBundle(
        timestamps=ts,
        symbols=syms,
        btc_idx=btc_idx,
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        btc_beta=btc_beta,
        cov_shrunk=cov_shrunk,
        X_odd=X_odd,
        X_even=X_even,
        data_sha256=sha,
    )
    if btc_absent:
        # Attach optional external BTC reference return series tested by Opt-03 resolve_btc_or_mkt_ret
        setattr(bundle, 'btc_ref_ret1', rng.normal(0.0, 0.014, size=(T,)).astype(np.float32))
    return bundle


def test_v17_seeds_orthogonality_and_calibrated_budget():
    assert len(SEEDS_V17_GPU) == 12
    assert len(set(SEEDS_V17_GPU)) == 12
    assert set(SEEDS_V17_GPU).isdisjoint(set(SEEDS_V16_GPU))
    assert set(SEEDS_V17_GPU).isdisjoint(set(SEEDS_V15_GPU))
    assert len(V17_FAMILIES) == 4

    f0, f1, f2, f3 = V17_FAMILIES
    # Fam0: u60 -> u16 GrandSynth d48 with Micro4 default mask
    assert f0.use_60_transfer and f0.d_model == 48 and f0.rebalance_bars == 6 and f0.horizon == 24
    assert f0.domain_shift_mask_idx == DOMAIN_SHIFT_MASK_MICRO4_IDX
    # Fam1: u16-native sealed BasisDisloc Compact32
    assert (not f1.use_60_transfer) and f1.d_model == 32 and f1.hard_mask_price and f1.hard_mask_crowd
    assert f1.carry_mode == 'basis_only'
    # Fam2: u60 -> u16 sealed Pure Non-Basis Ortho7 Compact32 (zero basis/funding odd channels!)
    assert f2.use_60_transfer and f2.d_model == 32 and f2.hard_mask_carry and (not f2.hard_mask_price)
    assert f2.domain_shift_mask_idx == DOMAIN_SHIFT_MASK_MICRO4_IDX
    # Fam3: u16-native Crowd-sealed Price+Basis slow 36h with g_max=0.45 ultra-low-TO
    assert (not f3.use_60_transfer) and f3.hard_mask_crowd and f3.carry_mode == 'basis_only'
    assert f3.rebalance_bars == 9 and f3.horizon == 36 and f3.inertia_g_max == 0.45

    base_cfg = CVaRSHACConfigV17()
    for spec in V17_FAMILIES:
        sc = spec.build_shac_cfg(base_cfg)
        # Supervisor 1 R22 calibrated budget checks
        assert sc.gen_cfg.vrex_coin.n_groups == 4
        assert sc.gen_cfg.vrex_coin.beta_vrex_coin == pytest.approx(0.020)
        assert sc.gen_cfg.vrex_coin.beta_worst_group == pytest.approx(0.015)
        assert sc.gen_cfg.regime_sampler.w_uniform == pytest.approx(0.70)
        assert sc.gen_cfg.modality_drop.mask_brake_oi is False
        assert sc.gen_cfg.weight_reg.ema_start_frac == pytest.approx(0.65)
        assert sc.gen_cfg.weight_reg.spectral_relative_to_init is True

        actor = build_v17_actor(sc, device='cpu')
        critic = build_v17_critic(sc, device='cpu')
        n_a = sum(p.numel() for p in actor.parameters())
        n_c = sum(p.numel() for p in critic.parameters())
        # Compact parameter footprint vs V16 (41.8k actor / 23.2k critic)
        assert n_a < 36_000, (spec.name, n_a)
        assert n_c < 18_000, (spec.name, n_c)

        # Opt-09 R9: NEVER prune qv_rk(6), v_abs(2), f_abs(10), disp_m42(14) from X_even!
        em = actor.even_stream_mask.view(-1)
        for ch in (2, 6, 10, 14):
            assert float(em[ch].item()) == 1.0, (spec.name, ch)

        # Verify Fam2 (hard_mask_carry=True) seals ALL carry odd channels + ch44 & ch62!
        if spec.hard_mask_carry:
            om = actor.odd_stream_mask.view(-1)
            for ch in set(CARRY_V17_FULL_IDX) | {44, 62}:
                if ch < actor.odd_dim:
                    assert float(om[ch].item()) == 0.0, (spec.name, ch)


def test_v17_allow_tf32_and_exact_invariants_all_4_families():
    assert enforce_exact_fp32_v17() is True
    base_cfg = CVaRSHACConfigV17()
    for spec in V17_FAMILIES:
        sc = spec.build_shac_cfg(base_cfg)
        actor = build_v17_actor(sc, device='cpu')
        critic = build_v17_critic(sc, device='cpu')
        probe = probe_v17_grand_invariants(
            actor, critic, device='cpu', n_coins_list=(8, 16, 60), seq_len=12, lambda_cvar=sc.lambda_cvar
        )
        assert probe['allow_tf32_disabled'] is True
        assert probe['odd_dim'] == V17_STATE_ODD_DIM
        assert probe['even_dim'] == V17_STATE_EVEN_DIM
        assert probe['mu_sign_odd_snap_max_err'] == 0.0, (spec.name, probe)
        assert probe['mu_sign_odd_seq_max_err'] == 0.0, (spec.name, probe)
        assert probe['q10_sign_even_max_err'] == 0.0, (spec.name, probe)
        assert probe['cvar_sign_even_max_err'] == 0.0, (spec.name, probe)
        assert probe['dead_coin_leak_actor_max_err'] == 0.0, (spec.name, probe)
        assert probe['dead_coin_leak_critic_max_err'] == 0.0, (spec.name, probe)
        assert probe['causal_prefix_max_err'] == 0.0, (spec.name, probe)
        assert probe['perm_max_err'] < 1e-5, (spec.name, probe)
        assert probe['exact_fp32_zero'] is True, (spec.name, probe)


def test_v17_btc_absent_bundle_causality_and_domain_shift_masks():
    b_alt = _make_synthetic_bundle(T=220, N=12, btc_absent=True, seed=1702)
    d_o, d_e = compute_v17_physics_panels(b_alt)
    assert d_o.shape == (220, 12, V17_STATE_ODD_DIM - MARKET_ODD_DIM - 2)
    assert d_e.shape == (220, 12, V17_STATE_EVEN_DIM - MARKET_EVEN_DIM - 6)
    assert np.all(np.isfinite(d_o)) and np.all(np.isfinite(d_e))

    # 1. Exact 0.00e+00 causal prefix invariance on BTC-absent physics panels
    t_cut = 140
    b_fut = CryptoMarketBundle(
        timestamps=b_alt.timestamps, symbols=list(b_alt.symbols), btc_idx=b_alt.btc_idx,
        alive=b_alt.alive.copy(), ret1=b_alt.ret1.copy(), funding=b_alt.funding.copy(),
        vol_ref=b_alt.vol_ref.copy(), v6=b_alt.v6.copy(), btc_beta=b_alt.btc_beta.copy(),
        cov_shrunk=b_alt.cov_shrunk.copy(), X_odd=b_alt.X_odd.copy(), X_even=b_alt.X_even.copy(),
        data_sha256=b_alt.data_sha256,
    )
    setattr(b_fut, 'btc_ref_ret1', getattr(b_alt, 'btc_ref_ret1').copy())
    b_fut.X_odd[t_cut:] = -b_fut.X_odd[t_cut:] * 0.5
    b_fut.X_even[t_cut:] = 0.77
    b_fut.ret1[t_cut:] = 0.15
    getattr(b_fut, 'btc_ref_ret1')[t_cut:] = -0.12
    d_o_f, d_e_f = compute_v17_physics_panels(b_fut)
    assert float(np.max(np.abs(d_o[:t_cut] - d_o_f[:t_cut]))) == 0.0
    assert float(np.max(np.abs(d_e[:t_cut] - d_e_f[:t_cut]))) == 0.0

    # 2. Exact 0.00e+00 sign-odd / sign-even parity on BTC-absent physics panels
    b_neg = CryptoMarketBundle(
        timestamps=b_alt.timestamps, symbols=list(b_alt.symbols), btc_idx=b_alt.btc_idx,
        alive=b_alt.alive.copy(), ret1=-b_alt.ret1, funding=-b_alt.funding,
        vol_ref=b_alt.vol_ref.copy(), v6=b_alt.v6.copy(), btc_beta=b_alt.btc_beta.copy(),
        cov_shrunk=b_alt.cov_shrunk.copy(), X_odd=-b_alt.X_odd, X_even=b_alt.X_even.copy(),
        data_sha256=b_alt.data_sha256,
    )
    setattr(b_neg, 'btc_ref_ret1', -getattr(b_alt, 'btc_ref_ret1'))
    d_o_n, d_e_n = compute_v17_physics_panels(b_neg)
    assert float(np.max(np.abs(d_o + d_o_n))) == 0.0
    assert float(np.max(np.abs(d_e - d_e_n))) == 0.0

    # 3. Verify BOTH Micro4 & 7Ch domain-shift masks inside FastV17CryptoEnv (0.00e+00 parity & rk_f168 preservation!)
    env_cfg = CryptoEnvConfig(rebalance_bars=6, zero_center=True)
    rew_cfg = V17RewardConfig.for_4h()
    for dmask in (DOMAIN_SHIFT_MASK_MICRO4_IDX, DOMAIN_SHIFT_MASK_7_IDX):
        env_p = FastV17CryptoEnv(b_alt, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', domain_shift_mask_idx=dmask)
        env_n = FastV17CryptoEnv(b_neg, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', domain_shift_mask_idx=dmask)
        assert env_p.odd_dim == V17_STATE_ODD_DIM and env_p.even_dim == V17_STATE_EVEN_DIM

        t_i = torch.tensor([160, 175], dtype=torch.long)
        z_w = torch.zeros((2, 12), dtype=torch.float32)
        z_s = torch.zeros((2,), dtype=torch.float32)
        so_p, se_p = env_p.build_obs_fast(t_i, z_w, z_w, z_s, z_s, 0, apply_domain_mask=True)
        so_n, se_n = env_n.build_obs_fast(t_i, -z_w, -z_w, z_s, z_s, 0, apply_domain_mask=True)
        for ch in dmask:
            assert float(so_p[:, :, ch].abs().max().item()) == 0.0
            assert float(env_p.S_odd_exog[:, :, ch].abs().max().item()) == 0.0
        assert float((so_p + so_n).abs().max().item()) == 0.0
        assert float((se_p - se_n).abs().max().item()) == 0.0

        # Ensure rk_f168 (ch25) is freshly recomputed from raw ch22 BEFORE 7Ch masking zeroes ch22!
        if 22 in dmask:
            so_raw, se_raw = env_p.build_obs_fast(t_i, z_w, z_w, z_s, z_s, 0, apply_domain_mask=False)
            sub_drop = SubUniverseCoinDropout(SubUniverseDropoutConfig(enabled=True, min_active_coins=6))
            keep = torch.ones((2, 12), dtype=torch.float32)
            keep[:, -3:] = 0.0
            so_sub, se_sub, al_sub = sub_drop.recompute_subuniverse_obs(
                so_raw, se_raw, env_p.alive[t_i].to(torch.float32), keep,
                vol_ref=env_p.vol_ref[t_i], mkt_beta=env_p.mkt_beta[t_i],
            )
            so_fin, _ = _apply_v17_extra_gen_transforms(
                so_sub, se_sub, al_sub, None,
                recompute_v17_ranks=True, mod_drop_enabled=False, odd_channel_mask=env_p.odd_channel_mask,
            )
            assert float(so_fin[:, :, 22].abs().max().item()) == 0.0
            assert float(so_fin[:, :, 25].abs().max().item()) > 0.10, 'rk_f168 (ch25) must survive 7Ch mask!'

    # 4. Deterministic rollout on BTC-absent bundle enforces hard C0 & exact 0.00e+00 sign-odd rollout!
    sc = CVaRSHACConfigV17(
        odd_dim=env_p.odd_dim, even_dim=env_p.even_dim,
        d_model=24, d_critic=24, d_temp=8, seq_len=8,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
    )
    actor = build_v17_actor(sc, device='cpu')
    env_p = FastV17CryptoEnv(b_alt, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX)
    env_n = FastV17CryptoEnv(b_neg, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX)
    wp, _ = deterministic_rollout_v17_actor(actor, env_p, t_start=120, t_end=180, cfg=sc)
    wn, _ = deterministic_rollout_v17_actor(actor, env_n, t_start=120, t_end=180, cfg=sc)
    assert float(np.max(np.abs(wp + wn))) == 0.0
    assert float(np.max(np.abs(wp))) <= 0.1801
    assert float(np.max(np.sum(np.abs(wp), axis=1))) <= 2.0005
    assert float(np.max(np.abs(np.sum(wp, axis=1)))) <= 0.0501
    assert float(np.max(np.abs(wp[~b_alt.alive[120:180]]))) == 0.0


def test_v17_cpu_smoke_end_to_end_and_resume(tmp_path):
    ckpt_dir = tmp_path / 'v17_ckpts'
    out_json = tmp_path / 'v17_smoke.json'
    rep = v17_main([
        '--device', 'cpu',
        '--smoke',
        '--skip-cross-gen',
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
    ])
    assert out_json.is_file()
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    assert out_json.with_suffix('.json.sha256').read_text(encoding='utf-8').strip().split()[0] == sha
    assert rep['version'] == 'rl_crypto_v17'
    assert rep['allow_tf32_disabled'] is True
    assert rep['odd_dim'] == V17_STATE_ODD_DIM
    assert rep['even_dim'] == V17_STATE_EVEN_DIM
    assert len(rep['families']) == 2
    assert len(rep['ensembles']) == 3

    for fname, entry in rep['families'].items():
        eq = entry['equivariance_probe']
        assert eq['mu_sign_odd_max_err'] == 0.0, (fname, eq)
        assert eq['q10_sign_even_max_err'] == 0.0, (fname, eq)
        assert eq['causal_prefix_max_err'] == 0.0, (fname, eq)
        assert eq['dead_coin_leak_actor_max_err'] == 0.0, (fname, eq)
        assert eq['perm_max_err'] < 1e-5, (fname, eq)
        assert eq['exact_fp32_zero'] is True, (fname, eq)

        # Verify all 4 weight arrays saved & exact Shrink50 = 0.5*EqWt + 0.5*ValGated
        p_npz = ckpt_dir / f'{fname}_oos.npz'
        assert p_npz.is_file()
        with np.load(p_npz, allow_pickle=False) as z:
            for key in ('seed_weights', 'equal_weight', 'val_gated_weights', 'shrink50_weights', 'meta'):
                assert key in z, (fname, key)
            w_eq = np.asarray(z['equal_weight'], dtype=np.float32)
            w_vg = np.asarray(z['val_gated_weights'], dtype=np.float32)
            w_s50 = np.asarray(z['shrink50_weights'], dtype=np.float32)
            assert float(np.max(np.abs(w_s50 - 0.5 * (w_eq + w_vg)))) < 1e-6

        # Hard C0 audit on every family
        aud = entry['metrics']['risk_and_bias_audit']
        assert aud['max_coin_abs'] <= 0.1801, (fname, aud)
        assert aud['max_gross'] <= 2.0005, (fname, aud)
        assert aud['max_abs_net'] <= 0.0501, (fname, aud)
        assert aud['dead_coin_max_abs_w'] == 0.0, (fname, aud)
        assert aud['pre_oos_max_abs_w'] == 0.0, (fname, aud)

    # Hard C0 audit on all Pure-V17 ensembles (Raw, InvCorrDD, Opt07GARCH+Opt08Uniform)
    for ename, entry in rep['ensembles'].items():
        aud = entry['metrics']['risk_and_bias_audit']
        assert aud['max_coin_abs'] <= 0.1801, (ename, aud)
        assert aud['max_gross'] <= 2.0005, (ename, aud)
        assert aud['max_abs_net'] <= 0.0501, (ename, aud)
        assert aud['dead_coin_max_abs_w'] == 0.0, (ename, aud)
        assert aud['pre_oos_max_abs_w'] == 0.0, (ename, aud)

    # Verify resume path works seamlessly without retraining
    out_json_2 = tmp_path / 'v17_smoke_resume.json'
    rep2 = v17_main([
        '--device', 'cpu',
        '--smoke',
        '--skip-cross-gen',
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json_2),
    ])
    assert rep2['families'].keys() == rep['families'].keys()
    for fname in rep['families']:
        assert rep2['families'][fname]['metrics']['cost1']['sharpe_4h'] == rep['families'][fname]['metrics']['cost1']['sharpe_4h']


def test_v17_colab_launcher_pack_and_clean_dir_import(tmp_path):
    pack_dir = tmp_path / 'pack'
    upload_tar, remote_py = prepare_v17_colab_artifacts(
        reuse_bundles=True,
        only_family=0,
        gpu_workers=4,
        dl_chunk_mb=1.5,
        include_prior_ckpts=False,
        out_dir=pack_dir,
    )
    assert upload_tar.is_file()
    assert remote_py.is_file()

    script_txt = remote_py.read_text(encoding='utf-8')
    assert '[Remote Colab ALL DONE]' in script_txt
    assert 'allow_tf32 = False' in script_txt
    assert 'max_w_ram = 4 if ram_gb >= 24.0 else 2' in script_txt
    assert '.dlpart_' in script_txt and '.manifest.json' in script_txt

    with tarfile.open(upload_tar, 'r:gz') as tf:
        names = tf.getnames()

    assert 'roles/rsi_20261115/rl_crypto_next/models_v17_gpu.py' in names
    assert 'roles/rsi_20261115/rl_crypto_next/train_v17_gpu.py' in names
    assert 'roles/rsi_20261115/rl_crypto_next/hourly_1h/data_1h.py' in names
    assert 'roles/rsi_20261115/rl_crypto_next/opt_lab/__init__.py' in names
    for adir in V17_OPT_LAB_DIRS:
        assert f'roles/rsi_20261115/rl_crypto_next/opt_lab/{adir}/__init__.py' in names

    # Strict security/hygiene check: ZERO .npz inside opt_lab!
    assert not any(('opt_lab/' in n and n.endswith('.npz')) for n in names)

    # Extract into a completely clean isolated directory and verify end-to-end Python imports!
    clean_dir = tmp_path / 'clean_colab_work'
    clean_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(upload_tar, 'r:gz') as tf:
        tf.extractall(clean_dir)

    env = dict(os.environ)
    env['PYTHONPATH'] = str(clean_dir)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    probe_code = (
        "from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import ("
        "V17_STATE_ODD_DIM, V17_STATE_EVEN_DIM, compute_v17_physics_panels, FastV17CryptoEnv, build_v17_actor"
        "); "
        "from roles.rsi_20261115.rl_crypto_next.train_v17_gpu import V17_FAMILIES, SEEDS_V17_GPU; "
        "from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import apply_causal_garch_dvol_tailcap_overlay; "
        "from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import LOCKED_UNIFORM_R3_CFG; "
        "assert len(V17_FAMILIES) == 4 and len(SEEDS_V17_GPU) == 12; "
        "print('CLEAN_COLAB_IMPORT_OK', V17_STATE_ODD_DIM, V17_STATE_EVEN_DIM)"
    )
    res = subprocess.run(
        [sys.executable, '-c', probe_code],
        cwd=str(clean_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f'Clean import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert 'CLEAN_COLAB_IMPORT_OK' in res.stdout


def test_heavy_side_c0_panel_preserves_sign_odd_and_strict_bounds():
    rng = np.random.default_rng(77)
    T, N = 40, 16
    alive = np.ones((T, N), dtype=bool)
    alive[:, -2:] = False
    w = rng.normal(0.03, 0.12, size=(T, N)).astype(np.float32)  # Intentionally biased net > 0.05!
    wp = apply_heavy_side_c0_panel(w, alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
    wn = apply_heavy_side_c0_panel(-w, alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
    assert float(np.max(np.abs(wp + wn))) == 0.0
    assert float(np.max(np.abs(wp))) <= 0.18001
    assert float(np.max(np.sum(np.abs(wp), axis=1))) <= 2.0001
    assert float(np.max(np.abs(np.sum(wp, axis=1)))) <= 0.05001
    assert float(np.max(np.abs(wp[~alive]))) == 0.0


def test_v17_all_4_families_train_step_and_spawn_pickle(tmp_path):
    """Verify ALL 4 V17 families (incl. Fam3 PureNonBasis & Fam4 Slow36h reb=9/stride=2) train cleanly & pickle for mp spawn."""
    b_syn = _make_synthetic_bundle(T=220, N=14, btc_absent=False, seed=1705)
    split = CryptoFoldSplit(
        refit='2023-07-01',
        train_start=20, train_end=120,
        val_start=124, val_end=165,
        test_start=170, test_end=210,
        purge_bars=4,
    )
    base_tiny = CVaRSHACConfigV17(
        d_model=24, d_critic=24, d_temp=8, seq_len=8,
        num_envs=4, horizon=9, total_iters=2, critic_epochs=1,
    )
    for spec in V17_FAMILIES:
        sc = spec.build_shac_cfg(base_tiny)
        # Ensure mp.get_context('spawn') worker payload pickles cleanly!
        payload = (0, [(0, 11313)], spec, sc, [split], tmp_path, 'cpu', (tmp_path,), (tmp_path,))
        restored = pickle.loads(pickle.dumps(payload))
        assert restored[2].name == spec.name

        actor, critic, flog = train_cvar_shac_v17_fold_seed(
            b_syn, b_syn, split, spec.build_env_cfg(), spec.build_reward_cfg(), sc,
            seed=11313, device='cpu',
        )
        assert np.isfinite(flog['actor_loss_end'])
        assert np.isfinite(flog['critic_loss_end'])
        w_test = flog['w_test_oos']
        assert w_test.shape == (40, 14)
        assert np.all(np.isfinite(w_test))
        assert float(np.max(np.abs(w_test))) <= 0.1801
        assert float(np.max(np.sum(np.abs(w_test), axis=1))) <= 2.0005
        assert float(np.max(np.abs(np.sum(w_test, axis=1)))) <= 0.0501
        assert float(np.max(np.abs(w_test[~b_syn.alive[170:210]]))) == 0.0
        assert flog['odd_dim'] == V17_STATE_ODD_DIM
        assert flog['even_dim'] == V17_STATE_EVEN_DIM


def test_v17_crossgen_prereg_garch_uniform_c0_pipeline():
    """Verify Opt-07 StrongDD AutoHier + GARCH Low-Kurtosis + Opt-08 Locked Uniform R3 satisfy hard C0 & 0.00e+00 sign-odd."""
    b_syn = _make_synthetic_bundle(T=180, N=12, btc_absent=False, seed=1709)
    rng = np.random.default_rng(1709)
    fam_map = {}
    for fi in range(6):
        w = np.zeros((180, 12), dtype=np.float32)
        raw = rng.normal(0.02, 0.09, size=(120, 12)).astype(np.float32)
        w[60:] = apply_heavy_side_c0_panel(raw, b_syn.alive[60:], max_coin=0.18, max_net=0.05, max_gross=2.0)
        fam_map[f'Fam_{fi}'] = w

    w_pr, _ = build_prereg_40f_strongdd_autohier(
        b_syn, fam_map, n_clusters=3, lag=2, cov_window=60, vol_window=24, update_every=6, max_net=0.05,
    )
    w_ga = apply_causal_garch_dvol_tailcap_overlay(
        b_syn, w_pr, stagger_bars=2, target_vol_ann=0.095, max_mult=3.0,
        garch_hl=4.0, garch_L=18, garch_mult=1.20, use_corr24=True,
        dvol_win=42, dvol_ceil_ratio=0.82, dd_throttle_k=1.5, dd_z0=0.20,
        cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
        w_db=0.006, derisk_drop=0.16, max_net=0.05, post_heavy_side=True,
    )
    w_u, part_active = _apply_opt08_uniform_r3(b_syn, w_ga, quote_vol_4h=None)
    assert part_active is False
    for wm in (w_pr, w_ga, w_u):
        assert float(np.max(np.abs(wm[:60]))) == 0.0
        assert float(np.max(np.abs(wm))) <= 0.1801
        assert float(np.max(np.sum(np.abs(wm), axis=1))) <= 2.0005
        assert float(np.max(np.abs(np.sum(wm, axis=1)))) <= 0.0501
        assert float(np.max(np.abs(wm[~b_syn.alive]))) == 0.0


def test_v17_chunked_output_manifest_sha256_roundtrip(tmp_path):
    """Verify 1.5MB chunked output split + manifest SHA-256 + reassembly logic matches byte-for-byte."""
    src_tar = tmp_path / 'sample_outputs.tar.gz'
    dummy = tmp_path / 'payload.bin'
    dummy.write_bytes(os.urandom(350_000))
    with tarfile.open(src_tar, 'w:gz') as tf:
        tf.add(dummy, arcname='payload.bin')

    chunk_bytes = 65_536
    full_h = hashlib.sha256()
    parts_meta = []
    with src_tar.open('rb') as src:
        idx = 0
        while True:
            buf = src.read(chunk_bytes)
            if not buf:
                break
            full_h.update(buf)
            pname = f'{src_tar.name}.dlpart_{idx:05d}'
            (tmp_path / pname).write_bytes(buf)
            parts_meta.append({'name': pname, 'bytes': len(buf), 'sha256': hashlib.sha256(buf).hexdigest()})
            idx += 1
    assert len(parts_meta) >= 3

    reassembled = tmp_path / 'reassembled.tar.gz'
    chk_h = hashlib.sha256()
    with reassembled.open('wb') as dst:
        for pm in parts_meta:
            p = tmp_path / pm['name']
            assert _sha256_file(p) == pm['sha256']
            data = p.read_bytes()
            chk_h.update(data)
            dst.write(data)
    assert chk_h.hexdigest() == full_h.hexdigest()
    assert reassembled.read_bytes() == src_tar.read_bytes()
    with tarfile.open(reassembled, 'r:gz') as tf:
        assert tf.getnames() == ['payload.bin']


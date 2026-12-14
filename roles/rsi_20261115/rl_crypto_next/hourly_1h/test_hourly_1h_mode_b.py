"""Unit, FP32 equivariance, stream-sealing, 168-bar causal poison, and smoke tests for Mode B (Pure 1h RL)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    EVEN_NAMES_1H,
    ODD_NAMES_1H,
    SYMBOLS_16,
    HourlyMarketBundle,
    _hourly_bundle_sha256,
    save_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    CVaRSHACConfig1H,
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    apply_causal_1h_invcorr_dd_blend,
    build_1h_actor,
    build_1h_critic,
    deterministic_rollout_1h_actor,
    probe_1h_equivariance,
    project_weights_1h_torch,
    resolve_1h_stream_spec,
    reward_step_1h_torch,
    train_cvar_shac_1h_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.train_1h_gpu import (
    H1_FAMILIES,
    main as train_1h_main,
)


def _make_synthetic_1h_bundle(T: int = 260, N: int = 16, seed: int = 2026) -> HourlyMarketBundle:
    """Build a tiny self-contained synthetic 1h bundle (260 bars x 16 coins x 36 odd x 15 even)."""
    rng = np.random.default_rng(int(seed))
    timestamps = pd.date_range('2024-01-01 00:00:00', periods=T, freq='1h')
    symbols = list(SYMBOLS_16[:N])
    odd_names = list(ODD_NAMES_1H)
    even_names = list(EVEN_NAMES_1H)

    alive = np.ones((T, N), dtype=bool)
    # Mark last coin dead on first 20 bars and bar 200..204 to verify dead-coin masking on every path
    alive[:20, -1] = False
    alive[200:205, -2] = False

    mkt = rng.normal(0.0, 0.006, size=(T, 1))
    idio = rng.normal(0.0, 0.008, size=(T, N))
    ret1 = np.where(alive, np.clip(0.8 * mkt + idio, -0.08, 0.08), 0.0).astype(np.float32)

    funding = np.zeros((T, N), dtype=np.float32)
    settle_mask = (np.arange(T) % 8) == 0
    funding[settle_mask] = np.where(
        alive[settle_mask],
        rng.normal(0.0001, 0.00025, size=(int(settle_mask.sum()), N)),
        0.0,
    ).astype(np.float32)

    vol_ref = np.where(alive, rng.uniform(0.005, 0.020, size=(T, N)), 0.005).astype(np.float32)
    v6 = np.where(alive, vol_ref * rng.uniform(0.7, 1.8, size=(T, N)), 0.005).astype(np.float32)

    # Strictly SPD causal shrunk covariance [T, N, N]
    cov_shrunk = np.zeros((T, N, N), dtype=np.float32)
    eye = np.eye(N, dtype=np.float64)
    for t in range(T):
        v_t = vol_ref[t].astype(np.float64)
        cov_t = 0.25 * np.outer(v_t, v_t) + 0.75 * np.diag(v_t * v_t) + 1e-6 * eye
        cov_shrunk[t] = cov_t.astype(np.float32)

    X_odd = np.where(
        alive[:, :, None],
        np.tanh(rng.normal(0.0, 0.7, size=(T, N, len(odd_names)))),
        0.0,
    ).astype(np.float32)
    X_even = np.where(
        alive[:, :, None],
        rng.uniform(0.05, 1.2, size=(T, N, len(even_names))),
        0.0,
    ).astype(np.float32)
    # Populate global market-state channel `e_mkt_prem168_z` cleanly
    prem_z_idx = even_names.index('e_mkt_prem168_z')
    X_even[:, :, prem_z_idx] = np.where(alive, rng.normal(0.0, 1.0, size=(T, 1)), 0.0).astype(np.float32)

    sha = _hourly_bundle_sha256(
        timestamps, symbols, odd_names, even_names,
        ret1, funding, v6, vol_ref, cov_shrunk, alive, X_odd, X_even,
    )
    return HourlyMarketBundle(
        timestamps=timestamps,
        symbols=symbols,
        X_odd=X_odd,
        X_even=X_even,
        odd_names=odd_names,
        even_names=even_names,
        ret1=ret1,
        funding=funding,
        v6=v6,
        vol_ref=vol_ref,
        cov_shrunk=cov_shrunk,
        alive=alive,
        btc_idx=0,
        data_sha256=sha,
    )


def test_mode_b_dynamic_stream_slicing_and_equivariance_all_families() -> None:
    """Verify dynamic prefix slicing + 0.00e+00 FP32 odd actor, even critic, and <1e-5 perm equivariance."""
    spec = resolve_1h_stream_spec(ODD_NAMES_1H, EVEN_NAMES_1H)
    assert len(spec.price_idx) == 18
    assert len(spec.carry_fund_idx) == 5
    assert len(spec.carry_basis_idx) == 7
    assert len(spec.carry_full_idx) == 12
    assert len(spec.crowd_idx) == 6
    assert ODD_NAMES_1H[spec.mom6_idx] == 'p_mom6h'
    assert ODD_NAMES_1H[spec.mom24_idx] == 'p_mom24h'
    assert spec.oi_d24_even_idx is not None and EVEN_NAMES_1H[spec.oi_d24_even_idx] == 'e_oi_d24h'
    assert spec.mkt_prem_even_idx is not None and EVEN_NAMES_1H[spec.mkt_prem_even_idx] == 'e_mkt_prem168_z'

    # Permuting channel names order proves ZERO hardcoded column index assumptions!
    rng = np.random.default_rng(7)
    shuf_odd = [ODD_NAMES_1H[i] for i in rng.permutation(len(ODD_NAMES_1H))]
    shuf_even = [EVEN_NAMES_1H[i] for i in rng.permutation(len(EVEN_NAMES_1H))]
    spec_s = resolve_1h_stream_spec(shuf_odd, shuf_even)
    assert shuf_odd[spec_s.mom6_idx] == 'p_mom6h'
    assert shuf_odd[spec_s.mom24_idx] == 'p_mom24h'
    assert spec_s.oi_d24_even_idx is not None and shuf_even[spec_s.oi_d24_even_idx] == 'e_oi_d24h'
    assert spec_s.mkt_prem_even_idx is not None and shuf_even[spec_s.mkt_prem_even_idx] == 'e_mkt_prem168_z'

    base_cfg = CVaRSHACConfig1H(d_model=32, d_critic=32)
    configs = [fam.build_shac_cfg(base_cfg) for fam in H1_FAMILIES] + [
        CVaRSHACConfig1H(d_model=32, d_critic=32, hard_mask_price=True, hard_mask_crowd=True, carry_mode='basis_only'),
    ]
    for cfg in configs:
        actor = build_1h_actor(cfg, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu')
        critic = build_1h_critic(cfg, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu')
        probe = probe_1h_equivariance(actor, critic, device='cpu', n_coins_list=(16,), lambda_cvar=cfg.lambda_cvar)
        assert probe['mu_sign_odd_max_err'] == 0.0, f'Actor not exact 0.0 sign-odd: {probe}'
        assert probe['q10_sign_even_max_err'] == 0.0, f'Critic Q10 not exact 0.0 sign-even: {probe}'
        assert probe['cvar_sign_even_max_err'] == 0.0, f'Critic CVaR not exact 0.0 sign-even: {probe}'
        assert probe['exact_fp32_zero'] is True
        assert probe['perm_max_err'] < 1e-5, f'Permutation equivariance error too high: {probe}'

    # Verify 1h projection sign-oddness, strict zero-centering (max_net=0.05), and R6.1 reward sign-evenness
    torch.manual_seed(181)
    B, N = 4, 16
    score = torch.randn(B, N) * 0.6
    w_prev = torch.randn(B, N) * 0.02
    alive = torch.ones(B, N)
    alive[:, -1] = 0.0
    v_eff = torch.rand(B, N) * 0.015 + 0.004
    a = torch.randn(B, N, N) * 0.001
    cov_t = torch.bmm(a, a.transpose(1, 2)) + 5e-5 * torch.eye(N).unsqueeze(0)
    p_corr = torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    mb = torch.rand(B, N) * 0.8 + 0.6
    eq_dd = torch.rand(B) * 0.03
    mom6, mom24 = torch.randn(B, N) * 1.4, torch.randn(B, N) * 1.4
    oi_d24, v_ratio = torch.rand(B, N), torch.rand(B, N) * 2.0 + 0.5
    mm = torch.rand(B) * 0.4 + 0.8
    ecfg = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, corr_lam=0.35, zero_center=True)

    wp = project_weights_1h_torch(score, w_prev, alive, v_eff, cov_t, p_corr, mb, eq_dd, mom6, mom24, oi_d24, v_ratio, ecfg, m_mkt_t=mm)
    wn = project_weights_1h_torch(-score, -w_prev, alive, v_eff, cov_t, p_corr, mb, eq_dd, -mom6, -mom24, oi_d24, v_ratio, ecfg, m_mkt_t=mm)
    assert float((wp + wn).abs().max().item()) < 1e-6
    assert float(wp[:, -1].abs().max().item()) == 0.0
    assert float(wp.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-6
    assert float(wp.abs().max().item()) <= 0.18 + 1e-6
    assert float(wp.abs().sum(dim=-1).max().item()) <= 2.0 + 1e-6

    ret = torch.randn(B, N) * 0.01
    fnd = torch.randn(B, N) * 0.0005
    for fmult in (0.85, 0.0):
        rcfg = RewardConfig1H(funding_reward_mult=fmult)
        rp, _ = reward_step_1h_torch(RewardState1H.zeros(B, N, torch.device('cpu')), wp, w_prev, ret, fnd, v_eff, v_eff * v_ratio, mb, cov_t, alive, rcfg, m_mkt_t=mm)
        rn, _ = reward_step_1h_torch(RewardState1H.zeros(B, N, torch.device('cpu')), -wp, -w_prev, -ret, -fnd, v_eff, v_eff * v_ratio, mb, cov_t, alive, rcfg, m_mkt_t=mm)
        assert float((rp - rn).abs().max().item()) < 1e-6


def test_mode_b_strict_stream_sealing() -> None:
    """Perturbing masked Carry / Crowd / Funding channels must produce exact 0.00e+00 output change."""
    spec = resolve_1h_stream_spec(ODD_NAMES_1H, EVEN_NAMES_1H)
    g = torch.Generator().manual_seed(42)
    so = torch.randn((4, 16, spec.state_odd_dim), generator=g)
    se = torch.rand((4, 16, spec.state_even_dim), generator=g) + 0.1
    so[:, -2:, :] = 0.0
    se[:, -2:, :] = 0.0

    # 1. Fam3: Pure Price + Taker (`hard_mask_carry=True, hard_mask_crowd=True`)
    cfg_f3 = H1_FAMILIES[2].build_shac_cfg(CVaRSHACConfig1H(d_model=32, d_critic=32))
    actor_f3 = build_1h_actor(cfg_f3, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
    so_p, se_p = so.clone(), se.clone()
    for ch in list(spec.carry_full_idx) + list(spec.crowd_idx):
        so_p[:, :, ch] = torch.randn((4, 16), generator=g) * 15.0
    for ch in list(spec.even_carry_idx) + list(spec.even_crowd_idx):
        se_p[:, :, ch] = torch.rand((4, 16), generator=g) * 15.0 + 1.0
    with torch.no_grad():
        mu1, _ = actor_f3(so, se)
        mu2, _ = actor_f3(so_p, se_p)
    assert float((mu1 - mu2).abs().max().item()) == 0.0

    # 2. Fam2: Sealed Basis+Price (`carry_mode='basis_only', hard_mask_crowd=True`) -> seals c_fund_* and k_* + crowd even!
    cfg_f2 = H1_FAMILIES[1].build_shac_cfg(CVaRSHACConfig1H(d_model=32, d_critic=32))
    actor_f2 = build_1h_actor(cfg_f2, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
    so_p2, se_p2 = so.clone(), se.clone()
    for ch in list(spec.carry_fund_idx) + list(spec.crowd_idx):
        so_p2[:, :, ch] = torch.randn((4, 16), generator=g) * 15.0
    for ch in list(spec.even_crowd_idx):
        se_p2[:, :, ch] = torch.rand((4, 16), generator=g) * 15.0 + 1.0
    with torch.no_grad():
        mu1_b, _ = actor_f2(so, se)
        mu2_b, _ = actor_f2(so_p2, se_p2)
    assert float((mu1_b - mu2_b).abs().max().item()) == 0.0


def test_mode_b_strict_168bar_causal_poison_invariance() -> None:
    """Poisoning 168 future bars (>= cut) must cause 0.00e+00 change on [:cut] across all panels, rollouts & blender."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=99)
    cut = 260 - 168  # exact 168-bar future poison window [92..260)
    assert 260 - cut == 168

    poison = copy.deepcopy(bundle)
    rng = np.random.default_rng(777)
    poison.ret1[cut:] = rng.uniform(-0.5, 0.5, size=poison.ret1[cut:].shape).astype(np.float32)
    poison.funding[cut:] = rng.uniform(-0.05, 0.05, size=poison.funding[cut:].shape).astype(np.float32)
    poison.X_odd[cut:] = rng.normal(0.0, 50.0, size=poison.X_odd[cut:].shape).astype(np.float32)
    poison.X_even[cut:] = rng.uniform(0.0, 50.0, size=poison.X_even[cut:].shape).astype(np.float32)
    poison.v6[cut:] = rng.uniform(0.05, 1.0, size=poison.v6[cut:].shape).astype(np.float32)
    poison.vol_ref[cut:] = rng.uniform(0.05, 1.0, size=poison.vol_ref[cut:].shape).astype(np.float32)
    poison.cov_shrunk[cut:] = poison.cov_shrunk[cut:] * 25.0

    ecfg = EnvConfig1H(rebalance_bars=6, corr_window=336, beta_window=504, corr_lam=0.35)
    rcfg = RewardConfig1H()
    env_c = Fast1HCryptoEnv(bundle, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem168_mkt_vol=True)
    env_p = Fast1HCryptoEnv(poison, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem168_mkt_vol=True)

    assert float((env_c.p_corr[:cut] - env_p.p_corr[:cut]).abs().max().item()) == 0.0
    assert float((env_c.mkt_beta[:cut] - env_p.mkt_beta[:cut]).abs().max().item()) == 0.0
    assert float((env_c.v_eff[:cut] - env_p.v_eff[:cut]).abs().max().item()) == 0.0
    assert float((env_c.m_mkt[:cut] - env_p.m_mkt[:cut]).abs().max().item()) == 0.0

    shac_cfg = CVaRSHACConfig1H(d_model=32, d_critic=32)
    torch.manual_seed(123)
    actor = build_1h_actor(shac_cfg, bundle.odd_names, bundle.even_names, device='cpu')
    w_c, _ = deterministic_rollout_1h_actor(actor, env_c, t_start=0, t_end=cut - 1, cfg=shac_cfg)
    w_p, _ = deterministic_rollout_1h_actor(actor, env_p, t_start=0, t_end=cut - 1, cfg=shac_cfg)
    assert float(np.max(np.abs(w_c - w_p))) == 0.0

    # Verify causal 1h InvCorr-DD blender has 0.00e+00 future-poison invariance on [:cut]!
    w_f1 = np.zeros((260, 16), dtype=np.float32)
    w_f2 = np.zeros((260, 16), dtype=np.float32)
    w_f1[:cut - 1] = w_c
    w_f2[:cut - 1] = w_c * 0.7
    w_f1_p, w_f2_p = w_f1.copy(), w_f2.copy()
    w_f1_p[cut:] = rng.normal(0.0, 0.1, size=(168, 16)).astype(np.float32)
    w_f2_p[cut:] = rng.normal(0.0, 0.1, size=(168, 16)).astype(np.float32)
    b_c = apply_causal_1h_invcorr_dd_blend(bundle, {'f1': w_f1, 'f2': w_f2}, vol_window=48, corr_window=72)
    b_p = apply_causal_1h_invcorr_dd_blend(poison, {'f1': w_f1_p, 'f2': w_f2_p}, vol_window=48, corr_window=72)
    assert float(np.max(np.abs(b_c[:cut] - b_p[:cut]))) == 0.0


def test_mode_b_2iter_training_finite_grads_and_hard_c0_compliance() -> None:
    """Fast 2-iter end-to-end training & rollout smoke test: finite grads + hard C0 compliance on every bar."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=314)
    split = CryptoFoldSplit(
        refit='2024-01-08',
        train_start=20,
        train_end=120,
        val_start=120,
        val_end=180,
        test_start=180,
        test_end=260,
        purge_bars=168,
    )
    spec = H1_FAMILIES[0]
    ecfg = spec.build_env_cfg()
    rcfg = spec.build_reward_cfg()
    cfg = spec.build_shac_cfg(CVaRSHACConfig1H(d_model=32, d_critic=32, num_envs=4, horizon=12, total_iters=2, critic_epochs=1))

    actor, critic, flog = train_cvar_shac_1h_fold_seed(
        bundle, split, ecfg, rcfg, cfg, seed=20101, device='cpu'
    )
    assert np.isfinite(flog['actor_loss_end'])
    assert np.isfinite(flog['critic_loss_end'])
    assert all(torch.isfinite(p).all() for p in actor.parameters())
    assert all(torch.isfinite(p).all() for p in critic.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0 for p in actor.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0 for p in critic.parameters())

    w_val = flog['w_val_oos']
    w_test = flog['w_test_oos']
    assert w_val is not None and w_val.shape == (split.val_end - 1 - split.val_start, 16)
    assert w_test.shape == (split.test_end - split.test_start, 16)

    # Hard C0 compliance check on EVERY bar of both val and test OOS matrices
    for w_mat, t0, t1 in [(w_val, split.val_start, split.val_end - 1), (w_test, split.test_start, split.test_end)]:
        assert np.all(np.isfinite(w_mat))
        dead_mask = ~bundle.alive[t0:t1]
        if np.any(dead_mask):
            assert float(np.max(np.abs(w_mat[dead_mask]))) == 0.0
        assert float(np.max(np.abs(w_mat))) <= ecfg.max_coin + 1e-6
        assert float(np.max(np.abs(np.sum(w_mat, axis=1)))) <= ecfg.max_net + 1e-6
        assert float(np.max(np.sum(np.abs(w_mat), axis=1))) <= ecfg.max_gross + 1e-6


def test_mode_b_cli_smoke_with_mode_a_blend_and_resume(tmp_path: Path) -> None:
    """End-to-end CLI smoke on saved synthetic 1h bundle + optional Mode A MTF blend + checkpoint resume."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=512)
    bpath = tmp_path / 'synth_u16_1h_bundle.npz'
    save_hourly_bundle(bundle, bpath)

    # Synthetic Mode A `.npz` matching `mode_a_hybrid.py` contract (`w_a3_full_hybrid` + `data_sha256_1h`)
    rng = np.random.default_rng(19)
    w_a3 = np.where(bundle.alive, rng.normal(0.0, 0.03, size=(260, 16)), 0.0).astype(np.float32)
    w_a3 = w_a3 - np.where(bundle.alive, np.mean(w_a3, axis=1, keepdims=True), 0.0).astype(np.float32)
    mode_a_path = tmp_path / 'mode_a_1h_oos.npz'
    np.savez_compressed(mode_a_path, w_a3_full_hybrid=w_a3, data_sha256_1h=np.array(bundle.data_sha256))

    ckpt_dir = tmp_path / 'ckpts_1h'
    out_json = tmp_path / 'mode_b_smoke.json'
    rep = train_1h_main([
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
    assert 'ModeA_4h_Baseline_1hEval' in rep['ensembles']
    assert 'MTF_4hModeA_1hModeB_Eq50_50' in rep['ensembles']
    assert 'MTF_4hModeA_1hModeB_CausalInvCorrDD' in rep['ensembles']

    # Verify clean resume & --assemble-from-ckpts path from saved checkpoints
    rep_res = train_1h_main([
        '--device', 'cpu',
        '--smoke',
        '--assemble-from-ckpts',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(tmp_path / 'mode_b_resumed.json'),
        '--mode-a-npz', str(mode_a_path),
    ])
    assert rep_res['data_sha256'] == rep['data_sha256']
    assert len(rep_res['families']) == 2
    assert 'MTF_4hModeA_1hModeB_CausalInvCorrDD' in rep_res['ensembles']

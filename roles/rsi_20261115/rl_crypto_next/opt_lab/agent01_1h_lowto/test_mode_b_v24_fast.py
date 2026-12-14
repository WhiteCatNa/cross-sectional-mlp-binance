"""Ultra-Fast Synthetic Tensor Unit Tests for Mode B v2.4 (T<=48, N<=6, <1.5s on Mac — Cloud Rule V4 Compliant!).

Zero real bundle reads, zero heavy historical scans. Verifies every Mode B v2.4 mathematical invariant:
  1. Bit-exact 0.00e+00 FP32 sign-odd actor & sign-even critic/tau_mult + Price anchor floor on 3-stream families.
  2. Strictly defensive sizing (`max_mult <= 1.0`, NO pro-cyclical >1.0 leverage) + convex vol-cluster cap.
  3. Ex-ante single-coin (`ETH`/`TRX`) risk-share cap: 0.00e+00 FP32 sign-odd + strict concentration reduction.
  4. In-training LOO Top-1 dominance & Top-Day temporal gain-concentration: 0.00e+00 sign-even + exact Bellman credit.
  5. Post-ensemble `apply_causal_1h_v24_defensive_overlay`: 0.00e+00 future-poison, 0.00e+00 FP32 sign-odd, <1e-5 perm, C0.
  6. Apples-to-apples UTC 4h-compounded metrics + HAC + Top-Day + Ex-ETH/Ex-TRX exactness.
  7. Bit-exact v2.2/v2.3 signature compatibility + tiny T=48, N=6 2-iter v2.4 training smoke.
"""
from __future__ import annotations

import ast
import copy
import json
import math

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    EVEN_NAMES_1H,
    ODD_NAMES_1H,
    HourlyMarketBundle,
    _hourly_bundle_sha256,
    save_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import RewardState1H
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.eval_1h_v24_metrics import (
    compound_1h_returns_to_utc_freq,
    eval_1h_v24_apples_to_apples,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V2_FAMILIES,
    MODE_B_V24_EXTENDED_FAMILIES,
    MODE_B_V24_SQUEEZE_DEFENSE_FAM5,
    CVaRSHACConfig1HV2,
    EnvConfig1HV2,
    RewardConfig1HV2,
    build_1h_v2_actor,
    build_1h_v2_critic,
    compute_attached_trajectory_penalties_1h_v2,
    compute_bellman_step_credit_1h_v2,
    compute_smooth_trajectory_sortino_1h_v2,
    probe_1h_v2_equivariance,
    project_weights_1h_v2_torch,
    resolve_1h_v2_stream_spec,
    reward_step_1h_v2_torch,
    train_cvar_shac_1h_v2_fold_seed,
    with_v23_upgrades,
    with_v24_upgrades,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v24_defensive import (
    DefensiveOverlayV24Config,
    MTFDefensiveBlendConfig,
    apply_causal_1h_v24_defensive_overlay,
    blend_mtf_4h_1h_defensive,
    cap_ex_ante_risk_share_torch,
    compute_vol_cluster_defensive_mult_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.train_1h_v2_gpu import (
    main as train_1h_v2_main,
)


def _tiny_synth_bundle(T: int = 48, N: int = 6, seed: int = 2026) -> HourlyMarketBundle:
    """Tiny deterministic synthetic 1h bundle (T=48, N=6) executing in <5ms."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2024-01-01', periods=T, freq='1h')
    syms = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'TRXUSDT', 'XRPUSDT', 'DOGEUSDT'][:N]
    x_odd = rng.normal(0.0, 0.8, size=(T, N, len(ODD_NAMES_1H))).astype(np.float32)
    x_even = rng.uniform(0.1, 1.5, size=(T, N, len(EVEN_NAMES_1H))).astype(np.float32)
    ret1 = rng.normal(0.0, 0.006, size=(T, N)).astype(np.float32)
    funding = rng.normal(0.0, 0.0001, size=(T, N)).astype(np.float32)
    vol_ref = rng.uniform(0.005, 0.015, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.7, 2.2, size=(T, N))).astype(np.float32)
    alive = np.ones((T, N), dtype=bool)
    alive[:, -1] = (np.arange(T) >= 12)  # dead-coin transition test!
    x_odd[~alive] = 0.0
    x_even[~alive] = 0.0
    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        d = np.where(alive[t], vol_ref[t] ** 2, 1e-6)
        cov[t] = np.diag(d).astype(np.float32)
    sha = _hourly_bundle_sha256(
        ts, syms, list(ODD_NAMES_1H), list(EVEN_NAMES_1H),
        ret1, funding, v6, vol_ref, cov, alive, x_odd, x_even,
    )
    return HourlyMarketBundle(
        timestamps=ts,
        symbols=syms,
        odd_names=list(ODD_NAMES_1H),
        even_names=list(EVEN_NAMES_1H),
        X_odd=x_odd,
        X_even=x_even,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        alive=alive,
        cov_shrunk=cov,
        btc_idx=0,
        data_sha256=sha,
    )


def test_v24_exact_fp32_zero_sign_odd_even_and_price_floor() -> None:
    """Verify 0.00e+00 FP32 sign-odd/even on v2.4 actors & strict Price anchor floor >=0.28 on 3-stream families."""
    base_tiny = CVaRSHACConfig1HV2(d_model=16, d_critic=16, d_micro=8)
    g = torch.Generator().manual_seed(11)
    for fam in MODE_B_V2_FAMILIES:
        f24 = with_v24_upgrades(fam)
        scfg = f24.build_shac_cfg(base_tiny)
        actor = build_1h_v2_actor(scfg, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
        critic = build_1h_v2_critic(scfg, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
        probe = probe_1h_v2_equivariance(actor, critic, device='cpu', n_coins_list=(6,), lambda_cvar=scfg.lambda_cvar)
        assert probe['exact_fp32_zero'] is True
        assert probe['mu_sign_odd_max_err'] == 0.0
        assert probe['tau_mult_sign_even_max_err'] == 0.0
        assert probe['q10_sign_even_max_err'] == 0.0
        assert probe['perm_max_err'] < 1e-5

        so = torch.randn((2, 6, actor.odd_dim), generator=g)
        se = torch.rand((2, 6, actor.even_dim), generator=g) + 0.2
        with torch.no_grad():
            actor(so, se)
        g_mean = actor.last_gates.mean(dim=0)
        if not f24.hard_mask_price and not f24.hard_mask_carry and not f24.hard_mask_crowd:
            # 3-stream families MUST maintain Price share >= 0.28!
            assert float(g_mean[0].item()) >= 0.28 - 1e-5
        elif f24.hard_mask_price and f24.hard_mask_crowd:
            # Sealed PureBasis MUST keep Price strictly 0.0!
            assert float(g_mean[0].item()) == 0.0


def test_v24_strict_max_mult_le_1_and_risk_share_cap() -> None:
    """Verify cap_mkt_mult_at_one blocks pro-cyclical >1.0 leverage, vol-cluster stays <=1.0, and risk-share caps ETH."""
    torch.manual_seed(24)
    B, N = 2, 6
    alive = torch.ones((B, N))
    alive[:, -1] = 0.0  # 5 alive coins
    vr_calm = torch.full((B, N), 1.0)
    vr_burst = torch.full((B, N), 2.5)
    m_calm = compute_vol_cluster_defensive_mult_torch(vr_calm, alive, th=1.50, convex_k=1.60, floor=0.35)
    m_burst = compute_vol_cluster_defensive_mult_torch(vr_burst, alive, th=1.50, convex_k=1.60, floor=0.35)
    assert float((m_calm - 1.0).abs().max().item()) == 0.0
    assert bool((m_burst < 0.70).all().item()) and bool((m_burst >= 0.35).all().item())

    # Risk-share cap: bit-exact FP32 sign-odd AND strictly caps concentrated coin 0 (multi-coin balanced sides)!
    vol_ref = torch.full((B, N), 0.010)
    v6 = torch.full((B, N), 0.010)
    w_conc = torch.tensor([[0.12, 0.02, 0.01, -0.07, -0.08, 0.0], [-0.12, -0.02, -0.01, 0.07, 0.08, 0.0]])
    wc_p = cap_ex_ante_risk_share_torch(w_conc, alive, vol_ref, v6, max_risk_share=0.25, n_iters=4, zero_center=True)
    wc_n = cap_ex_ante_risk_share_torch(-w_conc, alive, vol_ref, v6, max_risk_share=0.25, n_iters=4, zero_center=True)
    assert float((wc_p + wc_n).abs().max().item()) == 0.0
    assert float(wc_p[:, -1].abs().max().item()) == 0.0
    assert float(wc_p.sum(dim=-1).abs().max().item()) < 1e-6  # exact zero-net preserved via Heavy-Side balancing!
    rc_before = (w_conc.abs() * vol_ref * alive) / (w_conc.abs() * vol_ref * alive).sum(dim=-1, keepdim=True)
    rc_after = (wc_p.abs() * vol_ref * alive) / (wc_p.abs() * vol_ref * alive).sum(dim=-1, keepdim=True)
    assert float(rc_after.max().item()) < float(rc_before.max().item()) - 0.10

    # Pro-cyclical m_mkt_t=2.5 MUST produce identical output to m_mkt_t=1.0 when cap_mkt_mult_at_one=True!
    score = torch.randn(B, N) * 0.5
    w_prev = torch.zeros(B, N)
    cov_t = 1e-4 * torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    mb = torch.ones(B, N)
    eq_dd = torch.zeros(B)
    z0 = torch.zeros(B, N)
    ec = EnvConfig1HV2(cap_mkt_mult_at_one=True, vol_cluster_cap_th=1.50, max_risk_share_cap=0.25)
    w_m1 = project_weights_1h_v2_torch(
        score, w_prev, alive, vol_ref, vol_ref, cov_t, None, mb, eq_dd, z0, z0, z0, vr_calm, ec,
        m_mkt_t=torch.ones(B), apply_deadband=False,
    )
    w_m25 = project_weights_1h_v2_torch(
        score, w_prev, alive, vol_ref, vol_ref, cov_t, None, mb, eq_dd, z0, z0, z0, vr_calm, ec,
        m_mkt_t=torch.full((B,), 2.5), apply_deadband=False,
    )
    assert float((w_m1 - w_m25).abs().max().item()) == 0.0


def test_v24_loo_dom_and_topday_conc_sign_even_and_grads() -> None:
    """Verify LOO Top-1 dominance & Top-Day temporal concentration are sign-even, differentiable, and Bellman-aligned."""
    B, N, H = 2, 6, 24
    alive = torch.ones((B, N))
    alive[:, -1] = 0.0
    vol_ref = torch.full((B, N), 0.01)
    mb = torch.ones((B, N))
    cov_t = 1e-4 * torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    rc = RewardConfig1HV2(use_risk_share_hhi=True, hhi_free_frac=0.78, w_loo_dom=1.50, loo_risk_cap=0.25, w_topday_conc=2.0)

    # Row 0 concentrated in coin 0 (50% share), Row 1 evenly spread across 5 coins (20% share each)
    w = torch.tensor([[0.10, -0.025, -0.025, -0.025, -0.025, 0.0], [0.04, 0.04, -0.04, -0.02, -0.02, 0.0]], requires_grad=True)
    ret = torch.zeros((B, N))
    fnd = torch.zeros((B, N))
    rp, _, cp = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), w, w.detach(), ret, fnd, vol_ref, vol_ref, mb, cov_t, alive, rc, return_components=True
    )
    rn, _, _ = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), -w.detach(), -w.detach(), -ret, -fnd, vol_ref, vol_ref, mb, cov_t, alive, rc, return_components=True
    )
    assert float((rp.detach() - rn).abs().max().item()) < 1e-6
    assert float(cp['loo_dom_pen'][0].item()) > float(cp['loo_dom_pen'][1].item()) + 1.0
    cp['loo_dom_pen'].sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and float(w.grad[0, 0].abs().item()) > 0.0

    # Top-Day temporal gain concentration: Row 0 gets ALL gain in 1 single spike hour; Row 1 accrues evenly across 24h!
    gr = torch.zeros((2, H))
    gr[0, 5] = 0.024
    gr[1, :] = 0.001
    gr = gr.requires_grad_(True)
    c1 = torch.full((2, H), 1e-5)
    dw = torch.full((2, H), 0.01)
    tp = compute_attached_trajectory_penalties_1h_v2(gr, c1, dw, rc)
    assert float(tp['topday_pen'][0].item()) > float(tp['topday_pen'][1].item()) + 0.5
    tp['topday_pen'].sum().backward()
    assert gr.grad is not None and torch.isfinite(gr.grad).all() and float(gr.grad[0, 5].abs().item()) > 0.0

    # Exact Bellman step-credit allocation MUST still include topday_pen to <1e-5!
    gamma = 0.996
    sc = compute_bellman_step_credit_1h_v2(tp, c1, dw, gamma)
    disc = torch.pow(torch.full((H,), gamma), torch.arange(H, dtype=torch.float32)).unsqueeze(0)
    assert float(((sc * disc).sum(dim=1) - tp['total_traj_pen'].detach()).abs().max().item()) < 1e-5


def test_v24_defensive_overlay_causal_odd_perm_c0_and_max_mult_le_1() -> None:
    """Verify apply_causal_1h_v24_defensive_overlay: 0.00e+00 causal & sign-odd, <1e-5 perm, Hard C0, max_mult<=1.0."""
    b = _tiny_synth_bundle(T=48, N=6, seed=77)
    rng = np.random.default_rng(88)
    w = np.where(b.alive, rng.normal(0.0, 0.05, size=(48, 6)), 0.0).astype(np.float32)
    w[12:, 0] *= 3.0  # artificial single-coin concentration to exercise risk-share cap!
    cfg = DefensiveOverlayV24Config(max_risk_share=0.24, vol_cluster_th=1.35, dd_start=0.005)

    w_out, diag = apply_causal_1h_v24_defensive_overlay(b, w, cfg)
    assert diag['strict_max_mult_le_1'] is True
    assert diag['mult_max'] <= 1.0 + 1e-12
    assert float(np.max(np.abs(w_out[~b.alive]))) == 0.0
    assert float(np.max(np.abs(w_out))) <= 0.18 + 1e-6
    assert float(np.max(np.sum(np.abs(w_out), axis=1))) <= 2.0 + 1e-6
    assert float(np.max(np.abs(np.sum(w_out, axis=1)))) <= 0.05 + 1e-5

    # 1. Exact 0.00e+00 future-poison causal prefix invariance on [:cut]
    cut = 28
    b_p = copy.deepcopy(b)
    b_p.ret1[cut:] = rng.uniform(-0.3, 0.3, size=b_p.ret1[cut:].shape).astype(np.float32)
    b_p.v6[cut:] = rng.uniform(0.05, 0.5, size=b_p.v6[cut:].shape).astype(np.float32)
    w_p = w.copy()
    w_p[cut:] = rng.normal(0.0, 0.15, size=w_p[cut:].shape).astype(np.float32)
    w_out_p, _ = apply_causal_1h_v24_defensive_overlay(b_p, w_p, cfg)
    assert float(np.max(np.abs(w_out[:cut] - w_out_p[:cut]))) == 0.0

    # 2. Exact 0.00e+00 FP32 sign-odd equivariance under (-w, -ret1, -funding)
    b_neg = copy.deepcopy(b)
    b_neg.ret1 = (-b.ret1).astype(np.float32)
    b_neg.funding = (-b.funding).astype(np.float32)
    w_out_n, _ = apply_causal_1h_v24_defensive_overlay(b_neg, -w, cfg)
    assert float(np.max(np.abs(w_out + w_out_n))) == 0.0

    # 3. Coin-permutation equivariance (<1e-5)
    perm = np.array([3, 0, 5, 1, 4, 2])
    b_perm = HourlyMarketBundle(
        timestamps=b.timestamps,
        symbols=[b.symbols[i] for i in perm],
        odd_names=b.odd_names,
        even_names=b.even_names,
        X_odd=b.X_odd[:, perm, :],
        X_even=b.X_even[:, perm, :],
        ret1=b.ret1[:, perm],
        funding=b.funding[:, perm],
        vol_ref=b.vol_ref[:, perm],
        v6=b.v6[:, perm],
        alive=b.alive[:, perm],
        cov_shrunk=b.cov_shrunk[:, perm][:, :, perm],
        btc_idx=1,
        data_sha256=b.data_sha256,
    )
    w_out_perm, _ = apply_causal_1h_v24_defensive_overlay(b_perm, w[:, perm], cfg)
    assert float(np.max(np.abs(w_out_perm - w_out[:, perm]))) < 1e-5


def test_v24_utc_4h_compounded_metrics_exactness_and_topday() -> None:
    """Verify exact UTC 4h compounding identity, HAC lag-6, Top-Day share, Ex-ETH/Ex-TRX, and Hard C0 audit."""
    ts = pd.date_range('2024-01-01 00:00', periods=8, freq='1h')
    r1 = np.array([0.01, -0.02, 0.03, 0.005, -0.01, 0.02, 0.01, -0.005], dtype=np.float64)
    r4, ts4 = compound_1h_returns_to_utc_freq(r1, ts, freq='4h')
    assert len(r4) == 2
    assert math.isclose(r4[0], (1.01 * 0.98 * 1.03 * 1.005) - 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r4[1], (0.99 * 1.02 * 1.01 * 0.995) - 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert ts4[0] == pd.Timestamp('2024-01-01 00:00') and ts4[1] == pd.Timestamp('2024-01-01 04:00')

    b = _tiny_synth_bundle(T=48, N=6, seed=101)
    rng = np.random.default_rng(102)
    w = np.where(b.alive, rng.normal(0.0, 0.02, size=(48, 6)), 0.0).astype(np.float32)
    w = np.where(b.alive, w - np.mean(w, axis=1, keepdims=True), 0.0).astype(np.float32)
    res = eval_1h_v24_apples_to_apples(b, w, start='2024-01-01', end='2024-01-03', top_days_k=1)
    assert 'utc_4h_compounded' in res and 'native_1h' in res and 'concentration_and_breadth' in res
    assert np.isfinite(res['utc_4h_compounded']['cost1']['sharpe'])
    assert np.isfinite(res['utc_4h_compounded']['hac_lag6']['nw_sharpe'])
    assert res['concentration_and_breadth']['ex_eth_4h_1x'] is not None
    assert res['concentration_and_breadth']['ex_trx_4h_1x'] is not None
    assert res['hard_c0']['c0_pass'] is True


def test_v24_signature_compat_and_tiny_2iter_train_smoke() -> None:
    """Verify zero v2.4 key leaks into v2.2/v2.3 dicts + fast T=48, N=6 2-iter end-to-end v2.4 training smoke."""
    v24_only_keys = {
        'min_price_share', 'cap_mkt_mult_at_one', 'vol_cluster_cap_th', 'vol_cluster_cap_k',
        'vol_cluster_floor', 'max_risk_share_cap', 'hhi_free_frac', 'w_loo_dom', 'loo_risk_cap',
        'w_topday_conc', 'w_traj_sortino', 'sortino_s0',
    }
    for fam in MODE_B_V2_FAMILIES:
        assert v24_only_keys.isdisjoint(fam.to_dict().keys())
        assert v24_only_keys.isdisjoint(with_v23_upgrades(fam).to_dict().keys())
        f24 = with_v24_upgrades(fam)
        assert f24.cap_mkt_mult_at_one is True and f24.max_risk_share_cap == 0.120 and f24.w_loo_dom == 1.50

    b = _tiny_synth_bundle(T=48, N=6, seed=303)
    sp = CryptoFoldSplit(refit='2024-01-02', train_start=4, train_end=26, val_start=26, val_end=36, test_start=36, test_end=48, purge_bars=0)
    f24 = with_v24_upgrades(MODE_B_V2_FAMILIES[0])
    ec, rc = f24.build_env_cfg(), f24.build_reward_cfg()
    sc = f24.build_shac_cfg(CVaRSHACConfig1HV2(d_model=16, d_critic=16, d_micro=8, num_envs=4, horizon=12, total_iters=2, critic_epochs=1))
    actor, critic, fl = train_cvar_shac_1h_v2_fold_seed(b, sp, ec, rc, sc, seed=2401, device='cpu')
    assert np.isfinite(fl['actor_loss_end']) and np.isfinite(fl['critic_loss_end'])
    assert all(torch.isfinite(p).all() for p in actor.parameters())
    assert all(torch.isfinite(p).all() for p in critic.parameters())
    w_te = fl['w_test_oos']
    assert w_te is not None and np.all(np.isfinite(w_te))
    assert float(np.max(np.abs(w_te))) <= ec.max_coin + 1e-6
    assert float(np.max(np.sum(np.abs(w_te), axis=1))) <= ec.max_gross + 1e-6
    assert float(np.max(np.abs(np.sum(w_te, axis=1)))) <= ec.max_net + 1e-5


def test_v24_fam5_squeeze_defense_nocrowd_sealing_and_equivariance() -> None:
    """Verify Fam5 (NoCrowd Price+Basis 12h) has 0.00e+00 Crowd/Funding/Micro invariance, 0.00e+00 eq, & Price>=0.55."""
    assert len(MODE_B_V24_EXTENDED_FAMILIES) == 5
    f5 = MODE_B_V24_SQUEEZE_DEFENSE_FAM5
    scfg = f5.build_shac_cfg(CVaRSHACConfig1HV2(d_model=16, d_critic=16, d_micro=8))
    actor = build_1h_v2_actor(scfg, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
    critic = build_1h_v2_critic(scfg, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
    probe = probe_1h_v2_equivariance(actor, critic, device='cpu', n_coins_list=(6,), lambda_cvar=scfg.lambda_cvar)
    assert probe['exact_fp32_zero'] is True and probe['perm_max_err'] < 1e-5

    spec = resolve_1h_v2_stream_spec(ODD_NAMES_1H, EVEN_NAMES_1H)
    g = torch.Generator().manual_seed(505)
    so = torch.randn((2, 6, spec.base.state_odd_dim), generator=g)
    se = torch.rand((2, 6, spec.base.state_even_dim), generator=g) + 0.2
    so_p, se_p = so.clone(), se.clone()
    # Perturb ALL Crowd odd + Funding odd + Micro odd + Crowd even by 50x -> MUST produce EXACT 0.00e+00 output change!
    for ch in list(spec.base.crowd_idx) + list(spec.base.carry_fund_idx) + list(spec.micro_price_idx) + list(spec.micro_carry_full_idx):
        so_p[:, :, ch] = torch.randn((2, 6), generator=g) * 50.0
    for ch in list(spec.base.even_crowd_idx):
        se_p[:, :, ch] = torch.rand((2, 6), generator=g) * 20.0 + 1.0
    with torch.no_grad():
        mu1, tau1 = actor(so, se)
        g_mean = actor.last_gates.mean(dim=0)
        mu2, tau2 = actor(so_p, se_p)
    assert float((mu1 - mu2).abs().max().item()) == 0.0
    assert float((tau1 - tau2).abs().max().item()) == 0.0
    assert float(g_mean[0].item()) >= 0.55 - 1e-5  # Price anchor >= 55%
    assert float(g_mean[2].item()) == 0.0         # Crowd strictly sealed at 0.0!


def test_v24_mtf_defensive_combiner_invariants_and_no_leverage() -> None:
    """Verify blend_mtf_4h_1h_defensive: 0.00e+00 causal & sign-odd, <1e-5 perm, Hard C0, convex sum<=1.0, DD-tilt."""
    b = _tiny_synth_bundle(T=48, N=6, seed=606)
    rng = np.random.default_rng(607)
    wa = np.where(b.alive, rng.normal(0.0, 0.04, size=(48, 6)), 0.0).astype(np.float32)
    wb = np.where(b.alive, rng.normal(0.0, 0.02, size=(48, 6)), 0.0).astype(np.float32)
    bcfg = MTFDefensiveBlendConfig(risk_budget_a=0.75, risk_budget_b=0.25, dd_tilt_k=18.0, apply_v24_overlay=True)
    ocfg = DefensiveOverlayV24Config(max_risk_share=0.25, vol_cluster_th=1.40, dd_start=0.005)

    w_mtf, diag = blend_mtf_4h_1h_defensive(b, wa, wb, bcfg, ocfg)
    assert diag['strict_convex_no_leverage'] is True
    assert diag['max_alpha_sum'] <= 1.0 + 1e-12
    assert diag['overlay_mult_max'] <= 1.0 + 1e-12
    assert float(np.max(np.abs(w_mtf[~b.alive]))) == 0.0
    assert float(np.max(np.abs(w_mtf))) <= 0.18 + 1e-6
    assert float(np.max(np.sum(np.abs(w_mtf), axis=1))) <= 2.0 + 1e-6
    assert float(np.max(np.abs(np.sum(w_mtf, axis=1)))) <= 0.05 + 1e-5

    # Exact 0.00e+00 future-poison causality
    cut = 28
    b_p = copy.deepcopy(b)
    b_p.ret1[cut:] = rng.uniform(-0.3, 0.3, size=b_p.ret1[cut:].shape).astype(np.float32)
    wa_p, wb_p = wa.copy(), wb.copy()
    wa_p[cut:] = rng.normal(0.0, 0.1, size=wa_p[cut:].shape).astype(np.float32)
    wb_p[cut:] = rng.normal(0.0, 0.1, size=wb_p[cut:].shape).astype(np.float32)
    w_mtf_p, _ = blend_mtf_4h_1h_defensive(b_p, wa_p, wb_p, bcfg, ocfg)
    assert float(np.max(np.abs(w_mtf[:cut] - w_mtf_p[:cut]))) == 0.0

    # Exact 0.00e+00 FP32 sign-oddness
    b_neg = copy.deepcopy(b)
    b_neg.ret1 = (-b.ret1).astype(np.float32)
    b_neg.funding = (-b.funding).astype(np.float32)
    w_mtf_n, _ = blend_mtf_4h_1h_defensive(b_neg, -wa, -wb, bcfg, ocfg)
    assert float(np.max(np.abs(w_mtf + w_mtf_n))) == 0.0


def test_v24_synthetic_eth_crash_and_short_squeeze_stress() -> None:
    """Inject a synthetic -30% ETH blowup + 3x vol-burst short squeeze (T=48, N=6) and verify v2.4 cuts MDD & ETH drag."""
    b = _tiny_synth_bundle(T=48, N=6, seed=707)
    b.alive[:, :] = True
    b.ret1[:, :] = 0.0005
    b.funding[:, :] = 0.0
    b.vol_ref[:, :] = 0.010
    b.v6[:, :] = 0.010
    # Inject acute 3x vol burst + single-coin ETH (idx=1) -30% blowup across bars 20..25!
    b.v6[19:26, :] = 0.032
    b.ret1[20:26, 1] = -0.055  # cumulative ~-29% ETH blowup!

    # Concentrated ETH-heavy long portfolio (multi-coin balanced sides: ETH=+0.12, BTC=+0.02, SOL=+0.01, shorts=-0.05 each)
    w_raw = np.tile(np.array([[0.02, 0.12, 0.01, -0.05, -0.05, -0.05]], dtype=np.float32), (48, 1))
    w_def, diag = apply_causal_1h_v24_defensive_overlay(
        b, w_raw, DefensiveOverlayV24Config(max_risk_share=0.22, vol_cluster_th=1.40, dd_start=0.005)
    )
    assert diag['strict_max_mult_le_1'] is True
    assert diag['mult_min'] < 0.55  # defensive cap fired hard during the 3x vol burst + DD!

    m_raw = eval_1h_v24_apples_to_apples(b, w_raw, start='2024-01-01', end='2024-01-03', top_days_k=1)
    m_def = eval_1h_v24_apples_to_apples(b, w_def, start='2024-01-01', end='2024-01-03', top_days_k=1)
    # Strictly shallower MDD AND strictly lower max single-coin risk share!
    assert m_def['native_1h']['cost1']['mdd_pct'] > m_raw['native_1h']['cost1']['mdd_pct'] + 1.0
    assert m_def['concentration_and_breadth']['max_coin_risk_share_max'] < m_raw['concentration_and_breadth']['max_coin_risk_share_max'] - 0.10


def test_v24_edge_cases_all_dead_single_alive_flash_crash_and_partial_utc() -> None:
    """Verify zero NaN/Inf on all-dead bars, 1-alive bars, -55% flash crash, and partial UTC 4h buckets."""
    b = _tiny_synth_bundle(T=48, N=6, seed=808)
    b.timestamps = pd.date_range('2024-01-01 02:00', periods=48, freq='1h')  # mid-4h-block start!
    b.alive[10, :] = False               # all-dead bar!
    b.alive[11, :] = False
    b.alive[11, 0] = True                # single-alive coin bar!
    b.ret1[24, :] = -0.55                # extreme -55% market-wide flash crash!
    b.v6[24, :] = b.vol_ref[24, :] * 6.0

    rng = np.random.default_rng(809)
    w = np.where(b.alive, rng.normal(0.0, 0.04, size=(48, 6)), 0.0).astype(np.float32)
    w_def, diag = apply_causal_1h_v24_defensive_overlay(b, w, DefensiveOverlayV24Config())
    assert np.all(np.isfinite(w_def))
    assert diag['strict_max_mult_le_1'] is True
    assert float(np.max(np.abs(w_def[10]))) == 0.0
    assert float(np.max(np.abs(w_def[11, 1:]))) == 0.0
    ev = eval_1h_v24_apples_to_apples(b, w_def, start='2024-01-01', end='2024-01-04', top_days_k=1)
    assert np.isfinite(ev['utc_4h_compounded']['cost1']['sharpe'])
    assert np.isfinite(ev['utc_4h_compounded']['ex_kurtosis_4h'])
    assert ev['hard_c0']['c0_pass'] is True


def test_v24_cli_smoke_fam5_and_defensive_mtf_assembly(tmp_path: Path) -> None:
    """Verify full train_1h_v2_gpu --v24-preset --include-fam5 CLI smoke on tiny T=64, N=6 synthetic bundle (<1.5s!)."""
    b = _tiny_synth_bundle(T=64, N=6, seed=909)
    bpath = tmp_path / 'tiny_v24_64x6.npz'
    save_hourly_bundle(b, bpath)

    # 1. Standalone Fam5 (NoCrowd Anti-Squeeze) CLI smoke
    rep5 = train_1h_v2_main([
        '--device', 'cpu',
        '--smoke',
        '--v24-preset',
        '--include-fam5',
        '--only-family', '4',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(tmp_path / 'ckpts_f5'),
        '--out-json', str(tmp_path / 'f5_v24.json'),
    ])
    fe5 = rep5['families']['H1V24_Fam5_SqueezeDefense_NoCrowd_12h']
    assert fe5['equivariance_probe']['exact_fp32_zero'] is True
    assert 'metrics_v24_utc4h' in fe5
    assert fe5['metrics_v24_utc4h']['hard_c0']['c0_pass'] is True

    # 2. Multi-family --v24-preset + Mode A MTF defensive convex assembly smoke
    rng = np.random.default_rng(910)
    w_a = np.where(b.alive, rng.normal(0.0, 0.02, size=(64, 6)), 0.0).astype(np.float32)
    w_a = np.where(b.alive, w_a - np.mean(w_a, axis=1, keepdims=True), 0.0).astype(np.float32)
    ma_path = tmp_path / 'mode_a_tiny.npz'
    np.savez_compressed(ma_path, w_a3_full_hybrid=w_a, data_sha256_1h=np.array(b.data_sha256))

    rep_ens = train_1h_v2_main([
        '--device', 'cpu',
        '--smoke',
        '--v24-preset',
        '--bundle-path', str(bpath),
        '--ckpt-dir', str(tmp_path / 'ckpts_ens'),
        '--out-json', str(tmp_path / 'ens_v24.json'),
        '--mode-a-npz', str(ma_path),
    ])
    assert any(k.endswith('_CausalInvCorrDD_Defensive') for k in rep_ens['ensembles'])
    assert 'MTF_4hModeA_1hModeBV24_DefensiveConvex' in rep_ens['ensembles']
    m_mtf = rep_ens['ensembles']['MTF_4hModeA_1hModeBV24_DefensiveConvex']['metrics_v24_utc4h']
    assert m_mtf['hard_c0']['c0_pass'] is True
    assert np.isfinite(m_mtf['utc_4h_compounded']['cost1']['sharpe'])


def test_v24_smooth_trajectory_sortino_monotone_and_bellman() -> None:
    """Verify Smooth Trajectory-Sortino: strictly risk-monotone on mu>0 AND mu<0, zero upside penalty, exact Bellman."""
    bar_vt = 0.001
    # Row 0: mu > 0 with low downside vs Row 1: SAME mu > 0 with high downside
    # Row 2: mu < 0 with low downside vs Row 3: SAME mu < 0 with high downside (naive Sortino fails here!)
    # Row 4: pure upside bars (r > 0) -> upside vol dispersion must produce EXACT 0.0 denominator penalty!
    r_pos_lo = [0.6, 0.6, 0.6, -0.2, 0.6, 0.6, 0.6, -0.2]   # mean = +0.40
    r_pos_hi = [1.4, 1.4, 1.4, -2.6, 1.4, 1.4, 1.4, -2.6]   # mean = +0.40, higher downside vol!
    r_neg_lo = [-0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4]  # mean = -0.40
    r_neg_hi = [0.8, 0.8, 0.8, -4.0, 0.8, 0.8, 0.8, -4.0]        # mean = -0.40, much higher downside vol!
    r_up_a = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]            # mean = +0.50, zero downside
    r_up_b = [0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9]            # mean = +0.50, high upside vol, zero downside
    nr = torch.tensor([r_pos_lo, r_pos_hi, r_neg_lo, r_neg_hi, r_up_a, r_up_b], dtype=torch.float32) * bar_vt

    ms, alloc_w = compute_smooth_trajectory_sortino_1h_v2(nr, bar_vt, s0=0.70)
    # 1. Strictly risk-monotone on BOTH mu > 0 AND mu < 0!
    assert float(ms[0].item()) > float(ms[1].item()) + 1e-3
    assert float(ms[2].item()) > float(ms[3].item()) + 1e-3
    # 2. Exact zero upside-volatility suppression!
    assert abs(float(ms[4].item()) - float(ms[5].item())) < 1e-6
    assert abs(float(ms[4].item()) - 0.50) < 1e-6

    # 3. Gradient flow & exact Bellman step-credit conservation (< 1e-5) inside compute_attached_trajectory_penalties_1h_v2
    rc = RewardConfig1HV2(w_topday_conc=2.0, w_traj_sortino=0.08, sortino_s0=0.70)
    gross = (nr + 0.0001).clone().detach().requires_grad_(True)
    cost = torch.full_like(nr, 0.0001)
    dw = torch.full_like(nr, 0.02)
    tp = compute_attached_trajectory_penalties_1h_v2(gross, cost, dw, rc)
    tp['sortino_pen'].sum().backward()
    assert gross.grad is not None and torch.isfinite(gross.grad).all()
    # Since sortino_pen = -w * H * msortino, increasing ANY return must reduce sortino_pen (grad < 0)!
    assert float(gross.grad.max().item()) < 0.0

    gamma = 0.996
    credit = compute_bellman_step_credit_1h_v2(tp, cost, dw, gamma)
    disc = torch.pow(torch.full((8,), gamma), torch.arange(8, dtype=torch.float32)).unsqueeze(0)
    recon = (credit * disc).sum(dim=1)
    assert float((recon - tp['total_traj_pen'].detach()).abs().max().item()) < 1e-5


def test_v24_dual_funding_lag1_vs_lag2_and_variance_ratio() -> None:
    """Verify funding_lag2 parity when locked across hr%8==7, divergence on hr%8==7 cheat, and finite VR(4h/1h)."""
    b = _tiny_synth_bundle(T=48, N=6, seed=1111)
    b.alive[:, :] = True
    # Put non-zero funding strictly on 8h settlement bars (00:00, 08:00, 16:00 UTC)
    b.funding[:, :] = 0.0
    for t in range(48):
        if int(b.timestamps[t].hour) % 8 == 0:
            b.funding[t, :] = np.array([0.002, -0.002, 0.001, -0.001, 0.0015, -0.0015], dtype=np.float32)

    rng = np.random.default_rng(1112)
    # Case A: Locked weights across hr%8==7 (trades only at hr%8==6 -> w[t-1] == w[t-2] at every hr%8==0 settlement!)
    w_locked = np.zeros((48, 6), dtype=np.float32)
    cur = np.zeros(6, dtype=np.float32)
    for t in range(48):
        if t == 0 or int(b.timestamps[t].hour) % 8 == 6:
            v = rng.normal(0.0, 0.03, size=6).astype(np.float32)
            cur = v - float(np.mean(v))
        w_locked[t] = cur
    ev_locked = eval_1h_v24_apples_to_apples(b, w_locked, start='2024-01-01', end='2024-01-03', top_days_k=1)
    u4_locked = ev_locked['utc_4h_compounded']
    assert u4_locked['funding_hr7_delta_l1_mean'] == 0.0
    assert u4_locked['funding_lag_delta_sr_4h'] == 0.0
    assert u4_locked['funding_lag2_4h_1x'] == u4_locked['cost1']['sharpe']
    assert np.isfinite(u4_locked['vr_4h_over_1h']) and u4_locked['vr_4h_over_1h'] > 0.0

    # Case B: Synthetic 0ms hr%8==7 funding-cheat strategy (flips into -sign(funding) only at hr%8==7!)
    w_cheat = np.zeros((48, 6), dtype=np.float32)
    for t in range(48):
        if int(b.timestamps[t].hour) % 8 == 7:
            w_cheat[t] = np.array([-0.06, 0.06, -0.03, 0.03, -0.04, 0.04], dtype=np.float32)
        else:
            w_cheat[t] = np.array([0.02, -0.02, 0.01, -0.01, 0.01, -0.01], dtype=np.float32)
    ev_cheat = eval_1h_v24_apples_to_apples(b, w_cheat, start='2024-01-01', end='2024-01-03', top_days_k=1)
    u4_cheat = ev_cheat['utc_4h_compounded']
    assert u4_cheat['funding_hr7_delta_l1_mean'] > 0.20
    assert u4_cheat['funding_lag2_4h_1x'] < u4_cheat['cost1']['sharpe'] - 1.0


def test_v24_opt16_colab_bench_spec_parser_compat() -> None:
    """Verify colab_bench_spec.json yields ONLY CPU-safe colab_eval_v24_defensive on CPU and all GPU jobs on CUDA."""
    spec_path = Path(__file__).resolve().parent / 'colab_bench_spec.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    assert spec['cloud_rule_v4_compliant'] is True
    assert spec['allow_tf32_disabled'] is True
    jobs = spec['jobs']
    assert len(jobs) == 8
    cpu_jobs = [j for j in jobs if not bool(j.get('requires_gpu', False))]
    gpu_jobs = [j for j in jobs if bool(j.get('requires_gpu', False))]
    assert len(cpu_jobs) == 2 and len(gpu_jobs) == 6
    assert all(j['compute_tier'] == 'colab_l4_gpu' for j in gpu_jobs)

    # Cross-check directly against Opt-16's real _extract_cpu_cli_commands parser if sibling module is present
    try:
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
            _extract_cpu_cli_commands,
        )
    except Exception:
        return
    cpu_cmds = _extract_cpu_cli_commands(spec, cuda_available=False)
    assert [cid for cid, _ in cpu_cmds] == ['opt01_cpu_v24_defensive_mtf_and_utc4h_audit']
    gpu_cmds = _extract_cpu_cli_commands(spec, cuda_available=True)
    assert len(gpu_cmds) == 7  # 1 CPU audit + 5 L4 family training jobs + 1 post-L4 assembly (pytest skipped as Phase 1)


def test_v24_defensive_prefund_lock_hr7_zero_race_parity() -> None:
    """Verify prefund_lock_hr7=True delivers exact 0.00e+00 funding_lag1==lag2 parity, 0.00e+00 sign-odd/causal & C0."""
    b = _tiny_synth_bundle(T=48, N=6, seed=1201)
    b.alive[:, :] = True
    b.funding[:, :] = 0.0
    for t in range(48):
        if int(b.timestamps[t].hour) % 8 == 0:
            b.funding[t, :] = np.array([0.0025, -0.0025, 0.001, -0.001, 0.0015, -0.0015], dtype=np.float32)

    rng = np.random.default_rng(1202)
    w = rng.normal(0.0, 0.04, size=(48, 6)).astype(np.float32)
    w -= np.mean(w, axis=1, keepdims=True)
    cfg = DefensiveOverlayV24Config(prefund_lock_hr7=True, max_risk_share=0.25, vol_cluster_th=1.40, dd_start=0.005)
    w_out, diag = apply_causal_1h_v24_defensive_overlay(b, w, cfg)
    assert diag['strict_max_mult_le_1'] is True

    ev = eval_1h_v24_apples_to_apples(b, w_out, start='2024-01-01', end='2024-01-03', top_days_k=1)
    u4 = ev['utc_4h_compounded']
    assert ev['hard_c0']['c0_pass'] is True
    assert u4['funding_hr7_delta_l1_mean'] == 0.0
    assert u4['funding_lag_delta_sr_4h'] == 0.0
    assert u4['funding_lag2_4h_1x'] == u4['cost1']['sharpe']

    # Exact 0.00e+00 FP32 sign-odd
    b_neg = copy.deepcopy(b)
    b_neg.ret1 = (-b.ret1).astype(np.float32)
    b_neg.funding = (-b.funding).astype(np.float32)
    w_out_n, _ = apply_causal_1h_v24_defensive_overlay(b_neg, -w, cfg)
    assert float(np.max(np.abs(w_out + w_out_n))) == 0.0

    # Exact 0.00e+00 future-poison causality
    cut = 25
    b_p = copy.deepcopy(b)
    b_p.ret1[cut:] = rng.uniform(-0.2, 0.2, size=b_p.ret1[cut:].shape).astype(np.float32)
    w_p = w.copy()
    w_p[cut:] = rng.normal(0.0, 0.08, size=w_p[cut:].shape).astype(np.float32)
    w_out_p, _ = apply_causal_1h_v24_defensive_overlay(b_p, w_p, cfg)
    assert float(np.max(np.abs(w_out[:cut] - w_out_p[:cut]))) == 0.0

    # Edge case: coin delists right on hr%8==7 -> dead coin must remain exact 0.0 and Hard C0 pass!
    b_delist = copy.deepcopy(b)
    hr7_bar = next(t for t in range(1, 48) if int(b.timestamps[t].hour) % 8 == 7)
    b_delist.alive[hr7_bar:, 0] = False
    w_dl, _ = apply_causal_1h_v24_defensive_overlay(b_delist, w, cfg)
    assert float(np.max(np.abs(w_dl[~b_delist.alive]))) == 0.0
    ev_dl = eval_1h_v24_apples_to_apples(b_delist, w_dl, start='2024-01-01', end='2024-01-03', top_days_k=1)
    assert ev_dl['hard_c0']['c0_pass'] is True


def test_v24_static_isolation_and_contract_hygiene() -> None:
    """Fast AST & contract audit over core v2.4 library modules (<0.1s): syntax, TF32 off, no subprocess, v2.4 family locks."""
    opt_dir = Path(__file__).resolve().parent
    core_files = [
        'derived_physics_1h.py',
        'mode_b_v24_defensive.py',
        'eval_1h_v24_metrics.py',
        'mode_b_v2_module.py',
        'train_1h_v2_gpu.py',
        'colab_eval_v24_defensive.py',
    ]
    for fname in core_files:
        src = (opt_dir / fname).read_text(encoding='utf-8')
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != 'subprocess' for alias in node.names), f'Unexpected subprocess in {fname}'
            elif isinstance(node, ast.ImportFrom):
                assert node.module != 'subprocess', f'Unexpected subprocess in {fname}'

    trainer_src = (opt_dir / 'train_1h_v2_gpu.py').read_text(encoding='utf-8')
    assert 'enforce_exact_fp32_cuda_v14()' in trainer_src

    assert len(MODE_B_V24_EXTENDED_FAMILIES) == 5
    for fam in MODE_B_V24_EXTENDED_FAMILIES:
        assert fam.cap_mkt_mult_at_one is True
        assert 0.0 < fam.max_risk_share_cap <= 0.120 + 1e-9
        assert fam.firm_upper_mult == 2.5
        assert fam.w_traj_sortino > 0.0
        assert fam.use_bellman_step_credit is True
        assert fam.attach_terminal_dd is True
        assert fam.use_antithetic_envs is True

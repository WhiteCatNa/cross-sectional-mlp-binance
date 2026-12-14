"""Comprehensive Unit, FP32 Equivariance, Causality, Hard-C0, and Low-TO Init Tests for Mode B v2."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    DEFAULT_1H_BUNDLE_PATH,
    EVEN_NAMES_1H,
    ODD_NAMES_1H,
    HourlyMarketBundle,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    Fast1HCryptoEnv,
    RewardState1H,
    compute_1h_eff_vol_panel,
    compute_causal_1h_market_state_vol_panel,
    compute_causal_ew_mkt_beta_1h_panel,
    compute_causal_row_norm_zca_1h_panel,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.test_hourly_1h_mode_b import _make_synthetic_1h_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.bench_causal_lowto_postproc import (
    apply_causal_lowto_filter_np,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.derived_physics_1h import (
    DERIVED_1H_EVEN_NAMES,
    DERIVED_1H_ODD_NAMES,
    augment_hourly_bundle_with_derived_physics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V2_FAMILIES,
    CVaRSHACConfig1HV2,
    EnvConfig1HV2,
    RewardConfig1HV2,
    build_1h_v2_actor,
    build_1h_v2_critic,
    compute_attached_trajectory_penalties_1h_v2,
    compute_bellman_step_credit_1h_v2,
    compute_cross_coin_vrex_penalty_1h_v2,
    deterministic_rollout_1h_v2_actor,
    differentiable_l1_prox_step_torch,
    export_colab_v2_spec_dict,
    probe_1h_v2_equivariance,
    project_weights_1h_v2_torch,
    resolve_1h_v2_stream_spec,
    reward_step_1h_v2_torch,
    train_cvar_shac_1h_v2_fold_seed,
    with_v23_upgrades,
)


def test_v2_dynamic_macro_micro_partition_and_zero_hardcoding() -> None:
    """Verify purely syntactic Macro (>=24h) vs Micro (<24h) partitioning is invariant to column shuffling."""
    spec = resolve_1h_v2_stream_spec(ODD_NAMES_1H, EVEN_NAMES_1H)
    macro_p_names = {ODD_NAMES_1H[i] for i in spec.macro_price_idx}
    micro_p_names = {ODD_NAMES_1H[i] for i in spec.micro_price_idx}
    macro_c_names = {ODD_NAMES_1H[i] for i in spec.macro_carry_full_idx}
    micro_c_names = {ODD_NAMES_1H[i] for i in spec.micro_carry_full_idx}

    assert {'p_mom24h', 'p_mom72h', 'p_mom168h', 'p_mom504h', 'p_taker24h'}.issubset(macro_p_names)
    assert {'p_ret1h', 'p_mom3h', 'p_mom6h', 'p_cs_rev3h', 'p_vwap_dev6h', 'p_taker1h'}.issubset(micro_p_names)
    assert {'c_fund_24h', 'c_fund_168h', 'c_fund_rk168h', 'c_basis_prem24h', 'c_basis_prem168h'}.issubset(macro_c_names)
    assert {'c_basis_vel6h', 'c_basis_z168h', 'c_basis_prem1h', 'c_fund_pre_settle'}.issubset(micro_c_names)
    assert macro_p_names.isdisjoint(micro_p_names)
    assert macro_c_names.isdisjoint(micro_c_names)
    assert len(macro_p_names) + len(micro_p_names) == len(spec.base.price_idx)
    assert len(macro_c_names) + len(micro_c_names) == len(spec.base.carry_full_idx)

    # Shuffled order must recover identical channel name sets!
    rng = np.random.default_rng(123)
    shuf_odd = [ODD_NAMES_1H[i] for i in rng.permutation(len(ODD_NAMES_1H))]
    shuf_even = [EVEN_NAMES_1H[i] for i in rng.permutation(len(EVEN_NAMES_1H))]
    spec_s = resolve_1h_v2_stream_spec(shuf_odd, shuf_even)
    assert {shuf_odd[i] for i in spec_s.macro_price_idx} == macro_p_names
    assert {shuf_odd[i] for i in spec_s.micro_price_idx} == micro_p_names
    assert {shuf_odd[i] for i in spec_s.macro_carry_full_idx} == macro_c_names
    assert {shuf_odd[i] for i in spec_s.micro_carry_full_idx} == micro_c_names


def test_v2_exact_fp32_zero_equivariance_all_families() -> None:
    """Verify 0.00e+00 FP32 sign-odd `mu`, sign-even `tau_mult` & critic, and <1e-5 perm equivariance (36o/15e & 44o/19e)."""
    base_cfg = CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16)
    aug_odd = list(ODD_NAMES_1H) + list(DERIVED_1H_ODD_NAMES)
    aug_even = list(EVEN_NAMES_1H) + list(DERIVED_1H_EVEN_NAMES)
    cases = [
        (fam.build_shac_cfg(base_cfg), aug_odd if fam.use_derived_physics else ODD_NAMES_1H, aug_even if fam.use_derived_physics else EVEN_NAMES_1H)
        for fam in MODE_B_V2_FAMILIES
    ] + [
        (CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, hard_mask_micro=True), ODD_NAMES_1H, EVEN_NAMES_1H),
        (CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, hard_mask_carry=True, hard_mask_crowd=True), ODD_NAMES_1H, EVEN_NAMES_1H),
        (CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, hard_mask_price=True, carry_mode='basis_only'), ODD_NAMES_1H, EVEN_NAMES_1H),
    ]
    for cfg, odd_n, even_n in cases:
        actor = build_1h_v2_actor(cfg, odd_n, even_n, device='cpu')
        critic = build_1h_v2_critic(cfg, odd_n, even_n, device='cpu')
        probe = probe_1h_v2_equivariance(actor, critic, device='cpu', n_coins_list=(16,), lambda_cvar=cfg.lambda_cvar)
        assert probe['mu_sign_odd_max_err'] == 0.0, f'mu not bit-exact 0.0 odd: {probe}'
        assert probe['tau_mult_sign_even_max_err'] == 0.0, f'tau_mult not bit-exact 0.0 even: {probe}'
        assert probe['q10_sign_even_max_err'] == 0.0, f'Q10 not bit-exact 0.0 even: {probe}'
        assert probe['cvar_sign_even_max_err'] == 0.0, f'CVaR not bit-exact 0.0 even: {probe}'
        assert probe['exact_fp32_zero'] is True
        assert probe['perm_max_err'] < 1e-5, f'perm error too large: {probe}'


def test_v2_strict_stream_and_micro_sealing() -> None:
    """Perturbing masked Carry / Crowd / Funding / Micro channels must produce exact 0.00e+00 output change."""
    spec = resolve_1h_v2_stream_spec(ODD_NAMES_1H, EVEN_NAMES_1H)
    g = torch.Generator().manual_seed(77)
    so = torch.randn((4, 16, spec.base.state_odd_dim), generator=g)
    se = torch.rand((4, 16, spec.base.state_even_dim), generator=g) + 0.1
    so[:, -2:, :] = 0.0
    se[:, -2:, :] = 0.0

    # 1. Fam3: PureBasis (`carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True`)
    # -> seals p_* + c_fund_* (macro & micro!) + k_* + even_crowd with exact 0.00e+00 invariance!
    cfg_f3 = MODE_B_V2_FAMILIES[2].build_shac_cfg(CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16))
    actor_f3 = build_1h_v2_actor(cfg_f3, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
    so_p, se_p = so.clone(), se.clone()
    for ch in list(spec.base.price_idx) + list(spec.base.carry_fund_idx) + list(spec.base.crowd_idx):
        so_p[:, :, ch] = torch.randn((4, 16), generator=g) * 20.0
    for ch in list(spec.base.even_crowd_idx):
        se_p[:, :, ch] = torch.rand((4, 16), generator=g) * 10.0 + 1.0
    with torch.no_grad():
        mu1, tau1 = actor_f3(so, se)
        mu2, tau2 = actor_f3(so_p, se_p)
    assert float((mu1 - mu2).abs().max().item()) == 0.0
    assert float((tau1 - tau2).abs().max().item()) == 0.0

    # 2. hard_mask_micro=True -> perturbing ALL micro channels must produce exact 0.00e+00 change!
    cfg_nm = CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, hard_mask_micro=True)
    actor_nm = build_1h_v2_actor(cfg_nm, ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu').eval()
    so_pm = so.clone()
    for ch in list(spec.micro_price_idx) + list(spec.micro_carry_full_idx):
        so_pm[:, :, ch] = torch.randn((4, 16), generator=g) * 20.0
    with torch.no_grad():
        mu_a, _ = actor_nm(so, se)
        mu_b, _ = actor_nm(so_pm, se)
    assert float((mu_a - mu_b).abs().max().item()) == 0.0


def test_v2_differentiable_l1_prox_layer_invariants_and_grads() -> None:
    """Verify 0.00e+00 sign-odd, exact 0.00 frozen-coin churn, active-set ZC, and smooth gradients."""
    torch.manual_seed(99)
    B, N = 4, 16
    alive = torch.ones((B, N))
    alive[:, -1] = 0.0
    w_prev = torch.randn((B, N)) * 0.03 * alive
    w_prev = (w_prev - w_prev.sum(dim=-1, keepdim=True) / alive.sum(dim=-1, keepdim=True)) * alive

    # Perturb only coins 0, 1, 2 beyond deadband (0.015), keep coins 3..14 strictly inside deadband (0.005)!
    delta = torch.zeros((B, N))
    delta[:, 0] = 0.040
    delta[:, 1] = -0.035
    delta[:, 2] = 0.025
    delta[:, 3:15] = 0.004
    w_target = (w_prev + delta).detach().requires_grad_(True)
    tau = torch.full((B, N), 0.015, requires_grad=True)

    w_out = differentiable_l1_prox_step_torch(w_target, w_prev, alive, tau, alpha_eff=0.40, active_set_zc=True)
    # Coins 3..14 MUST stay at EXACT 0.00 turnover (zero leakage from active-set zero-centering!)
    assert float((w_out[:, 3:15] - w_prev[:, 3:15]).abs().max().item()) == 0.0
    # Dead coin MUST stay 0.0
    assert float(w_out[:, -1].abs().max().item()) == 0.0
    # Active-set trade delta MUST be zero-centered (net weight preserved!)
    assert float((w_out.sum(dim=-1) - w_prev.sum(dim=-1)).abs().max().item()) < 1e-6

    # Bit-exact 0.00e+00 FP32 sign-odd check
    with torch.no_grad():
        wp = differentiable_l1_prox_step_torch(w_target.detach(), w_prev, alive, tau.detach(), alpha_eff=0.40, active_set_zc=True)
        wn = differentiable_l1_prox_step_torch(-w_target.detach(), -w_prev, alive, tau.detach(), alpha_eff=0.40, active_set_zc=True)
        assert float((wp + wn).abs().max().item()) == 0.0

    # Gradients MUST flow cleanly through both w_target and tau!
    loss = (w_out * w_out).sum()
    loss.backward()
    assert w_target.grad is not None and torch.isfinite(w_target.grad).all()
    assert float(w_target.grad[:, :3].abs().sum().item()) > 0.0
    assert tau.grad is not None and torch.isfinite(tau.grad).all()
    assert float(tau.grad[:, :3].abs().sum().item()) > 0.0


def test_v2_projection_c0_and_reward_sign_symmetry() -> None:
    """Verify project_weights_1h_v2_torch sign-odd + Hard C0 and reward_step_1h_v2_torch sign-even."""
    torch.manual_seed(303)
    B, N = 4, 16
    score = torch.randn(B, N) * 0.7
    w_prev = torch.randn(B, N) * 0.02
    alive = torch.ones(B, N)
    alive[:, -1] = 0.0
    w_prev = w_prev * alive
    v_eff = torch.rand(B, N) * 0.015 + 0.004
    vol_ref = torch.rand(B, N) * 0.012 + 0.003
    a = torch.randn(B, N, N) * 0.001
    cov_t = torch.bmm(a, a.transpose(1, 2)) + 5e-5 * torch.eye(N).unsqueeze(0)
    p_corr = torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    mb = torch.rand(B, N) * 0.8 + 0.6
    eq_dd = torch.rand(B) * 0.03
    mom6, mom24 = torch.randn(B, N) * 1.4, torch.randn(B, N) * 1.4
    oi_d24, v_ratio = torch.rand(B, N), torch.rand(B, N) * 2.5 + 0.5
    mm = torch.rand(B) * 0.4 + 0.8
    tau_mult = torch.rand(B, N) * 0.6 + 0.7
    ecfg = EnvConfig1HV2()

    wp = project_weights_1h_v2_torch(
        score, w_prev, alive, v_eff, vol_ref, cov_t, p_corr, mb, eq_dd, mom6, mom24, oi_d24, v_ratio, ecfg,
        tau_mult=tau_mult, m_mkt_t=mm,
    )
    wn = project_weights_1h_v2_torch(
        -score, -w_prev, alive, v_eff, vol_ref, cov_t, p_corr, mb, eq_dd, -mom6, -mom24, oi_d24, v_ratio, ecfg,
        tau_mult=tau_mult, m_mkt_t=mm,
    )
    assert float((wp + wn).abs().max().item()) < 1e-6
    assert float(wp[:, -1].abs().max().item()) == 0.0
    assert float(wp.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-6
    assert float(wp.abs().max().item()) <= 0.18 + 1e-6
    assert float(wp.abs().sum(dim=-1).max().item()) <= 2.0 + 1e-6

    ret = torch.randn(B, N) * 0.01
    fnd = torch.randn(B, N) * 0.0005
    rcfg = RewardConfig1HV2(w_cost_extra=2.50, w_dw_quad=0.120, w_to_budget_traj=0.65, to_budget_ann=22.0)
    rp, _, cp = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), wp, w_prev, ret, fnd, vol_ref, vol_ref * v_ratio, mb, cov_t, alive, rcfg, m_mkt_t=mm, return_components=True
    )
    rn, _, cn = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), -wp, -w_prev, -ret, -fnd, vol_ref, vol_ref * v_ratio, mb, cov_t, alive, rcfg, m_mkt_t=mm, return_components=True
    )
    assert float((rp - rn).abs().max().item()) < 1e-6

    # Verify attached trajectory DD + 1x/2x/3x stress + TO-budget barrier sign-evenness & finite grads even at -95% crash!
    gr_seq = torch.stack([cp['gross_ret'], torch.full((B,), -0.95), cp['gross_ret']], dim=1).detach().requires_grad_(True)
    c1_seq = torch.stack([cp['cost_1x'], cp['cost_1x'], cp['cost_1x']], dim=1).detach().requires_grad_(True)
    dw_seq = torch.stack([cp['dw_l1'], cp['dw_l1'], cp['dw_l1']], dim=1).detach().requires_grad_(True)
    tp = compute_attached_trajectory_penalties_1h_v2(gr_seq, c1_seq, dw_seq, rcfg, dd_init=eq_dd)
    assert torch.isfinite(tp['total_traj_pen']).all()
    tp['total_traj_pen'].sum().backward()
    assert gr_seq.grad is not None and torch.isfinite(gr_seq.grad).all()
    assert c1_seq.grad is not None and torch.isfinite(c1_seq.grad).all()
    assert dw_seq.grad is not None and torch.isfinite(dw_seq.grad).all()


def test_v2_strict_168bar_causal_poison_invariance() -> None:
    """Poisoning 168 future bars (>= cut) must cause exact 0.00e+00 change on [:cut] for rollout & post-filter."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=99)
    cut = 260 - 168
    poison = copy.deepcopy(bundle)
    rng = np.random.default_rng(777)
    poison.ret1[cut:] = rng.uniform(-0.5, 0.5, size=poison.ret1[cut:].shape).astype(np.float32)
    poison.funding[cut:] = rng.uniform(-0.05, 0.05, size=poison.funding[cut:].shape).astype(np.float32)
    poison.X_odd[cut:] = rng.normal(0.0, 50.0, size=poison.X_odd[cut:].shape).astype(np.float32)
    poison.X_even[cut:] = rng.uniform(0.0, 50.0, size=poison.X_even[cut:].shape).astype(np.float32)
    poison.v6[cut:] = rng.uniform(0.05, 1.0, size=poison.v6[cut:].shape).astype(np.float32)
    poison.vol_ref[cut:] = rng.uniform(0.05, 1.0, size=poison.vol_ref[cut:].shape).astype(np.float32)
    poison.cov_shrunk[cut:] = poison.cov_shrunk[cut:] * 25.0

    for fam in MODE_B_V2_FAMILIES:
        ecfg = fam.build_env_cfg()
        rcfg = fam.build_reward_cfg()
        scfg = fam.build_shac_cfg(CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16))
        env_c = Fast1HCryptoEnv(bundle, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem168_mkt_vol=True)
        env_p = Fast1HCryptoEnv(poison, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem168_mkt_vol=True)
        torch.manual_seed(123)
        actor = build_1h_v2_actor(scfg, bundle.odd_names, bundle.even_names, device='cpu')
        w_c, _ = deterministic_rollout_1h_v2_actor(actor, env_c, ecfg, t_start=0, t_end=cut - 1, cfg=scfg)
        w_p, _ = deterministic_rollout_1h_v2_actor(actor, env_p, ecfg, t_start=0, t_end=cut - 1, cfg=scfg)
        assert float(np.max(np.abs(w_c - w_p))) == 0.0

    # Also verify causal low-TO post-filter has 0.00e+00 future-poison invariance & sign-oddness
    w_syn = np.where(bundle.alive, rng.normal(0.0, 0.03, size=(260, 16)), 0.0).astype(np.float32)
    w_syn_p = w_syn.copy()
    w_syn_p[cut:] = rng.normal(0.0, 0.2, size=(168, 16)).astype(np.float32)
    f_c = apply_causal_lowto_filter_np(w_syn, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=12, ema_alpha=0.10, deadband=0.010, vol_ref=bundle.vol_ref)
    f_p = apply_causal_lowto_filter_np(w_syn_p, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=12, ema_alpha=0.10, deadband=0.010, vol_ref=poison.vol_ref)
    f_n = apply_causal_lowto_filter_np(-w_syn, bundle.alive, bundle.timestamps, mode='l1_prox_ema', rebalance_bars=12, ema_alpha=0.10, deadband=0.010, vol_ref=bundle.vol_ref)
    assert float(np.max(np.abs(f_c[:cut] - f_p[:cut]))) == 0.0
    assert float(np.max(np.abs(f_c + f_n))) == 0.0


def test_v2_2iter_training_all_3_families_and_hard_c0() -> None:
    """Fast 2-iter end-to-end training smoke across ALL 3 Mode B v2 families: finite grads + Hard C0 + spec export."""
    bundle = _make_synthetic_1h_bundle(T=260, N=16, seed=314)
    split = CryptoFoldSplit(
        refit='2024-01-08',
        train_start=20,
        train_end=140,
        val_start=140,
        val_end=190,
        test_start=190,
        test_end=260,
        purge_bars=168,
    )
    small_base = CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, num_envs=4, horizon=24, total_iters=2, critic_epochs=1)
    for fam in MODE_B_V2_FAMILIES:
        ecfg = fam.build_env_cfg()
        rcfg = fam.build_reward_cfg()
        scfg = fam.build_shac_cfg(small_base)
        actor, critic, flog = train_cvar_shac_1h_v2_fold_seed(bundle, split, ecfg, rcfg, scfg, seed=21101, device='cpu')
        assert np.isfinite(flog['actor_loss_end'])
        assert np.isfinite(flog['critic_loss_end'])
        assert all(torch.isfinite(p).all() for p in actor.parameters())
        assert all(torch.isfinite(p).all() for p in critic.parameters())
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0 for p in actor.parameters())
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0 for p in critic.parameters())

        for w_mat, t0, t1 in [(flog['w_val_oos'], split.val_start, split.val_end - 1), (flog['w_test_oos'], split.test_start, split.test_end)]:
            assert w_mat is not None and np.all(np.isfinite(w_mat))
            dead_m = ~bundle.alive[t0:t1]
            if np.any(dead_m):
                assert float(np.max(np.abs(w_mat[dead_m]))) == 0.0
            assert float(np.max(np.abs(w_mat))) <= ecfg.max_coin + 1e-6
            assert float(np.max(np.abs(np.sum(w_mat, axis=1)))) <= ecfg.max_net + 1e-6
            assert float(np.max(np.sum(np.abs(w_mat), axis=1))) <= ecfg.max_gross + 1e-6

    spec_dict = export_colab_v2_spec_dict()
    assert spec_dict['allow_tf32_disabled'] is True
    assert len(spec_dict['families']) == 4


def test_v2_real_train2022_init_low_to_and_extreme_tail_brake() -> None:
    """Verify strictly on pre-2024 train_2022 that ALL 4 v2.2 AND v2.3 families start <20x/yr TO & <3% off-reb brake."""
    if not DEFAULT_1H_BUNDLE_PATH.is_file():
        return
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _run_train2022_init_audit()
    finally:
        torch.set_num_threads(prev_threads)


def _run_train2022_init_audit() -> None:
    b_full = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    ts = b_full.timestamps
    tr_idx = np.flatnonzero((ts >= pd.Timestamp('2022-01-01')) & (ts < pd.Timestamp('2022-02-15')))
    t0, t1 = int(tr_idx[0]), int(tr_idx[-1])
    years = float(t1 - t0) / 8760.0
    # Exact causal prefix slice [:t1+2] + shared ZCA/beta panels keeps runtime <6s with bit-exact causal equivalence!
    K = t1 + 2
    bundle = HourlyMarketBundle(
        timestamps=b_full.timestamps[:K],
        symbols=b_full.symbols,
        odd_names=b_full.odd_names,
        even_names=b_full.even_names,
        X_odd=b_full.X_odd[:K],
        X_even=b_full.X_even[:K],
        ret1=b_full.ret1[:K],
        funding=b_full.funding[:K],
        vol_ref=b_full.vol_ref[:K],
        v6=b_full.v6[:K],
        alive=b_full.alive[:K],
        cov_shrunk=b_full.cov_shrunk[:K],
        btc_idx=b_full.btc_idx,
        data_sha256=b_full.data_sha256,
    )
    aug_bundle = augment_hourly_bundle_with_derived_physics(bundle)
    ec0 = MODE_B_V2_FAMILIES[0].build_env_cfg()
    p_corr = compute_causal_row_norm_zca_1h_panel(bundle.ret1, bundle.alive, window=ec0.corr_window, lam=ec0.corr_lam)
    m_beta = compute_causal_ew_mkt_beta_1h_panel(bundle.ret1, bundle.alive, window=ec0.beta_window)
    v_eff_cache: dict[tuple[float, float], np.ndarray] = {}
    m_mkt_cache: dict[int, np.ndarray] = {}

    for label, specs in [
        ('v2.2', MODE_B_V2_FAMILIES),
        ('v2.3', tuple(with_v23_upgrades(f) for f in MODE_B_V2_FAMILIES)),
    ]:
        for fam in specs:
            fam_bundle = aug_bundle if fam.use_derived_physics else bundle
            torch.manual_seed(2026)
            ecfg = fam.build_env_cfg()
            rcfg = fam.build_reward_cfg()
            scfg = fam.build_shac_cfg()
            vk = (float(ecfg.squeeze_v6_mult), float(ecfg.vol_floor_rel))
            if vk not in v_eff_cache:
                v_eff_cache[vk] = compute_1h_eff_vol_panel(
                    bundle.vol_ref, bundle.v6, bundle.alive,
                    squeeze_v6_mult=ecfg.squeeze_v6_mult, vol_floor_rel=ecfg.vol_floor_rel, vol_floor=ecfg.vol_floor,
                )
            mk = max(int(ecfg.rebalance_bars), 6)
            if mk not in m_mkt_cache:
                m_mkt_cache[mk] = compute_causal_1h_market_state_vol_panel(bundle, rebalance_bars=mk)
            env = Fast1HCryptoEnv(
                fam_bundle, env_cfg=ecfg, reward_cfg=rcfg, device='cpu',
                precomputed_v_eff=v_eff_cache[vk], precomputed_p_corr=p_corr,
                precomputed_mkt_beta=m_beta, precomputed_m_mkt=m_mkt_cache[mk],
            )
            actor = build_1h_v2_actor(scfg, fam_bundle.odd_names, fam_bundle.even_names, device='cpu')
            w_init, info = deterministic_rollout_1h_v2_actor(actor, env, ecfg, t_start=t0, t_end=t1, cfg=scfg)
            dw = np.abs(np.diff(w_init, axis=0, prepend=0.0)).sum(axis=1)
            ann_to = float(dw.sum() / years)
            assert ann_to < 20.0, f'{label} {fam.name} init TO={ann_to:.1f}x/yr exceeds 20x/yr budget!'
            assert info['off_reb_brake_bar_frac'] < 0.03, f'{label} {fam.name} off-reb brake frac={info["off_reb_brake_bar_frac"]:.4f} >= 3%!'


def test_v23_crash_guard_bellman_vrex_and_v22_signature_compat() -> None:
    """Verify v2.3 CrashGuard (squeeze-exempt, RiskHHI, Tail4), exact Bellman credit, V-REx, and v2.2 sig compat."""
    # 1. Bit-exact v2.2 signature compatibility (zero v2.3 keys leaked into default to_dict()!)
    v23_keys = {
        'firm_upper_mult', 'w_multicost_stress',
        'to_sq_exempt', 'use_risk_share_hhi', 'w_idio_tail4', 'idio_tail4_tau',
        'use_bellman_step_credit', 'attach_terminal_dd', 'use_antithetic_envs',
        'w_vrex_coin', 'w_vrex_worst', 'vrex_k_groups',
    }
    for fam in MODE_B_V2_FAMILIES:
        assert v23_keys.isdisjoint(fam.to_dict().keys())
        assert 'firm_upper_mult' not in fam.build_env_cfg().to_dict()
        assert v23_keys.isdisjoint(fam.build_reward_cfg().to_dict().keys() - {'w_multicost_stress'})
        assert v23_keys.isdisjoint(fam.build_shac_cfg().to_dict().keys())
        f23 = with_v23_upgrades(fam)
        assert f23.firm_upper_mult == 2.5
        assert f23.to_sq_exempt == 0.75 and f23.use_risk_share_hhi is True and f23.use_antithetic_envs is True
        if fam.hard_mask_price and fam.hard_mask_crowd:
            assert f23.w_vrex_coin == 0.0 and f23.w_vrex_worst == 0.0
        else:
            assert f23.w_vrex_coin > 0.0 and f23.w_vrex_worst > 0.0

    # 1b. FirmBand Proximal Invariants: 0.00e+00 FP32 sign-odd, exact 0.00 frozen churn, ZERO bias at |dw| >= 2.5*tau!
    al_f = torch.ones((2, 16))
    al_f[:, -1] = 0.0
    wp_f = torch.zeros((2, 16))
    wt_f = torch.zeros((2, 16))
    wt_f[:, 0] = 0.060   # > 2.5 * 0.015 = 0.0375 -> exact ZERO bias shrinkage!
    wt_f[:, 1] = -0.060  # balanced pair -> active-set mean == 0
    wt_f[:, 2:15] = 0.005  # strictly inside deadzone -> exact 0.00 turnover!
    tau_f = torch.full((2, 16), 0.015)
    wf_p = differentiable_l1_prox_step_torch(wt_f, wp_f, al_f, tau_f, alpha_eff=1.0, active_set_zc=True, firm_upper_mult=2.5)
    wf_n = differentiable_l1_prox_step_torch(-wt_f, -wp_f, al_f, tau_f, alpha_eff=1.0, active_set_zc=True, firm_upper_mult=2.5)
    assert float((wf_p + wf_n).abs().max().item()) == 0.0  # bit-exact 0.00e+00 FP32 sign-odd!
    assert float(wf_p[:, 2:15].abs().max().item()) == 0.0   # exact 0.00 frozen-coin churn!
    assert float((wf_p[:, 0] - 0.060).abs().max().item()) < 1e-6  # ZERO bias shrinkage on large move!

    # 2. Squeeze-exempt whipsaw (real cost_1x NEVER exempted!), Risk-Share HHI, & Idio Tail4 sign-even + surge
    torch.manual_seed(404)
    B, N = 4, 16
    alive = torch.ones((B, N))
    alive[:, -1] = 0.0
    w_prev = torch.full((B, N), 0.06) * alive
    w_exec = torch.full((B, N), 0.02) * alive  # de-risking on all alive coins
    ret = torch.randn((B, N)) * 0.005 * alive
    fnd = torch.randn((B, N)) * 0.0002 * alive
    vol_ref = torch.full((B, N), 0.008)
    v6_spike = torch.full((B, N), 0.020)  # v_ratio = 2.5 > 1.25
    mb = torch.ones((B, N))
    cov_t = 1e-4 * torch.eye(N).unsqueeze(0).expand(B, N, N).clone()

    rc_base = RewardConfig1HV2(w_dw_quad=0.12)
    rc_v23 = RewardConfig1HV2(w_dw_quad=0.12, to_sq_exempt=0.75, use_risk_share_hhi=True, w_idio_tail4=0.020, idio_tail4_tau=1.40)
    rp, _, cp = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), w_exec, w_prev, ret, fnd, vol_ref, v6_spike, mb, cov_t, alive, rc_v23, return_components=True
    )
    rn, _, cn = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), -w_exec, -w_prev, -ret, -fnd, vol_ref, v6_spike, mb, cov_t, alive, rc_v23, return_components=True
    )
    _, _, cb = reward_step_1h_v2_torch(
        RewardState1H.zeros(B, N, torch.device('cpu')), w_exec, w_prev, ret, fnd, vol_ref, v6_spike, mb, cov_t, alive, rc_base, return_components=True
    )
    assert float((rp - rn).abs().max().item()) < 1e-6
    assert float((cp['coin_net_norm'] - cn['coin_net_norm']).abs().max().item()) < 1e-6
    # Real 1x cost MUST remain identical while artificial dw_quad cost_pen is exempted on vol-spike de-risk!
    assert float((cp['cost_1x'] - cb['cost_1x']).abs().max().item()) == 0.0
    assert bool((cp['cost_pen'] < cb['cost_pen']).all().item()) is True

    # Single-coin 5-sigma blowup triggers strong idio_tail4 surge while diversified equal loss stays 0.0!
    bar_vt = rc_v23.target_vol_ann / (8760.0 ** 0.5)
    ret_crash = torch.zeros((2, N))
    w_crash = torch.zeros((2, N))
    w_crash[0, 0] = 0.15
    ret_crash[0, 0] = -(6.0 * bar_vt) / 0.15  # 6-sigma single-coin blowup!
    w_crash[1, :12] = 0.15 / 12.0
    ret_crash[1, :12] = -(6.0 * bar_vt) / 0.15  # same total portfolio loss spread evenly over 12 coins!
    _, _, ct = reward_step_1h_v2_torch(
        RewardState1H.zeros(2, N, torch.device('cpu')), w_crash, w_crash, ret_crash, torch.zeros((2, N)), vol_ref[:2], vol_ref[:2], mb[:2], cov_t[:2], alive[:2], rc_v23, return_components=True
    )
    assert float(ct['idio_tail4_pen'][0].item()) > 1.0
    assert float(ct['idio_tail4_pen'][1].item()) == 0.0

    # 3. Exact Bellman step-credit allocation (<1e-5 relative error) + attached final_dd_1x grad
    H = 24
    gamma = 0.996
    gr_s = (torch.randn((B, H)) * 0.004).requires_grad_(True)
    c1_s = torch.rand((B, H)) * 0.0002 + 1e-5
    dw_s = torch.rand((B, H)) * 0.05 + 0.01
    tp = compute_attached_trajectory_penalties_1h_v2(gr_s, c1_s, dw_s, rc_v23)
    sc = compute_bellman_step_credit_1h_v2(tp, c1_s, dw_s, gamma)
    disc = torch.pow(torch.full((H,), gamma), torch.arange(H, dtype=torch.float32)).unsqueeze(0)
    recon = (sc * disc).sum(dim=1)
    assert float((recon - tp['total_traj_pen'].detach()).abs().max().item()) < 1e-5
    tp['final_dd_1x'].sum().backward()
    assert gr_s.grad is not None and torch.isfinite(gr_s.grad).all()

    # 4. Cross-Coin V-REx: concentrated single-coin PnL strictly penalized over diversified balanced PnL
    pnl_conc = torch.zeros((2, N), requires_grad=True)
    pnl_data = torch.zeros((2, N))
    pnl_data[0, 0] = 4.0  # 100% concentrated on coin 0
    pnl_data[0, 1:15] = -0.2
    pnl_data[1, :15] = (4.0 - 14 * 0.2) / 15.0  # same total PnL, balanced across all 15 alive coins
    pnl_t = pnl_data.clone().requires_grad_(True)
    g1 = torch.Generator().manual_seed(999)
    vp = compute_cross_coin_vrex_penalty_1h_v2(pnl_t, alive[:2], w_vrex_coin=0.02, w_vrex_worst=0.02, k_groups=4, gen=g1)
    assert float(vp[0].item()) > float(vp[1].item()) + 1e-3
    vp.sum().backward()
    assert pnl_t.grad is not None and torch.isfinite(pnl_t.grad).all()
    assert float(pnl_t.grad[:, -1].abs().max().item()) == 0.0

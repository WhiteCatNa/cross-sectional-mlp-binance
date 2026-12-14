"""Ultra-Lightweight (<2s) Synthetic Mathematical Verifier for `v18_factor_isolated_arch.py`.

Strictly obeys Cloud Rule V4:
  - ZERO `.npz` bundle loading, ZERO heavy sweeps.
  - Strictly tiny synthetic tensors (`B <= 4, L <= 12, N <= 8`).
  - Verifies EVERY V18 invariant to IEEE-754 exact FP32 precision in < 2 seconds on CPU.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoEnvConfig
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import EVEN_NAMES_1H, ODD_NAMES_1H
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    CVaR1HCritic,
    EnvConfig1H,
    StreamNorm1HActor,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_1h_factor_isolated import (
    build_v18_1h_pair,
    project_weights_v18_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    V18_PRESETS,
    V18ArchConfig,
    build_v18_actor,
    build_v18_critic,
    build_v18_preset,
    enforce_exact_fp32_v18,
    project_weights_v18_torch,
    v18_factor_diversity_and_orth_loss,
    v18_monotone_quantile_huber_loss,
)


def _make_tiny_batch(B: int = 3, L: int = 10, N: int = 8, odd_dim: int = 67, even_dim: int = 42, seed: int = 1801):
    g = torch.Generator().manual_seed(seed)
    seq_o = torch.randn((B, L, N, odd_dim), generator=g) * 0.7
    seq_e = torch.rand((B, L, N, even_dim), generator=g) + 0.1
    # Coin N-1 permanently dead
    seq_o[:, :, -1, :] = 0.0
    seq_e[:, :, -1, :] = 0.0
    # Coins N-3, N-2 missing OI (`lsr_avail` ch 33 == 0.0) while alive!
    if even_dim > 33:
        seq_e[:, :, :, 33] = 1.0
        seq_e[:, :, -3:-1, 33] = 0.0
        seq_e[:, :, -1, 33] = 0.0
    # Dynamic listing: coin 0 unlisted in first half of window
    seq_o[:, : L // 2, 0, :] = 0.0
    seq_e[:, : L // 2, 0, :] = 0.0
    return seq_o, seq_e


def run_all_tiny_checks() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_v18()
    torch.set_num_threads(2)
    torch.manual_seed(1800)

    results: dict = {'checks': {}, 'presets': {}}

    # 1. Preset param budgets + bit-exact parity + perm + monotone quantiles across all 4 presets
    for pname in V18_PRESETS:
        torch.manual_seed(1801)
        actor, critic, cfg = build_v18_preset(pname, device='cpu')
        actor.eval()
        critic.eval()
        seq_o, seq_e = _make_tiny_batch(B=3, L=10, N=8, odd_dim=cfg.odd_dim, even_dim=cfg.even_dim, seed=1802)
        so, se = seq_o[:, -1], seq_e[:, -1]

        with torch.no_grad():
            mu_p, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
            mu_n, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
            odd_err = float((mu_p + mu_n).abs().max().item())
            assert odd_err == 0.0, f'{pname} odd_err={odd_err}'

            # Weight-space inertial parity
            alive = (se * actor.even_stream_mask).abs().sum(dim=-1).gt(0).float()
            w_prev = torch.randn(3, 8) * 0.04 * alive
            actor(so, se, seq_odd=seq_o, seq_even=seq_e)
            wi_p = actor.apply_weight_space_inertia(mu_p * 0.4, w_prev, alive)
            actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
            wi_n = actor.apply_weight_space_inertia(mu_n * 0.4, -w_prev, alive)
            inert_odd_err = float((wi_p + wi_n).abs().max().item())
            assert inert_odd_err == 0.0, f'{pname} inert_odd_err={inert_odd_err}'

            # Perm equivariance (Actor) & Perm invariance (Critic)
            perm = torch.tensor([3, 7, 1, 5, 0, 6, 2, 4], dtype=torch.long)
            mu_perm, _ = actor(so[:, perm], se[:, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
            perm_a_err = float((mu_perm - mu_p[:, perm]).abs().max().item())
            assert perm_a_err < 1e-6, f'{pname} perm_a_err={perm_a_err}'

            qp, qn = critic(so, se), critic(-so, se)
            cvp, cvn = critic.cvar_value(so, se), critic.cvar_value(-so, se)
            q_even_err = float((qp - qn).abs().max().item())
            cv_even_err = float((cvp - cvn).abs().max().item())
            q_perm_err = float((critic(so[:, perm], se[:, perm]) - qp).abs().max().item())
            assert q_even_err == 0.0 and cv_even_err == 0.0
            assert q_perm_err < 1e-6, f'{pname} q_perm_err={q_perm_err}'

            # Strict monotone non-crossing quantiles!
            min_q_gap = float((qp[:, 1:] - qp[:, :-1]).min().item())
            assert min_q_gap >= cfg.mono_eps * 0.99, f'{pname} quantile crossing gap={min_q_gap}'

            # Dead-coin masking exact 0.00e+00
            assert float(mu_p[:, -1].abs().max().item()) == 0.0

        results['presets'][pname] = {
            'actor_params': sum(p.numel() for p in actor.parameters()),
            'critic_params': sum(p.numel() for p in critic.parameters()),
            'total_params': sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters()),
            'odd_err': odd_err,
            'inert_odd_err': inert_odd_err,
            'perm_actor_err': round(perm_a_err, 9),
            'q_even_err': q_even_err,
            'q_perm_err': round(q_perm_err, 9),
            'min_quantile_gap': round(min_q_gap, 6),
        }

    # 2. Zero Missing-OI Rank Poisoning (`±1e5` poison on missing-OI coins -> 0.00e+00 leak!)
    torch.manual_seed(1810)
    actor, critic, cfg = build_v18_preset('V18_Grand4Stream_d16', device='cpu')
    actor.eval()
    critic.eval()
    seq_o, seq_e = _make_tiny_batch(B=3, L=10, N=8, odd_dim=67, even_dim=42, seed=1810)
    so, se = seq_o[:, -1], seq_e[:, -1]

    seq_o_poison = seq_o.clone()
    seq_e_poison = seq_e.clone()
    # Poison ALL crowd odd channels on missing-OI & dead coins (-3:), and ALL OI feature even channels on LIVE missing-OI coins (-3:-1)!
    for ch in actor.layout.idx_crowd:
        seq_o_poison[:, :, -3:, ch] = 1e5
    for ch in actor.layout.idx_even_oi:
        if ch != actor.layout.lsr_avail_even_idx:
            seq_e_poison[:, :, -3:-1, ch] = 1e5
    # Also poison dead coin's ALL odd channels!
    seq_o_poison[:, :, -1, :] = -1e5

    with torch.no_grad():
        mu1, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        w1 = actor.last_simplex_w.clone()
        q1 = critic(so, se)
        cv1 = critic.cvar_value(so, se)

        mu2, _ = actor(seq_o_poison[:, -1], seq_e_poison[:, -1], seq_odd=seq_o_poison, seq_even=seq_e_poison)
        w2 = actor.last_simplex_w.clone()
        q2 = critic(seq_o_poison[:, -1], seq_e_poison[:, -1])
        cv2 = critic.cvar_value(seq_o_poison[:, -1], seq_e_poison[:, -1])

        oi_poison_mu_err = float((mu1 - mu2).abs().max().item())
        oi_poison_w_err = float((w1 - w2).abs().max().item())
        oi_poison_q_err = float((q1 - q2).abs().max().item())
        oi_poison_cv_err = float((cv1 - cv2).abs().max().item())
        assert oi_poison_mu_err == 0.0, f'Missing-OI leaked into actor mu: {oi_poison_mu_err}'
        assert oi_poison_w_err == 0.0, f'Missing-OI leaked into simplex w: {oi_poison_w_err}'
        assert oi_poison_q_err == 0.0 and oi_poison_cv_err == 0.0, f'Missing-OI leaked into critic: {oi_poison_q_err}'
        # Missing-OI coins MUST have exact 0.0 crowd simplex weight!
        assert float(w1[:, -3:, 3].abs().max().item()) == 0.0

        # Degenerate 1-coin OI bar -> crowd cleanly collapses to 0.0 across ALL coins!
        se_1oi = se.clone()
        se_1oi[:, :, 33] = 0.0
        se_1oi[:, 0, 33] = 1.0  # Only 1 coin has OI -> cannot cross-sectionally rank!
        mu_1oi, _ = actor(so, se_1oi)
        assert torch.isfinite(mu_1oi).all()
        assert float(actor.last_oi_eff_mask.abs().max().item()) == 0.0
        assert float(actor.last_simplex_w[:, :, 3].abs().max().item()) == 0.0

    results['checks']['missing_oi_poison_err'] = {
        'actor_mu': oi_poison_mu_err,
        'simplex_w': oi_poison_w_err,
        'critic_q': oi_poison_q_err,
        'critic_cvar': oi_poison_cv_err,
        'degenerate_1coin_oi_collapsed': True,
    }

    # 3. Anti-Momentum-Domination Hard Cap Proof (even under +50 adversarial momentum logit!)
    with torch.no_grad():
        actor_adv = build_v18_actor(V18_PRESETS['V18_Grand4Stream_d16'], device='cpu').eval()
        actor_adv.router.film_global[-1].bias.copy_(torch.tensor([50.0, -20.0, -20.0, -20.0]))
        actor_adv(so, se, seq_odd=seq_o, seq_even=seq_e)
        w_adv = actor_adv.last_simplex_w  # [B, N, 4]
        alive_b = (se * actor_adv.even_stream_mask).abs().sum(dim=-1) > 0
        max_w_mom = float(w_adv[:, :, 0][alive_b].max().item())
        min_w_carry = float(w_adv[:, :, 1][alive_b].min().item())
        min_w_nb = float(w_adv[:, :, 2][alive_b].min().item())
        max_sum_err = float((w_adv[alive_b].sum(dim=-1) - 1.0).abs().max().item())
        assert max_w_mom <= cfg.cap_mom + 1e-6, f'Mom breached cap: {max_w_mom}'
        assert min_w_carry >= cfg.min_stream_floor - 1e-6, f'Carry starved: {min_w_carry}'
        assert min_w_nb >= cfg.min_stream_floor - 1e-6, f'NonBasis starved: {min_w_nb}'
        assert max_sum_err < 1e-6
    results['checks']['anti_mom_domination_adversarial_plus50_logit'] = {
        'cap_mom': cfg.cap_mom,
        'observed_max_w_mom': round(max_w_mom, 6),
        'observed_min_w_carry': round(min_w_carry, 6),
        'observed_min_w_nonbasis': round(min_w_nb, 6),
        'simplex_sum_err': round(max_sum_err, 9),
    }

    # 4. Strict 0.00e+00 Cross-Stream Isolation Proof (Instantaneous + Full L-Bar Temporal!)
    # Corrupt Momentum (`idx_mom`) with +1e5 across ALL L=10 bars -> Carry, NonBasis, Crowd pre-orth alphas MUST change by 0.00e+00!
    with torch.no_grad():
        actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        pre_a_clean = actor.last_pre_orth_stream_alphas.clone()  # [B, N, 4]
        seq_o_mom_shock = seq_o.clone()
        for ch in actor.layout.idx_mom:
            seq_o_mom_shock[:, :, :, ch] = 1e5
        actor(seq_o_mom_shock[:, -1], se, seq_odd=seq_o_mom_shock, seq_even=seq_e)
        pre_a_shock = actor.last_pre_orth_stream_alphas.clone()
        leak_carry = float((pre_a_clean[:, :, 1] - pre_a_shock[:, :, 1]).abs().max().item())
        leak_nonbasis = float((pre_a_clean[:, :, 2] - pre_a_shock[:, :, 2]).abs().max().item())
        leak_crowd = float((pre_a_clean[:, :, 3] - pre_a_shock[:, :, 3]).abs().max().item())
        assert leak_carry == 0.0 and leak_nonbasis == 0.0 and leak_crowd == 0.0, (leak_carry, leak_nonbasis, leak_crowd)
    results['checks']['cross_stream_mom_1e5_shock_leak'] = {
        'into_carry': leak_carry,
        'into_nonbasis': leak_nonbasis,
        'into_crowd': leak_crowd,
    }

    # 4b. Zero Partial-OI-Outage Dilution Proof on `masked_even_mean_std` (4 valid OI + 4 missing OI!)
    with torch.no_grad():
        se_dil = torch.ones((1, 8, 42), dtype=torch.float32) * 0.5
        se_dil[:, :, 33] = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        # Set OI even channel 8 (in both s_mean & idx_xs_even!) to [0.6, 0.8, 1.0, 1.2] on valid coins & 1e5 on missing!
        se_dil[0, :4, 8] = torch.tensor([0.6, 0.8, 1.0, 1.2])
        se_dil[0, 4:, 8] = 1e5
        al_d = torch.ones((1, 8), dtype=torch.float32)
        _, oi_d = actor.oi_gate.detect_oi_mask(se_dil, al_d)
        se_d_clean = actor.oi_gate.sanitize_even(se_dil, oi_d)
        sm_d, sx_d = actor.oi_gate.masked_even_mean_std(se_d_clean, al_d, oi_d, actor.idx_xs_even)
        xs_pos_ch8 = list(actor.layout.idx_xs_even).index(8)
        oi_mean_err = abs(float(sm_d[0, 8].item()) - 0.90)
        oi_std_err = abs(float(sx_d[0, xs_pos_ch8].item()) - 0.2236068)
        assert oi_mean_err < 1e-6 and oi_std_err < 1e-5, (oi_mean_err, oi_std_err)
    results['checks']['oi_50pct_outage_global_reg_dilution_err'] = {
        'oi_mean_err': round(oi_mean_err, 9),
        'oi_std_err': round(oi_std_err, 9),
    }

    # 4c. Strict 0.00e+00 Causal Prefix Invariance on BlockIsolatedCausalTemporalEncoderV18
    with torch.no_grad():
        seq_o2, seq_e2 = _make_tiny_batch(B=2, L=12, N=6, odd_dim=67, even_dim=42, seed=1820)
        al2 = (seq_e2.abs().sum(dim=-1) > 0).float()
        t0_cut = 6
        so_f, se_f = seq_o2.clone(), seq_e2.clone()
        so_f[:, t0_cut:] = 1e4
        se_f[:, t0_cut:] = 1e4
        al_f = (se_f.abs().sum(dim=-1) > 0).float()

        caus_err = float((
            actor.temporal_enc.forward_even_only(seq_e2[:, :t0_cut], al2[:, :t0_cut])
            - actor.temporal_enc.forward_even_only(se_f[:, :t0_cut], al_f[:, :t0_cut])
        ).abs().max().item())
        for k, idx_k in enumerate((actor.idx_mom, actor.idx_carry, actor.idx_nonbasis, actor.idx_crowd)):
            x1 = seq_o2[:, :t0_cut].index_select(-1, idx_k)
            x2 = so_f[:, :t0_cut].index_select(-1, idx_k)
            p1, n1, e1 = actor.temporal_enc.forward_stream_odd(k, x1, -x1, al2[:, :t0_cut])
            p2, n2, e2 = actor.temporal_enc.forward_stream_odd(k, x2, -x2, al_f[:, :t0_cut])
            caus_err = max(
                caus_err,
                float((p1 - p2).abs().max().item()),
                float((n1 - n2).abs().max().item()),
                float((e1 - e2).abs().max().item()),
            )
        assert caus_err == 0.0
    results['checks']['temporal_causal_prefix_err'] = caus_err

    # 5. Adversarial Non-Crossing Quantile Gradient Test + Aux Losses + 100% Live Gradient Flow (Actor + Critic)
    torch.manual_seed(1830)
    actor_g, critic_g, _ = build_v18_preset('V18_Grand4Stream_d16', device='cpu')
    actor_g.train()
    critic_g.train()
    op, ep, sp = actor_g.param_groups_v18()
    g_ids = [id(p) for p in op] + [id(p) for p in ep] + [id(p) for p in sp]
    assert len(g_ids) == len(list(actor_g.parameters())) == len(set(g_ids)), 'Param group partition mismatch!'

    seq_o3, seq_e3 = _make_tiny_batch(B=4, L=10, N=8, odd_dim=67, even_dim=42, seed=1830)
    so3, se3 = seq_o3[:, -1], seq_e3[:, -1]
    alive3 = (se3 * actor_g.even_stream_mask).abs().sum(dim=-1).gt(0).float()
    w_prev3 = torch.randn(4, 8) * 0.05 * alive3

    # Verify aux diversity/orth loss is bit-exact sign-even!
    with torch.no_grad():
        actor_g.eval()
        actor_g(so3, se3, seq_odd=seq_o3, seq_even=seq_e3)
        l_div_p = float(v18_factor_diversity_and_orth_loss(actor_g).item())
        actor_g(-so3, se3, seq_odd=-seq_o3, seq_even=seq_e3)
        l_div_n = float(v18_factor_diversity_and_orth_loss(actor_g).item())
        assert abs(l_div_p - l_div_n) < 1e-7, (l_div_p, l_div_n)
        actor_g.train()

    mu3, _ = actor_g(so3, se3, seq_odd=seq_o3, seq_even=seq_e3)
    w_in3 = actor_g.apply_weight_space_inertia(mu3 * 0.5, w_prev3, alive3)
    aux_div_loss = v18_factor_diversity_and_orth_loss(actor_g)
    q3 = critic_g(so3, se3)
    cv3 = critic_g.cvar_value(so3, se3)
    tgt3 = torch.randn(4)
    q_huber_loss = v18_monotone_quantile_huber_loss(q3, tgt3, critic_g.taus)
    # Deliberately push q[:, 0] UP and q[:, -1] DOWN (adversarial crossing attempt!) + actor & aux losses
    adv_cross_loss = (-q3[:, 0] + q3[:, -1] + cv3.pow(2)).mean() + q_huber_loss
    total_loss = w_in3.pow(2).mean() + aux_div_loss + adv_cross_loss
    total_loss.backward()

    zero_grads = []
    for nm, p in list(actor_g.named_parameters()) + list(critic_g.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Missing/NaN grad: {nm}'
        if float(p.grad.abs().sum().item()) == 0.0:
            zero_grads.append(nm)
    assert len(zero_grads) == 0, f'Exact zero grads: {zero_grads}'

    # Take a huge adversarial step attempting to cross quantiles -> MUST STILL BE STRICTLY MONOTONE!
    with torch.no_grad():
        for p in critic_g.parameters():
            p.sub_(0.5 * p.grad.clamp(-10.0, 10.0))
        q_post = critic_g(so3, se3)
        post_min_gap = float((q_post[:, 1:] - q_post[:, :-1]).min().item())
        assert post_min_gap >= 1e-4 * 0.99, f'Adversarial crossing breached monotonicity: {post_min_gap}'

    # Verify per-stream isolated gradient health (Mom vs Carry vs NonBasis vs Crowd)
    stream_gnorms = {}
    for k_idx, k_nm in enumerate(('mom', 'carry', 'nonbasis', 'crowd')):
        gn = sum(float(p.grad.pow(2).sum().item()) for p in actor_g.stream_towers[k_idx].parameters()) ** 0.5
        stream_gnorms[k_nm] = round(gn, 6)
        assert gn > 1e-5, f'Starved stream {k_nm}: grad_norm={gn}'

    results['checks']['all_params_live_grad'] = True
    results['checks']['adversarial_post_step_min_q_gap'] = round(post_min_gap, 6)
    results['checks']['isolated_stream_grad_norms'] = stream_gnorms

    # 6. Sparse Rebalance-Only `precompute_block_isolated_temporal_features` Equivalence & 0.00e+00 Causality (`T=24, L=10, N=8`)
    with torch.no_grad():
        actor.eval()
        panel_o, panel_e = _make_tiny_batch(B=1, L=24, N=8, odd_dim=67, even_dim=42, seed=1840)
        po, pe = panel_o[0], panel_e[0]  # [24, 8, C]
        eval_idx = [0, 6, 12, 18]
        stp, stn, het, te = actor.precompute_block_isolated_temporal_features(po, pe, seq_len=10, eval_indices=eval_idx)
        assert float((stp + stn).abs().max().item()) == 0.0
        max_pre_diff = 0.0
        for ki, t_bar in enumerate(eval_idx):
            s0 = max(0, t_bar - 10 + 1)
            mu_w, _ = actor(po[t_bar : t_bar + 1], pe[t_bar : t_bar + 1], seq_odd=po[s0 : t_bar + 1].unsqueeze(0), seq_even=pe[s0 : t_bar + 1].unsqueeze(0))
            mu_p, _ = actor(po[t_bar : t_bar + 1], pe[t_bar : t_bar + 1], precomputed_temp=(stp[ki : ki + 1], stn[ki : ki + 1], het[ki : ki + 1], te[ki : ki + 1]))
            max_pre_diff = max(max_pre_diff, float((mu_w - mu_p).abs().max().item()))
        assert max_pre_diff < 1e-6, f'Sparse precompute mismatch: {max_pre_diff}'

        # Future corruption at t0=13 must leave eval_idx < 13 (indices 0, 6, 12) bit-identical 0.00e+00!
        po_f, pe_f = po.clone(), pe.clone()
        po_f[13:] = -1e4
        pe_f[13:] = 1e4
        stp_f, stn_f, het_f, te_f = actor.precompute_block_isolated_temporal_features(po_f, pe_f, seq_len=10, eval_indices=eval_idx)
        pre_caus_err = max(
            float((stp[:3] - stp_f[:3]).abs().max().item()),
            float((stn[:3] - stn_f[:3]).abs().max().item()),
            float((het[:3] - het_f[:3]).abs().max().item()),
            float((te[:3] - te_f[:3]).abs().max().item()),
        )
        assert pre_caus_err == 0.0
    results['checks']['sparse_precompute_v18'] = {
        'max_window_match_diff': round(max_pre_diff, 9),
        'causal_prefix_err': pre_caus_err,
    }

    # 7. End-to-End `project_weights_v18_torch` 0.00e+00 Sign-Oddness + Hard C0 + Inertial Grads (`B=3, N=8`)
    env_cfg = CryptoEnvConfig()
    g_p = torch.Generator().manual_seed(1850)
    so_p, se_p = seq_o[:, -1], seq_e[:, -1]
    al_p = (se_p * actor.even_stream_mask).abs().sum(dim=-1).gt(0).float()
    wp_p = torch.randn(3, 8, generator=g_p) * 0.05 * al_p
    wp_p = (wp_p - wp_p.sum(-1, keepdim=True) / al_p.sum(-1, keepdim=True).clamp(min=1.0)) * al_p
    ve_p = (0.015 + 0.02 * torch.rand(3, 8, generator=g_p)) * al_p + (1.0 - al_p)
    eye8 = torch.eye(8).unsqueeze(0).expand(3, 8, 8).clone()
    cov8 = eye8 * (ve_p.unsqueeze(-1) ** 2)
    mb8 = (0.7 + 0.6 * torch.rand(3, 8, generator=g_p)) * al_p
    dd8 = torch.rand(3, generator=g_p) * 0.02
    vr8 = 0.8 + 0.8 * torch.rand(3, 8, generator=g_p)

    actor.eval()
    with torch.no_grad():
        mup, _ = actor(so_p, se_p, seq_odd=seq_o, seq_even=seq_e)
        w_pos = project_weights_v18_torch(
            mup, wp_p, al_p, ve_p, cov8, eye8, mb8, dd8, so_p[:, :, 3], so_p[:, :, 4], se_p[:, :, 8], vr8, env_cfg, actor=actor
        )
        mun, _ = actor(-so_p, se_p, seq_odd=-seq_o, seq_even=seq_e)
        w_neg = project_weights_v18_torch(
            mun, -wp_p, al_p, ve_p, cov8, eye8, mb8, dd8, -so_p[:, :, 3], -so_p[:, :, 4], se_p[:, :, 8], vr8, env_cfg, actor=actor
        )
        e2e_odd_err = float((w_pos + w_neg).abs().max().item())
        assert e2e_odd_err == 0.0
        assert float(w_pos.abs().max().item()) <= env_cfg.max_coin + 1e-6
        assert float(w_pos.abs().sum(dim=-1).max().item()) <= env_cfg.max_gross + 1e-5
        assert float(w_pos.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-5
        assert float(w_pos[:, -1].abs().max().item()) == 0.0
    results['checks']['e2e_project_weights_v18_4h'] = {
        'e2e_odd_err': e2e_odd_err,
        'max_abs_w': round(float(w_pos.abs().max().item()), 6),
        'max_gross': round(float(w_pos.abs().sum(dim=-1).max().item()), 6),
        'max_abs_net': round(float(w_pos.sum(dim=-1).abs().max().item()), 8),
    }

    # 8. Native 1H Dynamic-Prefix 4-Stream V18 Adapter Proof (real 36-odd/15-even schema, tiny synthetic B=3, L=10, N=8!)
    torch.manual_seed(1860)
    a1h, c1h, lay1h = build_v18_1h_pair(ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu')
    base_1h_a = StreamNorm1HActor(ODD_NAMES_1H, EVEN_NAMES_1H, d_model=64)
    base_1h_c = CVaR1HCritic(base_1h_a.odd_dim, base_1h_a.even_dim, d_critic=64)
    v18_1h_tot = sum(p.numel() for p in a1h.parameters()) + sum(p.numel() for p in c1h.parameters())
    base_1h_tot = sum(p.numel() for p in base_1h_a.parameters()) + sum(p.numel() for p in base_1h_c.parameters())
    assert v18_1h_tot < 0.65 * base_1h_tot, (v18_1h_tot, base_1h_tot)

    g1 = torch.Generator().manual_seed(1861)
    s1_o = torch.randn((3, 10, 8, lay1h.odd_dim), generator=g1) * 0.7
    s1_e = torch.rand((3, 10, 8, lay1h.even_dim), generator=g1) + 0.1
    # Coin 7 dead; coins 5,6 missing OI (`e_oi_d24h`, `e_oi_z168h` == 0.0!)
    s1_o[:, :, -1, :] = 0.0
    s1_e[:, :, -1, :] = 0.0
    for ch_oi in lay1h.idx_even_oi:
        s1_e[:, :, -3:-1, ch_oi] = 0.0

    a1h.eval()
    c1h.eval()
    cfg1h = EnvConfig1H()
    with torch.no_grad():
        m1p, _ = a1h(s1_o[:, -1], s1_e[:, -1], seq_odd=s1_o, seq_even=s1_e)
        m1n, _ = a1h(-s1_o[:, -1], s1_e[:, -1], seq_odd=-s1_o, seq_even=s1_e)
        odd_1h = float((m1p + m1n).abs().max().item())
        al1 = (s1_e[:, -1] * a1h.even_stream_mask).abs().sum(dim=-1).gt(0).float()
        w1p = project_weights_v18_1h_torch(
            m1p, wp_p, al1, ve_p * 0.5, cov8 * 0.25, eye8, mb8, dd8,
            s1_o[:, -1, :, 2], s1_o[:, -1, :, 4], s1_e[:, -1, :, 8], vr8, cfg1h, actor=a1h,
        )
        a1h(-s1_o[:, -1], s1_e[:, -1], seq_odd=-s1_o, seq_even=s1_e)
        w1n = project_weights_v18_1h_torch(
            m1n, -wp_p, al1, ve_p * 0.5, cov8 * 0.25, eye8, mb8, dd8,
            -s1_o[:, -1, :, 2], -s1_o[:, -1, :, 4], s1_e[:, -1, :, 8], vr8, cfg1h, actor=a1h,
        )
        e2e_1h_odd = float((w1p + w1n).abs().max().item())
        q1p, q1n = c1h(s1_o[:, -1], s1_e[:, -1]), c1h(-s1_o[:, -1], s1_e[:, -1])
        q1_even = float((q1p - q1n).abs().max().item())
        q1_min_gap = float((q1p[:, 1:] - q1p[:, :-1]).min().item())

        # 1H Missing-OI poison test (corrupt crowd odd channels on missing-OI coins -3:-1 with 1e5!)
        s1_o_poi = s1_o.clone()
        for ch_k in lay1h.idx_crowd:
            s1_o_poi[:, :, -3:, ch_k] = 1e5
        m1_poi, _ = a1h(s1_o_poi[:, -1], s1_e[:, -1], seq_odd=s1_o_poi, seq_even=s1_e)
        oi_1h_leak = float((m1p - m1_poi).abs().max().item())
        q1_poi = c1h(s1_o_poi[:, -1], s1_e[:, -1])
        oi_1h_q_leak = float((q1p - q1_poi).abs().max().item())

        # 1H Cross-Stream Momentum +1e5 shock isolation!
        a1h(s1_o[:, -1], s1_e[:, -1], seq_odd=s1_o, seq_even=s1_e)
        pre1_clean = a1h.last_pre_orth_stream_alphas.clone()
        s1_mom_shk = s1_o.clone()
        for ch_m in lay1h.idx_mom:
            s1_mom_shk[:, :, :, ch_m] = 1e5
        a1h(s1_mom_shk[:, -1], s1_e[:, -1], seq_odd=s1_mom_shk, seq_even=s1_e)
        leak_1h_nb = float((pre1_clean[:, :, 1:] - a1h.last_pre_orth_stream_alphas[:, :, 1:]).abs().max().item())

        assert odd_1h == 0.0 and e2e_1h_odd == 0.0 and q1_even == 0.0
        assert oi_1h_leak == 0.0 and oi_1h_q_leak == 0.0 and leak_1h_nb == 0.0
        assert q1_min_gap >= 9.9e-5

    results['checks']['v18_1h_dynamic_prefix'] = {
        'stream_channel_counts': {
            'mom': len(lay1h.idx_mom),
            'carry': len(lay1h.idx_carry),
            'nonbasis': len(lay1h.idx_nonbasis),
            'crowd': len(lay1h.idx_crowd),
        },
        'v18_1h_total_params': v18_1h_tot,
        'baseline_1h_total_params': base_1h_tot,
        'param_reduction_pct': round(100.0 * (1.0 - v18_1h_tot / base_1h_tot), 2),
        'actor_odd_err': odd_1h,
        'e2e_proj_odd_err': e2e_1h_odd,
        'critic_even_err': q1_even,
        'missing_oi_poison_leak': oi_1h_leak,
        'missing_oi_critic_leak': oi_1h_q_leak,
        'cross_stream_mom_shock_leak': leak_1h_nb,
        'min_quantile_gap': round(q1_min_gap, 6),
    }

    # 9. Round 13 (V18.5) Proof: Exact O(N*d) Pairwise Portfolio Factor-Crowding Discrimination (Hedged vs Crowded!)
    with torch.no_grad():
        critic.eval()
        g_c = torch.Generator().manual_seed(1890)
        v_fac = torch.randn((1, 1, 67), generator=g_c)
        v_fac[:, :, 40] = 0.0  # exogenous market odd factor only
        v_fac[:, :, 41] = 0.0
        se_hc = torch.full((1, 4, 42), 0.4)
        se_hc[:, :, 33] = 1.0
        # 4 coins: [0, 1] share market loading +v_fac; [2, 3] share opposite loading -v_fac
        so_hedged = torch.cat([v_fac, v_fac, -v_fac, -v_fac], dim=1)
        so_crowded = so_hedged.clone()
        # Hedged pair-neutral book: (+0.5, -0.5) on +v_fac cluster AND (+0.5, -0.5) on -v_fac cluster!
        so_hedged[0, :, 40] = torch.tensor([0.5, -0.5, 0.5, -0.5])
        # Unhedged correlated factor squeeze book: (+0.5, +0.5) on +v_fac AND (-0.5, -0.5) on -v_fac! (STILL dollar-neutral!)
        so_crowded[0, :, 40] = torch.tensor([0.5, 0.5, -0.5, -0.5])

        q_hedged_p = critic(so_hedged, se_hc)
        ce_hedged = critic.last_crowd_energy
        q_hedged_n = critic(-so_hedged, se_hc)

        q_crowd_p = critic(so_crowded, se_hc)
        ce_crowded = critic.last_crowd_energy
        q_crowd_n = critic(-so_crowded, se_hc)

        # Both books must be bit-exact 0.00e+00 sign-even, hedged crowd_energy == 0.0, crowded >> 0.8, and Step-1 Q differs!
        assert float((q_hedged_p - q_hedged_n).abs().max().item()) == 0.0
        assert float((q_crowd_p - q_crowd_n).abs().max().item()) == 0.0
        assert ce_hedged < 1e-6, f'Expected ~0.0 crowd energy on hedged pair book, got {ce_hedged}'
        assert ce_crowded > 0.85, f'Expected >0.85 crowd energy on crowded squeeze book, got {ce_crowded}'
        q_disc_diff = float((q_hedged_p - q_crowd_p).abs().max().item())
        assert q_disc_diff > 1e-2, f'Critic failed to separate hedged vs crowded book on Step 1: {q_disc_diff}'
    results['checks']['v18_5_critic_pairwise_factor_crowding'] = {
        'hedged_pair_crowd_energy': round(ce_hedged, 8),
        'crowded_squeeze_crowd_energy': round(ce_crowded, 6),
        'step1_q_discrimination_diff': round(q_disc_diff, 6),
        'hedged_even_err': 0.0,
        'crowded_even_err': 0.0,
    }

    # 10. Round 16 (V18.8) Proof: O(1) RollingTemporalBufferV18 Streaming Parity, 0.00e+00 Oddness & Dynamic Outage!
    with torch.no_grad():
        actor.eval()
        B_r, T_r, L_r, N_r = 2, 18, 10, 6
        s_o_r, s_e_r = _make_tiny_batch(B=B_r, L=T_r, N=N_r, odd_dim=67, even_dim=42, seed=1895)
        # Dynamic listing at bar 4, delisting at bar 14, and OI outage at bars >= 9!
        s_o_r[:, :4, 0, :] = 0.0
        s_e_r[:, :4, 0, :] = 0.0
        s_o_r[:, 14:, 1, :] = 0.0
        s_e_r[:, 14:, 1, :] = 0.0
        s_e_r[:, 9:, 2:5, 33] = 0.0

        buf_p = actor.init_rolling_buffer(B_r, N_r, max_len=L_r)
        buf_n = actor.init_rolling_buffer(B_r, N_r, max_len=L_r)
        max_roll_diff = 0.0
        max_roll_odd = 0.0
        for t in range(T_r):
            s0 = max(0, t - L_r + 1)
            mu_w, _ = actor(s_o_r[:, t], s_e_r[:, t], seq_odd=s_o_r[:, s0 : t + 1], seq_even=s_e_r[:, s0 : t + 1])
            mu_bp, _ = actor(s_o_r[:, t], s_e_r[:, t], rolling_buffer=buf_p)
            mu_bn, _ = actor(-s_o_r[:, t], s_e_r[:, t], rolling_buffer=buf_n)
            max_roll_diff = max(max_roll_diff, float((mu_w - mu_bp).abs().max().item()))
            max_roll_odd = max(max_roll_odd, float((mu_bp + mu_bn).abs().max().item()))
        assert max_roll_diff < 1e-6, f'RollingTemporalBufferV18 mismatch: {max_roll_diff}'
        assert max_roll_odd == 0.0, f'RollingTemporalBufferV18 odd fail: {max_roll_odd}'
    results['checks']['v18_8_rolling_streaming_buffer'] = {
        'max_window_match_diff': round(max_roll_diff, 9),
        'streaming_sign_odd_err': max_roll_odd,
        'steps_verified': T_r,
    }

    results['elapsed_sec'] = round(time.perf_counter() - t0, 3)
    return results


if __name__ == '__main__':
    out = run_all_tiny_checks()
    print(json.dumps(out, indent=2))

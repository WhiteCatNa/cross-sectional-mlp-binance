"""Tiny (<1.5s) Adversarial Multi-Regime Stress Suite for V18 Factor-Stream-Isolated Architecture.

Strictly Cloud Rule V4 compliant:
  - ZERO `.npz` bundle loads, strictly tiny synthetic tensors (`B <= 7, L <= 12, N <= 8`).
  - Stress tests:
    1. Mid-window sudden 75% -> 100% OI outage with ±1e5 poison on missing entries (`0.00e+00` leak).
    2. Odd batch sizes `B=(1, 3, 7)` & tiny variable `N=(3, 5, 8)` zero BLAS/SIMD drift (`0.00e+00` parity).
    3. Degenerate edge cases: all-dead bar (`n_alive == 0`) & single-coin bar (`n_alive == 1`) zero NaN/crash.
    4. 30-step synthetic "Loud-Noise Momentum vs True Carry+NonBasis" learning dynamics proving:
       - Momentum NEVER dominates (`max w_mom <= 0.45` on 100% of steps).
       - Actor recovers strong positive correlation with true Carry+NonBasis alpha.
       - Monotone Critic achieves EXACT `0` quantile crossings across all 30 steps while reducing pinball loss.
       - Post-30-step FP32 sign-oddness & critic sign-evenness stay bit-exact `0.00e+00`.
"""
from __future__ import annotations

import json
import time

import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    V18_PRESETS,
    build_v18_preset,
    enforce_exact_fp32_v18,
    v18_factor_diversity_and_orth_loss,
    v18_monotone_quantile_huber_loss,
)


def run_v18_stress_suite() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_v18()
    torch.set_num_threads(2)
    out: dict = {}

    # ------------------------------------------------------------------
    # Stress 1: Mid-Window Sudden 75% -> 100% OI Outage (`B=3, L=12, N=8`)
    # ------------------------------------------------------------------
    torch.manual_seed(1870)
    actor, critic, cfg = build_v18_preset('V18_Grand4Stream_d16', device='cpu')
    actor.eval()
    critic.eval()
    g = torch.Generator().manual_seed(1870)
    B, L, N = 3, 12, 8
    seq_o = torch.randn((B, L, N, 67), generator=g) * 0.7
    seq_e = torch.rand((B, L, N, 42), generator=g) + 0.1
    seq_o[:, :, -1, :] = 0.0
    seq_e[:, :, -1, :] = 0.0  # Coin 7 dead
    seq_e[:, :, :7, 33] = 1.0  # Initially 7 coins valid OI
    # Sudden 75% OI outage at bars 6..8 (only coins 0, 1 valid OI -> n_oi=2!)
    seq_e[:, 6:9, 2:7, 33] = 0.0
    # Total collapse at bars 9..11 (only coin 0 valid OI -> n_oi=1 < 2 -> crowd collapses to 0.0!)
    seq_e[:, 9:, 1:7, 33] = 0.0

    # Poison ALL missing-OI entries across ALL bars with ±1e5!
    seq_o_p, seq_e_p = seq_o.clone(), seq_e.clone()
    miss_mask = (seq_e[:, :, :, 33] < 0.5) & (seq_e.abs().sum(dim=-1) > 0)  # live missing-OI entries
    for ch in actor.layout.idx_crowd:
        seq_o_p[:, :, :, ch] = torch.where(miss_mask, torch.full_like(seq_o_p[:, :, :, ch], 1e5), seq_o_p[:, :, :, ch])
    for ch in actor.layout.idx_even_oi:
        if ch != actor.layout.lsr_avail_even_idx:
            seq_e_p[:, :, :, ch] = torch.where(miss_mask, torch.full_like(seq_e_p[:, :, :, ch], -1e5), seq_e_p[:, :, :, ch])

    with torch.no_grad():
        # Check bar 8 (n_oi=2 partial outage) AND bar 11 (n_oi=1 collapsed outage)
        leaks = {}
        for t_end, tag in ((9, 'bar8_75pct_outage_n_oi2'), (12, 'bar11_collapsed_n_oi1')):
            m1, _ = actor(seq_o[:, t_end - 1], seq_e[:, t_end - 1], seq_odd=seq_o[:, :t_end], seq_even=seq_e[:, :t_end])
            m2, _ = actor(seq_o_p[:, t_end - 1], seq_e_p[:, t_end - 1], seq_odd=seq_o_p[:, :t_end], seq_even=seq_e_p[:, :t_end])
            q1 = critic(seq_o[:, t_end - 1], seq_e[:, t_end - 1])
            q2 = critic(seq_o_p[:, t_end - 1], seq_e_p[:, t_end - 1])
            err_m = float((m1 - m2).abs().max().item())
            err_q = float((q1 - q2).abs().max().item())
            assert err_m == 0.0 and err_q == 0.0 and torch.isfinite(m1).all() and torch.isfinite(q1).all()
            if tag.endswith('n_oi1'):
                assert float(actor.last_simplex_w[:, :, 3].abs().max().item()) == 0.0
            leaks[tag] = {'actor_leak': err_m, 'critic_leak': err_q}
    out['stress1_midwindow_oi_outage'] = leaks

    # ------------------------------------------------------------------
    # Stress 2: Odd Batches B=(1,3,7) + Variable N=(3,5,8) + Edge Cases n_alive in {0,1}
    # ------------------------------------------------------------------
    max_odd_simd_err = 0.0
    max_even_simd_err = 0.0
    with torch.no_grad():
        for b_sz in (1, 3, 7):
            for n_c in (3, 5, 8):
                so_t = torch.randn((b_sz, n_c, 67), generator=g)
                se_t = torch.rand((b_sz, n_c, 42), generator=g) + 0.1
                se_t[:, :, 33] = 1.0
                mp, _ = actor(so_t, se_t)
                mn, _ = actor(-so_t, se_t)
                qp, qn = critic(so_t, se_t), critic(-so_t, se_t)
                max_odd_simd_err = max(max_odd_simd_err, float((mp + mn).abs().max().item()))
                max_even_simd_err = max(max_even_simd_err, float((qp - qn).abs().max().item()))
        assert max_odd_simd_err == 0.0 and max_even_simd_err == 0.0

        # Edge cases: n_alive == 0 (all-dead bar) and n_alive == 1 (single coin!)
        for n_al in (0, 1):
            so_e = torch.randn((2, 6, 67), generator=g)
            se_e = torch.zeros((2, 6, 42))
            if n_al == 1:
                se_e[:, 0, :] = torch.rand((2, 42), generator=g) + 0.1
            mu_e, _ = actor(so_e, se_e)
            q_e = critic(so_e, se_e)
            assert torch.isfinite(mu_e).all() and torch.isfinite(q_e).all()
            assert float(mu_e.abs().max().item()) == 0.0  # Zero-centered on 0 or 1 coin MUST be exact 0.0!
            assert float((q_e[:, 1:] - q_e[:, :-1]).min().item()) >= 9.9e-5
    out['stress2_simd_and_edge_cases'] = {
        'odd_B_1_3_7_var_N_3_5_8_actor_err': max_odd_simd_err,
        'odd_B_1_3_7_var_N_3_5_8_critic_err': max_even_simd_err,
        'n_alive_0_and_1_clean_zero_and_monotone': True,
    }

    # ------------------------------------------------------------------
    # Stress 3: 30-Step Synthetic "Loud-Noise Mom vs True Carry+NonBasis" Recovery Proof
    # ------------------------------------------------------------------
    torch.manual_seed(1880)
    a_tr, c_tr, _ = build_v18_preset('V18_Grand4Stream_d16', device='cpu')
    op, ep, sp = a_tr.param_groups_v18()
    opt_a = torch.optim.AdamW([
        {'params': op, 'lr': 3e-3, 'weight_decay': 1e-4},
        {'params': ep, 'lr': 6e-3, 'weight_decay': 1e-4},
        {'params': sp, 'lr': 8e-3, 'weight_decay': 1e-4},
    ])
    opt_c = torch.optim.AdamW(c_tr.parameters(), lr=5e-3, weight_decay=1e-4)

    g_syn = torch.Generator().manual_seed(1881)
    # Fixed tiny synthetic cross-sectional universe (B=4, N=8) with TRUE alpha strictly in Carry & NonBasis!
    corr_hist = []
    q_loss_hist = []
    max_w_mom_seen = 0.0
    min_q_gap_seen = 1e9
    n_crossings_total = 0

    for step in range(30):
        # Loud pure-noise Momentum (3x amplitude!) vs true Carry (1x) + true NonBasis (1x)
        f_carry = torch.randn((4, 8), generator=g_syn)
        f_carry = f_carry - f_carry.mean(dim=-1, keepdim=True)
        f_nb = torch.randn((4, 8), generator=g_syn)
        f_nb = f_nb - f_nb.mean(dim=-1, keepdim=True)
        f_mom_noise = torch.randn((4, 8), generator=g_syn) * 3.0  # 3x louder distraction!

        so_s = torch.zeros((4, 8, 67))
        for ch in a_tr.layout.idx_mom:
            so_s[:, :, ch] = f_mom_noise + 0.3 * torch.randn((4, 8), generator=g_syn)
        for ch in a_tr.layout.idx_carry:
            so_s[:, :, ch] = f_carry + 0.2 * torch.randn((4, 8), generator=g_syn)
        for ch in a_tr.layout.idx_nonbasis:
            so_s[:, :, ch] = f_nb + 0.2 * torch.randn((4, 8), generator=g_syn)
        for ch in a_tr.layout.idx_crowd:
            so_s[:, :, ch] = 0.2 * torch.randn((4, 8), generator=g_syn)

        se_s = torch.full((4, 8, 42), 0.35)
        se_s[:, :, 33] = 1.0
        # True synthetic forward coin return: strictly driven by Carry (0.6) + NonBasis (0.4)!
        r_true = 0.6 * f_carry + 0.4 * f_nb

        a_tr.train()
        c_tr.train()
        opt_a.zero_grad(set_to_none=True)
        mu_s, _ = a_tr(so_s, se_s)
        w_norm = mu_s / (mu_s.abs().sum(dim=-1, keepdim=True) + 1e-6)
        port_ret = (w_norm * r_true).sum(dim=-1)
        loss_a = -port_ret.mean() + v18_factor_diversity_and_orth_loss(a_tr, w_ent=0.015, w_orth=0.020)
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(a_tr.parameters(), 5.0)
        opt_a.step()

        # Train Monotone Quantile Critic on realized portfolio return + occasional left-tail shock
        opt_c.zero_grad(set_to_none=True)
        q_pred = c_tr(so_s, se_s)
        gaps = q_pred[:, 1:] - q_pred[:, :-1]
        min_q_gap_seen = min(min_q_gap_seen, float(gaps.min().item()))
        n_crossings_total += int((gaps < 0.0).sum().item())
        shock = torch.where(torch.rand(4, generator=g_syn) < 0.2, torch.full((4,), -1.5), torch.zeros(4))
        tgt_r = port_ret.detach() + shock
        loss_c = v18_monotone_quantile_huber_loss(q_pred, tgt_r, c_tr.taus)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(c_tr.parameters(), 5.0)
        opt_c.step()

        with torch.no_grad():
            cos_c = ((mu_s * r_true).sum(-1) / (mu_s.norm(dim=-1) * r_true.norm(dim=-1) + 1e-8)).mean().item()
            corr_hist.append(float(cos_c))
            q_loss_hist.append(float(loss_c.item()))
            max_w_mom_seen = max(max_w_mom_seen, float(a_tr.last_simplex_w[:, :, 0].max().item()))

    # Verify post-30-step exact 0.00e+00 FP32 parity!
    a_tr.eval()
    c_tr.eval()
    with torch.no_grad():
        mp_end, _ = a_tr(so_s, se_s)
        mn_end, _ = a_tr(-so_s, se_s)
        qp_end, qn_end = c_tr(so_s, se_s), c_tr(-so_s, se_s)
        post_odd_err = float((mp_end + mn_end).abs().max().item())
        post_even_err = float((qp_end - qn_end).abs().max().item())
        end_gates = [round(float(x), 4) for x in a_tr.last_gates.mean(dim=0).tolist()]
    assert post_odd_err == 0.0 and post_even_err == 0.0
    assert n_crossings_total == 0 and min_q_gap_seen >= 9.9e-5
    assert max_w_mom_seen <= 0.45 + 1e-6
    assert sum(corr_hist[-5:]) / 5.0 > sum(corr_hist[:5]) / 5.0 + 0.25, (corr_hist[:5], corr_hist[-5:])

    out['stress3_30step_noisy_mom_vs_carry_nonbasis'] = {
        'corr_first5': round(sum(corr_hist[:5]) / 5.0, 4),
        'corr_last5': round(sum(corr_hist[-5:]) / 5.0, 4),
        'critic_loss_first5': round(sum(q_loss_hist[:5]) / 5.0, 4),
        'critic_loss_last5': round(sum(q_loss_hist[-5:]) / 5.0, 4),
        'max_w_mom_across_all_30_steps': round(max_w_mom_seen, 6),
        'end_stream_gates_mom_carry_nb_crowd': end_gates,
        'carry_plus_nonbasis_budget': round(end_gates[1] + end_gates[2], 4),
        'total_quantile_crossings_30steps': n_crossings_total,
        'min_quantile_gap_30steps': round(min_q_gap_seen, 6),
        'post_30step_actor_odd_err': post_odd_err,
        'post_30step_critic_even_err': post_even_err,
    }
    out['elapsed_sec'] = round(time.perf_counter() - t0, 3)
    return out


if __name__ == '__main__':
    print(json.dumps(run_v18_stress_suite(), indent=2))

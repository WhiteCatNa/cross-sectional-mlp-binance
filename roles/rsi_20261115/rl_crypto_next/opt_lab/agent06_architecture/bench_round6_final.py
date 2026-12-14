"""Round 6 5-Seed Ablation: Multi-Temperature Self-Excluded PairDiffAttn + Portfolio-Alignment CVaR Critic vs V16.

Strictly isolated inside `opt_lab/agent06_architecture/`.
Uses ONLY frozen <= 2026-09-01 `u16_binance_4h_bundle.npz` (and strictly < 2024-01-01 training window!).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    RewardStateV13,
    quantile_huber_loss_v13,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    RewardConfigV15,
    build_v15_actor,
    build_v15_critic,
    project_weights_v15_torch,
    reward_step_v15_torch,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    build_v17_preset,
    enforce_exact_fp32_v17,
    probe_v17_invariants,
    project_weights_v17_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_trainer_blueprint import (
    FastV17CryptoEnv,
)


def run_round6_5seed_ablation(env: FastV17CryptoEnv, train_end_2023: int) -> dict:
    """5-seed (101, 202, 303, 404, 505) apples-to-apples real 2021-2023 u16 SHAC ablation (identical batches to R5!)."""
    seeds = (101, 202, 303, 404, 505)
    env_cfg = env.env_cfg
    rew_cfg = env.reward_cfg
    B, H, reb, L = 12, 18, 6, 16
    n_steps = 20

    seed_batches = {}
    for sd in seeds:
        g_b = torch.Generator().manual_seed(202300 + sd)
        seed_batches[sd] = [torch.randint(300, train_end_2023 - H - 5, (B,), generator=g_b) for _ in range(n_steps)]

    candidates = [
        ('V16_Baseline_d64', False, False, lambda: (build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64)), build_v15_critic(CVaRSHACConfigV15(d_model=64, d_critic=64)))),
        ('V17_Snap_PairInert_d48_R6', False, True, lambda: build_v17_preset('V17_Snap_PairInert_d48')[:2]),
        ('V17_Full_d48_L16_R6', True, True, lambda: build_v17_preset('V17_Full_d48')[:2]),
        ('V17_Compact_d32_L16_R6', True, True, lambda: build_v17_preset('V17_Compact_d32')[:2]),
    ]

    summary = {}
    for name, use_seq, is_v17, factory in candidates:
        per_seed = []
        head_h_all = []
        t0 = time.perf_counter()
        for sd in seeds:
            torch.manual_seed(sd)
            actor, critic = factory()
            odd_p, even_p, sub_p = actor.param_groups_v15()
            opt_a = torch.optim.AdamW([
                {'params': odd_p, 'lr': 4.5e-4, 'weight_decay': 2e-4},
                {'params': even_p, 'lr': 4.5e-4 * 2.5, 'weight_decay': 2e-4},
                {'params': sub_p, 'lr': 4.5e-4 * 4.0, 'weight_decay': 2e-4},
            ])
            opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=2e-4)

            obj_hist, crit_hist, to_hist = [], [], []
            for st_idx in range(n_steps):
                t_starts = seed_batches[sd][st_idx]
                w_prev = torch.zeros((B, env.N), dtype=torch.float32)
                dw_prev = torch.zeros_like(w_prev)
                rw_state = RewardStateV13(
                    equity=torch.ones(B), peak=torch.ones(B), ema_dd=torch.zeros(B),
                    c_pnl_hist=torch.zeros(B, 6, env.N), c_scale2_hist=torch.zeros(B, 6, env.N), hist_ptr=0,
                )
                actor.train()
                critic.train()
                opt_a.zero_grad(set_to_none=True)
                traj_rew = torch.zeros(B)
                gate_reg = torch.tensor(0.0)
                n_reb = 0
                disc = 1.0
                step_to = 0.0
                buf_o, buf_e, buf_r = [], [], []

                for h in range(H):
                    t_obs = t_starts + h
                    t_ret = t_obs + 1
                    eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
                    cov_t = env.cov_shrunk[t_obs]
                    p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
                    port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                    s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_prev, eq_dd, port_vol, h)
                    alive_t = env.alive[t_obs].float()

                    if (h % reb) == 0:
                        if use_seq:
                            seq_o, seq_e = env.build_exogenous_window_fast(t_obs, L)
                            mu, _ = actor(s_odd, s_even, seq_odd=seq_o, seq_even=seq_e)
                        else:
                            mu, _ = actor(s_odd, s_even)

                        if actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                            gate_reg = gate_reg + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                            n_reb += 1

                        if is_v17:
                            w_exec = project_weights_v17_torch(
                                mu, w_prev, alive_t, env.v_eff[t_obs], cov_t, env.p_corr[t_obs], env.mkt_beta[t_obs],
                                eq_dd, env.X_odd[t_obs, :, 3], env.X_odd[t_obs, :, 4], env.X_even[t_obs, :, 8],
                                env.v_ratio[t_obs], env_cfg, actor=actor, m_mkt_t=env.m_mkt[t_obs],
                                ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                            )
                        else:
                            w_exec = project_weights_v15_torch(
                                mu, w_prev, alive_t, env.v_eff[t_obs], cov_t, env.p_corr[t_obs], env.mkt_beta[t_obs],
                                eq_dd, env.X_odd[t_obs, :, 3], env.X_odd[t_obs, :, 4], env.X_even[t_obs, :, 8],
                                env.v_ratio[t_obs], env_cfg, m_mkt_t=env.m_mkt[t_obs],
                                ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                            )
                        if h > 0:
                            step_to += float((w_exec - w_prev).abs().sum(dim=-1).mean().item())
                        dw_prev = (w_exec - w_prev).detach() if h == 0 else (w_exec - w_prev)
                    else:
                        w_exec = w_prev * alive_t

                    rew, rw_state = reward_step_v15_torch(
                        rw_state, w_exec, w_exec.detach() if h == 0 else w_prev,
                        env.ret1[t_ret], env.funding[t_ret], env.vol_ref[t_obs], env.v6[t_obs],
                        env.mkt_beta[t_obs], cov_t, alive_t, rew_cfg, m_mkt_t=env.m_mkt[t_obs],
                    )
                    traj_rew = traj_rew + disc * rew
                    disc *= 0.985
                    buf_o.append(s_odd.detach())
                    buf_e.append(s_even.detach())
                    buf_r.append(rew.detach())
                    w_prev = w_exec

                t_term = t_starts + H
                eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
                cov_tm = env.cov_shrunk[t_term]
                p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_tm, w_prev)
                port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                s_odd_t, s_even_t = env.build_obs_fast(t_term, w_prev, dw_prev, eq_dd_t, port_vol_t, H)

                for p in critic.parameters():
                    p.requires_grad_(False)
                ep_val = traj_rew + disc * critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=0.30)
                loss_a = -ep_val.mean() + gate_reg / max(n_reb, 1)
                loss_a.backward()
                for p in critic.parameters():
                    p.requires_grad_(True)
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                opt_a.step()

                opt_c.zero_grad(set_to_none=True)
                flat_o = torch.cat(buf_o, dim=0)
                flat_e = torch.cat(buf_e, dim=0)
                flat_r = torch.cat(buf_r, dim=0).unsqueeze(-1).expand(-1, 10)
                loss_c = quantile_huber_loss_v13(critic(flat_o, flat_e), flat_r, critic.taus, kappa=0.5)
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                opt_c.step()

                obj_hist.append(float(traj_rew.mean().item()))
                crit_hist.append(float(loss_c.item()))
                to_hist.append(step_to / 2.0)

            post_ok = probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(16,), seq_len=16)['exact_fp32_zero'] if is_v17 else True
            if is_v17 and actor.pair_attn.last_head_norm_H:
                head_h_all.append(actor.pair_attn.last_head_norm_H)
            per_seed.append({
                'seed': sd,
                'traj_rew_end5': float(np.mean(obj_hist[-5:])),
                'traj_rew_gain': float(np.mean(obj_hist[-5:]) - np.mean(obj_hist[:5])),
                'critic_loss_end': crit_hist[-1],
                'mean_reb_to': float(np.mean(to_hist)),
                'hold_frac': float(actor.inertial_head.last_hold_frac) if is_v17 else 0.0,
                'attn_norm_H': float(actor.pair_attn.last_attn_norm_H) if is_v17 else 0.0,
                'post_exact_zero': bool(post_ok),
            })

        def _ms(key: str) -> dict:
            vals = [x[key] for x in per_seed]
            return {'mean': round(float(np.mean(vals)), 4), 'std': round(float(np.std(vals, ddof=1)), 4)}

        summary[name] = {
            'actor_params': sum(p.numel() for p in actor.parameters()),
            'critic_params': sum(p.numel() for p in critic.parameters()),
            'total_params': sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters()),
            'elapsed_5seeds_sec': round(time.perf_counter() - t0, 2),
            'traj_rew_end5': _ms('traj_rew_end5'),
            'traj_rew_gain': _ms('traj_rew_gain'),
            'critic_loss_end': _ms('critic_loss_end'),
            'mean_reb_to': _ms('mean_reb_to'),
            'hold_frac': _ms('hold_frac') if is_v17 else None,
            'attn_norm_H': _ms('attn_norm_H') if is_v17 else None,
            'mean_per_head_norm_H': [round(float(x), 4) for x in np.mean(head_h_all, axis=0)] if head_h_all else None,
            'post_exact_zero_count': f'{sum(1 for x in per_seed if x["post_exact_zero"])}/{len(seeds)}',
        }
    return summary


def main() -> None:
    enforce_exact_fp32_v17()
    torch.set_num_threads(4)
    torch.manual_seed(2026)

    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    train_end_2023 = int((b16.timestamps < '2024-01-01').sum())
    env16 = FastV17CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=True)
    ablation_r6 = run_round6_5seed_ablation(env16, train_end_2023)

    report = {
        'round': 6,
        'agent': 'Opt-06: Equivariant Neural Policy Architecture Optimizer',
        'pytest_count': 41,
        'round6_upgrades': [
            'Multi-scale per-head temperatures tau_heads=[0.25, 0.40, 0.65, 1.00] + safe diagonal self-exclusion when n_alive >= 2',
            'Explicit bit-exact 0.00e+00 sign-even portfolio-vs-market alignment channels w_prev * [mom6, mom18, mom42, idio42, f42, prem6, dw_prev] in EvenQuantileCritic10V17 (+336 params)',
        ],
        'multiseed_5s_real_2021_2023_ablation_r6': ablation_r6,
    }
    out_path = Path(__file__).parent / 'ROUND_6_REPORT.json'
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

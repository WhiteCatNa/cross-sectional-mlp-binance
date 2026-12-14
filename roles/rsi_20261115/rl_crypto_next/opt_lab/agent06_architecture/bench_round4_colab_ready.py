"""Round 4 Final Benchmark: Full-Precomputed Rollout Speed + Low-Turnover 2021-2023 SHAC + 4-Family Colab Summary.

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
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    build_v15_actor,
    build_v15_critic,
    project_weights_v15_torch,
    reward_step_v15_torch,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    build_v17_actor,
    build_v17_critic,
    build_v17_preset,
    enforce_exact_fp32_v17,
    probe_v17_invariants,
    project_weights_v17_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_trainer_blueprint import (
    V17_COLAB_FAMILIES,
    FastV17CryptoEnv,
)


def benchmark_5844_bar_rollout_v4() -> dict:
    """Compare CPU wall-clock for 974 rebalance decisions (= full 5,844-bar 4h OOS rollout at reb=6)."""
    n_rebs = 974
    L = 16
    N = 16
    T_panel = n_rebs * 6 + L  # Full 5,860-bar panel!
    so_panel = torch.randn(T_panel, N, V15_STATE_ODD_DIM)
    se_panel = torch.rand(T_panel, N, V15_STATE_EVEN_DIM) + 0.1
    se_panel[:, :, 33] = 1.0
    reb_idx = [L + k * 6 for k in range(n_rebs)]

    v16_a = build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64)).eval()
    v17_d48, _, _ = build_v17_preset('V17_Full_d48')
    v17_d48.eval()
    v17_d32, _, _ = build_v17_preset('V17_Compact_d32')
    v17_d32.eval()

    with torch.no_grad():
        # 1. V16 Baseline
        t0 = time.perf_counter()
        for t in reb_idx:
            v16_a(so_panel[t : t + 1], se_panel[t : t + 1])
        v16_ms = (time.perf_counter() - t0) * 1000.0

        # 2. V17_Full_d48 Windowed
        t0 = time.perf_counter()
        for t in reb_idx:
            wo = so_panel[t - L + 1 : t + 1].unsqueeze(0)
            we = se_panel[t - L + 1 : t + 1].unsqueeze(0)
            v17_d48(so_panel[t : t + 1], se_panel[t : t + 1], seq_odd=wo, seq_even=we)
        v17_win_ms = (time.perf_counter() - t0) * 1000.0

        # 3. V17_Full_d48 One-Shot Full Precomputed Temporal Panel (includes precompute time!)
        t0 = time.perf_counter()
        hp, hn, he = v17_d48.precompute_full_temporal_features(so_panel, se_panel, seq_len=L, chunk_size=512)
        t_pre_48 = (time.perf_counter() - t0) * 1000.0
        for t in reb_idx:
            v17_d48(so_panel[t : t + 1], se_panel[t : t + 1], precomputed_temp=(hp[t : t + 1], hn[t : t + 1], he[t : t + 1]))
        v17_full_pre_d48_ms = (time.perf_counter() - t0) * 1000.0

        # 4. V17_Compact_d32 One-Shot Full Precomputed Temporal Panel (includes precompute time!)
        t0 = time.perf_counter()
        hp32, hn32, he32 = v17_d32.precompute_full_temporal_features(so_panel, se_panel, seq_len=L, chunk_size=512)
        t_pre_32 = (time.perf_counter() - t0) * 1000.0
        for t in reb_idx:
            v17_d32(so_panel[t : t + 1], se_panel[t : t + 1], precomputed_temp=(hp32[t : t + 1], hn32[t : t + 1], he32[t : t + 1]))
        v17_full_pre_d32_ms = (time.perf_counter() - t0) * 1000.0

    return {
        'rebalance_steps': n_rebs,
        'full_panel_bars': T_panel,
        'v16_d64_ms': round(v16_ms, 1),
        'v17_d48_windowed_ms': round(v17_win_ms, 1),
        'v17_d48_precompute_only_ms': round(t_pre_48, 1),
        'v17_d48_full_precomp_rollout_ms': round(v17_full_pre_d48_ms, 1),
        'v17_d32_precompute_only_ms': round(t_pre_32, 1),
        'v17_d32_full_precomp_rollout_ms': round(v17_full_pre_d32_ms, 1),
        'd48_precomp_vs_window_speedup_x': round(v17_win_ms / max(v17_full_pre_d48_ms, 1e-6), 2),
        'd48_precomp_vs_v16_speedup_x': round(v16_ms / max(v17_full_pre_d48_ms, 1e-6), 2),
        'd32_precomp_vs_v16_speedup_x': round(v16_ms / max(v17_full_pre_d32_ms, 1e-6), 2),
    }


def probe_real_2021_2023_low_to_shac(env: FastV17CryptoEnv, train_end_2023: int) -> dict:
    """25-step real 2021-2023 u16 SHAC probe verifying Round 4 turnover discipline (g_max=0.55) vs V16."""
    env_cfg = env.env_cfg
    rew_cfg = env.reward_cfg
    B, H, reb, L = 16, 18, 6, 16
    n_steps = 25

    g_batch = torch.Generator().manual_seed(202303)
    step_starts = [torch.randint(300, train_end_2023 - H - 5, (B,), generator=g_batch) for _ in range(n_steps)]

    candidates = [
        ('V16_Baseline_d64', False, False, lambda: (build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64)), build_v15_critic(CVaRSHACConfigV15(d_model=64, d_critic=64)))),
        ('V17_Snap_PairInert_d48_R4', False, True, lambda: build_v17_preset('V17_Snap_PairInert_d48')[:2]),
        ('V17_Full_d48_L16_R4', True, True, lambda: build_v17_preset('V17_Full_d48')[:2]),
        ('V17_Compact_d32_L16_R4', True, True, lambda: build_v17_preset('V17_Compact_d32')[:2]),
    ]

    results = {}
    for name, use_seq, is_v17, factory in candidates:
        torch.manual_seed(108)
        actor, critic = factory()
        odd_p, even_p, sub_p = actor.param_groups_v15()
        opt_a = torch.optim.AdamW([
            {'params': odd_p, 'lr': 4.5e-4, 'weight_decay': 2e-4},
            {'params': even_p, 'lr': 4.5e-4 * 2.5, 'weight_decay': 2e-4},
            {'params': sub_p, 'lr': 4.5e-4 * 4.0, 'weight_decay': 2e-4},
        ])
        opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=2e-4)

        obj_hist, crit_hist, to_hist, cg_hist = [], [], [], []
        last_inert_grad = 0.0
        t0 = time.perf_counter()

        for st_idx in range(n_steps):
            t_starts = step_starts[st_idx]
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

                    if h == 0:
                        with torch.no_grad():
                            rms_ac = torch.sqrt((mu * mu).sum(dim=-1) / alive_t.sum(dim=-1).clamp(min=1.0) + 1e-12)
                            cg = 0.45 + 0.55 * torch.tanh(rms_ac / (float(env_cfg.conviction_knee) * 1.25))
                            cg_hist.append(float(cg.mean().item()))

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

            if is_v17 and getattr(actor, 'inertial_head', None) is not None:
                last_inert_grad = math.sqrt(sum(
                    float(p.grad.detach().pow(2).sum().item())
                    for p in actor.inertial_head.parameters() if p.grad is not None
                ))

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

        elapsed_s = time.perf_counter() - t0
        post_inv = probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(16,), seq_len=16)['exact_fp32_zero'] if is_v17 else True
        results[name] = {
            'total_params': sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters()),
            'elapsed_sec_25steps': round(elapsed_s, 3),
            'mean_conv_gate': round(float(np.mean(cg_hist)), 4),
            'traj_rew_start5_mean': round(float(np.mean(obj_hist[:5])), 4),
            'traj_rew_end5_mean': round(float(np.mean(obj_hist[-5:])), 4),
            'traj_rew_gain': round(float(np.mean(obj_hist[-5:]) - np.mean(obj_hist[:5])), 4),
            'critic_loss_end': round(crit_hist[-1], 4),
            'mean_rebalance_turnover': round(float(np.mean(to_hist)), 4),
            'last_inertial_grad_l2': round(last_inert_grad, 5) if is_v17 else None,
            'last_inertial_hold_frac': round(float(actor.inertial_head.last_hold_frac), 4) if is_v17 else None,
            'post_update_exact_fp32_zero': bool(post_inv),
        }
    return results


def summarize_colab_families() -> list[dict]:
    rows = []
    for spec in V17_COLAB_FAMILIES:
        scfg = spec.build_shac_cfg()
        acfg = scfg.to_arch_cfg()
        a = build_v17_actor(acfg)
        c = build_v17_critic(acfg)
        na = sum(p.numel() for p in a.parameters())
        nc = sum(p.numel() for p in c.parameters())
        rows.append({
            'name': spec.name,
            'tag': spec.primary_tag,
            'universe': 'u60->u16' if spec.use_60_transfer else 'u16-native',
            'cadence_h': spec.rebalance_bars * 4,
            'seq_len': spec.seq_len,
            'g_max': spec.inertia_g_max,
            'actor_params': na,
            'critic_params': nc,
            'total_params': na + nc,
            'reduction_vs_v16_pct': round((1.0 - (na + nc) / 64992.0) * 100.0, 2),
        })
    return rows


def main() -> None:
    enforce_exact_fp32_v17()
    torch.manual_seed(2026)

    rollout_v4 = benchmark_5844_bar_rollout_v4()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    train_end_2023 = int((b16.timestamps < '2024-01-01').sum())
    env16 = FastV17CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=True)
    dynamics_v4 = probe_real_2021_2023_low_to_shac(env16, train_end_2023)
    colab_fams = summarize_colab_families()

    report = {
        'round': 4,
        'agent': 'Opt-06: Equivariant Neural Policy Architecture Optimizer',
        'pytest_count': 37,
        'colab_4family_launch_specs': colab_fams,
        'rollout_5844_bars_benchmark_v4': rollout_v4,
        'real_2021_2023_u16_25step_shac_dynamics_v4': dynamics_v4,
    }
    out_path = Path(__file__).parent / 'ROUND_4_REPORT.json'
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

"""Round 2 Comprehensive Profiler: Vectorized V17 Speedup, O(1) Streaming Rollout, L4/T4 Roofline & 2021-2023 Dynamics.

Strictly isolated inside `opt_lab/agent06_architecture/`.
Uses ONLY frozen <= 2026-09-01 `u16_binance_4h_bundle.npz` (and strictly < 2024-01-01 training window for dynamics probe).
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
    FastV15CryptoEnv,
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
    V17_PRESETS,
    build_v17_preset,
    enforce_exact_fp32_v17,
    probe_v17_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_1h_adapter import (
    V17Config1H,
    build_v17_1h_pair,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    CVaR1HCritic,
    StreamNorm1HActor,
)


def _time_fn(fn, mod: torch.nn.Module, *, do_bwd: bool, iters: int = 25) -> float:
    for _ in range(5):
        if do_bwd:
            mod.zero_grad(set_to_none=True)
            out = fn()
            out.pow(2).mean().backward()
        else:
            with torch.no_grad():
                fn()
    t0 = time.perf_counter()
    if do_bwd:
        for _ in range(iters):
            mod.zero_grad(set_to_none=True)
            out = fn()
            out.pow(2).mean().backward()
    else:
        with torch.no_grad():
            for _ in range(iters):
                fn()
    return round((time.perf_counter() - t0) * 1000.0 / iters, 3)


def benchmark_speed_matrix() -> list[dict]:
    """Compare V16 vs V17-Snap vs V17-Full(d48) vs V17-Compact(d32) across N=(8,16,60) and L=(12,16,24)."""
    v16_a = build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64))
    v16_c = build_v15_critic(CVaRSHACConfigV15(d_model=64, d_critic=64))
    v17_full_a, v17_full_c, _ = build_v17_preset('V17_Full_d48')
    v17_cmp_a, v17_cmp_c, _ = build_v17_preset('V17_Compact_d32')
    v17_snap_a, _, _ = build_v17_preset('V17_Snap_PairInert_d48')

    rows = []
    B = 16
    for n_c in (8, 16, 60):
        so = torch.randn(B, n_c, V15_STATE_ODD_DIM)
        se = torch.rand(B, n_c, V15_STATE_EVEN_DIM) + 0.1
        se[:, :, 33] = 1.0

        v16_fwd = _time_fn(lambda: v16_a(so, se)[0], v16_a, do_bwd=False)
        v16_fb = _time_fn(lambda: v16_a(so, se)[0], v16_a, do_bwd=True)
        v16_cfb = _time_fn(lambda: v16_c(so, se), v16_c, do_bwd=True)

        snap_fwd = _time_fn(lambda: v17_snap_a(so, se)[0], v17_snap_a, do_bwd=False)
        snap_fb = _time_fn(lambda: v17_snap_a(so, se)[0], v17_snap_a, do_bwd=True)
        c48_fb = _time_fn(lambda: v17_full_c(so, se), v17_full_c, do_bwd=True)
        c32_fb = _time_fn(lambda: v17_cmp_c(so, se), v17_cmp_c, do_bwd=True)

        l_timings = {}
        for L in (12, 16, 24):
            seq_o = torch.randn(B, L, n_c, V15_STATE_ODD_DIM)
            seq_e = torch.rand(B, L, n_c, V15_STATE_EVEN_DIM) + 0.1
            seq_e[:, :, :, 33] = 1.0
            f48_fwd = _time_fn(lambda: v17_full_a(so, se, seq_odd=seq_o, seq_even=seq_e)[0], v17_full_a, do_bwd=False)
            f48_fb = _time_fn(lambda: v17_full_a(so, se, seq_odd=seq_o, seq_even=seq_e)[0], v17_full_a, do_bwd=True)
            f32_fwd = _time_fn(lambda: v17_cmp_a(so, se, seq_odd=seq_o, seq_even=seq_e)[0], v17_cmp_a, do_bwd=False)
            f32_fb = _time_fn(lambda: v17_cmp_a(so, se, seq_odd=seq_o, seq_even=seq_e)[0], v17_cmp_a, do_bwd=True)
            l_timings[f'L{L}'] = {
                'v17_full_d48_fwd_ms': f48_fwd,
                'v17_full_d48_fwdbwd_ms': f48_fb,
                'v17_compact_d32_fwd_ms': f32_fwd,
                'v17_compact_d32_fwdbwd_ms': f32_fb,
            }

        rows.append({
            'B': B,
            'N': n_c,
            'v16_actor_fwd_ms': v16_fwd,
            'v16_actor_fwdbwd_ms': v16_fb,
            'v16_critic_fwdbwd_ms': v16_cfb,
            'v17_snap_d48_fwd_ms': snap_fwd,
            'v17_snap_d48_fwdbwd_ms': snap_fb,
            'v17_critic_d48_fwdbwd_ms': c48_fb,
            'v17_critic_d32_fwdbwd_ms': c32_fb,
            'temporal_by_L': l_timings,
        })
    return rows


def benchmark_streaming_rollout_5844_bars() -> dict:
    """Measure CPU wall-clock for 974 rebalance decisions (= full 5,844-bar 4h OOS rollout at reb=6)."""
    n_rebs = 974  # 5844 / 6
    L = 16
    N = 16
    so_all = torch.randn(n_rebs + L, N, V15_STATE_ODD_DIM)
    se_all = torch.rand(n_rebs + L, N, V15_STATE_EVEN_DIM) + 0.1
    se_all[:, :, 33] = 1.0

    v16_a = build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64)).eval()
    v17_a, _, _ = build_v17_preset('V17_Full_d48')
    v17_a.eval()

    with torch.no_grad():
        t0 = time.perf_counter()
        for k in range(n_rebs):
            v16_a(so_all[k + L : k + L + 1], se_all[k + L : k + L + 1])
        v16_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for k in range(n_rebs):
            wo = so_all[k + 1 : k + L + 1].unsqueeze(0)
            we = se_all[k + 1 : k + L + 1].unsqueeze(0)
            v17_a(so_all[k + L : k + L + 1], se_all[k + L : k + L + 1], seq_odd=wo, seq_even=we)
        v17_win_ms = (time.perf_counter() - t0) * 1000.0

        buf = v17_a.init_rolling_buffer(1, N, max_len=L)
        # Warm buffer with initial L bars
        for k in range(L):
            v17_a.push_rolling_bar(buf, so_all[k : k + 1], se_all[k : k + 1])
        t0 = time.perf_counter()
        for k in range(n_rebs):
            v17_a(so_all[k + L : k + L + 1], se_all[k + L : k + L + 1], rolling_buffer=buf)
        v17_stream_ms = (time.perf_counter() - t0) * 1000.0

    return {
        'rebalance_steps': n_rebs,
        'equivalent_4h_bars': n_rebs * 6,
        'N': N,
        'L': L,
        'v16_rollout_ms': round(v16_ms, 1),
        'v17_windowed_rollout_ms': round(v17_win_ms, 1),
        'v17_rolling_buffer_rollout_ms': round(v17_stream_ms, 1),
        'streaming_vs_window_speedup': round(v17_win_ms / max(v17_stream_ms, 1e-6), 2),
        'v17_stream_overhead_vs_v16_x': round(v17_stream_ms / max(v16_ms, 1e-6), 2),
    }


def compute_gpu_roofline_estimates() -> dict:
    """Analytical FP32 non-TF32 roofline & launch-overhead estimates for Colab NVIDIA L4 & Tesla T4.

    L4 FP32 (allow_tf32=False): 30.3 TFLOPS, 300 GB/s HBM, ~15 us/kernel launch floor.
    T4 FP32 (allow_tf32=False):  8.1 TFLOPS, 320 GB/s GDDR6, ~20 us/kernel launch floor.
    V16 training step: B=16, H=24, reb=6 (4 actor calls/iter + 3 critic epochs on 24*16=384 states), 32 iters/fold-seed.
    """
    specs = {
        'NVIDIA_L4_FP32': {'tflops': 30.3, 'bw_gbs': 300.0, 'launch_us': 15.0},
        'Tesla_T4_FP32': {'tflops': 8.1, 'bw_gbs': 320.0, 'launch_us': 20.0},
    }
    models = {
        'V16_Baseline_d64': {
            'N16': {'fwd_mflops': 25.7, 'bwd_mult': 2.2, 'launches_fb': 68, 'act_mb': 1.8},
            'N60': {'fwd_mflops': 96.4, 'bwd_mult': 2.2, 'launches_fb': 68, 'act_mb': 6.8},
        },
        'V17_Snap_PairInert_d48': {
            'N16': {'fwd_mflops': 14.9, 'bwd_mult': 2.2, 'launches_fb': 54, 'act_mb': 1.5},
            'N60': {'fwd_mflops': 66.2, 'bwd_mult': 2.2, 'launches_fb': 54, 'act_mb': 8.2},
        },
        'V17_Full_d48_L16_Round2Vec': {
            'N16': {'fwd_mflops': 36.7, 'bwd_mult': 2.2, 'launches_fb': 76, 'act_mb': 4.1},
            'N60': {'fwd_mflops': 147.6, 'bwd_mult': 2.2, 'launches_fb': 76, 'act_mb': 18.4},
        },
        'V17_Compact_d32_L16_Round2Vec': {
            'N16': {'fwd_mflops': 21.5, 'bwd_mult': 2.2, 'launches_fb': 76, 'act_mb': 2.8},
            'N60': {'fwd_mflops': 86.2, 'bwd_mult': 2.2, 'launches_fb': 76, 'act_mb': 12.1},
        },
    }
    out = {}
    for m_name, n_map in models.items():
        out[m_name] = {}
        for n_key, cfg in n_map.items():
            tot_mflops = cfg['fwd_mflops'] * (1.0 + cfg['bwd_mult'])
            out[m_name][n_key] = {'total_fwdbwd_mflops': round(tot_mflops, 2), 'est_peak_act_mb': cfg['act_mb']}
            for g_name, g in specs.items():
                compute_ms = (tot_mflops * 1e6) / (g['tflops'] * 1e12) * 1e3
                launch_ms = cfg['launches_fb'] * g['launch_us'] / 1e3
                # Small-batch RL is launch-latency dominated (~max + 0.35*min overlap)
                step_ms = max(compute_ms, launch_ms) + 0.35 * min(compute_ms, launch_ms)
                # 1 fold-seed = 32 iters * 4 actor calls + env/critic overhead (~2.5x actor time)
                fold_seed_actor_sec = (32 * 4 * step_ms) / 1000.0
                out[m_name][n_key][g_name] = {
                    'actor_fwdbwd_est_ms': round(step_ms, 3),
                    'bottleneck': 'kernel_launch_bound' if launch_ms > compute_ms else 'compute_bound',
                    'actor_time_per_fold_seed_sec': round(fold_seed_actor_sec, 3),
                }
    return out


def probe_2021_2023_optimization_dynamics(env: FastV15CryptoEnv, train_end_2023: int) -> dict:
    """Fast 15-step real 2021-2023 u16 CVaR-SHAC learning dynamics probe (apples-to-apples fixed batches)."""
    env_cfg = env.env_cfg
    rew_cfg = env.reward_cfg
    B, H, reb, L = 16, 12, 6, 16
    n_steps = 15

    # Pre-sample identical 2021-2023 start indices for fair comparison across architectures
    g_batch = torch.Generator().manual_seed(202301)
    step_starts = [torch.randint(300, train_end_2023 - H - 5, (B,), generator=g_batch) for _ in range(n_steps)]

    def _build_win(t_obs, s_odd_now, s_even_now):
        lags = torch.arange(-(L - 1), 1, dtype=torch.long).unsqueeze(0)
        t_win = (t_obs.unsqueeze(1) + lags).clamp(min=0)
        af_win = env.alive[t_win].float().unsqueeze(-1)
        z_po = torch.zeros((B, L, env.N, 2), dtype=torch.float32)
        z_pe = torch.zeros((B, L, env.N, 6), dtype=torch.float32)
        seq_o = torch.cat([env.X_odd[t_win] * af_win, z_po, env.D_odd[t_win] * af_win], dim=-1)
        seq_e = torch.cat([env.X_even[t_win] * af_win, z_pe, env.D_even[t_win] * af_win], dim=-1)
        seq_o[:, -1] = s_odd_now
        seq_e[:, -1] = s_even_now
        return seq_o, seq_e

    candidates = [
        ('V16_Baseline_d64', False, lambda: (build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64)), build_v15_critic(CVaRSHACConfigV15(d_model=64, d_critic=64)))),
        ('V17_Snap_PairInert_d48', False, lambda: build_v17_preset('V17_Snap_PairInert_d48')[:2]),
        ('V17_Full_d48_L16', True, lambda: build_v17_preset('V17_Full_d48')[:2]),
        ('V17_Compact_d32_L16', True, lambda: build_v17_preset('V17_Compact_d32')[:2]),
    ]

    results = {}
    for name, use_seq, factory in candidates:
        torch.manual_seed(42)
        actor, critic = factory()
        odd_p, even_p, sub_p = actor.param_groups_v15()
        opt_a = torch.optim.AdamW([
            {'params': odd_p, 'lr': 4.5e-4, 'weight_decay': 2e-4},
            {'params': even_p, 'lr': 4.5e-4 * 2.5, 'weight_decay': 2e-4},
            {'params': sub_p, 'lr': 4.5e-4 * 4.0, 'weight_decay': 2e-4},
        ])
        opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=2e-4)

        obj_hist, crit_hist, to_hist = [], [], []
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
                        seq_o, seq_e = _build_win(t_obs, s_odd, s_even)
                        mu, _ = actor(s_odd, s_even, seq_odd=seq_o, seq_even=seq_e)
                    else:
                        mu, _ = actor(s_odd, s_even)
                    if actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                        gate_reg = gate_reg + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                        n_reb += 1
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

            # Critic quantile Huber update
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
            to_hist.append(step_to)

        elapsed_s = time.perf_counter() - t0
        # Verify post-update exact sign-oddness still 0.00e+00!
        post_inv = (
            probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(16,), seq_len=16)['exact_fp32_zero']
            if hasattr(actor, 'pair_attn')
            else True
        )
        results[name] = {
            'actor_params': sum(p.numel() for p in actor.parameters()),
            'critic_params': sum(p.numel() for p in critic.parameters()),
            'elapsed_sec_15steps': round(elapsed_s, 3),
            'traj_rew_start3_mean': round(float(np.mean(obj_hist[:3])), 4),
            'traj_rew_end3_mean': round(float(np.mean(obj_hist[-3:])), 4),
            'critic_loss_start': round(crit_hist[0], 4),
            'critic_loss_end': round(crit_hist[-1], 4),
            'mean_rebalance_turnover': round(float(np.mean(to_hist)), 4),
            'post_update_exact_fp32_zero': bool(post_inv),
            'last_inertial_hold_frac': round(float(actor.inertial_head.last_hold_frac), 4) if getattr(actor, 'inertial_head', None) is not None else None,
            'last_attn_norm_H': round(float(actor.pair_attn.last_attn_norm_H), 4) if hasattr(actor, 'pair_attn') else None,
        }
    return results


def main() -> None:
    enforce_exact_fp32_v17()
    torch.manual_seed(2026)

    # 1. Preset parameter summary table + 1H comparison
    preset_table = {}
    for pname in V17_PRESETS:
        a, c, _ = build_v17_preset(pname)
        preset_table[pname] = {
            'actor_params': sum(p.numel() for p in a.parameters()),
            'critic_params': sum(p.numel() for p in c.parameters()),
            'total_params': sum(p.numel() for p in a.parameters()) + sum(p.numel() for p in c.parameters()),
        }

    # 1H dynamic prefix param comparison on realistic 1h feature schema
    odd_1h = [f'p_f{i}' for i in range(18)] + [f'c_fund_{i}' for i in range(5)] + [f'c_basis_{i}' for i in range(5)] + [f'k_c{i}' for i in range(4)]
    even_1h = [f'e_v{i}' for i in range(14)] + ['e_oi_d24h', 'e_mkt_prem168_z', 'e_hour_sin', 'e_hour_cos']
    b1h_a = StreamNorm1HActor(odd_1h, even_1h, d_model=64)
    b1h_c = CVaR1HCritic(b1h_a.odd_dim, b1h_a.even_dim, d_critic=64)
    v17_1h_a, v17_1h_c = build_v17_1h_pair(odd_1h, even_1h, V17Config1H(d_model=48, d_critic=48))
    h1_param_comp = {
        'base_1h_actor_params': sum(p.numel() for p in b1h_a.parameters()),
        'v17_1h_actor_params': sum(p.numel() for p in v17_1h_a.parameters()),
        'actor_reduction_pct': round((1.0 - sum(p.numel() for p in v17_1h_a.parameters()) / sum(p.numel() for p in b1h_a.parameters())) * 100.0, 2),
        'base_1h_critic_params': sum(p.numel() for p in b1h_c.parameters()),
        'v17_1h_critic_params': sum(p.numel() for p in v17_1h_c.parameters()),
        'critic_reduction_pct': round((1.0 - sum(p.numel() for p in v17_1h_c.parameters()) / sum(p.numel() for p in b1h_c.parameters())) * 100.0, 2),
    }

    speed_matrix = benchmark_speed_matrix()
    streaming_bench = benchmark_streaming_rollout_5844_bars()
    roofline = compute_gpu_roofline_estimates()

    # Load frozen <= 2026-09-01 u16 bundle, strictly using < 2024-01-01 training window!
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    train_end_2023 = int((b16.timestamps < '2024-01-01').sum())
    env16 = FastV15CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=True)
    dynamics = probe_2021_2023_optimization_dynamics(env16, train_end_2023)

    # Compute exact Round 1 -> Round 2 speedup for V17_Full_d48 (L=16)
    r1_path = Path(__file__).parent / 'ROUND_1_REPORT.json'
    r1_vs_r2 = {}
    if r1_path.is_file():
        r1 = json.loads(r1_path.read_text(encoding='utf-8'))
        r1_b = {row['N']: row for row in r1['cpu_speed_flops_memory_benchmarks']}
        for row in speed_matrix:
            n_c = row['N']
            r1_fb = r1_b[n_c]['v17_seq_actor_fwdbwd_ms']
            r2_fb = row['temporal_by_L']['L16']['v17_full_d48_fwdbwd_ms']
            r1_fwd = r1_b[n_c]['v17_seq_actor_fwd_ms']
            r2_fwd = row['temporal_by_L']['L16']['v17_full_d48_fwd_ms']
            r1_vs_r2[f'N{n_c}_L16'] = {
                'r1_fwd_ms': r1_fwd,
                'r2_fwd_ms': r2_fwd,
                'fwd_speedup_x': round(r1_fwd / max(r2_fwd, 1e-6), 2),
                'r1_fwdbwd_ms': r1_fb,
                'r2_fwdbwd_ms': r2_fb,
                'fwdbwd_speedup_x': round(r1_fb / max(r2_fb, 1e-6), 2),
            }

    report = {
        'round': 2,
        'agent': 'Opt-06: Equivariant Neural Policy Architecture Optimizer',
        'preset_param_table': preset_table,
        'hourly_1h_param_comparison': h1_param_comp,
        'round1_vs_round2_vectorized_ema_speedup': r1_vs_r2,
        'cpu_speed_matrix_N8_16_60_L12_16_24': speed_matrix,
        'streaming_rollout_5844_bars_benchmark': streaming_bench,
        'colab_l4_t4_roofline_estimates': roofline,
        'real_2021_2023_u16_15step_shac_dynamics': dynamics,
    }
    out_path = Path(__file__).parent / 'ROUND_2_REPORT.json'
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

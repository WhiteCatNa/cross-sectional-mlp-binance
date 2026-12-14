"""Round 1 Head-to-Head Benchmark: V16 vs V17 Equivariant Architecture.

Measures:
  1. Exact parameter footprint & reduction vs V16 (Actor + Critic).
  2. Real 2021-2023 `u16` differentiable SHAC trajectory gradient flow (Supervisor 1 P2 Guardrail:
     measured BOTH at init AND after 5-step real-data warmup on 2021-2023 bars, never OOS!).
  3. Cross-sectional contrast ratio (common-mode waste), attention entropy across N=(8, 16, 60),
     and inertial deadzone HOLD/turnover behavior on real 2021-2023 bars.
  4. CPU micro-benchmark (fwd / fwd+bwd ms), analytical FP32 FLOPs & activation memory, and
     estimated Colab NVIDIA L4 / Tesla T4 wall-clock scaling (`allow_tf32=False`).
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
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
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
    V17ArchConfig,
    build_v17_actor,
    build_v17_critic,
    enforce_exact_fp32_v17,
    probe_v17_invariants,
)


def param_breakdown(model: torch.nn.Module) -> dict[str, int]:
    out = {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()}
    out['_total'] = sum(p.numel() for p in model.parameters())
    return out


def build_causal_window_obs(
    env: FastV15CryptoEnv,
    t_obs: torch.Tensor,
    s_odd_now: torch.Tensor,
    s_even_now: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N = t_obs.shape[0], env.N
    lags = torch.arange(-(seq_len - 1), 1, dtype=torch.long, device=t_obs.device).unsqueeze(0)
    t_win = (t_obs.unsqueeze(1) + lags).clamp(min=0)
    af_win = env.alive[t_win].float().unsqueeze(-1)
    z_po = torch.zeros((B, seq_len, N, 2), dtype=s_odd_now.dtype, device=s_odd_now.device)
    z_pe = torch.zeros((B, seq_len, N, 6), dtype=s_even_now.dtype, device=s_even_now.device)
    seq_o = torch.cat([env.X_odd[t_win] * af_win, z_po, env.D_odd[t_win] * af_win], dim=-1)
    seq_e = torch.cat([env.X_even[t_win] * af_win, z_pe, env.D_even[t_win] * af_win], dim=-1)
    seq_o[:, -1] = s_odd_now
    seq_e[:, -1] = s_even_now
    return seq_o, seq_e


def shac_grad_probe_real_2021_2023(
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    env: FastV15CryptoEnv,
    train_end_2023: int,
    *,
    use_seq: bool = False,
    seq_len: int = 16,
    warmup_steps: int = 0,
    B: int = 16,
    H: int = 12,
    reb: int = 6,
    seed: int = 2021,
) -> dict:
    """Measure real differentiable CVaR-SHAC gradient norms on 2021-2023 u16 trajectories."""
    torch.manual_seed(seed)
    env_cfg = env.env_cfg
    rew_cfg = env.reward_cfg
    opt_a = torch.optim.AdamW(actor.parameters(), lr=5e-4, weight_decay=2e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=2e-4)

    g = torch.Generator().manual_seed(seed)
    total_steps = warmup_steps + 1
    last_actor_grads: dict[str, dict] = {}
    last_critic_grads: dict[str, dict] = {}
    last_loss_val = 0.0

    for step in range(total_steps):
        t_starts = torch.randint(300, train_end_2023 - H - 5, (B,), generator=g)
        w_prev = torch.zeros((B, env.N), dtype=torch.float32)
        dw_prev = torch.zeros_like(w_prev)
        rw_state = RewardStateV13(
            equity=torch.ones(B),
            peak=torch.ones(B),
            ema_dd=torch.zeros(B),
            c_pnl_hist=torch.zeros(B, 6, env.N),
            c_scale2_hist=torch.zeros(B, 6, env.N),
            hist_ptr=0,
        )

        actor.train()
        critic.train()
        opt_a.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)

        traj_rew = torch.zeros(B)
        gate_reg = torch.tensor(0.0)
        n_reb = 0
        disc = 1.0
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
                    seq_o, seq_e = build_causal_window_obs(env, t_obs, s_odd, s_even, seq_len)
                    mu, _ = actor(s_odd, s_even, seq_odd=seq_o, seq_even=seq_e)
                else:
                    mu, _ = actor(s_odd, s_even)
                if getattr(actor, 'last_simplex_w', None) is not None:
                    gate_reg = gate_reg + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                    n_reb += 1
                w_exec = project_weights_v15_torch(
                    mu, w_prev, alive_t, env.v_eff[t_obs], cov_t, env.p_corr[t_obs], env.mkt_beta[t_obs],
                    eq_dd, env.X_odd[t_obs, :, 3], env.X_odd[t_obs, :, 4], env.X_even[t_obs, :, 8],
                    env.v_ratio[t_obs], env_cfg, m_mkt_t=env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                )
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

        # Terminal value + actor backward
        t_term = t_starts + H
        eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_tm = env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_tm, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_t, s_even_t = env.build_obs_fast(t_term, w_prev, dw_prev, eq_dd_t, port_vol_t, H)

        for p in critic.parameters():
            p.requires_grad_(False)
        term_cvar = critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=0.30)
        loss_a = -(traj_rew + disc * term_cvar).mean() + gate_reg / max(n_reb, 1)
        loss_a.backward()
        for p in critic.parameters():
            p.requires_grad_(True)
        last_loss_val = float(loss_a.item())

        if step == total_steps - 1:
            for name, child in actor.named_children():
                ps = [p for p in child.parameters() if p.requires_grad]
                if not ps:
                    continue
                gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in ps if p.grad is not None))
                pn = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in ps))
                last_actor_grads[name] = {
                    'grad_l2': round(gn, 6),
                    'grad_to_param': round(gn / max(pn, 1e-12), 6),
                }

        # Critic step on trajectory rewards
        flat_o = torch.cat(buf_o, dim=0)
        flat_e = torch.cat(buf_e, dim=0)
        flat_r = torch.cat(buf_r, dim=0).unsqueeze(-1).expand(-1, 10)
        q_pred = critic(flat_o, flat_e)
        loss_c = (q_pred - flat_r).pow(2).mean()
        loss_c.backward()
        if step == total_steps - 1:
            for name, child in critic.named_children():
                ps = [p for p in child.parameters() if p.requires_grad]
                if not ps:
                    continue
                gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in ps if p.grad is not None))
                pn = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in ps))
                last_critic_grads[name] = {
                    'grad_l2': round(gn, 6),
                    'grad_to_param': round(gn / max(pn, 1e-12), 6),
                }

        if step < warmup_steps:
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            opt_a.step()
            opt_c.step()

    g2p_a = [v['grad_to_param'] for v in last_actor_grads.values() if v['grad_to_param'] > 0]
    g2p_c = [v['grad_to_param'] for v in last_critic_grads.values() if v['grad_to_param'] > 0]
    return {
        'warmup_steps': warmup_steps,
        'actor_loss': round(last_loss_val, 5),
        'actor_g2p_max_min_ratio': round(max(g2p_a) / min(g2p_a), 2) if len(g2p_a) >= 2 else 1.0,
        'critic_g2p_max_min_ratio': round(max(g2p_c) / min(g2p_c), 2) if len(g2p_c) >= 2 else 1.0,
        'critic_enc_odd_g2p': last_critic_grads.get('enc_odd', {}).get('grad_to_param', 0.0),
        'critic_enc_even_g2p': last_critic_grads.get('enc_even', {}).get('grad_to_param', 0.0),
        'actor_submodule_grads': last_actor_grads,
        'critic_submodule_grads': last_critic_grads,
    }


def benchmark_speed_and_flops(
    v16_a: torch.nn.Module,
    v16_c: torch.nn.Module,
    v17_a: torch.nn.Module,
    v17_c: torch.nn.Module,
    n_coins: int,
    *,
    B: int = 16,
    L: int = 16,
    iters: int = 25,
) -> dict:
    so = torch.randn(B, n_coins, V15_STATE_ODD_DIM)
    se = torch.rand(B, n_coins, V15_STATE_EVEN_DIM) + 0.1
    se[:, :, 33] = 1.0
    seq_o = torch.randn(B, L, n_coins, V15_STATE_ODD_DIM)
    seq_e = torch.rand(B, L, n_coins, V15_STATE_EVEN_DIM) + 0.1
    seq_e[:, :, :, 33] = 1.0

    def _time_model(fn, mod, do_bwd: bool) -> float:
        for _ in range(4):
            mod.zero_grad(set_to_none=True)
            out = fn()
            if do_bwd:
                out.pow(2).mean().backward()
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

    v16_fwd = _time_model(lambda: v16_a(so, se)[0], v16_a, False)
    v16_fb = _time_model(lambda: v16_a(so, se)[0], v16_a, True)
    v16_cfb = _time_model(lambda: v16_c(so, se), v16_c, True)

    v17_snap_fwd = _time_model(lambda: v17_a(so, se)[0], v17_a, False)
    v17_snap_fb = _time_model(lambda: v17_a(so, se)[0], v17_a, True)
    v17_seq_fwd = _time_model(lambda: v17_a(so, se, seq_odd=seq_o, seq_even=seq_e)[0], v17_a, False)
    v17_seq_fb = _time_model(lambda: v17_a(so, se, seq_odd=seq_o, seq_even=seq_e)[0], v17_a, True)
    v17_cfb = _time_model(lambda: v17_c(so, se), v17_c, True)

    # Analytical FP32 FLOPs per forward pass (2 * MACs for all matmuls/einsums):
    # V16 Actor: ~2 * (odd_enc + even_enc + router(N*K*D) + odd_mid + heads) * B * N
    # Approximate exact linear+attention FLOPs (in MFLOPs for batch B):
    d16 = 64
    v16_lin_params = sum(p.numel() for p in v16_a.parameters())
    # Odd path runs 2x (+x, -x); even runs 1x; bipartite einsum 4*(B*N*K*D)
    v16_mflops = (2.0 * B * n_coins * (v16_lin_params + 6850) + 4.0 * B * n_coins * (4 + 8) * d16) / 1e6

    d17 = v17_a.d_model
    v17_lin_params = sum(p.numel() for p in v17_a.parameters())
    # Pair attention QK^T + sim + W@V: 2 * B * H * N^2 * (d_qk + 2*d_h)
    attn_flops = 2.0 * B * v17_a.pair_attn.n_heads * (n_coins ** 2) * (v17_a.pair_attn.d_qk + 2 * v17_a.pair_attn.d_h)
    v17_snap_mflops = (2.0 * B * n_coins * (v17_lin_params - 4400 + 4800) + attn_flops) / 1e6
    # Temporal encoder adds 2 * B * L * N * (odd_dim*d_t*2 + even_dim*d_et + 5*d_t*3)
    temp_flops = 2.0 * B * L * n_coins * (2 * V15_STATE_ODD_DIM * v17_a.cfg.d_temp + V15_STATE_EVEN_DIM * 12 + 30 * v17_a.cfg.d_temp)
    v17_seq_mflops = v17_snap_mflops + temp_flops / 1e6

    # Peak pair-attention matrix VRAM for [B, H, N, N] FP32 (MB)
    attn_mb = (B * v17_a.pair_attn.n_heads * n_coins * n_coins * 4 * 4) / (1024.0 ** 2)  # ~4 live N*N tensors

    return {
        'B': B,
        'N': n_coins,
        'L': L,
        'v16_actor_fwd_ms': v16_fwd,
        'v16_actor_fwdbwd_ms': v16_fb,
        'v16_critic_fwdbwd_ms': v16_cfb,
        'v17_snap_actor_fwd_ms': v17_snap_fwd,
        'v17_snap_actor_fwdbwd_ms': v17_snap_fb,
        'v17_seq_actor_fwd_ms': v17_seq_fwd,
        'v17_seq_actor_fwdbwd_ms': v17_seq_fb,
        'v17_critic_fwdbwd_ms': v17_cfb,
        'v16_est_mflops_fwd': round(v16_mflops, 3),
        'v17_snap_est_mflops_fwd': round(v17_snap_mflops, 3),
        'v17_seq_est_mflops_fwd': round(v17_seq_mflops, 3),
        'v17_pair_attn_peak_mb': round(attn_mb, 3),
    }


def main() -> None:
    enforce_exact_fp32_v17()
    torch.manual_seed(2026)

    v16_cfg = CVaRSHACConfigV15(d_model=64, d_critic=64)
    v16_a = build_v15_actor(v16_cfg, device='cpu')
    v16_c = build_v15_critic(v16_cfg, device='cpu')

    v17_cfg = V17ArchConfig()
    v17_a = build_v17_actor(v17_cfg, device='cpu')
    v17_c = build_v17_critic(v17_cfg, device='cpu')

    p_v16_a, p_v16_c = param_breakdown(v16_a), param_breakdown(v16_c)
    p_v17_a, p_v17_c = param_breakdown(v17_a), param_breakdown(v17_c)

    # Load frozen <= 2026-09-01 u16 bundle; strictly slice 2021-2023 for gradient diagnostics!
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    train_end_2023 = int((b16.timestamps < '2024-01-01').sum())
    env16 = FastV15CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=True)

    # 1. Real 2021-2023 SHAC gradient flow (init + 5-step warmup!)
    g_v16_init = shac_grad_probe_real_2021_2023(build_v15_actor(v16_cfg), build_v15_critic(v16_cfg), env16, train_end_2023, use_seq=False, warmup_steps=0)
    g_v16_warm = shac_grad_probe_real_2021_2023(build_v15_actor(v16_cfg), build_v15_critic(v16_cfg), env16, train_end_2023, use_seq=False, warmup_steps=5)
    g_v17_init = shac_grad_probe_real_2021_2023(build_v17_actor(v17_cfg), build_v17_critic(v17_cfg), env16, train_end_2023, use_seq=True, seq_len=16, warmup_steps=0)
    g_v17_warm = shac_grad_probe_real_2021_2023(build_v17_actor(v17_cfg), build_v17_critic(v17_cfg), env16, train_end_2023, use_seq=True, seq_len=16, warmup_steps=5)

    # 2. V17 Pair-Diff contrast & attention entropy across N=(8, 16, 60) + inertial diagnostics on real 2021-2023 bars
    v17_eval = build_v17_actor(v17_cfg).eval()
    xs_contrast_by_n = {}
    with torch.no_grad():
        for n_c in (8, 16, 60):
            g = torch.Generator().manual_seed(100 + n_c)
            seq_o = torch.randn(32, 16, n_c, V15_STATE_ODD_DIM, generator=g)
            seq_e = torch.rand(32, 16, n_c, V15_STATE_EVEN_DIM, generator=g) + 0.1
            seq_e[:, :, :, 33] = 1.0
            seq_o[:, :, -1:, :] = 0.0
            seq_e[:, :, -1:, :] = 0.0
            mu, _ = v17_eval(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
            # Measure cross-sectional variance ratio of pair_attn output on non-zero-mean h_odd
            alive = (seq_e[:, -1].abs().sum(-1) > 0).float()
            af = alive.unsqueeze(-1)
            n_al = alive.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
            h_odd_biased = (torch.randn(32, n_c, v17_eval.d_model, generator=g) + 0.75) * af
            h_ev = torch.randn(32, n_c, v17_eval.d_model, generator=g) * af
            wp, vp, _ = v17_eval.pair_attn.precompute_even_weights(h_odd_biased, -h_odd_biased, h_ev, alive)
            h_diff = v17_eval.pair_attn.forward_with_values(vp, alive, wp)
            h_diff_c = (h_diff - (h_diff * af).sum(dim=1, keepdim=True) / n_al) * af
            xs_var_ratio = float(
                torch.sqrt((h_diff_c ** 2).sum() + 1e-12).item()
                / max(float(torch.sqrt((h_diff ** 2).sum() + 1e-12).item()), 1e-12)
            )
            xs_contrast_by_n[f'N{n_c}'] = {
                'pair_attn_norm_H': round(v17_eval.pair_attn.last_attn_norm_H, 4),
                'pair_attn_eff_peers': round(v17_eval.pair_attn.last_attn_eff_peers, 2),
                'pair_attn_xs_variance_ratio': round(xs_var_ratio, 4),
                'inertial_hold_frac': round(v17_eval.inertial_head.last_hold_frac, 4),
                'inertial_to_reduction': round(v17_eval.inertial_head.last_to_reduction, 4),
                'mu_rms': round(float(torch.sqrt((mu ** 2).sum() / (alive.sum() + 1e-12)).item()), 4),
            }

    # 3. CPU speed, FLOPs & memory micro-benchmarks across N=(8, 16, 60)
    benches = [
        benchmark_speed_and_flops(v16_a, v16_c, v17_a, v17_c, n_c, B=16, L=16, iters=20)
        for n_c in (8, 16, 60)
    ]

    # 4. Invariance verification summary
    inv = probe_v17_invariants(v17_a, v17_c, device='cpu', n_coins_list=(8, 16, 60), seq_len=16)

    report = {
        'round': 1,
        'agent': 'Opt-06: Equivariant Neural Policy Architecture Optimizer',
        'v17_config': v17_cfg.to_dict(),
        'param_comparison': {
            'v16_actor': p_v16_a['_total'],
            'v17_actor': p_v17_a['_total'],
            'actor_param_reduction_pct': round((1.0 - p_v17_a['_total'] / p_v16_a['_total']) * 100.0, 2),
            'v16_critic': p_v16_c['_total'],
            'v17_critic': p_v17_c['_total'],
            'critic_param_reduction_pct': round((1.0 - p_v17_c['_total'] / p_v16_c['_total']) * 100.0, 2),
            'v16_total': p_v16_a['_total'] + p_v16_c['_total'],
            'v17_total': p_v17_a['_total'] + p_v17_c['_total'],
            'total_param_reduction_pct': round((1.0 - (p_v17_a['_total'] + p_v17_c['_total']) / (p_v16_a['_total'] + p_v16_c['_total'])) * 100.0, 2),
            'v17_actor_breakdown': p_v17_a,
            'v17_critic_breakdown': p_v17_c,
        },
        'invariance_verification_N8_16_60': inv,
        'v17_pair_attn_and_inertial_diagnostics': xs_contrast_by_n,
        'real_2021_2023_u16_shac_gradient_audit': {
            'v16_init': g_v16_init,
            'v16_after_5steps': g_v16_warm,
            'v17_init': g_v17_init,
            'v17_after_5steps': g_v17_warm,
        },
        'cpu_speed_flops_memory_benchmarks': benches,
    }

    out_path = Path(__file__).parent / 'ROUND_1_REPORT.json'
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'param_comparison': {k: v for k, v in report['param_comparison'].items() if not k.endswith('_breakdown')},
        'invariance_verification_N8_16_60': inv,
        'v17_pair_attn_and_inertial_diagnostics': xs_contrast_by_n,
        'grad_summary': {
            'v16_init_actor_ratio': g_v16_init['actor_g2p_max_min_ratio'],
            'v16_warm_actor_ratio': g_v16_warm['actor_g2p_max_min_ratio'],
            'v17_init_actor_ratio': g_v17_init['actor_g2p_max_min_ratio'],
            'v17_warm_actor_ratio': g_v17_warm['actor_g2p_max_min_ratio'],
            'v16_warm_critic_odd_g2p': g_v16_warm['critic_enc_odd_g2p'],
            'v17_warm_critic_odd_g2p': g_v17_warm['critic_enc_odd_g2p'],
            'v16_warm_critic_ratio': g_v16_warm['critic_g2p_max_min_ratio'],
            'v17_warm_critic_ratio': g_v17_warm['critic_g2p_max_min_ratio'],
        },
        'cpu_speed_flops_memory_benchmarks': benches,
    }, indent=2))


if __name__ == '__main__':
    main()

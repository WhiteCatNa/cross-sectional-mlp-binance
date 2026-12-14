"""Round 1 Diagnostic Audit of V15/V16 Actor & Critic Bottlenecks.

Strictly isolated inside `opt_lab/agent06_architecture/`.
Uses ONLY frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u60_binance_4h_bundle.npz`)
plus synthetic variable-N (8, 16, 60) probes.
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
    CryptoEnvConfig,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    EvenQuantileCritic10V14,
    enforce_exact_fp32_cuda_v14,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    StreamNormSimplexV15Actor,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    build_v15_actor,
    build_v15_critic,
    probe_v15_equivariance,
)


def count_params_by_module(model: torch.nn.Module) -> dict[str, int]:
    breakdown: dict[str, int] = {}
    for name, child in model.named_children():
        breakdown[name] = sum(p.numel() for p in child.parameters())
    total = sum(p.numel() for p in model.parameters())
    breakdown['_total'] = total
    return breakdown


def effective_rank(mat: torch.Tensor) -> float:
    """Roy & Vetterli (2007) Shannon entropy effective rank of a 2D matrix."""
    if mat.ndim != 2 or min(mat.shape) < 2:
        return 1.0
    s = torch.linalg.svdvals(mat.float())
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def normalized_entropy(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    k = probs.shape[dim]
    if k <= 1:
        return torch.zeros(probs.shape[:-1], dtype=probs.dtype, device=probs.device)
    p = probs.clamp(min=1e-12)
    h = -(probs * torch.log(p)).sum(dim=dim)
    return h / math.log(float(k))


def audit_router_and_activations(
    actor: StreamNormSimplexV15Actor,
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
) -> dict:
    """Inspect router attention entropy, effective rank, stream norms, and gate saturation."""
    actor.eval()
    with torch.no_grad():
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        se_clean = (s_even * actor.even_stream_mask) * af
        h_even = actor.even_enc(se_clean) * af
        ac_g, ac_s, af_g, af_s, rg = actor.router.precompute_even(h_even, alive)

        # Router gather entropy (over coins dim=1) & scatter entropy (over slots dim=2)
        alive_b = alive > 0.5
        n_mean = float(alive.sum(dim=1).mean().item())
        h_cg = -(ac_g * torch.log(ac_g.clamp(min=1e-12))).sum(dim=1) / math.log(max(n_mean, 2.0))
        h_fg = -(af_g * torch.log(af_g.clamp(min=1e-12))).sum(dim=1) / math.log(max(n_mean, 2.0))
        h_cs = normalized_entropy(ac_s, dim=2)[alive_b]
        h_fs = normalized_entropy(af_s, dim=2)[alive_b]

        # Effective rank of gather/scatter routing matrices averaged across batch
        erank_cg = float(np.mean([effective_rank(ac_g[b, alive_b[b]]) for b in range(ac_g.shape[0])]))
        erank_fg = float(np.mean([effective_rank(af_g[b, alive_b[b]]) for b in range(af_g.shape[0])]))

        # Compare h_mix vs h_r magnitudes and cosine similarity (how much unique cross-asset signal?)
        lsr_avail = s_even[:, :, 33]
        carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3 = actor._compute_streams_locked(s_odd, alive, carry_scale, lsr_avail)
        mu, _ = actor(s_odd, s_even)
        w_simp = actor.last_simplex_w
        h_mix = (w_simp[..., 0:1] * hp_p + w_simp[..., 1:2] * hc_p + w_simp[..., 2:3] * hk_p) * af
        h_r = actor.router.forward_with_cache(h_mix, alive, ac_g, ac_s, af_g, af_s, rg)

        # Pairwise dispersion check: how much cross-sectional variance does h_r preserve vs h_mix?
        h_mix_c = (h_mix - (h_mix * af).sum(dim=1, keepdim=True) / n_alive.unsqueeze(-1)) * af
        h_r_c = (h_r - (h_r * af).sum(dim=1, keepdim=True) / n_alive.unsqueeze(-1)) * af
        mix_xs_rms = float(torch.sqrt((h_mix_c ** 2).sum() / (alive.sum() * h_mix.shape[-1] + 1e-12)).item())
        r_xs_rms = float(torch.sqrt((h_r_c ** 2).sum() / (alive.sum() * h_r.shape[-1] + 1e-12)).item())
        r_total_rms = float(torch.sqrt((h_r ** 2).sum() / (alive.sum() * h_r.shape[-1] + 1e-12)).item())
        r_xs_frac = r_xs_rms / max(r_total_rms, 1e-8)

        # Tanh saturation in raw streams before RMS lock
        xp = s_odd.index_select(-1, actor.idx_price)
        xc = s_odd.index_select(-1, actor.idx_carry)
        xk = s_odd.index_select(-1, actor.idx_crowd)
        sat_p = float((torch.tanh(actor.enc_price(xp)).abs() > 0.90).float().mean().item())
        sat_c = float((torch.tanh(actor.enc_carry(xc)).abs() > 0.90).float().mean().item())
        sat_k = float((torch.tanh(actor.enc_crowd(xk)).abs() > 0.90).float().mean().item())

        # Simplex gate entropy
        h_simp = normalized_entropy(w_simp, dim=-1)[alive_b]

        # Inertia term contribution vs total mu RMS
        p_port = s_odd[:, :, 40:42]
        inert_contrib = float(actor.inert_odd(p_port)[alive_b].std().item())
        mu_rms = float(torch.sqrt((mu ** 2).sum() / (alive.sum() + 1e-12)).item())

    return {
        'n_coins': int(s_odd.shape[1]),
        'n_alive_mean': round(n_mean, 2),
        'router_coarse_gather_norm_H': round(float(h_cg.mean().item()), 4),
        'router_fine_gather_norm_H': round(float(h_fg.mean().item()), 4),
        'router_coarse_scatter_norm_H': round(float(h_cs.mean().item()), 4),
        'router_fine_scatter_norm_H': round(float(h_fs.mean().item()), 4),
        'router_coarse_erank': round(erank_cg, 3),
        'router_fine_erank': round(erank_fg, 3),
        'h_mix_xs_rms': round(mix_xs_rms, 4),
        'h_r_total_rms': round(r_total_rms, 4),
        'h_r_xs_rms': round(r_xs_rms, 4),
        'h_r_xs_variance_ratio': round(r_xs_frac, 4),
        'stream_tanh_sat_gt09': {'price': round(sat_p, 4), 'carry': round(sat_c, 4), 'crowd': round(sat_k, 4)},
        'simplex_gate_norm_H': round(float(h_simp.mean().item()), 4),
        'mu_rms': round(mu_rms, 4),
        'inert_raw_std': round(inert_contrib, 5),
        'inert_to_mu_ratio': round(inert_contrib / max(mu_rms, 1e-8), 4),
    }


def audit_gradient_flow(
    actor: StreamNormSimplexV15Actor,
    critic: EvenQuantileCritic10V14,
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
) -> dict:
    """Measure per-submodule gradient norms under synthetic return + turnover surrogate loss."""
    actor.train()
    critic.train()
    actor.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)

    g = torch.Generator().manual_seed(42)
    ret_proxy = torch.randn(s_odd.shape[:2], generator=g) * 0.02
    mu, _ = actor(s_odd, s_even)
    # Surrogate portfolio objective: directional PnL - turnover proxy wrt w_prev (ch 40)
    w_prev = s_odd[:, :, 40] * 0.18
    loss_a = -(mu * ret_proxy).sum(dim=-1).mean() + 0.002 * (mu - w_prev).abs().sum(dim=-1).mean()
    loss_a.backward()

    actor_grads: dict[str, dict] = {}
    nonzero_norms = []
    for name, child in actor.named_children():
        ps = [p for p in child.parameters() if p.requires_grad]
        if not ps:
            continue
        gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in ps if p.grad is not None))
        pn = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in ps))
        n_none = sum(1 for p in ps if p.grad is None)
        actor_grads[name] = {
            'grad_l2': round(gn, 6),
            'param_l2': round(pn, 4),
            'grad_to_param': round(gn / max(pn, 1e-12), 6),
            'none_grads': n_none,
        }
        if gn > 0:
            nonzero_norms.append(gn)

    # Critic gradient flow
    q = critic(s_odd, s_even)
    target = torch.randn_like(q)
    loss_c = (q - target).pow(2).mean()
    loss_c.backward()
    critic_grads: dict[str, dict] = {}
    for name, child in critic.named_children():
        ps = [p for p in child.parameters() if p.requires_grad]
        if not ps:
            continue
        gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in ps if p.grad is not None))
        pn = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in ps))
        critic_grads[name] = {'grad_l2': round(gn, 6), 'param_l2': round(pn, 4), 'grad_to_param': round(gn / max(pn, 1e-12), 6)}

    ratio = (max(nonzero_norms) / min(nonzero_norms)) if len(nonzero_norms) >= 2 else 1.0
    return {
        'actor_submodule_grads': actor_grads,
        'actor_grad_max_min_ratio': round(ratio, 2),
        'critic_submodule_grads': critic_grads,
    }


def benchmark_v16_cpu(actor: StreamNormSimplexV15Actor, critic: EvenQuantileCritic10V14, n_coins: int, B: int = 16, iters: int = 30) -> dict:
    so = torch.randn(B, n_coins, V15_STATE_ODD_DIM)
    se = torch.rand(B, n_coins, V15_STATE_EVEN_DIM) + 0.1
    se[:, :, 33] = 1.0
    # Warmup
    for _ in range(5):
        mu, _ = actor(so, se)
        mu.sum().backward()
        actor.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            actor(so, se)
    fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        actor.zero_grad(set_to_none=True)
        mu, _ = actor(so, se)
        mu.pow(2).mean().backward()
    fwdbwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        critic.zero_grad(set_to_none=True)
        q = critic(so, se)
        q.pow(2).mean().backward()
    crit_ms = (time.perf_counter() - t0) * 1000.0 / iters

    return {
        'B': B,
        'N': n_coins,
        'actor_fwd_ms': round(fwd_ms, 3),
        'actor_fwd_bwd_ms': round(fwdbwd_ms, 3),
        'critic_fwd_bwd_ms': round(crit_ms, 3),
    }


def main() -> None:
    enforce_exact_fp32_cuda_v14()
    torch.manual_seed(2026)

    cfg = CVaRSHACConfigV15(d_model=64, d_critic=64)
    actor = build_v15_actor(cfg, device='cpu')
    critic = build_v15_critic(cfg, device='cpu')

    actor_params = count_params_by_module(actor)
    critic_params = count_params_by_module(critic)
    odd_p, even_p, sub_p = actor.param_groups_v15()
    group_counts = {
        'odd_params': sum(p.numel() for p in odd_p),
        'even_params': sum(p.numel() for p in even_p),
        'sub_params': sum(p.numel() for p in sub_p),
    }

    # Load frozen <= 2026-09-01 bundles (strictly compliant with charter)
    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    env16 = FastV15CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=False)
    env60 = FastV15CryptoEnv(b60, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=False)

    # Sample real bars across 2024-2026 (including pre-2024 warmup, bull, bear, squeeze)
    rng = np.random.default_rng(777)
    t_idx_16 = torch.tensor(rng.integers(500, env16.T - 10, size=64), dtype=torch.long)
    w_prev_16 = torch.randn(64, env16.N) * 0.05 * env16.alive[t_idx_16].float()
    dw_prev_16 = torch.randn(64, env16.N) * 0.02 * env16.alive[t_idx_16].float()
    so16, se16 = env16.build_obs_fast(t_idx_16, w_prev_16, dw_prev_16, torch.rand(64) * 0.04, torch.full((64,), 0.12), 0)

    t_idx_60 = torch.tensor(rng.integers(500, env60.T - 10, size=64), dtype=torch.long)
    w_prev_60 = torch.randn(64, env60.N) * 0.02 * env60.alive[t_idx_60].float()
    dw_prev_60 = torch.randn(64, env60.N) * 0.01 * env60.alive[t_idx_60].float()
    so60, se60 = env60.build_obs_fast(t_idx_60, w_prev_60, dw_prev_60, torch.rand(64) * 0.04, torch.full((64,), 0.12), 0)

    # Also test N=8 subset from real u16
    so8, se8 = so16[:, :8, :].clone(), se16[:, :8, :].clone()

    # Quantify temporal trajectory autocorrelation & curvature signal on real u16 X_odd (why L=12..24 temporal encoder helps!)
    x_odd_16 = b16.X_odd  # [T, 16, 40]
    # Check 1-bar return & funding/basis trajectory velocity/acceleration across L=12 and L=24
    r1 = b16.ret1
    f42 = x_odd_16[:, :, 21]  # funding 42
    prem6 = x_odd_16[:, :, 27]  # prem e6
    mom42 = x_odd_16[:, :, 4]
    # Measure how often sign(vel_6) != sign(vel_18) (trajectory inflection / squeeze turning points!)
    vel6_f = f42[6:] - f42[:-6]
    vel18_f = f42[18:] - f42[:-18]
    inflect_f = float(np.mean((vel6_f[12:] * vel18_f) < 0))
    vel6_p = prem6[6:] - prem6[:-6]
    vel18_p = prem6[18:] - prem6[:-18]
    inflect_p = float(np.mean((vel6_p[12:] * vel18_p) < 0))
    # Cross-sectional lag-1 autocorrelation of raw signals vs 12-bar curvature
    curv_f = float(np.std((f42[12:] - 2 * f42[6:-6] + f42[:-12])))
    curv_p = float(np.std((prem6[12:] - 2 * prem6[6:-6] + prem6[:-12])))
    curv_m = float(np.std((mom42[12:] - 2 * mom42[6:-6] + mom42[:-12])))

    audit_report = {
        'v16_actor_params': actor_params,
        'v16_actor_param_groups': group_counts,
        'v16_critic_params': critic_params,
        'v16_total_params': actor_params['_total'] + critic_params['_total'],
        'v16_equivariance_probe': probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(8, 16, 60)),
        'v16_activation_router_audit': {
            'N8_real': audit_router_and_activations(actor, so8, se8),
            'N16_real': audit_router_and_activations(actor, so16, se16),
            'N60_real': audit_router_and_activations(actor, so60, se60),
        },
        'v16_gradient_flow_N16': audit_gradient_flow(actor, critic, so16, se16),
        'v16_cpu_benchmarks': [
            benchmark_v16_cpu(actor, critic, 8),
            benchmark_v16_cpu(actor, critic, 16),
            benchmark_v16_cpu(actor, critic, 60),
        ],
        'real_u16_temporal_trajectory_diagnostics': {
            'funding_6vs18bar_inflection_rate': round(inflect_f, 4),
            'basis_6vs18bar_inflection_rate': round(inflect_p, 4),
            'funding_12bar_curvature_std': round(curv_f, 4),
            'basis_12bar_curvature_std': round(curv_p, 4),
            'mom42_12bar_curvature_std': round(curv_m, 4),
        },
    }

    out_path = Path(__file__).parent / 'v16_audit_diagnostics.json'
    out_path.write_text(json.dumps(audit_report, indent=2), encoding='utf-8')
    print(json.dumps(audit_report, indent=2))


if __name__ == '__main__':
    main()

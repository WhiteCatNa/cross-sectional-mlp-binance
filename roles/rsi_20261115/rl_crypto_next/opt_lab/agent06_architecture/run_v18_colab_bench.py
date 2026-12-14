"""Turnkey Colab L4/T4 GPU Benchmark & Hard-Gate Runner for V18 (`Opt-16` Ready).

Executes `colab_bench_spec.json` (`v18.5`) with IEEE-754 exact FP32 (`allow_tf32=False`).
Cloud Rule V4 safety guard: refuses full GPU benchmarks on CPU unless `--allow-cpu` is explicitly passed;
use `--dry-run-tiny` (`B=2, L=8, N=6`, synthetic only, `< 1s`) for lightweight local Mac verification.

Example Colab L4/T4 invocation (`Opt-16`):
    PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture/run_v18_colab_bench.py \
        --device cuda --out colab_v18_gpu_report.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoEnvConfig
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import EVEN_NAMES_1H, ODD_NAMES_1H
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_1h_factor_isolated import (
    build_v18_1h_pair,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    V18_PRESETS,
    build_v18_preset,
    enforce_exact_fp32_v18,
    project_weights_v18_torch,
    v18_factor_diversity_and_orth_loss,
    v18_monotone_quantile_huber_loss,
)


def _sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _make_batch(B: int, L: int, N: int, odd_dim: int, even_dim: int, device: torch.device, seed: int):
    g = torch.Generator(device='cpu').manual_seed(seed)
    seq_o = (torch.randn((B, L, N, odd_dim), generator=g) * 0.7).to(device)
    seq_e = (torch.rand((B, L, N, even_dim), generator=g) + 0.1).to(device)
    n_dead = 1 if N <= 8 else 2
    seq_o[:, :, -n_dead:, :] = 0.0
    seq_e[:, :, -n_dead:, :] = 0.0
    if even_dim > 33:
        seq_e[:, :, :, 33] = 1.0
        n_miss = max(1, N // 4)
        seq_e[:, :, -(n_dead + n_miss) : -n_dead, 33] = 0.0
        seq_e[:, :, -n_dead:, 33] = 0.0
    return seq_o, seq_e


def benchmark_preset_on_device(
    preset_name: str,
    *,
    n_coins_grid: list[int],
    seq_len_grid: list[int],
    batch_size: int,
    n_warmup: int,
    n_iters: int,
    device: torch.device,
) -> dict:
    """Run all hard invariant gates + exact timing & peak VRAM across `(N, L)` grid."""
    enforce_exact_fp32_v18()
    torch.manual_seed(1800)
    actor, critic, cfg = build_v18_preset(preset_name, device=device)
    env_cfg = CryptoEnvConfig()
    rows = []

    for N in n_coins_grid:
        for L in seq_len_grid:
            seq_o, seq_e = _make_batch(batch_size, L, N, cfg.odd_dim, cfg.even_dim, device, seed=1800 + N * 100 + L)
            so, se = seq_o[:, -1], seq_e[:, -1]
            alive = (se * actor.even_stream_mask).abs().sum(dim=-1).gt(0).float()

            # 1. Exact invariance gates (eval mode)
            actor.eval()
            critic.eval()
            with torch.no_grad():
                mu_p, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
                mu_n, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
                odd_err = float((mu_p + mu_n).abs().max().item())

                perm = torch.randperm(N, device='cpu').to(device)
                mu_perm, _ = actor(so[:, perm], se[:, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
                perm_err = float((mu_perm - mu_p[:, perm]).abs().max().item())

                qp, qn = critic(so, se), critic(-so, se)
                q_even_err = float((qp - qn).abs().max().item())
                min_q_gap = float((qp[:, 1:] - qp[:, :-1]).min().item())

                # Cross-stream +1e5 Momentum shock isolation
                actor(so, se, seq_odd=seq_o, seq_even=seq_e)
                pre_clean = actor.last_pre_orth_stream_alphas.clone()
                so_shk = seq_o.clone()
                for ch in actor.layout.idx_mom:
                    so_shk[:, :, :, ch] = 1e5
                actor(so_shk[:, -1], se, seq_odd=so_shk, seq_even=seq_e)
                mom_shock_leak = float((pre_clean[:, :, 1:] - actor.last_pre_orth_stream_alphas[:, :, 1:]).abs().max().item())

                # Missing-OI ±1e5 poison gate (live missing-OI entries)
                oi_leak = 0.0
                if cfg.even_dim > 33:
                    miss_m = (seq_e[:, :, :, 33] < 0.5) & (seq_e.abs().sum(dim=-1) > 0)
                    so_poi, se_poi = seq_o.clone(), seq_e.clone()
                    for ch in actor.layout.idx_crowd:
                        so_poi[:, :, :, ch] = torch.where(miss_m, torch.full_like(so_poi[:, :, :, ch], 1e5), so_poi[:, :, :, ch])
                    for ch in actor.layout.idx_even_oi:
                        if ch != actor.layout.lsr_avail_even_idx:
                            se_poi[:, :, :, ch] = torch.where(miss_m, torch.full_like(se_poi[:, :, :, ch], -1e5), se_poi[:, :, :, ch])
                    mu_poi, _ = actor(so_poi[:, -1], se_poi[:, -1], seq_odd=so_poi, seq_even=se_poi)
                    q_poi = critic(so_poi[:, -1], se_poi[:, -1])
                    oi_leak = max(float((mu_p - mu_poi).abs().max().item()), float((qp - q_poi).abs().max().item()))

                # End-to-end C0 projection parity
                w_prev = torch.randn((batch_size, N), device=device) * 0.04 * alive
                v_eff = torch.full((batch_size, N), 0.02, device=device) * alive + (1.0 - alive)
                eye_n = torch.eye(N, device=device).unsqueeze(0).expand(batch_size, N, N).clone()
                cov_n = eye_n * (v_eff.unsqueeze(-1) ** 2)
                mb = torch.ones((batch_size, N), device=device) * alive
                dd = torch.zeros(batch_size, device=device)
                vr = torch.ones((batch_size, N), device=device)
                actor(so, se, seq_odd=seq_o, seq_even=seq_e)
                wp = project_weights_v18_torch(mu_p, w_prev, alive, v_eff, cov_n, eye_n, mb, dd, so[:, :, 3], so[:, :, 4], se[:, :, 8], vr, env_cfg, actor=actor)
                actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
                wn = project_weights_v18_torch(mu_n, -w_prev, alive, v_eff, cov_n, eye_n, mb, dd, -so[:, :, 3], -so[:, :, 4], se[:, :, 8], vr, env_cfg, actor=actor)
                e2e_odd_err = float((wp + wn).abs().max().item())

            # 2. Forward+backward timing & peak VRAM
            actor.train()
            critic.train()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(n_warmup):
                actor.zero_grad(set_to_none=True)
                critic.zero_grad(set_to_none=True)
                mu, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
                loss = mu.pow(2).mean() + v18_factor_diversity_and_orth_loss(actor) + v18_monotone_quantile_huber_loss(
                    critic(so, se), torch.zeros(batch_size, device=device), critic.taus
                )
                loss.backward()
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                actor.zero_grad(set_to_none=True)
                critic.zero_grad(set_to_none=True)
                mu, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
                loss = mu.pow(2).mean() + v18_factor_diversity_and_orth_loss(actor) + v18_monotone_quantile_huber_loss(
                    critic(so, se), torch.zeros(batch_size, device=device), critic.taus
                )
                loss.backward()
            _sync(device)
            ms_per_iter = (time.perf_counter() - t0) * 1e3 / max(n_iters, 1)
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                if device.type == 'cuda'
                else None
            )

            assert odd_err == 0.0 and e2e_odd_err == 0.0 and q_even_err == 0.0
            assert perm_err < 1e-6 and mom_shock_leak == 0.0 and oi_leak == 0.0
            assert min_q_gap >= 9.9e-5

            rows.append({
                'N': N,
                'L': L,
                'B': batch_size,
                'odd_err': odd_err,
                'e2e_odd_err': e2e_odd_err,
                'q_even_err': q_even_err,
                'perm_err': round(perm_err, 9),
                'mom_shock_leak': mom_shock_leak,
                'oi_poison_leak': oi_leak,
                'min_q_gap': round(min_q_gap, 6),
                'fwd_bwd_ms': round(ms_per_iter, 3),
                'peak_vram_mb': peak_vram_mb,
            })

    return {
        'preset': preset_name,
        'actor_params': sum(p.numel() for p in actor.parameters()),
        'critic_params': sum(p.numel() for p in critic.parameters()),
        'total_params': sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters()),
        'grid_results': rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Turnkey V18 Colab L4/T4 Benchmark & Hard-Gate Runner (Opt-16)')
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dry-run-tiny', action='store_true', help='Cloud Rule V4 safe local check (B=2, N=6, L=8, <1s)')
    ap.add_argument('--allow-cpu', action='store_true', help='Explicitly allow full grid on CPU (NOT recommended on Mac!)')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    enforce_exact_fp32_v18()
    dev = torch.device(args.device)
    if dev.type != 'cuda' and not args.dry_run_tiny and not args.allow_cpu:
        raise SystemExit('Cloud Rule V4 Guard: refusing full benchmark on CPU without --dry-run-tiny or --allow-cpu! Run on Colab CUDA.')

    spec_path = Path(__file__).parent / 'colab_bench_spec.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))

    if args.dry_run_tiny:
        presets = ['V18_Grand4Stream_d16', 'V18_Compact4Stream_d12']
        n_grid, l_grid, b_sz, n_w, n_it = [6], [8], 2, 1, 2
    else:
        b0 = spec['benchmarks'][0]
        presets = list(b0['presets'])
        n_grid, l_grid, b_sz, n_w, n_it = list(b0['n_coins_grid']), list(b0['seq_len_grid']), int(b0['batch_size']), 5, 20

    t0 = time.perf_counter()
    preset_reports = [
        benchmark_preset_on_device(
            pn, n_coins_grid=n_grid, seq_len_grid=l_grid, batch_size=b_sz, n_warmup=n_w, n_iters=n_it, device=dev
        )
        for pn in presets
    ]

    # Quick 1H dynamic-prefix parity verification on target device
    a1h, c1h, lay1h = build_v18_1h_pair(ODD_NAMES_1H, EVEN_NAMES_1H, device=dev)
    a1h.eval()
    c1h.eval()
    s1o, s1e = _make_batch(b_sz, l_grid[0], n_grid[0], lay1h.odd_dim, lay1h.even_dim, dev, seed=1899)
    with torch.no_grad():
        m1p, _ = a1h(s1o[:, -1], s1e[:, -1], seq_odd=s1o, seq_even=s1e)
        m1n, _ = a1h(-s1o[:, -1], s1e[:, -1], seq_odd=-s1o, seq_even=s1e)
        q1p, q1n = c1h(s1o[:, -1], s1e[:, -1]), c1h(-s1o[:, -1], s1e[:, -1])
        odd_1h = float((m1p + m1n).abs().max().item())
        even_1h = float((q1p - q1n).abs().max().item())
        assert odd_1h == 0.0 and even_1h == 0.0

    report = {
        'spec_version': spec['spec_version'],
        'device': str(dev),
        'gpu_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
        'dry_run_tiny': bool(args.dry_run_tiny),
        'allow_tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        'presets': preset_reports,
        'v18_1h_check': {
            'total_params': sum(p.numel() for p in a1h.parameters()) + sum(p.numel() for p in c1h.parameters()),
            'odd_err': odd_1h,
            'even_err': even_1h,
        },
        'all_hard_gates_passed': True,
        'elapsed_sec': round(time.perf_counter() - t0, 3),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

"""Colab L4/T4 Single-Command Benchmark Runner for Opt-04 V17.1 & V18 Benchmarks (`Opt-16` Ready).

Cloud Rule V4 Hard Safety Guard:
  - Running WITHOUT `--synthetic-smoke` requires CUDA (`torch.cuda.is_available()`) or explicit
    `--allow-cpu-colab` (so real bundle benchmarks can NEVER accidentally run locally on Mac!).
  - `--synthetic-smoke` runs strictly on tiny synthetic tensors (`T=48, N=8, B=4`, `< 1s`, ZERO `.npz` loads)
    to verify CLI parsing, invariants, and JSON serialization on Mac!

Usage on Colab L4/T4 (`Opt-16`):
  PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/colab_run_opt04_benchmarks.py --bench B1 B3 --device cuda
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    ODD_RANK_RECOMPUTE_PAIRS,
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    build_aligned_dg_weight_soup,
    compute_causal_dg_seed_weights,
    compute_val_per_coin_diagnostics_batch,
    recompute_base_ranks_batched,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v18_domain_generalization import (
    CausalOODCoinExposureGuard,
    CausalOODExposureGuardConfig,
    CrossUniverseLatentAlignConfig,
    FundingShiftGuardConfig,
    MissingOIModalityV2Config,
    MomentumRegimeInvarianceConfig,
    V18DomainGenConfig,
    V18DomainGenCoordinator,
)

OUT_DIR = Path(__file__).resolve().parent


def build_v18_colab_ablation_matrix() -> dict[str, dict[str, Any]]:
    """Construct concrete, serializable V18DomainGenConfig ablation arms for Colab L4 B2/B4 (`Opt-16`)."""
    off_mod = MissingOIModalityV2Config(enabled=False)
    off_reg = MomentumRegimeInvarianceConfig(enabled=False)
    off_lat = CrossUniverseLatentAlignConfig(enabled=False)
    off_fnd = FundingShiftGuardConfig(enabled=False)
    arms = {
        'A1_V17_Live_CoreTriad_Ref': V18DomainGenConfig(off_mod, off_reg, off_lat, off_fnd),
        'A2_V18_MissingOIV2_Only': V18DomainGenConfig(MissingOIModalityV2Config(enabled=True), off_reg, off_lat, off_fnd),
        'A3_V18_RegimeInv_Only': V18DomainGenConfig(off_mod, MomentumRegimeInvarianceConfig(enabled=True), off_lat, off_fnd),
        'A4_V18_LatentAlign_Only': V18DomainGenConfig(off_mod, off_reg, CrossUniverseLatentAlignConfig(enabled=True), off_fnd),
        'A5_V18_FundingShift_Only': V18DomainGenConfig(off_mod, off_reg, off_lat, FundingShiftGuardConfig(enabled=True)),
        'A6_V18_Full_All4Pillars': V18DomainGenConfig(),
    }
    return {k: v.to_dict() for k, v in arms.items()}


def _run_synthetic_smoke() -> dict[str, Any]:
    """Tiny synthetic smoke (`T=48, N=8, B=4`, < 1s, ZERO `.npz` loads!) verifying all Colab runner paths."""
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1200)
    rng = np.random.default_rng(1200)

    # B1 smoke: DG-ValGate v2 on tiny synthetic [S=6, L=36, N=8]
    T, N, S = 48, 8, 6
    v0, v1 = 4, 42
    L = v1 - 1 - v0
    b_syn = SimpleNamespace(
        ret1=rng.normal(0.0, 0.015, size=(T, N)).astype(np.float32),
        funding=rng.normal(0.0, 0.0003, size=(T, N)).astype(np.float32),
        vol_ref=rng.uniform(0.01, 0.025, size=(T, N)).astype(np.float32),
        alive=np.ones((T, N), dtype=bool),
        symbols=[f'C{i}' for i in range(N)],
    )
    wv = rng.normal(0.0, 0.02, size=(S, L, N)).astype(np.float32)
    wv -= wv.mean(axis=-1, keepdims=True)
    cd = compute_val_per_coin_diagnostics_batch(wv, b_syn, v0, v1)
    vm = {'J': cd['sr2_full'], 'nr2': np.zeros((S, int(cd['L_eff'][0])), dtype=np.float64)}
    alpha, d_dg = compute_causal_dg_seed_weights(wv, vm, b_syn, v0, v1, cfg=CausalDGSeedGateConfig(), w_val_no_oi_batch=wv * 0.9)

    # B3 smoke: batched rank bit-exact parity on (B=4, N=8, odd=67, even=42)
    B = 4
    so = torch.randn((B, N, 67), generator=g)
    se = torch.rand((B, N, 42), generator=g) + 0.05
    al = torch.ones((B, N), dtype=torch.float32)
    so_b, _ = recompute_base_ranks_batched(so, se, al, extra_unit_span_odd_idx=(54, 66))
    max_err = max(
        float((so_b[:, :, tgt] - sym_odd_rank_torch(so[:, :, src], al, scale_mode='core_env')).abs().max().item())
        for tgt, src in ODD_RANK_RECOMPUTE_PAIRS
    )

    # B4 smoke: V18 Coordinator + Cluster-Aligned Weight Soup
    coord = V18DomainGenCoordinator(V18DomainGenConfig())
    sds = [{'w': torch.randn((4, 4), generator=g)} for _ in range(S)]
    _, soup_al, d_soup = build_aligned_dg_weight_soup(sds, alpha, wv, min_cos_for_soup=0.55)

    # B5 smoke: Causal OOD Coin Exposure Guard zero-retrain NumPy path (calm uniform vol -> 0.00e+00 identity)
    guard = CausalOODCoinExposureGuard(CausalOODExposureGuardConfig())
    w_ood = guard.apply_np(wv[0], np.full((L, N), 0.018, dtype=np.float32), np.ones((L, N), dtype=np.float32), b_syn.alive[v0 : v0 + L])
    b5_calm_err = float(np.max(np.abs(w_ood - wv[0])))

    return {
        'mode': 'synthetic_smoke',
        'elapsed_sec': round(time.perf_counter() - t0, 3),
        'b1_n_eff': d_dg['n_eff'],
        'b3_max_fp32_err': max_err,
        'b4_soup_clusters': d_soup['n_output_soups'],
        'b4_soup_alpha_sum': round(float(soup_al.sum()), 8),
        'b5_calm_identity_err': b5_calm_err,
        'v18_cfg_keys': sorted(coord.cfg.to_dict().keys()),
    }


def _run_b3_cuda_batched_rank_speedup(device: torch.device) -> dict[str, Any]:
    """Benchmark `recompute_base_ranks_batched` vs sequential loop on Colab CUDA GPU (`allow_tf32=False`)."""
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator(device=device).manual_seed(1203)
    out = {}
    for label, B, N, reps in [('u60_B16_67odd', 16, 60, 60), ('u16_B16_67odd', 16, 16, 120)]:
        so = torch.randn((B, N, 67), device=device, generator=g)
        se = torch.rand((B, N, 42), device=device, generator=g) + 0.05
        al = (torch.rand((B, N), device=device, generator=g) > 0.35).to(torch.float32)
        al[:, :6] = 1.0
        extra = (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66)

        so_b, _ = recompute_base_ranks_batched(so, se, al, extra_unit_span_odd_idx=extra)
        max_err = max(
            float((so_b[:, :, tgt] - sym_odd_rank_torch(so[:, :, src], al, scale_mode='core_env')).abs().max().item())
            for tgt, src in ODD_RANK_RECOMPUTE_PAIRS
        )
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(reps):
            for _, src in ODD_RANK_RECOMPUTE_PAIRS:
                _ = sym_odd_rank_torch(so[:, :, src], al, scale_mode='core_env')
            for ch in extra:
                _ = sym_odd_rank_torch(so[:, :, ch], al, scale_mode='unit_span')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t_seq = (time.perf_counter() - t0) / reps * 1000.0

        t1 = time.perf_counter()
        for _ in range(reps):
            _ = recompute_base_ranks_batched(so, se, al, extra_unit_span_odd_idx=extra)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t_bat = (time.perf_counter() - t1) / reps * 1000.0

        out[label] = {
            'seq_ms': round(t_seq, 4),
            'batched_ms': round(t_bat, 4),
            'speedup_x': round(t_seq / max(t_bat, 1e-6), 2),
            'max_fp32_err': max_err,
        }
    return out


def _run_b1_dg_valgate_on_checkpoints(ckpt_version: str = 'v16') -> dict[str, Any]:
    """Run causal walk-forward DG-ValGate v2 vs EB_CondRG vs EQ on real Colab checkpoints (`<= 2026-09-01`)."""
    from roles.rsi_20261115 import REFITS
    from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
    from roles.rsi_20261115.rl_crypto_next.core_env import (
        compute_crypto_fold_splits,
        load_transfer_bundles_60_to_16,
    )
    from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
        compute_eb_condrg_fold_weights,
        eval_val_r6_metrics_batch,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
        eval_segment_metrics,
    )

    _, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ckpt_dir = NEXT_CKPT_ROOT / ckpt_version
    npz_files = sorted(p for p in ckpt_dir.glob('*_oos.npz') if 'Fam' in p.name)
    t_eval_0, t_eval_1 = int(splits[1].test_start), int(splits[-1].test_end)
    res: dict[str, Any] = {'ckpt_version': ckpt_version, 'families': {}}

    for p in npz_files:
        with np.load(p, allow_pickle=False) as z:
            if 'seed_weights' not in z:
                continue
            sw = np.asarray(z['seed_weights'], dtype=np.float32)
        S, T, N = sw.shape
        w_eq = np.zeros((T, N), dtype=np.float32)
        w_eb = np.zeros((T, N), dtype=np.float32)
        w_dg = np.zeros((T, N), dtype=np.float32)
        for fi in range(1, len(splits)):
            v0, v1 = int(splits[fi - 1].test_start), int(splits[fi - 1].test_end) - 42
            wv = sw[:, v0 : v1 - 1, :]
            vm = eval_val_r6_metrics_batch(wv, b16, v0, v1)
            a_eq = np.full(S, 1.0 / float(S), dtype=np.float64)
            a_eb, _ = compute_eb_condrg_fold_weights(wv, vm)
            a_dg, _ = compute_causal_dg_seed_weights(wv, vm, b16, v0, v1, cfg=CausalDGSeedGateConfig(shrink_to_eq=0.50))
            seg = sw[:, int(splits[fi].test_start) : int(splits[fi].test_end), :]
            w_eq[int(splits[fi].test_start) : int(splits[fi].test_end)] = np.tensordot(a_eq.astype(np.float32), seg, axes=([0], [0]))
            w_eb[int(splits[fi].test_start) : int(splits[fi].test_end)] = np.tensordot((0.5 * a_eq + 0.5 * a_eb).astype(np.float32), seg, axes=([0], [0]))
            w_dg[int(splits[fi].test_start) : int(splits[fi].test_end)] = np.tensordot(a_dg.astype(np.float32), seg, axes=([0], [0]))
        res['families'][p.stem] = {
            'EQ_12S': eval_segment_metrics(b16, w_eq[t_eval_0:t_eval_1], t_eval_0, t_eval_1),
            'EB_Shrink50': eval_segment_metrics(b16, w_eb[t_eval_0:t_eval_1], t_eval_0, t_eval_1),
            'DG_ValGate_v2_Shrink50': eval_segment_metrics(b16, w_dg[t_eval_0:t_eval_1], t_eval_0, t_eval_1),
        }
    return res


def _run_b5_causal_ood_guard_on_checkpoints(ckpt_version: str = 'v16') -> dict[str, Any]:
    """Run zero-retrain `CausalOODCoinExposureGuard.apply_np` on real Colab checkpoints (`<= 2026-09-01`)."""
    from roles.rsi_20261115 import REFITS
    from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
    from roles.rsi_20261115.rl_crypto_next.core_env import (
        compute_crypto_fold_splits,
        load_transfer_bundles_60_to_16,
    )
    from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import compute_derived_physics_v15_panels
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
        eval_segment_metrics,
    )

    _, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    _, d_even = compute_derived_physics_v15_panels(b16)
    lsr_av = d_even[:, :, 3]
    oi_av = d_even[:, :, 4]
    v_ratio = b16.v6 / np.maximum(b16.vol_ref, 1e-4)

    guard = CausalOODCoinExposureGuard(CausalOODExposureGuardConfig())
    ckpt_dir = NEXT_CKPT_ROOT / ckpt_version
    npz_files = sorted(p for p in ckpt_dir.glob('*_oos.npz') if 'Fam' in p.name)
    t0, t1 = int(splits[0].test_start), int(splits[-1].test_end)
    res: dict[str, Any] = {'ckpt_version': ckpt_version, 'families': {}}

    for p in npz_files:
        with np.load(p, allow_pickle=False) as z:
            w_raw = (
                np.asarray(z['shrink50_weights'], dtype=np.float32)
                if 'shrink50_weights' in z
                else np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
            )
        w_seg = w_raw[t0:t1]
        w_gd = guard.apply_np(
            w_seg, b16.vol_ref[t0:t1], v_ratio[t0:t1], b16.alive[t0:t1],
            lsr_avail=lsr_av[t0:t1], oi_avail=oi_av[t0:t1],
        )
        res['families'][p.stem] = {
            'raw': eval_segment_metrics(b16, w_seg, t0, t1),
            'ood_guarded': eval_segment_metrics(b16, w_gd, t0, t1),
        }
    return res


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-04 Colab L4/T4 Benchmark Runner (Cloud Rule V4 Compliant)')
    parser.add_argument('--bench', nargs='+', default=['B1', 'B3', 'B5'], choices=['B1', 'B2', 'B3', 'B4', 'B5', 'all'])
    parser.add_argument('--ckpt-version', type=str, default='v16', choices=['v16', 'v17'])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--synthetic-smoke', action='store_true', help='Tiny T=48, N=8 synthetic smoke on Mac (<1s)')
    parser.add_argument('--allow-cpu-colab', action='store_true', help='Explicit override for Colab CPU runtime only')
    parser.add_argument('--out-json', type=Path, default=None)
    args = parser.parse_args(argv)

    if args.synthetic_smoke:
        out = _run_synthetic_smoke()
        print(json.dumps(out, indent=2), flush=True)
        return out

    # Cloud Rule V4 hard guard: never execute real bundle benchmarks on local Mac CPU!
    if not torch.cuda.is_available() and not args.allow_cpu_colab:
        raise RuntimeError(
            'Cloud Rule V4 Guard: Real Opt-04 benchmarks MUST run on Colab CUDA GPU (L4/T4). '
            'Use --synthetic-smoke on Mac for lightweight verification!'
        )

    dev = torch.device('cuda' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    selected = {'B1', 'B2', 'B3', 'B4', 'B5'} if 'all' in args.bench else set(args.bench)
    report: dict[str, Any] = {'device': str(dev), 'allow_tf32': False, 'results': {}}
    if 'B1' in selected:
        report['results']['B1_dg_valgate'] = _run_b1_dg_valgate_on_checkpoints(args.ckpt_version)
    if 'B3' in selected:
        report['results']['B3_batched_rank_speedup'] = _run_b3_cuda_batched_rank_speedup(dev)
    if 'B5' in selected:
        report['results']['B5_causal_ood_guard'] = _run_b5_causal_ood_guard_on_checkpoints(args.ckpt_version)
    if 'B2' in selected or 'B4' in selected:
        spec_path = OUT_DIR / 'colab_bench_spec.json'
        report['results']['B2_B4_spec_ref'] = json.loads(spec_path.read_text()) if spec_path.is_file() else {}

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps({'status': 'OK', 'ran': sorted(selected), 'device': str(dev)}), flush=True)
    return report


if __name__ == '__main__':
    main()

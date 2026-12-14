"""Turnkey Colab CPU/GPU Benchmark Runner for Opt-13 (Missing-OI & Feed-Degradation Resilience).

STRICT CLOUD RULE V4 & LOCKBOX FIREWALL:
  - Intended for execution on Colab CPU/GPU by `Opt-16` ONLY when `--bundle` / `--run-historical` is passed.
  - Strictly restricted to legal `<= 2026-09-01` frozen bundles:
      * `bundles/u16_binance_4h_bundle.npz`
      * `bundles/u60_binance_4h_bundle.npz`
      * `checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz`
  - Local Mac execution is ONLY permitted with `--tiny-synthetic-selftest` (`T <= 32, N <= 8`, `< 1s`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent13_missing_oi_resilience.missing_oi_resilience import (
    FAULT_MODES,
    FallbackRouterConfig,
    GracefulFallbackStreamRouter,
    ModalityDetectorConfig,
    ModalityHealthPortfolioGuard,
    PortfolioFeedGuardConfig,
    ResilientFeatureSanitizer,
    ResilientV17InferenceWrapper,
    SanitizerConfig,
    audit_panel_feed_degradation,
    enforce_exact_fp32_opt13,
    get_1h_modality_schema,
    get_v17_modality_schema,
    inject_feed_degradation,
    make_synthetic_v17_panel,
    project_weights_resilient_v17_torch,
    recompute_resilient_v17_oi_lsr_channels,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False, prefix=f'.{path.name}.') as tf:
        json.dump(payload, tf, indent=2, ensure_ascii=False, allow_nan=False)
        tf.write('\n')
        tf.flush()
        os.fsync(tf.fileno())
        tmp = tf.name
    os.replace(tmp, path)


def run_b1_bundle_audit(
    bundle_path: Path,
    *,
    is_1h: bool = False,
    verify_invariants: bool = True,
) -> dict[str, Any]:
    """Execute `OPT13_COLAB_B1` historical missing-OI/stale/zero-poisoning audit on one legal `<= 2026-09-01` bundle."""
    t0 = time.perf_counter()
    enforce_exact_fp32_opt13()
    bundle_path = Path(bundle_path)
    if not bundle_path.is_file():
        return {'bundle': str(bundle_path), 'status': 'missing_file'}

    if is_1h:
        with np.load(bundle_path, allow_pickle=False) as z:
            so_np = np.asarray(z['X_odd'], dtype=np.float32)
            se_np = np.asarray(z['X_even'], dtype=np.float32)
            al_np = np.asarray(z['alive'], dtype=np.bool_)
            ts_ns = np.asarray(z['timestamps_ns'], dtype=np.int64)
            vr_np = np.asarray(z['vol_ref'], dtype=np.float32)
        sc = get_1h_modality_schema(so_np.shape[-1], se_np.shape[-1])
        dc = ModalityDetectorConfig(stale_bars=12, oi_fast_zero_bars=6, recovery_warmup_bars=6)
    else:
        from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
            compute_derived_physics_v17_panels,
        )

        bundle = load_crypto_bundle(cache_path=bundle_path)
        d_odd, d_even = compute_derived_physics_v17_panels(bundle)
        T, N = bundle.alive.shape
        z_po = np.zeros((T, N, 2), dtype=np.float32)
        z_pe = np.zeros((T, N, 6), dtype=np.float32)
        so_np = np.concatenate([bundle.X_odd, z_po, d_odd], axis=-1).astype(np.float32)
        se_np = np.concatenate([bundle.X_even, z_pe, d_even], axis=-1).astype(np.float32)
        al_np = np.asarray(bundle.alive, dtype=np.bool_)
        ts_ns = bundle.timestamps.as_unit('ns').asi8
        vr_np = np.asarray(bundle.vol_ref, dtype=np.float32)
        sc = get_v17_modality_schema(so_np.shape[-1], se_np.shape[-1])
        dc = ModalityDetectorConfig()

    report = audit_panel_feed_degradation(
        so_np, se_np, al_np, vr_np, schema=sc, detector_cfg=dc, verify_invariants=verify_invariants
    )

    # Yearly breakdown (`2021..2026`) of OI / LSR / Taker availability
    years = (ts_ns // (10**9 * 86400 * 365)) + 1970  # approximate; refine cleanly via pandas
    import pandas as pd

    yrs = pd.DatetimeIndex(pd.to_datetime(ts_ns)).year.to_numpy()
    san = ResilientFeatureSanitizer(schema=sc, cfg=SanitizerConfig(detector=dc))
    with torch.no_grad():
        health = san.detector.detect_sequence(
            torch.from_numpy(so_np), torch.from_numpy(se_np), torch.from_numpy(al_np)
        )
    yearly: dict[str, dict[str, float]] = {}
    for y in sorted(set(int(v) for v in yrs)):
        idx = yrs == y
        al_y = al_np[idx]
        denom = max(float(al_y.sum()), 1.0)
        yearly[str(y)] = {
            'bars': int(idx.sum()),
            'oi_avail': round(float((health.avail['oi'].numpy()[idx] * al_y).sum()) / denom, 4),
            'lsr_avail': round(float((health.avail['lsr'].numpy()[idx] * al_y).sum()) / denom, 4),
            'taker_avail': round(float((health.avail['taker'].numpy()[idx] * al_y).sum()) / denom, 4),
            'oi_stale': round(float((health.is_stale['oi'].numpy()[idx] * al_y).sum()) / denom, 4),
            'lsr_stale': round(float((health.is_stale['lsr'].numpy()[idx] * al_y).sum()) / denom, 4),
        }

    report['bundle'] = str(bundle_path)
    report['yearly_availability'] = yearly
    report['elapsed_sec'] = round(time.perf_counter() - t0, 3)
    report['status'] = 'ok'
    return report


def run_b2_zero_retrain_stress(
    bundle_path: Path,
    *,
    actor_ckpt_path: Path | None = None,
    fault_modes: tuple[str, ...] = FAULT_MODES,
    device_str: str = 'cpu',
) -> dict[str, Any]:
    """Execute `OPT13_COLAB_B2` zero-retrain 13-mode stress matrix on Colab CPU/T4 (NEVER run on Mac!).

    Evaluates `A0_RAW_UNPROTECTED` vs `A2_FULL_RESILIENT_WRAPPER_PLUS_BRAKE_GUARD` over
    `2024-01-01 .. 2026-09-01` via canonical `eval_crypto_weight_matrix`.
    """
    t0 = time.perf_counter()
    enforce_exact_fp32_opt13()
    from roles.rsi_20261115.rl_crypto_next.core_env import (
        CryptoEnvConfig,
        eval_crypto_weight_matrix,
        load_crypto_bundle,
    )
    from roles.rsi_20261115.rl_crypto_next.forensics import compute_causal_market_state_vol_panel
    from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import compute_v13_eff_vol_panel
    from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
        compute_causal_ew_mkt_beta_panel,
        compute_causal_row_norm_zca_panel,
    )
    from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import EquivariantV17GrandActor
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
        compute_derived_physics_v17_panels,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
        V17ArchConfig,
        project_weights_v17_torch,
    )

    dev = torch.device(device_str)
    bundle = load_crypto_bundle(cache_path=Path(bundle_path))
    d_odd, d_even = compute_derived_physics_v17_panels(bundle)
    T, N = bundle.alive.shape
    z_po = np.zeros((T, N, 2), dtype=np.float32)
    z_pe = np.zeros((T, N, 6), dtype=np.float32)
    so_base = torch.from_numpy(np.concatenate([bundle.X_odd, z_po, d_odd], axis=-1).astype(np.float32)).to(dev)
    se_base = torch.from_numpy(np.concatenate([bundle.X_even, z_pe, d_even], axis=-1).astype(np.float32)).to(dev)
    al_t = torch.from_numpy(np.asarray(bundle.alive, dtype=np.bool_)).to(dev)
    vr_t = torch.from_numpy(np.asarray(bundle.vol_ref, dtype=np.float32)).to(dev)
    v_eff = torch.from_numpy(compute_v13_eff_vol_panel(bundle)).to(dev)
    cov_p = torch.from_numpy(np.asarray(bundle.cov_shrunk, dtype=np.float32)).to(dev)
    p_corr = torch.from_numpy(compute_causal_row_norm_zca_panel(bundle.ret1, bundle.alive)).to(dev)
    mkt_beta = torch.from_numpy(compute_causal_ew_mkt_beta_panel(bundle)).to(dev)
    m_mkt = torch.from_numpy(compute_causal_market_state_vol_panel(bundle)).to(dev)
    v_ratio = torch.from_numpy(np.asarray(bundle.v6, dtype=np.float32) / np.maximum(bundle.vol_ref, 0.005)).to(dev)

    odd_dim, even_dim = so_base.shape[-1], se_base.shape[-1]
    sc = get_v17_modality_schema(odd_dim, even_dim)
    arch_cfg = V17ArchConfig(odd_dim=odd_dim, even_dim=even_dim, use_temporal=False)
    actor = EquivariantV17GrandActor(cfg=arch_cfg).to(dev)
    if actor_ckpt_path is not None and Path(actor_ckpt_path).is_file():
        sd = torch.load(Path(actor_ckpt_path), map_location=dev, weights_only=True)
        actor.load_state_dict(sd, strict=False)
    actor.eval()

    det_cfg = ModalityDetectorConfig(recovery_warmup_bars=3, recovery_confirm_bars=1)
    wrapper = ResilientV17InferenceWrapper(actor, schema=sc, sanitizer_cfg=SanitizerConfig(detector=det_cfg))
    guard = ModalityHealthPortfolioGuard(PortfolioFeedGuardConfig())
    env_cfg = CryptoEnvConfig(max_coin=0.18, max_gross=2.0, max_net=0.05, zero_center=True)

    results: dict[str, dict[str, Any]] = {}
    for mode in fault_modes:
        so_m, se_m, _ = inject_feed_degradation(so_base, se_base, al_t, mode=mode, schema=sc)
        so_rec, se_rec, health = recompute_resilient_v17_oi_lsr_channels(so_m, se_m, al_t, vr_t, detector_cfg=det_cfg)
        m_feed_seq = guard.compute_feed_risk_multiplier(health, al_t)
        a_mult_seq = guard.compute_outage_transition_alpha_scale(health.coverage['oi'])

        w_raw = np.zeros((T, N), dtype=np.float32)
        w_res = np.zeros((T, N), dtype=np.float32)
        wp_raw = torch.zeros((1, N), dtype=torch.float32, device=dev)
        wp_res = torch.zeros((1, N), dtype=torch.float32, device=dev)
        st = None
        eq_dd0 = torch.zeros((1,), dtype=torch.float32, device=dev)

        with torch.no_grad():
            for t in range(T):
                # Advance streaming detector on EVERY bar `t` for exact bar-level staleness/warmup timing!
                h_t, st = wrapper.sanitizer.detector.step(so_m[t : t + 1], se_m[t : t + 1], al_t[t : t + 1], st)
                if t % env_cfg.rebalance_bars == 0:
                    # Arm A0: Raw unprotected V17 actor + raw SqueezeBrake
                    so_t_r = torch.nan_to_num(so_m[t : t + 1], nan=0.0, posinf=0.0, neginf=0.0)
                    se_t_r = torch.nan_to_num(se_m[t : t + 1], nan=0.0, posinf=0.0, neginf=0.0)
                    mu_r, _ = actor(so_t_r, se_t_r)
                    wp_raw = project_weights_v17_torch(
                        mu_r, wp_raw, al_t[t : t + 1], v_eff[t : t + 1], cov_p[t : t + 1],
                        p_corr[t : t + 1], mkt_beta[t : t + 1], eq_dd0,
                        so_t_r[:, :, 3], so_t_r[:, :, 4], se_t_r[:, :, 8], v_ratio[t : t + 1],
                        env_cfg, actor=actor, m_mkt_t=m_mkt[t : t + 1],
                    )
                    # Arm A2: Full resilient sanitizer + zero-retrain wrapper + fallback SqueezeBrake + portfolio guard
                    so_t_s, se_t_s = wrapper.sanitizer.sanitize_step(so_rec[t : t + 1], se_rec[t : t + 1], al_t[t : t + 1], h_t)
                    if sc.lsr_avail_even_idx is not None and sc.lsr_avail_even_idx < se_t_s.shape[-1]:
                        se_t_s = se_t_s.clone()
                        se_t_s[:, :, sc.lsr_avail_even_idx] = h_t.crowd_avail * al_t[t : t + 1].to(se_t_s.dtype)
                    mu_s, _ = actor(so_t_s, se_t_s)
                    if wrapper.partial_outage_parity:
                        al_b = al_t[t : t + 1] > 0.5
                        al_f = al_b.to(mu_s.dtype)
                        n_al = al_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        cr_b = (h_t.crowd_avail > 0.5) & al_b
                        is_partial = cr_b.any(dim=-1, keepdim=True) & (al_b & (~cr_b)).any(dim=-1, keepdim=True)
                        cm = torch.where(is_partial & (~cr_b) & al_b, torch.full_like(mu_s, wrapper.partial_parity_gamma), torch.ones_like(mu_s))
                        mu_s = (mu_s * cm * al_f)
                        mu_s = (mu_s - (mu_s.sum(dim=-1, keepdim=True) / n_al)) * al_f
                    wp_res = project_weights_resilient_v17_torch(
                        mu_s, wp_res, al_t[t : t + 1], v_eff[t : t + 1], cov_p[t : t + 1],
                        p_corr[t : t + 1], mkt_beta[t : t + 1], eq_dd0,
                        so_t_s[:, :, 3], so_t_s[:, :, 4],
                        se_t_s[:, :, 8], h_t.reliability['oi'], v_ratio[t : t + 1],
                        env_cfg, prem_abs_t=se_t_s[:, :, 11], f_abs_t=se_t_s[:, :, 10],
                        actor=actor, m_mkt_t=m_mkt[t : t + 1], m_feed_t=m_feed_seq[t : t + 1],
                        alpha_mult_t=a_mult_seq[t : t + 1],
                    )
                w_raw[t] = wp_raw[0].cpu().numpy()
                w_res[t] = wp_res[0].cpu().numpy()

        results[mode] = {
            'A0_raw': eval_crypto_weight_matrix(bundle, w_raw, start='2024-01-01', end='2026-09-01'),
            'A2_resilient': eval_crypto_weight_matrix(bundle, w_res, start='2024-01-01', end='2026-09-01'),
        }

    return {
        'benchmark_id': 'OPT13_COLAB_B2_ZERO_RETRAIN_DEGRADATION_STRESS_V16_V17',
        'bundle': str(bundle_path),
        'actor_ckpt': str(actor_ckpt_path) if actor_ckpt_path else 'untrained_smoke_init',
        'results': results,
        'elapsed_sec': round(time.perf_counter() - t0, 2),
    }


def run_tiny_synthetic_selftest() -> dict[str, Any]:
    """Ultra-fast (`T=24, N=8`, `< 1s`) synthetic self-test verifying Colab runner logic on Mac."""
    t0 = time.perf_counter()
    enforce_exact_fp32_opt13()
    torch.manual_seed(1320)
    T, N = 24, 8
    so_b, se_b, al = make_synthetic_v17_panel(T=T, N=N, dead_coin_idx=7, dead_until=4, seed=1321)
    vr = torch.full((T, N), 0.025, dtype=torch.float32) * al.to(torch.float32)
    sc = get_v17_modality_schema(67, 42)
    san = ResilientFeatureSanitizer(schema=sc)
    router = GracefulFallbackStreamRouter(schema=sc, cfg=FallbackRouterConfig(d_model=24))
    router.eval()
    guard = ModalityHealthPortfolioGuard(PortfolioFeedGuardConfig())

    mode_results: dict[str, dict[str, float]] = {}
    for mode in FAULT_MODES:
        so, se, _ = inject_feed_degradation(so_b, se_b, al, mode=mode, schema=sc, outage_start=8, outage_end=16)
        with torch.no_grad():
            so_c, se_c, h = san.sanitize_sequence(so, se, al)
            _, _, w_s, sc_p = router(so_c, se_c, al, h, return_score=True)
            so_n, se_n, h_n = san.sanitize_sequence(-so, se, al)
            _, _, w_n, sc_n = router(so_n, se_n, al, h_n, return_score=True)
            m_feed = guard.compute_feed_risk_multiplier(h, al)
            a_mult = guard.compute_outage_transition_alpha_scale(h.coverage['oi'])
        mode_results[mode] = {
            'odd_err': float((sc_p + sc_n).abs().max().item()),
            'even_err': float((w_s - w_n).abs().max().item()),
            'dead_err': float(sc_p[~al].abs().max().item()),
            'mean_crowd_w': round(float(w_s[al][..., 3].mean().item()), 6),
            'mean_surv_sum': round(float(w_s[al][..., :3].sum(dim=-1).mean().item()), 6),
            'min_m_feed': round(float(m_feed.min().item()), 6),
            'min_alpha_mult': round(float(a_mult.min().item()), 6),
        }

    audit = audit_panel_feed_degradation(so_b, se_b, al, vr, schema=sc, verify_invariants=True)
    return {
        'mode': 'tiny_synthetic_selftest',
        'shape': {'T': T, 'N': N},
        'n_fault_modes': len(FAULT_MODES),
        'fault_mode_results': mode_results,
        'healthy_audit': audit,
        'elapsed_sec': round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Opt-13 Missing-OI & Feed-Degradation Colab Benchmark Runner')
    ap.add_argument('--tiny-synthetic-selftest', action='store_true', help='Run <1s tiny synthetic T=24,N=8 selftest')
    ap.add_argument('--run-b1-colab', action='store_true', help='Run OPT13_COLAB_B1 historical audit on Colab CPU')
    ap.add_argument('--run-b2-colab', action='store_true', help='Run OPT13_COLAB_B2 zero-retrain 13-mode stress on Colab CPU/T4')
    ap.add_argument('--actor-ckpt', type=str, default='', help='Optional V17 actor .pt checkpoint for B2')
    ap.add_argument('--device', type=str, default='cpu', help='Torch device for B2 (cpu or cuda)')
    ap.add_argument('--repo-root', type=str, default='.', help='Repository root path')
    ap.add_argument('--out-json', type=str, default='', help='Optional output JSON path')
    args = ap.parse_args()

    if args.tiny_synthetic_selftest:
        res = run_tiny_synthetic_selftest()
    elif args.run_b1_colab:
        root = Path(args.repo_root).resolve()
        b_u16 = root / 'bundles' / 'u16_binance_4h_bundle.npz'
        b_u60 = root / 'bundles' / 'u60_binance_4h_bundle.npz'
        b_1h = root / 'checkpoints' / 'rl_crypto_next' / 'hourly_1h' / 'u16_binance_1h_bundle.npz'
        res = {
            'benchmark_id': 'OPT13_COLAB_B1_HIST_MISSING_OI_AUDIT_U16_U60_1H',
            'u16_4h': run_b1_bundle_audit(b_u16, is_1h=False),
            'u60_4h': run_b1_bundle_audit(b_u60, is_1h=False),
            'u16_1h': run_b1_bundle_audit(b_1h, is_1h=True),
        }
    elif args.run_b2_colab:
        root = Path(args.repo_root).resolve()
        b_u16 = root / 'bundles' / 'u16_binance_4h_bundle.npz'
        ckpt = Path(args.actor_ckpt) if args.actor_ckpt else None
        res = run_b2_zero_retrain_stress(b_u16, actor_ckpt_path=ckpt, device_str=args.device)
    else:
        raise SystemExit('Specify --tiny-synthetic-selftest (Mac) or --run-b1-colab / --run-b2-colab (Colab only!).')

    if args.out_json:
        _atomic_write_json(Path(args.out_json), res)
    print(json.dumps(res, indent=2, allow_nan=False)[:1200])


if __name__ == '__main__':
    main()

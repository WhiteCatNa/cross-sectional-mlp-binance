"""Colab-CPU Execution Benchmark Runner for Opt-08 V18 Scale-Adaptive Execution Layer (Opt-16 Dispatch).

CLOUD RULE V4:
- Intended to run full `u16` & `u44`/`u60` historical benchmarks ONLY on Google Colab CPU via `Opt-16`.
- Local Mac testing MUST use `--synthetic-smoke` ONLY (`T4=24, T1=96, N=8`, < 1s).

Usage on Colab CPU (Opt-16):
    PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/run_v18_colab_bench.py \\
        --spec roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/colab_bench_spec.json \\
        --output roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/V18_COLAB_BENCH_REPORT.json

Local Mac Smoke Test (< 1s, synthetic tensors ONLY):
    PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/run_v18_colab_bench.py --synthetic-smoke
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
    V18AdaptiveExecConfig,
    apply_v18_causal_4h_throttle,
    compute_dual_clock_metrics,
    make_v18_1h_opt10_callable,
    make_v18_4h_opt10_callable,
    map_4h_qvol_to_1h_causal_v18,
    resolve_causal_4h_quote_vol,
    run_v18_pure_exec_pipeline,
    upsample_4h_to_1h_causal_v18,
)


def _run_synthetic_smoke() -> dict[str, Any]:
    """Ultra-lightweight (<1s) synthetic verification of the entire benchmark & JSON schema on Mac."""
    t0 = time.time()
    rng = np.random.default_rng(20260808)
    T4, N = 24, 8
    ts_4h = pd.date_range('2024-01-01 00:00:00', periods=T4, freq='4h')
    ts_1h = pd.date_range('2024-01-01 00:00:00', periods=T4 * 4, freq='1h')
    al4 = np.ones((T4, N), dtype=bool)
    al1 = np.ones((T4 * 4, N), dtype=bool)
    base_liq = np.array([200e6, 150e6, 3e6, 2e6, 1.5e6, 1.2e6, 0.8e6, 0.6e6], dtype=np.float64)
    qv4 = base_liq[None, :] * np.exp(rng.normal(0.0, 0.25, size=(T4, N)))
    vr4 = np.clip(0.02 + np.abs(rng.normal(0.0, 0.01, size=(T4, N))), 0.005, 0.12)
    vr1 = np.repeat(vr4 * 0.5, 4, axis=0)
    w4 = np.clip(rng.normal(0.0, 0.08, size=(T4, N)), -0.18, 0.18).astype(np.float32)
    w4[:2] = 0.0
    cf1 = rng.normal(0.0, 0.30, size=(T4 * 4, N)).astype(np.float32)
    r1 = rng.normal(0.0005, 0.008, size=(T4 * 4, N)).astype(np.float32)
    f1 = rng.normal(0.0, 0.0001, size=(T4 * 4, N)).astype(np.float32)

    stage_reports: dict[str, Any] = {}
    for aum in (5e6, 25e6, 100e6):
        cfg = V18AdaptiveExecConfig(target_aum_usd=aum)
        stages = run_v18_pure_exec_pipeline(w4, al4, vr4, qv4, ts_4h, al1, ts_1h, cf1, cfg)
        v1 = map_4h_qvol_to_1h_causal_v18(qv4, al4, ts_4h, ts_1h, span=cfg.qvol_ewma_span, floor_4h=cfg.qvol_floor_4h)
        w1 = stages['w1_stage4_twap_pov']
        active = np.sum(np.abs(w1), axis=1) > 1e-9
        first_act = int(np.flatnonzero(active)[0])
        dw = np.abs(w1[first_act + 1:] - w1[first_act:-1])
        maxp = float(np.max((aum * dw) / v1[first_act + 1:]) * 100.0)
        assert maxp <= 100.05, f'Synthetic smoke MaxP violation: {maxp}%'
        stage_reports[f'aum_{int(aum // 1e6)}M'] = {
            'max_1h_part_pct': round(maxp, 2),
            'stage2_step_hold': compute_dual_clock_metrics(stages['w1_stage2_step_hold'], r1, f1, vr1, ts_1h),
            'stage3_prefund': compute_dual_clock_metrics(stages['w1_stage3_prefund'], r1, f1, vr1, ts_1h),
            'stage4_twap_pov': compute_dual_clock_metrics(w1, r1, f1, vr1, ts_1h),
        }

    return {
        'mode': 'synthetic_smoke',
        'elapsed_sec': round(time.time() - t0, 3),
        'shape': {'T4': T4, 'T1': T4 * 4, 'N': N},
        'results': stage_reports,
        'status': 'OK',
    }


def _load_any_4h(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for k in ('weights_4h', 'weights', 'val_gated_weights'):
            if k in z:
                return np.asarray(z[k], dtype=np.float32)
        raise KeyError(f'No 4h weights in {path}: {list(z.keys())}')


def run_colab_spec(spec_path: Path, output_path: Path) -> dict[str, Any]:
    """Execute full historical V18 benchmark specification on Google Colab CPU (Opt-16)."""
    from roles.rsi_20261115.causal_data import atomic_json_write
    from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
    from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
        ModeAV2Config,
        apply_1h_flash_crash_brake,
        compute_causal_market_1h_shock,
        compute_causal_market_vol_ratio,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
        LOCKED_UNIFORM_R3_CFG,
        apply_causal_trade_throttle,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
        eval_binance_vip_fee_tiers,
        simulate_api_blackout_stress,
        simulate_partial_fill_and_min_notional,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.stress_microstructure import (
        eval_crash_liquidity_drought_stress,
        eval_funding_shock_stress,
        eval_subhour_latency_curve,
        eval_vol_regime_spread_widening,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
        eval_1h_metaorder_aum_capacity,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.u60_exec_audit import (
        audit_u60_vs_u16_liquidity_structure,
        build_causal_4law_factor_weights,
        eval_4h_aum_capacity_and_ceiling,
    )

    t0 = time.time()
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    repo_root = Path(__file__).resolve().parents[5]
    start = spec['evaluation_window']['start']
    end = spec['evaluation_window']['end']

    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    b60 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz')
    qv16, qv16_src = resolve_causal_4h_quote_vol(b16)
    qv60, qv60_src = resolve_causal_4h_quote_vol(b60)
    qv_sources: dict[str, str] = {'u16': qv16_src, 'u60': qv60_src}

    odd_idx = {n: i for i, n in enumerate(b1.odd_names)}
    cf1 = np.asarray(b1.X_odd[:, :, odd_idx['c_fund_last']], dtype=np.float32)
    mvr_1h = compute_causal_market_vol_ratio(b1, agg='median')
    z1_1h = compute_causal_market_1h_shock(b1, agg='median')
    v22 = ModeAV2Config()

    def _opt02_v22_brake(w1_in: np.ndarray) -> np.ndarray:
        return apply_1h_flash_crash_brake(
            b1, w1_in,
            vol_agg=v22.vol_agg, vol_thresh=v22.vol_thresh, vol_span=v22.vol_span, brake_strength=v22.brake_strength,
            z1_thresh=v22.z1_thresh, z1_span=v22.z1_span, z1_strength=v22.z1_strength,
            sq_thresh=v22.sq_thresh, sq_span=v22.sq_span, sq_strength=v22.sq_strength,
            id168_thresh=v22.id168_thresh, id168_span=v22.id168_span, id168_strength=v22.id168_strength,
            id168_gate_4h=v22.id168_gate_4h, cut_hysteresis=v22.cut_hysteresis, ema_cover=v22.ema_cover,
            cooldown_hours=v22.cooldown_hours, recover_cadence_hours=v22.recover_cadence_hours,
            recover_step=v22.recover_step, min_exposure_floor=v22.min_exposure_floor,
            gross_preserve=0.0, market_vol_ratio=mvr_1h, market_1h_shock=z1_1h,
        )

    # Job 1: u16 Dual-Clock Matrix (Pure V18 Exec vs QuadStack V18 + Opt-02 v2.2)
    job1_out: dict[str, Any] = {}
    for model_cfg in spec['jobs']['u16_dual_clock_matrix']['models']:
        mname = model_cfg['name']
        mpath = repo_root / model_cfg['rel_path']
        if not mpath.is_file():
            job1_out[mname] = {'skipped': f'missing {mpath}'}
            continue
        w4 = _load_any_4h(mpath)
        job1_out[mname] = {}
        model_aums = model_cfg.get('target_aum_usd_m', spec['jobs']['u16_dual_clock_matrix']['target_aum_usd_m'])
        for aum_m in model_aums:
            cfg = V18AdaptiveExecConfig(target_aum_usd=float(aum_m) * 1e6)
            for stack_lbl, ext_fn in [('pure_opt08_v18', None), ('quad_opt08_v18_plus_opt02_v22', _opt02_v22_brake)]:
                stages = run_v18_pure_exec_pipeline(
                    w4, b16.alive, b16.vol_ref, qv16, b16.timestamps,
                    b1.alive, b1.timestamps, cf1, cfg, external_1h_brake_fn=ext_fn,
                )
                w1_fin = stages['w1_stage4_twap_pov']
                cap = eval_1h_metaorder_aum_capacity(
                    b16, b1, qv16, w1_fin, aum_grid=(5e6, 2.5e7, 1e8, 2e8), start=start, end=end
                )
                job1_out[mname][f'{stack_lbl}__aum{int(aum_m)}M'] = {
                    'stage_attribution': {
                        k: compute_dual_clock_metrics(stages[k], b1.ret1, b1.funding, b1.vol_ref, b1.timestamps, start=start, end=end)
                        for k in ('w1_stage2_step_hold', 'w1_stage2b_ext_brake', 'w1_stage3_prefund', 'w1_stage4_twap_pov')
                    },
                    'capacity_split_ac': cap['metaorder_split_ac'],
                    'capacity_bar_ac': cap['bar_level_ac'],
                }

    # Job 2: u44/u60 Scale-Adaptive Cross-Universe Midcap vs Legacy $25M Audit
    job2_out: dict[str, Any] = {
        'liquidity_structure': audit_u60_vs_u16_liquidity_structure(b16, qv16, b60, qv60, start=start, end=end),
        'benchmarks': {},
    }
    # Support dedicated u44 bundle if present on Colab alongside causal $2M/4h filter on u60!
    u44_bundle_path = BUNDLE_CACHE_DIR / 'u44_binance_4h_bundle.npz'
    if u44_bundle_path.is_file():
        b44 = load_crypto_bundle(cache_path=u44_bundle_path)
        qv44, qv44_src = resolve_causal_4h_quote_vol(b44)
        qv_sources['u44_dedicated'] = qv44_src
        u_targets = [('u60_all60', b60, qv60, 0.0), ('u44_liq2m_from_u60', b60, qv60, 2e6), ('u44_dedicated', b44, qv44, 0.0)]
    else:
        u_targets = [('u60_all60', b60, qv60, 0.0), ('u44_liq2m_from_u60', b60, qv60, 2e6)]

    for u_lbl, ub, uqv, liq_floor in u_targets:
        w_raw = build_causal_4law_factor_weights(ub, quote_vol_4h=uqv, liq_floor_4h_usd=liq_floor, start=start, end=end)
        w_leg = apply_causal_trade_throttle(ub, w_raw, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=uqv)
        job2_out['benchmarks'][f'{u_lbl}__raw'] = eval_4h_aum_capacity_and_ceiling(ub, uqv, w_raw, start=start, end=end)
        job2_out['benchmarks'][f'{u_lbl}__legacy_hardcoded25m'] = eval_4h_aum_capacity_and_ceiling(ub, uqv, w_leg, start=start, end=end)
        for aum_m in spec['jobs']['u44_u60_scale_adaptive_audit']['target_aum_usd_m']:
            cfg = V18AdaptiveExecConfig(target_aum_usd=float(aum_m) * 1e6)
            w_v18 = apply_v18_causal_4h_throttle(w_raw, ub.alive, ub.vol_ref, uqv, cfg)
            job2_out['benchmarks'][f'{u_lbl}__v18_adaptive_{int(aum_m)}M'] = eval_4h_aum_capacity_and_ceiling(
                ub, uqv, w_v18, start=start, end=end
            )

    # Job 3: 3x3 Scale-Adaptive Plateau Audit + Dual-Clock Extreme Microstructure Stress
    job3_cfg = spec['jobs']['v18_plateau_and_dual_clock_stress']
    plateau_rows: list[dict[str, Any]] = []
    w60_u44 = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=2e6, start=start, end=end)
    for spf in job3_cfg['soft_part_frac_grid']:
        for msf in job3_cfg['midcap_step_floor_frac_grid']:
            pcfg = V18AdaptiveExecConfig(target_aum_usd=25e6, soft_part_frac=float(spf), midcap_step_floor_frac=float(msf))
            w_p = apply_v18_causal_4h_throttle(w60_u44, b60.alive, b60.vol_ref, qv60, pcfg)
            cap_p = eval_4h_aum_capacity_and_ceiling(b60, qv60, w_p, aum_grid=(5e6, 2.5e7, 1e8), start=start, end=end)
            plateau_rows.append({
                'soft_part_frac': float(spf),
                'midcap_step_floor_frac': float(msf),
                'sr_1x_4h': cap_p['sr_1x'],
                'sr_2x_4h': cap_p['sr_2x'],
                'sr_25m': cap_p['aum_curve']['$25M']['sr_4h'],
                'alive_max_part_25m_pct': cap_p['aum_curve']['$25M']['max_4h_part_alive_pct'],
            })

    stress_model_rel = job3_cfg['stress_model_rel_path']
    stress_out: dict[str, Any] = {}
    w4_s_cached: np.ndarray | None = None
    w1_s_cached: np.ndarray | None = None
    if (repo_root / stress_model_rel).is_file():
        w4_s_cached = _load_any_4h(repo_root / stress_model_rel)
        cfg100 = V18AdaptiveExecConfig(target_aum_usd=100e6)
        st_v18 = run_v18_pure_exec_pipeline(
            w4_s_cached, b16.alive, b16.vol_ref, qv16, b16.timestamps,
            b1.alive, b1.timestamps, cf1, cfg100, external_1h_brake_fn=_opt02_v22_brake,
        )
        w1_s_cached = st_v18['w1_stage4_twap_pov']
        stress_out = {
            'dual_clock_summary': compute_dual_clock_metrics(w1_s_cached, b1.ret1, b1.funding, b1.vol_ref, b1.timestamps, start=start, end=end),
            'funding_shock': eval_funding_shock_stress(b1, w1_s_cached, start=start, end=end),
            'vol_spread_widening': eval_vol_regime_spread_widening(b1, w1_s_cached, start=start, end=end),
            'subhour_latency': eval_subhour_latency_curve(b1, w1_s_cached, start=start, end=end),
            'crash_3x_liquidity_drought': eval_crash_liquidity_drought_stress(b16, b1, qv16, w1_s_cached, start=start, end=end),
        }

    job3_out = {
        'u44_3x3_scale_adaptive_plateau': plateau_rows,
        'u16_extreme_microstructure_stress': stress_out,
    }

    # Job 4: Live Binance Operational Audit (VIP0-VIP3 / Outages / Min-Notional) + Real-Data Opt-10 Callable Cert
    job4_out: dict[str, Any] = {}
    if w4_s_cached is not None and w1_s_cached is not None:
        from types import SimpleNamespace

        w4_s = w4_s_cached
        w1_j4 = w1_s_cached
        cfg100 = V18AdaptiveExecConfig(target_aum_usd=100e6)
        job4_out['binance_operational_audit'] = {
            'vip_fee_tiers': eval_binance_vip_fee_tiers(b1, w1_j4, start=start, end=end),
            'api_blackout_stress': simulate_api_blackout_stress(b1, w1_j4, n_mc=100, start=start, end=end),
            'partial_fill_and_min_notional': simulate_partial_fill_and_min_notional(b1, w1_j4, start=start, end=end),
        }

        # Real-data Opt-10 v2.0 live-callable certification on a recent 40-day slice (T4=240, T1=960)
        sl4_end = min(b16.alive.shape[0], 10000)
        sl4_beg = max(0, sl4_end - 240)
        ts4_sl = b16.timestamps[sl4_beg:sl4_end]
        m1_sl = (b1.timestamps >= ts4_sl[0]) & (b1.timestamps <= ts4_sl[-1] + pd.Timedelta(hours=3))
        b4_sl = SimpleNamespace(
            symbols=list(b16.symbols), alive=b16.alive[sl4_beg:sl4_end],
            vol_ref=b16.vol_ref[sl4_beg:sl4_end], X_even=b16.X_even[sl4_beg:sl4_end], timestamps=ts4_sl,
        )
        b1_sl = SimpleNamespace(
            symbols=list(b1.symbols), alive=b1.alive[m1_sl], timestamps=b1.timestamps[m1_sl],
            odd_names=list(b1.odd_names), X_odd=b1.X_odd[m1_sl],
        )
        qv4_sl = qv16[sl4_beg:sl4_end]
        w4_sl = w4_s[sl4_beg:sl4_end]

        fn4 = make_v18_4h_opt10_callable(qv4_sl, b4_sl.symbols, cfg100)
        fn1 = make_v18_1h_opt10_callable(b4_sl, qv4_sl, cfg100)
        w4_a = fn4(b4_sl, w4_sl)
        w4_f = fn4(b4_sl, (-w4_sl).astype(np.float32))
        w4_half = fn4(b4_sl, w4_sl[:120])

        w1_in_sl = upsample_4h_to_1h_causal_v18(w4_a, ts4_sl, b1_sl.timestamps)
        w1_a = fn1(b1_sl, w1_in_sl)
        b1_sl_flip = SimpleNamespace(
            symbols=b1_sl.symbols, alive=b1_sl.alive, timestamps=b1_sl.timestamps,
            odd_names=b1_sl.odd_names, X_odd=(-b1_sl.X_odd).astype(np.float32),
        )
        w1_f = fn1(b1_sl_flip, (-w1_in_sl).astype(np.float32))

        perm = np.arange(len(b1_sl.symbols), dtype=np.int64)[::-1].copy()
        inv = np.argsort(perm)
        b1_sl_perm = SimpleNamespace(
            symbols=[b1_sl.symbols[i] for i in perm], alive=b1_sl.alive[:, perm],
            timestamps=b1_sl.timestamps, odd_names=b1_sl.odd_names, X_odd=b1_sl.X_odd[:, perm, :],
        )
        w1_p = fn1(b1_sl_perm, w1_in_sl[:, perm])

        job4_out['opt10_live_callable_cert'] = {
            'slice_T4': int(w4_sl.shape[0]),
            'slice_T1': int(w1_in_sl.shape[0]),
            'stage4h_odd_diff': float(np.max(np.abs(w4_a + w4_f))),
            'stage4h_prefix_causality_diff': float(np.max(np.abs(w4_a[:120] - w4_half))),
            'stage1h_odd_diff': float(np.max(np.abs(w1_a + w1_f))),
            'stage1h_perm_diff': float(np.max(np.abs(w1_a - w1_p[:, inv]))),
            'stage1h_max_abs_net': round(float(np.max(np.abs(np.sum(w1_a.astype(np.float64), axis=1)))), 6),
        }

    report = {
        'agent': 'Opt-08',
        'version': 'v18_adaptive_exec',
        'elapsed_sec': round(time.time() - t0, 2),
        'spec_path': str(spec_path),
        'quote_vol_sources': qv_sources,
        'job1_u16_dual_clock_matrix': job1_out,
        'job2_u44_u60_scale_adaptive_audit': job2_out,
        'job3_plateau_and_stress': job3_out,
        'job4_live_operational_and_opt10_cert': job4_out,
    }
    atomic_json_write(output_path, report)
    return report


def verify_colab_report(report: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Evaluate every acceptance assertion in `colab_bench_spec.json` against a produced Colab report."""
    checks: list[dict[str, Any]] = []
    all_ok = True
    for i, expr in enumerate(spec.get('acceptance_assertions', [])):
        try:
            ok = bool(eval(expr, {'__builtins__': {'all': all, 'any': any, 'len': len, 'isinstance': isinstance, 'dict': dict, 'list': list, 'float': float, 'int': int}}, {'report': report}))
            err = None
        except Exception as exc:
            ok = False
            err = f'{type(exc).__name__}: {exc}'
        all_ok = all_ok and ok
        checks.append({'index': i, 'ok': ok, 'expr': expr, 'error': err})
    return {'all_passed': all_ok, 'n_passed': sum(1 for c in checks if c['ok']), 'n_total': len(checks), 'checks': checks}


def main() -> None:
    ap = argparse.ArgumentParser(description='Opt-08 V18 Adaptive Execution Colab CPU Benchmark Runner')
    ap.add_argument('--synthetic-smoke', action='store_true', help='Run tiny synthetic smoke test (<1s, Mac-safe)')
    ap.add_argument('--verify-report', type=Path, default=None, help='Verify an existing V18_COLAB_BENCH_REPORT.json against spec assertions')
    ap.add_argument('--spec', type=Path, default=Path(__file__).with_name('colab_bench_spec.json'))
    ap.add_argument('--output', type=Path, default=Path(__file__).with_name('V18_COLAB_BENCH_REPORT.json'))
    args = ap.parse_args()
    if args.synthetic_smoke:
        res = _run_synthetic_smoke()
        print(json.dumps(res, indent=2))
        return
    if args.verify_report is not None:
        rep = json.loads(args.verify_report.read_text(encoding='utf-8'))
        spec = json.loads(args.spec.read_text(encoding='utf-8'))
        ver = verify_colab_report(rep, spec)
        print(json.dumps(ver, indent=2))
        if not ver['all_passed']:
            raise SystemExit(1)
        return
    rep = run_colab_spec(args.spec, args.output)
    print(f'[Opt-08 V18 Colab Bench] Done in {rep["elapsed_sec"]}s -> {args.output}')


if __name__ == '__main__':
    main()

"""Opt-12 Colab CPU Benchmark Runner for Momentum-Crash & Factor-Rotation Shield (Round 2).

STRICT CLOUD RULE V4 INTERLOCK:
  - Refuses to load historical `.npz` bundles on local Mac unless `OPTLAB_REMOTE_COLAB=1`
    is set in the environment (injected automatically by Opt-16 inside Colab CPU).
  - Supports `--synthetic-smoke` (T=64, N=8, < 0.5s) for lightweight local CLI verification.
  - Enforces strict <= 2026-09-01 bundle ceiling on every loaded dataset.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.momentum_crash_shield import (
    CH_ODD_F42,
    CH_ODD_IDIO42,
    CH_ODD_MOM42,
    CH_ODD_MOM126,
    CH_ODD_PREM_E42,
    DEFAULT_BENCH_PRESETS,
    MomentumCrashShieldConfig,
    apply_momentum_crash_pillar_rotation,
    apply_momentum_crash_shield_causal,
    apply_momentum_crash_shield_single,
    compute_momentum_crash_hazard_panel,
    project_c0_heavy_side_shield_np,
    summarize_shield_attribution,
)

MAX_ALLOWED_DATE_ISO = '2026-09-01'
OOS_START_ISO = '2024-01-01'


def _atomic_write_json_sha(path: Path, payload: dict[str, Any]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=False, default=str) + '\n').encode('utf-8')
    digest = hashlib.sha256(raw).hexdigest()
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    sha_p = path.with_name(f'{path.name}.sha256')
    tmp_s = sha_p.with_name(f'.{sha_p.name}.tmp.{os.getpid()}')
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
        tmp_s.write_text(f'{digest}  {path.name}\n', encoding='utf-8')
        os.replace(tmp_s, sha_p)
    finally:
        tmp.unlink(missing_ok=True)
        tmp_s.unlink(missing_ok=True)
    return digest


def _check_date_ceiling(bundle: CryptoMarketBundle, label: str) -> None:
    ts = pd.DatetimeIndex(bundle.timestamps)
    max_ts = ts.max()
    cutoff = pd.Timestamp(MAX_ALLOWED_DATE_ISO, tz=max_ts.tz) if max_ts.tz is not None else pd.Timestamp(MAX_ALLOWED_DATE_ISO)
    if max_ts >= cutoff:
        raise RuntimeError(f'Bundle ceiling violation in {label}: max_ts={max_ts} >= {cutoff}')


def build_canonical_bundle_pillars(
    bundle: CryptoMarketBundle,
    *,
    oos_start_idx: int,
    target_gross: float = 1.20,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.45,
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, float]]:
    """Construct 4 strictly causal, bit-exact sign-odd canonical factor pillars from bundle alone."""
    alive = np.asarray(bundle.alive, dtype=bool)
    T, N = alive.shape
    xo = np.nan_to_num(np.asarray(bundle.X_odd, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vol_ref = np.maximum(np.nan_to_num(np.asarray(bundle.vol_ref, dtype=np.float64), nan=0.015), 0.005)
    inv_vol = np.where(alive, 1.0 / vol_ref, 0.0)

    s_mom = 0.45 * xo[:, :, CH_ODD_MOM42] + 0.35 * xo[:, :, CH_ODD_MOM126] + 0.20 * xo[:, :, CH_ODD_IDIO42]
    s_carry = -(0.55 * xo[:, :, CH_ODD_F42] + 0.45 * xo[:, :, 22])
    s_basis = -(0.65 * xo[:, :, CH_ODD_PREM_E42] + 0.35 * xo[:, :, 27])
    s_nb_raw = 0.55 * xo[:, :, 13] - 0.45 * xo[:, :, 37]

    af = alive.astype(np.float64)
    na = np.maximum(np.sum(af, axis=1, keepdims=True), 1.0)
    nb_c = (np.where(alive, s_nb_raw, 0.0) - np.sum(np.where(alive, s_nb_raw, 0.0), axis=1, keepdims=True) / na) * af
    m_c = (np.where(alive, s_mom, 0.0) - np.sum(np.where(alive, s_mom, 0.0), axis=1, keepdims=True) / na) * af
    denom = np.maximum(np.sum(m_c * m_c, axis=1, keepdims=True), 1e-8)
    s_nb = np.where(alive, nb_c - (np.sum(nb_c * m_c, axis=1, keepdims=True) / denom) * m_c, 0.0)

    def _sig_to_c0(sig: np.ndarray) -> np.ndarray:
        w_out = np.zeros((T, N), dtype=np.float32)
        w_prev = np.zeros(N, dtype=np.float64)
        reb = max(int(rebalance_bars), 1)
        for t in range(int(oos_start_idx), T):
            al_t = alive[t]
            if np.sum(al_t) < 2:
                w_prev[:] = 0.0
                continue
            if ((t - int(oos_start_idx)) % reb) != 0:
                w_prev = np.where(al_t, w_prev, 0.0)
                if abs(float(np.sum(w_prev))) > 0.05 + 1e-12:
                    w_prev = project_c0_heavy_side_shield_np(w_prev, al_t, max_coin=0.18, max_net=0.05, max_gross=2.0)
                w_out[t] = w_prev.astype(np.float32)
                continue
            raw = np.where(al_t, sig[t] * inv_vol[t], 0.0)
            raw = np.where(al_t, raw - np.sum(raw) / max(float(np.sum(al_t)), 1.0), 0.0)
            g = float(np.sum(np.abs(raw)))
            tgt = raw * (float(target_gross) / g) if g > 1e-12 else np.zeros(N, dtype=np.float64)
            mix = float(ema_alpha) * tgt + (1.0 - float(ema_alpha)) * np.where(al_t, w_prev, 0.0)
            w_prev = project_c0_heavy_side_shield_np(mix, al_t, max_coin=0.18, max_net=0.05, max_gross=2.0)
            w_out[t] = w_prev.astype(np.float32)
        return w_out

    pillars = {
        'momentum': _sig_to_c0(s_mom),
        'carry': _sig_to_c0(s_carry),
        'basis': _sig_to_c0(s_basis),
        'nonbasis': _sig_to_c0(s_nb),
    }
    roles = {'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'}
    base_weights = {'momentum': 0.35, 'carry': 0.20, 'basis': 0.25, 'nonbasis': 0.20}
    return pillars, roles, base_weights


def _summarize_weight_metrics(
    bundle: CryptoMarketBundle,
    w_mat: np.ndarray,
    *,
    oos_start_idx: int,
    diag: dict[str, Any] | None = None,
    w_base: np.ndarray | None = None,
    mom_ref_rets: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute honest scorecard + 4h kurtosis + top-20 crash-bar PnL + shield attribution."""
    T = bundle.ret1.shape[0]
    ev = eval_crypto_weight_matrix(bundle, w_mat)
    c1 = ev.get('cost1', {})
    c2 = ev.get('cost2', {})
    sb = ev.get('stress_and_breadth', {})
    aud = ev.get('risk_and_bias_audit', {})
    sp6 = ev.get('subperiods_6', {})
    sp_srs = [float(v['sharpe_4h_1x']) for v in sp6.values() if isinstance(v, dict) and 'sharpe_4h_1x' in v]

    r = np.asarray(bundle.ret1, dtype=np.float64)
    f = np.asarray(bundle.funding, dtype=np.float64)
    sig = np.asarray(bundle.vol_ref, dtype=np.float64)
    w64 = np.asarray(w_mat, dtype=np.float64)
    net_r = np.zeros(T, dtype=np.float64)
    if T > 1:
        wp = np.vstack([np.zeros((1, w64.shape[1]), dtype=np.float64), w64[:-2]])
        dw = np.abs(w64[:-1] - wp)
        cost = 0.0004 * np.sum(dw, axis=1) + 0.025 * np.sum(sig[:-1] * (dw ** 1.5), axis=1)
        net_r[1:] = np.sum(w64[:-1] * (r[1:] - f[1:]), axis=1) - cost

    o_r = net_r[oos_start_idx:]
    sd = float(np.std(o_r)) if len(o_r) > 4 else 0.0
    ex_k4h = float(np.mean(((o_r - float(np.mean(o_r))) / sd) ** 4) - 3.0) if sd > 1e-12 else 0.0

    crash20_mean_bps = None
    if mom_ref_rets is not None and len(o_r) >= 20:
        m_o = mom_ref_rets[oos_start_idx:]
        worst20 = np.argsort(m_o)[:20]
        crash20_mean_bps = round(float(np.mean(o_r[worst20])) * 1e4, 3)

    summary: dict[str, Any] = {
        'sr_0x': sb.get('sharpe_4h_0x'),
        'sr_1x': c1.get('sharpe_4h'),
        'sr_2x': c2.get('sharpe_4h'),
        'sr_3x': sb.get('sharpe_4h_3x'),
        'be_cost_mult': sb.get('break_even_x'),
        'ann_ret_pct_1x': c1.get('ann_ret_pct'),
        'ann_vol_pct_1x': c1.get('ann_vol_pct'),
        'mdd_pct_1x': c1.get('mdd_pct'),
        'calmar_1x': c1.get('calmar'),
        'turnover_yr': c1.get('ann_turnover_x'),
        'ex_trx_1x': sb.get('ex_trx_1x_sr'),
        'xrp_net_pnl_pct': sb.get('xrp_net_pnl_pct'),
        'pos_coins': sb.get('pos_coins'),
        'total_coins': sb.get('total_coins'),
        'bear_sr_1x': ev.get('bear_sr_1x'),
        'julaug26_sr_1x': (sp6.get('26JulAug') or {}).get('sharpe_4h_1x'),
        'min_subperiod_1x_sr': round(min(sp_srs), 4) if sp_srs else None,
        'ex_kurt_4h': round(ex_k4h, 3),
        'worst20_mom_crash_bar_bps': crash20_mean_bps,
        'max_coin_abs': aud.get('max_coin_abs', round(float(np.max(np.abs(w_mat))), 6)),
        'max_gross': aud.get('max_gross', round(float(np.max(np.sum(np.abs(w_mat), axis=1))), 6)),
        'max_abs_net': aud.get('max_abs_net', round(float(np.max(np.abs(np.sum(w_mat, axis=1)))), 6)),
        'dead_coin_max_abs_w': aud.get('dead_coin_max_abs_w', round(float(np.max(np.abs(w_mat[~bundle.alive]))) if np.any(~bundle.alive) else 0.0, 8)),
        'pre_oos_max_abs_w': aud.get('pre_oos_max_abs_w', round(float(np.max(np.abs(w_mat[:oos_start_idx]))) if oos_start_idx > 0 else 0.0, 8)),
    }
    if diag is not None:
        attr = summarize_shield_attribution(diag, oos_start_idx=oos_start_idx, w_base=w_base, w_shield=w_mat)
        summary['calm_bar_frac'] = attr['calm_bar_frac']
        summary['active_shield_frac'] = attr['active_bar_frac']
        summary['min_scale_mult'] = attr['min_scale_mult']
        summary['max_scale_mult'] = attr['max_scale_mult']
        summary['attribution'] = attr
    return summary


def _try_load_staged_weight_npz(path: Path, expected_shape: tuple[int, int], expected_sha: str) -> np.ndarray | None:
    """Safely load a frozen <= 2026-09-01 weight matrix .npz if staged on Colab CPU."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            if 'data_sha256' in d:
                sha = str(d['data_sha256'].item()) if d['data_sha256'].ndim == 0 else str(d['data_sha256'][0])
                if expected_sha and sha != expected_sha:
                    return None
            for k in ('weights_4h', 'weights', 'w_oos', 'oos_weights'):
                if k in d and tuple(d[k].shape) == expected_shape:
                    return np.asarray(d[k], dtype=np.float32)
    except Exception:
        return None
    return None


def _benchmark_optional_staged_rl_ckpts(
    bundle: CryptoMarketBundle,
    *,
    oos_start_idx: int,
    mom_ref_rets: np.ndarray,
) -> dict[str, Any]:
    """Auto-benchmark frozen V16 / Opt-07 weight checkpoints if staged inside Colab work dir."""
    shape = (bundle.ret1.shape[0], bundle.ret1.shape[1])
    sha = str(bundle.data_sha256)
    candidates = {
        'Opt07_R4_TripleCrown': Path('roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/candidates/Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0_oos.npz'),
        'Opt07_R4_LowTO_Bal': Path('roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk/candidates/Opt07_R4_PreReg40F_RP50_CvxGARCH_LowTO_Bal_C0_oos.npz'),
    }
    out: dict[str, Any] = {}
    cfg_s = DEFAULT_BENCH_PRESETS['MCS_Surgical_Single_C0']
    hp = compute_momentum_crash_hazard_panel(bundle, cfg_s)
    for lbl, p in candidates.items():
        w_raw = _try_load_staged_weight_npz(p, shape, sha)
        if w_raw is None:
            continue
        w_sh, diag_s = apply_momentum_crash_shield_single(bundle, w_raw, cfg=cfg_s, hazard_panel=hp)
        out[lbl] = {
            'raw': _summarize_weight_metrics(bundle, w_raw, oos_start_idx=oos_start_idx, mom_ref_rets=mom_ref_rets),
            'shielded_surgical': _summarize_weight_metrics(
                bundle, w_sh, oos_start_idx=oos_start_idx, diag=diag_s, w_base=w_raw, mom_ref_rets=mom_ref_rets
            ),
        }
    return out


def _audit_real_bundle_invariants(
    bundle: CryptoMarketBundle,
    pillars: dict[str, np.ndarray],
    roles: dict[str, str],
    base_weights: dict[str, float],
    cfg: MomentumCrashShieldConfig,
) -> dict[str, Any]:
    """Run exact sign-odd & prefix-causality audit on a bundle inside Colab CPU."""
    b_flip = copy.copy(bundle)
    b_flip.ret1 = (-bundle.ret1).astype(np.float32)
    b_flip.funding = (-bundle.funding).astype(np.float32)
    b_flip.X_odd = (-bundle.X_odd).astype(np.float32)
    p_flip = {k: (-v).astype(np.float32) for k, v in pillars.items()}

    w1, d1 = apply_momentum_crash_pillar_rotation(bundle, pillars, base_pillar_weights=base_weights, pillar_roles=roles, cfg=cfg)
    w2, _ = apply_momentum_crash_pillar_rotation(b_flip, p_flip, base_pillar_weights=base_weights, pillar_roles=roles, cfg=cfg)
    sign_odd_err = float(np.max(np.abs(w1 + w2)))

    w_hook1 = apply_momentum_crash_shield_causal(bundle, pillars['momentum'])
    w_hook2 = apply_momentum_crash_shield_causal(b_flip, p_flip['momentum'])
    hook_sign_odd_err = float(np.max(np.abs(w_hook1 + w_hook2)))

    t0 = min(max(bundle.ret1.shape[0] // 2, 16), bundle.ret1.shape[0] - 2)
    b_corr = copy.copy(bundle)
    b_corr.ret1 = bundle.ret1.copy()
    b_corr.X_odd = bundle.X_odd.copy()
    b_corr.X_even = bundle.X_even.copy()
    b_corr.ret1[t0:] = 0.25
    b_corr.X_odd[t0:] = 3.0
    b_corr.X_even[t0:] = 5.0
    p_corr = {k: v.copy() for k, v in pillars.items()}
    for k in p_corr:
        p_corr[k][t0:] = -0.10
    w_c, _ = apply_momentum_crash_pillar_rotation(b_corr, p_corr, base_pillar_weights=base_weights, pillar_roles=roles, cfg=cfg)
    caus_err = float(np.max(np.abs(w1[:t0] - w_c[:t0])))

    return {
        'sign_odd_max_err': sign_odd_err,
        'v18_hook_sign_odd_max_err': hook_sign_odd_err,
        'prefix_causality_max_err': caus_err,
        'max_total_alloc': round(float(np.max(d1['total_alloc'])), 6),
        'max_scale_mult': round(float(np.max(d1['hazard_panel'].scale_mult)), 6),
        'all_invariants_exact': (
            sign_odd_err == 0.0
            and hook_sign_odd_err == 0.0
            and caus_err == 0.0
            and float(np.max(d1['total_alloc'])) <= 1.0 + 1e-6
            and float(np.max(d1['hazard_panel'].scale_mult)) <= 1.0 + 1e-6
        ),
    }


def benchmark_bundle(bundle: CryptoMarketBundle, label: str) -> dict[str, Any]:
    """Run full pre-registered Opt-12 Momentum-Crash Shield benchmark on one frozen bundle."""
    _check_date_ceiling(bundle, label)
    ts = pd.DatetimeIndex(bundle.timestamps)
    oos_cutoff = pd.Timestamp(OOS_START_ISO, tz=ts.tz) if ts.tz is not None else pd.Timestamp(OOS_START_ISO)
    oos_mask = ts >= oos_cutoff
    oos_start_idx = int(np.argmax(oos_mask)) if np.any(oos_mask) else max(len(ts) // 4, 8)

    pillars, roles, base_weights = build_canonical_bundle_pillars(bundle, oos_start_idx=oos_start_idx)

    w_static_raw = sum(base_weights[k] * pillars[k].astype(np.float64) for k in pillars)
    w_static = np.stack(
        [project_c0_heavy_side_shield_np(w_static_raw[t], bundle.alive[t], max_coin=0.18, max_net=0.05, max_gross=2.0) for t in range(len(ts))],
        axis=0,
    ).astype(np.float32)

    base_hp = compute_momentum_crash_hazard_panel(bundle, DEFAULT_BENCH_PRESETS['MCS_Balanced_C0'])
    mom_ref_rets = base_hp.mom_factor_ret.astype(np.float64)

    results: dict[str, Any] = {
        'bundle_label': label,
        'n_bars': int(len(ts)),
        'n_coins': int(len(bundle.symbols)),
        'oos_start_idx': oos_start_idx,
        'data_sha256': str(bundle.data_sha256),
        'baselines': {
            'Pure_Momentum_C0': _summarize_weight_metrics(bundle, pillars['momentum'], oos_start_idx=oos_start_idx, mom_ref_rets=mom_ref_rets),
            'Static_4Pillar_C0': _summarize_weight_metrics(bundle, w_static, oos_start_idx=oos_start_idx, mom_ref_rets=mom_ref_rets),
        },
        'mode_a_pillar_rotation': {},
        'mode_b_single_surgical': {},
        'lag1_latency_stress': {},
    }

    for preset_name, cfg in DEFAULT_BENCH_PRESETS.items():
        hp = compute_momentum_crash_hazard_panel(bundle, cfg)
        w_rot, diag_rot = apply_momentum_crash_pillar_rotation(
            bundle, pillars, base_pillar_weights=base_weights, pillar_roles=roles, cfg=cfg, hazard_panel=hp
        )
        m_rot = _summarize_weight_metrics(
            bundle, w_rot, oos_start_idx=oos_start_idx, diag=diag_rot, w_base=w_static, mom_ref_rets=mom_ref_rets
        )
        m_rot['max_total_alloc'] = round(float(np.max(diag_rot['total_alloc'])), 6)
        results['mode_a_pillar_rotation'][preset_name] = m_rot

        w_s, diag_s = apply_momentum_crash_shield_single(
            bundle, pillars['momentum'], ortho_backup_weights=pillars['basis'], cfg=cfg, hazard_panel=hp
        )
        m_s = _summarize_weight_metrics(
            bundle, w_s, oos_start_idx=oos_start_idx, diag=diag_s, w_base=pillars['momentum'], mom_ref_rets=mom_ref_rets
        )
        m_s['max_eff_gross_mult'] = round(float(np.max(diag_s['eff_gross_mult'])), 6)
        results['mode_b_single_surgical'][preset_name] = m_s

    # Extra 1-bar latency stress on canonical balanced preset
    cfg_lag1 = replace(DEFAULT_BENCH_PRESETS['MCS_Balanced_C0'], extra_signal_lag=1)
    hp_lag1 = compute_momentum_crash_hazard_panel(bundle, cfg_lag1)
    w_rot_l1, diag_rot_l1 = apply_momentum_crash_pillar_rotation(
        bundle, pillars, base_pillar_weights=base_weights, pillar_roles=roles, cfg=cfg_lag1, hazard_panel=hp_lag1
    )
    w_s_l1, diag_s_l1 = apply_momentum_crash_shield_single(
        bundle, pillars['momentum'], ortho_backup_weights=pillars['basis'], cfg=cfg_lag1, hazard_panel=hp_lag1
    )
    results['lag1_latency_stress']['MCS_Balanced_C0_ModeA_Lag1'] = _summarize_weight_metrics(
        bundle, w_rot_l1, oos_start_idx=oos_start_idx, diag=diag_rot_l1, w_base=w_static, mom_ref_rets=mom_ref_rets
    )
    results['lag1_latency_stress']['MCS_Balanced_C0_ModeB_Lag1'] = _summarize_weight_metrics(
        bundle, w_s_l1, oos_start_idx=oos_start_idx, diag=diag_s_l1, w_base=pillars['momentum'], mom_ref_rets=mom_ref_rets
    )

    # Missing-OI & Missing-LSR Stress Benchmark (Opt-13 synergy: zero oi_d6/oi_d42/oi_rk & ls_* channels)
    b_no_oi = copy.copy(bundle)
    b_no_oi.X_odd = bundle.X_odd.copy()
    b_no_oi.X_even = bundle.X_even.copy()
    b_no_oi.X_odd[:, :, 30:35] = 0.0
    b_no_oi.X_even[:, :, 7:10] = 0.0
    b_no_oi.X_even[:, :, 13] = 0.0
    cfg_bal = DEFAULT_BENCH_PRESETS['MCS_Balanced_C0']
    hp_no_oi = compute_momentum_crash_hazard_panel(b_no_oi, cfg_bal)
    w_rot_no_oi, diag_rot_no_oi = apply_momentum_crash_pillar_rotation(
        b_no_oi, pillars, base_pillar_weights=base_weights, pillar_roles=roles, cfg=cfg_bal, hazard_panel=hp_no_oi
    )
    results['missing_oi_lsr_stress'] = {
        'MCS_Balanced_C0_ModeA_NoOI_NoLSR': _summarize_weight_metrics(
            bundle, w_rot_no_oi, oos_start_idx=oos_start_idx, diag=diag_rot_no_oi, w_base=w_static, mom_ref_rets=mom_ref_rets
        )
    }

    if label == 'u16_4h':
        staged_rl = _benchmark_optional_staged_rl_ckpts(bundle, oos_start_idx=oos_start_idx, mom_ref_rets=mom_ref_rets)
        if staged_rl:
            results['staged_rl_checkpoints'] = staged_rl

    results['real_bundle_invariants'] = _audit_real_bundle_invariants(
        bundle, pillars, roles, base_weights, DEFAULT_BENCH_PRESETS['MCS_Balanced_C0']
    )
    return results


def _run_synthetic_smoke() -> dict[str, Any]:
    """Tiny T=64, N=8 synthetic smoke run (safe on Mac & code-only Colab)."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.test_momentum_crash_shield import (
        _make_synthetic_bundle_and_pillars,
    )

    bundle, pillars = _make_synthetic_bundle_and_pillars(T=64, N=8, pre_oos=10, seed=1299)
    roles = {'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'}
    base_w = {'momentum': 0.35, 'carry': 0.20, 'basis': 0.25, 'nonbasis': 0.20}
    inv = _audit_real_bundle_invariants(bundle, pillars, roles, base_w, DEFAULT_BENCH_PRESETS['MCS_Balanced_C0'])
    assert inv['all_invariants_exact'], inv
    return {'status': 'synthetic_smoke_passed', 'T': 64, 'N': 8, 'invariants': inv}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Opt-12 Momentum-Crash Shield Colab CPU Benchmark Runner')
    ap.add_argument('--u16-bundle', type=str, default='checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz')
    ap.add_argument('--u60-bundle', type=str, default='checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle.npz')
    ap.add_argument('--out-json', type=str, default='')
    ap.add_argument('--synthetic-smoke', action='store_true', help='Run tiny synthetic T=64, N=8 smoke only')
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.synthetic_smoke:
        payload = _run_synthetic_smoke()
        payload['elapsed_sec'] = round(time.perf_counter() - t0, 3)
        print(json.dumps(payload, indent=2))
        return 0

    if os.environ.get('OPTLAB_REMOTE_COLAB') != '1':
        raise SystemExit(
            'BLOCKED BY CLOUD RULE V4: Refusing historical bundle benchmark outside Colab CPU '
            '(OPTLAB_REMOTE_COLAB!=1). Dispatch via Opt-16 Colab runner or pass --synthetic-smoke.'
        )

    report: dict[str, Any] = {
        'agent': 'agent12_momentum_crash_shield',
        'execution_env': 'colab_cpu',
        'presets': {k: v.to_dict() for k, v in DEFAULT_BENCH_PRESETS.items()},
        'benchmarks': {},
    }

    u16_p = Path(args.u16_bundle)
    u60_p = Path(args.u60_bundle)
    b16 = None
    if u16_p.is_file():
        b16 = load_crypto_bundle(cache_path=u16_p)
        report['benchmarks']['u16_4h'] = benchmark_bundle(b16, 'u16_4h')
    if u60_p.is_file():
        b60 = load_crypto_bundle(cache_path=u60_p)
        report['benchmarks']['u60_4h'] = benchmark_bundle(b60, 'u60_4h')
        if b16 is not None:
            u16_set = set(b16.symbols)
            keep_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
            if len(keep_idx) >= 8:
                b44 = CryptoMarketBundle(
                    timestamps=b60.timestamps,
                    symbols=[b60.symbols[i] for i in keep_idx],
                    btc_idx=0,
                    alive=b60.alive[:, keep_idx].copy(),
                    ret1=b60.ret1[:, keep_idx].copy(),
                    funding=b60.funding[:, keep_idx].copy(),
                    vol_ref=b60.vol_ref[:, keep_idx].copy(),
                    v6=b60.v6[:, keep_idx].copy(),
                    btc_beta=b60.btc_beta[:, keep_idx].copy(),
                    cov_shrunk=b60.cov_shrunk[:, keep_idx, :][:, :, keep_idx].copy(),
                    X_odd=b60.X_odd[:, keep_idx, :].copy(),
                    X_even=b60.X_even[:, keep_idx, :].copy(),
                    data_sha256=f'{b60.data_sha256}_u44_disjoint',
                )
                report['benchmarks']['u44_disjoint_4h'] = benchmark_bundle(b44, 'u44_disjoint_4h')

    if not report['benchmarks']:
        report['status'] = 'skipped_no_bundle_synthetic_smoke_ok'
        report['synthetic_smoke'] = _run_synthetic_smoke()
    else:
        all_exact = all(
            v.get('real_bundle_invariants', {}).get('all_invariants_exact', False)
            for v in report['benchmarks'].values()
        )
        report['status'] = 'passed' if all_exact else 'invariant_failed'

    report['elapsed_sec'] = round(time.perf_counter() - t0, 3)
    if args.out_json:
        digest = _atomic_write_json_sha(Path(args.out_json), report)
        report['report_sha256'] = digest
    print(json.dumps({'status': report['status'], 'elapsed_sec': report['elapsed_sec'], 'bundles': list(report['benchmarks'].keys())}))
    return 0 if report['status'] != 'invariant_failed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

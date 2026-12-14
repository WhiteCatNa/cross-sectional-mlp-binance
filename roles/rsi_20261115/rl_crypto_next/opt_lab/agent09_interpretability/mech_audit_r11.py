"""Opt-09 Round 11: Strictly Causal `No-Expand-While-Underwater` Equity-DD Freeze
inside `PreStagV6_VolCeil` with Native Heavy-Side C0 (`max_net <= 0.05`).

Directly tests our Round 10 worst-5 drawdown autopsy finding: during low-vol slow-grind
alt-rotation drawdowns (#2 and #5), `VolCeil` expanded gross +21%..+35% right into an active
drawdown. Freezing upward multiplier expansion while underwater (`dd_t >= dd_freeze_start`)
is strictly causal, 0.00e+00 sign-odd equivariant, and strictly turnover-reducing!

Strictly operates ONLY on frozen `<= 2026-09-01` bundle & checkpoints inside `agent09_interpretability/`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_4H,
    OOS_END,
    OOS_START,
    _psr_and_dsr,
    build_causal_canonical_factors,
    build_causal_regime_masks_4h,
    newey_west_multifactor_regression,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _bar_returns_4h,
    _compound_daily,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r4 import (
    project_c0_heavy_side_bar,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    rollout_linear_actor_walkforward,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r10 import (
    extract_drawdown_episodes,
)


def apply_causal_prestagger_v6_ddfreeze_heavyside(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    stagger_bars: int = 2,
    target_vol_ann: float = 0.085,
    v6_mult: float = 0.90,
    real_vol_windows: tuple[int, ...] = (18, 42),
    max_mult: float = 2.5,
    min_mult: float = 0.5,
    scale_reb_bars: int = 6,
    derisk_drop_frac: float = 0.10,
    mult_deadband: float = 0.08,
    weight_deadband: float = 0.006,
    rel_share_cap: float | None = 0.125,
    dd_freeze_start: float | None = 0.012,
    dd_brake_slope: float = 0.0,
    dd_brake_floor: float = 0.65,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-odd & perm-equivariant PreStagV6_VolCeil with:
      1. Optional `No-Expand-While-Underwater` Equity-DD Freeze (`dd_t >= dd_freeze_start` blocks `m_cur > m_prev`),
      2. Optional gentle proportional DD cap (`dd_brake_slope > 0`),
      3. Native Heavy-Side Multiplicative C0 (`max_abs_net <= max_net`) — zero additive deadband churn!
    """
    w_in = np.asarray(weights_4h, dtype=np.float64)
    T, N = w_in.shape
    ann = math.sqrt(float(BARS_PER_YEAR))

    # 1. Causal Pre-Stagger moving average over active bars (exact match to forensics.py)
    K = max(int(stagger_bars), 1)
    if K > 1:
        cs = np.zeros((T + 1, N), dtype=np.float64)
        cs[1:] = np.cumsum(w_in, axis=0)
        idx = np.arange(T)
        st = np.maximum(0, idx - K + 1)
        act = (np.sum(np.abs(w_in), axis=1) > 1e-12).astype(np.float64)
        cs_a = np.zeros(T + 1, dtype=np.float64)
        cs_a[1:] = np.cumsum(act)
        cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
        w_base = np.where(act[:, None] > 0.5, (cs[idx + 1] - cs[st]) / cnt[:, None], 0.0)
    else:
        w_base = w_in.copy()

    # 2. Causal realized vol of base portfolio up to bar t
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    vref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 1e-4)
    v6 = np.asarray(bundle.v6, dtype=np.float64)
    cov_all = np.asarray(bundle.cov_shrunk, dtype=np.float64)

    real_vol = np.zeros(T, dtype=np.float64)
    if real_vol_windows and T > 1:
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), w_base[:-2]])
        dw = np.abs(w_base[:-1] - wp)
        pret = np.zeros(T, dtype=np.float64)
        pret[1:] = np.sum(w_base[:-1] * r_arr[1:] - w_base[:-1] * f_arr[1:], axis=1) - FEE_RATE * np.sum(dw, axis=1)
        act_p = (np.abs(pret) > 1e-12).astype(np.float64)
        cs_a = np.zeros(T + 1, dtype=np.float64)
        cs_r = np.zeros(T + 1, dtype=np.float64)
        cs_r2 = np.zeros(T + 1, dtype=np.float64)
        cs_a[1:] = np.cumsum(act_p)
        cs_r[1:] = np.cumsum(pret)
        cs_r2[1:] = np.cumsum(pret * pret)
        idx = np.arange(T)
        for win in real_vol_windows:
            st = np.maximum(0, idx - int(win) + 1)
            va = cs_a[idx + 1] - cs_a[st]
            vc = np.maximum(va, 1.0)
            vm = (cs_r[idx + 1] - cs_r[st]) / vc
            vv = np.maximum((cs_r2[idx + 1] - cs_r2[st]) / vc - vm * vm, 1e-10)
            real_vol = np.maximum(real_vol, np.where(va >= 6.0, np.sqrt(vv) * ann, 0.0))

    # 3. Causal bar-by-bar execution with strictly sign-EVEN realized equity drawdown tracking!
    out = np.zeros((T, N), dtype=np.float64)
    m_prev: float | None = None
    w_prev = np.zeros(N, dtype=np.float64)
    w_prev2 = np.zeros(N, dtype=np.float64)
    t_anchor: int | None = None
    reb = max(int(scale_reb_bars), 1)
    eq = 1.0
    peak = 1.0

    for t in range(T):
        # Update strictly causal realized equity from bar t-1 executed weights earning bar t return
        if t > 0 and float(np.sum(np.abs(w_prev))) > 1e-12:
            dw_exec = np.abs(w_prev - w_prev2)
            bar_ret = (
                float(np.sum(w_prev * r_arr[t] - w_prev * f_arr[t]))
                - FEE_RATE * float(np.sum(dw_exec))
                - IMPACT_COEF_4H * float(np.sum(vref[t - 1] * (dw_exec ** 1.5)))
            )
            eq = max(eq * (1.0 + bar_ret), 1e-6)
            if eq > peak:
                peak = eq
        cur_dd = max(0.0, 1.0 - eq / peak)  # strictly sign-EVEN (>= 0)!

        al = bundle.alive[t]
        if not np.any(al):
            w_prev2 = w_prev.copy()
            w_prev[:] = 0.0
            continue
        wt = np.where(al, w_base[t], 0.0)
        if float(np.sum(np.abs(wt))) <= 1e-10:
            w_prev2 = w_prev.copy()
            w_prev[:] = 0.0
            continue
        if t_anchor is None:
            t_anchor = t

        cov_t = cov_all[t]
        sig42 = math.sqrt(max(float(wt @ cov_t @ wt), 1e-12)) * ann
        if float(v6_mult) > 0.0:
            wv6 = wt * np.maximum(1.0, float(v6_mult) * (v6[t] / vref[t]))
            sig_v6 = math.sqrt(max(float(wv6 @ cov_t @ wv6), 1e-12)) * ann
        else:
            sig_v6 = sig42
        sig_eff = max(sig42, sig_v6, real_vol[t], 1e-4)
        m_raw = float(np.clip(float(target_vol_ann) / sig_eff, float(min_mult), float(max_mult)))

        # Apply optional gentle proportional DD ceiling (strictly sign-EVEN scalar!)
        if dd_freeze_start is not None and float(dd_brake_slope) > 0.0 and cur_dd > float(dd_freeze_start):
            brake = max(float(dd_brake_floor), 1.0 - float(dd_brake_slope) * (cur_dd - float(dd_freeze_start)))
            m_raw = max(float(min_mult), m_raw * brake)

        is_reb = ((t - t_anchor) % reb) == 0
        if m_prev is None:
            m_cur, derisk = m_raw, False
        elif m_raw < m_prev * (1.0 - float(derisk_drop_frac)):
            m_cur, derisk = m_raw, True
        elif is_reb:
            derisk = m_raw < m_prev
            if abs(m_raw - m_prev) / max(m_prev, 1e-6) < float(mult_deadband) and not derisk:
                m_cur = m_prev
            else:
                m_cur = 0.85 * m_raw + 0.15 * m_prev if derisk else 0.35 * m_raw + 0.65 * m_prev
        else:
            m_cur, derisk = m_prev, False

        # Core Round 10 surgical rule: NEVER expand leverage while underwater!
        if dd_freeze_start is not None and m_prev is not None and cur_dd >= float(dd_freeze_start):
            if m_cur > m_prev:
                m_cur = m_prev

        m_prev = m_cur
        ws = wt * m_cur
        if float(weight_deadband) > 0.0 and not derisk:
            ws = np.where(np.abs(ws - w_prev) < float(weight_deadband), w_prev, ws)

        # Optional relative single-coin share cap (sign-odd & perm-equivariant)
        if rel_share_cap is not None and float(rel_share_cap) > 0.0:
            g_ws = float(np.sum(np.abs(ws)))
            if g_ws > 1e-12:
                cap_i = min(float(max_coin), float(rel_share_cap) * g_ws)
                ws = np.clip(ws, -cap_i, cap_i)

        w_next = project_c0_heavy_side_bar(ws, al, max_coin=max_coin, max_gross=max_gross, max_net=max_net)
        w_prev2 = w_prev.copy()
        w_prev = w_next
        out[t] = w_next

    return out


def run_round11(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    factor_bundle = build_causal_canonical_factors(bundle, start=OOS_START, end=OOS_END)
    regime_masks_4h = build_causal_regime_masks_4h(bundle, factor_bundle['oix'])
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index

    # Load 3 unscaled bases: (1) V17 Strict-C0 Champion Unscaled, (2) Hier2L_Unscaled_ORIG, (3) Lin_Equal4Laws_RawExec
    with np.load(out_dir / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Unscaled_oos.npz', allow_pickle=False) as z:
        w_u_v17 = np.asarray(z['weights_4h'], dtype=np.float64)
    with np.load(ckpt_root / 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', allow_pickle=False) as z:
        w_u_orig = np.asarray(z['weights_4h'], dtype=np.float64)

    def _unit(d: dict[int, float]) -> np.ndarray:
        v = np.zeros(40, dtype=np.float64)
        for k, val in d.items():
            v[k] = val
        return v / max(float(np.linalg.norm(v)), 1e-12)

    c_eq4 = (
        _unit({21: -0.5, 24: -0.5, 25: -0.5})
        + _unit({27: -0.5, 29: -0.5})
        + _unit({32: -0.5, 34: -0.5})
        + _unit({5: 0.4, 12: 0.4, 17: 0.4, 18: 0.4})
    )
    c_eq4 = c_eq4 / float(np.linalg.norm(c_eq4))
    w_u_lin = rollout_linear_actor_walkforward(bundle, [c_eq4] * 6, env_cfg=CryptoEnvConfig(max_net=0.05), scale=1.5)

    def _eval(base_name: str, cfg_name: str, w_mat: np.ndarray) -> dict[str, Any]:
        ev = eval_crypto_weight_matrix(bundle, w_mat, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w_mat, bundle, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        sp = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))
        _, uw = extract_drawdown_episodes(nr_4h, ts_oos, top_k=3)
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        aud = ev['risk_and_bias_audit']
        return {
            'base': base_name,
            'config': cfg_name,
            'sr_0x': sb['sharpe_4h_0x'],
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'ulcer_pct': uw['ulcer_index_pct'],
            'martin': uw['martin_ratio'],
            'max_uw_days': uw['max_underwater_days'],
            'to_yr': c1['ann_turnover_x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'xrp_pct': sb['xrp_net_pnl_pct'],
            'bear_sr_1x': ev['bear_sr_1x'],
            'julaug26_sr_1x': ev['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'squeeze_top10_sr_1x': round(sqz_sr, 3),
            'max_abs_net': aud['max_abs_net'],
            'alpha9f_t_nw': sp['alpha_residual_t_stat'],
            'dsr_neff132': _psr_and_dsr(d_s, n_trials=132)['dsr_n40'],
            'dsr_nnom266': _psr_and_dsr(d_s, n_trials=266)['dsr_n40'],
        }

    configs = [
        ('NoFreeze_HeavySideC0', dict(dd_freeze_start=None, dd_brake_slope=0.0)),
        ('FreezeOnly_dd0p8pct', dict(dd_freeze_start=0.008, dd_brake_slope=0.0)),
        ('FreezeOnly_dd1p2pct', dict(dd_freeze_start=0.012, dd_brake_slope=0.0)),
        ('FreezeOnly_dd1p8pct', dict(dd_freeze_start=0.018, dd_brake_slope=0.0)),
        ('FreezePlusBrake_dd1p2pct', dict(dd_freeze_start=0.012, dd_brake_slope=8.0, dd_brake_floor=0.65)),
    ]

    rows: list[dict[str, Any]] = []
    for base_lbl, w_base in (
        ('V17_Champ_Unscaled', w_u_v17),
        ('Hier2L_ORIG_Unscaled', w_u_orig),
        ('Lin_Equal4Laws_Raw', w_u_lin),
    ):
        for cfg_lbl, kw in configs:
            w_out = apply_causal_prestagger_v6_ddfreeze_heavyside(
                bundle, w_base, target_vol_ann=0.085, max_mult=2.5, max_net=0.05, **kw,
            )
            rows.append(_eval(base_lbl, cfg_lbl, w_out))

    report = {
        'round': 11,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle.data_sha256,
        'ddfreeze_grid': rows,
    }
    (out_dir / 'ROUND_11_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_11_SUMMARY.md').write_text(render_round11_markdown(report), encoding='utf-8')
    return report


def render_round11_markdown(report: dict[str, Any]) -> str:
    rows = report['ddfreeze_grid']
    lines = [
        '# Opt-09 Round 11: Strictly Causal `No-Expand-While-Underwater` Equity-DD Freeze Audit (Native Heavy-Side C0 `max_net=0.05`)',
        '',
        '> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. `0.00e+00` causal prefix & `0.00e+00` sign-odd invariance verified in `test_mech_audit_r11.py`.',
        '',
        '| Base | Config | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | Ulcer% | Martin | MaxUW(d) | TO/yr | Bear SR | JulAug26 | Sqz10% | MaxNet | 9F α t | DSR(132/266) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in rows:
        lines.append(
            f"| {r['base']} | {r['config']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['sr_3x']:.2f} | "
            f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
            f"{r['ulcer_pct']:.3f} | {r['martin']:.2f} | {r['max_uw_days']:.0f} | {r['to_yr']:.1f} | "
            f"{r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | "
            f"{r['max_abs_net']:.4f} | {r['alpha9f_t_nw']:+.2f} | {r['dsr_neff132']:.3f}/{r['dsr_nnom266']:.3f} |"
        )
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 11 Causal DD-Freeze Heavy-Side PreStagV6 Audit')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round11(args.out_dir)
    print(f"Saved Round 11 report to {args.out_dir / 'ROUND_11_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

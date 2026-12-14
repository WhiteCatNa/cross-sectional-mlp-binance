"""Opt-09 Round 15: Independent Cross-Agent Unified Mechanistic Leaderboard &
Orthogonality Audit across Flagship V17 Candidates from Opt-02, Opt-07, Opt-08, and Opt-09.

Audits EVERY candidate identically on frozen `<= 2026-09-01` bundles (`u16` 4h & 1h):
  - Canonical 0x/1x/2x/3x SR, BE x, AnnRet, MDD, Calmar, TO/yr, Ex-TRX, XRP%, Bear, JulAug26
  - Strict C0 & Bias Audit (`max_coin`, `max_gross`, `max_abs_net`, `dead_max`, `pre_oos_max`)
  - 9-Factor HAC Spanning Regression (`R²`, `Residual α%/yr`, `t_NW`, `F_REV_24H`, `BTC_MKT`, `F_LOW_VOL_BETA`)
  - Head-to-Head Spanning vs Matched-Exec Linear (`Lin_Equal4Laws_PreStag8p5`: `RL α t_NW`, `Memmel z`)
  - Tail Smoothness (`ExTop10d SR`, `Daily Kurtosis`, `Daily Skew`, `Martin Ratio`, `DSR(132/266)`)
  - Crisis-Alpha Audit (`BTC Worst-10 Crash Mean%`, `Alt Best-10 Squeeze Mean%`)
  - Cross-Agent Pairwise Return Correlation Matrix!

Strictly read-only access to sibling `opt_lab/` folders; writes ONLY inside `agent09_interpretability/`.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_1H,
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
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    jobson_korkie_memmel_sharpe_test,
    rollout_linear_actor_walkforward,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r10 import (
    extract_drawdown_episodes,
)


@dataclass(frozen=True)
class CrossAgentCandidate:
    name: str
    agent: str
    root_kind: str  # 'ckpt' or 'opt_lab'
    rel_path: str
    key: str
    freq: str       # '4h' or '1h'


CROSS_AGENT_FLAGSHIPS: tuple[CrossAgentCandidate, ...] = (
    # Frozen V16 Baselines
    CrossAgentCandidate('BASE_Hier2L_Bal8p5', 'V16_Base', 'ckpt', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('BASE_PreReg_40F', 'V16_Base', 'ckpt', 'v16/V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz', 'weights_4h', '4h'),
    # Opt-09 Flagships
    CrossAgentCandidate('Opt09_Single_L50_A25_Bal8p5', 'Opt-09', 'opt_lab', 'agent09_interpretability/V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('Opt09_PlateauAvg6_Bal8p5', 'Opt-09', 'opt_lab', 'agent09_interpretability/V17_PlateauAvg6_StrictC0_Bal8p5_oos.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('Opt09_PlateauAvg6_ZeroNet', 'Opt-09', 'opt_lab', 'agent09_interpretability/V17_PlateauAvg6_ExactZeroNet_Bal8p5_oos.npz', 'weights_4h', '4h'),
    # Opt-07 Flagships
    CrossAgentCandidate('Opt07_R4_PreReg40F_TripleCrown', 'Opt-07', 'opt_lab', 'agent07_ensemble_risk/candidates/Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0_oos.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('Opt07_R4_PreReg40F_Calmar66', 'Opt-07', 'opt_lab', 'agent07_ensemble_risk/candidates/Opt07_R4_PreReg40F_RP50_CvxGARCH_Calmar66_C0_oos.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('Opt07_R4_PreReg40F_ExactZC0', 'Opt-07', 'opt_lab', 'agent07_ensemble_risk/candidates/Opt07_R4_PreReg40F_RP50_CvxGARCH_ExactZC_0000_oos.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('Opt07_R4_Hier2L_LowK12', 'Opt-07', 'opt_lab', 'agent07_ensemble_risk/candidates/Opt07_R4_Hier2L_RP75_CvxGARCH_LowK12_C0_oos.npz', 'weights_4h', '4h'),
    # Opt-02 Flagship (1h)
    CrossAgentCandidate('Opt02_ModeAv2_Hier2L_Bal8p5_1h', 'Opt-02', 'opt_lab', 'agent02_mode_a_v2/candidates/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos.npz', 'weights_1h', '1h'),
    # Opt-08 Flagships & Cross-Agent Meta (4h & 1h)
    CrossAgentCandidate('Opt08_Opt09P6_AdapTWAP_1h', 'Opt-08+09', 'opt_lab', 'agent08_execution_stress/candidates_r7_final/Opt09_R13_V17_PlateauAvg6_Bal8p5__Inst_v22_AdapTWAP_POV100.npz', 'weights_1h', '1h'),
    CrossAgentCandidate('Opt08_Opt07R3_CalmarApex_1h', 'Opt-08+07', 'opt_lab', 'agent08_execution_stress/candidates_r7_final/Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__Inst_v22_AdapTWAP_POV100.npz', 'weights_1h', '1h'),
    CrossAgentCandidate('Opt08_OrthoMeta50_50_4h', 'Opt-08+07+09', 'opt_lab', 'agent08_execution_stress/candidates_r7_final/OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Opt08_R7_Uniform4h.npz', 'weights_4h', '4h'),
    CrossAgentCandidate('Opt08_OrthoMeta50_50_1h', 'Opt-08+07+09', 'opt_lab', 'agent08_execution_stress/candidates_r7_final/OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Inst_v22_AdapTWAP_POV100.npz', 'weights_1h', '1h'),
)


def check_c0_pass(audit: dict[str, Any]) -> tuple[bool, list[str]]:
    """Strict Charter Rule 4 hard C0 validator."""
    fails: list[str] = []
    if float(audit['max_coin_abs']) > 0.1805:
        fails.append(f"max_coin={audit['max_coin_abs']}")
    if float(audit['max_gross']) > 2.0005:
        fails.append(f"max_gross={audit['max_gross']}")
    if float(audit['max_abs_net']) > 0.0505:
        fails.append(f"max_net={audit['max_abs_net']}")
    if float(audit['dead_coin_max_abs_w']) > 1e-8:
        fails.append(f"dead={audit['dead_coin_max_abs_w']}")
    if float(audit['pre_oos_max_abs_w']) > 1e-8:
        fails.append(f"pre_oos={audit['pre_oos_max_abs_w']}")
    return (len(fails) == 0), fails


def run_round15(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    bundle_1h_path: Path = DEFAULT_1H_BUNDLE_PATH,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_lab_root = out_dir.parent

    b4 = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(bundle_1h_path)
    factor_bundle = build_causal_canonical_factors(b4, start=OOS_START, end=OOS_END)
    regime_masks_4h = build_causal_regime_masks_4h(b4, factor_bundle['oix'])

    oix4 = factor_bundle['oix']
    prev4 = factor_bundle['prev_ix']
    ts4_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index

    ts1 = b1.timestamps
    oix1 = np.flatnonzero((ts1 >= pd.Timestamp(OOS_START)) & (ts1 < pd.Timestamp(OOS_END)))
    prev1 = np.maximum(oix1 - 1, 0)
    r1_oos = np.asarray(b1.ret1[oix1], dtype=np.float64)
    f1_oos = np.asarray(b1.funding[oix1], dtype=np.float64)
    sig1_oos = np.asarray(b1.vol_ref[prev1], dtype=np.float64)

    # Matched-Execution Linear Benchmark (for uniform head-to-head spanning across ALL cross-agent flagships)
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
    w_lin_raw = rollout_linear_actor_walkforward(b4, [c_eq4] * 6, env_cfg=CryptoEnvConfig(max_net=0.05), scale=1.5)
    w_lin_ps = apply_causal_prestagger_v6_volceil_v2(
        b4, w_lin_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
    )
    _, _, nr_lin = _bar_returns_4h(w_lin_ps, b4, oix4, prev4)
    d_lin = _compound_daily(nr_lin, ts4_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)

    # BTC & Alt worst/best 10 day indices for uniform crisis-alpha audit
    r4_oos = np.asarray(b4.ret1[oix4], dtype=np.float64)
    f4_oos = np.asarray(b4.funding[oix4], dtype=np.float64)
    btc_4h = r4_oos[:, b4.btc_idx] - f4_oos[:, b4.btc_idx]
    al4 = b4.alive[oix4]
    alt_m = np.ones(len(b4.symbols), dtype=bool)
    alt_m[b4.btc_idx] = False
    ew_alt_4h = np.sum(np.where(al4[:, alt_m], r4_oos[:, alt_m], 0.0), axis=1) / np.maximum(np.sum(al4[:, alt_m], axis=1), 1.0)
    d_btc = _compound_daily(btc_4h, ts4_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
    d_alt = _compound_daily(ew_alt_4h, ts4_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
    btc_worst10 = np.argsort(d_btc)[:10]
    alt_best10 = np.argsort(d_alt)[-10:]

    leaderboard: list[dict[str, Any]] = []
    daily_returns: dict[str, np.ndarray] = {}

    for cand in CROSS_AGENT_FLAGSHIPS:
        path = (ckpt_root if cand.root_kind == 'ckpt' else opt_lab_root) / cand.rel_path
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            if cand.key not in z:
                continue
            w = np.asarray(z[cand.key], dtype=np.float64)

        if cand.freq == '4h':
            ev = eval_crypto_weight_matrix(b4, w, start=OOS_START, end=OOS_END)
            _, _, nr_bar = _bar_returns_4h(w, b4, oix4, prev4)
            nr_4h = nr_bar
            d_s = _compound_daily(nr_bar, ts4_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
            sr_key, sr0_key, sr3_key, sp_key = 'sharpe_4h', 'sharpe_4h_0x', 'sharpe_4h_3x', 'sharpe_4h_1x'
            _, uw = extract_drawdown_episodes(nr_bar, ts4_oos, top_k=1)
        else:
            ev = eval_crypto_1h_weight_matrix(b1, w, start=OOS_START, end=OOS_END)
            we1 = w[prev1].copy()
            if oix1[0] == 0:
                we1[0] = 0.0
            wp1 = np.vstack([np.zeros((1, we1.shape[1]), dtype=np.float64), we1[:-1]])
            dw1 = np.abs(we1 - wp1)
            nr_bar = np.sum(we1 * r1_oos - we1 * f1_oos, axis=1) - (FEE_RATE * np.sum(dw1, axis=1) + IMPACT_COEF_1H * np.sum(sig1_oos * (dw1 ** 1.5), axis=1))
            d_s = _compound_daily(nr_bar, ts1[oix1]).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
            nr_4h = (
                pd.Series(nr_bar, index=ts1[oix1]).resample('4h').apply(lambda x: float(np.prod(1.0 + x) - 1.0))
                .reindex(ts4_oos).fillna(0.0).to_numpy(dtype=np.float64)
            )
            sr_key, sr0_key, sr3_key, sp_key = 'sharpe_1h', 'sharpe_1h_0x', 'sharpe_1h_3x', 'sharpe_1h_1x'
            _, uw = extract_drawdown_episodes(nr_4h, ts4_oos, top_k=1)

        daily_returns[cand.name] = d_s
        sp9 = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sp_lin = newey_west_multifactor_regression(d_s, d_lin[:, None], ['Lin_Equal4Laws'], periods_per_year=365.0)
        jk = jobson_korkie_memmel_sharpe_test(d_s, d_lin, periods_per_year=365.0)

        # ExTop10d daily SR & kurtosis
        ord_d = np.argsort(d_s)[::-1]
        keep10 = np.ones(len(d_s), dtype=bool)
        keep10[ord_d[:10]] = False
        ex10_sr = float(np.mean(d_s[keep10]) / max(float(np.std(d_s[keep10], ddof=1)), 1e-12) * math.sqrt(365.0))
        d_kurt = float(stats.kurtosis(d_s, fisher=True, bias=False))
        d_skew = float(stats.skew(d_s, bias=False))

        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))

        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        aud = ev['risk_and_bias_audit']
        c0_ok, c0_fails = check_c0_pass(aud)

        leaderboard.append({
            'name': cand.name,
            'agent': cand.agent,
            'freq': cand.freq,
            'c0_pass': c0_ok,
            'c0_fails': c0_fails,
            'sr_0x': sb[sr0_key],
            'sr_1x': c1[sr_key],
            'sr_2x': c2[sr_key],
            'sr_3x': sb[sr3_key],
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'martin': uw['martin_ratio'],
            'to_yr': c1['ann_turnover_x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'xrp_pct': sb['xrp_net_pnl_pct'],
            'bear_sr_1x': ev['bear_sr_1x'],
            'julaug26_sr_1x': ev['subperiods_6']['26JulAug'][sp_key],
            'squeeze_top10_sr_1x': round(sqz_sr, 2),
            'max_abs_net': aud['max_abs_net'],
            'span9f_r2': sp9['r2'],
            'alpha9f_ann_pct': sp9['alpha_ann_pct'],
            'alpha9f_t_nw': sp9['alpha_residual_t_stat'],
            'beta_btc': sp9['factors']['BTC_MKT']['beta'],
            'beta_lowvol': sp9['factors']['F_LOW_VOL_BETA']['beta'],
            't_rev24h': sp9['factors']['F_REV_24H']['t_stat_nw'],
            'alpha_over_lin4_t_nw': sp_lin['alpha_residual_t_stat'],
            'memmel_z_vs_lin4': jk['z_stat_memmel'],
            'ex_top10d_sr': round(ex10_sr, 2),
            'daily_skew': round(d_skew, 2),
            'daily_excess_kurt': round(d_kurt, 2),
            'btc_crash10_mean_pct': round(float(np.mean(d_s[btc_worst10]) * 100.0), 3),
            'alt_sqz10_mean_pct': round(float(np.mean(d_s[alt_best10]) * 100.0), 3),
            'dsr_neff132': _psr_and_dsr(d_s, n_trials=132)['dsr_n40'],
            'dsr_nnom266': _psr_and_dsr(d_s, n_trials=266)['dsr_n40'],
        })

    # Pairwise daily correlation matrix across the key distinct flagships
    key_names = [
        n for n in (
            'BASE_Hier2L_Bal8p5',
            'Opt09_PlateauAvg6_Bal8p5',
            'Opt07_R4_PreReg40F_TripleCrown',
            'Opt07_R4_Hier2L_LowK12',
            'Opt02_ModeAv2_Hier2L_Bal8p5_1h',
            'Opt08_Opt09P6_AdapTWAP_1h',
            'Opt08_OrthoMeta50_50_1h',
        ) if n in daily_returns
    ]
    corr_mat = {
        a: {b: round(float(np.corrcoef(daily_returns[a], daily_returns[b])[0, 1]), 3) for b in key_names}
        for a in key_names
    }

    report = {
        'round': 15,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'n_candidates_audited': len(leaderboard),
        'leaderboard': leaderboard,
        'cross_agent_corr_matrix': corr_mat,
    }
    (out_dir / 'ROUND_15_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_15_SUMMARY.md').write_text(render_round15_markdown(report), encoding='utf-8')
    return report


def render_round15_markdown(report: dict[str, Any]) -> str:
    lb = report['leaderboard']
    cm = report['cross_agent_corr_matrix']

    lines = [
        '# Opt-09 Round 15: Independent Cross-Agent Unified Mechanistic Leaderboard (Opt-02 / Opt-07 / Opt-08 / Opt-09)',
        '',
        '> Every candidate audited identically on frozen `<= 2026-09-01` bundles (`u16` 4h & 1h): hard C0 compliance, 9-factor HAC residual alpha, matched-execution linear head-to-head, tail kurtosis/smoothness, crisis-alpha, and Opt-10-aligned `DSR(132/266)`.',
        '',
        '## 1. Master Performance, C0 & Risk-Adjusted Leaderboard',
        '',
        '| Candidate | Agent | Freq | C0 | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | Martin | TO/yr | Bear SR | JulAug26 | MaxNet | DSR(132/266) |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in lb:
        c0s = 'PASS' if r['c0_pass'] else 'FAIL'
        lines.append(
            f"| {r['name']} | {r['agent']} | {r['freq']} | {c0s} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | "
            f"{r['sr_3x']:.2f} | {r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | "
            f"{r['calmar_1x']:.2f} | {r['martin']:.1f} | {r['to_yr']:.1f} | {r['bear_sr_1x']:.2f} | "
            f"{r['julaug26_sr_1x']:+.2f} | {r['max_abs_net']:.4f} | {r['dsr_neff132']:.3f}/{r['dsr_nnom266']:.3f} |"
        )

    lines.extend([
        '',
        '## 2. Independent Mechanistic Integrity X-Ray (Factor Spanning, Tail Kurtosis, Linear Head-to-Head & Crisis Alpha)',
        '',
        '| Candidate | 9F R² | 9F α%/yr (t_NW) | RL>Lin4 t_NW | Memmel z | ExTop10d SR | Skew | Kurt | Rev24h t | BTC β | LV β | BTC Crash10% | Alt Sqz10% |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for r in lb:
        lines.append(
            f"| {r['name']} | {r['span9f_r2']:.2f} | {r['alpha9f_ann_pct']:+.1f}% ({r['alpha9f_t_nw']:+.2f}) | "
            f"{r['alpha_over_lin4_t_nw']:+.2f} | {r['memmel_z_vs_lin4']:+.2f} | {r['ex_top10d_sr']:.2f} | "
            f"{r['daily_skew']:+.2f} | {r['daily_excess_kurt']:.2f} | {r['t_rev24h']:+.1f} | "
            f"{r['beta_btc']:+.3f} | {r['beta_lowvol']:+.3f} | {r['btc_crash10_mean_pct']:+.3f}% | {r['alt_sqz10_mean_pct']:+.3f}% |"
        )

    lines.extend([
        '',
        '## 3. Cross-Agent Daily Return Correlation Matrix',
        '',
    ])
    cols = list(cm.keys())
    if cols:
        lines.append('| Strategy | ' + ' | '.join(c[:18] for c in cols) + ' |')
        lines.append('|---|' + '|'.join('---:' for _ in cols) + '|')
        for a in cols:
            lines.append(f"| {a[:26]} | " + ' | '.join(f"{cm[a][b]:.3f}" for b in cols) + ' |')

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 15 Cross-Agent Unified Mechanistic Leaderboard')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round15(args.out_dir)
    print(f"Saved Round 15 report to {args.out_dir / 'ROUND_15_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

"""Opt-09 Round 8: Strictly Causal Zero-Shot `u60 -> u16` Transfer Feature-Mask &
Horizon Validation (Pre-GPU Proof-of-Concept for V17 Training).

Zero OOS peeking: tests BOTH pre-registered economic masks (`mom_1, mom_2, mom_6, rk_m6`),
strictly Pre-OOS (2021-2023) domain-flip masks, AND strictly per-fold causal `[train_start..train_end)`
automatic domain-shift detectors in double-purged walk-forward `u60 -> u16` zero-shot transfer!

Strictly operates ONLY on frozen `<= 2026-09-01` bundles (`u16` & `u60`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    ODD_CHANNEL_NAMES,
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
    rollout_linear_actor_walkforward,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r7 import (
    PRE_OOS_END,
    PRE_OOS_START,
    slice_bundle_by_indices,
)

# Pre-registered pure economic-horizon mask (ZERO data peeking: drops only 4h-24h micro-return channels!)
MICRO4_PREREG_MASK: tuple[int, ...] = (0, 1, 2, 14)  # mom_1, mom_2, mom_6, rk_m6
R7_DIAGNOSTIC_7CH_MASK: tuple[int, ...] = (0, 1, 2, 14, 22, 30, 33)


def detect_causal_domain_flip_channels(
    b_u16: CryptoMarketBundle,
    b_u44: CryptoMarketBundle,
    t_start: int,
    t_end: int,
    *,
    horizon_bars: int = 6,
    gap_thresh: float = 0.008,
) -> list[int]:
    """Strictly causal domain-flip detector using ONLY bars `[t_start .. t_end - horizon_bars)`.

    Flags channels where U16 and U44 forward cross-sectional ICs have opposite sign (or large
    sign-flip gap > gap_thresh) inside the strictly historical training window.
    """
    t_hi = max(t_start + 32, t_end - horizon_bars)
    if t_hi <= t_start + 16:
        return []

    def _window_ic(b: CryptoMarketBundle) -> np.ndarray:
        T, N = b.ret1.shape
        tot_r = np.asarray(b.ret1[:t_end], dtype=np.float64) - np.asarray(b.funding[:t_end], dtype=np.float64)
        vol = np.maximum(np.asarray(b.vol_ref[:t_end], dtype=np.float64), 0.005)
        al = np.asarray(b.alive[:t_end], dtype=bool)
        Xo = np.asarray(b.X_odd[:t_end], dtype=np.float64)

        cs = np.zeros((t_end + 1, N), dtype=np.float64)
        cs[1:] = np.cumsum(tot_r, axis=0)
        idx = np.arange(t_start, t_hi)
        fwd = (cs[idx + 1 + horizon_bars] - cs[idx + 1]) / (vol[idx] * math.sqrt(float(horizon_bars)))
        al_v = al[idx]
        cnt = np.maximum(np.sum(al_v, axis=1, keepdims=True).astype(np.float64), 1.0)
        y = np.where(al_v, fwd, 0.0)
        y = np.where(al_v, y - np.sum(y, axis=1, keepdims=True) / cnt, 0.0)
        y_sd = np.sqrt(np.maximum(np.sum(y * y, axis=1) / cnt[:, 0], 1e-12))

        ics = np.zeros(40, dtype=np.float64)
        for ch in range(40):
            x = np.where(al_v, Xo[idx, :, ch], 0.0)
            x = np.where(al_v, x - np.sum(x, axis=1, keepdims=True) / cnt, 0.0)
            x_sd = np.sqrt(np.maximum(np.sum(x * x, axis=1) / cnt[:, 0], 1e-12))
            cov = np.sum(x * y, axis=1) / cnt[:, 0]
            bar_ic = np.divide(cov, x_sd * y_sd, out=np.zeros_like(cov), where=(x_sd > 1e-8) & (y_sd > 1e-8))
            ics[ch] = float(np.mean(bar_ic))
        return ics

    ic16 = _window_ic(b_u16)
    ic44 = _window_ic(b_u44)
    flagged = [
        ch for ch in range(40)
        if (ic16[ch] * ic44[ch] <= 0.0) and (abs(ic16[ch] - ic44[ch]) >= float(gap_thresh))
    ]
    return flagged


def fit_causal_walkforward_ridge_transfer(
    b_train: CryptoMarketBundle,
    *,
    fold_mask_channels: list[list[int]] | None = None,
    horizon_bars: int = 6,
    ridge_lam: float = 5000.0,
) -> list[np.ndarray]:
    """Strictly double-purged walk-forward Ridge fit on `b_train` with optional per-fold masked channels.

    Uses ONLY `[sp.train_start .. sp.train_end - horizon_bars)` per fold (ZERO validation or OOS leakage!).
    """
    splits = compute_crypto_fold_splits(b_train.timestamps, end_exclusive=OOS_END)
    Xo = np.asarray(b_train.X_odd, dtype=np.float64)
    al = np.asarray(b_train.alive, dtype=bool)
    tot_r = np.asarray(b_train.ret1, dtype=np.float64) - np.asarray(b_train.funding, dtype=np.float64)
    vol = np.maximum(np.asarray(b_train.vol_ref, dtype=np.float64), 0.005)
    T, N = tot_r.shape

    cs = np.zeros((T + 1, N), dtype=np.float64)
    cs[1:] = np.cumsum(tot_r, axis=0)
    idx = np.arange(T)
    end_idx = np.minimum(idx + horizon_bars, T)
    fwd_r = cs[end_idx] - cs[np.minimum(idx + 1, T)]
    y_raw = np.where(al, fwd_r / (vol * math.sqrt(float(horizon_bars))), 0.0)
    cnt = np.maximum(np.sum(al, axis=1, keepdims=True).astype(np.float64), 1.0)
    y_cs = np.where(al, y_raw - np.sum(y_raw, axis=1, keepdims=True) / cnt, 0.0)

    coefs: list[np.ndarray] = []
    for fi, sp in enumerate(splits):
        t_hi = max(sp.train_start + 32, sp.train_end - horizon_bars)
        sl = slice(sp.train_start, t_hi)
        m = al[sl].reshape(-1)
        X_tr = Xo[sl].reshape(-1, 40)[m].copy()
        y_tr = y_cs[sl].reshape(-1)[m]

        masked = set(fold_mask_channels[fi]) if (fold_mask_channels is not None and fi < len(fold_mask_channels)) else set()
        if masked:
            for ch in masked:
                X_tr[:, ch] = 0.0

        gram = X_tr.T @ X_tr + float(ridge_lam) * np.eye(40, dtype=np.float64)
        beta = np.linalg.solve(gram, X_tr.T @ y_tr)
        if masked:
            for ch in masked:
                beta[ch] = 0.0
        norm = float(np.linalg.norm(beta))
        if norm > 1e-12:
            beta = beta / norm
        coefs.append(beta)
    return coefs


def run_round8(
    out_dir: Path,
    *,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b16 = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    b60 = load_crypto_bundle(cache_path=bundle_dir / 'u60_binance_4h_bundle.npz')
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    b44 = slice_bundle_by_indices(b60, u44_idx)

    factor_bundle = build_causal_canonical_factors(b16, start=OOS_START, end=OOS_END)
    regime_masks_4h = build_causal_regime_masks_4h(b16, factor_bundle['oix'])
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    X_1d = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)].to_numpy(dtype=np.float64)
    common_days = factor_bundle['df_1d_gross'].index

    splits = compute_crypto_fold_splits(b16.timestamps, end_exclusive=OOS_END)

    # Strictly Pre-OOS (2021-2023) domain-flip detection (ZERO 2024-2026 peeking!)
    pre_s = int(b16.timestamps.searchsorted(pd.Timestamp(PRE_OOS_START), side='left'))
    pre_e = int(b16.timestamps.searchsorted(pd.Timestamp(PRE_OOS_END), side='left'))
    pre_oos_flips_24h = detect_causal_domain_flip_channels(b16, b44, pre_s, pre_e, horizon_bars=6, gap_thresh=0.008)
    pre_oos_flips_7d = detect_causal_domain_flip_channels(b16, b44, pre_s, pre_e, horizon_bars=42, gap_thresh=0.012)
    pre_oos_union = sorted(set(pre_oos_flips_24h) | set(pre_oos_flips_7d))

    # Strictly Per-Fold Causal domain-flip detection inside each fold's [train_start..train_end)
    per_fold_flips: list[list[int]] = []
    for sp in splits:
        f24 = detect_causal_domain_flip_channels(b16, b44, sp.train_start, sp.train_end, horizon_bars=6, gap_thresh=0.008)
        f7d = detect_causal_domain_flip_channels(b16, b44, sp.train_start, sp.train_end, horizon_bars=42, gap_thresh=0.012)
        per_fold_flips.append(sorted(set(f24) | set(f7d)))

    def _eval_u16(label: str, w_u16: np.ndarray, meta_extra: dict[str, Any]) -> dict[str, Any]:
        ev = eval_crypto_weight_matrix(b16, w_u16, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w_u16, b16, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        sp = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        return {
            'arm': label,
            **meta_extra,
            'sr_0x': sb['sharpe_4h_0x'],
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'be_x': sb['break_even_x'],
            'ann_ret_1x_pct': c1['ann_ret_pct'],
            'mdd_1x_pct': c1['mdd_pct'],
            'calmar_1x': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'xrp_pct': sb['xrp_net_pnl_pct'],
            'bear_sr_1x': ev['bear_sr_1x'],
            'julaug26_sr_1x': ev['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'squeeze_top10_sr_1x': round(sqz_sr, 3),
            'beta_rev24h': sp['factors']['F_REV_24H']['beta'],
            't_rev24h': sp['factors']['F_REV_24H']['t_stat_nw'],
            'alpha9f_ann_pct': sp['alpha_ann_pct'],
            'alpha9f_t_nw': sp['alpha_residual_t_stat'],
            'dsr_neff132': _psr_and_dsr(d_s, n_trials=132)['dsr_n40'],
            'dsr_nnom266': _psr_and_dsr(d_s, n_trials=266)['dsr_n40'],
        }

    env_cfg = CryptoEnvConfig(max_net=0.05)
    rows: list[dict[str, Any]] = []

    for h_bars, h_lbl in ((6, 'H24h'), (42, 'H7d')):
        arms = [
            (f'{h_lbl}_U16_Native_All40', b16, None, 'u16_native', 'none'),
            (f'{h_lbl}_U60_Transfer_All40', b60, None, 'u60_transfer', 'none'),
            (f'{h_lbl}_U60_Transfer_PreRegMicro4', b60, [list(MICRO4_PREREG_MASK)] * 6, 'u60_transfer', 'prereg_micro4'),
            (f'{h_lbl}_U60_Transfer_PreOOS2123Mask', b60, [pre_oos_union] * 6, 'u60_transfer', 'pre_oos_2123'),
            (f'{h_lbl}_U60_Transfer_PerFoldCausalMask', b60, per_fold_flips, 'u60_transfer', 'per_fold_causal'),
            (f'{h_lbl}_U60_Transfer_Diag7ChMask', b60, [list(R7_DIAGNOSTIC_7CH_MASK)] * 6, 'u60_transfer', 'r7_diag_7ch'),
        ]
        for arm_name, b_tr, fmask, train_src, mask_kind in arms:
            coefs = fit_causal_walkforward_ridge_transfer(
                b_tr, fold_mask_channels=fmask, horizon_bars=h_bars, ridge_lam=5000.0,
            )
            w_raw = rollout_linear_actor_walkforward(b16, coefs, env_cfg=env_cfg, scale=1.5)
            w_ps = apply_causal_prestagger_v6_volceil_v2(
                b16, w_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
            )
            rows.append(_eval_u16(f'{arm_name}_RawExec', w_raw, {'horizon': h_lbl, 'train_src': train_src, 'mask': mask_kind, 'exec': 'raw'}))
            rows.append(_eval_u16(f'{arm_name}_PreStag8p5', w_ps, {'horizon': h_lbl, 'train_src': train_src, 'mask': mask_kind, 'exec': 'prestag8p5'}))

    report = {
        'round': 8,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'pre_oos_detected_flips_2021_2023': {
            'horizon_24h_ch': pre_oos_flips_24h,
            'horizon_24h_names': [ODD_CHANNEL_NAMES[i] for i in pre_oos_flips_24h],
            'horizon_7d_ch': pre_oos_flips_7d,
            'horizon_7d_names': [ODD_CHANNEL_NAMES[i] for i in pre_oos_flips_7d],
            'union_ch': pre_oos_union,
            'union_names': [ODD_CHANNEL_NAMES[i] for i in pre_oos_union],
        },
        'per_fold_causal_detected_flips': {
            sp.refit: [ODD_CHANNEL_NAMES[i] for i in per_fold_flips[fi]]
            for fi, sp in enumerate(splits)
        },
        'transfer_arms': rows,
    }
    (out_dir / 'ROUND_8_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_8_SUMMARY.md').write_text(render_round8_markdown(report), encoding='utf-8')
    return report


def render_round8_markdown(report: dict[str, Any]) -> str:
    po = report['pre_oos_detected_flips_2021_2023']
    pf = report['per_fold_causal_detected_flips']
    rows = report['transfer_arms']

    lines = [
        '# Opt-09 Round 8: Zero-Shot `u60 -> u16` Transfer Feature-Mask & Horizon Proof-of-Concept (Strictly Causal)',
        '',
        '> Zero OOS peeking: tests pre-registered `Micro4` mask (`mom_1, mom_2, mom_6, rk_m6`), strictly Pre-OOS (`2021–2023`) detected domain-flip mask, and strictly per-fold causal `[train_start..train_end)` automatic mask in double-purged walk-forward `u60 -> u16` zero-shot transfer!',
        '',
        '## 1. Strictly Pre-OOS (`2021–2023`) & Per-Fold Causal Domain-Flip Channels Detected (ZERO 2024–2026 Peeking!)',
        '',
        f"- **Pre-OOS `2021–2023` 24h flips**: `{po['horizon_24h_names']}` (`ch={po['horizon_24h_ch']}`).",
        f"- **Pre-OOS `2021–2023` 7d flips**: `{po['horizon_7d_names']}` (`ch={po['horizon_7d_ch']}`).",
        f"- **Pre-OOS `2021–2023` Union**: `{po['union_names']}` (`ch={po['union_ch']}`).",
        f"- **Per-Fold Causal Flips (Fold 0 `2024-01` -> Fold 5 `2026-07`)**:",
    ]
    for r_str, names in pf.items():
        lines.append(f"  - `{r_str}`: `{names}`")

    for exec_tag, title in (('raw', '2. Zero-Shot `u60 -> u16` Transfer Results — Raw `CorrSqueeze` Execution'), ('prestag8p5', '3. Zero-Shot `u60 -> u16` Transfer Results — `PreStagV6_VolCeil(8.5%)` Execution')):
        lines.extend([
            '',
            f'## {title}',
            '',
            '| Arm | Horizon | 0x SR | 1x SR | 2x SR | BE x | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | Rev24h β(t) | 9F α t_NW |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|',
        ])
        for r in rows:
            if r['exec'] != exec_tag:
                continue
            lines.append(
                f"| {r['arm']} | {r['horizon']} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | "
                f"{r['be_x']:.2f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | {r['to_yr']:.1f} | "
                f"{r['ex_trx_1x']:.2f} | {r['xrp_pct']:+.1f} | {r['bear_sr_1x']:.2f} | {r['julaug26_sr_1x']:+.2f} | "
                f"{r['squeeze_top10_sr_1x']:+.2f} | {r['beta_rev24h']:+.3f}({r['t_rev24h']:+.1f}) | {r['alpha9f_t_nw']:+.2f} |"
            )

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 8 Zero-Shot u60->u16 Feature-Mask Validation')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round8(args.out_dir)
    print(f"Saved Round 8 report to {args.out_dir / 'ROUND_8_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

"""Opt-09 Round 9: Opening the FiLM / StreamNorm Black Box —
Exact Sign-Odd Bilinear (`X_odd x X_even`) Interaction Extraction, Conditional Regime
Factor-Slope Stratification, and 4-Part MDP Policy Variance Partition.

Answers: What exact human-readable nonlinear trading rules did our Deep RL champions learn,
and how much of their policy is:
  (1) Static Linear X_odd signals,
  (2) Instantaneous FiLM State-Conditioned Interactions (X_odd x X_even),
  (3) Dynamic-Programming Portfolio Memory / Cost-Aware Inertia (w_{t-1}, dw_{t-1}), vs
  (4) Higher-Order Deep Neural Nonlinearity?

Strictly operates ONLY on frozen `<= 2026-09-01` bundle & checkpoints.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_4H,
    OOS_END,
    OOS_START,
    build_causal_canonical_factors,
    newey_west_multifactor_regression,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _bar_returns_4h,
    _compound_daily,
)

# 6 interpretable canonical sign-ODD economic signals (strictly sign-odd!)
CORE_ODD_SPECS: tuple[tuple[str, int, float], ...] = (
    ('S_CARRY', 24, -1.0),       # -rk_f42 (funding carry)
    ('S_CARRY28D', 25, -1.0),    # -rk_f168 (slow carry)
    ('S_BASIS', 29, -1.0),       # -rk_prem6 (basis reversion)
    ('S_CROWD', 34, -1.0),       # -rk_ls_top (top-trader crowd fade)
    ('S_IDIOMOM', 18, 1.0),      # +rk_id42 (7d idiosyncratic momentum)
    ('S_MOM21D', 17, 1.0),       # +rk_m126 (21d momentum)
    ('S_REV24H', 14, -1.0),      # -rk_m6 (24h short-term reversal)
)

# 7 interpretable canonical sign-EVEN conditioning states (strictly sign-even!)
CORE_EVEN_SPECS: tuple[tuple[str, int], ...] = (
    ('E_VOL_ABS', 2),            # v_abs (absolute coin vol level)
    ('E_VOL_RATIO', 0),          # vrat_1 (fast/slow vol spike)
    ('E_LIQ_RANK', 6),           # qv_rk (liquidity rank: mega-cap vs mid-cap)
    ('E_OI_CHG7D', 8),           # oi_d42 (7d open-interest expansion)
    ('E_FUND_ABS', 10),          # f_abs (magnitude of funding stress)
    ('E_DISP_MOM', 14),          # disp_m42 (cross-sectional dispersion)
    ('E_MKT_TURB', 20),          # mkt_turb (market turbulence shock)
)


def _demean_alive(arr: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Cross-sectionally demean [T, N] array across alive coins per bar (preserves exact sign-oddness)."""
    al = np.asarray(alive, dtype=bool)
    a = np.where(al, np.asarray(arr, dtype=np.float64), 0.0)
    cnt = np.maximum(np.sum(al, axis=1, keepdims=True).astype(np.float64), 1.0)
    return np.where(al, a - np.sum(a, axis=1, keepdims=True) / cnt, 0.0)


def build_signodd_bilinear_design(
    bundle: CryptoMarketBundle,
    prev_ix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Construct standardized sign-ODD core signals [T, N, K_o] and sign-ODD bilinear interactions [T, N, K_o*K_e].

    Every column is strictly cross-sectionally demeaned & sign-ODD in X_odd (since Odd * Even is Odd!).
    """
    al = np.asarray(bundle.alive[prev_ix], dtype=bool)
    Xo = np.asarray(bundle.X_odd[prev_ix], dtype=np.float64)
    Xe = np.asarray(bundle.X_even[prev_ix], dtype=np.float64)
    inv_v = np.where(al, 1.0 / np.maximum(np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64), 0.005), 0.0)
    # Normalize inv_v cross-sectionally per bar so unit scale is clean
    mean_iv = np.sum(inv_v, axis=1, keepdims=True) / np.maximum(np.sum(al, axis=1, keepdims=True), 1.0)
    inv_v_norm = np.divide(inv_v, np.maximum(mean_iv, 1e-8), out=np.zeros_like(inv_v), where=al)

    odd_cols = []
    odd_names = []
    for name, ch, sgn in CORE_ODD_SPECS:
        sig = _demean_alive(sgn * Xo[:, :, ch] * inv_v_norm, al)
        sd = float(np.std(sig[al]))
        sig = sig / max(sd, 1e-8)
        odd_cols.append(sig)
        odd_names.append(name)
    O_mat = np.stack(odd_cols, axis=-1)  # [T, N, Ko]

    even_cols = []
    even_names = []
    for ename, ech in CORE_EVEN_SPECS:
        ev = np.where(al, Xe[:, :, ech], 0.0)
        # Standardize globally across alive entries (zero mean, unit std) so interaction slopes are directly comparable!
        mu_e = float(np.mean(ev[al]))
        sd_e = float(np.std(ev[al]))
        ev_z = np.where(al, (ev - mu_e) / max(sd_e, 1e-8), 0.0)
        even_cols.append(ev_z)
        even_names.append(ename)
    E_mat = np.stack(even_cols, axis=-1)  # [T, N, Ke]

    # Bilinear Odd x Even interaction tensor [T, N, Ko * Ke] (every channel strictly sign-ODD!)
    inter_cols = []
    inter_names = []
    for io, oname in enumerate(odd_names):
        for ie, ename in enumerate(even_names):
            prod = _demean_alive(O_mat[:, :, io] * E_mat[:, :, ie], al)
            sd_p = float(np.std(prod[al]))
            inter_cols.append(prod / max(sd_p, 1e-8))
            inter_names.append(f'{oname}__x__{ename}')
    I_mat = np.stack(inter_cols, axis=-1)
    return O_mat, I_mat, odd_names, inter_names


def decompose_policy_4part_hierarchy(
    w_full: np.ndarray,
    bundle: CryptoMarketBundle,
    oix: np.ndarray,
    prev_ix: np.ndarray,
    O_mat: np.ndarray,
    I_mat: np.ndarray,
    odd_names: list[str],
    inter_names: list[str],
) -> dict[str, Any]:
    """4-Part Nested Policy Variance Partition:
      Stage 1: Linear Core Economic Signals (`X_odd` 7 core)
      Stage 2: + Bilinear FiLM State Conditioning (`X_odd x X_even`, 49 interactions)
      Stage 3: + All 40 Linear `X_odd` channels
      Stage 4: + MDP Portfolio Memory (`w_{t-1}`, `w_{t-6}` = 24h lag) -> Cost-aware dynamic-programming inertia!
    Also extracts the top human-readable `Odd x Even` FiLM interaction laws!
    """
    al = np.asarray(bundle.alive[prev_ix], dtype=bool)
    we = np.asarray(w_full[prev_ix], dtype=np.float64).copy()
    if oix[0] == 0:
        we[0] = 0.0
    T_oos, N = we.shape

    # Portfolio memory lags (strictly causal: bar t-1 and bar t-6 = 24h prior)
    w_lag1 = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    w_lag6 = np.vstack([np.zeros((6, N), dtype=np.float64), we[:-6]])
    dw_lag1 = w_lag1 - np.vstack([np.zeros((2, N), dtype=np.float64), we[:-2]])

    # Standardize target weight across alive entries so standardized betas are immediately interpretable
    mask = al.reshape(-1)
    y_raw = we.reshape(-1)[mask]
    y_sd = max(float(np.std(y_raw)), 1e-12)
    y = (y_raw - float(np.mean(y_raw))) / y_sd
    y_ss = float(np.sum(y ** 2))

    X_lin7 = O_mat.reshape(-1, O_mat.shape[-1])[mask]
    X_inter = I_mat.reshape(-1, I_mat.shape[-1])[mask]

    # All 40 X_odd inverse-vol demeaned
    Xo = np.asarray(bundle.X_odd[prev_ix], dtype=np.float64)
    inv_v = np.where(al, 1.0 / np.maximum(np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64), 0.005), 0.0)
    Xo_iv = Xo * inv_v[:, :, None]
    cnt = np.maximum(np.sum(al, axis=1, keepdims=True).astype(np.float64), 1.0)[:, :, None]
    Xo_iv = np.where(al[:, :, None], Xo_iv - np.sum(Xo_iv, axis=1, keepdims=True) / cnt, 0.0)
    X_lin40 = Xo_iv.reshape(-1, 40)[mask]
    X_mem = np.column_stack([
        w_lag1.reshape(-1)[mask] / y_sd,
        w_lag6.reshape(-1)[mask] / y_sd,
        dw_lag1.reshape(-1)[mask] / y_sd,
    ])

    def _fit_r2(X: np.ndarray, ridge: float = 1e-4) -> tuple[float, np.ndarray, np.ndarray]:
        gram = X.T @ X + ridge * np.eye(X.shape[1], dtype=np.float64)
        beta = np.linalg.solve(gram, X.T @ y)
        pred = X @ beta
        r2 = float(1.0 - np.sum((y - pred) ** 2) / max(y_ss, 1e-12))
        return r2, beta, pred

    r2_s1_lin7, b_lin7, pred_lin7 = _fit_r2(X_lin7)
    X_s2 = np.hstack([X_lin7, X_inter])
    r2_s2_bilin, b_s2, pred_bilin = _fit_r2(X_s2)
    X_s3 = np.hstack([X_lin40, X_inter])
    r2_s3_all40_bilin, _, _ = _fit_r2(X_s3)
    X_s4 = np.hstack([X_s3, X_mem])
    r2_s4_full_mdp, b_s4, _ = _fit_r2(X_s4)

    # Also compute PnL & Sharpe of the Stage-1 Linear Surrogate vs Stage-2 Bilinear FiLM Surrogate!
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)

    def _surrogate_sr(pred_flat: np.ndarray) -> dict[str, float]:
        w_s = np.zeros((T_oos, N), dtype=np.float64)
        w_s.reshape(-1)[mask] = pred_flat * y_sd
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), w_s[:-1]])
        dw = np.abs(w_s - wp)
        gr = np.sum(w_s * (r_oos - f_oos), axis=1)
        c1 = FEE_RATE * np.sum(dw, axis=1) + IMPACT_COEF_4H * np.sum(sig_oos * (dw ** 1.5), axis=1)
        nr = gr - c1
        sd0 = float(np.std(gr, ddof=1))
        sd1 = float(np.std(nr, ddof=1))
        return {
            'sr_0x': round(float(np.mean(gr) / sd0 * math.sqrt(BARS_PER_YEAR)) if sd0 > 1e-12 else 0.0, 3),
            'sr_1x': round(float(np.mean(nr) / sd1 * math.sqrt(BARS_PER_YEAR)) if sd1 > 1e-12 else 0.0, 3),
        }

    # Extract Top 12 Bilinear Odd x Even Interaction Laws (ranked by |standardized beta|)
    n_odd = len(odd_names)
    b_inter = b_s2[n_odd:]
    # Compute marginal R^2 / standardized effect of each interaction
    inter_ranking = sorted(
        [(inter_names[k], float(b_inter[k])) for k in range(len(inter_names))],
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )

    # Also group total interaction L2 weight by Even conditioning variable (WHICH Even state drives FiLM most?)
    even_importance: dict[str, float] = {}
    for ename, _ in CORE_EVEN_SPECS:
        vals = [b_inter[k] ** 2 for k, nm in enumerate(inter_names) if nm.endswith(f'__x__{ename}')]
        even_importance[ename] = round(float(math.sqrt(sum(vals))), 4)
    even_importance = dict(sorted(even_importance.items(), key=lambda kv: kv[1], reverse=True))

    return {
        'r2_stage1_lin7_core': round(r2_s1_lin7, 4),
        'r2_stage2_plus_film_interactions': round(r2_s2_bilin, 4),
        'delta_r2_film_interactions': round(r2_s2_bilin - r2_s1_lin7, 4),
        'r2_stage3_all40_plus_film': round(r2_s3_all40_bilin, 4),
        'r2_stage4_plus_mdp_memory': round(r2_s4_full_mdp, 4),
        'delta_r2_mdp_memory': round(r2_s4_full_mdp - r2_s3_all40_bilin, 4),
        'unexplained_deep_residual_share_pct': round((1.0 - r2_s4_full_mdp) * 100.0, 2),
        'linear_core_betas_std': {odd_names[i]: round(float(b_lin7[i]), 4) for i in range(n_odd)},
        'surrogate_stage1_lin7_sr': _surrogate_sr(pred_lin7),
        'surrogate_stage2_film_bilin_sr': _surrogate_sr(pred_bilin),
        'even_conditioning_importance_l2': even_importance,
        'top_12_film_interactions_std': {k: round(v, 4) for k, v in inter_ranking[:12]},
        'mdp_memory_lag1_beta': round(float(b_s4[-3]), 4),
        'mdp_memory_lag6_beta': round(float(b_s4[-2]), 4),
    }


def conditional_tier_and_regime_split(
    w_full: np.ndarray,
    bundle: CryptoMarketBundle,
    factor_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Stratify OOS execution by Liquidity Tier (Mega-Cap Top 6 vs Mid-Cap 10) and Volatility / Funding Regimes."""
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    ts_oos = factor_bundle['ts_oos']
    we = np.asarray(w_full[prev_ix], dtype=np.float64).copy()
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    net_mat = we * (r_oos - f_oos) - (FEE_RATE * dw + IMPACT_COEF_4H * sig_oos * (dw ** 1.5))

    # 1. Mega-Cap Liquid Tier (BTC, ETH, SOL, BNB, XRP, DOGE) vs Mid-Cap 10 Tier
    mega_syms = {'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'DOGEUSDT'}
    mega_mask = np.array([s in mega_syms for s in bundle.symbols], dtype=bool)
    mid_mask = ~mega_mask

    def _tier_stats(cmask: np.ndarray) -> dict[str, float]:
        sub_bar = np.sum(net_mat[:, cmask], axis=1)
        sd = float(np.std(sub_bar, ddof=1))
        sr = float(np.mean(sub_bar) / sd * math.sqrt(BARS_PER_YEAR)) if sd > 1e-12 else 0.0
        gross_share = float(np.sum(np.abs(we[:, cmask])) / max(float(np.sum(np.abs(we))), 1e-12) * 100.0)
        # Cross-sectional signal correlations inside this coin tier
        w_t = we[:, cmask].reshape(-1)
        xo_t = bundle.X_odd[prev_ix][:, cmask, :]
        def _cc(ch: int, sgn: float) -> float:
            v = (sgn * xo_t[:, :, ch]).reshape(-1)
            sw, sv = float(np.std(w_t)), float(np.std(v))
            return round(float(np.corrcoef(w_t, v)[0, 1]) if (sw > 1e-12 and sv > 1e-12) else 0.0, 3)
        return {
            'n_coins': int(np.sum(cmask)),
            'sharpe_4h_1x': round(sr, 3),
            'net_pnl_pct': round(float(np.sum(sub_bar) * 100.0), 2),
            'gross_share_pct': round(gross_share, 1),
            'corr_carry': _cc(24, -1.0),
            'corr_basis': _cc(29, -1.0),
            'corr_crowd': _cc(34, -1.0),
            'corr_idiomom': _cc(18, 1.0),
            'corr_rev24h': _cc(14, -1.0),
        }

    # 2. High-Vol vs Low-Vol Day Split & Frothy-Funding vs Calm-Funding Day Split (9-factor spanning in each half!)
    df_fac = factor_bundle['df_1d_gross'][list(CANONICAL_FACTOR_NAMES)]
    common_days = df_fac.index
    X_1d = df_fac.to_numpy(dtype=np.float64)
    nr_4h = np.sum(net_mat, axis=1)
    d_net = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)

    # Daily mean v_abs (ch 2) and f_abs (ch 10) from X_even (strictly causal bar t-1)
    v_abs_1d = pd.Series(np.mean(bundle.X_even[prev_ix, :, 2], axis=1), index=ts_oos).resample('1D').mean().reindex(common_days).fillna(0.0).to_numpy()
    f_abs_1d = pd.Series(np.mean(bundle.X_even[prev_ix, :, 10], axis=1), index=ts_oos).resample('1D').mean().reindex(common_days).fillna(0.0).to_numpy()

    def _split_span(mask_hi: np.ndarray, label_hi: str, label_lo: str) -> dict[str, Any]:
        out_s = {}
        for lbl, m in ((label_hi, mask_hi), (label_lo, ~mask_hi)):
            y_s = d_net[m]
            X_s = X_1d[m]
            sp = newey_west_multifactor_regression(y_s, X_s, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
            sd = float(np.std(y_s, ddof=1))
            sr = float(np.mean(y_s) / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
            out_s[lbl] = {
                'n_days': int(np.sum(m)),
                'sr_1d_1x': round(sr, 2),
                'span9f_r2': sp['r2'],
                'alpha_ann_pct': sp['alpha_ann_pct'],
                'alpha_t_nw': sp['alpha_residual_t_stat'],
                'beta_carry': sp['factors']['F_CARRY']['beta'],
                'beta_basis': sp['factors']['F_BASIS_REV']['beta'],
                'beta_crowd': sp['factors']['F_CROWD_OI']['beta'],
                'beta_mom21d': sp['factors']['F_MOM_21D']['beta'],
                'beta_idio': sp['factors']['F_IDIO_MOM']['beta'],
                'beta_rev24h': sp['factors']['F_REV_24H']['beta'],
            }
        return out_s

    return {
        'liquidity_tier_split': {
            'MegaCap_6': _tier_stats(mega_mask),
            'MidCap_10': _tier_stats(mid_mask),
        },
        'vol_regime_split': _split_span(v_abs_1d >= float(np.median(v_abs_1d)), 'HighVol_Top50pct', 'LowVol_Bot50pct'),
        'funding_regime_split': _split_span(f_abs_1d >= float(np.median(f_abs_1d)), 'HighFunding_Top50pct', 'CalmFunding_Bot50pct'),
    }


def run_round9(
    out_dir: Path,
    *,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    factor_bundle = build_causal_canonical_factors(bundle, start=OOS_START, end=OOS_END)
    oix = factor_bundle['oix']
    prev_ix = factor_bundle['prev_ix']
    O_mat, I_mat, odd_names, inter_names = build_signodd_bilinear_design(bundle, prev_ix)

    targets = [
        ('V16_Fam1', ckpt_root / 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('V16_Fam2_BasisOnly', ckpt_root / 'v16/V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz', 'val_gated_weights'),
        ('V15_Fam1', ckpt_root / 'v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz', 'val_gated_weights'),
        ('Hier2L_Bal8p5_ORIG', ckpt_root / 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
        ('V17_Champ_StrictC0_Bal8p5', out_dir / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz', 'weights_4h'),
    ]

    models_out: dict[str, Any] = {}
    for name, path, key in targets:
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            w = np.asarray(z[key], dtype=np.float64)
        models_out[name] = {
            'policy_4part_partition': decompose_policy_4part_hierarchy(
                w, bundle, oix, prev_ix, O_mat, I_mat, odd_names, inter_names
            ),
            'conditional_splits': conditional_tier_and_regime_split(w, bundle, factor_bundle),
        }

    report = {
        'round': 9,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle.data_sha256,
        'models': models_out,
    }
    (out_dir / 'ROUND_9_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_9_SUMMARY.md').write_text(render_round9_markdown(report), encoding='utf-8')
    return report


def render_round9_markdown(report: dict[str, Any]) -> str:
    models = report['models']
    lines = [
        '# Opt-09 Round 9: Opening the FiLM Black Box — Exact `X_odd x X_even` Interaction Rules & 4-Part MDP Policy Partition',
        '',
        '> Strictly frozen `<= 2026-09-01` bundle & checkpoints ONLY. Every bilinear interaction column is strictly sign-ODD (`Odd x Even = Odd`) and cross-sectionally demeaned.',
        '',
        '## 1. Exact 4-Part Policy Weight Variance Partition (Linear vs FiLM Interactions vs MDP Memory)',
        '',
        '| Model | S1: Lin7 R² | S2: +FiLM R² | ΔR²(FiLM) | S3: All40+FiLM | S4: +MDP Mem R² | ΔR²(MDP Mem) | Deep Resid% | S1 Surr 1x SR | S2 FiLM Surr 1x SR | Lag-1 β |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, d in models.items():
        p = d['policy_4part_partition']
        lines.append(
            f"| {name} | {p['r2_stage1_lin7_core']:.3f} | {p['r2_stage2_plus_film_interactions']:.3f} | "
            f"+{p['delta_r2_film_interactions']:.3f} | {p['r2_stage3_all40_plus_film']:.3f} | "
            f"{p['r2_stage4_plus_mdp_memory']:.3f} | +{p['delta_r2_mdp_memory']:.3f} | "
            f"{p['unexplained_deep_residual_share_pct']:.1f}% | {p['surrogate_stage1_lin7_sr']['sr_1x']:.2f} | "
            f"{p['surrogate_stage2_film_bilin_sr']['sr_1x']:.2f} | {p['mdp_memory_lag1_beta']:.3f} |"
        )

    lines.extend([
        '',
        '## 2. Human-Readable FiLM Conditioning Rules Discovered (`Top 6 X_odd x X_even Standardized Betas`)',
        '',
    ])
    for name in ('V16_Fam1', 'V16_Fam2_BasisOnly', 'V17_Champ_StrictC0_Bal8p5'):
        if name not in models:
            continue
        p = models[name]['policy_4part_partition']
        top6 = list(p['top_12_film_interactions_std'].items())[:6]
        top_even = list(p['even_conditioning_importance_l2'].items())[:4]
        lines.append(f"- **`{name}`**: Top Even Drivers = `{top_even}` | Top 6 Interactions = `{top6}`.")

    lines.extend([
        '',
        '## 3. Liquidity-Tier Attribution (`MegaCap 6` vs `MidCap 10`) & Conditional Vol / Funding Regime Spanning',
        '',
        '| Model | MegaCap6 1x SR (PnL%, Share%) | MidCap10 1x SR (PnL%, Share%) | HiVol SR (α t) | LoVol SR (α t) | HiFund SR (α t) | CalmFund SR (α t) |',
        '|---|---|---|---|---|---|---|',
    ])
    for name, d in models.items():
        cs = d['conditional_splits']
        mc = cs['liquidity_tier_split']['MegaCap_6']
        md = cs['liquidity_tier_split']['MidCap_10']
        hv = cs['vol_regime_split']['HighVol_Top50pct']
        lv = cs['vol_regime_split']['LowVol_Bot50pct']
        hf = cs['funding_regime_split']['HighFunding_Top50pct']
        cf = cs['funding_regime_split']['CalmFunding_Bot50pct']
        lines.append(
            f"| {name} | {mc['sharpe_4h_1x']:.2f} ({mc['net_pnl_pct']:+.1f}%, {mc['gross_share_pct']:.0f}%) | "
            f"{md['sharpe_4h_1x']:.2f} ({md['net_pnl_pct']:+.1f}%, {md['gross_share_pct']:.0f}%) | "
            f"{hv['sr_1d_1x']:.2f} ({hv['alpha_t_nw']:+.2f}) | {lv['sr_1d_1x']:.2f} ({lv['alpha_t_nw']:+.2f}) | "
            f"{hf['sr_1d_1x']:.2f} ({hf['alpha_t_nw']:+.2f}) | {cf['sr_1d_1x']:.2f} ({cf['alpha_t_nw']:+.2f}) |"
        )

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 9 FiLM Odd-x-Even Interaction & MDP Memory Dissection')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round9(args.out_dir)
    print(f"Saved Round 9 report to {args.out_dir / 'ROUND_9_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

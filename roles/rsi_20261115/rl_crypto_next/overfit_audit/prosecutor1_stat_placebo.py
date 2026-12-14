"""Overfit Prosecutor 1: Adversarial Statistical Haircut, Adaptive Hill-Climbing,
2x2 Risk-vs-Exec Decomposition, 1h-vs-4h Variance-Ratio Inflation, Timing/Funding-Race
Audit, Shock-Date Removal, Disjoint-Universe (u44) Cold Replay & Synthetic Placebo Audit.

STRICT ISOLATION & INTEGRITY RULES:
  - Read-only on frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz`,
    `u60_binance_4h_bundle.npz`, `u16_binance_1h_bundle.npz`), V7-V16 / 1h Mode B v2
    checkpoints, and `opt_lab/` artifacts.
  - ZERO access to `blind_oos_audit/` or `rl_crypto_blind_oos_audit_results.json`.
  - Writes ONLY inside `roles/rsi_20261115/rl_crypto_next/overfit_audit/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR, PKG_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoMarketBundle,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.evolution_report import (
    compute_gmm_hac_sharpe_moments,
    load_live_oos_returns,
    make_circular_block_indices,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    ModeAV2Config,
    apply_1h_mode_a_v2,
    make_v22_legacy_config,
    make_v23_legacy_config,
)
from roles.rsi_20261115.rl_crypto_next.overfit_audit.audit_stats_utils import (
    binomial_exceedance_summary,
    exact_clopper_pearson_ci,
    phipson_smyth_p,
    resolve_git_metadata,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import signal_to_c0_weights
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    ORTHO_PHYSICS_V17_NONBASIS_IDX,
    compute_v17_new_physics_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    apply_causal_garch_dvol_tailcap_overlay,
    apply_coin_risk_parity_pre_deadband,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    TradeThrottleConfig,
    apply_causal_trade_throttle,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    apply_1h_causal_twap_slicer,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    rollout_linear_actor_walkforward,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r7 import (
    slice_bundle_by_indices,
)

AUDIT_DIR = Path(__file__).resolve().parent
OPT_LAB_DIR = PKG_DIR / 'opt_lab'
HOURLY_V2_DIR = NEXT_CKPT_ROOT / 'hourly_1h_v2'
REPO_ROOT = PKG_DIR.parents[2]

OOS_START = '2024-01-01'
OOS_END = '2026-09-01'
FEE_RATE = 0.0004
IMPACT_4H = 0.025
IMPACT_1H = 0.05

SUBPERIODS_6: tuple[tuple[str, str, str], ...] = (
    ('24H1', '2024-01-01', '2024-07-01'),
    ('24H2', '2024-07-01', '2025-01-01'),
    ('25H1', '2025-01-01', '2025-07-01'),
    ('25H2', '2025-07-01', '2026-01-01'),
    ('26H1', '2026-01-01', '2026-07-01'),
    ('26JulAug', '2026-07-01', '2026-09-01'),
)

# Frozen Opt-07 Round 4 TripleCrown CvxGARCH overlay parameters (ZERO retuning!)
OPT07_R4_TRIPLECROWN_CFG: dict[str, Any] = dict(
    stagger_bars=2,
    target_vol_ann=0.095,
    max_mult=2.0,
    min_mult=0.25,
    garch_hl=3.8,
    garch_L=18,
    garch_mult=1.24,
    garch_convex_k=1.8,
    garch_ratio_th=1.55,
    use_corr24=True,
    dvol_ceil_ratio=0.0,
    dd_throttle_k=0.0,
    cs_r1_thresh=2.7,
    cs_r1_k=1.3,
    shock_a_dn=0.35,
    vol_a_up=0.95,
    vol_a_dn=0.45,
    derisk_drop=0.14,
    w_db=0.007,
    post_heavy_side=True,
    max_net=0.05,
)

# Frozen Opt-07 R3 GARCH Bal_LowKurt overlay (for clean comparison vs R4 CvxGARCH)
OPT07_R3_GARCH_CFG: dict[str, Any] = dict(
    stagger_bars=2,
    target_vol_ann=0.095,
    max_mult=2.4,
    min_mult=0.25,
    garch_hl=4.0,
    garch_L=18,
    garch_mult=1.26,
    garch_convex_k=0.0,
    garch_ratio_th=1.60,
    use_corr24=True,
    dvol_ceil_ratio=0.0,
    dd_throttle_k=0.0,
    cs_r1_thresh=2.7,
    cs_r1_k=1.4,
    shock_a_dn=0.35,
    vol_a_up=0.95,
    vol_a_dn=0.45,
    derisk_drop=0.14,
    w_db=0.007,
    post_heavy_side=True,
    max_net=0.05,
)

# Locked Opt-08 FirmBlend config WITHOUT $25M ADV cap (isolates pure FirmBlend physics on u44 midcaps)
OPT08_FIRMBLEND_NO_ADVCAP_CFG = TradeThrottleConfig(
    band_mode='firm_blend',
    scale_mode='vol_gross',
    tau=0.35,
    gamma=0.85,
    firm_ratio=2.0,
    derisk_band_mult=0.30,
    sign_flip_bypass=True,
    gross_cut_bypass=0.90,
    vol_band_power=0.35,
    part_cap_aum=0.0,
    part_cap_frac=0.10,
    ex_ante_vol_norm_ann=0.0,
    net_proj_mode='heavy_side',
    max_net=0.05,
    zero_center_target=False,
    zero_center_output=False,
)


# ---------------------------------------------------------------------------
# Helpers: Exact Returns, Metrics, Bootstrap CIs, Statistical Haircuts
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sr(arr: np.ndarray, bpy: float = BARS_PER_YEAR) -> float:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) < 3:
        return 0.0
    sd = float(np.std(a, ddof=1))
    return float(np.mean(a) / sd * math.sqrt(float(bpy))) if sd > 1e-12 else 0.0


def _perf_summary(nr: np.ndarray, bpy: float = BARS_PER_YEAR) -> dict[str, float]:
    a = np.asarray(nr, dtype=np.float64)
    if len(a) < 3:
        return {'sr': 0.0, 'ann_ret_pct': 0.0, 'ann_vol_pct': 0.0, 'mdd_pct': 0.0, 'calmar': 0.0, 'ex_kurt': 0.0, 'skew': 0.0}
    sd = float(np.std(a, ddof=1))
    mu = float(np.mean(a))
    sr = (mu / sd * math.sqrt(float(bpy))) if sd > 1e-12 else 0.0
    eq = np.cumprod(np.maximum(1.0 + a, 1e-6))
    pk = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    yrs = float(len(a)) / float(bpy)
    ann_ret = float(((eq[-1] ** (1.0 / max(yrs, 1e-4))) - 1.0) * 100.0)
    ann_vol = float(sd * math.sqrt(float(bpy)) * 100.0)
    calmar = float(ann_ret / max(-mdd, 1e-4))
    z = (a - mu) / max(sd, 1e-12)
    exk = float(np.mean(z ** 4) - 3.0)
    sk = float(np.mean(z ** 3))
    return {
        'sr': round(sr, 4),
        'ann_ret_pct': round(ann_ret, 2),
        'ann_vol_pct': round(ann_vol, 2),
        'mdd_pct': round(mdd, 2),
        'calmar': round(calmar, 3),
        'ex_kurt': round(exk, 2),
        'skew': round(sk, 3),
    }


def extract_returns_and_components(
    bundle: CryptoMarketBundle | HourlyMarketBundle,
    weights: np.ndarray,
    *,
    timeframe: str = '4h',
    start: str = OOS_START,
    end: str = OOS_END,
    funding_lag_bars: int = 1,
) -> dict[str, Any]:
    """Exact 0x/1x/2x/3x return series + PnL decomposition matching core_env & data_1h.

    Args:
        funding_lag_bars: 1 = canonical simulator (`w[t-1]` pays `funding[t]`, 0ms race at 00/08/16 UTC);
                          2 = strict pre-settlement live reality (`w[t-2]` held at `t-1` close pays `funding[t]`).
    """
    bpy = BARS_PER_YEAR_1H if timeframe == '1h' else BARS_PER_YEAR
    impact_coef = IMPACT_1H if timeframe == '1h' else IMPACT_4H
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    fund_ix = np.maximum(oix - int(funding_lag_bars), 0)

    w = np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    we = w[prev_ix].copy()
    wf = w[fund_ix].copy()
    if oix[0] == 0:
        we[0] = 0.0
        wf[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    ts_oos = ts[oix]
    years = float(len(oix)) / float(bpy)

    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(wf * f_oos, axis=1)
    gross_bar = price_bar + fund_bar
    fee_bar = FEE_RATE * np.sum(dw, axis=1)
    imp_bar = impact_coef * np.sum(sig_oos * (dw ** 1.5), axis=1)
    cost_1x = fee_bar + imp_bar

    nr_0x = gross_bar
    nr_1x = gross_bar - cost_1x
    nr_2x = gross_bar - 2.0 * cost_1x
    nr_3x = gross_bar - 3.0 * cost_1x

    # Compound to aligned 4h UTC clock for apples-to-apples cross-timeframe comparison
    if timeframe == '1h':
        n4 = len(nr_1x) // 4
        r0_4h = np.prod(1.0 + nr_0x[: n4 * 4].reshape(n4, 4), axis=1) - 1.0
        r1_4h = np.prod(1.0 + nr_1x[: n4 * 4].reshape(n4, 4), axis=1) - 1.0
        r2_4h = np.prod(1.0 + nr_2x[: n4 * 4].reshape(n4, 4), axis=1) - 1.0
        r3_4h = np.prod(1.0 + nr_3x[: n4 * 4].reshape(n4, 4), axis=1) - 1.0
        ts_4h = ts_oos[0: n4 * 4: 4]
        # Lo-MacKinlay Variance Ratio VR(4h / 4*1h) & 1h lag-1 autocorrelation
        var_1h = float(np.var(nr_1x[: n4 * 4], ddof=1))
        var_4h = float(np.var(r1_4h, ddof=1))
        vr_4h_1h = float(var_4h / max(4.0 * var_1h, 1e-18))
        z1 = nr_1x - float(np.mean(nr_1x))
        ac1_1h = float(np.dot(z1[1:], z1[:-1]) / max(float(np.dot(z1, z1)), 1e-18))
        sr1_native = _sr(nr_1x, BARS_PER_YEAR_1H)
        sr1_4h = _sr(r1_4h, BARS_PER_YEAR)
        freq_inflation_1x = float(sr1_native - sr1_4h)
        sr0_native = _sr(nr_0x, BARS_PER_YEAR_1H)
        sr0_4h = _sr(r0_4h, BARS_PER_YEAR)
        freq_inflation_0x = float(sr0_native - sr0_4h)
    else:
        r0_4h, r1_4h, r2_4h, r3_4h = nr_0x, nr_1x, nr_2x, nr_3x
        ts_4h = ts_oos
        vr_4h_1h = 1.0
        ac1_1h = 0.0
        freq_inflation_1x = 0.0
        freq_inflation_0x = 0.0

    coin_net_1x = np.sum(
        we * r_oos - wf * f_oos - (FEE_RATE * dw + impact_coef * sig_oos * (dw ** 1.5)),
        axis=0,
    )
    ann_to = float(np.sum(dw) / max(years, 1e-4))
    max_abs_net = float(np.max(np.abs(np.sum(we, axis=1)))) if len(we) > 0 else 0.0
    sr0 = _sr(nr_0x, bpy)
    sr1 = _sr(nr_1x, bpy)
    be_x = float(sr0 / max(sr0 - sr1, 1e-8)) if sr0 > 0.0 else 0.0

    return {
        'timeframe': timeframe,
        'bpy': bpy,
        'ts_native': ts_oos,
        'ts_4h': ts_4h,
        'nr_0x': nr_0x,
        'nr_1x': nr_1x,
        'nr_2x': nr_2x,
        'nr_3x': nr_3x,
        'r0_4h': r0_4h,
        'r1_4h': r1_4h,
        'r2_4h': r2_4h,
        'r3_4h': r3_4h,
        'price_bar': price_bar,
        'fund_bar': fund_bar,
        'fee_bar': fee_bar,
        'imp_bar': imp_bar,
        'coin_net_1x': coin_net_1x,
        'ann_to_x': round(ann_to, 2),
        'be_x': round(be_x, 2),
        'max_abs_net': round(max_abs_net, 4),
        'vr_4h_vs_4x1h': round(vr_4h_1h, 4),
        'ac1_1h': round(ac1_1h, 4),
        'freq_inflation_0x_sr': round(freq_inflation_0x, 4),
        'freq_inflation_1x_sr': round(freq_inflation_1x, 4),
    }


def _load_npz_weights(path: Path, pref_keys: tuple[str, ...]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for k in pref_keys:
            if k in z:
                return np.asarray(z[k], dtype=np.float32)
        raise KeyError(f'None of {pref_keys} found in {path}; keys={list(z.keys())}')


def _expected_max_z(n_trials: int) -> float:
    if n_trials <= 1:
        return 0.0
    nd = NormalDist()
    g = 0.5772156649015329
    return (1.0 - g) * nd.inv_cdf(1.0 - 1.0 / float(n_trials)) + g * nd.inv_cdf(
        1.0 - 1.0 / (math.e * float(n_trials))
    )


def compute_cbb_ci_4h(r_4h: np.ndarray, boot_idx: np.ndarray) -> dict[str, Any]:
    """Exact 42-bar (7-day) Circular Block Bootstrap 95% CI on annualized 4h Sharpe."""
    r = np.asarray(r_4h, dtype=np.float64)
    samp = r[boot_idx]  # [B, T]
    mu = np.mean(samp, axis=1)
    sd = np.std(samp, axis=1, ddof=1)
    ann = math.sqrt(float(BARS_PER_YEAR))
    srs = np.where(sd > 1e-12, mu / np.where(sd > 1e-12, sd, 1.0) * ann, 0.0)
    n_boot = int(len(srs))
    ci_lo = round(float(np.percentile(srs, 2.5)), 3)
    ci_hi = round(float(np.percentile(srs, 97.5)), 3)
    k_le_0 = int(np.sum(srs <= 0.0))
    return {
        'ci95_lo': ci_lo,
        'ci95_hi': ci_hi,
        'ci90_lo': round(float(np.percentile(srs, 5.0)), 3),
        'boot_median': round(float(np.median(srs)), 3),
        'boot_se': round(float(np.std(srs, ddof=1)), 3),
        'p_gt_0': round(float(np.mean(srs > 0.0)), 4),
        'n_boot': n_boot,
        'count_le_0': k_le_0,
        'p_emp_le_0_phipson_smyth': round(phipson_smyth_p(k_le_0, n_boot), 6),
        'ci95_includes_zero': bool(ci_lo <= 0.0 <= ci_hi),
    }


def compute_adversarial_haircuts(
    r_4h: np.ndarray,
    *,
    rho_bar: float,
    disp_emp_4h: float,
    boot_idx: np.ndarray,
    n_grid: tuple[int, ...] = (500, 1000, 2000, 5000),
) -> dict[str, Any]:
    """Harvey-Liu-Zhu (2015) t-stat & Haircut SR, Bailey-Lopez de Prado E[max SR] Haircut,
    Newey-West GMM Bartlett HAC-DSR (lag=6 and lag=42), and 7d CBB 95% CI."""
    r = np.asarray(r_4h, dtype=np.float64)
    n_bars = len(r)
    years = float(n_bars) / float(BARS_PER_YEAR)
    ann = math.sqrt(float(BARS_PER_YEAR))
    nd = NormalDist()

    m6 = compute_gmm_hac_sharpe_moments(r, lags=6)
    m42 = compute_gmm_hac_sharpe_moments(r, lags=42)
    cbb = compute_cbb_ci_4h(r, boot_idx)

    sr_ann = m6['sr_ann']
    sr_bar = m6['sr_bar']
    t_iid = sr_ann * math.sqrt(years)
    t_nn = sr_bar / max(m6['se_iid_nonnormal'], 1e-12)
    t_hac6 = sr_bar / max(m6['se_hac'], 1e-12)
    t_hac42 = sr_bar / max(m42['se_hac'], 1e-12)

    se_gauss_ann = m6['se_gauss'] * ann
    se_hac6_ann = m6['se_hac'] * ann
    se_hac42_ann = m42['se_hac'] * ann
    disp_emp_ann = disp_emp_4h * ann

    per_n: dict[str, dict[str, Any]] = {}
    for N in n_grid:
        ez_indep = _expected_max_z(N)
        ez_corr = math.sqrt(max(1.0 - rho_bar, 0.0)) * ez_indep
        n_eff_corr = max(2, int(round(1.0 + (N - 1) * max(1.0 - rho_bar, 0.0))))

        t_hlz_bonf = nd.inv_cdf(1.0 - 0.05 / (2.0 * float(N)))
        c_n = sum(1.0 / float(i) for i in range(1, N + 1))
        p_raw_hac6 = 2.0 * (1.0 - nd.cdf(abs(t_hac6)))
        p_bonf_hac6 = min(1.0, p_raw_hac6 * float(N))
        p_bhy_hac6 = min(1.0, p_raw_hac6 * float(N) * c_n)
        hlz_bonf_sr = (nd.inv_cdf(1.0 - p_bonf_hac6 / 2.0) * se_hac6_ann) if p_bonf_hac6 < 1.0 else 0.0
        hlz_bhy_sr = (nd.inv_cdf(1.0 - p_bhy_hac6 / 2.0) * se_hac6_ann) if p_bhy_hac6 < 1.0 else 0.0
        p_bonf_neff = min(1.0, p_raw_hac6 * float(n_eff_corr))
        hlz_bonf_neff_sr = (nd.inv_cdf(1.0 - p_bonf_neff / 2.0) * se_hac6_ann) if p_bonf_neff < 1.0 else 0.0

        emax_null_corr_hac6 = se_hac6_ann * ez_corr
        emax_null_corr_hac42 = se_hac42_ann * ez_corr
        emax_null_indep_hac6 = se_hac6_ann * ez_indep
        emax_null_corr_gauss = se_gauss_ann * ez_corr
        emax_opt10_empdisp = disp_emp_ann * ez_indep

        dsr_hac6_opt10_emp = float(nd.cdf((sr_ann - emax_opt10_empdisp) / max(se_hac6_ann, 1e-12)))
        dsr_hac6_null_corr = float(nd.cdf((sr_ann - emax_null_corr_hac6) / max(se_hac6_ann, 1e-12)))
        dsr_hac42_null_corr = float(nd.cdf((sr_ann - emax_null_corr_hac42) / max(se_hac42_ann, 1e-12)))
        dsr_hac6_null_indep = float(nd.cdf((sr_ann - emax_null_indep_hac6) / max(se_hac6_ann, 1e-12)))

        per_n[str(N)] = {
            'N': N,
            'N_eff_corr': n_eff_corr,
            'ez_indep': round(ez_indep, 3),
            'ez_corr': round(ez_corr, 3),
            'hlz_t_bonf_05': round(t_hlz_bonf, 3),
            'passes_hlz_t3': bool(t_hac6 >= 3.0),
            'passes_hlz_bonf_hac6': bool(t_hac6 >= t_hlz_bonf),
            'p_bonf_hac6': round(p_bonf_hac6, 5),
            'p_bhy_hac6': round(p_bhy_hac6, 5),
            'hlz_bonf_haircut_sr': round(hlz_bonf_sr, 3),
            'hlz_bonf_neff_haircut_sr': round(hlz_bonf_neff_sr, 3),
            'hlz_bhy_haircut_sr': round(hlz_bhy_sr, 3),
            'emax_sr_null_corr_gauss': round(emax_null_corr_gauss, 3),
            'emax_sr_null_corr_hac6': round(emax_null_corr_hac6, 3),
            'emax_sr_null_corr_hac42': round(emax_null_corr_hac42, 3),
            'emax_sr_null_indep_hac6': round(emax_null_indep_hac6, 3),
            'emax_sr_opt10_empdisp': round(emax_opt10_empdisp, 3),
            'haircut_sr_corr_hac6': round(sr_ann - emax_null_corr_hac6, 3),
            'haircut_sr_corr_hac42': round(sr_ann - emax_null_corr_hac42, 3),
            'haircut_sr_indep_hac6': round(sr_ann - emax_null_indep_hac6, 3),
            'dsr_hac6_opt10_empdisp': round(dsr_hac6_opt10_emp, 4),
            'dsr_hac6_null_corr': round(dsr_hac6_null_corr, 4),
            'dsr_hac42_null_corr': round(dsr_hac42_null_corr, 4),
            'dsr_hac6_null_indep': round(dsr_hac6_null_indep, 4),
        }

    return {
        'n_bars_4h': n_bars,
        'years': round(years, 4),
        'sr_ann_4h': round(sr_ann, 4),
        'cbb_7d_95ci': cbb,
        'skew_4h': round(m6['skew'], 3),
        'kurt_4h': round(m6['kurt'], 2),
        'ex_kurt_4h': round(m6['excess_kurt'], 2),
        'acf_lag1': round(m6['acf_lag1'], 4),
        't_iid': round(t_iid, 3),
        't_nonnormal': round(t_nn, 3),
        't_hac6': round(t_hac6, 3),
        't_hac42': round(t_hac42, 3),
        'se_gauss_ann': round(se_gauss_ann, 4),
        'se_hac6_ann': round(se_hac6_ann, 4),
        'se_hac42_ann': round(se_hac42_ann, 4),
        'vr_hac6_vs_gauss': round(m6['vr_hac_vs_gauss'], 3),
        'vr_hac42_vs_gauss': round(m42['vr_hac_vs_gauss'], 3),
        'by_N': per_n,
    }


# ---------------------------------------------------------------------------
# PART 1: True Cumulative Trial Ledger & Pool Correlation
# ---------------------------------------------------------------------------

def audit_true_cumulative_trials() -> dict[str, Any]:
    r6 = json.loads((OPT_LAB_DIR / 'agent10_validation_gate' / 'ROUND_6_REPORT.json').read_text())
    opt10_ledger = r6['trial_ledger']

    agents_true: dict[str, dict[str, Any]] = {}

    a01_dir = OPT_LAB_DIR / 'agent01_1h_lowto'
    n_a01_pp = len(json.loads((a01_dir / 'round1_postproc_benchmark.json').read_text()).get('benchmark_table', []))
    n_a01_pre24 = (
        len(json.loads((a01_dir / 'round2_final_fold0_val_all4.json').read_text()))
        + len(json.loads((a01_dir / 'round3_physics_and_coherence.json').read_text()).get('pre2024_law_audit', {}))
        + len(json.loads((a01_dir / 'round4_two_regime_ablation.json').read_text()).get('arms', {})) * 8
    )
    agents_true['agent01_1h_lowto'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent01_1h_lowto', 0),
        'oos_u16_evals': n_a01_pp + 9,
        'pre2024_val_sweeps': n_a01_pre24,
        'note': f'{n_a01_pp} postproc configs on H1_Fam1 OOS + 9 Mode B v2 live evals + {n_a01_pre24} pre-2024 val/ablation runs',
    }

    a02_dir = OPT_LAB_DIR / 'agent02_mode_a_v2'
    a02_oos_configs, a02_oos_champ_evals, a02_rounds = 0, 0, {}
    for r in range(1, 5):
        d = json.loads((a02_dir / f'ROUND_{r}_REPORT.json').read_text())
        n_champs = len(d.get('champions', {}))
        c0 = next(iter(d['champions'].values()))
        if r in (1, 2):
            n_arms = max(0, len(c0.get('summaries', {})) - 2)
            n_plat = len(d.get('parameter_plateau') or d.get('firm_rho_plateau_strict_c0') or {})
        else:
            n_arms = sum(1 for k in c0.keys() if k.startswith('mode_a_v2'))
            n_plat = len(d.get('smoothness_plateau') or {})
        a02_oos_configs += n_arms + n_plat
        a02_oos_champ_evals += (n_arms + n_plat) * n_champs
        a02_rounds[f'R{r}'] = {'arms': n_arms, 'plateau_pts': n_plat, 'champs': n_champs}
    agents_true['agent02_mode_a_v2'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent02_mode_a_v2', 0),
        'oos_u16_distinct_configs': a02_oos_configs,
        'oos_u16_evals': a02_oos_champ_evals,
        'rounds': a02_rounds,
        'note': f'{a02_oos_configs} Mode A configs/grid-pts x 6 champions = {a02_oos_champ_evals} OOS evals (Opt-10 counted 12)',
    }

    a03_dir = OPT_LAB_DIR / 'agent03_v17_features'
    r7_a03 = json.loads((a03_dir / 'ROUND_7_REPORT.json').read_text())
    r6_a03 = json.loads((a03_dir / 'ROUND_6_REPORT.json').read_text())
    n_4h_scanned = int(r7_a03.get('cumulative_4h_candidates_scanned', 129))
    n_1h_scanned = len(r6_a03.get('train_meta_all_17', {}))
    n_a03_oos = 0
    for r in range(1, 8):
        dr = json.loads((a03_dir / f'ROUND_{r}_REPORT.json').read_text())
        for k in ('accepted_odd_laws', 'accepted_odd_laws_v2', 'accepted_odd_laws_v3',
                  'train_passed_oos', 'ultraslow_train_passed_oos', 'composites_and_v16_blends', 'composites'):
            if k in dr and isinstance(dr[k], (dict, list)):
                n_a03_oos += len(dr[k])
    r7b = json.loads((a03_dir / 'ROUND_7_BENCHMARK.json').read_text())
    n_a03_oos += len(r7b.get('composites', {})) * 2 + len(r7b.get('grand_apex_6ens_sweep', {})) * 3
    agents_true['agent03_v17_features'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent03_v17_features', 0),
        'total_features_scanned': n_4h_scanned + n_1h_scanned,
        'oos_u16_evals': n_a03_oos,
        'note': f'{n_4h_scanned} 4h + {n_1h_scanned} 1h features scanned (train-locked filter), {n_a03_oos} OOS law/composite/blend evals (Opt-10 counted 56)',
    }

    a04_dir = OPT_LAB_DIR / 'agent04_generalization'
    a04_arms = sum(len(json.loads(jf.read_text()).get('arms', [])) for jf in sorted(a04_dir.glob('ROUND_*REPORT.json')))
    agents_true['agent04_generalization'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent04_generalization', 0),
        'oos_u16_evals': 12,
        'pre2024_or_synthetic_arms': a04_arms,
        'note': f'{a04_arms} generalization/V-REx/transfer training arms across R2-R8 (Opt-10 counted 11)',
    }

    a05_dir = OPT_LAB_DIR / 'agent05_reward_cvar'
    a05_sweeps, a05_oos_valgate = 0, 0
    for jf in sorted(a05_dir.glob('*.json')):
        d = json.loads(jf.read_text())
        if jf.name == 'benchmark_r3_val_gating.json':
            a05_oos_valgate += sum(len(v) for v in d.values() if isinstance(v, dict))
        elif any(x in jf.name for x in ('sweep_', 'ablation_', 'benchmark_', 'test_r3_')):
            a05_sweeps += sum(len(v) for v in d.values() if isinstance(v, dict))
    agents_true['agent05_reward_cvar'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent05_reward_cvar', 0),
        'oos_u16_evals': a05_oos_valgate,
        'pre2024_sweep_arms': a05_sweeps,
        'note': f'{a05_oos_valgate} OOS val-gating arms + {a05_sweeps} reward/CVaR sweep/ablation arms (Opt-10 counted 3)',
    }

    a06_dir = OPT_LAB_DIR / 'agent06_architecture'
    a06_arms = 0
    for jf in sorted(a06_dir.glob('ROUND_*_REPORT.json')):
        d = json.loads(jf.read_text())
        for k, v in d.items():
            if ('ablation' in k or 'dynamics' in k or 'calibration' in k) and isinstance(v, dict):
                a06_arms += len(v)
    agents_true['agent06_architecture'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent06_architecture', 0),
        'oos_u16_evals': 0,
        'pre2024_arch_arms': a06_arms,
        'note': f'{a06_arms} pre-2024 architecture ablation/calibration arms across R1-R7',
    }

    a07_dir = OPT_LAB_DIR / 'agent07_ensemble_risk'
    a07_cands, a07_plat, a07_rounds = 0, 0, {}
    for r in range(1, 5):
        d = json.loads((a07_dir / f'ROUND_{r}_REPORT.json').read_text())
        nc = len(d.get('candidates', {}))
        np_g = len(d.get('flat_plateau_sensitivity', {}))
        a07_cands += nc
        a07_plat += np_g
        a07_rounds[f'R{r}'] = {'candidates': nc, 'plateau_grid': np_g}
    a07_rejected_doc = 20
    agents_true['agent07_ensemble_risk'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent07_ensemble_risk', 0),
        'exported_candidates': a07_cands,
        'plateau_grid_evals': a07_plat,
        'documented_rejected_oos_arms': a07_rejected_doc,
        'oos_u16_evals': a07_cands + a07_plat + a07_rejected_doc,
        'rounds': a07_rounds,
        'note': f'{a07_cands} candidates + {a07_plat} OOS plateau-grid pts + ~{a07_rejected_doc} documented rejected OOS sweeps = {a07_cands + a07_plat + a07_rejected_doc} OOS evals',
    }

    a08_dir = OPT_LAB_DIR / 'agent08_execution_stress'
    a08_r1 = json.loads((a08_dir / 'ROUND_1_REPORT.json').read_text())
    n_r1_sweep = sum(len(v.get('per_champion', {})) for v in a08_r1.get('throttle_sweep', {}).values() if isinstance(v, dict))
    a08_r2 = json.loads((a08_dir / 'ROUND_2_REPORT.json').read_text())
    n_r2_arms = (
        sum(len(v.get('configs', v)) for v in a08_r2.get('single_family_slow_inertia_audit', {}).values() if isinstance(v, dict))
        + len(a08_r2.get('heavy_side_and_prezc_ensembles', {}))
        + len(a08_r2.get('prefund_1h_deferral_audit', {})) * 2
    )
    a08_r3 = json.loads((a08_dir / 'ROUND_3_REPORT.json').read_text())
    n_r3_arms = len(a08_r3.get('uniform_benchmark', {})) + sum(
        len(v.get('grid', v)) for v in a08_r3.get('plateau_stability_3x3', {}).values() if isinstance(v, dict)
    ) + len(a08_r3.get('prefund_1h_opt07_synergy', {})) * 3
    a08_r4 = json.loads((a08_dir / 'ROUND_4_REPORT.json').read_text())
    n_r4_arms = len(a08_r4.get('triple_agent_1h_results', {})) * 3
    a08_r5 = json.loads((a08_dir / 'ROUND_5_REPORT.json').read_text())
    n_r5_arms = len(a08_r5.get('part1_opt07_r2_uniform', {})) * 2 + len(a08_r5.get('part3_twap_slicer_benchmark', {})) * 4 + 2
    a08_r6 = json.loads((a08_dir / 'ROUND_6_REPORT.json').read_text())
    n_r6_arms = len(a08_r6.get('part1_quad_v22_uniform', {})) * 2 + len(a08_r6.get('part2_institutional_adv_pov', {})) * 4
    a08_r7 = json.loads((a08_dir / 'ROUND_7_REPORT.json').read_text())
    n_r7_arms = len(a08_r7.get('part1_r13_r3_orthometa', {})) * 3 + len(a08_r7.get('part2_twap_pov_plateau', {})) * 13
    a08_total = n_r1_sweep + n_r2_arms + n_r3_arms + n_r4_arms + n_r5_arms + n_r6_arms + n_r7_arms
    agents_true['agent08_execution_stress'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent08_execution_stress', 0),
        'oos_u16_evals': a08_total,
        'by_round': {'R1': n_r1_sweep, 'R2': n_r2_arms, 'R3': n_r3_arms, 'R4': n_r4_arms, 'R5': n_r5_arms, 'R6': n_r6_arms, 'R7': n_r7_arms},
        'note': f'{a08_total} OOS config/champion/plateau/TWAP evaluations across R1-R7 (Opt-10 counted 115)',
    }

    a09_dir = OPT_LAB_DIR / 'agent09_interpretability'
    a09_oos_evals = 0
    for jf in sorted(a09_dir.glob('ROUND_*_REPORT.json')):
        d = json.loads(jf.read_text())
        for k, v in d.items():
            if k in {'ddfreeze_grid', 'plateau_averaged_results', 'strategy_benchmarks', 'transfer_arms', 'lomo_ablation_matrix', 'logo_fragility_matrix', 'causal_1h_exec_and_twap', 'models'}:
                if isinstance(v, (dict, list)):
                    a09_oos_evals += len(v)
        if 'sr1_matrix' in d and isinstance(d['sr1_matrix'], list):
            a09_oos_evals += sum(len(row) for row in d['sr1_matrix'] if isinstance(row, list))
    agents_true['agent09_interpretability'] = {
        'opt10_counted': opt10_ledger['opt_lab_trials_by_agent'].get('agent09_interpretability', 0),
        'oos_u16_evals': a09_oos_evals,
        'note': f'{a09_oos_evals} OOS diagnostic/ablation/grid evaluations across 15 rounds (incl. 4x8=32 Shrink x EMA grid in R12)',
    }

    base_rl_next = 34 + 118 + 18 + 16  # 186
    wave_60_est = 120
    rsi_gen_count = len(sorted(NEXT_RUNS_DIR.glob('gen*.json'))) * 5

    opt_lab_oos_u16_total = sum(v.get('oos_u16_evals', 0) for v in agents_true.values())
    opt_lab_pre24_total = sum(
        v.get('pre2024_val_sweeps', 0) + v.get('pre2024_or_synthetic_arms', 0)
        + v.get('pre2024_sweep_arms', 0) + v.get('pre2024_arch_arms', 0)
        + v.get('total_features_scanned', 0)
        for v in agents_true.values()
    )
    opt_lab_oos_distinct_configs = (
        agents_true['agent01_1h_lowto']['oos_u16_evals']
        + agents_true['agent02_mode_a_v2']['oos_u16_distinct_configs']
        + agents_true['agent03_v17_features']['total_features_scanned']
        + agents_true['agent05_reward_cvar']['oos_u16_evals']
        + agents_true['agent07_ensemble_risk']['oos_u16_evals']
        + 120
        + 95
    )

    n_tier_a = base_rl_next + opt_lab_oos_distinct_configs
    n_tier_b = base_rl_next + opt_lab_oos_u16_total
    n_tier_c = n_tier_b + opt_lab_pre24_total + wave_60_est + rsi_gen_count

    return {
        'opt10_reported': {
            'n_nominal_total': opt10_ledger['n_nominal_total'],
            'n_eff_corr_adjusted': opt10_ledger['n_eff_corr_adjusted'],
            'opt_lab_trials_by_agent': opt10_ledger['opt_lab_trials_by_agent'],
        },
        'agents_true_audit': agents_true,
        'summary_counts': {
            'opt10_claimed_n_nominal': int(opt10_ledger['n_nominal_total']),
            'opt10_claimed_n_eff': int(opt10_ledger['n_eff_corr_adjusted']),
            'base_rl_crypto_next_models': base_rl_next,
            'opt_lab_oos_distinct_configs_conservative': opt_lab_oos_distinct_configs,
            'opt_lab_oos_total_model_x_config_evals': opt_lab_oos_u16_total,
            'opt_lab_pre24_and_feature_scans': opt_lab_pre24_total,
            'wave1_to_4_60agent_est': wave_60_est,
            'prior_rsi_gen0_17_est': rsi_gen_count,
            'TIER_A_distinct_u16_oos_hypotheses': n_tier_a,
            'TIER_B_total_u16_oos_evaluations': n_tier_b,
            'TIER_C_grand_cumulative_all_scopes': n_tier_c,
            'understatement_ratio_vs_opt10_tierA': round(n_tier_a / max(opt10_ledger['n_nominal_total'], 1), 2),
            'understatement_ratio_vs_opt10_tierB': round(n_tier_b / max(opt10_ledger['n_nominal_total'], 1), 2),
            'understatement_ratio_vs_opt10_tierC': round(n_tier_c / max(opt10_ledger['n_nominal_total'], 1), 2),
        },
    }


def compute_empirical_pool_correlation(b16: CryptoMarketBundle, b1h: HourlyMarketBundle) -> dict[str, Any]:
    evo = json.loads((NEXT_RUNS_DIR / 'rl_crypto_next_evolution_summary.json').read_text())
    live_rets = load_live_oos_returns(evo['records'])

    rows_1x, rows_2x = [], []
    for _, (r1, r2, _) in sorted(live_rets.items()):
        rows_1x.append(np.asarray(r1, dtype=np.float64))
        rows_2x.append(np.asarray(r2, dtype=np.float64))

    for npz_p in sorted(OPT_LAB_DIR.rglob('*.npz')):
        try:
            with np.load(npz_p, allow_pickle=False) as z:
                if 'weights_4h' in z:
                    w = np.asarray(z['weights_4h'], dtype=np.float32)
                    if w.shape == b16.ret1.shape:
                        c = extract_returns_and_components(b16, w, timeframe='4h')
                        rows_1x.append(c['r1_4h']); rows_2x.append(c['r2_4h'])
                elif 'weights_1h' in z:
                    w = np.asarray(z['weights_1h'], dtype=np.float32)
                    if w.shape == b1h.ret1.shape:
                        c = extract_returns_and_components(b1h, w, timeframe='1h')
                        rows_1x.append(c['r1_4h']); rows_2x.append(c['r2_4h'])
        except Exception:
            continue

    for npz_p in sorted(HOURLY_V2_DIR.glob('*_oos.npz')):
        try:
            with np.load(npz_p, allow_pickle=False) as z:
                if 'weights_1h' in z:
                    w = np.asarray(z['weights_1h'], dtype=np.float32)
                    if w.shape == b1h.ret1.shape:
                        c = extract_returns_and_components(b1h, w, timeframe='1h')
                        rows_1x.append(c['r1_4h']); rows_2x.append(c['r2_4h'])
        except Exception:
            continue

    mat1 = np.vstack(rows_1x)
    mat2 = np.vstack(rows_2x)
    cmat = np.corrcoef(mat1)
    iu = np.triu_indices(cmat.shape[0], k=1)
    rho_all = float(np.mean(cmat[iu]))
    rho_med = float(np.median(cmat[iu]))
    eigs = np.maximum(np.linalg.eigvalsh(cmat), 0.0)
    pr = float((np.sum(eigs) ** 2) / max(float(np.sum(eigs ** 2)), 1e-12))

    n_live = len(live_rets)
    c_live = cmat[:n_live, :n_live]
    rho_live = float(np.mean(c_live[np.triu_indices(n_live, k=1)]))
    c_opt = cmat[n_live:, n_live:]
    iu_o = np.triu_indices(c_opt.shape[0], k=1)
    rho_opt = float(np.mean(c_opt[iu_o])) if len(iu_o[0]) > 0 else 0.0

    ann = math.sqrt(float(BARS_PER_YEAR))
    bar_sr1 = np.mean(mat1, axis=1) / np.maximum(np.std(mat1, axis=1, ddof=1), 1e-12)
    bar_sr2 = np.mean(mat2, axis=1) / np.maximum(np.std(mat2, axis=1, ddof=1), 1e-12)
    disp1_all = float(np.std(bar_sr1, ddof=1))
    disp2_all = float(np.std(bar_sr2, ddof=1))
    null_bar_se = 1.0 / math.sqrt(float(mat1.shape[1]))

    return {
        'n_models_total': int(mat1.shape[0]),
        'n_live_v7_v16': int(n_live),
        'n_opt_lab_plus_modebv2': int(mat1.shape[0] - n_live),
        'rho_bar_all': round(rho_all, 4),
        'rho_median_all': round(rho_med, 4),
        'rho_bar_live_118': round(rho_live, 4),
        'rho_bar_opt_lab': round(rho_opt, 4),
        'eigen_participation_ratio': round(pr, 2),
        'n_eff_corr_of_pool': round(1.0 + (mat1.shape[0] - 1) * (1.0 - rho_all), 2),
        'disp1_bar_all': round(disp1_all, 5),
        'disp1_ann_all': round(disp1_all * ann, 4),
        'disp2_bar_all': round(disp2_all, 5),
        'disp2_ann_all': round(disp2_all * ann, 4),
        'disp1_ann_live_118': round(float(np.std(bar_sr1[:n_live], ddof=1)) * ann, 4),
        'disp1_ann_opt_lab': round(float(np.std(bar_sr1[n_live:], ddof=1)) * ann, 4),
        'null_gauss_se_bar': round(null_bar_se, 5),
        'null_gauss_se_ann': round(null_bar_se * ann, 4),
        'opt10_disp_vs_null_ratio': round(disp1_all / null_bar_se, 3),
    }


# ---------------------------------------------------------------------------
# PART 2: Hill-Climbing Trajectory & Early/Late + 6-Subperiod Splits
# ---------------------------------------------------------------------------

def audit_hill_climbing_and_subperiods(target_comps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    trajectories = {
        'Opt07_PreReg40F': [
            {'stage': 'Base_V16_PreReg40F', 'sr_1x': 2.002, 'sr_2x': 1.855, 'mdd_pct': -1.81, 'calmar': 3.86, 'exk4h': 33.9, 'adaptive_hook': 'Frozen V16 baseline'},
            {'stage': 'Opt07_R1_AutoHier3_GARCH', 'sr_1x': 2.44, 'sr_2x': 2.16, 'mdd_pct': -3.60, 'calmar': 3.53, 'exk4h': 11.7, 'adaptive_hook': 'Autopsied 40x40 OOS corr rank=2.73 & top-10 OOS tail bars (Apr12, Oct10)'},
            {'stage': 'Opt07_R2_EqSeed_StrongDD_Apex', 'sr_1x': 2.811, 'sr_2x': 2.61, 'mdd_pct': -3.00, 'calmar': 4.95, 'exk4h': 25.0, 'adaptive_hook': 'Diagnosed R1 TO=31.8x & Calmar=3.53 on OOS -> added EqSeed, StrongDD, PostHS'},
            {'stage': 'Opt07_R3_RP50_Bal_LowKurt', 'sr_1x': 3.03, 'sr_2x': 2.80, 'mdd_pct': -2.34, 'calmar': 5.40, 'exk4h': 19.2, 'adaptive_hook': 'Autopsied R2 -3% OOS DD -> added Coin RP vol_gamma=0.50 (local peak: 0.40=+2.84, 0.50=+3.03, 0.60=+2.83)'},
            {'stage': 'Opt07_R3_RP50_LowTO_CalmarApex', 'sr_1x': 3.052, 'sr_2x': 2.87, 'mdd_pct': -2.07, 'calmar': 6.28, 'exk4h': 41.1, 'adaptive_hook': 'Selected max_mult=2.0 winner from R3 20-pt OOS grid'},
            {'stage': 'Opt07_R4_CvxGARCH_TripleCrown', 'sr_1x': 3.03, 'sr_2x': 2.80, 'mdd_pct': -1.68, 'calmar': 6.14, 'exk4h': 14.7, 'adaptive_hook': 'Autopsied top-12 OOS bars of R3 max_mult=2.0 -> engineered convex exponent firing ONLY on top 2.2-4.1% shock bars'},
            {'stage': 'Opt07_R4_CvxGARCH_GrowthBal', 'sr_1x': 3.072, 'sr_2x': 2.85, 'mdd_pct': -1.86, 'calmar': 6.28, 'exk4h': 19.6, 'adaptive_hook': 'Tuned garch_convex_k / ratio_th on same OOS frontier'},
        ],
        'Opt08_Execution_Stack': [
            {'stage': 'Opt08_R1_V16_WtEns_FirmBlend', 'sr_1x': 2.465, 'sr_2x': 2.279, 'adaptive_hook': 'Swept 12 throttle modes x 7 V16 champions on OOS -> picked FirmBlend_DR_t035_g075'},
            {'stage': 'Opt08_R2_PreZC_Hier2L_Grow', 'sr_1x': 2.656, 'sr_2x': 2.533, 'adaptive_hook': 'Switched to Heavy-Side & PreZC after R1 zero-center dragged Hier2L'},
            {'stage': 'Opt08_R3_Uniform4h_Opt07R1', 'sr_1x': 2.659, 'sr_2x': 2.463, 'adaptive_hook': 'Stacked locked FirmBlend (tau=0.35, gamma=0.85, vol_pow=0.35) onto Opt-07 R1'},
            {'stage': 'Opt08_R4_TripleStack_1h', 'sr_1x': 2.763, 'sr_2x': 2.545, 'adaptive_hook': 'Stacked Opt-07 R1 + Opt-08 + Opt-02 1h brake on same u16 OOS'},
            {'stage': 'Opt08_R5_Opt07R2_NoDT_1h', 'sr_1x': 2.911, 'sr_2x': 2.684, 'adaptive_hook': 'Swapped input to Opt-07 R2 OOS winner + dropped double-throttle'},
            {'stage': 'Opt08_R6_Opt09_AdapTWAP_v22', 'sr_1x': 2.944, 'sr_2x': 2.773, 'adaptive_hook': 'Upgraded 1h layer to Opt-02 v2.2 + Adaptive TWAP on Opt-09 OOS winner'},
            {'stage': 'Opt08_R7_Opt07R3_Uniform4h', 'sr_1x': 3.205, 'sr_2x': 3.025, 'adaptive_hook': 'Swapped input to Opt-07 R3 RP50 OOS winner (4h FirmBlend alone)'},
            {'stage': 'Opt08_R7_Opt07R3_Inst_v22_1h', 'sr_1x': 3.403, 'sr_2x': 3.180, 'adaptive_hook': 'Stacked 4 layers (Opt-07 R3 + Opt-08 FirmBlend + Opt-02 v2.2 + AdapTWAP POV100) + 1h sqrt(8760) VR inflation!'},
        ],
        'Opt02_ModeA_v2_on_Hier2L_Bal': [
            {'stage': 'Base_step_held_1h', 'sr_1x': 2.6267, 'sr_2x': 2.445, 'mean_6champ_d1x': 0.0, 'mean_6champ_d_exOct10': 0.0, 'adaptive_hook': 'Raw 4h Hier2L_Bal held on 1h grid'},
            {'stage': 'Opt02_R1_v2.0_StrictC0', 'sr_1x': 2.6899, 'sr_2x': 2.50, 'mean_6champ_d1x': 0.1496, 'mean_6champ_d_exOct10': 0.0674, 'adaptive_hook': '1h market vol-cascade brake (55% of 6-champ dSR from Oct 10!)'},
            {'stage': 'Opt02_R2_v2.1_StrictC0', 'sr_1x': 2.7072, 'sr_2x': 2.52, 'mean_6champ_d1x': 0.1646, 'mean_6champ_d_exOct10': 0.0884, 'adaptive_hook': 'Added Firm-NTB + Hybrid C0; kurtosis blew up to pK4h=82.0'},
            {'stage': 'Opt02_R3_v2.2_StrictC0', 'sr_1x': 2.7569, 'sr_2x': 2.54, 'mean_6champ_d1x': 0.2259, 'mean_6champ_d_exOct10': 0.130, 'adaptive_hook': 'Added 1h shock mkt_z1>4.54 + AdvSq + id168h throttle after R2 kurtosis catch'},
            {'stage': 'Opt02_R4_v2.3_StrictC0', 'sr_1x': 2.7504, 'sr_2x': 2.545, 'mean_6champ_d1x': 0.2296, 'mean_6champ_d_exOct10': 0.1365, 'adaptive_hook': 'Dust-floor + vol-weighted Firm-NTB + Schmitt hysteresis (dY24=+0.10, dY25=+0.40, dY26=+0.09)'},
        ],
    }

    base_h = target_comps['Hier2L_Bal_8p5']
    base_p = target_comps['V16_PreReg_40F']
    ts_4h = base_h['ts_4h']

    split_masks = {
        'Early_24Jan_25Jun': (ts_4h >= pd.Timestamp('2024-01-01')) & (ts_4h < pd.Timestamp('2025-07-01')),
        'Late_25Jul_26Aug': (ts_4h >= pd.Timestamp('2025-07-01')) & (ts_4h < pd.Timestamp('2026-09-01')),
        'Y2024': (ts_4h >= pd.Timestamp('2024-01-01')) & (ts_4h < pd.Timestamp('2025-01-01')),
        'Y2025': (ts_4h >= pd.Timestamp('2025-01-01')) & (ts_4h < pd.Timestamp('2026-01-01')),
        'Y2026': (ts_4h >= pd.Timestamp('2026-01-01')) & (ts_4h < pd.Timestamp('2026-09-01')),
    }
    for sp_name, s0, s1 in SUBPERIODS_6:
        split_masks[sp_name] = (ts_4h >= pd.Timestamp(s0)) & (ts_4h < pd.Timestamp(s1))

    temporal_table: dict[str, Any] = {}
    for name, c in target_comps.items():
        r1, r2 = c['r1_4h'], c['r2_4h']
        row: dict[str, Any] = {
            'full_1x_4h': round(_sr(r1), 4),
            'full_2x_4h': round(_sr(r2), 4),
            'full_1x_native': round(_sr(c['nr_1x'], c['bpy']), 4),
            'full_2x_native': round(_sr(c['nr_2x'], c['bpy']), 4),
            'freq_inflation_1x': c['freq_inflation_1x_sr'],
            'vr_4h_vs_4x1h': c['vr_4h_vs_4x1h'],
            'ac1_1h': c['ac1_1h'],
            'splits_1x': {},
            'splits_2x': {},
            'delta_vs_Hier2L_1x': {},
            'delta_vs_PreReg40F_1x': {},
        }
        for mk, mask in split_masks.items():
            s1, s2 = _sr(r1[mask]), _sr(r2[mask])
            row['splits_1x'][mk] = round(s1, 3)
            row['splits_2x'][mk] = round(s2, 3)
            row['delta_vs_Hier2L_1x'][mk] = round(s1 - _sr(base_h['r1_4h'][mask]), 3)
            row['delta_vs_PreReg40F_1x'][mk] = round(s1 - _sr(base_p['r1_4h'][mask]), 3)

        sp_names = [x[0] for x in SUBPERIODS_6]
        sp_vals = [row['splits_1x'][sp] for sp in sp_names]
        d_h_sps = [row['delta_vs_Hier2L_1x'][sp] for sp in sp_names]
        d_p_sps = [row['delta_vs_PreReg40F_1x'][sp] for sp in sp_names]
        row['early_vs_late_drop_1x'] = round(row['splits_1x']['Late_25Jul_26Aug'] - row['splits_1x']['Early_24Jan_25Jun'], 3)
        row['early_vs_late_drop_2x'] = round(row['splits_2x']['Late_25Jul_26Aug'] - row['splits_2x']['Early_24Jan_25Jun'], 3)
        row['pos_subperiods_6'] = int(sum(1 for v in sp_vals if v > 0.0))
        row['beats_Hier2L_subperiods_6'] = int(sum(1 for v in d_h_sps if v > 0.0))
        row['beats_PreReg40F_subperiods_6'] = int(sum(1 for v in d_p_sps if v > 0.0))
        temporal_table[name] = row

    return {'trajectories': trajectories, 'temporal_splits': temporal_table}


# ---------------------------------------------------------------------------
# PART 3: Shock-Date & Single-Event Removal Forensics
# ---------------------------------------------------------------------------

def audit_shock_date_sensitivity(target_comps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ts_4h = target_comps['Hier2L_Bal_8p5']['ts_4h']
    dates_4h = ts_4h.normalize()

    named_episodes = {
        'ex_2024_04_12_13': ~((dates_4h >= pd.Timestamp('2024-04-12')) & (dates_4h <= pd.Timestamp('2024-04-13'))),
        'ex_2024_08_05': ~(dates_4h == pd.Timestamp('2024-08-05')),
        'ex_2025_10_10_11': ~((dates_4h >= pd.Timestamp('2025-10-10')) & (dates_4h <= pd.Timestamp('2025-10-11'))),
        'ex_2026_JulAug': ~((ts_4h >= pd.Timestamp('2026-07-01')) & (ts_4h < pd.Timestamp('2026-09-01'))),
        'ex_3_crash_episodes': ~(
            ((dates_4h >= pd.Timestamp('2024-04-12')) & (dates_4h <= pd.Timestamp('2024-04-13')))
            | (dates_4h == pd.Timestamp('2024-08-05'))
            | ((dates_4h >= pd.Timestamp('2025-10-10')) & (dates_4h <= pd.Timestamp('2025-10-11')))
        ),
        'ex_all_4_named_shocks': ~(
            ((dates_4h >= pd.Timestamp('2024-04-12')) & (dates_4h <= pd.Timestamp('2024-04-13')))
            | (dates_4h == pd.Timestamp('2024-08-05'))
            | ((dates_4h >= pd.Timestamp('2025-10-10')) & (dates_4h <= pd.Timestamp('2025-10-11')))
            | ((ts_4h >= pd.Timestamp('2026-07-01')) & (ts_4h < pd.Timestamp('2026-09-01')))
        ),
    }

    def _day_compound(r_4h: np.ndarray) -> tuple[np.ndarray, pd.DatetimeIndex]:
        s = pd.Series(r_4h, index=ts_4h).resample('1D').apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        return s.to_numpy(np.float64), s.index

    daily_1x, daily_2x = {}, {}
    d_idx = None
    for name, c in target_comps.items():
        d1, d_idx = _day_compound(c['r1_4h'])
        d2, _ = _day_compound(c['r2_4h'])
        daily_1x[name] = d1
        daily_2x[name] = d2
    assert d_idx is not None

    def _ex_topk(arr: np.ndarray, k: int, bpy: float) -> float:
        return _sr(arr[np.argsort(arr)[:-k]], bpy)

    def _ex_worstk(arr: np.ndarray, k: int, bpy: float) -> float:
        return _sr(arr[np.argsort(arr)[k:]], bpy)

    base_ref = {}
    for bname in ('Hier2L_Bal_8p5', 'V16_PreReg_40F'):
        br1, br2 = target_comps[bname]['r1_4h'], target_comps[bname]['r2_4h']
        bd1, bd2 = daily_1x[bname], daily_2x[bname]
        base_ref[bname] = {
            'full_1x': _sr(br1), 'full_2x': _sr(br2),
            'ex_top_bars_1x': {k: _ex_topk(br1, k, BARS_PER_YEAR) for k in (3, 5, 10, 20)},
            'ex_top_days_1x': {k: _ex_topk(bd1, k, 365.0) for k in (3, 5, 10, 20)},
            'named_1x': {ek: _sr(br1[em]) for ek, em in named_episodes.items()},
        }

    out: dict[str, Any] = {}
    for name, c in target_comps.items():
        r1, r2 = c['r1_4h'], c['r2_4h']
        d1, d2 = daily_1x[name], daily_2x[name]
        sd1, mu1, tot_pnl = float(np.std(r1, ddof=1)), float(np.mean(r1)), float(np.sum(r1))
        ord_bars = np.argsort(r1)[::-1]
        ord_days = np.argsort(d1)[::-1]
        tot_day_pnl = float(np.sum(d1))

        ex_bars_1x = {str(k): round(_ex_topk(r1, k, BARS_PER_YEAR), 4) for k in (3, 5, 10, 20)}
        ex_bars_2x = {str(k): round(_ex_topk(r2, k, BARS_PER_YEAR), 4) for k in (3, 5, 10, 20)}
        ex_worst_1x = {str(k): round(_ex_worstk(r1, k, BARS_PER_YEAR), 4) for k in (3, 5, 10)}
        ex_days_1x = {str(k): round(_ex_topk(d1, k, 365.0), 4) for k in (3, 5, 10, 20)}
        ex_days_2x = {str(k): round(_ex_topk(d2, k, 365.0), 4) for k in (3, 5, 10, 20)}
        named_1x = {ek: round(_sr(r1[em]), 4) for ek, em in named_episodes.items()}
        named_2x = {ek: round(_sr(r2[em]), 4) for ek, em in named_episodes.items()}

        out[name] = {
            'full_1x_4h': round(_sr(r1), 4),
            'full_2x_4h': round(_sr(r2), 4),
            'full_1x_1d': round(_sr(d1, 365.0), 4),
            'top5_bar_pnl_share_pct': round(float(np.sum(r1[ord_bars[:5]]) / max(tot_pnl, 1e-12) * 100.0), 2),
            'top10_bar_pnl_share_pct': round(float(np.sum(r1[ord_bars[:10]]) / max(tot_pnl, 1e-12) * 100.0), 2),
            'top10_day_pnl_share_pct': round(float(np.sum(d1[ord_days[:10]]) / max(tot_day_pnl, 1e-12) * 100.0), 2),
            'ex_top_bars_1x': ex_bars_1x,
            'ex_top_bars_2x': ex_bars_2x,
            'ex_worst_bars_1x': ex_worst_1x,
            'ex_top_days_1x': ex_days_1x,
            'ex_top_days_2x': ex_days_2x,
            'named_episodes_1x': named_1x,
            'named_episodes_2x': named_2x,
            'delta_vs_Hier2L': {
                'full_1x': round(_sr(r1) - base_ref['Hier2L_Bal_8p5']['full_1x'], 4),
                'ex_top3_bars_1x': round(ex_bars_1x['3'] - base_ref['Hier2L_Bal_8p5']['ex_top_bars_1x'][3], 4),
                'ex_top5_bars_1x': round(ex_bars_1x['5'] - base_ref['Hier2L_Bal_8p5']['ex_top_bars_1x'][5], 4),
                'ex_top10_bars_1x': round(ex_bars_1x['10'] - base_ref['Hier2L_Bal_8p5']['ex_top_bars_1x'][10], 4),
                'ex_top20_bars_1x': round(ex_bars_1x['20'] - base_ref['Hier2L_Bal_8p5']['ex_top_bars_1x'][20], 4),
                'ex_top5_days_1x': round(ex_days_1x['5'] - base_ref['Hier2L_Bal_8p5']['ex_top_days_1x'][5], 4),
                'ex_top10_days_1x': round(ex_days_1x['10'] - base_ref['Hier2L_Bal_8p5']['ex_top_days_1x'][10], 4),
                'ex_2025_10_10_1x': round(named_1x['ex_2025_10_10_11'] - base_ref['Hier2L_Bal_8p5']['named_1x']['ex_2025_10_10_11'], 4),
                'ex_3_crash_episodes_1x': round(named_1x['ex_3_crash_episodes'] - base_ref['Hier2L_Bal_8p5']['named_1x']['ex_3_crash_episodes'], 4),
                'ex_all_4_named_shocks_1x': round(named_1x['ex_all_4_named_shocks'] - base_ref['Hier2L_Bal_8p5']['named_1x']['ex_all_4_named_shocks'], 4),
            },
            'delta_vs_PreReg40F': {
                'full_1x': round(_sr(r1) - base_ref['V16_PreReg_40F']['full_1x'], 4),
                'ex_top5_bars_1x': round(ex_bars_1x['5'] - base_ref['V16_PreReg_40F']['ex_top_bars_1x'][5], 4),
                'ex_top10_bars_1x': round(ex_bars_1x['10'] - base_ref['V16_PreReg_40F']['ex_top_bars_1x'][10], 4),
                'ex_top20_bars_1x': round(ex_bars_1x['20'] - base_ref['V16_PreReg_40F']['ex_top_bars_1x'][20], 4),
                'ex_top10_days_1x': round(ex_days_1x['10'] - base_ref['V16_PreReg_40F']['ex_top_days_1x'][10], 4),
                'ex_3_crash_episodes_1x': round(named_1x['ex_3_crash_episodes'] - base_ref['V16_PreReg_40F']['named_1x']['ex_3_crash_episodes'], 4),
                'ex_all_4_named_shocks_1x': round(named_1x['ex_all_4_named_shocks'] - base_ref['V16_PreReg_40F']['named_1x']['ex_all_4_named_shocks'], 4),
            },
            'top5_bars': [
                {
                    'ts': str(ts_4h[i]),
                    'ret_bps': round(float(r1[i] * 1e4), 2),
                    'z_score': round(float((r1[i] - mu1) / max(sd1, 1e-12)), 2),
                    'pnl_share_pct': round(float(r1[i] / max(tot_pnl, 1e-12) * 100.0), 2),
                }
                for i in ord_bars[:5]
            ],
            'top5_days': [
                {
                    'date': str(d_idx[i].date()),
                    'ret_bps': round(float(d1[i] * 1e4), 2),
                    'pnl_share_pct': round(float(d1[i] / max(tot_day_pnl, 1e-12) * 100.0), 2),
                }
                for i in ord_days[:5]
            ],
        }
    return out


# ---------------------------------------------------------------------------
# PART 4: Independent Untouched-Universe (u44 = u60 \ u16) Cold Overlay Replay
# ---------------------------------------------------------------------------

def _eval_compact_4h(bundle: CryptoMarketBundle, w: np.ndarray) -> dict[str, Any]:
    c = extract_returns_and_components(bundle, w, timeframe='4h')
    p0 = _perf_summary(c['r0_4h'])
    p1 = _perf_summary(c['r1_4h'])
    p2 = _perf_summary(c['r2_4h'])
    ts = c['ts_4h']
    bear_m = ts >= pd.Timestamp('2025-09-01')
    ja_m = (ts >= pd.Timestamp('2026-07-01')) & (ts < pd.Timestamp('2026-09-01'))
    return {
        'sr_0x': p0['sr'],
        'sr_1x': p1['sr'],
        'sr_2x': p2['sr'],
        'sr_3x': round(_sr(c['r3_4h']), 4),
        'be_x': c['be_x'],
        'ann_ret_pct': p1['ann_ret_pct'],
        'ann_vol_pct': p1['ann_vol_pct'],
        'mdd_pct': p1['mdd_pct'],
        'calmar': p1['calmar'],
        'to_yr': c['ann_to_x'],
        'ex_kurt_4h': p1['ex_kurt'],
        'skew_4h': p1['skew'],
        'bear_1x': round(_sr(c['r1_4h'][bear_m]), 3),
        'ja26_1x': round(_sr(c['r1_4h'][ja_m]), 3),
        'pos_coins': int(np.sum(c['coin_net_1x'] > 0.0)),
        'n_coins': int(len(bundle.symbols)),
        'max_abs_net': c['max_abs_net'],
    }


def _apply_cold_overlays_suite(bundle: CryptoMarketBundle, w_raw: np.ndarray, qv: np.ndarray) -> dict[str, dict[str, Any]]:
    w_rp50 = apply_coin_risk_parity_pre_deadband(bundle, w_raw, vol_gamma=0.50, deadband=0.005, max_net=0.05)
    w_cvxgarch = apply_causal_garch_dvol_tailcap_overlay(bundle, w_raw, **OPT07_R4_TRIPLECROWN_CFG)
    w_rp50_cvx = apply_causal_garch_dvol_tailcap_overlay(bundle, w_rp50, **OPT07_R4_TRIPLECROWN_CFG)
    w_rp50_r3g = apply_causal_garch_dvol_tailcap_overlay(bundle, w_rp50, **OPT07_R3_GARCH_CFG)
    w_opt08_full = apply_causal_trade_throttle(bundle, w_raw, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv)
    w_opt08_noadv = apply_causal_trade_throttle(bundle, w_raw, cfg=OPT08_FIRMBLEND_NO_ADVCAP_CFG, quote_vol_4h=None)
    w_stack_full = apply_causal_trade_throttle(bundle, w_rp50_cvx, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv)
    w_stack_noadv = apply_causal_trade_throttle(bundle, w_rp50_cvx, cfg=OPT08_FIRMBLEND_NO_ADVCAP_CFG, quote_vol_4h=None)

    raw_m = _eval_compact_4h(bundle, w_raw)
    variants = {
        '0_Raw_Base': raw_m,
        '1_Opt07_RP50_Only': _eval_compact_4h(bundle, w_rp50),
        '2_Opt07_CvxGARCH_Only': _eval_compact_4h(bundle, w_cvxgarch),
        '3_Opt07_RP50_Plus_CvxGARCH': _eval_compact_4h(bundle, w_rp50_cvx),
        '4_Opt07_RP50_Plus_R3GARCH': _eval_compact_4h(bundle, w_rp50_r3g),
        '5_Opt08_FirmBlend_LockedR3_ADV25M': _eval_compact_4h(bundle, w_opt08_full),
        '6_Opt08_FirmBlend_NoADVCap': _eval_compact_4h(bundle, w_opt08_noadv),
        '7_Stacked_Opt07_Plus_Opt08_ADV25M': _eval_compact_4h(bundle, w_stack_full),
        '8_Stacked_Opt07_Plus_Opt08_NoADVCap': _eval_compact_4h(bundle, w_stack_noadv),
    }
    for m in variants.values():
        m['d_sr_0x'] = round(m['sr_0x'] - raw_m['sr_0x'], 4)
        m['d_sr_1x'] = round(m['sr_1x'] - raw_m['sr_1x'], 4)
        m['d_sr_2x'] = round(m['sr_2x'] - raw_m['sr_2x'], 4)
        m['d_mdd_pct'] = round(m['mdd_pct'] - raw_m['mdd_pct'], 2)
        m['d_calmar'] = round(m['calmar'] - raw_m['calmar'], 3)
        m['d_exk4h'] = round(m['ex_kurt_4h'] - raw_m['ex_kurt_4h'], 2)
    return variants


def _unit_vec(d: dict[int, float]) -> np.ndarray:
    v = np.zeros(40, dtype=np.float64)
    for k, val in d.items():
        v[k] = val
    return v / max(float(np.linalg.norm(v)), 1e-12)


def audit_disjoint_u44_replay(b16: CryptoMarketBundle, b60: CryptoMarketBundle, qv16: np.ndarray) -> dict[str, Any]:
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    b44 = slice_bundle_by_indices(b60, u44_idx)

    qv60 = load_causal_4h_quote_vol(b60)
    qv44 = qv60[:, u44_idx].copy()

    # Exact zero-param 4-Law economic vector from mech_audit_r5.py
    c_carry = _unit_vec({21: -0.5, 24: -0.5, 25: -0.5})
    c_basis = _unit_vec({27: -0.5, 29: -0.5})
    c_crowd = _unit_vec({32: -0.5, 34: -0.5})
    c_mom = _unit_vec({5: 0.4, 12: 0.4, 17: 0.4, 18: 0.4})
    c_eq4 = c_carry + c_basis + c_crowd + c_mom
    c_eq4 = c_eq4 / float(np.linalg.norm(c_eq4))

    def _build_fast_zero_rl_bases(bundle: CryptoMarketBundle, v17_odd: np.ndarray) -> dict[str, np.ndarray]:
        # 1. Exact CorrSqueezeCryptoEnv rollout for Lin_Equal4Laws (matches Opt-09 R5/R7!)
        w_eq4_env = rollout_linear_actor_walkforward(bundle, [c_eq4] * 6, env_cfg=CryptoEnvConfig(max_net=0.05), scale=1.5)
        # 2. Fast vectorized signal_to_c0_weights for Lin_Equal4Laws (pure rank-vol baseline)
        sig_eq4 = np.einsum('tnf,f->tn', bundle.X_odd.astype(np.float64), c_eq4)
        w_eq4_sig = signal_to_c0_weights(bundle, sig_eq4, rebalance_bars=6, ema_alpha=0.28, target_vol_ann=0.14)
        # 3. Opt-03 V17_R4_13Law (frozen production 13-law composite)
        w_opt03_13 = signal_to_c0_weights(bundle, np.mean(v17_odd, axis=-1), rebalance_bars=6, ema_alpha=0.28, target_vol_ann=0.14)
        # 4. Opt-03 V17_R4_NonBas7 (frozen 7 non-basis laws)
        nb7_local = [i - 54 for i in ORTHO_PHYSICS_V17_NONBASIS_IDX]
        w_opt03_nb7 = signal_to_c0_weights(bundle, np.mean(v17_odd[:, :, nb7_local], axis=-1), rebalance_bars=6, ema_alpha=0.28, target_vol_ann=0.14)
        return {
            'Lin_Equal4Laws_Env': w_eq4_env,
            'Lin_Equal4Laws_SigC0': w_eq4_sig,
            'Opt03_V17_R4_13Law': w_opt03_13,
            'Opt03_V17_R4_NonBas7': w_opt03_nb7,
        }

    v17_odd16, _ = compute_v17_new_physics_panels(b16)
    v17_odd44, _ = compute_v17_new_physics_panels(b44)
    v17_odd60, _ = compute_v17_new_physics_panels(b60)

    bases_u16 = _build_fast_zero_rl_bases(b16, v17_odd16)
    bases_u44 = _build_fast_zero_rl_bases(b44, v17_odd44)

    opt03_train_oos_check = {}
    for uname, bun, odd in [('u16', b16, v17_odd16), ('u44_disjoint', b44, v17_odd44), ('u60', b60, v17_odd60)]:
        s13 = np.mean(odd, axis=-1)
        w_tr = signal_to_c0_weights(bun, s13, start='2021-03-01', end='2024-01-01', rebalance_bars=6, ema_alpha=0.28)
        w_oo = signal_to_c0_weights(bun, s13, start=OOS_START, end=OOS_END, rebalance_bars=6, ema_alpha=0.28)
        c_tr = extract_returns_and_components(bun, w_tr, timeframe='4h', start='2021-03-01', end='2024-01-01')
        c_oo = extract_returns_and_components(bun, w_oo, timeframe='4h', start=OOS_START, end=OOS_END)
        p_oo = _perf_summary(c_oo['r1_4h'])
        opt03_train_oos_check[uname] = {
            'train_1x': round(_sr(c_tr['r1_4h']), 4),
            'train_2x': round(_sr(c_tr['r2_4h']), 4),
            'oos_1x': round(_sr(c_oo['r1_4h']), 4),
            'oos_2x': round(_sr(c_oo['r2_4h']), 4),
            'oos_mdd_pct': p_oo['mdd_pct'],
            'oos_calmar': p_oo['calmar'],
            'oos_pos_coins': int(np.sum(c_oo['coin_net_1x'] > 0.0)),
            'n_coins': len(bun.symbols),
        }

    res_u16, res_u44 = {}, {}
    for bname in bases_u16:
        res_u16[bname] = _apply_cold_overlays_suite(b16, bases_u16[bname], qv16)
        res_u44[bname] = _apply_cold_overlays_suite(b44, bases_u44[bname], qv44)

    overlay_keys = list(next(iter(res_u16.values())).keys())
    agg_compare = {}
    for ok in overlay_keys:
        u16_d0 = [res_u16[b][ok]['d_sr_0x'] for b in bases_u16]
        u44_d0 = [res_u44[b][ok]['d_sr_0x'] for b in bases_u44]
        u16_d1 = [res_u16[b][ok]['d_sr_1x'] for b in bases_u16]
        u44_d1 = [res_u44[b][ok]['d_sr_1x'] for b in bases_u44]
        u16_d2 = [res_u16[b][ok]['d_sr_2x'] for b in bases_u16]
        u44_d2 = [res_u44[b][ok]['d_sr_2x'] for b in bases_u44]
        agg_compare[ok] = {
            'u16_mean_d0x': round(float(np.mean(u16_d0)), 4),
            'u44_mean_d0x': round(float(np.mean(u44_d0)), 4),
            'u16_mean_d1x': round(float(np.mean(u16_d1)), 4),
            'u44_mean_d1x': round(float(np.mean(u44_d1)), 4),
            'u16_mean_d2x': round(float(np.mean(u16_d2)), 4),
            'u44_mean_d2x': round(float(np.mean(u44_d2)), 4),
            'u16_wins_4': int(sum(1 for x in u16_d1 if x > 0.0)),
            'u44_wins_4': int(sum(1 for x in u44_d1 if x > 0.0)),
            'u16_mean_dMDD': round(float(np.mean([res_u16[b][ok]['d_mdd_pct'] for b in bases_u16])), 2),
            'u44_mean_dMDD': round(float(np.mean([res_u44[b][ok]['d_mdd_pct'] for b in bases_u44])), 2),
            'u16_mean_dExK4h': round(float(np.mean([res_u16[b][ok]['d_exk4h'] for b in bases_u16])), 2),
            'u44_mean_dExK4h': round(float(np.mean([res_u44[b][ok]['d_exk4h'] for b in bases_u44])), 2),
        }

    return {
        'u44_n_coins': len(b44.symbols),
        'u44_symbols_sample': b44.symbols[:10],
        'opt03_train_vs_oos_universality': opt03_train_oos_check,
        'u16_zero_rl_overlays': res_u16,
        'u44_zero_rl_overlays': res_u44,
        'u16_vs_u44_aggregate_deltas': agg_compare,
    }


# ---------------------------------------------------------------------------
# PART 5A: Synthetic Placebo / Null-Distribution Torture Test (60 Null Runs)
# ---------------------------------------------------------------------------

def audit_synthetic_placebos(
    b16: CryptoMarketBundle,
    w_template: np.ndarray,
    qv16: np.ndarray,
    *,
    n_reps: int = 20,
    seed: int = 20261212,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ts = b16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    t0, t1 = int(oix[0]), int(oix[-1]) + 1
    T, N = w_template.shape
    n_oos = t1 - t0
    w_oos_tpl = np.asarray(w_template[t0:t1], dtype=np.float64)

    def _run_null_family(gen_fn, label: str) -> dict[str, Any]:
        sr0_raw, sr1_raw = [], []
        sr0_o7, sr1_o7, d0_o7, d1_o7 = [], [], [], []
        sr0_o8, sr1_o8, d0_o8, d1_o8 = [], [], [], []
        sr0_st, sr1_st, d0_st, d1_st = [], [], [], []
        kurt_raw, kurt_o7 = [], []

        for rep in range(n_reps):
            w_null = np.zeros((T, N), dtype=np.float32)
            w_null[t0:t1] = gen_fn(rep).astype(np.float32)
            w_null[~b16.alive] = 0.0

            c_raw = extract_returns_and_components(b16, w_null, timeframe='4h')
            w_o7 = apply_causal_garch_dvol_tailcap_overlay(
                b16,
                apply_coin_risk_parity_pre_deadband(b16, w_null, vol_gamma=0.50, deadband=0.005, max_net=0.05),
                **OPT07_R4_TRIPLECROWN_CFG,
            )
            c_o7 = extract_returns_and_components(b16, w_o7, timeframe='4h')
            w_o8 = apply_causal_trade_throttle(b16, w_null, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
            c_o8 = extract_returns_and_components(b16, w_o8, timeframe='4h')
            w_st = apply_causal_trade_throttle(b16, w_o7, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
            c_st = extract_returns_and_components(b16, w_st, timeframe='4h')

            s0r, s1r = _sr(c_raw['r0_4h']), _sr(c_raw['r1_4h'])
            s07, s17 = _sr(c_o7['r0_4h']), _sr(c_o7['r1_4h'])
            s08, s18 = _sr(c_o8['r0_4h']), _sr(c_o8['r1_4h'])
            s0s, s1s = _sr(c_st['r0_4h']), _sr(c_st['r1_4h'])

            sr0_raw.append(s0r); sr1_raw.append(s1r)
            sr0_o7.append(s07); sr1_o7.append(s17); d0_o7.append(s07 - s0r); d1_o7.append(s17 - s1r)
            sr0_o8.append(s08); sr1_o8.append(s18); d0_o8.append(s08 - s0r); d1_o8.append(s18 - s1r)
            sr0_st.append(s0s); sr1_st.append(s1s); d0_st.append(s0s - s0r); d1_st.append(s1s - s1r)
            kurt_raw.append(_perf_summary(c_raw['r1_4h'])['ex_kurt'])
            kurt_o7.append(_perf_summary(c_o7['r1_4h'])['ex_kurt'])

        def _stats(a: list[float]) -> dict[str, Any]:
            arr = np.asarray(a, dtype=np.float64)
            return {
                'mean': round(float(np.mean(arr)), 4),
                'std': round(float(np.std(arr, ddof=1)), 4),
                'min': round(float(np.min(arr)), 4),
                'max': round(float(np.max(arr)), 4),
                'frac_gt_0p5': round(float(np.mean(arr > 0.5)), 3),
                'frac_gt_0': round(float(np.mean(arr > 0.0)), 3),
                'gt_0p5_finite_sample': binomial_exceedance_summary(arr, 0.5, strict=True),
                'gt_0_finite_sample': binomial_exceedance_summary(arr, 0.0, strict=True),
                'ge_2p0_finite_sample': binomial_exceedance_summary(arr, 2.0, strict=False),
            }

        return {
            'family': label, 'n_reps': n_reps,
            'raw_0x': _stats(sr0_raw), 'raw_1x': _stats(sr1_raw),
            'opt07_0x': _stats(sr0_o7), 'opt07_1x': _stats(sr1_o7),
            'opt07_delta_0x': _stats(d0_o7), 'opt07_delta_1x': _stats(d1_o7),
            'opt08_0x': _stats(sr0_o8), 'opt08_1x': _stats(sr1_o8),
            'opt08_delta_0x': _stats(d0_o8), 'opt08_delta_1x': _stats(d1_o8),
            'stacked_0x': _stats(sr0_st), 'stacked_1x': _stats(sr1_st),
            'stacked_delta_0x': _stats(d0_st), 'stacked_delta_1x': _stats(d1_st),
            'mean_exk4h_raw': round(float(np.mean(kurt_raw)), 2),
            'mean_exk4h_opt07': round(float(np.mean(kurt_o7)), 2),
        }

    def _gen_block_sign(_rep: int) -> np.ndarray:
        n_blk = int(math.ceil(n_oos / 42.0))
        s_vec = np.repeat(rng.choice([-1.0, 1.0], size=n_blk), 42)[:n_oos]
        return w_oos_tpl * s_vec[:, None]

    def _gen_coin_perm(_rep: int) -> np.ndarray:
        perm = rng.permutation(N)
        if np.all(perm == np.arange(N)):
            perm = np.roll(np.arange(N), 1)
        return w_oos_tpl[:, perm]

    def _gen_time_shift(_rep: int) -> np.ndarray:
        return np.roll(w_oos_tpl, int(rng.integers(240, n_oos - 240)), axis=0)

    w_neg = (-w_template).astype(np.float32)
    w_neg_o7 = apply_causal_garch_dvol_tailcap_overlay(
        b16, apply_coin_risk_parity_pre_deadband(b16, w_neg, vol_gamma=0.50, deadband=0.005, max_net=0.05),
        **OPT07_R4_TRIPLECROWN_CFG,
    )
    w_pos_o7 = apply_causal_garch_dvol_tailcap_overlay(
        b16, apply_coin_risk_parity_pre_deadband(b16, w_template, vol_gamma=0.50, deadband=0.005, max_net=0.05),
        **OPT07_R4_TRIPLECROWN_CFG,
    )
    w_neg_o8 = apply_causal_trade_throttle(b16, w_neg, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
    w_pos_o8 = apply_causal_trade_throttle(b16, w_template, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)

    # Self-contained Static Coin-Bias & Pure Zero-Mean AR(1) Null Addendum (reproducible end-to-end)
    mean_w_coin = np.mean(w_oos_tpl, axis=0)
    coin_names = list(b16.symbols)
    order_desc = np.argsort(-mean_w_coin)
    order_asc = np.argsort(mean_w_coin)
    top3_long = {coin_names[int(i)]: round(float(mean_w_coin[int(i)]), 5) for i in order_desc[:3]}
    top3_short = {coin_names[int(i)]: round(float(mean_w_coin[int(i)]), 5) for i in order_asc[:3]}
    w_static = np.zeros((T, N), dtype=np.float32)
    w_static[t0:t1] = mean_w_coin[None, :].astype(np.float32)
    w_static[~b16.alive] = 0.0
    w_static_o7 = apply_causal_garch_dvol_tailcap_overlay(
        b16,
        apply_coin_risk_parity_pre_deadband(b16, w_static, vol_gamma=0.50, deadband=0.005, max_net=0.05),
        **OPT07_R4_TRIPLECROWN_CFG,
    )
    st_raw = _eval_compact_4h(b16, w_static)
    st_o7 = _eval_compact_4h(b16, w_static_o7)

    rng_ar1 = np.random.default_rng(int(seed) + 777)
    tpl_gross_scale = float(np.mean(np.sum(np.abs(w_oos_tpl), axis=1)))
    ar1_raw0, ar1_raw1, ar1_o7_0, ar1_o7_1, ar1_d0_o7, ar1_o8_0, ar1_o8_1 = [], [], [], [], [], [], []
    phi = 0.90
    innov_sd = math.sqrt(1.0 - phi * phi)
    for _rep in range(n_reps):
        z = np.zeros((n_oos, N), dtype=np.float64)
        eps = rng_ar1.standard_normal((n_oos, N))
        z[0] = eps[0]
        for k in range(1, n_oos):
            z[k] = phi * z[k - 1] + innov_sd * eps[k]
        z -= np.mean(z, axis=1, keepdims=True)
        g = np.sum(np.abs(z), axis=1, keepdims=True)
        z = np.where(g > 1e-12, z / np.maximum(g, 1e-12) * tpl_gross_scale, 0.0)
        w_ar = np.zeros((T, N), dtype=np.float32)
        w_ar[t0:t1] = z.astype(np.float32)
        w_ar[~b16.alive] = 0.0
        ca = extract_returns_and_components(b16, w_ar, timeframe='4h')
        wa7 = apply_causal_garch_dvol_tailcap_overlay(
            b16,
            apply_coin_risk_parity_pre_deadband(b16, w_ar, vol_gamma=0.50, deadband=0.005, max_net=0.05),
            **OPT07_R4_TRIPLECROWN_CFG,
        )
        ca7 = extract_returns_and_components(b16, wa7, timeframe='4h')
        wa8 = apply_causal_trade_throttle(b16, w_ar, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
        ca8 = extract_returns_and_components(b16, wa8, timeframe='4h')
        s0r, s1r = _sr(ca['r0_4h']), _sr(ca['r1_4h'])
        s07, s17 = _sr(ca7['r0_4h']), _sr(ca7['r1_4h'])
        s08, s18 = _sr(ca8['r0_4h']), _sr(ca8['r1_4h'])
        ar1_raw0.append(s0r); ar1_raw1.append(s1r)
        ar1_o7_0.append(s07); ar1_o7_1.append(s17); ar1_d0_o7.append(s07 - s0r)
        ar1_o8_0.append(s08); ar1_o8_1.append(s18)

    zero_of_n = exact_clopper_pearson_ci(0, n_reps, alpha=0.05)

    return {
        'small_sample_placebo_limitation': {
            'n_reps_per_family': int(n_reps),
            'n_families': 4,
            'total_null_draws': int(n_reps * 4),
            'zero_exceedance_phipson_smyth_p_emp': zero_of_n['p_emp_phipson_smyth'],
            'zero_exceedance_cp95_one_sided_upper': zero_of_n['cp95_one_sided_upper'],
            'zero_exceedance_cp95_two_sided_ci': zero_of_n['cp95_two_sided_ci'],
            'warning': (
                f'Each synthetic null family ran only B={n_reps} draws. NEVER interpret 0/{n_reps} exceedances as '
                f'p=0.000 or zero probability: exact finite-sample Phipson-Smyth p_emp = 1/{n_reps + 1} = '
                f'{zero_of_n["p_emp_phipson_smyth"]:.4f} and one-sided 95% Clopper-Pearson upper bound = '
                f'{zero_of_n["cp95_one_sided_upper"] * 100:.2f}% (two-sided 95% CI: '
                f'[0.00%, {zero_of_n["cp95_two_sided_ci"][1] * 100:.2f}%]).'
            ),
        },
        'block_sign_randomized_20': _run_null_family(_gen_block_sign, 'BlockSign42_Null'),
        'coin_permuted_20': _run_null_family(_gen_coin_perm, 'CoinPerm_Null'),
        'time_shifted_20': _run_null_family(_gen_time_shift, 'CircularTimeShift_Null'),
        'sign_flip_anti_alpha_sanity': {
            'pos_raw_0x_1x': [_eval_compact_4h(b16, w_template)['sr_0x'], _eval_compact_4h(b16, w_template)['sr_1x']],
            'neg_raw_0x_1x': [_eval_compact_4h(b16, w_neg)['sr_0x'], _eval_compact_4h(b16, w_neg)['sr_1x']],
            'pos_opt07_0x_1x': [_eval_compact_4h(b16, w_pos_o7)['sr_0x'], _eval_compact_4h(b16, w_pos_o7)['sr_1x']],
            'neg_opt07_0x_1x': [_eval_compact_4h(b16, w_neg_o7)['sr_0x'], _eval_compact_4h(b16, w_neg_o7)['sr_1x']],
            'pos_opt08_0x_1x': [_eval_compact_4h(b16, w_pos_o8)['sr_0x'], _eval_compact_4h(b16, w_pos_o8)['sr_1x']],
            'neg_opt08_0x_1x': [_eval_compact_4h(b16, w_neg_o8)['sr_0x'], _eval_compact_4h(b16, w_neg_o8)['sr_1x']],
            'opt07_odd_symmetry_err': float(np.max(np.abs(w_pos_o7 + w_neg_o7))),
            'opt08_odd_symmetry_err': float(np.max(np.abs(w_pos_o8 + w_neg_o8))),
        },
        'static_coin_bias_and_ar1_null_addendum': {
            'hier2l_unscaled_static_mean_weights_top3_long': top3_long,
            'hier2l_unscaled_static_mean_weights_top3_short': top3_short,
            'static_net_bias_sum': round(float(np.sum(mean_w_coin)), 5),
            'pure_static_mean_portfolio_raw_0x_1x': [round(st_raw['sr_0x'], 3), round(st_raw['sr_1x'], 3)],
            'pure_static_mean_portfolio_opt07_0x_1x': [round(st_o7['sr_0x'], 3), round(st_o7['sr_1x'], 3)],
            'pure_static_mean_opt07_lift_0x_1x': [
                round(st_o7['sr_0x'] - st_raw['sr_0x'], 3),
                round(st_o7['sr_1x'] - st_raw['sr_1x'], 3),
            ],
            'pure_ar1_zero_mean_null_n20': {
                'n_reps': int(n_reps),
                'seed': int(seed) + 777,
                'phi': phi,
                'raw_0x_mean_std': [round(float(np.mean(ar1_raw0)), 3), round(float(np.std(ar1_raw0, ddof=1)), 3)],
                'raw_1x_mean': round(float(np.mean(ar1_raw1)), 3),
                'opt07_0x_mean': round(float(np.mean(ar1_o7_0)), 3),
                'opt07_delta_0x': round(float(np.mean(ar1_d0_o7)), 3),
                'opt07_1x_mean': round(float(np.mean(ar1_o7_1)), 3),
                'opt08_0x_mean': round(float(np.mean(ar1_o8_0)), 3),
                'opt08_1x_mean': round(float(np.mean(ar1_o8_1)), 3),
                'opt07_1x_gt_0p5_finite_sample': binomial_exceedance_summary(np.asarray(ar1_o7_1), 0.5, strict=True),
                'opt07_d0x_gt_0p5_finite_sample': binomial_exceedance_summary(np.asarray(ar1_d0_o7), 0.5, strict=True),
                'opt08_1x_gt_0p5_finite_sample': binomial_exceedance_summary(np.asarray(ar1_o8_1), 0.5, strict=True),
            },
            'explanation': (
                'Opt-07 does NOT hallucinate alpha from zero-mean AR(1) or block-sign-flipped noise, '
                'BUT Moreira-Muir volatility-scaling mechanically amplifies any persistent positive drift—'
                'including a zero-timing constant static coin-bias portfolio (+0.905 -> +1.184 0x, +0.279 SR)—'
                'which explains CircularTimeShift_Null jumping +0.426 -> +0.714 (+0.288 0x).'
            ),
        },
    }


# ---------------------------------------------------------------------------
# PART 5B: Mode B v2 Deep Forensic Audit
# ---------------------------------------------------------------------------

def audit_mode_b_v2_deep(
    b1h: HourlyMarketBundle,
    target_comps: dict[str, dict[str, Any]],
    *,
    rho_bar: float,
    disp_emp_4h: float,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    models = {
        'H1V2_Fam1_Macro24h': ('H1V2_Fam1_Macro24h_ProxL1_12hReb_oos.npz', ('val_gated_weights', 'weights_1h')),
        'H1V2_Fam2_MacroAnchor': ('H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO_oos.npz', ('val_gated_weights', 'weights_1h')),
        'H1V2_Fam3_PureBasis': ('H1V2_Fam3_PureBasis_FundWin24h_ProxL1_oos.npz', ('val_gated_weights', 'weights_1h')),
        'H1V2_Fam4_PurePrice': ('H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1_oos.npz', ('val_gated_weights', 'weights_1h')),
        'ModeB_V2_Raw': ('ModeB_V2_1h_WtEns_24S_ValGated_Raw_oos.npz', ('weights_1h',)),
        'ModeB_V2_CausalInvCorrDD': ('ModeB_V2_1h_WtEns_24S_CausalInvCorrDD_oos.npz', ('weights_1h',)),
        'MTF_4hModeA_1hModeBV2_Eq50': ('MTF_4hModeA_1hModeBV2_Eq50_50_oos.npz', ('weights_1h',)),
        'MTF_4hModeA_1hModeBV2_InvCorrDD': ('MTF_4hModeA_1hModeBV2_CausalInvCorrDD_oos.npz', ('weights_1h',)),
    }
    hier_4h = target_comps['Hier2L_Bal_8p5']['r1_4h']
    fam1_4h = target_comps['V16_Fam1']['r1_4h']
    pr_4h = target_comps['V16_PreReg_40F']['r1_4h']

    res: dict[str, Any] = {}
    for mname, (fname, pkeys) in models.items():
        p = HOURLY_V2_DIR / fname
        if not p.is_file():
            continue
        w = _load_npz_weights(p, pkeys)
        c = extract_returns_and_components(b1h, w, timeframe='1h')
        p1 = _perf_summary(c['nr_1x'], BARS_PER_YEAR_1H)
        p2 = _perf_summary(c['nr_2x'], BARS_PER_YEAR_1H)
        ts_1h = c['ts_native']
        sp6 = {sp: round(_sr(c['nr_1x'][(ts_1h >= pd.Timestamp(s0)) & (ts_1h < pd.Timestamp(s1))], BARS_PER_YEAR_1H), 3) for sp, s0, s1 in SUBPERIODS_6}

        cn = c['coin_net_1x']
        tot_cn = float(np.sum(cn))
        ord_c = np.argsort(cn)[::-1]
        trx_i = b1h.symbols.index('TRXUSDT')
        xrp_i = b1h.symbols.index('XRPUSDT')

        def _ex_coin_sr(drop_i: int) -> float:
            w2 = w.copy()
            w2[:, drop_i] = 0.0
            return round(_sr(extract_returns_and_components(b1h, w2, timeframe='1h')['nr_1x'], BARS_PER_YEAR_1H), 4)

        price_sum = float(np.sum(c['price_bar']) * 100.0)
        fund_sum = float(np.sum(c['fund_bar']) * 100.0)
        fee_sum = float(np.sum(c['fee_bar']) * 100.0)
        imp_sum = float(np.sum(c['imp_bar']) * 100.0)

        s_day = pd.Series(c['nr_1x'], index=ts_1h).resample('1D').apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        d_arr = s_day.to_numpy(np.float64)
        ord_d = np.argsort(d_arr)[::-1]

        res[mname] = {
            'sr_0x_1h': round(_sr(c['nr_0x'], BARS_PER_YEAR_1H), 4),
            'sr_1x_1h': p1['sr'],
            'sr_2x_1h': p2['sr'],
            'sr_3x_1h': round(_sr(c['nr_3x'], BARS_PER_YEAR_1H), 4),
            'sr_1x_4h_clock': round(_sr(c['r1_4h']), 4),
            'sr_2x_4h_clock': round(_sr(c['r2_4h']), 4),
            'vr_4h_vs_4x1h': c['vr_4h_vs_4x1h'],
            'freq_inflation_1x': c['freq_inflation_1x_sr'],
            'be_x': c['be_x'],
            'ann_ret_pct': p1['ann_ret_pct'],
            'ann_vol_pct': p1['ann_vol_pct'],
            'mdd_pct': p1['mdd_pct'],
            'calmar': p1['calmar'],
            'to_yr': c['ann_to_x'],
            'ex_kurt_1h': p1['ex_kurt'],
            'ex_kurt_4h': _perf_summary(c['r1_4h'])['ex_kurt'],
            'subperiods_6_1h': sp6,
            'pos_subperiods_6': int(sum(1 for v in sp6.values() if v > 0.0)),
            'pos_coins': int(np.sum(cn > 0.0)),
            'top1_coin': {'sym': b1h.symbols[int(ord_c[0])], 'pnl_pct': round(float(cn[ord_c[0]] * 100.0), 2), 'share_pct': round(float(cn[ord_c[0]] / max(tot_cn, 1e-12) * 100.0), 1)},
            'worst_coin': {'sym': b1h.symbols[int(ord_c[-1])], 'pnl_pct': round(float(cn[ord_c[-1]] * 100.0), 2)},
            'xrp_pnl_pct': round(float(cn[xrp_i] * 100.0), 2),
            'ex_trx_1h_sr': _ex_coin_sr(trx_i),
            'ex_top1_1h_sr': _ex_coin_sr(int(ord_c[0])),
            'pnl_decomp_cum_pct': {
                'price_pct': round(price_sum, 2),
                'funding_pct': round(fund_sum, 2),
                'fee_pct': round(-fee_sum, 2),
                'impact_pct': round(-imp_sum, 2),
                'net_1x_pct': round(price_sum + fund_sum - fee_sum - imp_sum, 2),
                'funding_share_of_gross_pct': round(fund_sum / max(price_sum + fund_sum, 1e-6) * 100.0, 1),
            },
            'day_concentration': {
                'sr_1d_full': round(_sr(d_arr, 365.0), 4),
                'ex_top5_days_sr': round(_sr(d_arr[ord_d[5:]], 365.0), 4),
                'ex_top10_days_sr': round(_sr(d_arr[ord_d[10:]], 365.0), 4),
                'top5_days_pnl_share_pct': round(float(np.sum(d_arr[ord_d[:5]]) / max(float(np.sum(d_arr)), 1e-12) * 100.0), 2),
                'top10_days_pnl_share_pct': round(float(np.sum(d_arr[ord_d[:10]]) / max(float(np.sum(d_arr)), 1e-12) * 100.0), 2),
                'top3_days': [{'date': str(s_day.index[int(i)].date()), 'ret_bps': round(float(d_arr[i] * 1e4), 1)} for i in ord_d[:3]],
            },
            'corr_with_4h_champs': {
                'Hier2L_Bal': round(float(np.corrcoef(c['r1_4h'], hier_4h)[0, 1]), 3),
                'V16_Fam1': round(float(np.corrcoef(c['r1_4h'], fam1_4h)[0, 1]), 3),
                'V16_PreReg_40F': round(float(np.corrcoef(c['r1_4h'], pr_4h)[0, 1]), 3),
            },
            'haircuts_4h_clock': compute_adversarial_haircuts(c['r1_4h'], rho_bar=rho_bar, disp_emp_4h=disp_emp_4h, boot_idx=boot_idx),
        }
    return res


# ---------------------------------------------------------------------------
# PART 6: Controlled 2x2 Decomposition (Risk vs Exec + Interaction + 1h VR Audit)
# ---------------------------------------------------------------------------

def _pack_2x2_cell(c: dict[str, Any]) -> dict[str, Any]:
    p1_4h = _perf_summary(c['r1_4h'], BARS_PER_YEAR)
    p1_nat = _perf_summary(c['nr_1x'], c['bpy'])
    return {
        'timeframe': c['timeframe'],
        'sr_0x_4h': round(_sr(c['r0_4h']), 4),
        'sr_1x_4h': round(_sr(c['r1_4h']), 4),
        'sr_2x_4h': round(_sr(c['r2_4h']), 4),
        'sr_3x_4h': round(_sr(c['r3_4h']), 4),
        'sr_0x_native': round(_sr(c['nr_0x'], c['bpy']), 4),
        'sr_1x_native': round(_sr(c['nr_1x'], c['bpy']), 4),
        'sr_2x_native': round(_sr(c['nr_2x'], c['bpy']), 4),
        'sr_3x_native': round(_sr(c['nr_3x'], c['bpy']), 4),
        'vr_4h_vs_4x1h': c['vr_4h_vs_4x1h'],
        'ac1_1h': c['ac1_1h'],
        'freq_inflation_0x': c['freq_inflation_0x_sr'],
        'freq_inflation_1x': c['freq_inflation_1x_sr'],
        'mdd_pct_4h': p1_4h['mdd_pct'],
        'mdd_pct_native': p1_nat['mdd_pct'],
        'calmar_4h': p1_4h['calmar'],
        'calmar_native': p1_nat['calmar'],
        'to_yr': c['ann_to_x'],
        'be_x': c['be_x'],
        'ex_kurt_4h': p1_4h['ex_kurt'],
        'max_abs_net': c['max_abs_net'],
    }


def _summarize_2x2(base: dict, exec_only: dict, risk_only: dict, combined: dict) -> dict[str, Any]:
    """Compute exact main effects (Exec, Risk) and Interaction Term I = (C-B) - (E-B) - (R-B)
    on BOTH apples-to-apples UTC 4h-compounded Sharpe AND native clock Sharpe across 0x/1x/2x/3x."""
    decomp_4h, decomp_nat = {}, {}
    for cost in ('0x', '1x', '2x', '3x'):
        b4, e4, r4, c4 = base[f'sr_{cost}_4h'], exec_only[f'sr_{cost}_4h'], risk_only[f'sr_{cost}_4h'], combined[f'sr_{cost}_4h']
        decomp_4h[cost] = {
            'base': b4, 'exec_only': e4, 'risk_only': r4, 'combined': c4,
            'd_exec': round(e4 - b4, 4),
            'd_risk': round(r4 - b4, 4),
            'd_combined': round(c4 - b4, 4),
            'interaction_I': round((c4 - b4) - (e4 - b4) - (r4 - b4), 4),
        }
        bn, en, rn, cn = base[f'sr_{cost}_native'], exec_only[f'sr_{cost}_native'], risk_only[f'sr_{cost}_native'], combined[f'sr_{cost}_native']
        decomp_nat[cost] = {
            'base': bn, 'exec_only': en, 'risk_only': rn, 'combined': cn,
            'd_exec': round(en - bn, 4),
            'd_risk': round(rn - bn, 4),
            'd_combined': round(cn - bn, 4),
            'interaction_I': round((cn - bn) - (en - bn) - (rn - bn), 4),
        }
    return {
        'cells': {'baseline': base, 'exec_only': exec_only, 'risk_only': risk_only, 'combined': combined},
        'decomp_4h_clock': decomp_4h,
        'decomp_native_clock': decomp_nat,
    }


def audit_2x2_controlled_decomposition(
    b16: CryptoMarketBundle,
    b1h: HourlyMarketBundle,
    qv16: np.ndarray,
    weights_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Exact 2x2 controlled decomposition on identical 2024-01-01..2026-09-01 timestamps & 0x/1x/2x/3x costs."""
    out: dict[str, Any] = {}

    # 1. 4h 2x2 Matrix A: Base = V16_PreReg_40F | Exec = Opt-08 FirmBlend | Risk = Opt-07 RP50+CvxGARCH
    w_pr = weights_map['V16_PreReg_40F']
    w_pr_exec = apply_causal_trade_throttle(b16, w_pr, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
    w_pr_risk = apply_causal_garch_dvol_tailcap_overlay(
        b16, apply_coin_risk_parity_pre_deadband(b16, w_pr, vol_gamma=0.50, deadband=0.005, max_net=0.05),
        **OPT07_R4_TRIPLECROWN_CFG,
    )
    w_pr_comb = apply_causal_trade_throttle(b16, w_pr_risk, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
    out['matrix_A_4h_PreReg40F_Opt07Overlay_x_Opt08FirmBlend'] = _summarize_2x2(
        _pack_2x2_cell(extract_returns_and_components(b16, w_pr, timeframe='4h')),
        _pack_2x2_cell(extract_returns_and_components(b16, w_pr_exec, timeframe='4h')),
        _pack_2x2_cell(extract_returns_and_components(b16, w_pr_risk, timeframe='4h')),
        _pack_2x2_cell(extract_returns_and_components(b16, w_pr_comb, timeframe='4h')),
    )

    # 2. 4h 2x2 Matrix B: Base = Hier2L_Unscaled | Exec = Opt-08 FirmBlend | Risk = Opt-07 RP50+CvxGARCH
    w_hu = weights_map['Hier2L_Unscaled']
    w_hu_exec = apply_causal_trade_throttle(b16, w_hu, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
    w_hu_risk = apply_causal_garch_dvol_tailcap_overlay(
        b16, apply_coin_risk_parity_pre_deadband(b16, w_hu, vol_gamma=0.50, deadband=0.005, max_net=0.05),
        **OPT07_R4_TRIPLECROWN_CFG,
    )
    w_hu_comb = apply_causal_trade_throttle(b16, w_hu_risk, cfg=LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv16)
    out['matrix_B_4h_Hier2LUnscaled_Opt07Overlay_x_Opt08FirmBlend'] = _summarize_2x2(
        _pack_2x2_cell(extract_returns_and_components(b16, w_hu, timeframe='4h')),
        _pack_2x2_cell(extract_returns_and_components(b16, w_hu_exec, timeframe='4h')),
        _pack_2x2_cell(extract_returns_and_components(b16, w_hu_risk, timeframe='4h')),
        _pack_2x2_cell(extract_returns_and_components(b16, w_hu_comb, timeframe='4h')),
    )

    # 3. 1h 2x2 Matrix C: Base = Hier2L_Bal_8p5 (step_held_1h)
    #    Exec-Only = Opt-02 Firm-NTB only (zero brake) + TWAP
    #    Risk-Only = Opt-02 1h Brake only (ntb_mode='none', zero TWAP)
    #    Combined  = Opt-02 v2.3 full (Brake + Firm-NTB) + Adaptive TWAP
    w_hb_4h = weights_map['Hier2L_Bal_8p5']
    w_hb_1h_base = upsample_4h_weights_causal(w_hb_4h, b16.timestamps, b1h.timestamps)
    cfg_exec_only = ModeAV2Config(
        brake_strength=0.0, z1_strength=0.0, sq_strength=0.0, id168_strength=0.0, firm_fund_settle_beta=0.0
    )
    cfg_risk_only = make_v23_legacy_config(ntb_mode='none')
    cfg_v23_full = make_v23_legacy_config()
    w_hb_1h_ntb = apply_1h_mode_a_v2(b1h, w_hb_1h_base, config=cfg_exec_only)
    w_hb_1h_twap = apply_1h_causal_twap_slicer(b16, b1h, qv16, w_hb_1h_base, cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG)
    w_hb_1h_risk = apply_1h_mode_a_v2(b1h, w_hb_1h_base, config=cfg_risk_only)
    w_hb_1h_v23 = apply_1h_mode_a_v2(b1h, w_hb_1h_base, config=cfg_v23_full)
    w_hb_1h_comb_twap = apply_1h_causal_twap_slicer(b16, b1h, qv16, w_hb_1h_v23, cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG)

    out['matrix_C1_1h_Hier2LBal_Opt02Brake_x_FirmNTB'] = _summarize_2x2(
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_base, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_ntb, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_risk, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_v23, timeframe='1h')),
    )
    out['matrix_C2_1h_Hier2LBal_Opt02v23_x_AdapTWAP'] = _summarize_2x2(
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_base, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_twap, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_v23, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_hb_1h_comb_twap, timeframe='1h')),
    )

    # 4. 1h 2x2 Matrix D: Decomposing the headline "+3.40" (`Opt08_R7_All40F_1h`) from `Opt07_R3_RP50_Bal` (`+3.03`)!
    #    Base      = Opt07_R3_RP50_Bal (step_held_1h)
    #    Exec-Only = Opt08_R7_All40F_4h upsampled to 1h (4h FirmBlend only, ZERO 1h brake)
    #    Risk-Only = Opt-02 v2.2 Brake-Only (`ntb_mode='none'`) on Opt07_R3_RP50_Bal (ZERO 4h FirmBlend / TWAP)
    #    Combined  = Exported Opt08_R7_All40F_1h (`Inst_v22_AdapTWAP_POV100`, claimed +3.40!)
    w_o7r3_1h_base = upsample_4h_weights_causal(weights_map['Opt07_R3_RP50_Bal'], b16.timestamps, b1h.timestamps)
    w_o8r7_4h_as_1h = upsample_4h_weights_causal(weights_map['Opt08_R7_All40F_4h'], b16.timestamps, b1h.timestamps)
    w_o7r3_1h_risk = apply_1h_mode_a_v2(b1h, w_o7r3_1h_base, config=make_v22_legacy_config(ntb_mode='none'))
    w_o8r7_1h_comb = weights_map['Opt08_R7_All40F_1h']
    out['matrix_D_1h_Opt07R3_Headline3p40_Decomp'] = _summarize_2x2(
        _pack_2x2_cell(extract_returns_and_components(b1h, w_o7r3_1h_base, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_o8r7_4h_as_1h, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_o7r3_1h_risk, timeframe='1h')),
        _pack_2x2_cell(extract_returns_and_components(b1h, w_o8r7_1h_comb, timeframe='1h')),
    )

    return out


# ---------------------------------------------------------------------------
# PART 7: Signal-Available vs Trade-Execution Time & 0ms Funding-Race Audit
# ---------------------------------------------------------------------------

def audit_timing_and_funding_race(
    b16: CryptoMarketBundle,
    b1h: HourlyMarketBundle,
    weights_map: dict[str, np.ndarray],
    tf_map: dict[str, str],
) -> dict[str, Any]:
    """Quantify the exact impact of:
    1) 0ms Binance funding-settlement race (`w[t-2]` pays `funding[t]` vs simulator `w[t-1]` pays `funding[t]`);
    2) +1 bar execution latency delay (`w[t-2]` earns BOTH `ret1[t]` and `funding[t]`);
    3) Mode A v2.4 `hr%8==7` funding-skew 0ms-race check."""
    audit_names = [
        'V16_PreReg_40F', 'V16_Fam1', 'Hier2L_Bal_8p5', 'Opt09_PlateauAvg6',
        'Opt07_R3_RP50_Bal', 'Opt07_R4_TripleCrown',
        'Opt08_R7_All40F_4h', 'Opt08_R7_All40F_1h', 'Opt08_R7_OrthoMeta_1h',
        'Opt02_ModeAv23_Bal', 'ModeB_V2_CausalInvCorrDD',
    ]
    rows: dict[str, Any] = {}
    for name in audit_names:
        tf = tf_map[name]
        bun = b1h if tf == '1h' else b16
        w = weights_map[name]
        c_sim = extract_returns_and_components(bun, w, timeframe=tf, funding_lag_bars=1)
        c_live_fund = extract_returns_and_components(bun, w, timeframe=tf, funding_lag_bars=2)
        # +1 bar execution delay
        w_lag1 = np.zeros_like(w)
        w_lag1[1:] = w[:-1]
        w_lag1[~bun.alive] = 0.0
        c_lag1 = extract_returns_and_components(bun, w_lag1, timeframe=tf, funding_lag_bars=1)

        sr1_sim_nat = _sr(c_sim['nr_1x'], c_sim['bpy'])
        sr1_livef_nat = _sr(c_live_fund['nr_1x'], c_sim['bpy'])
        sr1_lag1_nat = _sr(c_lag1['nr_1x'], c_sim['bpy'])
        sr1_sim_4h = _sr(c_sim['r1_4h'])
        sr1_livef_4h = _sr(c_live_fund['r1_4h'])
        sr1_lag1_4h = _sr(c_lag1['r1_4h'])

        rows[name] = {
            'timeframe': tf,
            'sim_sr_1x_native': round(sr1_sim_nat, 4),
            'live_fund_lag2_sr_1x_native': round(sr1_livef_nat, 4),
            'funding_0ms_race_bias_native': round(sr1_sim_nat - sr1_livef_nat, 4),
            'sim_sr_1x_4h': round(sr1_sim_4h, 4),
            'live_fund_lag2_sr_1x_4h': round(sr1_livef_4h, 4),
            'funding_0ms_race_bias_4h': round(sr1_sim_4h - sr1_livef_4h, 4),
            'sim_funding_cum_pct': round(float(np.sum(c_sim['fund_bar']) * 100.0), 3),
            'live_fund_lag2_cum_pct': round(float(np.sum(c_live_fund['fund_bar']) * 100.0), 3),
            'lag1_bar_sr_1x_native': round(sr1_lag1_nat, 4),
            'lag1_bar_sr_1x_4h': round(sr1_lag1_4h, 4),
            'lag1_retention_4h_pct': round(sr1_lag1_4h / max(sr1_sim_4h, 1e-6) * 100.0, 2),
        }

    # Explicit test of Opt-02 v2.4 (`firm_fund_settle_beta=0.25` at `hr%8==7`) under sim vs true pre-settlement funding!
    w_hb_1h = upsample_4h_weights_causal(weights_map['Hier2L_Bal_8p5'], b16.timestamps, b1h.timestamps)
    w_v24 = apply_1h_mode_a_v2(b1h, w_hb_1h, config=ModeAV2Config())  # default is v2.4 with firm_fund_settle_beta=0.25
    c_v24_sim = extract_returns_and_components(b1h, w_v24, timeframe='1h', funding_lag_bars=1)
    c_v24_live = extract_returns_and_components(b1h, w_v24, timeframe='1h', funding_lag_bars=2)
    c_v23_sim = extract_returns_and_components(b1h, weights_map['Opt02_ModeAv23_Bal'], timeframe='1h', funding_lag_bars=1)
    c_v23_live = extract_returns_and_components(b1h, weights_map['Opt02_ModeAv23_Bal'], timeframe='1h', funding_lag_bars=2)

    v24_race_audit = {
        'v23_sim_vs_live_fund_1h_sr': [round(_sr(c_v23_sim['nr_1x'], BARS_PER_YEAR_1H), 4), round(_sr(c_v23_live['nr_1x'], BARS_PER_YEAR_1H), 4)],
        'v24_sim_vs_live_fund_1h_sr': [round(_sr(c_v24_sim['nr_1x'], BARS_PER_YEAR_1H), 4), round(_sr(c_v24_live['nr_1x'], BARS_PER_YEAR_1H), 4)],
        'v24_over_v23_gain_sim_1h': round(_sr(c_v24_sim['nr_1x'], BARS_PER_YEAR_1H) - _sr(c_v23_sim['nr_1x'], BARS_PER_YEAR_1H), 4),
        'v24_over_v23_gain_live_fund_1h': round(_sr(c_v24_live['nr_1x'], BARS_PER_YEAR_1H) - _sr(c_v23_live['nr_1x'], BARS_PER_YEAR_1H), 4),
        'v24_funding_cum_pct_sim_vs_live': [round(float(np.sum(c_v24_sim['fund_bar']) * 100.0), 3), round(float(np.sum(c_v24_live['fund_bar']) * 100.0), 3)],
        'v23_funding_cum_pct_sim_vs_live': [round(float(np.sum(c_v23_sim['fund_bar']) * 100.0), 3), round(float(np.sum(c_v23_live['fund_bar']) * 100.0), 3)],
    }

    return {'per_strategy_funding_race_and_lag1': rows, 'opt02_v24_hr8_eq7_race_check': v24_race_audit}


# ---------------------------------------------------------------------------
# Main Forensic Prosecution Runner
# ---------------------------------------------------------------------------

def run_full_prosecution() -> dict[str, Any]:
    t0 = time.perf_counter()
    print('[Prosecutor-1] Loading frozen <= 2026-09-01 bundles (ZERO blind_oos_audit access)...', flush=True)
    b16_path = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz'
    b60_path = BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz'
    b1h_path = DEFAULT_1H_BUNDLE_PATH

    b16 = load_crypto_bundle(cache_path=b16_path)
    b60 = load_crypto_bundle(cache_path=b60_path)
    b1h = load_hourly_bundle(cache_path=b1h_path)
    qv16 = load_causal_4h_quote_vol(b16)

    git_head, git_log1 = resolve_git_metadata(REPO_ROOT)

    target_specs: list[tuple[str, str, Path, tuple[str, ...]]] = [
        ('V16_PreReg_40F', '4h', NEXT_CKPT_ROOT / 'v16' / 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz', ('weights_4h',)),
        ('Hier2L_Unscaled', '4h', NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', ('weights_4h',)),
        ('V16_Fam1', '4h', NEXT_CKPT_ROOT / 'v16' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', ('val_gated_weights', 'weights_4h')),
        ('Hier2L_Bal_8p5', '4h', NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', ('weights_4h',)),
        ('ModeB_V2_CausalInvCorrDD', '1h', HOURLY_V2_DIR / 'ModeB_V2_1h_WtEns_24S_CausalInvCorrDD_oos.npz', ('weights_1h',)),
        ('Opt09_PlateauAvg6', '4h', OPT_LAB_DIR / 'agent09_interpretability' / 'V17_PlateauAvg6_StrictC0_Bal8p5_oos.npz', ('weights_4h',)),
        ('Opt09_HeavySideC0', '4h', OPT_LAB_DIR / 'agent09_interpretability' / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz', ('weights_4h',)),
        ('Opt02_ModeAv23_Bal', '1h', OPT_LAB_DIR / 'agent02_mode_a_v2' / 'candidates' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos.npz', ('weights_1h',)),
        ('Opt02_ModeAv23_Grow', '1h', OPT_LAB_DIR / 'agent02_mode_a_v2' / 'candidates' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_mode_a_v2_strict_c0_1h_oos.npz', ('weights_1h',)),
        ('Opt07_R3_RP50_Bal', '4h', OPT_LAB_DIR / 'agent07_ensemble_risk' / 'candidates' / 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0_oos.npz', ('weights_4h',)),
        ('Opt07_R3_RP50_LowTO', '4h', OPT_LAB_DIR / 'agent07_ensemble_risk' / 'candidates' / 'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0_oos.npz', ('weights_4h',)),
        ('Opt07_R4_TripleCrown', '4h', OPT_LAB_DIR / 'agent07_ensemble_risk' / 'candidates' / 'Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0_oos.npz', ('weights_4h',)),
        ('Opt07_R4_GrowthBal', '4h', OPT_LAB_DIR / 'agent07_ensemble_risk' / 'candidates' / 'Opt07_R4_PreReg40F_RP50_CvxGARCH_Growth_Bal_C0_oos.npz', ('weights_4h',)),
        ('Opt08_R7_All40F_4h', '4h', OPT_LAB_DIR / 'agent08_execution_stress' / 'candidates_r7_final' / 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt__Opt08_R7_Uniform4h.npz', ('weights_4h',)),
        ('Opt08_R7_All40F_1h', '1h', OPT_LAB_DIR / 'agent08_execution_stress' / 'candidates_r7_final' / 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt__Inst_v22_AdapTWAP_POV100.npz', ('weights_1h',)),
        ('Opt08_R7_OrthoMeta_4h', '4h', OPT_LAB_DIR / 'agent08_execution_stress' / 'candidates_r7_final' / 'OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Opt08_R7_Uniform4h.npz', ('weights_4h',)),
        ('Opt08_R7_OrthoMeta_1h', '1h', OPT_LAB_DIR / 'agent08_execution_stress' / 'candidates_r7_final' / 'OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Inst_v22_AdapTWAP_POV100.npz', ('weights_1h',)),
    ]

    target_comps: dict[str, dict[str, Any]] = {}
    weights_map: dict[str, np.ndarray] = {}
    tf_map: dict[str, str] = {}
    ckpt_sha256: dict[str, dict[str, str]] = {}
    for name, tf, path, pkeys in target_specs:
        w = _load_npz_weights(path, pkeys)
        weights_map[name] = w
        tf_map[name] = tf
        ckpt_sha256[name] = {'path': str(path.relative_to(REPO_ROOT)), 'sha256': _sha256_file(path)}
        bun = b1h if tf == '1h' else b16
        target_comps[name] = extract_returns_and_components(bun, w, timeframe=tf)

    v17_odd16, _ = compute_v17_new_physics_panels(b16)
    w_opt03_13_u16 = signal_to_c0_weights(b16, np.mean(v17_odd16, axis=-1), rebalance_bars=6, ema_alpha=0.28)
    weights_map['Opt03_V17_R4_13Law_u16'] = w_opt03_13_u16
    tf_map['Opt03_V17_R4_13Law_u16'] = '4h'
    target_comps['Opt03_V17_R4_13Law_u16'] = extract_returns_and_components(b16, w_opt03_13_u16, timeframe='4h')

    n_oos_4h = len(target_comps['Hier2L_Bal_8p5']['r1_4h'])
    boot_idx_4h = make_circular_block_indices(n_oos_4h, block_bars=42, n_reps=2000, seed=20261212)

    print('[Prosecutor-1] Part 1: Cumulative trial ledger, empirical correlation & severe haircuts + 7d CBB 95% CIs...', flush=True)
    trial_ledger = audit_true_cumulative_trials()
    pool_corr = compute_empirical_pool_correlation(b16, b1h)
    rho_bar = pool_corr['rho_bar_all']
    disp1_emp = pool_corr['disp1_bar_all']
    disp2_emp = pool_corr['disp2_bar_all']

    haircuts_1x, haircuts_2x = {}, {}
    for name, c in target_comps.items():
        haircuts_1x[name] = compute_adversarial_haircuts(c['r1_4h'], rho_bar=rho_bar, disp_emp_4h=disp1_emp, boot_idx=boot_idx_4h)
        haircuts_2x[name] = compute_adversarial_haircuts(c['r2_4h'], rho_bar=rho_bar, disp_emp_4h=disp2_emp, boot_idx=boot_idx_4h)

    print('[Prosecutor-1] Part 2: Hill-climbing trajectory & Early/Late + 6-Subperiod audit...', flush=True)
    part2 = audit_hill_climbing_and_subperiods(target_comps)

    print('[Prosecutor-1] Part 3: Shock-date & single-event removal forensics...', flush=True)
    part3 = audit_shock_date_sensitivity(target_comps)

    print('[Prosecutor-1] Part 4: Independent untouched u44 (u60 \\ u16) cold overlay replay...', flush=True)
    part4 = audit_disjoint_u44_replay(b16, b60, qv16)

    print('[Prosecutor-1] Part 5A: Synthetic placebo / null-distribution torture test (60 null runs)...', flush=True)
    part5_placebo = audit_synthetic_placebos(b16, weights_map['Hier2L_Unscaled'], qv16, n_reps=20, seed=20261212)

    print('[Prosecutor-1] Part 5B: Deep forensic audit of Mode B v2 (+1.54)...', flush=True)
    part5_modebv2 = audit_mode_b_v2_deep(b1h, target_comps, rho_bar=rho_bar, disp_emp_4h=disp1_emp, boot_idx=boot_idx_4h)

    print('[Prosecutor-1] Part 6: Controlled 2x2 decomposition (Risk vs Exec + Interaction + 1h VR inflation)...', flush=True)
    part6_2x2 = audit_2x2_controlled_decomposition(b16, b1h, qv16, weights_map)

    print('[Prosecutor-1] Part 7: Signal-Available vs Execution-Time & 0ms Funding-Race audit...', flush=True)
    part7_timing = audit_timing_and_funding_race(b16, b1h, weights_map, tf_map)

    provenance = {
        'git_head': git_head,
        'git_last_commit': git_log1,
        'audit_timestamp_utc': pd.Timestamp.utcnow().isoformat(),
        'bundles': {
            'u16_4h': {'path': str(b16_path.relative_to(REPO_ROOT)), 'file_sha256': _sha256_file(b16_path), 'data_sha256': b16.data_sha256, 'window': f'{b16.timestamps[0]}..{b16.timestamps[-1]}', 'oos_bars': n_oos_4h, 'reuse_classification': 'EXPLORATORY / 探索性 (heavily reused across V1-V16 + 60-agent W1-W4 + 10 opt_lab agents)'},
            'u60_4h': {'path': str(b60_path.relative_to(REPO_ROOT)), 'file_sha256': _sha256_file(b60_path), 'data_sha256': b60.data_sha256, 'window': f'{b60.timestamps[0]}..{b60.timestamps[-1]}', 'reuse_classification': 'EXPLORATORY / 探索性 (training pool for V10-V16 + Opt-03 feature checks; u44 disjoint subset NEVER tuned for Opt-07/Opt-08 overlays -> Semi-OOS Cold Test for overlays)'},
            'u16_1h': {'path': str(b1h_path.relative_to(REPO_ROOT)), 'file_sha256': _sha256_file(b1h_path), 'data_sha256': b1h.data_sha256, 'window': f'{b1h.timestamps[0]}..{b1h.timestamps[-1]}', 'reuse_classification': 'EXPLORATORY / 探索性 (reused across Mode A v1/v2.0-v2.4, Mode B v1/v2, Opt-08 R2-R7, Opt-09 R14)'},
        },
        'audited_checkpoints_sha256': ckpt_sha256,
    }

    dataset_provenance_ledger = {
        'u16_4h_le_2026_09': {
            'bundle': str(b16_path.relative_to(REPO_ROOT)),
            'window_oos': [OOS_START, OOS_END],
            'oos_bars_4h': int(n_oos_4h),
            'first_look': '2026-11 / RSI Gen0 & V1..V16 + Opt-01..Opt-10',
            'cumulative_reuse': {
                'opt10_reported': int(trial_ledger['summary_counts']['opt10_claimed_n_nominal']),
                'tier_a_distinct_u16_oos': int(trial_ledger['summary_counts']['TIER_A_distinct_u16_oos_hypotheses']),
                'tier_b_all_u16_oos_evals': int(trial_ledger['summary_counts']['TIER_B_total_u16_oos_evaluations']),
                'tier_c_grand_cumulative': int(trial_ledger['summary_counts']['TIER_C_grand_cumulative_all_scopes']),
            },
            'epistemic_tier': 'EXPLORATORY_REUSED_SAMPLE',
            'can_serve_as_independent_future_confirmation': False,
        },
        'u16_1h_le_2026_09': {
            'bundle': str(b1h_path.relative_to(REPO_ROOT)),
            'window_oos': [OOS_START, OOS_END],
            'oos_bars_1h': int(n_oos_4h * 4),
            'first_look': '2026-12-12 / Mode A v1 & Mode B v1..v2 + Opt-01/02/08/09',
            'cumulative_reuse': '~450+ 1h OOS model x config evaluations on the exact same u16 price path',
            'epistemic_tier': 'EXPLORATORY_REUSED_SAMPLE',
            'can_serve_as_independent_future_confirmation': False,
        },
        'u60_4h_and_disjoint_u44_le_2026_09': {
            'bundle': str(b60_path.relative_to(REPO_ROOT)),
            'window_oos': [OOS_START, OOS_END],
            'oos_bars_4h': int(n_oos_4h),
            'first_look': '2026-12 / V10..V16 transfer training & Opt-03 feature checks (u44 overlays: 0 prior tunes)',
            'epistemic_tier_u60': 'EXPLORATORY_REUSED_SAMPLE',
            'epistemic_tier_u44_overlays': 'SEMI_OOS_DISJOINT_COINS_SAME_TIME_REGIME',
            'can_serve_as_independent_future_confirmation': False,
        },
    }

    epistemic_governance = {
        'policy': 'Evidence- and uncertainty-first; reused <=2026-09 windows are EXPLORATORY ONLY and cannot yield deterministic live return promises.',
        'adaptive_reuse_invalidates_static_dsr_for': [
            'Opt02_ModeAv23_Bal', 'Opt02_ModeAv23_Grow',
            'Opt07_R3_RP50_Bal', 'Opt07_R3_RP50_LowTO',
            'Opt07_R4_TripleCrown', 'Opt07_R4_GrowthBal',
            'Opt08_R7_All40F_4h', 'Opt08_R7_All40F_1h',
            'Opt08_R7_OrthoMeta_4h', 'Opt08_R7_OrthoMeta_1h',
        ],
        'zero_blind_lockbox_access_guaranteed': True,
    }

    report = {
        'prosecutor': 'Overfit-Prosecutor-1: Adaptive Overfitting, Placebo & Statistical Haircut Auditor',
        'audit_revision': 'v2_calibrated_cleanroom',
        'data_scope': 'Strictly frozen <= 2026-09-01 bundles (u16 4h, u60 4h, u16 1h) ONLY; ZERO blind_oos_audit access',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'frozen_version_snapshot': provenance,
        'dataset_provenance_ledger': dataset_provenance_ledger,
        'epistemic_governance': epistemic_governance,
        'part1_trial_ledger': trial_ledger,
        'part1_empirical_pool_corr': pool_corr,
        'part1_haircuts_1x': haircuts_1x,
        'part1_haircuts_2x': haircuts_2x,
        'part2_hill_climbing_and_subperiods': part2,
        'part3_shock_date_forensics': part3,
        'part4_disjoint_u44_cold_replay': part4,
        'part5a_synthetic_placebos': part5_placebo,
        'part5b_mode_b_v2_forensics': part5_modebv2,
        'part6_2x2_controlled_decomposition': part6_2x2,
        'part7_timing_and_funding_race': part7_timing,
    }

    out_json = AUDIT_DIR / 'PROSECUTOR_1_STAT_PLACEBO_REPORT.json'
    out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
    out_sha = _sha256_file(out_json)
    out_json.with_suffix('.json.sha256').write_text(f'{out_sha}  {out_json.name}\n', encoding='utf-8')
    print(f'[Prosecutor-1] DONE in {report["elapsed_sec"]:.1f}s | JSON SHA256={out_sha[:16]}...', flush=True)
    return report


if __name__ == '__main__':
    run_full_prosecution()

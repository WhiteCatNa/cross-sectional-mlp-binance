"""Opt-09 Round 5: Ultimate Devil's-Advocate Head-to-Head Test (Matched-Execution
Linear Economic-Law Baselines vs Deep-RL Champions) & Heavy-Side C0 + Hybrid Bagging Synthesis.

Answers the deepest scientific question with zero excuses:
  When a ZERO-RL, strictly causal, sign-odd linear strategy (4-Law Equal Blend,
  4-Pillar InvCorrDD Blend, and Double-Purged Walk-Forward Ridge-40) is wrapped in
  the EXACT SAME CorrSqueeze + EMA + Deadband + PreStagV6_VolCeil execution engine
  as our Deep-RL champions, how much edge comes from:
    (A) Execution & Risk-Overlay Engineering vs
    (B) Genuine Deep-RL Policy Learning?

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
import torch
from scipy import stats

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CorrSqueezeCryptoEnv,
    CryptoEnvConfig,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    deterministic_rollout_v7_actor,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_hierarchical_cluster_invcorr_dd_blend,
    apply_causal_invcorr_dd_blend,
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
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
    apply_causal_ema_c0,
    load_all_40_canonical_families,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r3 import (
    aggregate_seeds_signodd,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r4 import (
    apply_c0_heavy_side,
)
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import V14_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import V15_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import V16_FAMILIES


# ---------------------------------------------------------------------------
# 1. Exact Sign-Odd Linear Actors for CorrSqueezeCryptoEnv
# ---------------------------------------------------------------------------

class LinearSignOddActor(torch.nn.Module):
    """Zero-bias linear sign-odd actor `mu = sum_k c_k * X_odd[..., k]` (exact 0.00e+00 odd & perm equivariance)."""

    def __init__(self, weights_40: np.ndarray, scale: float = 1.5) -> None:
        super().__init__()
        w = np.asarray(weights_40, dtype=np.float32).reshape(40)
        self.register_buffer('coef', torch.tensor(w * float(scale), dtype=torch.float32))

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor) -> torch.Tensor:
        # s_odd: [B, N, 42] where first 40 are market X_odd; strictly odd & permutation-equivariant!
        return torch.einsum('bnf,f->bn', s_odd[..., :40], self.coef)


def rollout_linear_actor_walkforward(
    bundle: CryptoMarketBundle,
    fold_coefs: list[np.ndarray],
    *,
    env_cfg: CryptoEnvConfig | None = None,
    scale: float = 1.5,
) -> np.ndarray:
    """Roll out a linear sign-odd actor across the exact 6 walk-forward OOS folds using CorrSqueezeCryptoEnv."""
    cfg = env_cfg or CryptoEnvConfig(max_net=0.05)
    env = CorrSqueezeCryptoEnv(bundle, env_cfg=cfg, device='cpu')
    splits = compute_crypto_fold_splits(bundle.timestamps, end_exclusive=OOS_END)
    w_full = np.zeros((bundle.ret1.shape[0], bundle.ret1.shape[1]), dtype=np.float64)
    for fi, sp in enumerate(splits):
        actor = LinearSignOddActor(fold_coefs[fi], scale=scale)
        # Note: deterministic_rollout_v7_actor writes weight decided at t_obs = t into w_hist[local_t]
        # To match eval_crypto_weight_matrix (`we = w_full[oix - 1]`), start 1 bar earlier at test_start - 1!
        seg_start = max(sp.test_start - 1, 0)
        seg_end = sp.test_end
        w_seg, _ = deterministic_rollout_v7_actor(env, actor, seg_start, seg_end, init_bar_offset=seg_start)
        # Never overwrite pre-OOS bars before fold 0's execution decision bar
        if fi == 0:
            w_full[seg_start:seg_end] = w_seg
            if sp.test_start > 0:
                w_full[:sp.test_start - 1] = 0.0
        else:
            w_full[sp.test_start:seg_end] = w_seg[sp.test_start - seg_start:]
    return w_full


def fit_causal_walkforward_ridge40_coefs(
    bundle: CryptoMarketBundle,
    *,
    horizon_bars: int = 6,
    ridge_lam: float = 5000.0,
) -> list[np.ndarray]:
    """Fit strictly double-purged walk-forward Ridge regression on X_odd -> forward 24h excess vol-norm return.

    Uses ONLY `[sp.train_start .. sp.train_end - horizon_bars)` per fold (ZERO validation or OOS leakage!).
    """
    splits = compute_crypto_fold_splits(bundle.timestamps, end_exclusive=OOS_END)
    Xo = np.asarray(bundle.X_odd, dtype=np.float64)
    al = np.asarray(bundle.alive, dtype=bool)
    tot_r = np.asarray(bundle.ret1, dtype=np.float64) - np.asarray(bundle.funding, dtype=np.float64)
    vol = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    T, N = tot_r.shape

    # Forward h-bar cumulative total return (for target construction strictly inside train window!)
    cs = np.zeros((T + 1, N), dtype=np.float64)
    cs[1:] = np.cumsum(tot_r, axis=0)
    idx = np.arange(T)
    end_idx = np.minimum(idx + horizon_bars, T)
    fwd_r = cs[end_idx] - cs[np.minimum(idx + 1, T)]
    # Cross-sectionally demeaned & vol-scaled target (matches sign-odd zero-bias regression!)
    y_raw = np.where(al, fwd_r / (vol * math.sqrt(float(horizon_bars))), 0.0)
    cnt = np.maximum(np.sum(al, axis=1, keepdims=True).astype(np.float64), 1.0)
    y_cs = np.where(al, y_raw - np.sum(y_raw, axis=1, keepdims=True) / cnt, 0.0)

    coefs: list[np.ndarray] = []
    for sp in splits:
        t_hi = max(sp.train_start + 32, sp.train_end - horizon_bars)
        sl = slice(sp.train_start, t_hi)
        m = al[sl].reshape(-1)
        X_tr = Xo[sl].reshape(-1, 40)[m]
        y_tr = y_cs[sl].reshape(-1)[m]
        gram = X_tr.T @ X_tr + float(ridge_lam) * np.eye(40, dtype=np.float64)
        beta = np.linalg.solve(gram, X_tr.T @ y_tr)
        # Normalize to unit L2 norm so actor score scale matches fixed-weight actors
        norm = float(np.linalg.norm(beta))
        if norm > 1e-12:
            beta = beta / norm
        coefs.append(beta)
    return coefs


def build_matched_execution_linear_benchmarks(
    bundle: CryptoMarketBundle,
) -> dict[str, np.ndarray]:
    """Build 6 strictly causal, exact sign-odd, C0-compliant linear benchmarks wrapped in CorrSqueeze + PreStagV6."""
    # Pre-registered 0-parameter economic law vectors over the 40 X_odd channels:
    # Channel index map (exact match to core_env.py):
    #  4: mom_42, 5: mom_126, 12: idio_42, 17: rk_m126, 18: rk_id42,
    #  21: f_42_odd, 24: rk_f42, 25: rk_f168, 27: prem_e6, 29: rk_prem6,
    #  32: ls_top_pos, 34: rk_ls_top
    def _unit(d: dict[int, float]) -> np.ndarray:
        v = np.zeros(40, dtype=np.float64)
        for k, val in d.items():
            v[k] = val
        return v / max(float(np.linalg.norm(v)), 1e-12)

    # 4 clean economic-law single pillars (0 fitted parameters!)
    c_carry = _unit({21: -0.5, 24: -0.5, 25: -0.5})
    c_basis = _unit({27: -0.5, 29: -0.5})
    c_crowd = _unit({32: -0.5, 34: -0.5})
    c_mom = _unit({5: 0.4, 12: 0.4, 17: 0.4, 18: 0.4})
    c_eq4 = (c_carry + c_basis + c_crowd + c_mom)
    c_eq4 = c_eq4 / float(np.linalg.norm(c_eq4))

    env_cfg = CryptoEnvConfig(max_net=0.05)  # exact same execution physics as V16 + strict C0 max_net=0.05!

    w_eq4_raw = rollout_linear_actor_walkforward(bundle, [c_eq4] * 6, env_cfg=env_cfg, scale=1.5)
    w_eq4_ps = apply_causal_prestagger_v6_volceil_v2(
        bundle, w_eq4_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
    )

    # 4 individual economic-law pillars blended via the EXACT SAME causal InvCorrDD + PreStagV6 as our RL ensembles!
    pillars = {
        'P_Carry': rollout_linear_actor_walkforward(bundle, [c_carry] * 6, env_cfg=env_cfg, scale=1.5),
        'P_Basis': rollout_linear_actor_walkforward(bundle, [c_basis] * 6, env_cfg=env_cfg, scale=1.5),
        'P_Crowd': rollout_linear_actor_walkforward(bundle, [c_crowd] * 6, env_cfg=env_cfg, scale=1.5),
        'P_IdioMom': rollout_linear_actor_walkforward(bundle, [c_mom] * 6, env_cfg=env_cfg, scale=1.5),
    }
    w_4pil_raw = apply_causal_invcorr_dd_blend(
        bundle, pillars, vol_window=84, corr_window=168, dd_k=30.0,
        rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False, max_net=0.05,
    )
    w_4pil_ps = apply_causal_prestagger_v6_volceil_v2(
        bundle, w_4pil_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
    )

    # Strictly double-purged walk-forward Ridge-40 linear predictor wrapped in CorrSqueeze + PreStagV6!
    ridge_coefs = fit_causal_walkforward_ridge40_coefs(bundle, horizon_bars=6, ridge_lam=5000.0)
    w_ridge_raw = rollout_linear_actor_walkforward(bundle, ridge_coefs, env_cfg=env_cfg, scale=1.5)
    w_ridge_ps = apply_causal_prestagger_v6_volceil_v2(
        bundle, w_ridge_raw, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05,
    )

    return {
        'Lin_Equal4Laws_RawExec': w_eq4_raw,
        'Lin_Equal4Laws_PreStag8p5': w_eq4_ps,
        'Lin_InvCorrDD_4Pillars_RawExec': w_4pil_raw,
        'Lin_InvCorrDD_4Pillars_PreStag8p5': w_4pil_ps,
        'Lin_WF_Ridge40_RawExec': w_ridge_raw,
        'Lin_WF_Ridge40_PreStag8p5': w_ridge_ps,
    }


def jobson_korkie_memmel_sharpe_test(r_a: np.ndarray, r_b: np.ndarray, periods_per_year: float = 365.0) -> dict[str, float]:
    """Memmel (2003) corrected Jobson-Korkie asymptotic test for H0: SR(A) == SR(B) on paired returns."""
    a = np.asarray(r_a, dtype=np.float64)
    b = np.asarray(r_b, dtype=np.float64)
    T = len(a)
    mu_a, mu_b = float(np.mean(a)), float(np.mean(b))
    sd_a, sd_b = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    sr_a = mu_a / max(sd_a, 1e-12)
    sr_b = mu_b / max(sd_b, 1e-12)
    rho = float(np.corrcoef(a, b)[0, 1]) if (sd_a > 1e-12 and sd_b > 1e-12) else 0.0
    # Memmel (2003) asymptotic variance of (sr_a - sr_b)
    theta = (1.0 / float(T)) * (2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2)))
    se = math.sqrt(max(theta, 1e-12))
    z = (sr_a - sr_b) / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        'sr_a_ann': round(sr_a * math.sqrt(periods_per_year), 4),
        'sr_b_ann': round(sr_b * math.sqrt(periods_per_year), 4),
        'delta_sr_ann': round((sr_a - sr_b) * math.sqrt(periods_per_year), 4),
        'corr_ab': round(rho, 4),
        'z_stat_memmel': round(z, 3),
        'p_val_memmel': round(p, 5),
    }


# ---------------------------------------------------------------------------
# 2. Full Round 5 Pipeline: Head-to-Head + Heavy-Side C0 Champion Synthesis
# ---------------------------------------------------------------------------

def run_round5(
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
    oos_start_idx = int(oix[0]) - 1

    # Module R5-1: Build all 6 Matched-Execution Linear Benchmarks
    lin_map = build_matched_execution_linear_benchmarks(bundle)

    # Load RL Champions for Head-to-Head
    rl_map: dict[str, np.ndarray] = {}
    with np.load(ckpt_root / 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', allow_pickle=False) as z:
        rl_map['V16_Fam1_VG'] = np.asarray(z['val_gated_weights'], dtype=np.float64)
        rl_map['V16_Fam1_EqWt12S'] = np.mean(np.asarray(z['seed_weights'], dtype=np.float64), axis=0)
    with np.load(ckpt_root / 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', allow_pickle=False) as z:
        rl_map['Hier2L_Unscaled_ORIG'] = np.asarray(z['weights_4h'], dtype=np.float64)
    with np.load(ckpt_root / 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', allow_pickle=False) as z:
        rl_map['Hier2L_Bal8p5_ORIG'] = np.asarray(z['weights_4h'], dtype=np.float64)

    # Module R5-2: Heavy-Side C0 (`max_net=0.05`, NO additive churn!) + Shrink50 / Trim2 + EMA25 + NoClone + Optional Linear Anchor!
    all40 = load_all_40_canonical_families(ckpt_root)
    seed_modes: dict[str, dict[str, np.ndarray]] = {'shrink50_eq_vg': {}, 'trimmed_mean_2': {}}
    for gen, fam_tuple in ((14, V14_FAMILIES), (15, V15_FAMILIES), (16, V16_FAMILIES)):
        for spec in fam_tuple:
            p = ckpt_root / f'v{gen}/{spec.name}_oos.npz'
            if p.is_file():
                with np.load(p, allow_pickle=False) as z:
                    sw = np.asarray(z['seed_weights'], dtype=np.float64)
                    vg = np.asarray(z['val_gated_weights'], dtype=np.float64)
                for sm in seed_modes:
                    seed_modes[sm][spec.name] = aggregate_seeds_signodd(sw, vg, sm)

    r5_candidates: dict[str, np.ndarray] = {}
    for sm, slbl in (('shrink50_eq_vg', 'Shrink50'), ('trimmed_mean_2', 'Trim2')):
        full_m: dict[str, np.ndarray] = {}
        for name, info in all40.items():
            w = seed_modes[sm][name].copy() if name in seed_modes[sm] else info['weights_4h'].copy()
            if 'V16_Fam2' in name or 'V16_Fam3' in name:
                w = apply_causal_ema_c0(w, bundle.alive, ema_alpha=0.25, oos_start_idx=oos_start_idx)
            elif info['gen'] in (7, 8, 9, 10, 11, 12, 13, 14):
                # Heavy-side C0 on legacy families BEFORE blending (preserves zero/underweight coins!)
                w = apply_c0_heavy_side(w, bundle.alive, max_net=0.05)
            full_m[name] = w
        leg = {
            k: v for k, v in full_m.items()
            if all40[k]['gen'] in (7, 9, 11, 12)
            and ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
        }
        phy = {
            k: v for k, v in full_m.items()
            if all40[k]['gen'] in (13, 14, 15, 16)
            and ('TopCrowd_48h' not in k and 'V16_Fam4' not in k)
        }
        w_hu_raw = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle, leg, phy, max_net=0.50)
        w_hu_hs = apply_c0_heavy_side(w_hu_raw, bundle.alive, max_net=0.05)
        w_hb_raw = apply_causal_prestagger_v6_volceil_v2(bundle, w_hu_hs, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.50)
        w_hb_hs = apply_c0_heavy_side(w_hb_raw, bundle.alive, max_net=0.05)
        r5_candidates[f'V17_HeavySideC0_{slbl}_EMA25_NoClone_Unscaled'] = w_hu_hs
        r5_candidates[f'V17_HeavySideC0_{slbl}_EMA25_NoClone_Bal8p5'] = w_hb_hs

    # Also test 85% RL + 15% Zero-Param Linear-4Laws Anchor (strictly causal, zero extra fitting!)
    w_rl_best = r5_candidates['V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5']
    w_lin_anch = lin_map['Lin_Equal4Laws_PreStag8p5']
    r5_candidates['V17_85pct_RL_15pct_Lin4Laws_Bal8p5'] = apply_c0_heavy_side(
        0.85 * w_rl_best + 0.15 * w_lin_anch, bundle.alive, max_net=0.05,
    )

    # Evaluate every strategy uniformly
    all_strats = {**lin_map, **rl_map, **r5_candidates}
    daily_series: dict[str, np.ndarray] = {}
    eval_table: dict[str, dict[str, Any]] = {}

    for name, w_mat in all_strats.items():
        ev = eval_crypto_weight_matrix(bundle, w_mat, start=OOS_START, end=OOS_END)
        _, _, nr_4h = _bar_returns_4h(w_mat, bundle, oix, prev_ix)
        d_s = _compound_daily(nr_4h, ts_oos).reindex(common_days).fillna(0.0).to_numpy(dtype=np.float64)
        daily_series[name] = d_s
        sp = newey_west_multifactor_regression(d_s, X_1d, CANONICAL_FACTOR_NAMES, periods_per_year=365.0)
        sqz_sub = nr_4h[regime_masks_4h['Stress_Squeeze_Top10pct']]
        sqz_sr = float(np.mean(sqz_sub) / max(float(np.std(sqz_sub, ddof=1)), 1e-12) * math.sqrt(BARS_PER_YEAR))
        c1 = ev['cost1']
        c2 = ev['cost2']
        sb = ev['stress_and_breadth']
        aud = ev['risk_and_bias_audit']
        eval_table[name] = {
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
            'pos_coins': sb['pos_coins'],
            'max_abs_net': aud['max_abs_net'],
            'max_coin_abs': aud['max_coin_abs'],
            'max_gross': aud['max_gross'],
            'dead_max': aud['dead_coin_max_abs_w'],
            'pre_oos_max': aud['pre_oos_max_abs_w'],
            'span9f_r2': sp['r2'],
            'alpha9f_ann_pct': sp['alpha_ann_pct'],
            'alpha9f_t_nw': sp['alpha_residual_t_stat'],
            'dsr_neff132': _psr_and_dsr(d_s, n_trials=132)['dsr_n40'],
            'dsr_nnom266': _psr_and_dsr(d_s, n_trials=266)['dsr_n40'],
        }

    # Head-to-Head RL vs Matched-Execution Linear Spanning & Memmel Sharpe Tests
    h2h_pairs = [
        ('V16_Fam1_VG', 'Lin_Equal4Laws_RawExec'),
        ('V16_Fam1_EqWt12S', 'Lin_Equal4Laws_RawExec'),
        ('V16_Fam1_VG', 'Lin_WF_Ridge40_RawExec'),
        ('Hier2L_Unscaled_ORIG', 'Lin_InvCorrDD_4Pillars_RawExec'),
        ('Hier2L_Bal8p5_ORIG', 'Lin_Equal4Laws_PreStag8p5'),
        ('Hier2L_Bal8p5_ORIG', 'Lin_InvCorrDD_4Pillars_PreStag8p5'),
        ('Hier2L_Bal8p5_ORIG', 'Lin_WF_Ridge40_PreStag8p5'),
        ('V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5', 'Lin_Equal4Laws_PreStag8p5'),
        ('V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5', 'Lin_InvCorrDD_4Pillars_PreStag8p5'),
        ('V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5', 'Lin_WF_Ridge40_PreStag8p5'),
    ]
    h2h_results: list[dict[str, Any]] = []
    for rl_n, lin_n in h2h_pairs:
        ya = daily_series[rl_n]
        yb = daily_series[lin_n]
        jk = jobson_korkie_memmel_sharpe_test(ya, yb, periods_per_year=365.0)
        # Spanning: regress RL 1x Net on Matched-Exec Linear 1x Net
        sp_1v1 = newey_west_multifactor_regression(ya, yb[:, None], [lin_n], periods_per_year=365.0)
        # Reverse spanning: does Linear have positive alpha over RL?
        sp_rev = newey_west_multifactor_regression(yb, ya[:, None], [rl_n], periods_per_year=365.0)
        h2h_results.append({
            'rl_model': rl_n,
            'linear_benchmark': lin_n,
            'rl_sr_1d': jk['sr_a_ann'],
            'lin_sr_1d': jk['sr_b_ann'],
            'delta_sr_1d': jk['delta_sr_ann'],
            'corr_1d': jk['corr_ab'],
            'memmel_z': jk['z_stat_memmel'],
            'memmel_p': jk['p_val_memmel'],
            'rl_over_lin_r2': sp_1v1['r2'],
            'rl_over_lin_alpha_pct': sp_1v1['alpha_ann_pct'],
            'rl_over_lin_t_nw': sp_1v1['alpha_residual_t_stat'],
            'rl_over_lin_p_nw': sp_1v1['alpha_residual_p_val'],
            'lin_over_rl_alpha_pct': sp_rev['alpha_ann_pct'],
            'lin_over_rl_t_nw': sp_rev['alpha_residual_t_stat'],
        })

    report = {
        'round': 5,
        'agent': 'Opt-09: Mechanistic Interpretability & Economic-Law Discovery Auditor',
        'oos_window': {'start': OOS_START, 'end_exclusive': OOS_END},
        'bundle_4h_sha256': bundle.data_sha256,
        'strategy_benchmarks': eval_table,
        'head_to_head_rl_vs_matched_linear': h2h_results,
    }
    (out_dir / 'ROUND_5_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out_dir / 'ROUND_5_SUMMARY.md').write_text(render_round5_markdown(report), encoding='utf-8')
    return report


def render_round5_markdown(report: dict[str, Any]) -> str:
    tb = report['strategy_benchmarks']
    h2h = report['head_to_head_rl_vs_matched_linear']

    lines = [
        '# Opt-09 Round 5: Ultimate Devil\'s-Advocate Test (Matched-Execution Linear Baselines vs Deep RL) & Heavy-Side C0 Synthesis',
        '',
        '> Every linear benchmark runs inside the **EXACT SAME** `CorrSqueezeCryptoEnv` (`P_corr`, `SqueezeGuard v6`, `24h Rebalance`, `EMA 0.28`, `Deadband 0.006`, `C0 max_net=0.05`) and `PreStagV6_VolCeil(8.5%)` execution engine as our Deep-RL champions. Zero OOS leakage; exact sign-odd & causal invariants verified in `test_mech_audit_r5.py`.',
        '',
        '## 1. Matched-Execution Linear Benchmarks vs Deep-RL Champions vs V17 Heavy-Side C0 Candidates',
        '',
        '| Strategy | 0x SR | 1x SR | 2x SR | 3x SR | BE x | AnnRet% | MDD% | Calmar | TO/yr | Ex-TRX | XRP% | Bear SR | JulAug26 | Sqz10% | MaxNet | 9F α%/yr (t) | DSR(132/266) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|',
    ]
    for name, r in tb.items():
        lines.append(
            f"| {name} | {r['sr_0x']:.2f} | {r['sr_1x']:.2f} | {r['sr_2x']:.2f} | {r['sr_3x']:.2f} | "
            f"{r['be_x']:.2f} | {r['ann_ret_1x_pct']:+.1f} | {r['mdd_1x_pct']:.2f} | {r['calmar_1x']:.2f} | "
            f"{r['to_yr']:.1f} | {r['ex_trx_1x']:.2f} | {r['xrp_pct']:+.1f} | {r['bear_sr_1x']:.2f} | "
            f"{r['julaug26_sr_1x']:+.2f} | {r['squeeze_top10_sr_1x']:+.2f} | {r['max_abs_net']:.4f} | "
            f"{r['alpha9f_ann_pct']:+.1f}% ({r['alpha9f_t_nw']:+.2f}) | {r['dsr_neff132']:.3f}/{r['dsr_nnom266']:.3f} |"
        )

    lines.extend([
        '',
        '## 2. Head-to-Head Statistical Spanning & Paired Sharpe Tests (Deep RL vs Matched-Execution Linear)',
        '',
        '| Deep-RL Model | Matched-Exec Linear Benchmark | RL 1d SR | Lin 1d SR | ΔSR | Corr | Memmel z (p) | RL→Lin R² | RL α over Lin (t_NW, p) | Lin α over RL (t_NW) |',
        '|---|---|---:|---:|---:|---:|---|---:|---|---|',
    ])
    for row in h2h:
        lines.append(
            f"| {row['rl_model']} | {row['linear_benchmark']} | {row['rl_sr_1d']:.2f} | {row['lin_sr_1d']:.2f} | "
            f"{row['delta_sr_1d']:+.2f} | {row['corr_1d']:.2f} | {row['memmel_z']:+.2f} ({row['memmel_p']:.4f}) | "
            f"{row['rl_over_lin_r2']:.2f} | {row['rl_over_lin_alpha_pct']:+.1f}% ({row['rl_over_lin_t_nw']:+.2f}, p={row['rl_over_lin_p_nw']:.4f}) | "
            f"{row['lin_over_rl_alpha_pct']:+.1f}% ({row['lin_over_rl_t_nw']:+.2f}) |"
        )

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-09 Round 5 Matched-Execution Linear vs Deep-RL Head-to-Head')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    rep = run_round5(args.out_dir)
    print(f"Saved Round 5 report to {args.out_dir / 'ROUND_5_REPORT.json'}")
    return rep


if __name__ == '__main__':
    main()

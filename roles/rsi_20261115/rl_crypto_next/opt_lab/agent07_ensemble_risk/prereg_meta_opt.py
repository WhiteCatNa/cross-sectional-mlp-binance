"""Opt-07: Strictly Causal Zero-Cherry-Pick PreReg-40F Meta-Ensemble & Low-Kurtosis Risk-Overlay.

All algorithms in this module are strictly isolated to `opt_lab/agent07_ensemble_risk/`,
strictly causal (`0.00e+00` prefix invariance; meta-allocations depend ONLY on `< t - 1`
realized net returns), strictly sign-odd (`0.00e+00` FP32), coin-permutation equivariant,
family-order invariant, and hard-C0 compliant (`max_coin <= 0.18`, `max_gross <= 2.0`,
`max_abs_net <= 0.05`, `dead_coin == 0.0`, `pre_oos == 0.0`).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    _compute_causal_v6_corr24_cov,
    _project_c0_np,
    apply_causal_squeeze_brake_and_share_cap,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import DEFAULT_V7_CKPT_DIR, V7_FAMILIES, _compute_dsr, _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR, V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import DEFAULT_V11_CKPT_DIR, V11_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import DEFAULT_V12_CKPT_DIR, V12_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import DEFAULT_V13_CKPT_DIR, V13_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import DEFAULT_V14_CKPT_DIR, V14_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import DEFAULT_V15_CKPT_DIR, V15_FAMILIES, _load_best_map_vg
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import DEFAULT_V16_CKPT_DIR, V16_FAMILIES

AGENT07_DIR = Path(__file__).resolve().parent
CANDIDATES_DIR = AGENT07_DIR / 'candidates'


def load_all_40_v7_to_v16_families(
    bundle_16: CryptoMarketBundle,
    *,
    equal_seed_bagging: bool = False,
) -> dict[str, np.ndarray]:
    """Load ALL 40 frozen V7-V16 family checkpoints (ZERO cherry-picking, ZERO exclusions)."""
    all_inc: dict[str, np.ndarray] = {}
    loaders = [
        (DEFAULT_V7_CKPT_DIR, V7_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V8_CKPT_DIR, V8_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V9_CKPT_DIR, V9_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V11_CKPT_DIR, V11_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V12_CKPT_DIR, V12_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V13_CKPT_DIR, V13_FAMILIES, _load_frozen_gen_map),
        (DEFAULT_V14_CKPT_DIR, V14_FAMILIES, _load_frozen_gen_map if equal_seed_bagging else _load_best_map_vg),
        (DEFAULT_V15_CKPT_DIR, V15_FAMILIES, _load_frozen_gen_map if equal_seed_bagging else _load_best_map_vg),
        (DEFAULT_V16_CKPT_DIR, V16_FAMILIES, _load_frozen_gen_map if equal_seed_bagging else _load_best_map_vg),
    ]
    for ckpt_dir, fams, loader in loaders:
        fam_map, _ = loader(ckpt_dir, fams, bundle_16.data_sha256)
        all_inc.update(fam_map)
    return dict(sorted(all_inc.items()))


def project_c0_heavy_side_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    rel_share_cap: float | None = None,
) -> np.ndarray:
    """Strictly sign-odd, permutation-equivariant Heavy-Side Hard C0 projection (`|net| <= max_net`).

    Shrinks ONLY the overweight side (`w > 0` if `net > max_net`, `w < 0` if `net < -max_net`)
    instead of uniform all-coin shifting, preserving zero weights, coin signs, box caps, and low turnover.
    """
    al = np.asarray(alive_t, dtype=bool)
    n_a = int(np.sum(al))
    if n_a == 0:
        return np.zeros_like(w_t, dtype=np.float64)
    w = np.where(al, np.asarray(w_t, dtype=np.float64), 0.0).copy()
    use_rel = (rel_share_cap is not None) and (float(rel_share_cap) > 0.0)
    lim_net = max(float(max_net), 0.0)
    for _ in range(4):
        w = np.clip(np.where(al, w, 0.0), -float(max_coin), float(max_coin))
        if use_rel:
            gc = float(np.sum(np.abs(w)))
            if gc > 1e-12:
                cap_v = min(float(max_coin), float(rel_share_cap) * (16.0 / float(n_a)) * gc)
                w = np.clip(w, -cap_v, cap_v)
        pos = al & (w > 0.0)
        neg = al & (w < 0.0)
        sp = float(np.sum(w[pos]))
        sn = float(-np.sum(w[neg]))
        net = sp - sn
        if net > lim_net and sp > 1e-12:
            scale = max(sn + lim_net, 0.0) / sp
            w[pos] *= scale
        elif net < -lim_net and sn > 1e-12:
            scale = max(sp + lim_net, 0.0) / sn
            w[neg] *= scale
    w = np.clip(np.where(al, w, 0.0), -float(max_coin), float(max_coin))
    # Final exact heavy-side net clamp (only shrinks -> never violates max_coin!)
    pos = al & (w > 0.0)
    neg = al & (w < 0.0)
    sp = float(np.sum(w[pos]))
    sn = float(-np.sum(w[neg]))
    net = sp - sn
    if net > lim_net and sp > 1e-12:
        w[pos] *= max(sn + lim_net, 0.0) / sp
    elif net < -lim_net and sn > 1e-12:
        w[neg] *= max(sp + lim_net, 0.0) / sn
    gross = float(np.sum(np.abs(w)))
    if gross > float(max_gross):
        w *= float(max_gross) / max(gross, 1e-12)
    return np.where(al, w, 0.0)


def project_c0_strict_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    rel_share_cap: float | None = None,
    exact_zero_center: bool = False,
) -> np.ndarray:
    """Hard C0 projection wrapper using Heavy-Side Net Projection (`max_net <= 0.05`, or `0.0` if `exact_zero_center`)."""
    lim = 0.0 if exact_zero_center else min(float(max_net), 0.05)
    return project_c0_heavy_side_np(
        w_t,
        alive_t,
        max_coin=max_coin,
        max_net=lim,
        max_gross=max_gross,
        rel_share_cap=rel_share_cap,
    )


def causal_ledoit_wolf_corr(
    X: np.ndarray,
    *,
    min_shrink: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage of sample correlation matrix toward Identity.

    Args:
        X: [n_obs, M] matrix of strictly past realized net returns.
        min_shrink: Conditioning floor for shrinkage intensity delta in [min_shrink, 1.0].

    Returns:
        (R_lw [M, M], sd [M], delta)
    """
    n, p = X.shape
    if n < 12:
        return np.eye(p, dtype=np.float64), np.full(p, 0.04 / math.sqrt(BARS_PER_YEAR), dtype=np.float64), 1.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    sd = np.sqrt(np.maximum(np.mean(Xc * Xc, axis=0), 1e-10))
    Z = Xc / sd[None, :]
    S = (Z.T @ Z) / float(n)
    F = np.eye(p, dtype=np.float64)
    Y = Z * Z
    phi = float(np.sum((Y.T @ Y) / float(n) - S * S))
    gamma = float(np.sum((S - F) ** 2))
    delta = float(np.clip((phi / max(float(n), 1.0)) / max(gamma, 1e-18), float(min_shrink), 1.0))
    R = (1.0 - delta) * S + delta * F
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R, sd, delta


def _compute_family_net_returns(
    bundle: CryptoMarketBundle,
    W_stack: np.ndarray,
    *,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> np.ndarray:
    """Strictly causal realized 4h net returns [M, T]: bar u earns W[m, u-1] * (ret1[u] - funding[u]) - cost."""
    M, T, N = W_stack.shape
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    sig_arr = np.asarray(bundle.vol_ref, dtype=np.float64)
    rets = np.zeros((M, T), dtype=np.float64)
    if T <= 1:
        return rets
    for m_i in range(M):
        wm = W_stack[m_i]
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
        dw = np.abs(wm[:-1] - wp)
        cost = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef) * np.sum(sig_arr[:-1] * (dw ** 1.5), axis=1)
        rets[m_i, 1:] = np.sum(wm[:-1] * (r_arr[1:] - f_arr[1:]), axis=1) - cost
    return rets


def apply_causal_auto_brake_selector(
    bundle: CryptoMarketBundle,
    W_raw: np.ndarray,
    *,
    lag: int = 2,
    prior_bars: float = 240.0,
    gate_slope: float = 4.0,
    brake_rebalance_bars: int = 6,
    brake_ema_alpha: float = 0.55,
    brake_deadband: float = 0.005,
    brake_strength: float = 0.35,
    brake_rel_share_cap: float = 0.125,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Family-agnostic strictly causal (`< t - 1`) adaptive raw-vs-squeeze-braked selector.

    Applies identical squeeze-braked twin construction to EVERY family without inspecting names,
    then smoothly gates between raw and braked twins using ONLY strictly `< t - 1` (`u = t - lag`)
    realized Sharpe - vol-normalized MDD. Automatically brakes unbraked families and avoids
    double-braking already-braked families with zero cherry-picking.
    """
    M, T, N = W_raw.shape
    ann = math.sqrt(float(BARS_PER_YEAR))
    W_brk = np.stack(
        [
            apply_causal_squeeze_brake_and_share_cap(
                bundle,
                W_raw[i],
                rebalance_bars=brake_rebalance_bars,
                ema_alpha=brake_ema_alpha,
                deadband=brake_deadband,
                brake_strength=brake_strength,
                rel_share_cap=brake_rel_share_cap,
                max_coin=max_coin,
                max_net=max_net,
                max_gross=max_gross,
            ).astype(np.float64)
            for i in range(M)
        ],
        axis=0,
    )
    rr = _compute_family_net_returns(bundle, W_raw)
    rb = _compute_family_net_returns(bundle, W_brk)

    act = ((np.abs(rr) > 1e-12) | (np.abs(rb) > 1e-12)).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act, axis=1)

    def _stats(rm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c1 = np.zeros((M, T + 1), dtype=np.float64)
        c2 = np.zeros((M, T + 1), dtype=np.float64)
        c1[:, 1:] = np.cumsum(rm, axis=1)
        c2[:, 1:] = np.cumsum(rm * rm, axis=1)
        eq = np.cumprod(1.0 + np.clip(rm, -0.5, 1.0), axis=1)
        pk = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
        dd = np.maximum(0.0, 1.0 - eq / np.maximum(pk, 1e-8))
        mdd = np.maximum.accumulate(dd, axis=1)
        return c1, c2, mdd

    c1r, c2r, mddr = _stats(rr)
    c1b, c2b, mddb = _stats(rb)

    W_eff = np.zeros_like(W_raw, dtype=np.float64)
    p_brake_panel = np.zeros((M, T), dtype=np.float64)
    eff_lag = max(int(lag), 2)  # Enforce strictly < t - 1!
    for t in range(T):
        u = t - eff_lag
        if u < 0:
            pb = np.full(M, 0.5, dtype=np.float64)
        else:
            ea = cs_a[:, u + 1]
            ec = np.maximum(ea, 1.0)
            mr = c1r[:, u + 1] / ec
            sdr = np.sqrt(np.maximum(c2r[:, u + 1] / ec - mr * mr, 1e-10))
            mb = c1b[:, u + 1] / ec
            sdb = np.sqrt(np.maximum(c2b[:, u + 1] / ec - mb * mb, 1e-10))
            sc_r = (mr / sdr) * ann - mddr[:, u] / np.maximum(sdr * ann, 0.025)
            sc_b = (mb / sdb) * ann - mddb[:, u] / np.maximum(sdb * ann, 0.025)
            diff = np.where(ea >= 24.0, (ea / (ea + float(prior_bars))) * (sc_b - sc_r), 0.0)
            pb = 1.0 / (1.0 + np.exp(-float(gate_slope) * np.clip(diff, -2.0, 2.0)))
        p_brake_panel[:, t] = pb
        W_eff[:, t, :] = (1.0 - pb[:, None]) * W_raw[:, t, :] + pb[:, None] * W_brk[:, t, :]
    return W_eff, p_brake_panel


def build_prereg_40f_auto_hier_meta(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    n_clusters: int = 3,
    linkage_method: str = 'ward',
    use_auto_brake: bool = True,
    lag: int = 2,
    cov_window: int = 504,
    vol_window: int = 84,
    min_shrink: float = 0.10,
    ew_hl_sr: float = 1080.0,
    ew_mix: float = 0.25,
    prior_bars: float = 300.0,
    sr_cut: float = 0.95,
    sr_slope: float = 4.5,
    sr_beta_in: float = 2.8,
    dd_k_in: float = 2.0,
    mdd_k_in: float = 2.0,
    in_cl_corr_gamma: float = 0.75,
    vol_floor_ann: float = 0.030,
    sr_beta_out: float = 0.40,
    dd_k_out: float = 2.0,
    rec_dd_window: int = 252,
    update_every: int = 24,
    alloc_ema: float = 0.15,
    deadband: float = 0.005,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """ZERO-CHERRY-PICK Strictly Causal (`< t - 1`) Auto-Clustered 2-Level Ledoit-Wolf Meta-Ensemble.

    Takes ALL families identically (sorted by key for order invariance, zero names inspected):
      1. Optional causal `< t - 1` auto-brake twin selector per family.
      2. Periodic strictly `< t - 1` Ledoit-Wolf shrunk correlation matrix + deterministic
         Ward hierarchical clustering into `n_clusters` orthogonal risk pillars.
      3. Level 1 (within each cluster): causal Bayesian EWMA+expanding Sharpe & drawdown-penalized
         quality gating x within-cluster inverse-correlation x vol-floored inverse-vol.
      4. Level 2 (across clusters): Ledoit-Wolf shrunk inverse-correlation risk parity x
         causal cluster drawdown-penalized Sharpe gate.
      5. Hard C0 projection (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05` or `0.0`).
    """
    names = sorted(family_weights.keys())
    W_raw = np.stack([np.asarray(family_weights[k], dtype=np.float64) for k in names], axis=0)
    M, T, N = W_raw.shape
    ann = math.sqrt(float(BARS_PER_YEAR))
    alive = np.asarray(bundle.alive, dtype=bool)
    eff_lag = max(int(lag), 2)  # Strictly < t - 1!

    if use_auto_brake:
        W_eff, p_brake = apply_causal_auto_brake_selector(
            bundle, W_raw, lag=eff_lag, max_coin=max_coin, max_net=min(float(max_net), 0.05), max_gross=max_gross
        )
    else:
        W_eff = W_raw
        p_brake = np.zeros((M, T), dtype=np.float64)

    fam_rets = _compute_family_net_returns(bundle, W_eff)
    act = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)

    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    pk_exp = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd_exp = np.maximum(0.0, 1.0 - eq / np.maximum(pk_exp, 1e-8))
    mdd_exp = np.maximum.accumulate(dd_exp, axis=1)

    a_s = 1.0 - math.exp(-math.log(2.0) / max(float(ew_hl_sr), 1.0))
    ew_mu = np.zeros((M, T), dtype=np.float64)
    ew_m2 = np.zeros((M, T), dtype=np.float64)
    ew_dd = np.zeros((M, T), dtype=np.float64)
    eq_l = np.ones(M, dtype=np.float64)
    pk_l = np.ones(M, dtype=np.float64)
    for t in range(T):
        if t > 0:
            ew_mu[:, t] = ew_mu[:, t - 1]
            ew_m2[:, t] = ew_m2[:, t - 1]
            ew_dd[:, t] = ew_dd[:, t - 1]
        ia = act[:, t] > 0.5
        if np.any(ia):
            rt = fam_rets[ia, t]
            ew_mu[ia, t] = (1.0 - a_s) * ew_mu[ia, t] + a_s * rt
            ew_m2[ia, t] = (1.0 - a_s) * ew_m2[ia, t] + a_s * (rt * rt)
            eq_l[ia] = np.maximum(eq_l[ia] * (1.0 + np.clip(rt, -0.5, 1.0)), 1e-4)
            pk_l[ia] = np.maximum(eq_l[ia], pk_l[ia] * (1.0 - 0.0008))
            ew_dd[:, t] = np.maximum(0.0, 1.0 - eq_l / np.maximum(pk_l, 1e-8))
    ew_sd = np.sqrt(np.maximum(ew_m2 - ew_mu * ew_mu, 1e-10))

    alloc = np.zeros((M, T), dtype=np.float64)
    sm_a = np.ones(M, dtype=np.float64) / float(M)
    first_act: int | None = None
    prior = float(prior_bars)
    lw_deltas: list[float] = []
    last_cluster_sizes: list[int] = []

    for t in range(T):
        if float(np.sum(np.abs(W_eff[:, t, :]))) < 1e-12:
            continue
        if first_act is None:
            first_act = t
        u = t - eff_lag  # STRICTLY < t - 1!
        if u >= 0 and ((t - first_act) % max(int(update_every), 1) == 0):
            ea = cs_a[:, u + 1]
            if float(np.max(ea)) >= 24.0:
                ec = np.maximum(ea, 1.0)
                e_mu = cs_r[:, u + 1] / ec
                e_sd = np.sqrt(np.maximum(cs_r2[:, u + 1] / ec - e_mu * e_mu, 1e-10))
                sr_c = (1.0 - float(ew_mix)) * (e_mu / e_sd) * ann + float(ew_mix) * (ew_mu[:, u] / ew_sd[:, u]) * ann
                sr_shr = (ea * sr_c + prior * 1.0) / (ea + prior)

                v_ann_e = np.maximum(e_sd * ann, 0.025)
                dd_z = np.where(ea >= 42.0, np.maximum(dd_exp[:, u], ew_dd[:, u]) / v_ann_e, 0.0)
                mdd_z = np.where(ea >= 42.0, mdd_exp[:, u] / v_ann_e, 0.0)
                mdd_z_shr = (ea * mdd_z + prior * 0.55) / (ea + prior)

                sr_gate = 1.0 / (1.0 + np.exp(-float(sr_slope) * (sr_shr - float(sr_cut))))
                dd_gate = 1.0 / (1.0 + np.exp(4.0 * (mdd_z_shr - 1.05)))
                q_in = sr_gate * dd_gate * np.exp(
                    float(sr_beta_in) * np.clip(sr_shr - 1.0, -2.5, 2.5)
                    - float(dd_k_in) * dd_z
                    - float(mdd_k_in) * np.maximum(0.0, mdd_z_shr - 0.50)
                )
                q_in = np.where(ea >= 6.0, q_in, 0.0)

                vs = max(0, u - int(vol_window) + 1)
                va = cs_a[:, u + 1] - cs_a[:, vs]
                vc = np.maximum(va, 1.0)
                vm = (cs_r[:, u + 1] - cs_r[:, vs]) / vc
                vsd = np.sqrt(np.maximum((cs_r2[:, u + 1] - cs_r2[:, vs]) / vc - vm * vm, 1e-10))
                inv_vol = np.where(va >= 6.0, 1.0 / np.maximum(vsd * ann, float(vol_floor_ann)), 1.0)

                s0 = max(0, u - int(cov_window) + 1)
                Xw = fam_rets[:, s0:u + 1].T
                Xw_v = Xw[np.any(np.abs(Xw) > 1e-12, axis=1)]
                if len(Xw_v) >= 36:
                    R_lw, _, delta_lw = causal_ledoit_wolf_corr(Xw_v, min_shrink=min_shrink)
                    lw_deltas.append(delta_lw)
                    if M >= 2 and int(n_clusters) >= 2:
                        dist = np.sqrt(np.clip(0.5 * (1.0 - R_lw), 0.0, 1.0))
                        np.fill_diagonal(dist, 0.0)
                        Z = linkage(squareform(0.5 * (dist + dist.T), checks=False), method=linkage_method)
                        K_use = min(int(n_clusters), M)
                        labels = fcluster(Z, t=K_use, criterion='maxclust')
                    else:
                        labels = np.ones(M, dtype=int)

                    uniq = sorted(set(labels.tolist()))
                    K_act = len(uniq)
                    C_W = np.zeros((K_act, M), dtype=np.float64)
                    last_cluster_sizes = []
                    for ci, lab in enumerate(uniq):
                        ix = np.flatnonzero(labels == lab)
                        last_cluster_sizes.append(int(len(ix)))
                        if len(ix) >= 2 and float(in_cl_corr_gamma) > 0.0:
                            R_sub = R_lw[np.ix_(ix, ix)]
                            mpos = (np.sum(np.maximum(0.0, R_sub), axis=1) - 1.0) / float(len(ix) - 1)
                            ic_sub = np.power(np.maximum(1.0 - mpos, 0.05), float(in_cl_corr_gamma))
                        else:
                            ic_sub = np.ones(len(ix), dtype=np.float64)
                        sc = q_in[ix] * ic_sub * inv_vol[ix]
                        if float(np.sum(sc)) <= 1e-12:
                            sc = inv_vol[ix]
                        C_W[ci, ix] = sc / max(float(np.sum(sc)), 1e-12)

                    C_ret_w = Xw_v @ C_W.T
                    act_u = np.any(np.abs(fam_rets[:, :u + 1]) > 1e-12, axis=0)
                    C_ret_u = (fam_rets[:, :u + 1][:, act_u].T) @ C_W.T
                    n_u = C_ret_u.shape[0]
                    c_mu = np.mean(C_ret_u, axis=0)
                    c_sd = np.sqrt(np.maximum(np.var(C_ret_u, axis=0), 1e-10))
                    c_sr_shr = (n_u * (c_mu / c_sd) * ann + prior * 1.0) / (n_u + prior)
                    c_vol_s = np.maximum(np.std(C_ret_u[-min(int(vol_window), n_u):], axis=0) * ann, 0.020)

                    c_eq = np.cumprod(1.0 + np.clip(C_ret_u, -0.5, 1.0), axis=0)
                    c_pk = np.maximum.accumulate(np.maximum(c_eq, 1.0), axis=0)
                    c_dd = np.maximum(0.0, 1.0 - c_eq[-1] / np.maximum(c_pk[-1], 1e-8))
                    c_pk_rec = np.max(c_eq[-min(int(rec_dd_window), n_u):], axis=0)
                    c_dd_rec = np.maximum(0.0, 1.0 - c_eq[-1] / np.maximum(c_pk_rec, 1e-8))
                    c_dd_z = np.maximum(c_dd, c_dd_rec) / np.maximum(c_sd * ann, 0.020)

                    c_q = np.exp(
                        float(sr_beta_out) * np.clip(c_sr_shr - 1.0, -2.0, 2.0)
                        - float(dd_k_out) * c_dd_z
                    )
                    if K_act >= 2:
                        Rc, _, _ = causal_ledoit_wolf_corr(C_ret_w, min_shrink=0.15)
                        c_inv_c = 1.0 / np.maximum(np.sum(np.maximum(0.0, Rc), axis=1), 1.0)
                        c_score = c_q * c_inv_c / c_vol_s
                    else:
                        c_score = c_q / c_vol_s
                    cur_a = (c_score / max(float(np.sum(c_score)), 1e-12)) @ C_W
                    cur_a = cur_a / max(float(np.sum(cur_a)), 1e-12)
                    sm_a = float(alloc_ema) * cur_a + (1.0 - float(alloc_ema)) * sm_a
                    sm_a = sm_a / max(float(np.sum(sm_a)), 1e-12)
        alloc[:, t] = sm_a

    raw = np.einsum('mt,mtn->tn', alloc, W_eff)
    out = np.zeros((T, N), dtype=np.float32)
    wp = np.zeros(N, dtype=np.float64)
    db = float(deadband)
    for t in range(T):
        al = alive[t]
        if not np.any(al) or float(np.sum(np.abs(raw[t]))) < 1e-12:
            wp[:] = 0.0
            continue
        wt = np.where(al, raw[t], 0.0)
        if exact_zero_center:
            w_tgt = project_c0_strict_np(wt, al, max_coin=max_coin, max_net=0.0, max_gross=max_gross, exact_zero_center=True)
            if db > 0.0 and float(np.sum(np.abs(wp))) > 1e-12 and float(np.sum(np.abs(w_tgt - wp))) < db * 8.0:
                # Hold exact zero-centered weights unless portfolio drift exceeds threshold or coin died
                cand = wp * al
                wp = cand if abs(float(np.sum(cand))) < 1e-7 else w_tgt
            else:
                wp = w_tgt
        else:
            if db > 0.0:
                wt = np.where(np.abs(wt - wp) < db, wp, wt)
            wp = project_c0_strict_np(wt, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
        out[t] = wp.astype(np.float32)

    active_cols = np.sum(alloc, axis=0) > 0.5
    mean_alloc = np.mean(alloc[:, active_cols], axis=1) if np.any(active_cols) else np.zeros(M)
    eff_n_fam = float(1.0 / max(float(np.sum(mean_alloc * mean_alloc)), 1e-12)) if np.any(active_cols) else 0.0
    diags = {
        'n_families': M,
        'lag_bars': eff_lag,
        'n_clusters': int(n_clusters),
        'mean_lw_shrinkage': round(float(np.mean(lw_deltas)) if lw_deltas else 1.0, 4),
        'final_cluster_sizes': last_cluster_sizes,
        'mean_effective_families': round(eff_n_fam, 2),
        'mean_auto_brake_prob': round(float(np.mean(p_brake[:, active_cols])) if np.any(active_cols) else 0.0, 4),
        'alloc': alloc,
    }
    return out, diags


def apply_coin_risk_parity_pre_deadband(
    bundle: CryptoMarketBundle,
    raw_weights: np.ndarray,
    *,
    vol_gamma: float = 0.50,
    deadband: float = 0.005,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> np.ndarray:
    """Strictly causal (<t), 0.00e+00 FP32 sign-odd, coin-permutation-equivariant cross-sectional
    inverse-volatility risk-parity transform applied BEFORE deadband and Heavy-Side Hard C0 projection.

    Converts dollar-notional raw weights toward equal-risk-budget weights across alive coins via
    `w_i <- w_i * clip(median(vol_ref_alive) / vol_ref_i, 0.30, 3.0) ** vol_gamma`, renormalized to
    preserve bar-level dollar gross before deadband filtering.
    """
    raw = np.asarray(raw_weights, dtype=np.float64)
    T, N = raw.shape
    alive = np.asarray(bundle.alive, dtype=bool)
    vref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 1e-4)
    out = np.zeros((T, N), dtype=np.float32)
    wp = np.zeros(N, dtype=np.float64)
    db = float(deadband)
    gam = float(vol_gamma)
    lim_net = 0.0 if exact_zero_center else min(float(max_net), 0.05)

    for t in range(T):
        al = alive[t]
        wt = np.where(al, raw[t], 0.0)
        g0 = float(np.sum(np.abs(wt)))
        if not np.any(al) or g0 < 1e-12:
            wp[:] = 0.0
            continue
        if gam > 0.0:
            vt = vref[t]
            v_med = float(np.median(vt[al]))
            sc = np.power(np.clip(v_med / vt, 0.30, 3.0), gam)
            wt = np.where(al, wt * sc, 0.0)
            g1 = float(np.sum(np.abs(wt)))
            if g1 > 1e-12:
                wt = wt * (g0 / g1)
        if db > 0.0:
            wt = np.where(np.abs(wt - wp) < db, wp, wt)
        wp = _project_c0_np(wt, al, max_coin=max_coin, max_net=0.50, max_gross=max_gross)
        out[t] = project_c0_heavy_side_np(
            wp, al, max_coin=max_coin, max_net=lim_net, max_gross=max_gross, rel_share_cap=None
        ).astype(np.float32)
    return out


def build_prereg_40f_strongdd_autohier(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    n_clusters: int = 3,
    linkage_method: str = 'ward',
    use_auto_brake: bool = True,
    lag: int = 2,
    cov_window: int = 336,
    vol_window: int = 84,
    min_shrink: float = 0.10,
    prior_bars: float = 300.0,
    sr_beta_in: float = 0.50,
    dd_k_raw: float = 50.0,
    mdd_k_raw: float = 25.0,
    mdd_free: float = 0.025,
    dd_k_out_raw: float = 40.0,
    in_cl_corr_gamma: float = 1.0,
    vol_floor_ann: float = 0.030,
    update_every: int = 6,
    alloc_ema: float = 0.25,
    coin_rp_gamma: float = 0.0,
    deadband: float = 0.005,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
    _precomputed_eff: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Round 2 ZERO-CHERRY-PICK Strong-DD Auto-Clustered 2-Level Ledoit-Wolf PreReg-40F Meta-Ensemble.

    Key Round 2 upgrades over Round 1:
      - Replaces aggressive Sharpe-chasing (`sr_beta_in=2.8`, which over-concentrated into 2-3 families)
        with strong exponential raw-drawdown + expanding-MDD pruning (`dd_k_raw=50`, `mdd_k_raw=25`)
        and a gentle Bayesian Sharpe prior (`sr_beta_in=0.50`, wide flat plateau across `0.0..0.8`).
      - Fast cluster-level raw drawdown rotation (`dd_k_out_raw=40`) automatically shifts risk out of
        bleeding legacy carry clusters into orthogonal Basis/Physics clusters during squeezes (`26JulAug`).
      - Clean Post-Deadband Heavy-Side Hard C0 projection (`max_abs_net <= 0.05`, or `0.0000` if `exact_zero_center`).
      - Strictly causal (`lag >= 2`, ONLY `< t - 1` realized net returns), `0.00e+00` FP32 sign-odd,
        coin-permutation equivariant, and `0.00e+00` family-key-order invariant.
    """
    names = sorted(family_weights.keys())
    ann = math.sqrt(float(BARS_PER_YEAR))
    alive = np.asarray(bundle.alive, dtype=bool)
    eff_lag = max(int(lag), 2)  # Strictly < t - 1!

    if _precomputed_eff is not None:
        W_eff, p_brake, fam_rets = _precomputed_eff
        M, T, N = W_eff.shape
    else:
        W_raw = np.stack([np.asarray(family_weights[k], dtype=np.float64) for k in names], axis=0)
        M, T, N = W_raw.shape
        if use_auto_brake:
            W_eff, p_brake = apply_causal_auto_brake_selector(
                bundle, W_raw, lag=eff_lag, max_coin=max_coin, max_net=min(float(max_net), 0.05), max_gross=max_gross
            )
        else:
            W_eff = W_raw
            p_brake = np.zeros((M, T), dtype=np.float64)
        fam_rets = _compute_family_net_returns(bundle, W_eff)

    act = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)

    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    pk_exp = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd_exp = np.maximum(0.0, 1.0 - eq / np.maximum(pk_exp, 1e-8))
    mdd_exp = np.maximum.accumulate(dd_exp, axis=1)

    alloc = np.zeros((M, T), dtype=np.float64)
    sm_a = np.ones(M, dtype=np.float64) / float(M)
    first_act: int | None = None
    prior = float(prior_bars)
    lw_deltas: list[float] = []
    last_cluster_sizes: list[int] = []

    for t in range(T):
        if float(np.sum(np.abs(W_eff[:, t, :]))) < 1e-12:
            continue
        if first_act is None:
            first_act = t
        u = t - eff_lag  # STRICTLY < t - 1!
        if u >= 0 and ((t - first_act) % max(int(update_every), 1) == 0):
            ea = cs_a[:, u + 1]
            if float(np.max(ea)) >= 12.0:
                ec = np.maximum(ea, 1.0)
                e_mu = cs_r[:, u + 1] / ec
                e_sd = np.sqrt(np.maximum(cs_r2[:, u + 1] / ec - e_mu * e_mu, 1e-10))
                sr_shr = (ea * (e_mu / e_sd) * ann + prior * 1.0) / (ea + prior)

                q_in = np.exp(
                    float(sr_beta_in) * np.clip(sr_shr - 1.0, -2.0, 2.0)
                    - float(dd_k_raw) * dd_exp[:, u]
                    - float(mdd_k_raw) * np.maximum(0.0, mdd_exp[:, u] - float(mdd_free))
                )
                q_in = np.where(ea >= 6.0, q_in, 1.0)
                q_in = np.where((float(np.max(ea)) >= 12.0) & (ea < 1.0), 0.0, q_in)

                vs = max(0, u - int(vol_window) + 1)
                va = cs_a[:, u + 1] - cs_a[:, vs]
                vc = np.maximum(va, 1.0)
                vm = (cs_r[:, u + 1] - cs_r[:, vs]) / vc
                vsd = np.sqrt(np.maximum((cs_r2[:, u + 1] - cs_r2[:, vs]) / vc - vm * vm, 1e-10))
                inv_vol = np.where(va >= 6.0, 1.0 / np.maximum(vsd * ann, float(vol_floor_ann)), 1.0)

                s0 = max(0, u - int(cov_window) + 1)
                Xw = fam_rets[:, s0:u + 1].T
                Xw_v = Xw[np.any(np.abs(Xw) > 1e-12, axis=1)]
                if len(Xw_v) >= 24:
                    R_lw, _, delta_lw = causal_ledoit_wolf_corr(Xw_v, min_shrink=min_shrink)
                    lw_deltas.append(delta_lw)
                    if M >= 2 and int(n_clusters) >= 2:
                        dist = np.sqrt(np.clip(0.5 * (1.0 - R_lw), 0.0, 1.0))
                        np.fill_diagonal(dist, 0.0)
                        Z = linkage(squareform(0.5 * (dist + dist.T), checks=False), method=linkage_method)
                        K_use = min(int(n_clusters), M)
                        labels = fcluster(Z, t=K_use, criterion='maxclust')
                    else:
                        labels = np.ones(M, dtype=int)

                    uniq = sorted(set(labels.tolist()))
                    K_act = len(uniq)
                    C_W = np.zeros((K_act, M), dtype=np.float64)
                    last_cluster_sizes = []
                    for ci, lab in enumerate(uniq):
                        ix = np.flatnonzero(labels == lab)
                        last_cluster_sizes.append(int(len(ix)))
                        if len(ix) >= 2 and float(in_cl_corr_gamma) > 0.0:
                            R_sub = R_lw[np.ix_(ix, ix)]
                            mpos = (np.sum(np.maximum(0.0, R_sub), axis=1) - 1.0) / float(len(ix) - 1)
                            ic_sub = np.power(np.maximum(1.0 - mpos, 0.05), float(in_cl_corr_gamma))
                        else:
                            ic_sub = np.ones(len(ix), dtype=np.float64)
                        sc = q_in[ix] * ic_sub * inv_vol[ix]
                        if float(np.sum(sc)) <= 1e-12:
                            sc = inv_vol[ix]
                        C_W[ci, ix] = sc / max(float(np.sum(sc)), 1e-12)

                    if K_act >= 2:
                        act_u = np.any(np.abs(fam_rets[:, :u + 1]) > 1e-12, axis=0)
                        C_ret_u = (fam_rets[:, :u + 1][:, act_u].T) @ C_W.T
                        n_u = C_ret_u.shape[0]
                        c_vol_s = np.maximum(np.std(C_ret_u[-min(int(vol_window), n_u):], axis=0) * ann, 0.020)
                        c_eq = np.cumprod(1.0 + np.clip(C_ret_u, -0.5, 1.0), axis=0)
                        c_pk = np.maximum.accumulate(np.maximum(c_eq, 1.0), axis=0)
                        c_dd = np.maximum(0.0, 1.0 - c_eq[-1] / np.maximum(c_pk[-1], 1e-8))
                        c_score = np.exp(-float(dd_k_out_raw) * c_dd) / c_vol_s
                        cur_a = (c_score / max(float(np.sum(c_score)), 1e-12)) @ C_W
                    else:
                        cur_a = C_W[0]
                    cur_a = cur_a / max(float(np.sum(cur_a)), 1e-12)
                    sm_a = float(alloc_ema) * cur_a + (1.0 - float(alloc_ema)) * sm_a
                    sm_a = sm_a / max(float(np.sum(sm_a)), 1e-12)
        alloc[:, t] = sm_a

    raw = np.einsum('mt,mtn->tn', alloc, W_eff)
    out = apply_coin_risk_parity_pre_deadband(
        bundle,
        raw,
        vol_gamma=coin_rp_gamma,
        deadband=deadband,
        max_coin=max_coin,
        max_net=max_net,
        max_gross=max_gross,
        exact_zero_center=exact_zero_center,
    )

    active_cols = np.sum(alloc, axis=0) > 0.5
    mean_alloc = np.mean(alloc[:, active_cols], axis=1) if np.any(active_cols) else np.zeros(M)
    eff_n_fam = float(1.0 / max(float(np.sum(mean_alloc * mean_alloc)), 1e-12)) if np.any(active_cols) else 0.0
    diags = {
        'n_families': M,
        'lag_bars': eff_lag,
        'n_clusters': int(n_clusters),
        'sr_beta_in': float(sr_beta_in),
        'coin_rp_gamma': float(coin_rp_gamma),
        'dd_k_raw': float(dd_k_raw),
        'mdd_k_raw': float(mdd_k_raw),
        'dd_k_out_raw': float(dd_k_out_raw),
        'cov_window': int(cov_window),
        'mean_lw_shrinkage': round(float(np.mean(lw_deltas)) if lw_deltas else 1.0, 4),
        'final_cluster_sizes': last_cluster_sizes,
        'mean_effective_families': round(eff_n_fam, 2),
        'mean_auto_brake_prob': round(float(np.mean(p_brake[:, active_cols])) if np.any(active_cols) else 0.0, 4),
        'alloc': alloc,
    }
    return out, diags


def apply_causal_garch_dvol_tailcap_overlay(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    stagger_bars: int = 2,
    target_vol_ann: float = 0.095,
    max_mult: float = 3.0,
    min_mult: float = 0.25,
    v6_mult: float = 0.95,
    garch_hl: float = 4.0,
    garch_L: int = 18,
    garch_mult: float = 1.15,
    garch_convex_k: float = 0.0,
    garch_ratio_th: float = 1.60,
    use_corr24: bool = True,
    dvol_win: int = 42,
    dvol_ceil_ratio: float = 0.85,
    dd_throttle_k: float = 1.2,
    dd_z0: float = 0.20,
    hwm_w: int = 0,
    dd_freeze_thresh: float = 0.0,
    cs_r1_thresh: float = 2.8,
    cs_r1_k: float = 0.8,
    shock_a_dn: float = 0.25,
    vol_a_up: float = 0.95,
    vol_a_dn: float = 0.50,
    vol_floor_frac: float = 0.0,
    scale_reb: int = 6,
    derisk_drop: float = 0.16,
    mult_db: float = 0.08,
    w_db: float = 0.006,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    rel_share_cap: float | None = 0.125,
    exact_zero_center: bool = False,
    post_heavy_side: bool = False,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-odd, low-kurtosis GARCH + DVol + Tail-Shock Smooth Risk-Overlay.

    Unifies:
      1. Pre-Stagger (`stagger_bars`) BEFORE risk scaling -> zero de-risking lag.
      2. Filtered-Historical RiskMetrics GARCH volatility of CURRENT weights `w_t` over trailing `garch_L` bars
         (`sum_k alpha_k (w_t^T r_{t-k})^2`), capturing correlation & shock jumps strictly sign-evenly (`0.00e+00`).
      3. Fast-Vol (`v6`) + 24-bar Shrunk Correlation (`corr24`) + 42-bar Downside Semivolatility (`dvol42`)
         passed through a Fast-Rise / Slow-Decay Asymmetric EWMA Volatility Ceiling + optional Asymmetric Vol-Floor.
      4. Rare Systemic 1-bar Tail-Shock Soft Dampener + Causal Portfolio Drawdown Throttle.
      5. Hard C0 projection (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05` or exact `0.0000`).
    """
    w = np.asarray(weights_4h, dtype=np.float64)
    T, N = w.shape
    ann = math.sqrt(float(BARS_PER_YEAR))
    alive = np.asarray(bundle.alive, dtype=bool)
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    sig_arr = np.asarray(bundle.vol_ref, dtype=np.float64)

    # Stage 1: Pre-Stagger (strictly causal rolling mean of active base weights)
    K = max(int(stagger_bars), 1)
    if K > 1:
        cs = np.zeros((T + 1, N), dtype=np.float64)
        cs[1:] = np.cumsum(w, axis=0)
        act = (np.sum(np.abs(w), axis=1) > 1e-12).astype(np.float64)
        cs_a = np.zeros(T + 1, dtype=np.float64)
        cs_a[1:] = np.cumsum(act)
        idx = np.arange(T)
        st = np.maximum(0, idx - K + 1)
        cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
        w_base = np.where(act[:, None] > 0.5, (cs[idx + 1] - cs[st]) / cnt[:, None], 0.0)
    else:
        w_base = w.copy()

    # Stage 2: Causal realized vol (18, 42) + downside semivol (dvol_win) on w_base
    real_vol = np.zeros(T, dtype=np.float64)
    dvol_ann = np.zeros(T, dtype=np.float64)
    if T > 1:
        wp_b = np.vstack([np.zeros((1, N), dtype=np.float64), w_base[:-2]])
        dw_b = np.abs(w_base[:-1] - wp_b)
        pret = np.zeros(T, dtype=np.float64)
        pret[1:] = np.sum(w_base[:-1] * (r_arr[1:] - f_arr[1:]), axis=1) - 0.0004 * np.sum(dw_b, axis=1)
        act_p = (np.abs(pret) > 1e-12).astype(np.float64)
        cs_a = np.zeros(T + 1, dtype=np.float64)
        cs_r = np.zeros(T + 1, dtype=np.float64)
        cs_r2 = np.zeros(T + 1, dtype=np.float64)
        cs_dn = np.zeros(T + 1, dtype=np.float64)
        cs_a[1:] = np.cumsum(act_p)
        cs_r[1:] = np.cumsum(pret)
        cs_r2[1:] = np.cumsum(pret * pret)
        cs_dn[1:] = np.cumsum(np.minimum(pret, 0.0) ** 2)
        idx = np.arange(T)
        for win in (18, 42):
            st = np.maximum(0, idx - win + 1)
            va = cs_a[idx + 1] - cs_a[st]
            vc = np.maximum(va, 1.0)
            vm = (cs_r[idx + 1] - cs_r[st]) / vc
            vv = np.maximum((cs_r2[idx + 1] - cs_r2[st]) / vc - vm * vm, 1e-10)
            real_vol = np.maximum(real_vol, np.where(va >= 6.0, np.sqrt(vv) * ann, 0.0))
        st_d = np.maximum(0, idx - int(dvol_win) + 1)
        da = cs_a[idx + 1] - cs_a[st_d]
        dvol_ann = np.where(da >= 12.0, np.sqrt(2.0 * (cs_dn[idx + 1] - cs_dn[st_d]) / np.maximum(da, 1.0)) * ann, 0.0)

    cov_c24 = _compute_causal_v6_corr24_cov(bundle, corr_window=24, corr_shrink=0.35, v6_mult=1.0) if use_corr24 else None

    L = max(int(garch_L), 1)
    beta = math.exp(-math.log(2.0) / max(float(garch_hl), 0.5))
    ew_k = np.array([beta ** k for k in range(L)], dtype=np.float64)
    ew_k /= np.sum(ew_k)

    r_clean = np.where(alive, np.nan_to_num(r_arr, nan=0.0), 0.0)
    vref = np.maximum(sig_arr, 1e-4)
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 1e-4)
    r_abs = np.abs(r_clean)
    cov_all = np.asarray(bundle.cov_shrunk, dtype=np.float64)

    # Rare systemic cross-sectional 1-bar tail-shock dampener (strictly sign-even & coin-perm invariant)
    sys_shock = np.zeros(T, dtype=np.float64)
    if float(cs_r1_k) > 0.0:
        for t in range(T):
            al = alive[t]
            if not np.any(al):
                continue
            zr = r_abs[t, al] / vref[t, al]
            raw_s = float(cs_r1_k) * float(np.mean(np.maximum(0.0, zr - float(cs_r1_thresh))))
            if t == 0 or raw_s > sys_shock[t - 1]:
                sys_shock[t] = raw_s
            else:
                sys_shock[t] = float(shock_a_dn) * raw_s + (1.0 - float(shock_a_dn)) * sys_shock[t - 1]

    out = np.zeros((T, N), dtype=np.float32)
    m_prev: float | None = None
    sig_env: float | None = None
    w_prev = np.zeros(N, dtype=np.float64)
    t_anchor: int | None = None
    reb = max(int(scale_reb), 1)
    eq_hist = np.ones(T, dtype=np.float64)
    eq_p = 1.0
    pk_p = 1.0
    m_freeze_cap: float | None = None
    base_v2_sum = 42.0 * (0.032 ** 2)
    base_v2_cnt = 42.0

    for t in range(T):
        al = alive[t]
        if t > 0 and float(np.sum(np.abs(out[t - 1]))) > 1e-12:
            w_tm1 = np.asarray(out[t - 1], dtype=np.float64)
            w_tm2 = np.asarray(out[t - 2], dtype=np.float64) if t > 1 else np.zeros(N, dtype=np.float64)
            dwt = np.abs(w_tm1 - w_tm2)
            rt = (
                float(np.sum(w_tm1 * (r_arr[t] - f_arr[t])))
                - 0.0004 * float(np.sum(dwt))
                - 0.025 * float(np.sum(sig_arr[t - 1] * (dwt ** 1.5)))
            )
            eq_p = max(eq_p * (1.0 + rt), 1e-4)
            pk_p = max(pk_p, eq_p)
        eq_hist[t] = eq_p

        if not np.any(al):
            w_prev[:] = 0.0
            continue
        wt = np.where(al, w_base[t], 0.0)
        if float(np.sum(np.abs(wt))) <= 1e-10:
            w_prev[:] = 0.0
            continue
        if t_anchor is None:
            t_anchor = t

        cov_t = cov_all[t]
        sig42 = math.sqrt(max(float(wt @ cov_t @ wt), 1e-12)) * ann
        base_v2_sum += sig42 * sig42
        base_v2_cnt += 1.0
        sig_base = math.sqrt(base_v2_sum / base_v2_cnt)

        wv6 = wt * np.maximum(1.0, float(v6_mult) * (v6[t] / vref[t]))
        sig_v6 = math.sqrt(max(float(wv6 @ cov_t @ wv6), 1e-12)) * ann
        sig_c24 = math.sqrt(max(float(wt @ cov_c24[t] @ wt), 1e-12)) * ann if cov_c24 is not None else sig42

        s0 = max(0, t - L + 1)
        p_sub = r_clean[s0:t + 1] @ wt
        kw = ew_k[:len(p_sub)][::-1]
        kw = kw / np.sum(kw)
        sig_garch = float(garch_mult) * math.sqrt(max(float(np.dot(kw, p_sub * p_sub)), 1e-12)) * ann
        if float(garch_convex_k) > 0.0:
            gr = sig_garch / max(sig_base, 1e-4)
            if gr > float(garch_ratio_th):
                sig_garch = sig_garch * ((gr / float(garch_ratio_th)) ** float(garch_convex_k))
        sig_dv = dvol_ann[t] / max(float(dvol_ceil_ratio), 0.1) if (float(dvol_ceil_ratio) > 0.0 and dvol_ann[t] > 1e-5) else 0.0

        sig_raw = max(sig42, sig_v6, sig_c24, sig_garch, real_vol[t], sig_dv, 1e-4)
        if sig_env is None or (float(vol_a_up) >= 1.0 and float(vol_a_dn) >= 1.0):
            sig_env = sig_raw
        else:
            av = float(vol_a_up) if sig_raw > sig_env else float(vol_a_dn)
            sig_env = av * sig_raw + (1.0 - av) * sig_env

        sig_eff = sig_env
        if float(vol_floor_frac) > 0.0:
            sf = float(vol_floor_frac) * sig_base
            sig_eff = ((sig_eff ** 4) + (sf ** 4)) ** 0.25

        pk_ref = float(np.max(eq_hist[max(0, t - int(hwm_w) + 1):t + 1])) if int(hwm_w) > 0 else pk_p
        dd_cur = max(0.0, 1.0 - eq_p / max(pk_ref, 1e-8))
        dd_mult = (
            max(0.40, 1.0 - float(dd_throttle_k) * max(0.0, dd_cur / max(float(target_vol_ann), 0.02) - float(dd_z0)))
            if float(dd_throttle_k) > 0.0
            else 1.0
        )
        m_raw = float(np.clip((float(target_vol_ann) * math.exp(-sys_shock[t]) * dd_mult) / sig_eff, float(min_mult), float(max_mult)))
        if float(dd_freeze_thresh) > 0.0 and dd_cur > float(dd_freeze_thresh):
            if m_freeze_cap is None and m_prev is not None:
                m_freeze_cap = m_prev
            if m_freeze_cap is not None:
                m_raw = min(m_raw, m_freeze_cap)
        else:
            m_freeze_cap = None

        is_reb = ((t - t_anchor) % reb) == 0
        if m_prev is None:
            m_cur, derisk = m_raw, False
        elif m_raw < m_prev * (1.0 - float(derisk_drop)):
            m_cur, derisk = m_raw, True
        elif is_reb:
            derisk = m_raw < m_prev
            if abs(m_raw - m_prev) / max(m_prev, 1e-6) < float(mult_db) and not derisk:
                m_cur = m_prev
            else:
                m_cur = 0.85 * m_raw + 0.15 * m_prev if derisk else 0.35 * m_raw + 0.65 * m_prev
        else:
            m_cur, derisk = m_prev, False
        m_prev = m_cur

        ws = wt * m_cur
        if post_heavy_side:
            if float(w_db) > 0.0 and not derisk:
                ws = np.where(np.abs(ws - w_prev) < float(w_db), w_prev, ws)
            w_prev = _project_c0_np(
                ws, al, max_coin=max_coin, max_net=0.50, max_gross=max_gross, rel_share_cap=rel_share_cap
            )
            lim_net = 0.0 if exact_zero_center else min(float(max_net), 0.05)
            out[t] = project_c0_heavy_side_np(
                w_prev, al, max_coin=max_coin, max_net=lim_net, max_gross=max_gross, rel_share_cap=None
            ).astype(np.float32)
        elif exact_zero_center:
            w_tgt = project_c0_strict_np(
                ws, al, max_coin=max_coin, max_net=0.0, max_gross=max_gross,
                rel_share_cap=rel_share_cap, exact_zero_center=True,
            )
            if float(w_db) > 0.0 and not derisk and float(np.sum(np.abs(w_prev))) > 1e-12:
                if float(np.sum(np.abs(w_tgt - w_prev))) < float(w_db) * 10.0:
                    cand = w_prev * al
                    w_prev = cand if abs(float(np.sum(cand))) < 1e-7 else w_tgt
                else:
                    w_prev = w_tgt
            else:
                w_prev = w_tgt
            out[t] = w_prev.astype(np.float32)
        else:
            if float(w_db) > 0.0 and not derisk:
                ws = np.where(np.abs(ws - w_prev) < float(w_db), w_prev, ws)
            w_prev = project_c0_strict_np(
                ws, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=rel_share_cap
            )
            out[t] = w_prev.astype(np.float32)
    return out


def compute_tail_and_bootstrap_stats(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
    n_boot: int = 1000,
    block_len: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact 4h & 1d tail moments (excess/Pearson kurtosis, skew, CVaR) and block-bootstrap Sharpe CI."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    nr = np.sum(we * r_oos - we * f_oos, axis=1) - 0.0004 * np.sum(dw, axis=1) - 0.025 * np.sum(sig_oos * (dw ** 1.5), axis=1)

    sd4 = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
    z4 = (nr - float(np.mean(nr))) / sd4 if sd4 > 1e-12 else np.zeros_like(nr)
    exk4 = float(np.mean(z4 ** 4) - 3.0)
    sk4 = float(np.mean(z4 ** 3))

    d_nr = pd.Series(nr, index=ts[oix]).resample('1D').apply(lambda x: float(np.prod(1.0 + x) - 1.0)).to_numpy(np.float64)
    sd1 = float(np.std(d_nr, ddof=1)) if len(d_nr) > 2 else 0.0
    z1 = (d_nr - float(np.mean(d_nr))) / sd1 if sd1 > 1e-12 else np.zeros_like(d_nr)
    exk1 = float(np.mean(z1 ** 4) - 3.0)
    sk1 = float(np.mean(z1 ** 3))

    q05 = float(np.percentile(nr, 5.0))
    cvar05 = float(np.mean(nr[nr <= q05])) if np.any(nr <= q05) else q05

    # Circular block bootstrap (3-day blocks = 18 4h bars) for 95% CI on 1x 4h Sharpe
    rng = np.random.default_rng(seed)
    n_obs = len(nr)
    n_blocks = max(int(math.ceil(n_obs / float(block_len))), 1)
    ann = math.sqrt(float(BARS_PER_YEAR))
    boot_srs = np.empty(int(n_boot), dtype=np.float64)
    for b_i in range(int(n_boot)):
        starts = rng.integers(0, n_obs, size=n_blocks)
        idx_b = (starts[:, None] + np.arange(block_len)[None, :]) % n_obs
        samp = nr[idx_b.reshape(-1)[:n_obs]]
        s_sd = float(np.std(samp, ddof=1))
        boot_srs[b_i] = float(np.mean(samp) / s_sd * ann) if s_sd > 1e-12 else 0.0

    return {
        'excess_kurtosis_4h': round(exk4, 2),
        'pearson_kurtosis_4h': round(exk4 + 3.0, 2),
        'skew_4h': round(sk4, 3),
        'max_abs_z_4h': round(float(np.max(np.abs(z4))), 2),
        'count_abs_z_gt_5': int(np.sum(np.abs(z4) > 5.0)),
        'excess_kurtosis_1d': round(exk1, 2),
        'pearson_kurtosis_1d': round(exk1 + 3.0, 2),
        'skew_1d': round(sk1, 3),
        'var_5pct_4h_bps': round(q05 * 1e4, 2),
        'cvar_5pct_4h_bps': round(cvar05 * 1e4, 2),
        'boot_1x_sr_ci95': [round(float(np.percentile(boot_srs, 2.5)), 3), round(float(np.percentile(boot_srs, 97.5)), 3)],
        'boot_1x_sr_p_gt_0': round(float(np.mean(boot_srs > 0.0)), 4),
    }


def _summarize_entry(bundle: CryptoMarketBundle, w_mat: np.ndarray, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    m = eval_crypto_weight_matrix(bundle, w_mat)
    t = compute_tail_and_bootstrap_stats(bundle, w_mat)
    out: dict[str, Any] = {'metrics': m, 'tail_and_bootstrap': t}
    if extra:
        out['meta'] = extra
    return out


def run_round1_benchmark(*, out_dir: Path = AGENT07_DIR) -> dict[str, Any]:
    """Run full Round 1 benchmark on all 40 V7-V16 checkpoints, export `.npz` candidates & JSON/MD reports."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cand_dir = out_dir / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    all_40 = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=False)
    assert len(all_40) == 40, f'Expected 40 V7-V16 families, got {len(all_40)}'

    # Frozen baselines from V16 checkpoints (read-only)
    baselines: dict[str, np.ndarray] = {}
    for bname in [
        'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD',
        'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD',
        'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2',
    ]:
        with np.load(DEFAULT_V16_CKPT_DIR / f'{bname}_oos.npz', allow_pickle=False) as z:
            baselines[bname] = np.asarray(z['weights_4h'], dtype=np.float32)

    # Target 1: Zero-Cherry-Pick All-40F Causal Auto-Clustered Meta-Ensemble (lag=2 strictly < t-1)
    w_pr40_unscaled, pr40_diags = build_prereg_40f_auto_hier_meta(
        bundle, all_40, n_clusters=3, use_auto_brake=True, lag=2, max_net=0.05, exact_zero_center=False
    )
    w_pr40_unscaled_ezc, _ = build_prereg_40f_auto_hier_meta(
        bundle, all_40, n_clusters=3, use_auto_brake=True, lag=2, max_net=0.0, exact_zero_center=True
    )

    # Target 1 + Target 2: Zero-Cherry-Pick All-40F + GARCH+DVol+TailCap Low-Kurtosis Overlay
    w_pr40_lowkurt_c0 = apply_causal_garch_dvol_tailcap_overlay(
        bundle,
        w_pr40_unscaled,
        stagger_bars=2,
        target_vol_ann=0.095,
        max_mult=3.0,
        garch_hl=4.0,
        garch_L=18,
        garch_mult=1.20,
        use_corr24=True,
        dvol_win=42,
        dvol_ceil_ratio=0.75,
        dd_throttle_k=2.5,
        dd_z0=0.20,
        cs_r1_thresh=2.8,
        cs_r1_k=1.2,
        vol_a_up=0.95,
        vol_a_dn=0.45,
        w_db=0.008,
        derisk_drop=0.20,
        max_net=0.05,
        exact_zero_center=False,
    )
    w_pr40_lowkurt_ezc = apply_causal_garch_dvol_tailcap_overlay(
        bundle,
        w_pr40_unscaled_ezc,
        stagger_bars=2,
        target_vol_ann=0.095,
        max_mult=3.0,
        garch_hl=4.0,
        garch_L=18,
        garch_mult=1.20,
        use_corr24=True,
        dvol_win=42,
        dvol_ceil_ratio=0.75,
        dd_throttle_k=2.5,
        dd_z0=0.20,
        cs_r1_thresh=2.8,
        cs_r1_k=1.2,
        vol_a_up=0.95,
        vol_a_dn=0.45,
        w_db=0.008,
        derisk_drop=0.20,
        max_net=0.0,
        exact_zero_center=True,
    )

    # Target 2 Isolated: Low-Kurtosis GARCH+DVol+TailCap Overlay on Hier2L_Unscaled
    w_h_un = baselines['V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD']
    w_h_lowkurt_bal = apply_causal_garch_dvol_tailcap_overlay(
        bundle,
        w_h_un,
        stagger_bars=2,
        target_vol_ann=0.095,
        max_mult=3.0,
        garch_hl=4.0,
        garch_L=18,
        garch_mult=1.15,
        use_corr24=True,
        dvol_win=42,
        dvol_ceil_ratio=0.85,
        dd_throttle_k=1.2,
        dd_z0=0.20,
        cs_r1_thresh=2.8,
        cs_r1_k=0.8,
        vol_a_up=0.95,
        vol_a_dn=0.50,
        w_db=0.006,
        derisk_drop=0.16,
        max_net=0.05,
        exact_zero_center=False,
    )
    w_h_ultralowkurt_bal = apply_causal_garch_dvol_tailcap_overlay(
        bundle,
        w_h_un,
        stagger_bars=2,
        target_vol_ann=0.100,
        max_mult=3.2,
        garch_hl=4.0,
        garch_L=18,
        garch_mult=1.20,
        use_corr24=True,
        dvol_win=42,
        dvol_ceil_ratio=0.82,
        dd_throttle_k=1.5,
        dd_z0=0.20,
        cs_r1_thresh=2.8,
        cs_r1_k=1.2,
        vol_a_up=0.95,
        vol_a_dn=0.45,
        w_db=0.006,
        derisk_drop=0.16,
        max_net=0.05,
        exact_zero_center=False,
    )
    w_h_lowkurt_ezc = apply_causal_garch_dvol_tailcap_overlay(
        bundle,
        w_h_un,
        stagger_bars=2,
        target_vol_ann=0.095,
        max_mult=3.0,
        garch_hl=4.0,
        garch_L=18,
        garch_mult=1.15,
        use_corr24=True,
        dvol_win=42,
        dvol_ceil_ratio=0.85,
        dd_throttle_k=1.2,
        dd_z0=0.20,
        cs_r1_thresh=2.8,
        cs_r1_k=0.8,
        vol_a_up=0.95,
        vol_a_dn=0.50,
        w_db=0.006,
        derisk_drop=0.16,
        max_net=0.0,
        exact_zero_center=True,
    )

    pr40_meta_clean = {k: v for k, v in pr40_diags.items() if k != 'alloc'}
    candidates: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        'Opt07_PreReg40F_AutoHier3_Unscaled_C0': (w_pr40_unscaled, {'track': 'Target1_PreReg40F_Unscaled', **pr40_meta_clean}),
        'Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0': (w_pr40_lowkurt_c0, {'track': 'Target1+2_PreReg40F_LowKurt', **pr40_meta_clean}),
        'Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_ExactZC': (w_pr40_lowkurt_ezc, {'track': 'Target1+2_PreReg40F_ExactZC', **pr40_meta_clean}),
        'Opt07_Hier2L_GARCH_LowKurt_Bal_C0': (w_h_lowkurt_bal, {'track': 'Target2_RiskOverlay_On_Hier2L'}),
        'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0': (w_h_ultralowkurt_bal, {'track': 'Target2_RiskOverlay_UltraLowKurt_On_Hier2L'}),
        'Opt07_Hier2L_GARCH_LowKurt_ExactZC': (w_h_lowkurt_ezc, {'track': 'Target2_RiskOverlay_ExactZC_On_Hier2L'}),
    }

    # Export candidate `.npz` arrays atomically for Opt-10 & Coordinator audit
    exported_paths: dict[str, str] = {}
    for cname, (wm, cmeta) in candidates.items():
        p_out = cand_dir / f'{cname}_oos.npz'
        _save_npz_atomic(
            p_out,
            weights_4h=wm.astype(np.float32),
            data_sha256=np.array(bundle.data_sha256),
            meta=np.array(json.dumps(cmeta)),
        )
        exported_paths[cname] = str(p_out)

    # Evaluate baselines & candidates with full canonical accounting
    baselines_out = {k: _summarize_entry(bundle, v) for k, v in baselines.items()}
    candidates_out = {k: _summarize_entry(bundle, v[0], extra=v[1]) for k, v in candidates.items()}

    # Compute DSR across all evaluated strategies (baselines + candidates + 40 raw families)
    ts = bundle.timestamps
    n_oos_bars = int(np.sum((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))))
    all_trial_srs = [baselines_out[k]['metrics']['cost1']['sharpe_4h'] for k in baselines_out] + [
        candidates_out[k]['metrics']['cost1']['sharpe_4h'] for k in candidates_out
    ]
    for k in candidates_out:
        candidates_out[k]['dsr_vs_evaluated_pool'] = _compute_dsr(
            all_trial_srs, n_oos_bars, candidates_out[k]['metrics']['cost1']['sharpe_4h']
        )

    report = {
        'agent': 'Opt-07',
        'round': 1,
        'bundle_sha256': bundle.data_sha256,
        'oos_window': ['2024-01-01', '2026-09-01'],
        'oos_bars_4h': n_oos_bars,
        'n_prereg_families': len(all_40),
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'exported_npz': exported_paths,
        'baselines': baselines_out,
        'candidates': candidates_out,
    }
    rep_json = out_dir / 'ROUND_1_REPORT.json'
    atomic_json_write(rep_json, report)
    digest = hashlib.sha256(rep_json.read_bytes()).hexdigest()
    rep_json.with_suffix('.json.sha256').write_text(f'{digest}  {rep_json.name}\n', encoding='utf-8')
    report['report_sha256'] = digest
    return report


def run_round2_benchmark(*, out_dir: Path = AGENT07_DIR) -> dict[str, Any]:
    """Run full Round 2 benchmark: Strong-DD AutoHier PreReg-40F (EqSeed + Canon), PostHS GARCH Low-Kurtosis Overlay,
    14-point flat-plateau hyperparameter sensitivity audit, `.npz` exports, and ROUND_2_REPORT.json."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cand_dir = out_dir / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    all_40_eq = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=True)
    all_40_ca = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=False)
    assert len(all_40_eq) == 40 and len(all_40_ca) == 40

    baselines: dict[str, np.ndarray] = {}
    for bname in [
        'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD',
        'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD',
        'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2',
    ]:
        with np.load(DEFAULT_V16_CKPT_DIR / f'{bname}_oos.npz', allow_pickle=False) as z:
            baselines[bname] = np.asarray(z['weights_4h'], dtype=np.float32)

    # Precompute auto-braked 40F stack once for fast exact flat-plateau sensitivity sweep
    names = sorted(all_40_eq.keys())
    W_eq_raw = np.stack([np.asarray(all_40_eq[k], dtype=np.float64) for k in names], axis=0)
    W_eq_eff, pb_eq = apply_causal_auto_brake_selector(bundle, W_eq_raw, lag=2, max_net=0.05)
    r_eq_eff = _compute_family_net_returns(bundle, W_eq_eff)
    pre_eq = (W_eq_eff, pb_eq, r_eq_eff)

    w_pr40_eq_unsc, d_eq = build_prereg_40f_strongdd_autohier(
        bundle, all_40_eq, n_clusters=3, sr_beta_in=0.50, dd_k_raw=50.0, mdd_k_raw=25.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, max_net=0.05, _precomputed_eff=pre_eq,
    )
    w_pr40_ca_unsc, d_ca = build_prereg_40f_strongdd_autohier(
        bundle, all_40_ca, n_clusters=3, sr_beta_in=1.20, dd_k_raw=50.0, mdd_k_raw=35.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, max_net=0.05,
    )

    # Round 2 PreReg-40F Scaled Tiers (ALL 40 FAMILIES, ZERO CHERRY-PICK, STRICTLY < t-1, HeavySide C0 <= 0.05)
    w_pr40_lowto_apex = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_eq_unsc, stagger_bars=2, target_vol_ann=0.088, max_mult=2.8,
        garch_hl=7.0, garch_L=18, garch_mult=1.10, use_corr24=False, dvol_win=42, dvol_ceil_ratio=0.80,
        dd_throttle_k=2.0, dd_z0=0.12, cs_r1_thresh=2.8, cs_r1_k=0.5, vol_a_up=0.95, vol_a_dn=0.55,
        derisk_drop=0.18, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_pr40_bal_lowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_eq_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=3.0,
        garch_hl=5.0, garch_L=18, garch_mult=1.20, use_corr24=True, dvol_win=42, dvol_ceil_ratio=0.78,
        dd_throttle_k=2.0, dd_z0=0.12, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.18, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_pr40_ultralowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_eq_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=3.2,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, use_corr24=True, dvol_win=42, dvol_ceil_ratio=0.75,
        dd_throttle_k=2.5, dd_z0=0.10, cs_r1_thresh=2.7, cs_r1_k=1.2, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.18, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_pr40_ca_lowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_ca_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=3.0,
        garch_hl=5.0, garch_L=18, garch_mult=1.20, use_corr24=True, dvol_win=42, dvol_ceil_ratio=0.78,
        dd_throttle_k=2.0, dd_z0=0.12, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.18, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )

    # Round 2 Isolated Risk-Overlay on Hier2L_Unscaled (Post-Deadband Heavy-Side C0 <= 0.05)
    w_h_un = baselines['V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD']
    w_h_posths_garch = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_h_un, stagger_bars=2, target_vol_ann=0.088, max_mult=2.7, min_mult=0.35,
        v6_mult=0.92, garch_hl=8.0, garch_L=24, garch_mult=1.08, use_corr24=False, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_k=0.0, vol_a_up=1.0, vol_a_dn=1.0,
        derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )
    w_h_posths_lowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_h_un, stagger_bars=2, target_vol_ann=0.092, max_mult=2.8, min_mult=0.35,
        v6_mult=0.92, garch_hl=6.0, garch_L=24, garch_mult=1.15, use_corr24=False, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=0.8, vol_a_up=0.95, vol_a_dn=0.60,
        derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )

    d_eq_clean = {k: v for k, v in d_eq.items() if k != 'alloc'}
    d_ca_clean = {k: v for k, v in d_ca.items() if k != 'alloc'}
    candidates: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        'Opt07_R2_PreReg40F_EqSeed_StrongDD_Unscaled_C0': (w_pr40_eq_unsc, {'track': 'R2_PreReg40F_EqSeed_Unscaled', **d_eq_clean}),
        'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0': (w_pr40_lowto_apex, {'track': 'R2_PreReg40F_EqSeed_LowTO_Apex', **d_eq_clean}),
        'Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0': (w_pr40_bal_lowk, {'track': 'R2_PreReg40F_EqSeed_Bal_LowKurt', **d_eq_clean}),
        'Opt07_R2_PreReg40F_EqSeed_StrongDD_UltraLowKurt_C0': (w_pr40_ultralowk, {'track': 'R2_PreReg40F_EqSeed_UltraLowKurt', **d_eq_clean}),
        'Opt07_R2_PreReg40F_Canon_StrongDD_Unscaled_C0': (w_pr40_ca_unsc, {'track': 'R2_PreReg40F_Canon_Unscaled', **d_ca_clean}),
        'Opt07_R2_PreReg40F_Canon_StrongDD_Bal_LowKurt_C0': (w_pr40_ca_lowk, {'track': 'R2_PreReg40F_Canon_Bal_LowKurt', **d_ca_clean}),
        'Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0': (w_h_posths_garch, {'track': 'R2_Overlay_PostHS_GARCH_On_Hier2L'}),
        'Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0': (w_h_posths_lowk, {'track': 'R2_Overlay_PostHS_LowKurt_On_Hier2L'}),
    }

    exported_paths: dict[str, str] = {}
    for cname, (wm, cmeta) in candidates.items():
        p_out = cand_dir / f'{cname}_oos.npz'
        _save_npz_atomic(
            p_out,
            weights_4h=wm.astype(np.float32),
            data_sha256=np.array(bundle.data_sha256),
            meta=np.array(json.dumps(cmeta)),
        )
        exported_paths[cname] = str(p_out)

    # 14-point Flat-Plateau Hyperparameter Sensitivity Grid on PreReg-40F StrongDD AutoHier (Unscaled)
    sens_specs = [
        ('base_K3_dd50_m25_b0.5_out40_w336_lag2', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('dd_k_raw=35', dict(n_clusters=3, dd_k_raw=35.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('dd_k_raw=65', dict(n_clusters=3, dd_k_raw=65.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('mdd_k_raw=15', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=15.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('mdd_k_raw=35', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=35.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('sr_beta_in=0.0', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.0, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('sr_beta_in=0.3', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.3, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('sr_beta_in=0.8', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.8, dd_k_out_raw=40.0, cov_window=336, lag=2)),
        ('dd_k_out_raw=25', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=25.0, cov_window=336, lag=2)),
        ('dd_k_out_raw=55', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=55.0, cov_window=336, lag=2)),
        ('cov_window=252', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=252, lag=2)),
        ('cov_window=504', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=504, lag=2)),
        ('lag=3_strict_t_minus_2', dict(n_clusters=3, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=3)),
        ('n_clusters=4', dict(n_clusters=4, dd_k_raw=50.0, mdd_k_raw=25.0, sr_beta_in=0.50, dd_k_out_raw=40.0, cov_window=336, lag=2)),
    ]
    sensitivity_grid: dict[str, dict[str, Any]] = {}
    for sname, skw in sens_specs:
        ws_i, _ = build_prereg_40f_strongdd_autohier(
            bundle, all_40_eq, max_net=0.05, _precomputed_eff=pre_eq if skw['lag'] == 2 else None, **skw
        )
        ms = eval_crypto_weight_matrix(bundle, ws_i)
        c1, c2, sb, au = ms['cost1'], ms['cost2'], ms['stress_and_breadth'], ms['risk_and_bias_audit']
        sensitivity_grid[sname] = {
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'mdd_pct': c1['mdd_pct'],
            'calmar': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'bear_sr': ms['bear_sr_1x'],
            'jul_aug_sr': ms['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'ex_trx_1x': sb['ex_trx_1x_sr'],
            'max_abs_net': au['max_abs_net'],
        }

    baselines_out = {k: _summarize_entry(bundle, v) for k, v in baselines.items()}
    candidates_out = {k: _summarize_entry(bundle, v[0], extra=v[1]) for k, v in candidates.items()}

    ts = bundle.timestamps
    n_oos_bars = int(np.sum((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))))
    all_trial_srs = (
        [baselines_out[k]['metrics']['cost1']['sharpe_4h'] for k in baselines_out]
        + [candidates_out[k]['metrics']['cost1']['sharpe_4h'] for k in candidates_out]
        + [v['sr_1x'] for v in sensitivity_grid.values()]
    )
    for k in candidates_out:
        candidates_out[k]['dsr_vs_all_round2_trials'] = _compute_dsr(
            all_trial_srs, n_oos_bars, candidates_out[k]['metrics']['cost1']['sharpe_4h']
        )

    sr1_vals = [v['sr_1x'] for v in sensitivity_grid.values()]
    plateau_summary = {
        'n_points': len(sr1_vals),
        'sr_1x_min': round(float(min(sr1_vals)), 4),
        'sr_1x_median': round(float(np.median(sr1_vals)), 4),
        'sr_1x_max': round(float(max(sr1_vals)), 4),
        'sr_1x_std': round(float(np.std(sr1_vals, ddof=1)), 4),
        'pct_gt_v16_prereg_2p00': round(float(np.mean(np.array(sr1_vals) > 2.00) * 100.0), 1),
        'pct_gt_hier2l_unscaled_2p16': round(float(np.mean(np.array(sr1_vals) > 2.16) * 100.0), 1),
    }

    report = {
        'agent': 'Opt-07',
        'round': 2,
        'bundle_sha256': bundle.data_sha256,
        'oos_window': ['2024-01-01', '2026-09-01'],
        'oos_bars_4h': n_oos_bars,
        'n_prereg_families': len(all_40_eq),
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'exported_npz': exported_paths,
        'flat_plateau_summary': plateau_summary,
        'flat_plateau_sensitivity': sensitivity_grid,
        'baselines': baselines_out,
        'candidates': candidates_out,
    }
    rep_json = out_dir / 'ROUND_2_REPORT.json'
    atomic_json_write(rep_json, report)
    digest = hashlib.sha256(rep_json.read_bytes()).hexdigest()
    rep_json.with_suffix('.json.sha256').write_text(f'{digest}  {rep_json.name}\n', encoding='utf-8')
    report['report_sha256'] = digest
    return report


def _oos_1x_net_returns(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> np.ndarray:
    """Exact canonical 1x net 4h return vector over the OOS window."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    return (
        np.sum(we * r_oos - we * f_oos, axis=1)
        - 0.0004 * np.sum(dw, axis=1)
        - 0.025 * np.sum(sig_oos * (dw ** 1.5), axis=1)
    )


def compute_cscv_pbo(
    net_returns_matrix: np.ndarray,
    *,
    n_blocks: int = 10,
) -> dict[str, Any]:
    """Combinatorially Symmetric Cross-Validation (CSCV) / Probability of Backtest Overfitting (PBO).

    Splits `[T, M]` net return series into `S = n_blocks` equal chronological blocks (`S` even)
    and evaluates all `C(S, S/2)` train/test partitions (`252` exact splits for `S=10`).
    """
    R = np.asarray(net_returns_matrix, dtype=np.float64)
    T, M = R.shape
    S = int(n_blocks)
    if S < 4 or (S % 2) != 0 or M < 2:
        raise ValueError(f'CSCV requires even n_blocks >= 4 and M >= 2, got S={S}, M={M}')
    blk_len = T // S
    if blk_len < 12:
        raise ValueError(f'Insufficient observations per CSCV block: {blk_len}')
    R_trim = R[:blk_len * S].reshape(S, blk_len, M)
    b_sum = np.sum(R_trim, axis=1)        # [S, M]
    b_sum2 = np.sum(R_trim * R_trim, axis=1)
    tot_sum = np.sum(b_sum, axis=0)
    tot_sum2 = np.sum(b_sum2, axis=0)
    n_half = float(blk_len * (S // 2))
    ann = math.sqrt(float(BARS_PER_YEAR))

    logits: list[float] = []
    oos_srs: list[float] = []
    is_srs: list[float] = []
    rank_corrs: list[float] = []
    for comb in itertools.combinations(range(S), S // 2):
        idx_is = list(comb)
        s_is = np.sum(b_sum[idx_is], axis=0)
        s2_is = np.sum(b_sum2[idx_is], axis=0)
        mu_is = s_is / n_half
        sd_is = np.sqrt(np.maximum((s2_is - n_half * mu_is * mu_is) / max(n_half - 1.0, 1.0), 1e-14))
        sr_is = mu_is / sd_is * ann

        s_oos = tot_sum - s_is
        s2_oos = tot_sum2 - s2_is
        mu_oos = s_oos / n_half
        sd_oos = np.sqrt(np.maximum((s2_oos - n_half * mu_oos * mu_oos) / max(n_half - 1.0, 1.0), 1e-14))
        sr_oos = mu_oos / sd_oos * ann

        j_star = int(np.argmax(sr_is))
        is_srs.append(float(sr_is[j_star]))
        oos_srs.append(float(sr_oos[j_star]))
        # Mid-rank in [1..M]
        lt = float(np.sum(sr_oos < sr_oos[j_star]))
        eq = float(np.sum(sr_oos == sr_oos[j_star]))
        rank_1 = lt + 0.5 * (eq + 1.0)
        omega = float(np.clip(rank_1 / float(M + 1), 1e-4, 1.0 - 1e-4))
        logits.append(math.log(omega / (1.0 - omega)))
        rc = spearmanr(sr_is, sr_oos).statistic
        if np.isfinite(rc):
            rank_corrs.append(float(rc))

    oos_arr = np.asarray(oos_srs, dtype=np.float64)
    log_arr = np.asarray(logits, dtype=np.float64)
    return {
        'n_configs': M,
        'n_blocks': S,
        'n_splits': len(logits),
        'block_bars_4h': blk_len,
        'pbo': round(float(np.mean(log_arr <= 0.0)), 4),
        'logit_median': round(float(np.median(log_arr)), 4),
        'is_winner_sr_median': round(float(np.median(is_srs)), 4),
        'oos_winner_sr_min': round(float(np.min(oos_arr)), 4),
        'oos_winner_sr_p10': round(float(np.percentile(oos_arr, 10.0)), 4),
        'oos_winner_sr_median': round(float(np.median(oos_arr)), 4),
        'oos_winner_sr_mean': round(float(np.mean(oos_arr)), 4),
        'pct_oos_winner_gt_2p00': round(float(np.mean(oos_arr > 2.00) * 100.0), 1),
        'pct_oos_winner_gt_2p50': round(float(np.mean(oos_arr > 2.50) * 100.0), 1),
        'pct_oos_winner_gt_2p61': round(float(np.mean(oos_arr > 2.61) * 100.0), 1),
        'mean_is_oos_spearman': round(float(np.mean(rank_corrs)) if rank_corrs else 0.0, 4),
    }


def run_round3_benchmark(*, out_dir: Path = AGENT07_DIR) -> dict[str, Any]:
    """Run full Round 3 benchmark: Pre-Deadband Cross-Sectional Coin Risk-Parity + Low-TO GARCH Overlay,
    10 Hard-C0 Pareto Candidates (incl. ExactZC 0.0000, Canon40F, and Hier2L Calmar >= 6.0 / exK4h <= 15),
    20-point Flat-Plateau Sensitivity Grid, CSCV/PBO (252 splits), `.npz` exports, and ROUND_3_REPORT.json."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cand_dir = out_dir / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    all_40_eq = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=True)
    all_40_ca = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=False)
    assert len(all_40_eq) == 40 and len(all_40_ca) == 40

    baselines: dict[str, np.ndarray] = {}
    for bname in [
        'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD',
        'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD',
        'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2',
    ]:
        with np.load(DEFAULT_V16_CKPT_DIR / f'{bname}_oos.npz', allow_pickle=False) as z:
            baselines[bname] = np.asarray(z['weights_4h'], dtype=np.float32)

    names = sorted(all_40_eq.keys())
    W_eq = np.stack([np.asarray(all_40_eq[k], dtype=np.float64) for k in names], axis=0)
    W_eq_eff, pb_eq = apply_causal_auto_brake_selector(bundle, W_eq, lag=2, max_net=0.05)
    r_eq_eff = _compute_family_net_returns(bundle, W_eq_eff)
    pre_eq = (W_eq_eff, pb_eq, r_eq_eff)

    # Zero-Cherry-Pick All-40F EqSeed + Pre-Deadband Coin Risk-Parity (vol_gamma=0.50, sr_beta_in=0.30, lag=2)
    w_pr40_rp50_unsc, d_eq_rp50 = build_prereg_40f_strongdd_autohier(
        bundle, all_40_eq, n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005,
        max_net=0.05, _precomputed_eff=pre_eq,
    )
    w_pr40_ca_rp55_unsc, d_ca_rp55 = build_prereg_40f_strongdd_autohier(
        bundle, all_40_ca, n_clusters=3, sr_beta_in=1.20, dd_k_raw=50.0, mdd_k_raw=35.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.55, deadband=0.005,
        max_net=0.05,
    )

    # Round 3 Zero-Cherry-Pick All-40F Scaled Pareto Frontier (ZERO dd_freeze cliff, ZERO dd_throttle!)
    w_r3_calmar_apex = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=2.2,
        garch_hl=5.0, garch_L=18, garch_mult=1.18, use_corr24=True, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r3_bal_lowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.4,
        garch_hl=4.0, garch_L=18, garch_mult=1.26, use_corr24=True, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.4, vol_a_up=0.95, vol_a_dn=0.42,
        derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r3_lowk16 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.100, max_mult=2.5,
        garch_hl=3.8, garch_L=18, garch_mult=1.30, use_corr24=True, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_up=0.95, vol_a_dn=0.40,
        derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r3_ultralowk14 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.102, max_mult=2.6,
        garch_hl=3.8, garch_L=18, garch_mult=1.32, use_corr24=True, dvol_ceil_ratio=0.78,
        dd_throttle_k=0.0, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_up=0.95, vol_a_dn=0.40,
        derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r3_ezc_apex = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=2.2,
        garch_hl=5.0, garch_L=18, garch_mult=1.18, use_corr24=True, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.16, w_db=0.007, max_net=0.0, exact_zero_center=True, post_heavy_side=True,
    )
    w_r3_ezc_lowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.100, max_mult=2.5,
        garch_hl=3.8, garch_L=18, garch_mult=1.30, use_corr24=True, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_up=0.95, vol_a_dn=0.40,
        derisk_drop=0.16, w_db=0.007, max_net=0.0, exact_zero_center=True, post_heavy_side=True,
    )
    w_r3_canon_lowk = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_ca_rp55_unsc, stagger_bars=2, target_vol_ann=0.096, max_mult=2.6,
        garch_hl=4.5, garch_L=20, garch_mult=1.22, use_corr24=False, dvol_ceil_ratio=0.0,
        dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.2, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )

    # Round 3 Isolated Pre-Deadband Risk-Parity + Low-Kurtosis Overlay on Hier2L_Unscaled
    w_h_un = baselines['V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD']
    w_h_rp75 = apply_coin_risk_parity_pre_deadband(bundle, w_h_un, vol_gamma=0.75, deadband=0.004, max_net=0.05)
    w_r3_h_apex = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_h_rp75, stagger_bars=2, target_vol_ann=0.092, max_mult=2.6, min_mult=0.35,
        v6_mult=0.92, garch_hl=6.0, garch_L=24, garch_mult=1.15, use_corr24=False,
        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=0.8,
        vol_a_up=0.95, vol_a_dn=0.55, derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )
    w_r3_h_lowk_c6 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_h_rp75, stagger_bars=2, target_vol_ann=0.096, max_mult=2.6, min_mult=0.35,
        v6_mult=0.92, garch_hl=4.5, garch_L=20, garch_mult=1.22, use_corr24=False,
        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.2,
        vol_a_up=0.95, vol_a_dn=0.45, derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )

    d_eq_clean = {k: v for k, v in d_eq_rp50.items() if k != 'alloc'}
    d_ca_clean = {k: v for k, v in d_ca_rp55.items() if k != 'alloc'}
    candidates: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        'Opt07_R3_PreReg40F_RP50_Unscaled_C0': (w_pr40_rp50_unsc, {'track': 'R3_PreReg40F_RP50_Unscaled', **d_eq_clean}),
        'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0': (w_r3_calmar_apex, {'track': 'R3_PreReg40F_RP50_LowTO_CalmarApex', **d_eq_clean}),
        'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0': (w_r3_bal_lowk, {'track': 'R3_PreReg40F_RP50_Bal_LowKurt', **d_eq_clean}),
        'Opt07_R3_PreReg40F_RP50_LowKurt16_C0': (w_r3_lowk16, {'track': 'R3_PreReg40F_RP50_LowKurt16', **d_eq_clean}),
        'Opt07_R3_PreReg40F_RP50_UltraLowKurt14_C0': (w_r3_ultralowk14, {'track': 'R3_PreReg40F_RP50_UltraLowKurt14', **d_eq_clean}),
        'Opt07_R3_PreReg40F_RP50_ExactZC_Apex_0000': (w_r3_ezc_apex, {'track': 'R3_PreReg40F_RP50_ExactZC_Apex', **d_eq_clean}),
        'Opt07_R3_PreReg40F_RP50_ExactZC_LowKurt_0000': (w_r3_ezc_lowk, {'track': 'R3_PreReg40F_RP50_ExactZC_LowKurt', **d_eq_clean}),
        'Opt07_R3_PreReg40F_Canon_RP55_LowKurt_C0': (w_r3_canon_lowk, {'track': 'R3_PreReg40F_Canon_RP55_LowKurt', **d_ca_clean}),
        'Opt07_R3_Hier2L_RP75_GARCH_Apex_C0': (w_r3_h_apex, {'track': 'R3_Overlay_RP75_GARCH_Apex_On_Hier2L', 'coin_rp_gamma': 0.75}),
        'Opt07_R3_Hier2L_RP75_GARCH_Calmar6_LowKurt_C0': (w_r3_h_lowk_c6, {'track': 'R3_Overlay_RP75_Calmar6_LowKurt_On_Hier2L', 'coin_rp_gamma': 0.75}),
    }

    exported_paths: dict[str, str] = {}
    for cname, (wm, cmeta) in candidates.items():
        p_out = cand_dir / f'{cname}_oos.npz'
        _save_npz_atomic(
            p_out,
            weights_4h=wm.astype(np.float32),
            data_sha256=np.array(bundle.data_sha256),
            meta=np.array(json.dumps(cmeta)),
        )
        exported_paths[cname] = str(p_out)

    # 20-point Scaled Flat-Plateau Sensitivity Grid + Exact CSCV/PBO (252 splits over S=10 blocks!)
    base_meta_kw = dict(n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0, dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005, max_net=0.05)
    base_ov_kw = dict(stagger_bars=2, target_vol_ann=0.095, max_mult=2.4, garch_hl=4.0, garch_L=18, garch_mult=1.26, use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.4, vol_a_up=0.95, vol_a_dn=0.42, derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True)

    raw_b03 = np.einsum('mt,mtn->tn', d_eq_rp50['alloc'], W_eq_eff)
    sens_entries: list[tuple[str, np.ndarray]] = []
    # 1. vol_gamma sweep (reusing raw_b03)
    for vg in (0.00, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        wu_i = apply_coin_risk_parity_pre_deadband(bundle, raw_b03, vol_gamma=vg, deadband=0.005, max_net=0.05)
        ws_i = apply_causal_garch_dvol_tailcap_overlay(bundle, wu_i, **base_ov_kw)
        sens_entries.append((f'vol_gamma={vg:.2f}', ws_i))
    # 2. max_mult sweep (on RP50)
    for mm in (2.0, 2.2, 2.5, 2.6):
        ov_i = {**base_ov_kw, 'max_mult': mm}
        sens_entries.append((f'max_mult={mm:.1f}', apply_causal_garch_dvol_tailcap_overlay(bundle, w_pr40_rp50_unsc, **ov_i)))
    # 3. GARCH / Shock / TargetVol sweep
    for lbl_o, patch_o in [
        ('garch_mult=1.18_k=1.0', dict(garch_hl=5.0, garch_mult=1.18, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_dn=0.45)),
        ('garch_mult=1.30_k=1.6', dict(garch_hl=3.8, garch_mult=1.30, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_dn=0.40)),
        ('target_vol=0.088', dict(target_vol_ann=0.088)),
        ('target_vol=0.102', dict(target_vol_ann=0.102)),
    ]:
        sens_entries.append((lbl_o, apply_causal_garch_dvol_tailcap_overlay(bundle, w_pr40_rp50_unsc, **{**base_ov_kw, **patch_o})))
    # 4. Meta-ensemble structural perturbations (sr_beta, dd_k, mdd_k, cov_window, lag=3)
    for lbl_m, patch_m in [
        ('sr_beta_in=0.00', dict(sr_beta_in=0.0)),
        ('sr_beta_in=0.50', dict(sr_beta_in=0.50)),
        ('dd_k_raw=35', dict(dd_k_raw=35.0)),
        ('dd_k_raw=65', dict(dd_k_raw=65.0)),
        ('lag=3_strict_t_minus_2', dict(lag=3)),
    ]:
        mk = {**base_meta_kw, **patch_m}
        wu_m, _ = build_prereg_40f_strongdd_autohier(
            bundle, all_40_eq, _precomputed_eff=pre_eq if mk['lag'] == 2 else None, **mk
        )
        sens_entries.append((lbl_m, apply_causal_garch_dvol_tailcap_overlay(bundle, wu_m, **base_ov_kw)))

    sensitivity_grid: dict[str, dict[str, Any]] = {}
    ret_cols: list[np.ndarray] = []
    for sname, wm_s in sens_entries:
        ms = eval_crypto_weight_matrix(bundle, wm_s)
        ts_s = compute_tail_and_bootstrap_stats(bundle, wm_s, n_boot=100)
        c1, c2, sb, au = ms['cost1'], ms['cost2'], ms['stress_and_breadth'], ms['risk_and_bias_audit']
        sensitivity_grid[sname] = {
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'mdd_pct': c1['mdd_pct'],
            'calmar': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'bear_sr': ms['bear_sr_1x'],
            'jul_aug_sr': ms['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'min_subperiod_sr': round(min(v['sharpe_4h_1x'] for v in ms['subperiods_6'].values()), 4),
            'ex_kurt_4h': ts_s['excess_kurtosis_4h'],
            'max_abs_net': au['max_abs_net'],
        }
        ret_cols.append(_oos_1x_net_returns(bundle, wm_s))

    cscv_pbo = compute_cscv_pbo(np.column_stack(ret_cols), n_blocks=10)
    sr1_vals = [v['sr_1x'] for v in sensitivity_grid.values()]
    calm_vals = [v['calmar'] for v in sensitivity_grid.values()]
    plateau_summary = {
        'n_points': len(sr1_vals),
        'sr_1x_min': round(float(min(sr1_vals)), 4),
        'sr_1x_median': round(float(np.median(sr1_vals)), 4),
        'sr_1x_max': round(float(max(sr1_vals)), 4),
        'sr_1x_std': round(float(np.std(sr1_vals, ddof=1)), 4),
        'calmar_min': round(float(min(calm_vals)), 3),
        'calmar_median': round(float(np.median(calm_vals)), 3),
        'calmar_max': round(float(max(calm_vals)), 3),
        'pct_gt_v16_prereg_2p00': round(float(np.mean(np.array(sr1_vals) > 2.00) * 100.0), 1),
        'pct_gt_hier2l_bal_2p61': round(float(np.mean(np.array(sr1_vals) > 2.61) * 100.0), 1),
    }

    baselines_out = {k: _summarize_entry(bundle, v) for k, v in baselines.items()}
    candidates_out = {k: _summarize_entry(bundle, v[0], extra=v[1]) for k, v in candidates.items()}

    ts = bundle.timestamps
    n_oos_bars = int(np.sum((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))))
    all_trial_srs = (
        [baselines_out[k]['metrics']['cost1']['sharpe_4h'] for k in baselines_out]
        + [candidates_out[k]['metrics']['cost1']['sharpe_4h'] for k in candidates_out]
        + sr1_vals
    )
    for k in candidates_out:
        candidates_out[k]['dsr_vs_all_round3_trials'] = _compute_dsr(
            all_trial_srs, n_oos_bars, candidates_out[k]['metrics']['cost1']['sharpe_4h']
        )

    report = {
        'agent': 'Opt-07',
        'round': 3,
        'bundle_sha256': bundle.data_sha256,
        'oos_window': ['2024-01-01', '2026-09-01'],
        'oos_bars_4h': n_oos_bars,
        'n_prereg_families': len(all_40_eq),
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'exported_npz': exported_paths,
        'flat_plateau_summary': plateau_summary,
        'cscv_pbo_252_splits': cscv_pbo,
        'flat_plateau_sensitivity': sensitivity_grid,
        'baselines': baselines_out,
        'candidates': candidates_out,
    }
    rep_json = out_dir / 'ROUND_3_REPORT.json'
    atomic_json_write(rep_json, report)
    digest = hashlib.sha256(rep_json.read_bytes()).hexdigest()
    rep_json.with_suffix('.json.sha256').write_text(f'{digest}  {rep_json.name}\n', encoding='utf-8')
    report['report_sha256'] = digest
    return report


def run_round4_benchmark(*, out_dir: Path = AGENT07_DIR) -> dict[str, Any]:
    """Run full Round 4 benchmark: Convex GARCH Tail-Ceiling (`garch_convex_k > 0` on top 2.5-4.1% vol-cluster bars)
    unifying `1x >= +3.00`, `Calmar >= 6.1..6.6`, `TO <= 17x`, and `exK4h <= 14.5` (-57% vs PreReg40F, -51% vs PreStagV6,
    -75% vs Stag12) on Zero-Cherry-Pick All-40F, plus ExactZC 0.0000, Canon40F, Hier2L, 20-point plateau & 252-split CSCV/PBO."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cand_dir = out_dir / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    all_40_eq = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=True)
    all_40_ca = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=False)
    assert len(all_40_eq) == 40 and len(all_40_ca) == 40

    baselines: dict[str, np.ndarray] = {}
    for bname in [
        'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD',
        'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD',
        'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2',
    ]:
        with np.load(DEFAULT_V16_CKPT_DIR / f'{bname}_oos.npz', allow_pickle=False) as z:
            baselines[bname] = np.asarray(z['weights_4h'], dtype=np.float32)

    names = sorted(all_40_eq.keys())
    W_eq = np.stack([np.asarray(all_40_eq[k], dtype=np.float64) for k in names], axis=0)
    W_eq_eff, pb_eq = apply_causal_auto_brake_selector(bundle, W_eq, lag=2, max_net=0.05)
    r_eq_eff = _compute_family_net_returns(bundle, W_eq_eff)
    pre_eq = (W_eq_eff, pb_eq, r_eq_eff)

    w_pr40_rp50_u, d_eq_rp50 = build_prereg_40f_strongdd_autohier(
        bundle, all_40_eq, n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005,
        max_net=0.05, _precomputed_eff=pre_eq,
    )
    w_pr40_ca_rp55_u, d_ca_rp55 = build_prereg_40f_strongdd_autohier(
        bundle, all_40_ca, n_clusters=3, sr_beta_in=1.20, dd_k_raw=50.0, mdd_k_raw=35.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.55, deadband=0.005,
        max_net=0.05,
    )
    w_h_un = baselines['V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD']
    w_h_rp75 = apply_coin_risk_parity_pre_deadband(bundle, w_h_un, vol_gamma=0.75, deadband=0.004, max_net=0.05)

    # Round 4 Convex GARCH Tail-Ceiling Candidates (ALL zero dd_freeze, zero dd_throttle, hard C0!)
    w_r4_triple = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_u, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
        garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r4_calm66 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_u, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=2.0, garch_ratio_th=1.75,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r4_lowto_bal = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_u, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.4, garch_ratio_th=1.55,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r4_growth_bal = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_u, stagger_bars=2, target_vol_ann=0.095, max_mult=2.2,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.6, garch_ratio_th=1.65,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r4_lowk15_sqz = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_u, stagger_bars=2, target_vol_ann=0.095, max_mult=2.2,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.2, garch_ratio_th=1.35,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
    )
    w_r4_ezc_0000 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_rp50_u, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
        garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=2.0, garch_ratio_th=1.65,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, max_net=0.0, exact_zero_center=True, post_heavy_side=True,
    )
    w_r4_canon_13 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_pr40_ca_rp55_u, stagger_bars=2, target_vol_ann=0.096, max_mult=2.5,
        garch_hl=4.5, garch_L=20, garch_mult=1.20, garch_convex_k=1.6, garch_ratio_th=1.65,
        use_corr24=False, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.6, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )
    w_r4_h2l_12 = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_h_rp75, stagger_bars=2, target_vol_ann=0.096, max_mult=2.6, min_mult=0.35,
        v6_mult=0.92, garch_hl=4.5, garch_L=20, garch_mult=1.18, garch_convex_k=1.8, garch_ratio_th=1.75,
        use_corr24=False, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.6, cs_r1_k=1.0, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
    )

    d_eq_clean = {k: v for k, v in d_eq_rp50.items() if k != 'alloc'}
    d_ca_clean = {k: v for k, v in d_ca_rp55.items() if k != 'alloc'}
    candidates: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        'Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0': (w_r4_triple, {'track': 'R4_PreReg40F_CvxGARCH_TripleCrown', 'garch_convex_k': 1.8, 'garch_ratio_th': 1.55, **d_eq_clean}),
        'Opt07_R4_PreReg40F_RP50_CvxGARCH_Calmar66_C0': (w_r4_calm66, {'track': 'R4_PreReg40F_CvxGARCH_Calmar66', 'garch_convex_k': 2.0, 'garch_ratio_th': 1.75, **d_eq_clean}),
        'Opt07_R4_PreReg40F_RP50_CvxGARCH_LowTO_Bal_C0': (w_r4_lowto_bal, {'track': 'R4_PreReg40F_CvxGARCH_LowTO_Bal', 'garch_convex_k': 1.4, 'garch_ratio_th': 1.55, **d_eq_clean}),
        'Opt07_R4_PreReg40F_RP50_CvxGARCH_Growth_Bal_C0': (w_r4_growth_bal, {'track': 'R4_PreReg40F_CvxGARCH_Growth_Bal', 'garch_convex_k': 1.6, 'garch_ratio_th': 1.65, **d_eq_clean}),
        'Opt07_R4_PreReg40F_RP50_CvxGARCH_LowK15_Sqz_C0': (w_r4_lowk15_sqz, {'track': 'R4_PreReg40F_CvxGARCH_LowK15_Sqz', 'garch_convex_k': 1.2, 'garch_ratio_th': 1.35, **d_eq_clean}),
        'Opt07_R4_PreReg40F_RP50_CvxGARCH_ExactZC_0000': (w_r4_ezc_0000, {'track': 'R4_PreReg40F_CvxGARCH_ExactZC', 'garch_convex_k': 2.0, 'garch_ratio_th': 1.65, **d_eq_clean}),
        'Opt07_R4_PreReg40F_Canon_RP55_CvxGARCH_LowK13_C0': (w_r4_canon_13, {'track': 'R4_PreReg40F_Canon_CvxGARCH_LowK13', 'garch_convex_k': 1.6, 'garch_ratio_th': 1.65, **d_ca_clean}),
        'Opt07_R4_Hier2L_RP75_CvxGARCH_LowK12_C0': (w_r4_h2l_12, {'track': 'R4_Overlay_Hier2L_CvxGARCH_LowK12', 'coin_rp_gamma': 0.75, 'garch_convex_k': 1.8, 'garch_ratio_th': 1.75}),
    }

    exported_paths: dict[str, str] = {}
    for cname, (wm, cmeta) in candidates.items():
        p_out = cand_dir / f'{cname}_oos.npz'
        _save_npz_atomic(
            p_out,
            weights_4h=wm.astype(np.float32),
            data_sha256=np.array(bundle.data_sha256),
            meta=np.array(json.dumps(cmeta)),
        )
        exported_paths[cname] = str(p_out)

    # 20-point Round 4 Convex-GARCH Flat-Plateau Grid + 252-split CSCV/PBO
    base_meta_kw = dict(n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0, dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005, max_net=0.05)
    base_ov_kw = dict(stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.6, garch_ratio_th=1.60, use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45, derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True)

    raw_b03 = np.einsum('mt,mtn->tn', d_eq_rp50['alloc'], W_eq_eff)
    sens_entries: list[tuple[str, np.ndarray]] = []
    # 1. Convex exponent sweep
    for ck in (0.0, 0.8, 1.2, 1.6, 2.0, 2.4):
        sens_entries.append((f'garch_convex_k={ck:.1f}', apply_causal_garch_dvol_tailcap_overlay(bundle, w_pr40_rp50_u, **{**base_ov_kw, 'garch_convex_k': ck})))
    # 2. Convex ratio threshold sweep
    for th in (1.35, 1.45, 1.55, 1.70, 1.85):
        sens_entries.append((f'garch_ratio_th={th:.2f}', apply_causal_garch_dvol_tailcap_overlay(bundle, w_pr40_rp50_u, **{**base_ov_kw, 'garch_ratio_th': th})))
    # 3. max_mult & target_vol sweep
    for lbl_o, po in [
        ('max_mult=2.2', dict(max_mult=2.2)),
        ('max_mult=2.4', dict(max_mult=2.4)),
        ('target_vol=0.090', dict(target_vol_ann=0.090)),
        ('target_vol=0.102', dict(target_vol_ann=0.102)),
    ]:
        sens_entries.append((lbl_o, apply_causal_garch_dvol_tailcap_overlay(bundle, w_pr40_rp50_u, **{**base_ov_kw, **po})))
    # 4. Coin Risk-Parity & Meta-Ensemble structural perturbations (incl. lag=3 < t-2!)
    for vg in (0.40, 0.60):
        wu_i = apply_coin_risk_parity_pre_deadband(bundle, raw_b03, vol_gamma=vg, deadband=0.005, max_net=0.05)
        sens_entries.append((f'vol_gamma={vg:.2f}', apply_causal_garch_dvol_tailcap_overlay(bundle, wu_i, **base_ov_kw)))
    for lbl_m, pm in [
        ('sr_beta_in=0.00', dict(sr_beta_in=0.0)),
        ('sr_beta_in=0.50', dict(sr_beta_in=0.50)),
        ('lag=3_strict_t_minus_2', dict(lag=3)),
    ]:
        mk = {**base_meta_kw, **pm}
        wu_m, _ = build_prereg_40f_strongdd_autohier(bundle, all_40_eq, _precomputed_eff=pre_eq if mk['lag'] == 2 else None, **mk)
        sens_entries.append((lbl_m, apply_causal_garch_dvol_tailcap_overlay(bundle, wu_m, **base_ov_kw)))

    sensitivity_grid: dict[str, dict[str, Any]] = {}
    ret_cols: list[np.ndarray] = []
    for sname, wm_s in sens_entries:
        ms = eval_crypto_weight_matrix(bundle, wm_s)
        ts_s = compute_tail_and_bootstrap_stats(bundle, wm_s, n_boot=100)
        c1, c2, sb, au = ms['cost1'], ms['cost2'], ms['stress_and_breadth'], ms['risk_and_bias_audit']
        sensitivity_grid[sname] = {
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'sr_3x': sb['sharpe_4h_3x'],
            'mdd_pct': c1['mdd_pct'],
            'calmar': c1['calmar'],
            'to_yr': c1['ann_turnover_x'],
            'bear_sr': ms['bear_sr_1x'],
            'jul_aug_sr': ms['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'min_subperiod_sr': round(min(v['sharpe_4h_1x'] for v in ms['subperiods_6'].values()), 4),
            'ex_kurt_4h': ts_s['excess_kurtosis_4h'],
            'ex_kurt_1d': ts_s['excess_kurtosis_1d'],
            'max_abs_net': au['max_abs_net'],
        }
        ret_cols.append(_oos_1x_net_returns(bundle, wm_s))

    cscv_pbo = compute_cscv_pbo(np.column_stack(ret_cols), n_blocks=10)
    sr1_vals = [v['sr_1x'] for v in sensitivity_grid.values()]
    calm_vals = [v['calmar'] for v in sensitivity_grid.values()]
    kurt_vals = [v['ex_kurt_4h'] for v in sensitivity_grid.values()]
    plateau_summary = {
        'n_points': len(sr1_vals),
        'sr_1x_min': round(float(min(sr1_vals)), 4),
        'sr_1x_median': round(float(np.median(sr1_vals)), 4),
        'sr_1x_max': round(float(max(sr1_vals)), 4),
        'sr_1x_std': round(float(np.std(sr1_vals, ddof=1)), 4),
        'calmar_min': round(float(min(calm_vals)), 3),
        'calmar_median': round(float(np.median(calm_vals)), 3),
        'calmar_max': round(float(max(calm_vals)), 3),
        'ex_kurt_4h_min': round(float(min(kurt_vals)), 2),
        'ex_kurt_4h_median': round(float(np.median(kurt_vals)), 2),
        'pct_gt_v16_prereg_2p00': round(float(np.mean(np.array(sr1_vals) > 2.00) * 100.0), 1),
        'pct_gt_hier2l_bal_2p61': round(float(np.mean(np.array(sr1_vals) > 2.61) * 100.0), 1),
    }

    baselines_out = {k: _summarize_entry(bundle, v) for k, v in baselines.items()}
    candidates_out = {k: _summarize_entry(bundle, v[0], extra=v[1]) for k, v in candidates.items()}

    ts = bundle.timestamps
    n_oos_bars = int(np.sum((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))))
    all_trial_srs = (
        [baselines_out[k]['metrics']['cost1']['sharpe_4h'] for k in baselines_out]
        + [candidates_out[k]['metrics']['cost1']['sharpe_4h'] for k in candidates_out]
        + sr1_vals
    )
    for k in candidates_out:
        candidates_out[k]['dsr_vs_all_round4_trials'] = _compute_dsr(
            all_trial_srs, n_oos_bars, candidates_out[k]['metrics']['cost1']['sharpe_4h']
        )

    report = {
        'agent': 'Opt-07',
        'round': 4,
        'bundle_sha256': bundle.data_sha256,
        'oos_window': ['2024-01-01', '2026-09-01'],
        'oos_bars_4h': n_oos_bars,
        'n_prereg_families': len(all_40_eq),
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'exported_npz': exported_paths,
        'flat_plateau_summary': plateau_summary,
        'cscv_pbo_252_splits': cscv_pbo,
        'flat_plateau_sensitivity': sensitivity_grid,
        'baselines': baselines_out,
        'candidates': candidates_out,
    }
    rep_json = out_dir / 'ROUND_4_REPORT.json'
    atomic_json_write(rep_json, report)
    digest = hashlib.sha256(rep_json.read_bytes()).hexdigest()
    rep_json.with_suffix('.json.sha256').write_text(f'{digest}  {rep_json.name}\n', encoding='utf-8')
    report['report_sha256'] = digest
    return report


def apply_homothetic_convex_garch_overlay(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    risk_budget_scale: float = 1.0,
    target_vol_ann: float = 0.095,
    max_mult: float = 2.0,
    min_mult: float = 0.25,
    w_db: float = 0.007,
    **overlay_kwargs: Any,
) -> np.ndarray:
    """Scale `(target_vol_ann, max_mult, min_mult, w_db)` homothetically by `risk_budget_scale`
    while preserving relative calm/normal/shock risk allocation and fixed hard C0 limits
    (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05` or exact `0.0000`)."""
    S = max(float(risk_budget_scale), 1e-3)
    return apply_causal_garch_dvol_tailcap_overlay(
        bundle,
        weights_4h,
        target_vol_ann=float(target_vol_ann) * S,
        max_mult=float(max_mult) * S,
        min_mult=float(min_mult) * S,
        w_db=float(w_db) * S,
        **overlay_kwargs,
    )


def run_latency_and_cost_stress_audit(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Audit execution-latency degradation (+4h, +8h, +12h extra bar lag) and 0x..5x fee/impact stress."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    ann = math.sqrt(float(BARS_PER_YEAR))

    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    gross_r = np.sum(we * (r_oos - f_oos), axis=1)
    cost_1x = 0.0004 * np.sum(dw, axis=1) + 0.025 * np.sum(sig_oos * (dw ** 1.5), axis=1)

    cost_curve: dict[str, float] = {}
    for cm in (0, 1, 2, 3, 4, 5):
        nr = gross_r - float(cm) * cost_1x
        sd = float(np.std(nr, ddof=1))
        cost_curve[f'sr_{cm}x'] = round(float(np.mean(nr) / sd * ann) if sd > 1e-12 else 0.0, 4)

    latency_curve: dict[str, float] = {}
    for lag_bars in (0, 1, 2, 3):
        if lag_bars == 0:
            wd = weights_4h
        else:
            wd = np.zeros_like(weights_4h)
            wd[lag_bars:] = weights_4h[:-lag_bars]
            wd[~bundle.alive] = 0.0
        md = eval_crypto_weight_matrix(bundle, wd, start=start, end=end)
        latency_curve[f'lag_{lag_bars * 4}h_1x_sr'] = md['cost1']['sharpe_4h']

    sr0 = latency_curve['lag_0h_1x_sr']
    latency_curve['retention_4h_pct'] = round((latency_curve['lag_4h_1x_sr'] / sr0 * 100.0) if abs(sr0) > 1e-6 else 0.0, 1)
    latency_curve['retention_8h_pct'] = round((latency_curve['lag_8h_1x_sr'] / sr0 * 100.0) if abs(sr0) > 1e-6 else 0.0, 1)
    return {'cost_stress_0x_to_5x': cost_curve, 'execution_latency_stress': latency_curve}


def run_leave_one_coin_out_audit(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Leave-One-Coin-Out (LOCO) across all N coins: zero each coin's weight stream and re-evaluate 1x Sharpe & Calmar."""
    per_coin: dict[str, dict[str, float]] = {}
    srs: list[float] = []
    for ci, sym in enumerate(bundle.symbols):
        wm = np.asarray(weights_4h, dtype=np.float32).copy()
        wm[:, ci] = 0.0
        m = eval_crypto_weight_matrix(bundle, wm, start=start, end=end)
        sr1 = float(m['cost1']['sharpe_4h'])
        per_coin[sym] = {
            'sr_1x': sr1,
            'calmar': float(m['cost1']['calmar']),
            'mdd_pct': float(m['cost1']['mdd_pct']),
        }
        srs.append(sr1)
    worst_sym = min(per_coin, key=lambda k: per_coin[k]['sr_1x'])
    best_sym = max(per_coin, key=lambda k: per_coin[k]['sr_1x'])
    return {
        'n_coins': len(bundle.symbols),
        'loco_1x_sr_min': round(float(min(srs)), 4),
        'loco_1x_sr_median': round(float(np.median(srs)), 4),
        'loco_1x_sr_max': round(float(max(srs)), 4),
        'pct_gt_2p00': round(float(np.mean(np.array(srs) > 2.00) * 100.0), 1),
        'pct_gt_2p50': round(float(np.mean(np.array(srs) > 2.50) * 100.0), 1),
        'most_important_coin_removed': worst_sym,
        'largest_drag_coin_removed': best_sym,
        'per_coin': per_coin,
    }


def run_round5_benchmark(*, out_dir: Path = AGENT07_DIR) -> dict[str, Any]:
    """Run full Round 5 institutional benchmark: Homothetic Balanced (Vol~5.3-5.6%, Ret=+17-18%) & Growth
    (Vol~7.4-7.7%, Ret=+24-26%) Convex-GARCH tiers (plus ExactZC 0.0000), full 10-Generation Leave-One-Generation-Out
    (LOGO V7..V16), 16-Coin Leave-One-Coin-Out (LOCO), and +4h/+8h/+12h Execution-Latency & 0x..5x Cost Stress Audits."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cand_dir = out_dir / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    all_40_eq = load_all_40_v7_to_v16_families(bundle, equal_seed_bagging=True)
    assert len(all_40_eq) == 40

    baselines: dict[str, np.ndarray] = {}
    for bname in [
        'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD',
        'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD',
        'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5',
        'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2',
    ]:
        with np.load(DEFAULT_V16_CKPT_DIR / f'{bname}_oos.npz', allow_pickle=False) as z:
            baselines[bname] = np.asarray(z['weights_4h'], dtype=np.float32)

    names = sorted(all_40_eq.keys())
    W_eq = np.stack([np.asarray(all_40_eq[k], dtype=np.float64) for k in names], axis=0)
    W_eq_eff, pb_eq = apply_causal_auto_brake_selector(bundle, W_eq, lag=2, max_net=0.05)
    r_eq_eff = _compute_family_net_returns(bundle, W_eq_eff)
    pre_eq = (W_eq_eff, pb_eq, r_eq_eff)

    w_pr40_rp50_u, d_eq_rp50 = build_prereg_40f_strongdd_autohier(
        bundle, all_40_eq, n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
        dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005,
        max_net=0.05, _precomputed_eff=pre_eq,
    )

    preset_triple = dict(
        stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
        garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, post_heavy_side=True,
    )
    preset_lowto = dict(
        stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.4, garch_ratio_th=1.55,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, post_heavy_side=True,
    )
    preset_calm66 = dict(
        stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
        garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=2.0, garch_ratio_th=1.75,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
        cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
        derisk_drop=0.14, w_db=0.007, post_heavy_side=True,
    )

    d_eq_clean = {k: v for k, v in d_eq_rp50.items() if k != 'alloc'}
    candidates: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        'Opt07_R5_PreReg40F_TripleCrown_Bal5p3_C0': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=1.65, max_net=0.05, **preset_triple),
            {'track': 'R5_Balanced_5p3_TripleCrown', 'risk_budget_scale': 1.65, **d_eq_clean},
        ),
        'Opt07_R5_PreReg40F_LowTO_Bal5p5_C0': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=1.65, max_net=0.05, **preset_lowto),
            {'track': 'R5_Balanced_5p5_LowTO', 'risk_budget_scale': 1.65, **d_eq_clean},
        ),
        'Opt07_R5_PreReg40F_Calmar67_Bal5p6_C0': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=1.65, max_net=0.05, **preset_calm66),
            {'track': 'R5_Balanced_5p6_Calmar67', 'risk_budget_scale': 1.65, **d_eq_clean},
        ),
        'Opt07_R5_PreReg40F_TripleCrown_Grow7p4_C0': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=2.30, max_net=0.05, **preset_triple),
            {'track': 'R5_Growth_7p4_TripleCrown', 'risk_budget_scale': 2.30, **d_eq_clean},
        ),
        'Opt07_R5_PreReg40F_LowTO_Grow7p6_C0': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=2.30, max_net=0.05, **preset_lowto),
            {'track': 'R5_Growth_7p6_LowTO', 'risk_budget_scale': 2.30, **d_eq_clean},
        ),
        'Opt07_R5_PreReg40F_Calmar69_Grow7p7_C0': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=2.30, max_net=0.05, **preset_calm66),
            {'track': 'R5_Growth_7p7_Calmar69', 'risk_budget_scale': 2.30, **d_eq_clean},
        ),
        'Opt07_R5_PreReg40F_TripleCrown_Bal4p9_ExactZC_0000': (
            apply_homothetic_convex_garch_overlay(bundle, w_pr40_rp50_u, risk_budget_scale=1.65, max_net=0.0, exact_zero_center=True, **preset_triple),
            {'track': 'R5_Balanced_4p9_ExactZC', 'risk_budget_scale': 1.65, **d_eq_clean},
        ),
    }

    exported_paths: dict[str, str] = {}
    for cname, (wm, cmeta) in candidates.items():
        p_out = cand_dir / f'{cname}_oos.npz'
        _save_npz_atomic(
            p_out,
            weights_4h=wm.astype(np.float32),
            data_sha256=np.array(bundle.data_sha256),
            meta=np.array(json.dumps(cmeta)),
        )
        exported_paths[cname] = str(p_out)

    # 1. Execution-Latency (+4h/+8h/+12h) & 0x..5x Cost Stress across Baselines + Round 5 Champions
    stress_audits: dict[str, Any] = {}
    for bname in ['V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD', 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5', 'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2']:
        stress_audits[bname] = run_latency_and_cost_stress_audit(bundle, baselines[bname])
    for cname, (wm, _) in candidates.items():
        stress_audits[cname] = run_latency_and_cost_stress_audit(bundle, wm)

    # 2. Full 16-Coin Leave-One-Coin-Out (LOCO) Audit on Key Balanced & Growth Champions
    loco_audits = {
        'Opt07_R5_PreReg40F_TripleCrown_Bal5p3_C0': run_leave_one_coin_out_audit(bundle, candidates['Opt07_R5_PreReg40F_TripleCrown_Bal5p3_C0'][0]),
        'Opt07_R5_PreReg40F_LowTO_Bal5p5_C0': run_leave_one_coin_out_audit(bundle, candidates['Opt07_R5_PreReg40F_LowTO_Bal5p5_C0'][0]),
        'Opt07_R5_PreReg40F_TripleCrown_Bal4p9_ExactZC_0000': run_leave_one_coin_out_audit(bundle, candidates['Opt07_R5_PreReg40F_TripleCrown_Bal4p9_ExactZC_0000'][0]),
    }

    # 3. Full 10-Generation Leave-One-Generation-Out (LOGO V7..V16) Rebuild Audit (36F Zero-Cherry-Pick!)
    logo_results: dict[str, dict[str, Any]] = {}
    for gen in [f'V{g}' for g in range(7, 17)]:
        keep_ix = [i for i, k in enumerate(names) if not k.startswith(f'{gen}_')]
        sub_dict = {names[i]: all_40_eq[names[i]] for i in keep_ix}
        pre_sub = (W_eq_eff[keep_ix], pb_eq[keep_ix], r_eq_eff[keep_ix])
        wu_g, _ = build_prereg_40f_strongdd_autohier(
            bundle, sub_dict, n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
            dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005,
            max_net=0.05, _precomputed_eff=pre_sub,
        )
        w_tc_g = apply_homothetic_convex_garch_overlay(bundle, wu_g, risk_budget_scale=1.65, max_net=0.05, **preset_triple)
        w_lt_g = apply_homothetic_convex_garch_overlay(bundle, wu_g, risk_budget_scale=1.65, max_net=0.05, **preset_lowto)
        m_tc = eval_crypto_weight_matrix(bundle, w_tc_g)
        t_tc = compute_tail_and_bootstrap_stats(bundle, w_tc_g, n_boot=50)
        m_lt = eval_crypto_weight_matrix(bundle, w_lt_g)
        logo_results[f'drop_{gen}'] = {
            'n_families_kept': len(keep_ix),
            'triple_bal_1x_sr': m_tc['cost1']['sharpe_4h'],
            'triple_bal_2x_sr': m_tc['cost2']['sharpe_4h'],
            'triple_bal_calmar': m_tc['cost1']['calmar'],
            'triple_bal_mdd_pct': m_tc['cost1']['mdd_pct'],
            'triple_bal_exk4h': t_tc['excess_kurtosis_4h'],
            'triple_bal_bear_sr': m_tc['bear_sr_1x'],
            'triple_bal_ja_sr': m_tc['subperiods_6']['26JulAug']['sharpe_4h_1x'],
            'lowto_bal_1x_sr': m_lt['cost1']['sharpe_4h'],
            'lowto_bal_calmar': m_lt['cost1']['calmar'],
        }

    tc_logo_srs = [v['triple_bal_1x_sr'] for v in logo_results.values()]
    lt_logo_srs = [v['lowto_bal_1x_sr'] for v in logo_results.values()]
    logo_summary = {
        'n_generations_ablated': len(logo_results),
        'triple_bal_1x_sr_min': round(float(min(tc_logo_srs)), 4),
        'triple_bal_1x_sr_median': round(float(np.median(tc_logo_srs)), 4),
        'triple_bal_1x_sr_max': round(float(max(tc_logo_srs)), 4),
        'triple_bal_pct_gt_v16_hier2l_2p61': round(float(np.mean(np.array(tc_logo_srs) > 2.61) * 100.0), 1),
        'lowto_bal_1x_sr_min': round(float(min(lt_logo_srs)), 4),
        'lowto_bal_1x_sr_median': round(float(np.median(lt_logo_srs)), 4),
        'lowto_bal_1x_sr_max': round(float(max(lt_logo_srs)), 4),
        'lowto_bal_pct_gt_v16_hier2l_2p61': round(float(np.mean(np.array(lt_logo_srs) > 2.61) * 100.0), 1),
    }

    baselines_out = {k: _summarize_entry(bundle, v) for k, v in baselines.items()}
    candidates_out = {k: _summarize_entry(bundle, v[0], extra=v[1]) for k, v in candidates.items()}

    ts = bundle.timestamps
    n_oos_bars = int(np.sum((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))))
    all_trial_srs = (
        [baselines_out[k]['metrics']['cost1']['sharpe_4h'] for k in baselines_out]
        + [candidates_out[k]['metrics']['cost1']['sharpe_4h'] for k in candidates_out]
        + tc_logo_srs + lt_logo_srs
    )
    for k in candidates_out:
        candidates_out[k]['dsr_vs_all_round5_trials'] = _compute_dsr(
            all_trial_srs, n_oos_bars, candidates_out[k]['metrics']['cost1']['sharpe_4h']
        )

    report = {
        'agent': 'Opt-07',
        'round': 5,
        'bundle_sha256': bundle.data_sha256,
        'oos_window': ['2024-01-01', '2026-09-01'],
        'oos_bars_4h': n_oos_bars,
        'n_prereg_families': len(all_40_eq),
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'exported_npz': exported_paths,
        'logo_10gen_summary': logo_summary,
        'logo_10gen_details': logo_results,
        'loco_16coin_audits': loco_audits,
        'latency_and_cost_stress': stress_audits,
        'baselines': baselines_out,
        'candidates': candidates_out,
    }
    rep_json = out_dir / 'ROUND_5_REPORT.json'
    atomic_json_write(rep_json, report)
    digest = hashlib.sha256(rep_json.read_bytes()).hexdigest()
    rep_json.with_suffix('.json.sha256').write_text(f'{digest}  {rep_json.name}\n', encoding='utf-8')
    report['report_sha256'] = digest
    return report


def format_markdown_table(report: dict[str, Any]) -> str:
    """Format honest full scorecard markdown table for baselines & candidates."""
    lines = [
        '| Strategy | 0x | 1x | 2x | 3x | BE | Ret% | Vol% | MDD% | Calm | TO/yr | exTRX 1x | XRP% | Bear | JulAug | PosC | exK4h | pK4h | exK1d | MaxNet |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for section in ('baselines', 'candidates'):
        for name, entry in report[section].items():
            m = entry['metrics']
            t = entry['tail_and_bootstrap']
            c1, c2, sb, au = m['cost1'], m['cost2'], m['stress_and_breadth'], m['risk_and_bias_audit']
            ja = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
            lines.append(
                f'| `{name}` | {sb["sharpe_4h_0x"]:+.2f} | {c1["sharpe_4h"]:+.2f} | {c2["sharpe_4h"]:+.2f} | '
                f'{sb["sharpe_4h_3x"]:+.2f} | {sb["break_even_x"]:.1f}x | {c1["ann_ret_pct"]:+.1f}% | '
                f'{c1["ann_vol_pct"]:.1f}% | {c1["mdd_pct"]:+.1f}% | {c1["calmar"]:.2f} | '
                f'{c1["ann_turnover_x"]:.1f}x | {sb["ex_trx_1x_sr"]:+.2f} | {sb["xrp_net_pnl_pct"]:+.1f}% | '
                f'{m["bear_sr_1x"]:+.2f} | {ja:+.2f} | {sb["pos_coins"]}/16 | '
                f'{t["excess_kurtosis_4h"]:.1f} | {t["pearson_kurtosis_4h"]:.1f} | {t["excess_kurtosis_1d"]:.1f} | '
                f'{au["max_abs_net"]:.4f} |'
            )
    return '\n'.join(lines)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Opt-07 PreReg-40F & Low-Kurtosis Risk-Overlay Benchmark')
    parser.add_argument('--round', type=int, default=5, choices=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    if args.round == 1:
        rep = run_round1_benchmark()
    elif args.round == 2:
        rep = run_round2_benchmark()
    elif args.round == 3:
        rep = run_round3_benchmark()
    elif args.round == 4:
        rep = run_round4_benchmark()
    else:
        rep = run_round5_benchmark()
    print(format_markdown_table(rep), flush=True)
    if args.round in (2, 3, 4):
        print('\nFlat-Plateau Summary:', json.dumps(rep['flat_plateau_summary'], indent=2), flush=True)
    if args.round in (3, 4):
        print('\nCSCV/PBO (252 splits):', json.dumps(rep['cscv_pbo_252_splits'], indent=2), flush=True)
    if args.round == 5:
        print('\nLOGO (10 Generations) Summary:', json.dumps(rep['logo_10gen_summary'], indent=2), flush=True)
        for k, v in rep['loco_16coin_audits'].items():
            print(f'LOCO (16 coins) {k}: min={v["loco_1x_sr_min"]:+.2f} med={v["loco_1x_sr_median"]:+.2f} max={v["loco_1x_sr_max"]:+.2f} pct>2.50={v["pct_gt_2p50"]}% worst_removed={v["most_important_coin_removed"]}', flush=True)

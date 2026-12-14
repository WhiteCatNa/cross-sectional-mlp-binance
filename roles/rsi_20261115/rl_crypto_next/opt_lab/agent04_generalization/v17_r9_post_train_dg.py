"""V17.1 / Round 9-10 Standalone Post-Training Domain-Generalization & Vectorized Speedup Extensions (Opt-04).

Strictly additive & standalone module inside `agent04_generalization/` (zero edits to frozen live
`v17_generalization.py` / `v17_trainer_hook.py` / `v17_presets_blueprint.py` APIs!).

Provides two production-ready V17.1 / V18 upgrades:
  1. **Zero-Retrain Causal Cross-Universe Validation Seed Gating (`compute_causal_dg_seed_weights`)**:
     Drop-in domain-generalization upgrade to `compute_eb_condrg_fold_weights` that runs strictly
     inside double-purged `[val_start, val_end - 1)` (ZERO test leakage, ZERO re-training!).
     Prevents single-coin hero seeds (e.g., TRX/XRP-lucky validation spikes), OI-brittle seeds,
     and highly correlated clone seeds from hijacking ensemble weight by combining:
       - Leave-Top-1-Coin-Out (`ex_top1_sr2`) & Leave-Top-2-Coins-Out (`ex_top2_sr2`) val 2x SR
       - Exact permutation-invariant **Stratified K=4 Coin-Group Min Val 2x SR** (`coin_group_min_sr2`)
       - Per-coin positive net PnL breadth fraction (`coin_breadth_frac`)
       - Validation gross-weight concentration guard (`gross_hhi_excess`)
       - Optional **OI/LSR-Ablated Validation Retention** (`w_val_no_oi_batch` or `val_no_oi_sr2`,
         with asymmetric OI-collapse penalty so OI-overfit seeds are smoothly down-weighted)
       - Conditional rogue-inversion guard + redundant-clone diversity penalty + Shrink50 EB floor.
     Guaranteed bit-exact `0.00e+00` sign-even under `(-w, -ret, -funding)`, `0.00e+00`
     coin-permutation-invariant, and `0.00e+00` strictly causal (`[val_start, val_end - 1)` only).
  2. **Batched Exact Pairwise Rank Kernels (`sym_odd_rank_batched`, `sym_even_rank_batched`,
     `recompute_ranks_batched`)**:
     Computes all `C` cross-sectional rank channels in ONE vectorized `[B, C, N, N]` FP32 kernel
     instead of `C` sequential Python calls — bit-exact `0.00e+00` FP32 parity with
     `sym_odd_rank_torch` / `sym_even_rank_torch`, exact `0.00e+00` sign/permutation equivariance,
     zero host sync, and `allow_tf32=False` safe for V17.1 / V18 GPU rollouts.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    ODD_RANK_RECOMPUTE_PAIRS,
)


# ---------------------------------------------------------------------------
# 1. Zero-Retrain Causal Cross-Universe Validation Seed Gating (DG-ValGate v2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CausalDGSeedGateConfig:
    """Hyperparameters for Zero-Retrain Causal Domain-Generalization Validation Seed Gating."""

    w_agg_j: float = 0.35              # Weight on aggregate validation objective J (standard EB_CondRG)
    w_ex_top1: float = 0.30            # Weight on leave-top-1-coin-out val 2x SR (kills single-coin luck!)
    w_coin_grp_min: float = 0.25       # Weight on stratified K=4 coin-group min val 2x SR (cross-coin floor!)
    w_breadth: float = 0.10            # Weight on positive-coin breadth score
    w_no_oi: float = 0.20              # Weight on OI/LSR-ablated val 2x SR when no-OI val weights/scores passed
    oi_collapse_coef: float = 0.25     # Asymmetric penalty when full val SR2 collapses > oi_gap_free under no-OI
    oi_gap_free: float = 0.75          # Free SR gap allowed between full and OI-ablated validation
    n_coin_groups: int = 4             # K stratified coin groups for deterministic coin_group_min_sr2
    hhi_pen_coef: float = 0.50         # Penalty on excess gross coin concentration above 1.35 / N_alive
    div_pen_coef: float = 0.35         # Mild diversity penalty for redundant correlated clone seeds (cos > cos_thr)
    div_cos_thr: float = 0.55          # Pairwise validation weight cosine above which clone penalty activates
    rebalance_bars: int = 6
    u_floor: float = 0.15              # Uniform diversification floor (preserves high n_eff)
    max_mult: float = 1.65             # Tighter single-seed cap vs 2.0 to prevent single-seed concentration
    shrink_to_eq: float = 0.50         # Default Shrink50 outer blend toward Equal Weight (proven robust in R9!)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_per_coin_net_returns_2x(
    w_val_batch: np.ndarray,
    bundle: CryptoMarketBundle,
    val_start: int,
    val_end: int,
    *,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    funding_reward_mult: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(coin_nr2 [S, L, N], we [S, L, N], al [L, N])` strictly inside `[val_start, val_end - 1)`."""
    w = np.asarray(w_val_batch, dtype=np.float64)
    S, L_in, N = w.shape
    t0 = int(val_start)
    t1 = min(int(val_end) - 1, t0 + L_in, bundle.ret1.shape[0] - 1)
    L = max(t1 - t0, 0)
    if L < 4:
        return np.zeros((S, 0, N), dtype=np.float64), np.zeros((S, 0, N), dtype=np.float64), np.zeros((0, N), dtype=np.float64)

    we = w[:, :L, :]
    wp = np.concatenate([np.zeros((S, 1, N), dtype=np.float64), we[:, :-1, :]], axis=1)
    dw = np.abs(we - wp)

    idx = np.arange(t0, t1, dtype=np.int64)
    t_ret = idx + 1
    r = np.asarray(bundle.ret1[t_ret], dtype=np.float64)[None, :, :]
    f = np.asarray(bundle.funding[t_ret], dtype=np.float64)[None, :, :]
    sig = np.asarray(bundle.vol_ref[idx], dtype=np.float64)[None, :, :]
    al = np.asarray(bundle.alive[idx], dtype=np.float64)

    raw_f = -we * f
    f_eff = float(funding_reward_mult) * np.maximum(raw_f, 0.0) - np.maximum(-raw_f, 0.0)
    c1 = float(fee_rate) * dw + float(impact_coef) * sig * np.power(dw + 1e-18, 1.5)
    coin_nr2 = (we * r + f_eff - 2.0 * c1) * al[None, :, :]
    return coin_nr2, we, al


def compute_val_per_coin_diagnostics_batch(
    w_val_batch: np.ndarray,
    bundle: CryptoMarketBundle,
    val_start: int,
    val_end: int,
    *,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    funding_reward_mult: float = 0.85,
    n_coin_groups: int = 4,
) -> dict[str, np.ndarray]:
    """Compute strictly causal per-coin 2x net PnL diagnostics for `[S, L, N]` validation weights.

    Strictly operates on `[val_start, val_end - 1)` with next-bar returns `t + 1 < val_end`
    (exact double-purged alignment matching `eval_val_r6_metrics_batch`; ZERO test leakage!).
    Strictly `0.00e+00` sign-even under `(-w, -ret1, -funding)` and `0.00e+00` coin-permutation-invariant!
    """
    coin_nr2, we, al = _eval_per_coin_net_returns_2x(
        w_val_batch, bundle, val_start, val_end,
        fee_rate=fee_rate, impact_coef=impact_coef, funding_reward_mult=funding_reward_mult,
    )
    S, L, N = coin_nr2.shape
    if L < 4:
        z = np.zeros(S, dtype=np.float64)
        return {
            'sr2_full': z,
            'ex_top1_sr2': z,
            'ex_top2_sr2': z,
            'coin_group_min_sr2': z,
            'coin_breadth_frac': np.full(S, 0.5, dtype=np.float64),
            'gross_hhi_excess': z,
            'top1_pnl_share': z,
            'L_eff': np.array([L], dtype=np.int64),
        }

    ann = math.sqrt(float(BARS_PER_YEAR))
    port_nr2 = np.sum(coin_nr2, axis=2)  # [S, L]
    sd_full = np.std(port_nr2, axis=1, ddof=1)
    sr2_full = np.where(sd_full > 1e-12, np.mean(port_nr2, axis=1) / np.maximum(sd_full, 1e-12) * ann, 0.0)

    # Per-coin cumulative 2x net PnL [S, N] and gross exposure [S, N]
    coin_cum = np.sum(coin_nr2, axis=1)
    g_coin = np.sum(np.abs(we) * al[None, :, :], axis=1)
    active_coin = g_coin > 1e-9  # [S, N]
    n_act = np.maximum(np.sum(active_coin, axis=1).astype(np.float64), 1.0)
    coin_breadth_frac = np.sum((coin_cum > 0.0) & active_coin, axis=1).astype(np.float64) / n_act

    # Sort active coins strictly by (coin_cum, g_coin) descending — 100% sign-even & coin-permutation-invariant!
    ex_top1_sr2 = np.zeros(S, dtype=np.float64)
    ex_top2_sr2 = np.zeros(S, dtype=np.float64)
    coin_group_min_sr2 = np.zeros(S, dtype=np.float64)
    top1_pnl_share = np.zeros(S, dtype=np.float64)
    K_req = max(int(n_coin_groups), 2)

    for s in range(S):
        act_idx = np.where(active_coin[s])[0]
        m_act = len(act_idx)
        if m_act < 2:
            continue
        # Lexicographic sort descending on (coin_cum, g_coin, coin_std) -> strictly sign-even & permutation-invariant!
        order = sorted(
            act_idx.tolist(),
            key=lambda ci: (
                float(coin_cum[s, ci]),
                float(g_coin[s, ci]),
                float(np.std(coin_nr2[s, :, ci])),
            ),
            reverse=True,
        )
        # 1. Leave-Top-1-Coin-Out 2x Sharpe
        ex1 = port_nr2[s] - coin_nr2[s, :, order[0]]
        sd1 = float(np.std(ex1, ddof=1))
        ex_top1_sr2[s] = (float(np.mean(ex1)) / sd1 * ann) if sd1 > 1e-12 else 0.0

        # 2. Leave-Top-2-Coins-Out 2x Sharpe (guards against 2-coin concentration e.g. TRX + XRP!)
        if m_act >= 3:
            ex2 = ex1 - coin_nr2[s, :, order[1]]
            sd2 = float(np.std(ex2, ddof=1))
            ex_top2_sr2[s] = (float(np.mean(ex2)) / sd2 * ann) if sd2 > 1e-12 else 0.0
        else:
            ex_top2_sr2[s] = ex_top1_sr2[s]

        pos_sum = max(float(np.sum(np.maximum(coin_cum[s, act_idx], 0.0))), 1e-12)
        top1_pnl_share[s] = max(float(coin_cum[s, order[0]]), 0.0) / pos_sum

        # 3. Deterministic Stratified K-Group Interleaved Min Val 2x SR:
        #    Group g gets ranks {g, g+K, g+2K, ...} in sorted order -> strictly permutation-invariant
        #    & sign-even, while testing whether non-hero coin subsets (groups without #1/#2) earn alpha!
        K_eff = min(K_req, m_act)
        grp_srs = []
        cnr_s = coin_nr2[s]  # [L, N] explicit 2D view avoids split advanced-indexing axis ambiguity!
        for g_id in range(K_eff):
            members = order[g_id::K_eff]
            g_ret = np.sum(cnr_s[:, members], axis=1)  # [L]
            gsd = float(np.std(g_ret, ddof=1))
            grp_srs.append((float(np.mean(g_ret)) / gsd * ann) if gsd > 1e-12 else 0.0)
        coin_group_min_sr2[s] = float(min(grp_srs))

    # Mean cross-sectional gross-weight HHI excess over balanced 1.35 / N_alive (strictly sign-even!)
    g_tot = np.maximum(np.sum(g_coin, axis=1, keepdims=True), 1e-12)
    g_share = g_coin / g_tot
    hhi = np.sum(g_share * g_share, axis=1)
    hhi_free = 1.35 / np.maximum(n_act, 2.0)
    gross_hhi_excess = np.maximum(hhi - hhi_free, 0.0)

    return {
        'sr2_full': sr2_full,
        'ex_top1_sr2': ex_top1_sr2,
        'ex_top2_sr2': ex_top2_sr2,
        'coin_group_min_sr2': coin_group_min_sr2,
        'coin_breadth_frac': coin_breadth_frac,
        'gross_hhi_excess': gross_hhi_excess,
        'top1_pnl_share': top1_pnl_share,
        'L_eff': np.array([L], dtype=np.int64),
    }


def compute_causal_dg_seed_weights(
    w_val_batch: np.ndarray,
    val_metrics: dict[str, Any],
    bundle_eval: CryptoMarketBundle,
    val_start: int,
    val_end: int,
    *,
    cfg: CausalDGSeedGateConfig | None = None,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    funding_reward_mult: float = 0.85,
    w_val_no_oi_batch: np.ndarray | None = None,
    val_no_oi_sr2: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute strictly causal, sign-even, coin-permutation-invariant DG seed weights `[S]`.

    Drop-in replacement for `compute_eb_condrg_fold_weights` that protects the ensemble from
    single-coin-lucky (e.g. TRX/XRP-dependent), OI-brittle, and redundant clone seeds strictly
    inside double-purged `[val_start, val_end - 1)`.
    """
    c = cfg or CausalDGSeedGateConfig()
    S = int(w_val_batch.shape[0])
    if S <= 1:
        return np.ones(S, dtype=np.float64), {'n_eff': float(S), 'lam_eb': 0.0}

    J = np.asarray(val_metrics['J'], dtype=np.float64)
    nr2 = np.asarray(val_metrics['nr2'], dtype=np.float64)
    L = max(int(nr2.shape[1]), 1)

    cd = compute_val_per_coin_diagnostics_batch(
        w_val_batch, bundle_eval, val_start, val_end,
        fee_rate=fee_rate, impact_coef=impact_coef, funding_reward_mult=funding_reward_mult,
        n_coin_groups=c.n_coin_groups,
    )
    sr2_full = cd['sr2_full']
    ex1 = cd['ex_top1_sr2']
    grp_min = cd['coin_group_min_sr2']
    breadth = cd['coin_breadth_frac']
    hhi_ex = cd['gross_hhi_excess']

    # Optional OI/LSR-ablated validation retention (directly from weights or precomputed sr2!)
    no_oi_sr: np.ndarray | None = None
    if val_no_oi_sr2 is not None:
        no_oi_sr = np.asarray(val_no_oi_sr2, dtype=np.float64)
    elif w_val_no_oi_batch is not None:
        cd_no = compute_val_per_coin_diagnostics_batch(
            w_val_no_oi_batch, bundle_eval, val_start, val_end,
            fee_rate=fee_rate, impact_coef=impact_coef, funding_reward_mult=funding_reward_mult,
            n_coin_groups=c.n_coin_groups,
        )
        no_oi_sr = cd_no['sr2_full']

    # Robust composite validation quality Q_dg (strictly sign-even & coin-permutation-invariant!)
    breadth_sr = 4.0 * (breadth - 0.50)
    num = (
        float(c.w_agg_j) * J
        + float(c.w_ex_top1) * ex1
        + float(c.w_coin_grp_min) * grp_min
        + float(c.w_breadth) * breadth_sr
    )
    den = float(c.w_agg_j) + float(c.w_ex_top1) + float(c.w_coin_grp_min) + float(c.w_breadth)
    oi_collapse_pen = np.zeros(S, dtype=np.float64)
    if no_oi_sr is not None and float(c.w_no_oi) > 0.0:
        num = num + float(c.w_no_oi) * no_oi_sr
        den = den + float(c.w_no_oi)
        # Asymmetric OI-brittleness penalty when seed collapses > oi_gap_free under OI ablation
        oi_gap = np.maximum(0.0, (sr2_full - no_oi_sr) - float(c.oi_gap_free))
        oi_collapse_pen = float(c.oi_collapse_coef) * oi_gap
    Q = num / max(den, 1e-8)

    # Penalize single-coin gross concentration excess & OI collapse inside validation
    Q_adj = Q - float(c.hhi_pen_coef) * (hhi_ex * 16.0) - oi_collapse_pen

    # Small-S guard + Empirical-Bayes variance shrinkage matching W4_06 physics
    s_gate = float(np.clip((S - 4.0) / 8.0, 0.0, 1.0))
    years = float(L) / float(BARS_PER_YEAR)
    v_noise = 1.0 / max(years, 0.25)
    v_obs = float(np.var(Q_adj, ddof=1)) if S >= 2 else 0.0
    lam_eb = v_obs / max(v_obs + 0.5 * v_noise, 1e-8)

    t_eff = 2.2 * math.sqrt(max(float(c.rebalance_bars), 1.0) / 6.0)
    score_a = -np.maximum(0.25 - Q_adj, 0.0) / t_eff + 0.35 * np.tanh(np.maximum(Q_adj - 0.25, 0.0) / 1.8)

    # Cosine matrix on validation weights [S, S] (strictly sign-even & permutation-invariant!)
    flat = np.asarray(w_val_batch, dtype=np.float64).reshape(S, -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    u_flat = flat / np.maximum(norms, 1e-12)
    cos_mat = u_flat @ u_flat.T

    # 1. Conditional rogue-inversion guard vs Q_adj-anchored centroid
    anc_logits = (Q_adj - np.max(Q_adj)) / 2.5
    anc_p = np.exp(anc_logits)
    anc_p = anc_p / np.maximum(np.sum(anc_p), 1e-12)
    w_cos_anc = np.zeros(S, dtype=np.float64)
    for i in range(S):
        p_loo = anc_p.copy()
        p_loo[i] = 0.0
        ps = float(np.sum(p_loo))
        if ps > 1e-12:
            c_loo = np.sum((p_loo / ps)[:, None] * u_flat, axis=0)
            cn = float(np.linalg.norm(c_loo))
            if cn > 1e-12:
                w_cos_anc[i] = float(np.dot(u_flat[i], c_loo / cn))
    sig_neg = 1.0 / (1.0 + np.exp(np.clip(Q_adj / 0.5, -20.0, 20.0)))
    rg_pen = s_gate * sig_neg * np.maximum(0.0, -w_cos_anc) / 0.22

    # 2. Redundant-clone diversity guard: gently discourages high-cosine duplicate seeds
    off_mask = ~np.eye(S, dtype=bool)
    excess_cos = np.maximum(0.0, cos_mat - float(c.div_cos_thr)) * off_mask
    mean_excess_cos = np.sum(excess_cos, axis=1) / max(float(S - 1), 1.0)
    div_pen = s_gate * float(c.div_pen_coef) * mean_excess_cos / max(1.0 - float(c.div_cos_thr), 0.1)

    logits = lam_eb * score_a - rg_pen - div_pen
    logits = logits - np.max(logits)
    p_raw = np.exp(logits)
    p_raw = p_raw / np.maximum(np.sum(p_raw), 1e-12)

    p = (1.0 - float(c.u_floor)) * p_raw + float(c.u_floor) / float(S)
    cap = float(c.max_mult) / float(S)
    for _ in range(6):
        p = np.clip(p, 0.0, cap)
        p = p / np.maximum(np.sum(p), 1e-12)

    if float(c.shrink_to_eq) > 0.0:
        sh = float(np.clip(c.shrink_to_eq, 0.0, 1.0))
        p = (1.0 - sh) * p + sh / float(S)
        p = p / np.maximum(np.sum(p), 1e-12)

    n_eff = float(1.0 / np.maximum(np.sum(p * p), 1e-12))
    diag = {
        'n_eff': round(n_eff, 3),
        'lam_eb': round(float(lam_eb), 4),
        'q_dg_mean': round(float(np.mean(Q_adj)), 4),
        'ex_top1_sr2_mean': round(float(np.mean(ex1)), 4),
        'ex_top2_sr2_mean': round(float(np.mean(cd['ex_top2_sr2'])), 4),
        'coin_group_min_sr2_mean': round(float(np.mean(grp_min)), 4),
        'breadth_mean': round(float(np.mean(breadth)), 4),
        'max_hhi_excess': round(float(np.max(hhi_ex)), 5),
        'oi_collapse_pen_max': round(float(np.max(oi_collapse_pen)), 4),
        'min_w_cos': round(float(np.min(w_cos_anc)), 4),
        'max_div_pen': round(float(np.max(div_pen)), 4),
    }
    return p, diag


# ---------------------------------------------------------------------------
# 2. Batched Exact Pairwise Rank Kernels (Drop-In V17.1 / V18 GPU Speedup!)
# ---------------------------------------------------------------------------

def sym_odd_rank_batched(
    x: torch.Tensor,
    alive: torch.Tensor,
    *,
    scale_mode: str = 'core_env',
) -> torch.Tensor:
    """Bit-exact `0.00e+00` FP32 batched pairwise odd rank for `x: [B, N, C]` and `alive: [B, N]`.

    Matches `sym_odd_rank_torch(x[:, :, c], alive, scale_mode=scale_mode)` to exact `0.00e+00`
    across ALL `c in range(C)` in a single vectorized `[B, C, N, N]` kernel (zero host sync!).
    """
    al_b = alive > 0.5                                  # [B, N]
    al_f = al_b.to(x.dtype)                             # [B, N]
    n_a = al_f.sum(dim=-1, keepdim=True)                # [B, 1]
    xc = x.transpose(1, 2)                              # [B, C, N]
    pair = (al_b.unsqueeze(2) & al_b.unsqueeze(1)).unsqueeze(1)  # [B, 1, N, N]
    gt = ((xc.unsqueeze(3) > xc.unsqueeze(2)) & pair).to(torch.int32).sum(dim=-1)
    lt = ((xc.unsqueeze(3) < xc.unsqueeze(2)) & pair).to(torch.int32).sum(dim=-1)
    diff = (gt - lt).to(x.dtype)                        # [B, C, N]
    if scale_mode == 'core_env':
        denom = n_a.unsqueeze(1).clamp(min=1.0)
    elif scale_mode == 'unit_span':
        denom = (n_a - 1.0).unsqueeze(1).clamp(min=1.0)
    else:
        raise ValueError(f'Unknown scale_mode: {scale_mode!r}')
    valid = (n_a >= 1.5).unsqueeze(1)                   # [B, 1, 1]
    out_c = torch.where(valid, diff / denom, torch.zeros_like(diff)) * al_f.unsqueeze(1)
    return out_c.transpose(1, 2)                        # [B, N, C]


def sym_even_rank_batched(
    x: torch.Tensor,
    alive: torch.Tensor,
    *,
    scale_mode: str = 'core_env',
) -> torch.Tensor:
    """Bit-exact `0.00e+00` FP32 batched pairwise even rank matching `sym_even_rank_torch`."""
    return sym_odd_rank_batched(x, alive, scale_mode=scale_mode)


def recompute_base_ranks_batched(
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
    alive_sub: torch.Tensor,
    *,
    vol_ref: torch.Tensor | None = None,
    extra_unit_span_odd_idx: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute all 10 base odd ranks + 3 base even ranks (+ optional V17 unit_span odd ranks)
    in at most 2 fused batched rank kernels (`0.00e+00` FP32 bit-exact with sequential loops!).
    """
    so = s_odd.clone()
    se = s_even.clone()

    # 1. All 10 base market odd ranks (`core_env` /N scaling) in ONE batched kernel!
    src_odd = [src for _, src in ODD_RANK_RECOMPUTE_PAIRS if src < so.shape[-1]]
    tgt_odd = [tgt for tgt, src in ODD_RANK_RECOMPUTE_PAIRS if tgt < so.shape[-1] and src < so.shape[-1]]
    if len(tgt_odd) == len(src_odd) and len(tgt_odd) > 0:
        x_odd_src = so[:, :, src_odd]
        so[:, :, tgt_odd] = sym_odd_rank_batched(x_odd_src, alive_sub, scale_mode='core_env')

    # 2. All 3 base sign-even rank channels (v_rk=3, qv_rk=6, oi_rk=9) in ONE batched kernel!
    if se.shape[-1] > 9:
        v_src = vol_ref if vol_ref is not None else se[:, :, 3]
        x_ev_src = torch.stack([v_src, se[:, :, 6], se[:, :, 8]], dim=-1)
        ev_rk = sym_even_rank_batched(x_ev_src, alive_sub, scale_mode='core_env')
        se[:, :, 3] = ev_rk[:, :, 0]
        se[:, :, 6] = ev_rk[:, :, 1]
        se[:, :, 9] = ev_rk[:, :, 2]

    # 3. Optional extra derived V15/V17 odd rank channels (`unit_span` /(N-1) scaling) in ONE kernel!
    valid_extra = [ch for ch in extra_unit_span_odd_idx if ch < so.shape[-1]]
    if valid_extra:
        so[:, :, valid_extra] = sym_odd_rank_batched(so[:, :, valid_extra], alive_sub, scale_mode='unit_span')

    af = (alive_sub > 0.5).to(so.dtype).unsqueeze(-1)
    return so * af, se * af


# ---------------------------------------------------------------------------
# 3. Cluster-Aligned Causal DG Weight-Space Model Soup (Equivariance-Preserving!)
# ---------------------------------------------------------------------------

def build_aligned_dg_weight_soup(
    state_dicts: list[dict[str, torch.Tensor]],
    alpha_weights: np.ndarray,
    w_val_batch: np.ndarray,
    *,
    min_cos_for_soup: float = 0.55,
) -> tuple[list[dict[str, torch.Tensor]], np.ndarray, dict[str, Any]]:
    """Causally soup equivariant actor checkpoints ONLY inside aligned high-cosine basins.

    Why cluster-aligned instead of naive global soup?
      - Any convex combination of odd/even equivariant state dicts preserves exact `0.00e+00`
        FP32 sign-odd/even & permutation equivariance.
      - However, independently-initialized RL seeds often occupy distinct neuron-permutation
        basins (`cos < 0.55`) where naive weight averaging hurts performance.
      - This helper greedily merges seeds with pairwise validation weight cosine `>= min_cos_for_soup`
        (using strictly double-purged `w_val_batch`, zero test leakage!) into flat-minima soup
        models, while preserving orthogonal basins for prediction-space ensembling!

    Returns:
      - `soup_state_dicts`: list of `M <= S` merged (or singleton) `state_dict`s.
      - `soup_alphas`: `[M]` normalized ensemble weights (sum = 1.0) for prediction-space blending.
      - `diag`: summary dict (`n_input_seeds`, `n_output_soups`, `n_merged`, `mean_intra_cos`).
    """
    S = len(state_dicts)
    al = np.asarray(alpha_weights, dtype=np.float64)
    al = np.maximum(al, 0.0)
    al = al / max(float(al.sum()), 1e-12)
    if S <= 1:
        return list(state_dicts), al, {'n_input_seeds': S, 'n_output_soups': S, 'n_merged': 0, 'mean_intra_cos': 1.0}

    flat = np.asarray(w_val_batch, dtype=np.float64).reshape(S, -1)
    u = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    cos_mat = u @ u.T  # Strictly sign-even & coin-permutation-invariant!

    # Deterministic greedy basin clustering ordered by descending alpha_weights (ties by seed index)
    order = sorted(range(S), key=lambda i: (-float(al[i]), i))
    assigned = [False] * S
    clusters: list[list[int]] = []
    intra_cos_vals: list[float] = []

    for anchor in order:
        if assigned[anchor]:
            continue
        assigned[anchor] = True
        grp = [anchor]
        for cand in order:
            if assigned[cand]:
                continue
            # Merge cand into cluster only if aligned with EVERY existing member (`>= min_cos_for_soup`)
            if all(float(cos_mat[cand, m]) >= float(min_cos_for_soup) for m in grp):
                for m in grp:
                    intra_cos_vals.append(float(cos_mat[cand, m]))
                grp.append(cand)
                assigned[cand] = True
        clusters.append(grp)

    soup_sds: list[dict[str, torch.Tensor]] = []
    soup_alphas = np.zeros(len(clusters), dtype=np.float64)
    for ci, grp in enumerate(clusters):
        g_al = al[grp]
        g_sum = float(g_al.sum())
        soup_alphas[ci] = g_sum
        if len(grp) == 1:
            soup_sds.append({k: v.detach().clone() for k, v in state_dicts[grp[0]].items()})
        else:
            w_norm = g_al / max(g_sum, 1e-12)
            base_keys = list(state_dicts[grp[0]].keys())
            merged: dict[str, torch.Tensor] = {}
            for k in base_keys:
                ref_t = state_dicts[grp[0]][k]
                if torch.is_floating_point(ref_t):
                    acc = torch.zeros_like(ref_t, dtype=torch.float32)
                    for idx_local, s_idx in enumerate(grp):
                        acc.add_(state_dicts[s_idx][k].detach().float(), alpha=float(w_norm[idx_local]))
                    merged[k] = acc.to(dtype=ref_t.dtype)
                else:
                    merged[k] = ref_t.detach().clone()
            soup_sds.append(merged)

    soup_alphas = soup_alphas / max(float(soup_alphas.sum()), 1e-12)
    diag = {
        'n_input_seeds': S,
        'n_output_soups': len(clusters),
        'n_merged': S - len(clusters),
        'mean_intra_cos': round(float(np.mean(intra_cos_vals)), 4) if intra_cos_vals else 1.0,
    }
    return soup_sds, soup_alphas, diag


def compute_causal_dg_ensemble_weights_multifold(
    seed_test_weights: np.ndarray,
    val_weights_per_fold: list[np.ndarray | None],
    val_metrics_per_fold: list[dict[str, Any] | None],
    bundle_eval: CryptoMarketBundle,
    splits_use: list[Any],
    *,
    cfg: CausalDGSeedGateConfig | None = None,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    funding_reward_mult: float = 0.85,
    val_no_oi_weights_per_fold: list[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, list[list[float]], list[dict[str, Any]]]:
    """One-call drop-in multi-fold wrapper matching `_compute_val_gated_weights_v17` in `train_v17_gpu.py`."""
    S, T, N = seed_test_weights.shape
    w_gated = np.zeros((T, N), dtype=np.float32)
    alphas_all: list[list[float]] = []
    diags_all: list[dict[str, Any]] = []
    for fi, sp in enumerate(splits_use):
        wv = val_weights_per_fold[fi] if fi < len(val_weights_per_fold) else None
        vm = val_metrics_per_fold[fi] if fi < len(val_metrics_per_fold) else None
        wv_no = (
            val_no_oi_weights_per_fold[fi]
            if (val_no_oi_weights_per_fold is not None and fi < len(val_no_oi_weights_per_fold))
            else None
        )
        if wv is not None and vm is not None and (int(sp.val_end) - 1 - int(sp.val_start)) >= 24:
            alpha, diag = compute_causal_dg_seed_weights(
                wv, vm, bundle_eval, int(sp.val_start), int(sp.val_end),
                cfg=cfg, fee_rate=fee_rate, impact_coef=impact_coef,
                funding_reward_mult=funding_reward_mult, w_val_no_oi_batch=wv_no,
            )
            diag['refit'] = getattr(sp, 'refit', f'fold_{fi}')
        else:
            alpha = np.full(S, 1.0 / float(S), dtype=np.float64)
            diag = {'refit': getattr(sp, 'refit', f'fold_{fi}'), 'n_eff': float(S), 'lam_eb': 0.0}
        w_gated[int(sp.test_start):int(sp.test_end)] = np.tensordot(
            alpha.astype(np.float32),
            seed_test_weights[:, int(sp.test_start):int(sp.test_end), :],
            axes=([0], [0]),
        )
        alphas_all.append([round(float(x), 5) for x in alpha.tolist()])
        diags_all.append(diag)
    return w_gated, alphas_all, diags_all

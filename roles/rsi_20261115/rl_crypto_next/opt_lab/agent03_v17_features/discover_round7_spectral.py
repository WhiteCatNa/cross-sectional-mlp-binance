"""Round 7: Spectral Graph-Laplacian, ZCA-Whitened Mahalanobis & Eigenvector-Centrality Network Physics Lab.

100% Universe-Agnostic (`u16`, `u60`, and any BTC-absent basket), zero bundle SHA change,
exact `0.00e+00` causality, `0.00e+00` sign-odd/even parity, `< 1e-6` perm-equivariance,
and strictly pre-2024 Train-Locked (`2021-03-01..2023-12-31`, ZERO OOS peeking!).

Explores 3 genuinely new cross-asset network-physics families:
  - F16_CENTRALITY: Correlation-network eigenvector centrality (`c_i` = N-invariant PC1 loading),
                    centrality-neutralized basis, core-vs-peripheral idiosyncratic drift.
  - F17_ZCA_PHYSICS: Multi-sector ZCA-whitened Mahalanobis innovations (`P_corr^{-1/2} * z_raw`) ->
                     whitened tail-jump, whitened smooth-minus-jump, whitened Wyckoff,
                     whitened L-moment ES, whitened Jensen, and intra-sector alpha (`z_zca - z_id_ew`).
  - F18_GRAPH_LAPLACIAN: Normalized Graph-Laplacian `L_sym = I - D^{-1/2} W D^{-1/2}` ->
                         cluster-relative basis dislocation (`L_sym @ (prem/v_ref)`),
                         high-pass local cluster drift/Jensen, and low-pass vs high-pass diffusion.
  - E7_SPECTRAL_GATES: Normalized Eigenvalue Entropy (Effective Rank / N) & Centrality Dispersion.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, CryptoMarketBundle, eval_crypto_weight_matrix
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import (
    causal_ew_beta_and_resid,
    ewma_causal,
    odd_rank_vec,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_feature_full,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    make_synthetic_btc_absent_bundle,
    portfolio_1x_oos_returns,
    signal_to_c0_weights,
    verify_panel_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.run_round3_benchmark import (
    _pack_m,
    _paired_block_bootstrap_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    _causal_roll_core_minus_es,
    _ortho_xs,
    compute_v17_new_physics_panels,
)


def _causal_spectral_operators(
    r1: np.ndarray,
    v_ref: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 84,
    zca_lam: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal, 0.00e+00 sign-even spectral network operators from `r1` (reconstructed from X_odd[0]).

    Returns:
      z_zca:       [T, N] float64 — Row-L2-normalized ZCA-whitened Mahalanobis innovation (sign-odd!)
      L_sym:       [T, N, N] float64 — Normalized positive-correlation Graph Laplacian (sign-even!)
      z_highpass:  [T, N] float64 — L_sym @ z_raw local cluster residual (sign-odd!)
      z_lowpass:   [T, N] float64 — (I - 0.5*L_sym) @ z_raw cluster-diffused return (sign-odd!)
      centrality:  [T, N] float64 — N-invariant eigenvector centrality c_i (sign-even!)
      eig_entropy: [T]    float64 — Normalized spectral effective-rank entropy in [0, 1] (sign-even!)
    """
    T, N = r1.shape
    af = alive.astype(np.float64)
    r = np.where(alive, r1, 0.0)
    z_raw = np.clip(np.where(alive, r / v_ref, 0.0), -4.5, 4.5)

    # Causal rolling correlation matrix via prefix sums
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_r[1:] = np.cumsum(r, axis=0)
    cs_rr[1:] = np.cumsum(r[:, :, None] * r[:, None, :], axis=0)

    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = (idx - st + 1).astype(np.float64)[:, None, None]
    mean = (cs_r[idx + 1] - cs_r[st]) / cnt[:, :, 0]
    cov = (cs_rr[idx + 1] - cs_rr[st]) / cnt - mean[:, :, None] * mean[:, None, :]
    var = np.clip(np.diagonal(cov, axis1=1, axis2=2), 1e-8, 1.0)
    inv_sd = 1.0 / np.sqrt(var)
    corr = cov * inv_sd[:, :, None] * inv_sd[:, None, :]
    pair_mask = af[:, :, None] * af[:, None, :]
    corr = np.clip(corr * pair_mask, -0.99, 0.99)
    ar = np.arange(N)
    corr[:, ar, ar] = 1.0

    # 1. Normalized positive-correlation Graph Laplacian L_sym = I - D^{-1/2} W D^{-1/2}
    W = np.maximum(corr, 0.0) * pair_mask
    W[:, ar, ar] = 0.0
    deg = W.sum(axis=2)  # [T, N]
    inv_sqrt_d = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    A_norm = W * inv_sqrt_d[:, :, None] * inv_sqrt_d[:, None, :]
    eye = np.eye(N, dtype=np.float64)[None, :, :]
    L_sym = np.where(pair_mask > 0.5, eye - A_norm, 0.0)
    # Isolated alive coins (deg==0) keep L_sym diagonal=1 so highpass=z_raw
    L_sym[:, ar, ar] = af

    z_highpass = np.einsum('tij,tj->ti', L_sym, z_raw) * af
    z_lowpass = (z_raw - 0.5 * z_highpass) * af

    # 2. Chunked exact float64 eigh for ZCA M^{-1/2} and normalized Eigenvalue Entropy!
    # Also compute deterministic N-invariant eigenvector centrality via power iteration (sign-unambiguous!)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    corr_al = corr * pair_mask
    corr_al[:, ar, ar] = af
    v = af / np.sqrt(na)
    for _ in range(5):
        u = np.einsum('tij,tj->ti', corr_al, v) * af
        un = np.sqrt(np.maximum((u * u).sum(axis=1, keepdims=True), 1e-12))
        v = u / un
    centrality = np.where(alive, np.abs(v) * np.sqrt(na), 0.0)  # mean(c^2) = 1.0, N-invariant!

    z_zca = np.zeros((T, N), dtype=np.float64)
    eig_entropy = np.zeros(T, dtype=np.float64)
    lam = float(zca_lam)
    chunk = 1024
    for s0 in range(0, T, chunk):
        s1 = min(s0 + chunk, T)
        M = (1.0 - lam) * eye + lam * corr[s0:s1]
        # Dead coins isolated as identity -> eigenvalue = 1.0
        M = M * pair_mask[s0:s1] + (1.0 - pair_mask[s0:s1]) * eye
        M[:, ar, ar] = 1.0
        M_t = torch.from_numpy(M)  # float64!
        evals, evecs = torch.linalg.eigh(M_t)
        evals = torch.clamp(evals, min=1e-6)
        inv_sqrt = torch.rsqrt(evals)
        P = torch.einsum('tik,tk,tjk->tij', evecs, inv_sqrt, evecs)
        # Mask dead coins & row-L2-normalize P so every alive coin has unit whitened variance
        pm_t = torch.from_numpy(pair_mask[s0:s1])
        P = P * pm_t
        rn = torch.sqrt(torch.clamp((P * P).sum(dim=-1, keepdim=True), min=1e-8))
        P = P / rn
        z_t = torch.from_numpy(z_raw[s0:s1])
        zz = torch.einsum('tij,tj->ti', P, z_t).numpy()
        z_zca[s0:s1] = np.clip(zz, -4.5, 4.5) * af[s0:s1]

        # Normalized eigenvalue entropy of corr_al[s0:s1] (or M: monotonic, fast from evals!)
        # Actually compute entropy of alive eigenvalues by subtracting (N - n_alive) unit eigenvalues of dead coins
        ev_np = evals.numpy()  # [B, N]
        # Remove dead coin eigenvalues (which are exactly 1.0) via direct eigh of M_al = corr_al?
        # Even cleaner: sum(evals_M) == N; dead coins contribute (N - na) * (1.0/N), or compute on corr_al directly:
        # Since M_al = (1-lam)*I_al + lam*R_al on alive block, subtracting (N-na) ones from spectrum:
        # Actually p_k = evals / evals.sum() over ALL N is strictly perm-invariant & sign-even, and subtracting dead count:
        # Better: compute exact alive-only entropy by setting dead diagonal of corr_al to 0 -> dead evals == 0!
        ev_al = torch.linalg.eigvalsh(torch.from_numpy(corr_al[s0:s1])).numpy()
        ev_pos = np.maximum(ev_al, 0.0)
        tot_ev = np.maximum(ev_pos.sum(axis=1, keepdims=True), 1e-8)
        pk = ev_pos / tot_ev
        ent = -np.sum(np.where(pk > 1e-12, pk * np.log(np.maximum(pk, 1e-12)), 0.0), axis=1)
        max_ent = np.log(np.maximum(af[s0:s1].sum(axis=1), 2.0))
        eig_entropy[s0:s1] = np.clip(ent / max_ent, 0.0, 1.0)

    return z_zca, L_sym, z_highpass, z_lowpass, centrality, eig_entropy


def compute_round7_spectral_candidates(bundle: CryptoMarketBundle) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute Round 7 Spectral Graph-Laplacian, ZCA-Whitened & Centrality Physics candidates."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    T, N = alive.shape
    af = alive.astype(np.float64)

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    _, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)

    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)
    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    w_qv = np.exp(0.5 * np.clip(qv_z, -3.0, 3.0))
    inv_qv = np.exp(-0.5 * np.clip(qv_z, -3.0, 3.0))

    z_zca, L_sym, z_hp, z_lp, cent, eig_ent = _causal_spectral_operators(r1, v_ref, alive, window=84, zca_lam=0.50)

    odd_cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # F16: CORRELATION-NETWORK EIGENVECTOR CENTRALITY PHYSICS
    # =========================================================================
    prem_fip = ewma_causal(np.where(alive, np.tanh(prem_cur / (0.04 * v_ref)), 0.0), 168)
    odd_cands['F16_cent_neut_basis168'] = odd_rank_vec(_ortho_xs(prem_fip, cent, alive), alive)
    odd_cands['F16_cent_weighted_basis42'] = odd_rank_vec(ewma_causal(np.where(alive, (prem_e42 / v_ref) * cent, 0.0), 42), alive)
    # Peripheral-weighted vs Core-weighted idiosyncratic drift
    w_periph = np.exp(-0.7 * (cent - 1.0))
    w_core = np.exp(+0.7 * (cent - 1.0))
    odd_cands['F16_periph_drift_168_om42'] = odd_rank_vec(_ortho_xs(ewma_causal(z_id_ew * w_periph, 168), xo[:, :, 4], alive), alive)
    odd_cands['F16_periph_m_core_168'] = odd_rank_vec(
        odd_rank_vec(ewma_causal(z_id_ew * w_periph, 168), alive).astype(np.float64)
        - odd_rank_vec(ewma_causal(z_id_ew * w_core, 168), alive).astype(np.float64),
        alive,
    )

    # =========================================================================
    # F17: ZCA-WHITENED MAHALANOBIS MULTI-SECTOR PHYSICS
    # =========================================================================
    zz_cont = np.clip(z_zca, -1.5, 1.5)
    zz_jmp = np.sign(z_zca) * np.maximum(np.abs(z_zca) - 1.5, 0.0)
    zca_ja84 = np.where(alive, ewma_causal(np.maximum(zz_jmp, 0.0) ** 2 - np.maximum(-zz_jmp, 0.0) ** 2, 84) / (ewma_causal(z_zca * z_zca, 84) + 0.1), 0.0)
    zca_ls84 = np.where(alive, np.log((ewma_causal(np.maximum(zz_cont, 0.0) ** 2, 84) + 0.05) / (ewma_causal(np.maximum(-zz_cont, 0.0) ** 2, 84) + 0.05)), 0.0)
    odd_cands['F17_zca_jump_asym_84'] = odd_rank_vec(zca_ja84, alive)
    odd_cands['F17_zca_smooth_m_jmp_84'] = odd_rank_vec(
        odd_rank_vec(zca_ls84, alive).astype(np.float64) - odd_rank_vec(zca_ja84, alive).astype(np.float64), alive
    )

    # ZCA-whitened Wyckoff stealth-vs-climax spread orthogonalized vs mom42
    zca_ami = np.where(alive, np.log((ewma_causal(inv_qv * np.maximum(z_zca, 0.0), 168) + 0.05) / (ewma_causal(inv_qv * np.maximum(-z_zca, 0.0), 168) + 0.05)), 0.0)
    zca_qv = np.where(alive, np.log((ewma_causal(w_qv * (np.maximum(z_zca, 0.0) ** 2), 168) + 0.05) / (ewma_causal(w_qv * (np.maximum(-z_zca, 0.0) ** 2), 168) + 0.05)), 0.0)
    odd_cands['F17_zca_wyckoff_168_om42'] = odd_rank_vec(
        _ortho_xs(odd_rank_vec(zca_ami, alive).astype(np.float64) - odd_rank_vec(zca_qv, alive).astype(np.float64), xo[:, :, 4], alive),
        alive,
    )

    # ZCA-whitened L-Moment Core-minus-Tail ES & Jensen concave residual
    zca_cmt168 = _causal_roll_core_minus_es(z_zca, alive, window=168, tail_k=10)
    odd_cands['F17_zca_core_m_es_168'] = odd_rank_vec(ewma_causal(zca_cmt168, 24), alive)
    zca_jensen = np.sign(z_zca) * np.log1p(np.abs(z_zca)) - 0.55 * z_zca
    odd_cands['F17_zca_jensen_168_om42'] = odd_rank_vec(_ortho_xs(ewma_causal(zca_jensen, 168), xo[:, :, 4], alive), alive)

    # Pure Multi-Sector Intra-Cluster Residual: ewma(z_zca) minus ewma(z_id_ew) (isolates sectors beyond PC1!)
    odd_cands['F17_zca_minus_ew168'] = odd_rank_vec(
        odd_rank_vec(ewma_causal(z_zca, 168), alive).astype(np.float64)
        - odd_rank_vec(ewma_causal(z_id_ew, 168), alive).astype(np.float64),
        alive,
    )

    # =========================================================================
    # F18: GRAPH-LAPLACIAN SPECTRAL DIFFUSION & CLUSTER-RELATIVE BASIS
    # =========================================================================
    # 18a. Graph-Laplacian Cluster-Relative Basis Dislocation: L_sym @ (prem_e42 / v_ref) & L_sym @ prem_fip!
    bas_raw = np.where(alive, prem_e42 / v_ref, 0.0)
    lap_bas42 = np.einsum('tij,tj->ti', L_sym, bas_raw) * af
    lap_fip168 = np.einsum('tij,tj->ti', L_sym, prem_fip) * af
    odd_cands['F18_lap_basis_disloc_e42'] = odd_rank_vec(ewma_causal(lap_bas42, 42), alive)
    odd_cands['F18_lap_basis_fip_168'] = odd_rank_vec(lap_fip168, alive)

    # 18b. High-Pass Graph Residual Smooth-minus-Jump & Jensen
    hp_cont = np.clip(z_hp, -1.5, 1.5)
    hp_jmp = np.sign(z_hp) * np.maximum(np.abs(z_hp) - 1.5, 0.0)
    hp_ja84 = np.where(alive, ewma_causal(np.maximum(hp_jmp, 0.0) ** 2 - np.maximum(-hp_jmp, 0.0) ** 2, 84) / (ewma_causal(z_hp * z_hp, 84) + 0.1), 0.0)
    hp_ls84 = np.where(alive, np.log((ewma_causal(np.maximum(hp_cont, 0.0) ** 2, 84) + 0.05) / (ewma_causal(np.maximum(-hp_cont, 0.0) ** 2, 84) + 0.05)), 0.0)
    odd_cands['F18_lap_hp_smj_84'] = odd_rank_vec(
        odd_rank_vec(hp_ls84, alive).astype(np.float64) - odd_rank_vec(hp_ja84, alive).astype(np.float64), alive
    )
    hp_jens = np.sign(z_hp) * np.log1p(np.abs(z_hp)) - 0.55 * z_hp
    odd_cands['F18_lap_hp_jensen_168'] = odd_rank_vec(_ortho_xs(ewma_causal(hp_jens, 168), xo[:, :, 4], alive), alive)

    # 18c. Cluster-Diffused Momentum minus Local High-Pass Spike (Lead-Lag Diffusion!)
    odd_cands['F18_lap_lp_minus_hp_84'] = odd_rank_vec(
        odd_rank_vec(ewma_causal(z_lp, 84), alive).astype(np.float64)
        - odd_rank_vec(ewma_causal(z_hp, 84), alive).astype(np.float64),
        alive,
    )

    # =========================================================================
    # E7: SIGN-EVEN SPECTRAL NETWORK REGIME GATES
    # =========================================================================
    even_cands: dict[str, np.ndarray] = {}
    even_cands['E7_eig_entropy'] = np.where(alive, np.repeat(np.tanh((eig_ent[:, None] - 0.60) * 4.0), N, axis=1), 0.0).astype(np.float32)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    c_m = (cent * af).sum(axis=1, keepdims=True) / na
    c_sd = np.sqrt(((cent - c_m) ** 2 * af).sum(axis=1, keepdims=True) / na + 1e-8)
    even_cands['E7_cent_dispersion'] = np.where(alive, np.repeat(np.tanh((c_sd - 0.25) * 4.0), N, axis=1), 0.0).astype(np.float32)

    return odd_cands, even_cands


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    r4_odd16, _ = compute_v17_new_physics_panels(b16)

    od16, ev16 = compute_round7_spectral_candidates(b16)
    od60, ev60 = compute_round7_spectral_candidates(b60)
    names = list(od16.keys())
    enames = list(ev16.keys())
    print(f'Computed {len(names)} Round 7 spectral odd + {len(enames)} even candidates in {time.perf_counter()-t0:.1f}s', flush=True)

    # 1. Exact invariant verification across ALL 4 bundle regimes
    def _panel_fn(b: CryptoMarketBundle):
        od, ev = compute_round7_spectral_candidates(b)
        return np.stack([od[k] for k in names], axis=-1), np.stack([ev[k] for k in enames], axis=-1)

    b_nb_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nb_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3000])

    invs = {
        'u16': verify_panel_invariants(_panel_fn, b16, cut=6500, seed=7101),
        'u60_slice': verify_panel_invariants(_panel_fn, b60_s, cut=1500, seed=7102),
        'noBTC_ref': verify_panel_invariants(_panel_fn, b_nb_ref, cut=6500, seed=7103),
        'noBTC_none': verify_panel_invariants(_panel_fn, b_nb_none, cut=6500, seed=7104),
    }
    print('\n=== ROUND 7 SPECTRAL INVARIANT VERIFICATION ===')
    for lbl, iv in invs.items():
        print(f"  {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} even={iv['even_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
        assert iv['all_pass'], (lbl, iv)

    # 2. STRICT PRE-2024 TRAIN-ONLY MECHANICAL GATE
    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    print('\n=== PHASE A: STRICT PRE-2024 TRAIN-ONLY GATE (<= 2023-12-31) ===')
    passed = []
    all_tr_meta = {}
    for k in names:
        w16_p = signal_to_c0_weights(b16, od16[k], start=TRAIN_START, end=TRAIN_END)
        w60_p = signal_to_c0_weights(b60, od60[k], start=TRAIN_START, end=TRAIN_END)
        m16_p = eval_window_sharpe_fast(b16, w16_p, start=TRAIN_START, end=TRAIN_END)
        m60_p = eval_window_sharpe_fast(b60, w60_p, start=TRAIN_START, end=TRAIN_END)
        sgn = 1.0 if (m16_p['sr_0x'] + m60_p['sr_0x']) >= 0.0 else -1.0
        m16 = eval_window_sharpe_fast(b16, sgn * w16_p, start=TRAIN_START, end=TRAIN_END)
        m60 = eval_window_sharpe_fast(b60, sgn * w60_p, start=TRAIN_START, end=TRAIN_END)
        y16 = sum(eval_window_sharpe_fast(b16, sgn * w16_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        y60 = sum(eval_window_sharpe_fast(b60, sgn * w60_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        sf = (sgn * od16[k])[tr_m][al_tr].astype(np.float64)
        mc_v15 = max((abs(float(np.corrcoef(sf, v15_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                      for ch in range(v15_odd16.shape[-1]) if np.std(v15_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        mc_r4 = max((abs(float(np.corrcoef(sf, r4_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(r4_odd16.shape[-1]) if np.std(r4_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0

        g_a = (m16['sr_1x'] > 0.25 and m60['sr_1x'] > 0.25 and m16['sr_2x'] > 0.0 and m60['sr_2x'] > 0.0 and y16 >= 2 and y60 >= 2 and mc_v15 < 0.78)
        g_b = (not g_a) and (m60['sr_1x'] >= 0.60 and m60['sr_2x'] >= 0.30 and y60 == 3 and m16['sr_1x'] > -0.35 and mc_v15 < 0.60)
        tier = 'A' if g_a else ('B' if g_b else '')
        all_tr_meta[k] = {
            'locked_sign': int(sgn), 'tier': tier, 'tr16': m16, 'tr60': m60,
            'y16': y16, 'y60': y60, 'trV15': round(mc_v15, 3), 'trR4': round(mc_r4, 3),
        }
        print(f"  [{tier:2s}] {k:27s} ({int(sgn):+d}) | tr16={m16['sr_1x']:+.2f}/{m16['sr_2x']:+.2f}(y{y16}) | tr60={m60['sr_1x']:+.2f}/{m60['sr_2x']:+.2f}(y{y60}) | trV15={mc_v15:.2f} trR4={mc_r4:.2f}")
        if tier:
            passed.append((tier, k, sgn, mc_v15, mc_r4))

    # 3. UNTOUCHED OOS VERIFICATION OF ALL TRAIN-PASSED CANDIDATES
    print(f'\n=== PHASE B: UNTOUCHED OOS VERIFICATION OF ALL {len(passed)} TRAIN-PASSED SPECTRAL LAWS ===')
    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    w_nb7 = signal_to_c0_weights(b16, np.mean(r4_odd16[:, :, nb7_idx], axis=-1))
    r_nb7 = portfolio_1x_oos_returns(b16, w_nb7)
    with np.load(NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', allow_pickle=False) as z:
        w_hier = np.asarray(z['weights_4h'], dtype=np.float32)
    r_hier = portfolio_1x_oos_returns(b16, w_hier)

    oos_res = {}
    for tier, k, sgn, mc_v15, mc_r4 in passed:
        ev = eval_feature_full(b16, b60, sgn * od16[k], sgn * od60[k], v16_rets_1x, v15_odd16)
        r_k = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, sgn * od16[k]))
        c_nb7 = round(float(np.corrcoef(r_k, r_nb7)[0, 1]), 3)
        c_hier = round(float(np.corrcoef(r_k, r_hier)[0, 1]), 3)
        ev['train_meta'] = all_tr_meta[k]
        ev['extra_corrs'] = {'V17_NonBas7': c_nb7, 'V7toV16_Hier2L': c_hier}
        oos_res[k] = ev
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c = ev['v16_oos_return_corr']
        bd = ev['blend_with_v16_fam1']
        print(
            f"  [{tier:2s}] {k:27s} ({int(sgn):+d}) | u16 1x/2x/3x={p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f}/{p16['sr_3x']:+.2f} "
            f"BE={p16['be_x']:.1f}x Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} | cF1={c['V16_Fam1']:+.2f} cNB7={c_nb7:+.2f} cHier={c_hier:+.2f} trR4={mc_r4:.2f} | dSR={bd['delta_sr_1x']:+.3f}"
        )

    # 4. EVEN GATES CHECK (TRAIN & OOS)
    print('\n=== PHASE C: SPECTRAL SIGN-EVEN REGIME GATES (TRAIN & OOS) ===')
    tix = np.flatnonzero((ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END)))
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    r_bas_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, -v15_odd16[:, :, 40], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    r_mom_tr = portfolio_1x_oos_returns(b16, signal_to_c0_weights(b16, v15_odd16[:, :, 16], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
    def _sr(a):
        sd = float(np.std(a, ddof=1))
        return round(float(np.mean(a)/sd*math.sqrt(float(BARS_PER_YEAR))), 3) if sd > 1e-12 else 0.0
    even_diag = {}
    for ek, earr in ev16.items():
        e64 = earr.astype(np.float64)
        al_tp = b16.alive[np.maximum(tix - 1, 0)].astype(np.float64)
        g_t = (e64[np.maximum(tix - 1, 0)] * al_tp).sum(axis=1) / np.maximum(al_tp.sum(axis=1), 1.0)
        q33_t, q67_t = np.quantile(g_t, [1/3, 2/3])
        al_op = b16.alive[np.maximum(oix - 1, 0)].astype(np.float64)
        g_o = (e64[np.maximum(oix - 1, 0)] * al_op).sum(axis=1) / np.maximum(al_op.sum(axis=1), 1.0)
        q33_o, q67_o = np.quantile(g_o, [1/3, 2/3])
        even_diag[ek] = {
            'tr_mom_lo_hi': [_sr(r_mom_tr[g_t <= q33_t]), _sr(r_mom_tr[g_t >= q67_t])],
            'tr_bas_lo_hi': [_sr(r_bas_tr[g_t <= q33_t]), _sr(r_bas_tr[g_t >= q67_t])],
            'oos_f1_lo_hi': [_sr(v16_rets_1x['V16_Fam1'][g_o <= q33_o]), _sr(v16_rets_1x['V16_Fam1'][g_o >= q67_o])],
            'oos_f2_lo_hi': [_sr(v16_rets_1x['V16_Fam2'][g_o <= q33_o]), _sr(v16_rets_1x['V16_Fam2'][g_o >= q67_o])],
        }
        print(f"  {ek:20s} | TR Mom={even_diag[ek]['tr_mom_lo_hi']} Bas={even_diag[ek]['tr_bas_lo_hi']} | OOS F1={even_diag[ek]['oos_f1_lo_hi']} F2={even_diag[ek]['oos_f2_lo_hi']}")

    rep = {
        'round': 7,
        'agent': 'Opt-03 (V17 Orthogonal Market-Physics & Alpha Feature Lab)',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'cumulative_4h_candidates_scanned': 129,
        'invariants': invs,
        'all_train_meta': all_tr_meta,
        'train_passed_oos': oos_res,
        'even_gates': even_diag,
    }
    (out_dir / 'ROUND_7_REPORT.json').write_text(json.dumps(rep, indent=2))
    print(f'\nWrote ROUND_7_REPORT.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()

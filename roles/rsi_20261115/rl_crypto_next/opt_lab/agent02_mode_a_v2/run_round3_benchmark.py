"""Round 3 Full Canonical 1h Benchmark, Kurtosis Forensics & Strict-C0 NPZ Exporter (Mode A v2.2).

Runs ONLY on frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`).
Outputs strictly inside `opt_lab/agent02_mode_a_v2/`:
- `candidates/<Champion>_mode_a_v2_strict_c0_1h_oos.npz` (6 verified strict-C0 1h weight matrices:
  `weights_1h` [v2.2 primary], `weights_1h_causal_q99` [v2.2 zero-constant causal rolling q],
  `weights_1h_low_to` [v2.2 low-TO Pareto sibling], `w_step_1h` [raw baseline])
- `candidates/MANIFEST.json` (SHA-256 + full metrics including pK4h/pK1h/Calmar/C0 for Supervisor 1 & Opt-10)
- `ROUND_3_REPORT.json` (complete canonical metrics, kurtosis/tail forensics, DSR, 7d block bootstrap,
  yearly splits 2024/2025/2026, smoothness plateau, zero-net stress test, exact invariants)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    _compact_1h_summary,
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    ModeAV2Config,
    apply_1h_firm_ntb_filter,
    apply_1h_mode_a_v2,
    make_v21_legacy_config,
    make_v22_low_to_config,
)

OUT_DIR = Path(__file__).resolve().parent
CAND_DIR = OUT_DIR / 'candidates'

CHAMPIONS: list[tuple[str, str, bool]] = [
    ('V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h', 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', False),
    ('V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h', 'v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz', False),
    ('V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD', 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', False),
    ('V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', True),
    ('V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz', True),
    ('V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2', 'v16/V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_oos.npz', True),
]


def _bar_returns_1h(bundle: HourlyMarketBundle, w_1h: np.ndarray, cost_mult: float = 1.0) -> tuple[np.ndarray, pd.DatetimeIndex]:
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev = oix - 1
    we = np.asarray(w_1h[prev], dtype=np.float64)
    r = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig = np.asarray(bundle.vol_ref[prev], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    gross = np.sum(we * r - we * f, axis=1)
    c1 = 0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(sig * (dw ** 1.5), axis=1)
    return gross - float(cost_mult) * c1, ts[oix]


def _sr1h(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
    return float(np.mean(x) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0


def _tail_kurtosis_metrics(r1h: np.ndarray, ts_oos: pd.DatetimeIndex) -> dict:
    """Compute exact 1h & 4h-resampled Pearson kurtosis, skewness, downside semi-kurtosis, and CVaR."""
    r4 = (
        pd.Series(r1h, index=ts_oos)
        .resample('4h')
        .apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        .to_numpy(dtype=np.float64)
    )
    m4 = float(np.mean(r4))
    s4 = float(np.std(r4))
    z4 = (r4 - m4) / max(s4, 1e-12)
    q01 = float(np.quantile(r4, 0.01))
    cvar1 = float(np.mean(r4[r4 <= q01])) if np.any(r4 <= q01) else q01
    return {
        'pk1h': round(float(kurtosis(r1h, fisher=False)), 2),
        'pk4h': round(float(kurtosis(r4, fisher=False)), 2),
        'skew_4h': round(float(skew(r4)), 3),
        'left_semi_kurt_4h': round(float(np.mean(np.minimum(z4, 0.0) ** 4)), 2),
        'max_abs_z4': round(float(np.max(np.abs(z4))), 2),
        'cvar_1pct_4h_pct': round(cvar1 * 100.0, 3),
    }


def _deflated_sharpe_ratio(r4: np.ndarray, *, n_trials: int = 80) -> dict:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on 4h resampled returns."""
    T = len(r4)
    if T < 30:
        return {'dsr': 0.0, 'sr_4h_ann': 0.0, 'sr_star_ann': 0.0, 'n_trials': n_trials}
    sd = float(np.std(r4, ddof=1))
    sr_bar = float(np.mean(r4) / max(sd, 1e-12))
    sk = float(skew(r4))
    kt = float(kurtosis(r4, fisher=False))  # Pearson kurtosis
    # Expected max SR under null across n_trials independent strategies (per-bar scale)
    euler_gamma = 0.5772156649
    sr_var = (1.0 - sk * sr_bar + ((kt - 1.0) / 4.0) * (sr_bar ** 2)) / float(T - 1)
    sr_std = math.sqrt(max(sr_var, 1e-12))
    # Null std of per-bar SR is 1/sqrt(T-1)
    z1 = float(norm.ppf(1.0 - 1.0 / float(max(n_trials, 2))))
    z2 = float(norm.ppf(1.0 - 1.0 / (float(max(n_trials, 2)) * math.e)))
    sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(float(T - 1))
    z_dsr = (sr_bar - sr_star) / sr_std
    ann = math.sqrt(2190.0)
    return {
        'dsr': round(float(norm.cdf(z_dsr)), 6),
        'z_dsr': round(float(z_dsr), 3),
        'sr_4h_ann': round(sr_bar * ann, 4),
        'sr_star_ann': round(sr_star * ann, 4),
        'n_trials': int(n_trials),
    }


def _paired_block_bootstrap_delta_sr(
    r_base: np.ndarray,
    r_cand: np.ndarray,
    *,
    block_bars: int = 168,
    n_boot: int = 2000,
    seed: int = 20261213,
) -> dict:
    T = len(r_base)
    n_blk = (T + block_bars - 1) // block_bars
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T, size=(n_boot, n_blk))
    offsets = np.arange(block_bars)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % T).reshape(n_boot, -1)[:, :T]

    rb = r_base[idx]
    rc = r_cand[idx]
    ann = math.sqrt(float(BARS_PER_YEAR_1H))
    sb = np.mean(rb, axis=1) / np.maximum(np.std(rb, axis=1, ddof=1), 1e-12) * ann
    sc = np.mean(rc, axis=1) / np.maximum(np.std(rc, axis=1, ddof=1), 1e-12) * ann
    deltas = sc - sb
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        'delta_point': round(_sr1h(r_cand) - _sr1h(r_base), 4),
        'ci95_lo': round(float(lo), 4),
        'ci95_hi': round(float(hi), 4),
        'prob_positive': round(float(np.mean(deltas > 0.0)), 4),
    }


def _verify_invariants(bundle_1h: HourlyMarketBundle, w_1h: np.ndarray, cfg: ModeAV2Config) -> dict:
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2025-09-25 00:00:00')))
    s1 = s0 + 800
    T_cut = 500
    b_sub = HourlyMarketBundle(
        timestamps=bundle_1h.timestamps[s0:s1],
        symbols=list(bundle_1h.symbols),
        X_odd=bundle_1h.X_odd[s0:s1].copy(),
        X_even=bundle_1h.X_even[s0:s1].copy(),
        odd_names=list(bundle_1h.odd_names),
        even_names=list(bundle_1h.even_names),
        ret1=bundle_1h.ret1[s0:s1].copy(),
        funding=bundle_1h.funding[s0:s1].copy(),
        v6=bundle_1h.v6[s0:s1].copy(),
        vol_ref=bundle_1h.vol_ref[s0:s1].copy(),
        cov_shrunk=bundle_1h.cov_shrunk[s0:s1].copy(),
        alive=bundle_1h.alive[s0:s1].copy(),
        btc_idx=bundle_1h.btc_idx,
        data_sha256=bundle_1h.data_sha256,
    )
    w_sub = w_1h[s0:s1].copy()

    # 1. Prefix causality (poison ALL future inputs after T_cut)
    b_poi = dataclasses.replace(
        b_sub,
        X_odd=b_sub.X_odd.copy(), X_even=b_sub.X_even.copy(),
        ret1=b_sub.ret1.copy(), funding=b_sub.funding.copy(),
        v6=b_sub.v6.copy(), vol_ref=b_sub.vol_ref.copy(),
    )
    b_poi.v6[T_cut + 1:] = 0.45
    b_poi.vol_ref[T_cut + 1:] = 0.002
    b_poi.ret1[T_cut + 1:] = -0.35
    b_poi.X_odd[T_cut + 1:] = 9.0
    w_poi = w_sub.copy()
    w_poi[T_cut + 1:] = -0.17
    o_clean = apply_1h_mode_a_v2(b_sub, w_sub, cfg)
    o_poi = apply_1h_mode_a_v2(b_poi, w_poi, cfg)
    caus_err = float(np.max(np.abs(o_clean[:T_cut + 1] - o_poi[:T_cut + 1])))

    # 2. Exact FP32 sign-flip equivariance
    b_neg = dataclasses.replace(
        b_sub,
        X_odd=(-b_sub.X_odd).astype(np.float32),
        ret1=(-b_sub.ret1).astype(np.float32),
        funding=(-b_sub.funding).astype(np.float32),
    )
    o_neg = apply_1h_mode_a_v2(b_neg, (-w_sub).astype(np.float32), cfg)
    odd_err = float(np.max(np.abs(o_clean + o_neg)))

    # 3. Exact coin-permutation equivariance
    perm = np.random.default_rng(777).permutation(len(b_sub.symbols))
    b_perm = dataclasses.replace(
        b_sub,
        symbols=[b_sub.symbols[i] for i in perm],
        X_odd=b_sub.X_odd[:, perm, :].copy(),
        X_even=b_sub.X_even[:, perm, :].copy(),
        ret1=b_sub.ret1[:, perm].copy(),
        funding=b_sub.funding[:, perm].copy(),
        v6=b_sub.v6[:, perm].copy(),
        vol_ref=b_sub.vol_ref[:, perm].copy(),
        cov_shrunk=b_sub.cov_shrunk[:, perm, :][:, :, perm].copy(),
        alive=b_sub.alive[:, perm].copy(),
        btc_idx=int(np.flatnonzero(perm == b_sub.btc_idx)[0]),
    )
    o_perm = apply_1h_mode_a_v2(b_perm, w_sub[:, perm].copy(), cfg)
    perm_err = float(np.max(np.abs(o_clean[:, perm] - o_perm)))

    return {
        'prefix_causality_max_abs_err': caus_err,
        'fp32_odd_symmetry_max_abs_err': odd_err,
        'coin_permutation_max_abs_err': perm_err,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _eval_full(bundle: HourlyMarketBundle, w_1h: np.ndarray, *, n_trials_dsr: int = 80) -> tuple[dict, np.ndarray, np.ndarray]:
    rep = eval_crypto_1h_weight_matrix(bundle, w_1h)
    sm = _compact_1h_summary(rep)
    r1, ts_oos = _bar_returns_1h(bundle, w_1h, cost_mult=1.0)
    r2, _ = _bar_returns_1h(bundle, w_1h, cost_mult=2.0)
    ex10 = ~((ts_oos >= pd.Timestamp('2025-10-10')) & (ts_oos < pd.Timestamp('2025-10-13')))
    y24 = ts_oos < pd.Timestamp('2025-01-01')
    y25 = (ts_oos >= pd.Timestamp('2025-01-01')) & (ts_oos < pd.Timestamp('2026-01-01'))
    y26 = ts_oos >= pd.Timestamp('2026-01-01')

    tail = _tail_kurtosis_metrics(r1, ts_oos)
    r4 = (
        pd.Series(r1, index=ts_oos)
        .resample('4h')
        .apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        .to_numpy(dtype=np.float64)
    )
    dsr = _deflated_sharpe_ratio(r4, n_trials=n_trials_dsr)

    sm['ex_oct10_sr_1x'] = round(_sr1h(r1[ex10]), 4)
    sm['ex_oct10_sr_2x'] = round(_sr1h(r2[ex10]), 4)
    sm['y24_sr_1x'] = round(_sr1h(r1[y24]), 4)
    sm['y25_sr_1x'] = round(_sr1h(r1[y25]), 4)
    sm['y26_sr_1x'] = round(_sr1h(r1[y26]), 4)
    sm['y24_sr_2x'] = round(_sr1h(r2[y24]), 4)
    sm['y25_sr_2x'] = round(_sr1h(r2[y25]), 4)
    sm['y26_sr_2x'] = round(_sr1h(r2[y26]), 4)
    sm.update(tail)
    sm['dsr_n80'] = dsr['dsr']
    sm['dsr_z_n80'] = dsr['z_dsr']
    sm['dead_coin_max_abs_w'] = float(np.max(np.abs(w_1h[~bundle.alive]))) if np.any(~bundle.alive) else 0.0
    pre_mask = bundle.timestamps < pd.Timestamp('2024-01-01')
    sm['pre_oos_max_abs_w'] = float(np.max(np.abs(w_1h[pre_mask]))) if np.any(pre_mask) else 0.0
    return sm, r1, r2


def _aggregate_deltas(per_champ: dict, key: str, ref_key: str = 'step_held_1h') -> dict:
    fields = [
        'sr_1x', 'sr_2x', 'sr_3x', 'break_even_x', 'ex_oct10_sr_1x', 'mdd_pct',
        'calmar', 'ann_to_x', 'bear_sr_1x', 'jul_aug_2026_sr', 'pk4h', 'pk1h',
        'y24_sr_1x', 'y25_sr_1x', 'y26_sr_1x', 'y24_sr_2x', 'y25_sr_2x', 'y26_sr_2x',
    ]
    out: dict = {}
    for f in fields:
        vals = [per_champ[c][key][f] - per_champ[c][ref_key][f] for c in per_champ]
        out[f'mean_delta_{f}'] = round(float(np.mean(vals)), 4)
    out['mean_pk4h'] = round(float(np.mean([per_champ[c][key]['pk4h'] for c in per_champ])), 2)
    out['mean_pk1h'] = round(float(np.mean([per_champ[c][key]['pk1h'] for c in per_champ])), 2)
    out['all_win_count'] = int(sum(
        1 for c in per_champ
        if per_champ[c][key]['sr_1x'] > per_champ[c][ref_key]['sr_1x']
        and per_champ[c][key]['sr_2x'] > per_champ[c][ref_key]['sr_2x']
        and per_champ[c][key]['sr_3x'] > per_champ[c][ref_key]['sr_3x']
        and per_champ[c][key]['mdd_pct'] >= per_champ[c][ref_key]['mdd_pct']
        and per_champ[c][key]['calmar'] > per_champ[c][ref_key]['calmar']
    ))
    out['pk4h_improved_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['pk4h'] <= per_champ[c][ref_key]['pk4h']
    ))
    out['pk1h_improved_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['pk1h'] <= per_champ[c][ref_key]['pk1h']
    ))
    out['lower_to_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['ann_to_x'] <= per_champ[c][ref_key]['ann_to_x'] + 0.05
    ))
    out['higher_be_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['break_even_x'] >= per_champ[c][ref_key]['break_even_x']
    ))
    return out


def main() -> None:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)

    cfg_v22 = ModeAV2Config()  # Primary Round 3 Mode A v2.2 (strict_c0, max_net <= 0.05)
    cfg_v22_cq = dataclasses.replace(cfg_v22, use_causal_rolling_quantile=True, id168_strength=0.38)
    cfg_v22_low_to = make_v22_low_to_config()
    cfg_v22_zero_net = dataclasses.replace(cfg_v22, max_net=0.01)
    cfg_v22_pnet = dataclasses.replace(cfg_v22, max_net=0.50)
    cfg_v21_r2 = make_v21_legacy_config()

    w_step_map: dict[str, np.ndarray] = {}
    for name, rel, _ in CHAMPIONS:
        w4 = load_weights_4h_from_npz(NEXT_CKPT_ROOT / rel)
        w_step_map[name] = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)

    invariants = {
        'v22_strict_c0': _verify_invariants(b1, w_step_map[CHAMPIONS[3][0]], cfg_v22),
        'v22_causal_q': _verify_invariants(b1, w_step_map[CHAMPIONS[3][0]], cfg_v22_cq),
        'v22_low_to': _verify_invariants(b1, w_step_map[CHAMPIONS[3][0]], cfg_v22_low_to),
    }
    print('=== HARD INVARIANTS (Mode A v2.2) ===')
    for k, v in invariants.items():
        print(f'  {k:16s}: {v}')
        assert v['prefix_causality_max_abs_err'] == 0.0, f'Causality violated on {k}: {v}'
        assert v['fp32_odd_symmetry_max_abs_err'] == 0.0, f'Odd symmetry violated on {k}: {v}'
        assert v['coin_permutation_max_abs_err'] == 0.0, f'Permutation violated on {k}: {v}'

    per_champ: dict[str, dict] = {}
    manifest_entries: list[dict] = []

    print('\n=== FULL 6-CHAMPION ROUND 3 BENCHMARK & STRICT-C0 NPZ EXPORT ===')
    for name, rel, is_ps in CHAMPIONS:
        w_step = w_step_map[name]
        w_c0_base = apply_1h_firm_ntb_filter(b1, w_step, firm_rho=0.0, vol_adaptive=False, max_net=0.05, gross_preserve=0.50)
        w_v21 = apply_1h_mode_a_v2(b1, w_step, cfg_v21_r2)
        w_v22, diag_v22 = apply_1h_mode_a_v2(b1, w_step, cfg_v22, return_diagnostics=True)
        w_v22_cq, diag_cq = apply_1h_mode_a_v2(b1, w_step, cfg_v22_cq, return_diagnostics=True)
        w_v22_lto, diag_lto = apply_1h_mode_a_v2(b1, w_step, cfg_v22_low_to, return_diagnostics=True)
        w_v22_zn = apply_1h_mode_a_v2(b1, w_step, cfg_v22_zero_net)
        w_v22_pnet = apply_1h_mode_a_v2(b1, w_step, cfg_v22_pnet)

        m_raw, r1_raw, r2_raw = _eval_full(b1, w_step)
        m_c0, r1_c0, r2_c0 = _eval_full(b1, w_c0_base)
        m_v21, _, _ = _eval_full(b1, w_v21)
        m_v22, r1_v22, r2_v22 = _eval_full(b1, w_v22)
        m_cq, _, _ = _eval_full(b1, w_v22_cq)
        m_lto, _, _ = _eval_full(b1, w_v22_lto)
        m_zn, _, _ = _eval_full(b1, w_v22_zn)
        m_pnet, _, _ = _eval_full(b1, w_v22_pnet)

        # Hard C0 assertions on all exported strict_c0 matrices
        for tag, mm in [('v22_strict_c0', m_v22), ('v22_causal_q', m_cq), ('v22_low_to', m_lto)]:
            assert mm['max_coin_abs'] <= 0.18 + 1e-6, f'{name} {tag} max_coin={mm["max_coin_abs"]}'
            assert mm['max_gross'] <= 2.0 + 1e-5, f'{name} {tag} max_gross={mm["max_gross"]}'
            assert mm['max_abs_net'] <= 0.05 + 1e-5, f'{name} {tag} max_net={mm["max_abs_net"]}'
            assert mm['dead_coin_max_abs_w'] == 0.0, f'{name} {tag} dead leak'
            assert mm['pre_oos_max_abs_w'] == 0.0, f'{name} {tag} pre-oos leak'

        # Export verified strict_c0 .npz candidate (backwards-compatible keys + v2.2 low_to)
        out_npz = CAND_DIR / f'{name}_mode_a_v2_strict_c0_1h_oos.npz'
        np.savez_compressed(
            out_npz,
            weights_1h=w_v22.astype(np.float32),
            weights_1h_causal_q99=w_v22_cq.astype(np.float32),
            weights_1h_low_to=w_v22_lto.astype(np.float32),
            w_step_1h=w_step.astype(np.float32),
            timestamps=b1.timestamps.astype('datetime64[ns]').to_numpy(),
            symbols=np.asarray(b1.symbols),
            data_sha256=np.asarray(b1.data_sha256),
            data_sha256_1h=np.asarray(b1.data_sha256),
            version=np.asarray('v2.2'),
            config_json=np.asarray(json.dumps(dataclasses.asdict(cfg_v22))),
        )
        sha = _file_sha256(out_npz)

        boot_1x_raw = _paired_block_bootstrap_delta_sr(r1_raw, r1_v22)
        boot_2x_raw = _paired_block_bootstrap_delta_sr(r2_raw, r2_v22)
        boot_2x_c0 = _paired_block_bootstrap_delta_sr(r2_c0, r2_v22)

        per_champ[name] = {
            'source_4h_npz': rel,
            'is_pre_scaled': is_ps,
            'exported_1h_npz': f'candidates/{out_npz.name}',
            'exported_1h_sha256': sha,
            'step_held_1h': m_raw,
            'step_held_1h_c0': m_c0,
            'mode_a_v21_r2': m_v21,
            'mode_a_v22_strict_c0': m_v22,
            'mode_a_v22_causal_q': m_cq,
            'mode_a_v22_low_to': m_lto,
            'mode_a_v22_zero_net': m_zn,
            'mode_a_v22_preserve_net': m_pnet,
            'diagnostics_v22': {k: v for k, v in diag_v22.items() if k != 'm_hist'},
            'diagnostics_causal_q': {k: v for k, v in diag_cq.items() if k != 'm_hist'},
            'diagnostics_low_to': {k: v for k, v in diag_lto.items() if k != 'm_hist'},
            'bootstrap_7d_1x_vs_raw': boot_1x_raw,
            'bootstrap_7d_2x_vs_raw': boot_2x_raw,
            'bootstrap_7d_2x_vs_c0': boot_2x_c0,
        }
        manifest_entries.append({
            'champion': name,
            'is_pre_scaled': is_ps,
            'filename': out_npz.name,
            'file': out_npz.name,
            'sha256': sha,
            'version': 'v2.2',
            'keys': ['weights_1h', 'weights_1h_causal_q99', 'weights_1h_low_to', 'w_step_1h'],
            'sr_1x': m_v22['sr_1x'],
            'sr_2x': m_v22['sr_2x'],
            'sr_3x': m_v22['sr_3x'],
            'break_even_x': m_v22['break_even_x'],
            'mdd_pct': m_v22['mdd_pct'],
            'calmar': m_v22['calmar'],
            'ann_to_x': m_v22['ann_to_x'],
            'pk4h': m_v22['pk4h'],
            'pk1h': m_v22['pk1h'],
            'skew_4h': m_v22['skew_4h'],
            'pk4h_raw': m_raw['pk4h'],
            'pk4h_r2': m_v21['pk4h'],
            'dsr_n80': m_v22['dsr_n80'],
            'max_coin_abs': m_v22['max_coin_abs'],
            'max_gross': m_v22['max_gross'],
            'max_abs_net': m_v22['max_abs_net'],
            'causal_q_sr_1x': m_cq['sr_1x'],
            'causal_q_calmar': m_cq['calmar'],
            'causal_q_pk4h': m_cq['pk4h'],
            'low_to_sr_1x': m_lto['sr_1x'],
            'low_to_ann_to_x': m_lto['ann_to_x'],
            'low_to_pk4h': m_lto['pk4h'],
        })

        print(
            f'  {name:48s} | 1x={m_v22["sr_1x"]:.3f}({m_v22["sr_1x"]-m_raw["sr_1x"]:+.3f}) '
            f'2x={m_v22["sr_2x"]:.3f}({m_v22["sr_2x"]-m_raw["sr_2x"]:+.3f}) '
            f'MDD={m_v22["mdd_pct"]:.2f}%({m_v22["mdd_pct"]-m_raw["mdd_pct"]:+.2f}) '
            f'Cal={m_v22["calmar"]:.2f}({m_v22["calmar"]-m_raw["calmar"]:+.2f}) '
            f'TO={m_v22["ann_to_x"]:.1f}x({m_v22["ann_to_x"]-m_raw["ann_to_x"]:+.1f}) '
            f'pK4h={m_v22["pk4h"]:4.1f}(r{m_raw["pk4h"]:4.1f}/R2:{m_v21["pk4h"]:5.1f}) '
            f'DSR={m_v22["dsr_n80"]:.3f} P2x={boot_2x_raw["prob_positive"]*100:.1f}%'
        )

    # Smoothness plateau sweep across firm_rho and id168_thresh
    print('\n=== SMOOTHNESS PLATEAU SWEEP (Strict C0 <= 0.05 vs RAW) ===')
    plateau: list[dict] = []
    grid = [
        ('rho=0.22', dataclasses.replace(cfg_v22, firm_rho=0.22)),
        ('rho=0.24', dataclasses.replace(cfg_v22, firm_rho=0.24)),
        ('rho=0.26 (center)', dataclasses.replace(cfg_v22, firm_rho=0.26)),
        ('rho=0.28', dataclasses.replace(cfg_v22, firm_rho=0.28)),
        ('id_thr=0.16', dataclasses.replace(cfg_v22, id168_thresh=0.16)),
        ('id_thr=0.20', dataclasses.replace(cfg_v22, id168_thresh=0.20)),
        ('id_thr=0.22', dataclasses.replace(cfg_v22, id168_thresh=0.22)),
    ]
    for label, gcfg in grid:
        d1s, d2s, dmdds, dcals, dtos, k4s = [], [], [], [], [], []
        wins = 0; k4_wins = 0
        hb_cal = 0.0; hg_cal = 0.0; hb_k4 = 0.0
        for name, _, _ in CHAMPIONS:
            w_g = apply_1h_mode_a_v2(b1, w_step_map[name], gcfg)
            mg, _, _ = _eval_full(b1, w_g)
            mr = per_champ[name]['step_held_1h']
            d1s.append(mg['sr_1x'] - mr['sr_1x'])
            d2s.append(mg['sr_2x'] - mr['sr_2x'])
            dmdds.append(mg['mdd_pct'] - mr['mdd_pct'])
            dcals.append(mg['calmar'] - mr['calmar'])
            dtos.append(mg['ann_to_x'] - mr['ann_to_x'])
            k4s.append(mg['pk4h'])
            if (mg['sr_1x'] > mr['sr_1x'] and mg['sr_2x'] > mr['sr_2x'] and mg['sr_3x'] > mr['sr_3x']
                    and mg['mdd_pct'] >= mr['mdd_pct'] and mg['calmar'] > mr['calmar']):
                wins += 1
            if mg['pk4h'] <= mr['pk4h']:
                k4_wins += 1
            if 'Balanced_8p5' in name:
                hb_cal = mg['calmar']; hb_k4 = mg['pk4h']
            if 'Growth_12p0' in name:
                hg_cal = mg['calmar']
        row = {
            'point': label,
            'all_win': f'{wins}/6',
            'pk4h_le_raw': f'{k4_wins}/6',
            'mean_d1x': round(float(np.mean(d1s)), 4),
            'mean_d2x': round(float(np.mean(d2s)), 4),
            'mean_dMDD': round(float(np.mean(dmdds)), 4),
            'mean_dCal': round(float(np.mean(dcals)), 4),
            'mean_dTO': round(float(np.mean(dtos)), 3),
            'mean_pK4h': round(float(np.mean(k4s)), 2),
            'hier2l_8p5_cal': hb_cal,
            'hier2l_8p5_pk4h': hb_k4,
            'hier2l_12p0_cal': hg_cal,
        }
        plateau.append(row)
        print(f'  {label:18s} | {wins}/6W {k4_wins}/6K4 | d1x={row["mean_d1x"]:+.4f} d2x={row["mean_d2x"]:+.4f} dCal={row["mean_dCal"]:+.3f} dTO={row["mean_dTO"]:+.2f} K4={row["mean_pK4h"]:4.1f} | 8p5 Cal={hb_cal:.2f}(K4={hb_k4:.1f}) 12p0 Cal={hg_cal:.2f}')

    aggregates = {
        'v21_r2_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v21_r2', 'step_held_1h'),
        'v22_strict_c0_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v22_strict_c0', 'step_held_1h'),
        'v22_strict_c0_vs_c0_base': _aggregate_deltas(per_champ, 'mode_a_v22_strict_c0', 'step_held_1h_c0'),
        'v22_causal_q_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v22_causal_q', 'step_held_1h'),
        'v22_low_to_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v22_low_to', 'step_held_1h'),
        'v22_zero_net_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v22_zero_net', 'step_held_1h'),
        'v22_preserve_net_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v22_preserve_net', 'step_held_1h'),
    }

    report = {
        'round': 3,
        'title': 'Mode A v2.2: Kurtosis-Safe 3-Pillar Causal 1h Execution & Tail-Risk Pipeline',
        'bundle_1h_sha256': b1.data_sha256,
        'bundle_4h_sha256': b4.data_sha256,
        'config_v22_strict_c0': dataclasses.asdict(cfg_v22),
        'config_v22_causal_q': dataclasses.asdict(cfg_v22_cq),
        'config_v22_low_to': dataclasses.asdict(cfg_v22_low_to),
        'invariants': invariants,
        'aggregates': aggregates,
        'smoothness_plateau': plateau,
        'champions': per_champ,
    }

    (CAND_DIR / 'MANIFEST.json').write_text(json.dumps({
        'round': 3,
        'version': 'v2.2',
        'bundle_1h_sha256': b1.data_sha256,
        'config': dataclasses.asdict(cfg_v22),
        'config_causal_q': dataclasses.asdict(cfg_v22_cq),
        'config_low_to': dataclasses.asdict(cfg_v22_low_to),
        'invariants': invariants,
        'candidates': manifest_entries,
    }, indent=2) + '\n', encoding='utf-8')

    out_json = OUT_DIR / 'ROUND_3_REPORT.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'\nWrote {out_json} and {CAND_DIR / "MANIFEST.json"}')
    for k in ['v21_r2_vs_raw', 'v22_strict_c0_vs_raw', 'v22_strict_c0_vs_c0_base', 'v22_causal_q_vs_raw', 'v22_low_to_vs_raw', 'v22_zero_net_vs_raw']:
        a = aggregates[k]
        print(
            f'  AGG {k:26s} | {a["all_win_count"]}/6W {a["pk4h_improved_count"]}/6K4 {a["lower_to_count"]}/6TO | '
            f'd1x={a["mean_delta_sr_1x"]:+.4f} d2x={a["mean_delta_sr_2x"]:+.4f} d3x={a["mean_delta_sr_3x"]:+.4f} '
            f'dMDD={a["mean_delta_mdd_pct"]:+.3f}% dCal={a["mean_delta_calmar"]:+.3f} dTO={a["mean_delta_ann_to_x"]:+.2f}x '
            f'pK4h={a["mean_pk4h"]:4.1f}({a["mean_delta_pk4h"]:+.1f}) Y24/25/26={a["mean_delta_y24_sr_1x"]:+.2f}/{a["mean_delta_y25_sr_1x"]:+.2f}/{a["mean_delta_y26_sr_1x"]:+.2f}'
        )


if __name__ == '__main__':
    main()

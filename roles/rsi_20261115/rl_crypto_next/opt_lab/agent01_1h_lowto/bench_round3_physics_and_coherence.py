"""Round 3 Strictly Pre-2024 Benchmark: 1h Derived Macro Physics (45o/19e) & 3-Stream Seed Coherence.

Strictly operates on pre-2024 data ONLY (`train 2021-03..2023-12` + Fold-0 purged val `2023-06-25..2023-12-24`).
NEVER touches OOS (`>= 2024-01-01`) or any external lockbox path!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    Fast1HCryptoEnv,
    eval_val_r6_metrics_batch_1h,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.derived_physics_1h import (
    DERIVED_1H_EVEN_NAMES,
    DERIVED_1H_ODD_NAMES,
    augment_hourly_bundle_with_derived_physics,
    compute_derived_1h_macro_physics_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V2_FAMILIES,
    CVaRSHACConfig1HV2,
    train_cvar_shac_1h_v2_fold_seed,
)

OPT_DIR = Path(__file__).resolve().parent


def audit_derived_laws_pre2024(bundle, d_odd: np.ndarray, d_even: np.ndarray) -> dict:
    """Measure autocorrelation (ac_6h, ac_24h) and standalone 24h-rebalanced pre-2024 Sharpe of all 9 new odd laws."""
    ts = bundle.timestamps
    al = np.asarray(bundle.alive, dtype=bool)
    mask = (ts >= pd.Timestamp('2021-04-01')) & (ts < pd.Timestamp('2024-01-01'))
    idx = np.flatnonzero(mask)
    idx = idx[idx + 25 < len(ts)]
    r_tot = np.asarray(bundle.ret1, dtype=np.float64) - np.asarray(bundle.funding, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.0025)
    years = float(len(idx)) / float(BARS_PER_YEAR_1H)

    laws = {}
    for j, nm in enumerate(DERIVED_1H_ODD_NAMES):
        x = d_odd[:, :, j].astype(np.float64)
        af = al[idx].astype(np.float64)
        x0 = x[idx] * af
        x6 = x[idx + 6] * af
        x24 = x[idx + 24] * af
        n0 = float(np.sum(x0 * x0))
        ac6 = float(np.sum(x0 * x6) / math.sqrt(max(n0 * float(np.sum(x6 * x6)), 1e-12)))
        ac24 = float(np.sum(x0 * x24) / math.sqrt(max(n0 * float(np.sum(x24 * x24)), 1e-12)))

        # Simple causal 24h-rebalanced vol-normalized zero-centered portfolio strictly on pre-2024 train
        w_raw = np.zeros_like(x0)
        for k in range(len(idx)):
            if (k % 24) == 0:
                a_k = af[k]
                na = max(float(np.sum(a_k)), 1.0)
                s_k = x0[k] / np.power(v_ref[idx[k]], 0.8) * a_k
                s_k = (s_k - np.sum(s_k) / na) * a_k
                g_k = float(np.sum(np.abs(s_k)))
                w_cur = (s_k / g_k * 0.40) if g_k > 1e-9 else np.zeros_like(s_k)
            w_raw[k] = w_cur
        dw = np.abs(np.diff(w_raw, axis=0, prepend=0.0))
        gr = np.sum(w_raw * r_tot[idx + 1], axis=1)
        c1 = 0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(v_ref[idx] * (dw ** 1.5), axis=1)
        nr1 = gr - c1
        nr2 = gr - 2.0 * c1

        def _sr(arr):
            sd = float(np.std(arr, ddof=1))
            return float(np.mean(arr) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0

        sr0, sr1, sr2 = _sr(gr), _sr(nr1), _sr(nr2)
        # Check natural economic sign (note: odd actor learns either sign cleanly, so report signed + |sr0|!)
        to_ann = float(np.sum(dw) / years)
        laws[nm] = {
            'ac_6h': round(ac6, 4),
            'ac_24h': round(ac24, 4),
            'train_sr0_signed': round(sr0, 3),
            'train_abs_sr0': round(abs(sr0), 3),
            'train_sr1_best_sign': round(_sr(np.sign(sr0) * gr - c1) if abs(sr0) > 1e-9 else sr1, 3),
            'train_sr2_best_sign': round(_sr(np.sign(sr0) * gr - 2.0 * c1) if abs(sr0) > 1e-9 else sr2, 3),
            'train_to_24h_x': round(to_ann, 2),
        }
    return laws


def main() -> None:
    bundle = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    t_b0 = time.perf_counter()
    d_odd, d_even = compute_derived_1h_macro_physics_panels(bundle)
    build_sec = round(time.perf_counter() - t_b0, 3)
    aug_bundle = augment_hourly_bundle_with_derived_physics(bundle)
    print(f'Computed 1h derived physics (9 odd + 4 even) on {bundle.X_odd.shape[0]}x{bundle.X_odd.shape[1]} in {build_sec:.3f}s')

    law_audit = audit_derived_laws_pre2024(bundle, d_odd, d_even)
    print('\n=== PRE-2024 (2021-04..2023-12) AUDIT OF 9 DERIVED 1H MACRO LAWS ===')
    for nm, v in law_audit.items():
        print(
            f"  {nm:28s} | ac6={v['ac_6h']:.4f} ac24={v['ac_24h']:.4f} "
            f"| TR 0x={v['train_sr0_signed']:+.3f} (best-sign 1x={v['train_sr1_best_sign']:+.3f}, 2x={v['train_sr2_best_sign']:+.3f}) "
            f"| TO_24h={v['train_to_24h_x']:5.1f}x"
        )

    # Fold-0 strictly pre-2024 purged-val comparison: v2.1 (36o/15e) vs v2.2 (+derived 45o/19e) across ALL 4 families!
    split0 = compute_hourly_fold_splits(bundle.timestamps, REFITS)[0]
    L_val = (split0.val_end - 1) - split0.val_start
    years_val = L_val / 8760.0
    idx = np.arange(split0.val_start, split0.val_end - 1)
    r = np.asarray(bundle.ret1[idx + 1], dtype=np.float64)
    f = np.asarray(bundle.funding[idx + 1], dtype=np.float64)
    seeds = (301, 302, 303)

    def _run_case(label: str, b_use, fam, n_iters: int = 10):
        t0 = time.perf_counter()
        ec, rc = fam.build_env_cfg(), fam.build_reward_cfg()
        sc = fam.build_shac_cfg(CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, num_envs=8, horizon=48, total_iters=n_iters, critic_epochs=2))
        sc.horizon, sc.total_iters, sc.num_envs, sc.critic_step_stride = 48, n_iters, 8, 4
        env = Fast1HCryptoEnv(b_use, env_cfg=ec, reward_cfg=rc, device='cpu')
        ws, obrs = [], []
        for sd in seeds:
            _, _, fl = train_cvar_shac_1h_v2_fold_seed(b_use, split0, ec, rc, sc, seed=sd, device='cpu', env_cached=env)
            ws.append(fl['w_val_oos'])
            if fl.get('off_reb_brake_bar_frac') is not None:
                obrs.append(fl['off_reb_brake_bar_frac'])
        wb = np.stack(ws, axis=0)
        w_ens = np.mean(wb, axis=0, keepdims=True)
        vm = eval_val_r6_metrics_batch_1h(w_ens, b_use, split0.val_start, split0.val_end)
        gr = np.sum(w_ens[0] * (r - f), axis=1)
        sr0 = float(np.mean(gr) / max(np.std(gr, ddof=1), 1e-12) * math.sqrt(8760.0))
        to = float(np.abs(np.diff(w_ens[0], axis=0, prepend=0.0)).sum() / years_val)
        vecs = [w.reshape(-1) / max(np.linalg.norm(w), 1e-12) for w in ws]
        cos = float(np.mean([np.dot(vecs[i], vecs[j]) for i in range(3) for j in range(3) if i != j]))
        res = {
            'val_sr0': round(sr0, 4),
            'val_sr1': round(float(vm['sr1'][0]), 4),
            'val_sr2': round(float(vm['sr2'][0]), 4),
            'val_mdd2_pct': round(float(-vm['mdd2'][0] * 100.0), 2),
            'val_to_x': round(to, 2),
            'gross': round(float(np.abs(w_ens[0]).sum(axis=1).mean()), 4),
            'seed_cos': round(cos, 4),
            'off_reb_brake_frac': round(float(np.mean(obrs)), 5) if obrs else None,
            'sec': round(time.perf_counter() - t0, 2),
        }
        print(
            f"  {label:46s} | 0x={res['val_sr0']:+.3f} 1x={res['val_sr1']:+.3f} 2x={res['val_sr2']:+.3f} "
            f"| TO={res['val_to_x']:5.1f}x mdd2={res['val_mdd2_pct']:5.2f}% | cos={res['seed_cos']:+.3f} | {res['sec']:.1f}s"
        )
        return res

    print('\n=== FOLD-0 STRICTLY PRE-2024 PURGED VAL: v2.1 (36o/15e) vs v2.2 (+Derived 45o/19e) ===')
    comp = {}
    for fi, fam in enumerate(MODE_B_V2_FAMILIES):
        comp[f'Fam{fi+1}_v21_36o_10it'] = _run_case(f'Fam{fi+1} v2.1 (36o/15e, 10it)', bundle, fam, n_iters=10)
        comp[f'Fam{fi+1}_v22_45o_10it'] = _run_case(f'Fam{fi+1} v2.2 (+Derived 45o/19e, 10it)', aug_bundle, fam, n_iters=10)

    # Also test 20-iter convergence on Fam1 (3-stream) to verify seed_cos progression with training steps!
    comp['Fam1_v22_45o_20it'] = _run_case('Fam1 v2.2 (+Derived 45o/19e, 20it)', aug_bundle, MODE_B_V2_FAMILIES[0], n_iters=20)

    out = {
        'derived_physics_build_sec_full_1h': build_sec,
        'pre2024_law_audit': law_audit,
        'fold0_v21_vs_v22_comparison': comp,
    }
    (OPT_DIR / 'round3_physics_and_coherence.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()

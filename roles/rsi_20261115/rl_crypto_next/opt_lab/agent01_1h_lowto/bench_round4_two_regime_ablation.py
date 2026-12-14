"""Round 4 Strictly Pre-2024 Two-Regime Controlled Ablation (2022H2 Bear Crash + 2023H2 Fold-0 Bull/Rotation).

100% strictly pre-2024 data ONLY (`<= 2023-12-31`). NEVER touches OOS (`>= 2024-01-01`).
Tests 1-at-a-time:
  R0: Baseline Mode B v2.2
  R1: Bellman Step-Credit Allocation + Attached Terminal DD
  R2: Antithetic Paired Envs (+eps/-eps + pair-mean DRO) + Fam3 drop_carry_p=0
  R3: Opt-05 Squeeze-Exempt Whipsaw + Ex-Ante Risk-Share HHI + Single-Coin Idio Tail4
  R4: Opt-04 Cross-Coin V-REx Group Invariance (K=4)
  Plus Fam3 PureBasis diagnostic (drop_carry_p=0 with/without derived c_basis_fip672h).
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    Fast1HCryptoEnv,
    eval_val_r6_metrics_batch_1h,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.derived_physics_1h import (
    augment_hourly_bundle_with_derived_physics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V2_FAMILIES,
    CVaRSHACConfig1HV2,
    train_cvar_shac_1h_v2_fold_seed,
)

OPT_DIR = Path(__file__).resolve().parent


def build_two_pre2024_regimes(ts: pd.DatetimeIndex) -> list[tuple[str, CryptoFoldSplit]]:
    """Build two strictly pre-2024 purged validation regimes: 2022H2 Bear Crash + 2023H2 Fold-0 Bull/Rotation."""
    # Regime A: 2022H2 Bear Crash (LUNA / 3AC / FTX onset) — strictly <= 2022-11-08!
    t_tr0 = int(np.searchsorted(ts, pd.Timestamp('2021-03-01')))
    t_tr1 = int(np.searchsorted(ts, pd.Timestamp('2022-05-01')))
    t_v0 = t_tr1 + 168  # exact 168h purge!
    t_v1 = int(np.searchsorted(ts, pd.Timestamp('2022-11-08')))
    split_2022 = CryptoFoldSplit(
        refit='2022-11-08',
        train_start=t_tr0,
        train_end=t_tr1,
        val_start=t_v0,
        val_end=t_v1,
        test_start=t_v1,
        test_end=min(t_v1 + 48, len(ts) - 1),
        purge_bars=168,
    )
    # Regime B: Exact Fold-0 purged val (2023-06-25 .. 2023-12-24) — strictly < 2024-01-01!
    split_2023 = compute_hourly_fold_splits(ts, REFITS)[0]
    assert ts[split_2022.val_end - 1] < pd.Timestamp('2024-01-01')
    assert ts[split_2023.val_end - 1] < pd.Timestamp('2024-01-01')
    return [
        ('2022H2_Bear', split_2022),
        ('2023H2_Bull', split_2023),
    ]


def eval_arm_on_regime(
    b_use,
    env_cached: Fast1HCryptoEnv,
    fam,
    split: CryptoFoldSplit,
    *,
    rc_overrides: dict,
    sc_overrides: dict,
    seeds: tuple[int, ...] = (301, 302, 303),
    n_iters: int = 16,
) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    ec = fam.build_env_cfg()
    rc = dataclasses.replace(fam.build_reward_cfg(), **rc_overrides)
    sc = fam.build_shac_cfg(
        CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, num_envs=8, horizon=48, total_iters=n_iters, critic_epochs=2)
    )
    sc.horizon, sc.total_iters, sc.num_envs, sc.critic_step_stride = 48, n_iters, 8, 4
    for k, v in sc_overrides.items():
        setattr(sc, k, v)

    idx = np.arange(split.val_start, split.val_end - 1)
    years_val = float(len(idx)) / 8760.0
    r = np.asarray(b_use.ret1[idx + 1], dtype=np.float64)
    f = np.asarray(b_use.funding[idx + 1], dtype=np.float64)

    ws, seed_sr1 = [], []
    for sd in seeds:
        _, _, fl = train_cvar_shac_1h_v2_fold_seed(b_use, split, ec, rc, sc, seed=sd, device='cpu', env_cached=env_cached)
        wv = fl['w_val_oos']
        ws.append(wv)
        vms = eval_val_r6_metrics_batch_1h(wv[None], b_use, split.val_start, split.val_end)
        seed_sr1.append(round(float(vms['sr1'][0]), 3))

    w_ens = np.mean(np.stack(ws, axis=0), axis=0).astype(np.float32)
    vm = eval_val_r6_metrics_batch_1h(w_ens[None], b_use, split.val_start, split.val_end)
    gr = np.sum(w_ens * (r - f), axis=1)
    sr0 = float(np.mean(gr) / max(np.std(gr, ddof=1), 1e-12) * math.sqrt(8760.0))
    to = float(np.abs(np.diff(w_ens, axis=0, prepend=0.0)).sum() / years_val)
    vecs = [w.reshape(-1) / max(np.linalg.norm(w), 1e-12) for w in ws]
    cos = float(np.mean([np.dot(vecs[i], vecs[j]) for i in range(len(seeds)) for j in range(len(seeds)) if i != j]))
    rec = {
        'val_sr0': round(sr0, 3),
        'val_sr1': round(float(vm['sr1'][0]), 3),
        'val_sr2': round(float(vm['sr2'][0]), 3),
        'val_mdd2_pct': round(float(-vm['mdd2'][0] * 100.0), 2),
        'val_to_x': round(to, 1),
        'seed_sr1': seed_sr1,
        'min_seed_sr1': round(float(min(seed_sr1)), 3),
        'seed_cos': round(cos, 3),
        'sec': round(time.perf_counter() - t0, 1),
    }
    return rec, w_ens


def main() -> None:
    b_raw = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    b_aug = augment_hourly_bundle_with_derived_physics(b_raw)
    regimes = build_two_pre2024_regimes(b_raw.timestamps)
    for rname, sp in regimes:
        print(
            f'Regime {rname}: train={b_raw.timestamps[sp.train_start].date()}..{b_raw.timestamps[sp.train_end].date()} '
            f'| val={b_raw.timestamps[sp.val_start].date()}..{b_raw.timestamps[sp.val_end-1].date()}'
        )

    # Pre-build cached Fast1HCryptoEnv once per family (huge speedup!)
    env_cache: dict[tuple[str, bool], Fast1HCryptoEnv] = {}
    for fam in MODE_B_V2_FAMILIES:
        fb = b_aug if fam.use_derived_physics else b_raw
        env_cache[(fam.name, fam.use_derived_physics)] = Fast1HCryptoEnv(
            fb, env_cfg=fam.build_env_cfg(), reward_cfg=fam.build_reward_cfg(), device='cpu'
        )
    # Also cache augmented env for Fam3 diagnostic!
    f3 = MODE_B_V2_FAMILIES[2]
    env_cache[(f3.name, True)] = Fast1HCryptoEnv(b_aug, env_cfg=f3.build_env_cfg(), reward_cfg=f3.build_reward_cfg(), device='cpu')

    arms = [
        ('R0_Base_v22', {}, {}),
        ('R1_Bellman_AttDD', {}, {'use_bellman_step_credit': True, 'attach_terminal_dd': True}),
        ('R2_Antithetic', {}, {'use_antithetic_envs': True}),
        ('R3_Opt05_CrashGuard', {'to_sq_exempt': 0.75, 'use_risk_share_hhi': True, 'w_idio_tail4': 0.020, 'idio_tail4_tau': 1.40}, {}),
        ('R4_Opt04_VRExCoin', {}, {'w_vrex_coin': 0.025, 'w_vrex_worst': 0.020, 'vrex_k_groups': 4}),
    ]

    results: dict = {'arms': {}, 'fam3_diag': {}}

    for arm_name, rc_ov, sc_ov in arms:
        print(f'\n=== ARM: {arm_name} ===')
        arm_dict: dict = {'by_regime': {}, 'summary_2reg': {}}
        all_sr1, all_sr2, all_mdd2, all_min_sd, all_cos, eq4_sr1, eq4_sr2, eq4_mdd2, eq4_to = [], [], [], [], [], [], [], [], []
        for rname, sp in regimes:
            reg_dict = {}
            w_list = []
            for fam in MODE_B_V2_FAMILIES:
                fb = b_aug if fam.use_derived_physics else b_raw
                env_c = env_cache[(fam.name, fam.use_derived_physics)]
                sc_local = dict(sc_ov)
                # R2 also checks sealing drop_carry_p=0 on PureBasis specialist Fam3
                if arm_name == 'R2_Antithetic' and fam.hard_mask_price and fam.hard_mask_crowd:
                    sc_local['drop_carry_p'] = 0.0
                rec, w_ens = eval_arm_on_regime(fb, env_c, fam, sp, rc_overrides=rc_ov, sc_overrides=sc_local, n_iters=16)
                reg_dict[fam.name] = rec
                w_list.append(w_ens)
                all_sr1.append(rec['val_sr1'])
                all_sr2.append(rec['val_sr2'])
                all_mdd2.append(rec['val_mdd2_pct'])
                all_min_sd.append(rec['min_seed_sr1'])
                all_cos.append(rec['seed_cos'])
                print(
                    f"  [{rname}] {fam.name:40s} | 1x={rec['val_sr1']:+.3f} 2x={rec['val_sr2']:+.3f} "
                    f"| TO={rec['val_to_x']:4.1f}x mdd2={rec['val_mdd2_pct']:6.2f}% | minSd={rec['min_seed_sr1']:+.3f} cos={rec['seed_cos']:+.3f}"
                )
            w_eq4 = np.mean(w_list, axis=0).astype(np.float32)
            vm4 = eval_val_r6_metrics_batch_1h(w_eq4[None], b_raw, sp.val_start, sp.val_end)
            years_v = float((sp.val_end - 1) - sp.val_start) / 8760.0
            to4 = float(np.abs(np.diff(w_eq4, axis=0, prepend=0.0)).sum() / years_v)
            eq4_rec = {
                'val_sr1': round(float(vm4['sr1'][0]), 3),
                'val_sr2': round(float(vm4['sr2'][0]), 3),
                'val_mdd2_pct': round(float(-vm4['mdd2'][0] * 100.0), 2),
                'val_to_x': round(to4, 1),
            }
            reg_dict['Eq4'] = eq4_rec
            eq4_sr1.append(eq4_rec['val_sr1'])
            eq4_sr2.append(eq4_rec['val_sr2'])
            eq4_mdd2.append(eq4_rec['val_mdd2_pct'])
            eq4_to.append(eq4_rec['val_to_x'])
            print(
                f"  [{rname}] {'Eq4_ModeB_v2_Ensemble':40s} | 1x={eq4_rec['val_sr1']:+.3f} 2x={eq4_rec['val_sr2']:+.3f} "
                f"| TO={eq4_rec['val_to_x']:4.1f}x mdd2={eq4_rec['val_mdd2_pct']:6.2f}%"
            )
            arm_dict['by_regime'][rname] = reg_dict

        arm_dict['summary_2reg'] = {
            'mean_fam_sr1': round(float(np.mean(all_sr1)), 3),
            'mean_fam_sr2': round(float(np.mean(all_sr2)), 3),
            'mean_fam_mdd2': round(float(np.mean(all_mdd2)), 2),
            'mean_min_seed_sr1': round(float(np.mean(all_min_sd)), 3),
            'mean_seed_cos': round(float(np.mean(all_cos)), 3),
            'eq4_mean_sr1': round(float(np.mean(eq4_sr1)), 3),
            'eq4_mean_sr2': round(float(np.mean(eq4_sr2)), 3),
            'eq4_worst_regime_sr2': round(float(min(eq4_sr2)), 3),
            'eq4_mean_mdd2': round(float(np.mean(eq4_mdd2)), 2),
            'eq4_mean_to': round(float(np.mean(eq4_to)), 1),
        }
        print(f"  >> 2-REGIME SUMMARY {arm_name}: {arm_dict['summary_2reg']}")
        results['arms'][arm_name] = arm_dict

    # Dedicated Fam3 PureBasis diagnostic across BOTH pre-2024 regimes!
    print('\n=== FAM3 PUREBASIS ROOT-CAUSE DIAGNOSTIC (2022H2 Bear + 2023H2 Bull) ===')
    for dlabel, use_aug, sc_ov in [
        ('Fam3_36o_dropCarry0', False, {'drop_carry_p': 0.0}),
        ('Fam3_44o_cBasisFip_dropCarry0', True, {'drop_carry_p': 0.0}),
        ('Fam3_44o_cBasisFip_dropCarry0_Anti', True, {'drop_carry_p': 0.0, 'use_antithetic_envs': True}),
    ]:
        fb = b_aug if use_aug else b_raw
        env_c = env_cache[(f3.name, use_aug)]
        dd = {}
        for rname, sp in regimes:
            rec, _ = eval_arm_on_regime(fb, env_c, f3, sp, rc_overrides={}, sc_overrides=sc_ov, n_iters=16)
            dd[rname] = rec
            print(
                f"  [{rname}] {dlabel:36s} | 1x={rec['val_sr1']:+.3f} 2x={rec['val_sr2']:+.3f} "
                f"| TO={rec['val_to_x']:4.1f}x mdd2={rec['val_mdd2_pct']:6.2f}% | seeds={rec['seed_sr1']} cos={rec['seed_cos']:+.3f}"
            )
        results['fam3_diag'][dlabel] = dd

    (OPT_DIR / 'round4_two_regime_ablation.json').write_text(json.dumps(results, indent=2) + '\n')
    print('\nSaved round4_two_regime_ablation.json')


if __name__ == '__main__':
    main()

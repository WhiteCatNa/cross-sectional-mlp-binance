"""Round 4B: 3-Seed Ensemble 6-Fold Full-Production-Projection Benchmark (4h V17.5 vs V15 & 2024-07 MDD Forensic).

Tests whether 3-seed ensembling + V17_ValGating eliminates single-seed variance on Fold `2024-07-01`
and achieves 6/6 positive folds AND simultaneous strict dominance over V15 across ALL metrics
(`1x/2x/3x SR`, `BE`, `Ann Ret`, `rawMDD`, `vmMDD`, `vmCalmar`, `vmUlcer`, `TO`, `ExKurt`, `L4`, `Top1`).
Strictly uses ONLY frozen <= 2026-09-01 bundle and double-purged pre-test validation windows!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    project_weights_v15_torch,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.benchmark_r3_nonlinear_6fold import (
    OddMLPPolicy,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_tail_dominance import (
    _eval_rich_metrics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)


def _train_and_rollout_seed(b16, env4: FastV15CryptoEnv, ecfg4: CryptoEnvConfig, sp, cfg: V17RewardConfig | None, seed_offset: int) -> np.ndarray:
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
    pol = OddMLPPolicy(F_dim, hidden=24, seed=900 + seed_offset)
    opt = torch.optim.AdamW(pol.parameters(), lr=0.012, weight_decay=2e-4)
    g_s = torch.Generator().manual_seed(1100 + seed_offset * 3)

    for _ in range(n_steps):
        t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
        opt.zero_grad(set_to_none=True)
        w_prev = torch.zeros((B, env4.N))
        dd_init = torch.full((B,), 0.018)
        eq_run, pk_run = 1.0 - dd_init, torch.ones(B)
        rw_state = RewardStateV13(
            equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 6, env4.N)), c_scale2_hist=torch.zeros((B, 6, env4.N)), hist_ptr=0,
        )
        w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = ([] for _ in range(10))
        traj_v15, disc = torch.zeros(B), 1.0
        for h in range(H):
            t_o = t_s + h
            t_r = torch.clamp(t_o + 1, max=env4.T - 1)
            al = env4.alive[t_o].float()
            cov_t = env4.cov_shrunk[t_o]
            eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
            if (h % reb) == 0:
                mu = pol(X_all[t_o], al)
                w_exec = project_weights_v15_torch(
                    mu, w_prev, al, env4.v_eff[t_o], cov_t, env4.p_corr[t_o], env4.mkt_beta[t_o],
                    eq_dd, env4.X_odd[t_o, :, 3], env4.X_odd[t_o, :, 4], env4.X_even[t_o, :, 8],
                    env4.v_ratio[t_o], ecfg4,
                    brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                    m_mkt_t=env4.m_mkt[t_o], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                )
            else:
                w_exec = w_prev * al
            w_pr = w_exec.detach() if h == 0 else w_prev
            if cfg is None:
                rew, rw_state = reward_step_v15_torch(
                    rw_state, w_exec, w_pr, env4.ret1[t_r], env4.funding[t_r], env4.vol_ref[t_o],
                    env4.v6[t_o], env4.mkt_beta[t_o], cov_t, al, v15_cfg, m_mkt_t=env4.m_mkt[t_o],
                )
                traj_v15 = traj_v15 + disc * rew
                disc *= 0.985
                eq_run, pk_run = rw_state.equity, rw_state.peak
            else:
                w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
                vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
                cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                with torch.no_grad():
                    nr = (w_exec * env4.ret1[t_r] - w_exec * env4.funding[t_r]).sum(dim=-1)
                    eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
                    pk_run = torch.maximum(pk_run, eq_run)
            w_prev = w_exec

        if cfg is None:
            loss = -(0.85 * traj_v15.mean() + 0.15 * torch.topk(traj_v15, k=B // 4, largest=False).values.mean())
        else:
            loss = compute_v17_trajectory_loss(
                torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.985, m_mkt_seq=torch.stack(mm_l, dim=1),
            )['actor_loss']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
        opt.step()

    with torch.no_grad():
        t0, t1 = int(sp.val_start), int(sp.val_end) - 1
        L = t1 - t0
        w_mat = np.zeros((L, env4.N), dtype=np.float64)
        w_prev = torch.zeros((1, env4.N))
        eq, pk = torch.ones((1,)), torch.ones((1,))
        for k in range(L):
            ti = t0 + k
            t_sl = slice(ti, ti + 1)
            al = env4.alive[t_sl].float()
            if (k % reb) == 0:
                eq_dd = torch.clamp(1.0 - eq / pk.clamp(min=1e-4), min=0.0)
                mu = pol(X_all[t_sl], al)
                w_exec = project_weights_v15_torch(
                    mu, w_prev, al, env4.v_eff[t_sl], env4.cov_shrunk[t_sl], env4.p_corr[t_sl],
                    env4.mkt_beta[t_sl], eq_dd, env4.X_odd[t_sl, :, 3], env4.X_odd[t_sl, :, 4],
                    env4.X_even[t_sl, :, 8], env4.v_ratio[t_sl], ecfg4,
                    brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                    m_mkt_t=env4.m_mkt[t_sl], apply_deadband=True,
                )
            else:
                w_exec = w_prev * al
            dw = torch.abs(w_exec - w_prev) * al
            nr = (
                (w_exec * env4.ret1[min(ti + 1, env4.T - 1)] - w_exec * env4.funding[min(ti + 1, env4.T - 1)]).sum(dim=-1)
                - 0.0004 * dw.sum(dim=-1) - 0.025 * (env4.vol_ref[t_sl] * (dw + 1e-12).pow(1.5)).sum(dim=-1)
            )
            eq = torch.clamp(eq * (1.0 + nr), min=0.05)
            pk = torch.maximum(pk, eq)
            w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
    return w_mat


def main() -> None:
    enforce_exact_fp32_cuda_v14()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00), device='cpu', use_prem42_mkt_vol=True)

    seeds_per_fold = 3
    presets = {
        'V15_FullProj_3S': None,
        'V17p5_FullProj_3S': V17RewardConfig.for_4h(),
    }
    base_vols: list[float | None] = [None] * len(splits)
    out = {}
    for pname, cfg in presets.items():
        folds = []
        per_seed_2024_07 = []
        for fi, sp in enumerate(splits):
            t0, t1 = int(sp.val_start), int(sp.val_end) - 1
            ws = [_train_and_rollout_seed(b16, env4, ecfg4, sp, cfg, fi * 17 + s * 101) for s in range(seeds_per_fold)]
            if sp.refit == '2024-07-01':
                for s, wm in enumerate(ws):
                    sm = _eval_rich_metrics(wm, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1), bars_per_year=BARS_PER_YEAR)
                    per_seed_2024_07.append({'seed_idx': s, 'sr_1x': sm['sr_1x'], 'sr_2x': sm['sr_2x'], 'raw_mdd_pct': sm['raw_mdd_pct'], 'ann_to_x': sm['ann_to_x'], 'ex_kurt': sm['excess_kurt_1x']})
            w_ens = np.mean(ws, axis=0)
            fm = _eval_rich_metrics(
                w_ens, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
                bars_per_year=BARS_PER_YEAR, target_vol_match=base_vols[fi],
            )
            if cfg is None:
                base_vols[fi] = fm['ann_vol_pct'] / 100.0
                fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
            fm['refit'] = sp.refit
            folds.append(fm)
        keys = [k for k in folds[0] if k != 'refit']
        out[pname] = {
            'pos1x': int(sum(1 for f in folds if f['sr_1x'] > 0)),
            'pos2x': int(sum(1 for f in folds if f['sr_2x'] > 0)),
            'mean_6fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
            'fold_2024_07_per_seed': per_seed_2024_07,
            'folds': folds,
        }

    out_path = Path(__file__).resolve().parent / 'benchmark_r4_multiseed_6fold.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== Round 4B: 3-Seed Ensemble 6-Fold Full Production Projection (4h) ===')
    for pname, d in out.items():
        m = d['mean_6fold']
        print(
            f"  {pname:18s} pos=({d['pos1x']}/6,{d['pos2x']}/6) 1x={m['sr_1x']:+.2f} 2x={m['sr_2x']:+.2f} 3x={m['sr_3x']:+.2f} BE={m['be_cost_mult']:4.1f}x"
            f" Ret={m['ann_ret_pct']:+5.1f}% rawMDD={m['raw_mdd_pct']:+.2f}% vmMDD={m['vm_mdd_pct']:+.2f}% vmCalm={m['vm_calmar_1x']:4.2f}"
            f" vmUlc={m['vm_ulcer_pct']:.2f}% TO={m['ann_to_x']:4.1f}x ExK={m['excess_kurt_1x']:4.1f} (L4={m['left_tail_m4']:.1f} R4={m['right_tail_m4']:.1f}) Top1={m['worst5_top1_coin_share']:.2f}"
        )
    print('\n=== Per-Fold 3-Seed Ensemble Breakdown ===')
    for fb, fv in zip(out['V15_FullProj_3S']['folds'], out['V17p5_FullProj_3S']['folds']):
        print(f"  {fv['refit']}: V15 1x={fb['sr_1x']:+.2f} 2x={fb['sr_2x']:+.2f} vmMDD={fb['vm_mdd_pct']:+.2f}% TO={fb['ann_to_x']:.1f} | V17.5 1x={fv['sr_1x']:+.2f} 2x={fv['sr_2x']:+.2f} vmMDD={fv['vm_mdd_pct']:+.2f}% TO={fv['ann_to_x']:.1f} ExK={fv['excess_kurt_1x']:.1f}")
    print('\n=== Fold 2024-07-01 Individual Seed Audit ===')
    for pname in presets:
        print(f'  {pname}:', out[pname]['fold_2024_07_per_seed'])
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()

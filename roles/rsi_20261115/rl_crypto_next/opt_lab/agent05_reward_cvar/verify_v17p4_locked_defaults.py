"""Final Round-2/3 Verification of LOCKED V17.4 Defaults (`V17RewardConfig.for_4h()`, `for_4h_high_be()`, `for_1h()`).

Produces exact autograd gradient ratios (normal & crash) + 3-fold purged-val metrics (raw & vol-matched MDD/Calmar/Ulcer,
left vs right 4th moment, ExKurt, BE, 0x/1x/2x/3x SR, TO, Top1 Share) + strict `tail4_single > 1.0` check.
Strictly uses ONLY frozen <= 2026-09-01 bundles and purged pre-test validation windows.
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
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.benchmark_v17_vs_v15_gradients import (
    audit_v17_1h_gradients,
    audit_v17_4h_gradients,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r2_strict_dominance import (
    _check_tail4_single_test_val,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_tail_dominance import (
    _eval_rich_metrics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)


def _eval_4h_locked(b16, env4, splits) -> dict:
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    presets = {
        'V15_Baseline': None,
        'V17p4_4h_Default': V17RewardConfig.for_4h(),
        'V17p4_4h_HighBE': V17RewardConfig.for_4h_high_be(),
    }
    base_vols = [None, None, None]
    out = {}
    for pname, cfg in presets.items():
        folds = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(777 + fi * 13)) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.03)
            g_s = torch.Generator().manual_seed(888 + fi * 17)
            for st in range(n_steps):
                prog = float(st) / float(max(n_steps - 1, 1))
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad()
                w_prev = torch.zeros((B, env4.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
                rw_state = RewardStateV13(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 6, env4.N)), c_scale2_hist=torch.zeros((B, 6, env4.N)), hist_ptr=0,
                )
                traj_v15, disc = torch.zeros(B), 1.0
                for h in range(H):
                    t_o = t_s + h
                    t_r = torch.clamp(t_o + 1, max=env4.T - 1)
                    al = env4.alive[t_o].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    cov_t = env4.cov_shrunk[t_o]
                    if (h % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_all[t_o], theta) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env4.v_eff[t_o].clamp(min=0.005).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = ((1.0 if h == 0 else 0.30) * w_tgt + (0.0 if h == 0 else 0.70) * w_prev) * al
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
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
                        vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                    w_prev = w_exec
                if cfg is None:
                    loss = -(0.85 * traj_v15.mean() + 0.15 * torch.topk(traj_v15, k=B // 4, largest=False).values.mean())
                else:
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.985,
                        m_mkt_seq=torch.stack(mm_l, dim=1), progress=prog,
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], 5.0)
                opt.step()

            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                w_mat = np.zeros((t1 - t0, env4.N), dtype=np.float64)
                w_prev = torch.zeros((1, env4.N))
                th = theta.detach()
                for k in range(t1 - t0):
                    ti = t0 + k
                    al = env4.alive[ti : ti + 1].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    if (k % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_all[ti : ti + 1], th) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env4.v_eff[ti : ti + 1].clamp(min=0.005).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env4.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.30 * w_tgt + 0.70 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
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
            'tail4_single_test': round(_check_tail4_single_test_val(cfg), 3) if cfg is not None else 0.0,
            'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
            'folds': folds,
        }
    return out


def _eval_1h_locked(b1h, env1, splits) -> dict:
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    rcfg_base = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    presets = {
        'ModeB_1h_Baseline': None,
        'V17p4_1h_Default': V17RewardConfig.for_1h(),
    }
    base_vols = [None, None, None]
    out = {}
    for pname, cfg in presets.items():
        folds = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(2026 + fi * 19)) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.035)
            g_s = torch.Generator().manual_seed(3030 + fi * 23)
            for _ in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad()
                w_prev = torch.zeros((B, env1.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
                rw_state = RewardState1H(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 12, env1.N)), c_scale2_hist=torch.zeros((B, 12, env1.N)),
                    hist_ptr=0, sq_window=12,
                )
                traj_base, disc = torch.zeros(B), 1.0
                for h in range(H):
                    t_o = t_s + h
                    t_r = torch.clamp(t_o + 1, max=env1.T - 1)
                    al = env1.alive[t_o].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    cov_t = env1.cov_shrunk[t_o]
                    if (h % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_odd[t_o], theta) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env1.v_eff[t_o].clamp(min=0.0025).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = ((1.0 if h == 0 else 0.22) * w_tgt + (0.0 if h == 0 else 0.78) * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_pr = w_exec.detach() if h == 0 else w_prev
                    if cfg is None:
                        rew, rw_state = reward_step_1h_torch(
                            rw_state, w_exec, w_pr, env1.ret1[t_r], env1.funding[t_r], env1.vol_ref[t_o],
                            env1.v6[t_o], env1.mkt_beta[t_o], cov_t, al, rcfg_base, m_mkt_t=env1.m_mkt[t_o],
                        )
                        traj_base = traj_base + disc * rew
                        disc *= 0.992
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env1.ret1[t_r]); fnd_l.append(env1.funding[t_r])
                        vr_l.append(env1.vol_ref[t_o]); v6_l.append(env1.v6[t_o]); mb_l.append(env1.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env1.m_mkt[t_o])
                    w_prev = w_exec
                if cfg is None:
                    loss = -(0.85 * traj_base.mean() + 0.15 * torch.topk(traj_base, k=B // 4, largest=False).values.mean())
                else:
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.992,
                        m_mkt_seq=torch.stack(mm_l, dim=1),
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], 5.0)
                opt.step()

            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                w_mat = np.zeros((t1 - t0, env1.N), dtype=np.float64)
                w_prev = torch.zeros((1, env1.N))
                th = theta.detach()
                for k in range(t1 - t0):
                    ti = t0 + k
                    al = env1.alive[ti : ti + 1].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    if (k % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_odd[ti : ti + 1], th) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env1.v_eff[ti : ti + 1].clamp(min=0.0025).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env1.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.22 * w_tgt + 0.78 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1),
                    bars_per_year=BARS_PER_YEAR_1H, fee_rate=0.0004, impact_coef=0.050,
                    target_vol_match=base_vols[fi],
                )
                if cfg is None:
                    base_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                fm['refit'] = sp.refit
                folds.append(fm)
        keys = [k for k in folds[0] if k != 'refit']
        out[pname] = {'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys}, 'folds': folds}
    return out


if __name__ == '__main__':
    enforce_exact_fp32_cuda_v14()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00), device='cpu', use_prem42_mkt_vol=True)

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20), device='cpu', use_prem168_mkt_vol=True)

    res = {
        'gradients_4h_normal': audit_v17_4h_gradients(env4, splits4[0], ecfg4, inject_crash=False),
        'gradients_4h_crash30': audit_v17_4h_gradients(env4, splits4[0], ecfg4, inject_crash=True),
        'gradients_1h_normal': audit_v17_1h_gradients(b1h, env1, splits1[0], ecfg1, inject_crash=False),
        'gradients_1h_crash15': audit_v17_1h_gradients(b1h, env1, splits1[0], ecfg1, inject_crash=True),
        'locked_4h_3fold_val': _eval_4h_locked(b16, env4, splits4),
        'locked_1h_3fold_val': _eval_1h_locked(b1h, env1, splits1),
    }
    (Path(__file__).resolve().parent / 'verify_v17p4_locked.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('=== LOCKED V17.4 4h 3-Fold Val ===')
    for k, d in res['locked_4h_3fold_val'].items():
        m = d['mean_3fold']
        print(f'  {k:20s} [t4={d["tail4_single_test"]:.2f}] 1x={m["sr_1x"]:+.2f} 2x={m["sr_2x"]:+.2f} 3x={m["sr_3x"]:+.2f} BE={m["be_cost_mult"]:.1f}x Ret={m["ann_ret_pct"]:+.1f}% rawMDD={m["raw_mdd_pct"]:+.2f}% vmMDD={m["vm_mdd_pct"]:+.2f}% vmCalm={m["vm_calmar_1x"]:.2f} vmUlc={m["vm_ulcer_pct"]:.2f}% TO={m["ann_to_x"]:.1f}x ExK={m["excess_kurt_1x"]:.1f} (L4={m["left_tail_m4"]:.1f} R4={m["right_tail_m4"]:.1f}) Top1={m["worst5_top1_coin_share"]:.2f}')
    print('\n=== LOCKED V17.4 1h 3-Fold Val ===')
    for k, d in res['locked_1h_3fold_val'].items():
        m = d['mean_3fold']
        print(f'  {k:20s} 1x={m["sr_1x"]:+.2f} 2x={m["sr_2x"]:+.2f} 3x={m["sr_3x"]:+.2f} BE={m["be_cost_mult"]:.1f}x Ret={m["ann_ret_pct"]:+.1f}% rawMDD={m["raw_mdd_pct"]:+.2f}% vmMDD={m["vm_mdd_pct"]:+.2f}% vmCalm={m["vm_calmar_1x"]:.2f} vmUlc={m["vm_ulcer_pct"]:.2f}% TO={m["ann_to_x"]:.1f}x ExK={m["excess_kurt_1x"]:.1f} (L4={m["left_tail_m4"]:.1f} R4={m["right_tail_m4"]:.1f}) Top1={m["worst5_top1_coin_share"]:.2f}')
    print('\n=== LOCKED V17.4 Gradient Ratios (ratio vs r_bud) ===')
    for gk in ('gradients_4h_normal', 'gradients_4h_crash30', 'gradients_1h_normal', 'gradients_1h_crash15'):
        t = res[gk]['terms']
        print(f'  {gk:22s}: loss={t["actor_loss"]["ratio_vs_rbud"]:.2f} maxdd={t["maxdd_softmax_pen"]["ratio_vs_rbud"]:.3f} ulc={t["ulcer_dur_pen"]["ratio_vs_rbud"]:.3f} k4={t["left_kurt4_pen"]["ratio_vs_rbud"]:.3f} idio4={t["idio_tail4_pen"]["ratio_vs_rbud"]:.3f} sqR={t["sq_roll_pen"]["ratio_vs_rbud"]:.3f} toQ={t["to_quad_pen"]["ratio_vs_rbud"]:.3f} toB={t["to_budget_pen"]["ratio_vs_rbud"]:.3f} hhi={t["conc_hhi_pen"]["ratio_vs_rbud"]:.3f}')

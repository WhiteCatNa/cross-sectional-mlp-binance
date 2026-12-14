"""Round 5B: Full 6-Fold Production-Projection Validation of V18_4h_SoftTO (3-Seed) AND ALL-6-Fold 1h Mode B v2!

Strictly uses ONLY frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`)
and double-purged pre-test validation windows (`2024-01..2026-07`). ZERO lockbox access!
  1. 4h: 3-Seed Ensemble of `V18_4h_SoftTO` across ALL 6 folds vs saved `V15_FullProj_3S` & `V17p5_FullProj_3S`!
  2. 1h: ALL 6 FOLDS (`2024-01..2026-07` incl. `2025-07`, `2026-01`, `2026-07/JulAug26`!) comparing
         `ModeB_1h_FullProj_BrakeV1` vs `V18_1h_FullProj_BrakeV2` (`l2_cs_tan` + `BrakeV2` `1.72/1.85`)!
"""
from __future__ import annotations

import json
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
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    _compute_1h_squeeze_trigger_torch,
    project_weights_1h_torch,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    _project_c0_v15_zc_torch,
    project_weights_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.benchmark_r3_nonlinear_6fold import (
    OddMLPPolicy,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_tail_dominance import (
    _eval_rich_metrics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    compute_1h_squeeze_trigger_v2_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
    compute_v18_trajectory_loss,
)


def _train_4h_v18_seed(b16, env4: FastV15CryptoEnv, ecfg4: CryptoEnvConfig, sp, cfg: V18RewardConfig, seed_offset: int) -> np.ndarray:
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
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
        w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = ([] for _ in range(10))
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
            w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
            vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
            cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
            with torch.no_grad():
                nr = (w_exec * env4.ret1[t_r] - w_exec * env4.funding[t_r]).sum(dim=-1)
                eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
                pk_run = torch.maximum(pk_run, eq_run)
            w_prev = w_exec
        loss = compute_v18_trajectory_loss(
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


def _run_1h_all6_full_proj(b1h, env1: Fast1HCryptoEnv, ecfg1: EnvConfig1H, splits) -> dict:
    """ALL 6 FOLDS (`2024-01..2026-07` purged val) on 1h Full Production Projection: ModeB v1 vs V18 Mode B v2!"""
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
    rcfg_base = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    a_cov = max(0.68, float(ecfg1.ema_alpha))
    presets = {
        'ModeB_1h_6F_BrakeV1': (None, False),
        'V18_1h_6F_BrakeV2': (V18RewardConfig.for_1h_v18(), True),
    }
    base_vols: list[float | None] = [None] * len(splits)
    out = {}
    for pname, (cfg, use_brake_v2) in presets.items():
        folds = []
        for fi, sp in enumerate(splits):
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            pol = OddMLPPolicy(F_dim, hidden=24, seed=1900 + fi * 17)
            opt = torch.optim.AdamW(pol.parameters(), lr=0.012, weight_decay=2e-4)
            g_s = torch.Generator().manual_seed(2100 + fi * 23)
            for _ in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad(set_to_none=True)
                w_prev = torch.zeros((B, env1.N))
                dd_init = torch.full((B,), 0.018)
                eq_run, pk_run = 1.0 - dd_init, torch.ones(B)
                rw_state = RewardState1H(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 12, env1.N)), c_scale2_hist=torch.zeros((B, 12, env1.N)),
                    hist_ptr=0, sq_window=12,
                )
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = ([] for _ in range(10))
                traj_base, disc = torch.zeros(B), 1.0
                for h in range(H):
                    t_o = t_s + h
                    t_r = torch.clamp(t_o + 1, max=env1.T - 1)
                    al = env1.alive[t_o].float()
                    cov_t = env1.cov_shrunk[t_o]
                    eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
                    if (h % reb) == 0:
                        mu = pol(X_odd[t_o], al)
                        w_exec = project_weights_1h_torch(
                            mu, w_prev, al, env1.v_eff[t_o], cov_t, env1.p_corr[t_o], env1.mkt_beta[t_o],
                            eq_dd, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o], ecfg1,
                            brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                            m_mkt_t=env1.m_mkt[t_o], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                        )
                    else:
                        trig = (
                            compute_1h_squeeze_trigger_v2_torch(w_prev, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o])
                            if use_brake_v2
                            else _compute_1h_squeeze_trigger_torch(w_prev, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o])
                        )
                        w_cov = w_prev * (1.0 - 0.35 * trig)
                        w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * al
                        w_exec = _project_c0_v15_zc_torch(w_cand, al, max_coin=ecfg1.max_coin, max_net=ecfg1.max_net, max_gross=ecfg1.max_gross, rel_share_cap=0.0, zero_center=True)
                    w_pr = w_exec.detach() if h == 0 else w_prev
                    if cfg is None:
                        rew, rw_state = reward_step_1h_torch(
                            rw_state, w_exec, w_pr, env1.ret1[t_r], env1.funding[t_r], env1.vol_ref[t_o],
                            env1.v6[t_o], env1.mkt_beta[t_o], cov_t, al, rcfg_base, m_mkt_t=env1.m_mkt[t_o],
                        )
                        traj_base = traj_base + disc * rew; disc *= 0.992
                        eq_run, pk_run = rw_state.equity, rw_state.peak
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env1.ret1[t_r]); fnd_l.append(env1.funding[t_r])
                        vr_l.append(env1.vol_ref[t_o]); v6_l.append(env1.v6[t_o]); mb_l.append(env1.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env1.m_mkt[t_o])
                        with torch.no_grad():
                            nr = (w_exec * env1.ret1[t_r] - w_exec * env1.funding[t_r]).sum(dim=-1)
                            eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
                            pk_run = torch.maximum(pk_run, eq_run)
                    w_prev = w_exec
                if cfg is None:
                    loss = -(0.85 * traj_base.mean() + 0.15 * torch.topk(traj_base, k=B // 4, largest=False).values.mean())
                else:
                    loss = compute_v18_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.992, m_mkt_seq=torch.stack(mm_l, dim=1),
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
                opt.step()

            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                L = t1 - t0
                w_mat = np.zeros((L, env1.N), dtype=np.float64)
                w_prev = torch.zeros((1, env1.N))
                eq, pk = torch.ones((1,)), torch.ones((1,))
                off_tot, off_fire = 0, 0
                for k in range(L):
                    ti = t0 + k
                    t_sl = slice(ti, ti + 1)
                    al = env1.alive[t_sl].float()
                    if (k % reb) == 0:
                        eq_dd = torch.clamp(1.0 - eq / pk.clamp(min=1e-4), min=0.0)
                        mu = pol(X_odd[t_sl], al)
                        w_exec = project_weights_1h_torch(
                            mu, w_prev, al, env1.v_eff[t_sl], env1.cov_shrunk[t_sl], env1.p_corr[t_sl],
                            env1.mkt_beta[t_sl], eq_dd, env1.mom6[t_sl], env1.mom24[t_sl], env1.oi_d24[t_sl],
                            env1.v_ratio[t_sl], ecfg1,
                            brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                            m_mkt_t=env1.m_mkt[t_sl], apply_deadband=True,
                        )
                    else:
                        trig = (
                            compute_1h_squeeze_trigger_v2_torch(w_prev, env1.mom6[t_sl], env1.mom24[t_sl], env1.oi_d24[t_sl], env1.v_ratio[t_sl])
                            if use_brake_v2
                            else _compute_1h_squeeze_trigger_torch(w_prev, env1.mom6[t_sl], env1.mom24[t_sl], env1.oi_d24[t_sl], env1.v_ratio[t_sl])
                        )
                        off_tot += 1
                        if bool((trig > 0.18).any().item()):
                            off_fire += 1
                        w_cov = w_prev * (1.0 - 0.35 * trig)
                        w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * al
                        w_exec = _project_c0_v15_zc_torch(w_cand, al, max_coin=ecfg1.max_coin, max_net=ecfg1.max_net, max_gross=ecfg1.max_gross, rel_share_cap=0.0, zero_center=True)
                    dw = torch.abs(w_exec - w_prev) * al
                    nr = (
                        (w_exec * env1.ret1[min(ti + 1, env1.T - 1)] - w_exec * env1.funding[min(ti + 1, env1.T - 1)]).sum(dim=-1)
                        - 0.0004 * dw.sum(dim=-1) - 0.050 * (env1.vol_ref[t_sl] * (dw + 1e-12).pow(1.5)).sum(dim=-1)
                    )
                    eq = torch.clamp(eq * (1.0 + nr), min=0.05)
                    pk = torch.maximum(pk, eq)
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1),
                    bars_per_year=8760.0, impact_coef=0.050, target_vol_match=base_vols[fi],
                )
                if cfg is None:
                    base_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                fm['off_reb_brake_fire_pct'] = round(100.0 * off_fire / max(off_tot, 1), 2)
                fm['refit'] = sp.refit
                folds.append(fm)
        keys = [k for k in folds[0] if k != 'refit']
        out[pname] = {
            'pos1x': int(sum(1 for f in folds if f['sr_1x'] > 0)),
            'pos2x': int(sum(1 for f in folds if f['sr_2x'] > 0)),
            'mean_6fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
            'folds': folds,
        }
    return out


def main() -> None:
    enforce_exact_fp32_cuda_v14()
    base_dir = Path(__file__).resolve().parent
    prev_4h = json.loads((base_dir / 'benchmark_r4_multiseed_6fold.json').read_text())
    base_vols_4h = [f['ann_vol_pct'] / 100.0 for f in prev_4h['V15_FullProj_3S']['folds']]

    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00), device='cpu', use_prem42_mkt_vol=True)

    cfg_soft = V18RewardConfig.for_4h_soft_to_v18()
    folds_4h = []
    for fi, sp in enumerate(splits4):
        t0, t1 = int(sp.val_start), int(sp.val_end) - 1
        ws = [_train_4h_v18_seed(b16, env4, ecfg4, sp, cfg_soft, fi * 17 + s * 101) for s in range(3)]
        fm = _eval_rich_metrics(
            np.mean(ws, axis=0), b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
            bars_per_year=BARS_PER_YEAR, target_vol_match=base_vols_4h[fi],
        )
        fm['refit'] = sp.refit
        folds_4h.append(fm)
    keys4 = [k for k in folds_4h[0] if k != 'refit']
    res_4h = {
        'V15_FullProj_3S': prev_4h['V15_FullProj_3S'],
        'V17p5_FullProj_3S': prev_4h['V17p5_FullProj_3S'],
        'V18_SoftTO_3S': {
            'pos1x': int(sum(1 for f in folds_4h if f['sr_1x'] > 0)),
            'pos2x': int(sum(1 for f in folds_4h if f['sr_2x'] > 0)),
            'mean_6fold': {k: round(float(np.mean([f[k] for f in folds_4h])), 3) for k in keys4},
            'folds': folds_4h,
        },
    }

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20), device='cpu', use_prem168_mkt_vol=True)
    res_1h = _run_1h_all6_full_proj(b1h, env1, ecfg1, splits1)

    out_path = base_dir / 'benchmark_r5_v18_6fold_all.json'
    out_path.write_text(json.dumps({'4h_3seed_6fold': res_4h, '1h_all6_fullproj': res_1h}, indent=2), encoding='utf-8')

    print('=== Round 5B-1: 4h 3-Seed Ensemble ALL-6-Fold Full Production Projection ===')
    for pname, d in res_4h.items():
        m = d['mean_6fold']
        print(f"  {pname:18s} pos=({d['pos1x']}/6,{d['pos2x']}/6) 1x={m['sr_1x']:+.2f} 2x={m['sr_2x']:+.2f} 3x={m['sr_3x']:+.2f} BE={m['be_cost_mult']:4.1f}x Ret={m['ann_ret_pct']:+5.1f}% rawMDD={m['raw_mdd_pct']:+.2f}% vmMDD={m['vm_mdd_pct']:+.2f}% vmCalm={m['vm_calmar_1x']:4.2f} vmUlc={m['vm_ulcer_pct']:.2f}% TO={m['ann_to_x']:4.1f}x ExK={m['excess_kurt_1x']:4.1f} (L4={m['left_tail_m4']:.1f}) Top1={m['worst5_top1_coin_share']:.2f}")
    print('  4h V18_SoftTO_3S per-fold:')
    for fb, fv in zip(res_4h['V15_FullProj_3S']['folds'], folds_4h):
        print(f"    {fv['refit']}: V15 1x={fb['sr_1x']:+.2f} 2x={fb['sr_2x']:+.2f} vmMDD={fb['vm_mdd_pct']:+.2f}% | V18_SoftTO 1x={fv['sr_1x']:+.2f} 2x={fv['sr_2x']:+.2f} vmMDD={fv['vm_mdd_pct']:+.2f}% TO={fv['ann_to_x']:.1f}x ExK={fv['excess_kurt_1x']:.1f}")

    print('\n=== Round 5B-2: 1h ALL-6-Fold Full Production Projection (BrakeV1 vs V18 BrakeV2) ===')
    for pname, d in res_1h.items():
        m = d['mean_6fold']
        print(f"  {pname:20s} pos=({d['pos1x']}/6,{d['pos2x']}/6) fire={m['off_reb_brake_fire_pct']:4.1f}% 1x={m['sr_1x']:+.2f} 2x={m['sr_2x']:+.2f} 3x={m['sr_3x']:+.2f} BE={m['be_cost_mult']:4.1f}x Ret={m['ann_ret_pct']:+5.1f}% rawMDD={m['raw_mdd_pct']:+.2f}% vmMDD={m['vm_mdd_pct']:+.2f}% vmCalm={m['vm_calmar_1x']:4.2f} vmUlc={m['vm_ulcer_pct']:.2f}% TO={m['ann_to_x']:5.1f}x ExK={m['excess_kurt_1x']:4.1f} (L4={m['left_tail_m4']:.1f}) Top1={m['worst5_top1_coin_share']:.2f}")
    print('  1h ALL-6-Fold per-fold:')
    for fb, fv in zip(res_1h['ModeB_1h_6F_BrakeV1']['folds'], res_1h['V18_1h_6F_BrakeV2']['folds']):
        print(f"    {fv['refit']}: MB1h 1x={fb['sr_1x']:+.2f} 2x={fb['sr_2x']:+.2f} vmMDD={fb['vm_mdd_pct']:+.2f}% TO={fb['ann_to_x']:5.1f}x | V18 1x={fv['sr_1x']:+.2f} 2x={fv['sr_2x']:+.2f} vmMDD={fv['vm_mdd_pct']:+.2f}% TO={fv['ann_to_x']:5.1f}x fire={fv['off_reb_brake_fire_pct']:.1f}%")
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()

"""Strictly Pre-2024 Gradient-Flow, Seed-Coherence & Fold-0 Purged-Val Benchmark (Mode B v1 vs v2.1).

Strictly operates on Fold-0 pre-2024 data ONLY (`train <= 2023-06-15`, purged `val 2023-06-22..2023-12-24`).
NEVER touches any OOS (`>= 2024-01-01`) or external lockbox data!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    CVaRSHACConfig1H,
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    build_1h_actor,
    eval_val_r6_metrics_batch_1h,
    train_cvar_shac_1h_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V2_FAMILIES,
    CVaRSHACConfig1HV2,
    build_1h_v2_actor,
    compute_attached_trajectory_penalties_1h_v2,
    project_weights_1h_v2_torch,
    reward_step_1h_v2_torch,
    train_cvar_shac_1h_v2_fold_seed,
)

OPT_DIR = Path(__file__).resolve().parent


def _grad_norm_of_term(loss_term: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss_term, params, retain_graph=True, allow_unused=True)
    sq = sum(float((g.detach() ** 2).sum().item()) for g in grads if g is not None)
    return math.sqrt(sq)


def audit_v2_gradient_ratios(bundle, split0) -> dict:
    """Measure exact autograd gradient ratios of every Mode B v2.1 objective term vs `r_bud` on Fold-0 train."""
    fam = MODE_B_V2_FAMILIES[0]
    ecfg = fam.build_env_cfg()
    rcfg = fam.build_reward_cfg()
    scfg = fam.build_shac_cfg(CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, num_envs=8, horizon=48))
    env = Fast1HCryptoEnv(bundle, env_cfg=ecfg, reward_cfg=rcfg, device='cpu')
    torch.manual_seed(42)
    actor = build_1h_v2_actor(scfg, bundle.odd_names, bundle.even_names, device='cpu')
    actor.train()
    params = [p for p in actor.parameters() if p.requires_grad]

    B, H, reb = 8, 48, ecfg.rebalance_bars
    t_starts = torch.linspace(split0.train_start + 500, split0.train_end - 500, B).long()
    w_prev = torch.zeros((B, env.N), dtype=torch.float32)
    dw_last = torch.zeros_like(w_prev)
    dd_init = torch.full((B,), 0.02, dtype=torch.float32)
    rw_state = RewardState1H.zeros(B, env.N, torch.device('cpu'), sq_window=rcfg.sq_window_bars)
    rw_state.equity = 1.0 - dd_init
    rw_state.ema_dd = dd_init

    # Differentiable warm-start w_prev (matches Mode B v2.1 trainer!)
    t_pre = t_starts - reb
    so0, se0 = env.build_obs_fast(t_pre, w_prev, dw_last, dd_init, torch.zeros(B), 0)
    mu0, tau0 = actor(so0, se0, micro_scale=1.0)
    w_prev = project_weights_1h_v2_torch(
        mu0, w_prev, env.alive[t_pre].float(), env.v_eff[t_pre], env.vol_ref[t_pre],
        env.cov_shrunk[t_pre], env.p_corr[t_pre], env.mkt_beta[t_pre], dd_init,
        env.mom6[t_pre], env.mom24[t_pre], env.oi_d24[t_pre], env.v_ratio[t_pre],
        ecfg, tau_mult=tau0, ema_alpha_override=1.0, apply_deadband=False,
    )

    r_bud_sum = torch.zeros(B)
    cost_pen_sum = torch.zeros(B)
    conc_pen_sum = torch.zeros(B)
    gross_seq, cost1_seq, dw_seq = [], [], []

    for h in range(H):
        t_obs = t_starts + h
        t_ret = t_obs + 1
        eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_t = env.cov_shrunk[t_obs]
        p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
        port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
        so, se = env.build_obs_fast(t_obs, w_prev, dw_last, eq_dd, port_vol, h)
        al = env.alive[t_obs].float()
        is_reb = (h % reb) == 0
        if is_reb:
            mu, tau_m = actor(so, se, micro_scale=1.0)
            w_exec = project_weights_1h_v2_torch(
                mu, w_prev, al, env.v_eff[t_obs], env.vol_ref[t_obs], cov_t, env.p_corr[t_obs],
                env.mkt_beta[t_obs], eq_dd, env.mom6[t_obs], env.mom24[t_obs], env.oi_d24[t_obs],
                env.v_ratio[t_obs], ecfg, tau_mult=tau_m, apply_deadband=True,
            )
            dw_last = w_exec - w_prev
        else:
            w_exec = w_prev * al
        _, rw_state, comp = reward_step_1h_v2_torch(
            rw_state, w_exec, w_prev, env.ret1[t_ret], env.funding[t_ret], env.vol_ref[t_obs],
            env.v6[t_obs], env.mkt_beta[t_obs], cov_t, al, rcfg, is_rebalance_bar=is_reb, return_components=True
        )
        r_bud_sum = r_bud_sum + comp['r_bud']
        cost_pen_sum = cost_pen_sum + comp['cost_pen']
        conc_pen_sum = conc_pen_sum + comp['conc_pen']
        gross_seq.append(comp['gross_ret'])
        cost1_seq.append(comp['cost_1x'])
        dw_seq.append(comp['dw_l1'])
        w_prev = w_exec

    traj_pens = compute_attached_trajectory_penalties_1h_v2(
        torch.stack(gross_seq, dim=1), torch.stack(cost1_seq, dim=1), torch.stack(dw_seq, dim=1), rcfg, dd_init=dd_init
    )
    g_rbud = _grad_norm_of_term(r_bud_sum.mean(), params)
    g_cost = _grad_norm_of_term(cost_pen_sum.mean(), params)
    g_conc = _grad_norm_of_term(conc_pen_sum.mean(), params)
    g_dd = _grad_norm_of_term(traj_pens['dd_stress'].mean(), params)
    g_stress = _grad_norm_of_term(traj_pens['stress_pen'].mean(), params)
    g_tobud = _grad_norm_of_term(traj_pens['to_budget_pen'].mean(), params)

    # Check per-module gradient health on full objective
    tot_obj = -(r_bud_sum - cost_pen_sum - conc_pen_sum - traj_pens['total_traj_pen']).mean()
    tot_obj.backward()
    mod_grads = {}
    for name, mod in [
        ('enc_macro_price', actor.enc_macro_price),
        ('enc_macro_carry', actor.enc_macro_carry),
        ('enc_macro_crowd', actor.enc_macro_crowd),
        ('enc_micro', actor.enc_micro),
        ('micro_gate', actor.micro_gate),
        ('deadzone_head', actor.deadzone_head),
        ('router', actor.router),
    ]:
        gn = math.sqrt(sum(float((p.grad ** 2).sum().item()) for p in mod.parameters() if p.grad is not None))
        mod_grads[name] = round(gn, 6)

    return {
        'traj_to_ann_at_init': round(float(traj_pens['to_ann_mean'].item()), 2),
        'grad_norm_r_bud': round(g_rbud, 5),
        'ratio_cost_plus_dwquad_vs_rbud': round(g_cost / max(g_rbud, 1e-12), 4),
        'ratio_attached_dd_vs_rbud': round(g_dd / max(g_rbud, 1e-12), 4),
        'ratio_multicost_stress_vs_rbud': round(g_stress / max(g_rbud, 1e-12), 4),
        'ratio_to_budget_barrier_vs_rbud': round(g_tobud / max(g_rbud, 1e-12), 4),
        'ratio_active_hhi_vs_rbud': round(g_conc / max(g_rbud, 1e-12), 4),
        'module_grad_norms': mod_grads,
    }


def benchmark_fold0_purged_val_v1_vs_v2(bundle, split0) -> dict:
    """Fast 8-iter x 3-seed Fold-0 strictly pre-2024 purged-val comparison (Mode B v1 vs Mode B v2.1)."""
    seeds = (301, 302, 303)
    L_val = (split0.val_end - 1) - split0.val_start
    years_val = float(L_val) / float(BARS_PER_YEAR_1H)

    def _eval_weights_val(w_list: list[np.ndarray], reb: int) -> dict:
        wb = np.stack(w_list, axis=0)
        vm = eval_val_r6_metrics_batch_1h(wb, bundle, split0.val_start, split0.val_end)
        # Equal-weight 3-seed blend on purged val
        w_ens = np.mean(wb, axis=0, keepdims=True)
        vm_ens = eval_val_r6_metrics_batch_1h(w_ens, bundle, split0.val_start, split0.val_end)
        # Compute 0x SR & TO on purged val
        idx = np.arange(split0.val_start, split0.val_end - 1)
        r = np.asarray(bundle.ret1[idx + 1], dtype=np.float64)
        f = np.asarray(bundle.funding[idx + 1], dtype=np.float64)
        gr = np.sum(w_ens[0] * (r - f), axis=1)
        sd0 = float(np.std(gr, ddof=1))
        sr0 = float(np.mean(gr) / sd0 * math.sqrt(float(BARS_PER_YEAR_1H))) if sd0 > 1e-12 else 0.0

        tos_seed = []
        vecs = []
        for w in w_list:
            dw = np.abs(np.diff(w, axis=0, prepend=0.0)).sum(axis=1)
            tos_seed.append(float(dw.sum() / years_val))
            v = w.reshape(-1).astype(np.float64)
            vecs.append(v / max(float(np.linalg.norm(v)), 1e-12))
        cos_off = [float(np.dot(vecs[i], vecs[j])) for i in range(len(vecs)) for j in range(len(vecs)) if i != j]
        dw_ens = np.abs(np.diff(w_ens[0], axis=0, prepend=0.0)).sum(axis=1)
        return {
            'ens_val_sr0': round(sr0, 4),
            'ens_val_sr1': round(float(vm_ens['sr1'][0]), 4),
            'ens_val_sr2': round(float(vm_ens['sr2'][0]), 4),
            'ens_val_mdd2_pct': round(float(-vm_ens['mdd2'][0] * 100.0), 2),
            'ens_val_to_x': round(float(dw_ens.sum() / years_val), 2),
            'ens_mean_gross': round(float(np.abs(w_ens[0]).sum(axis=1).mean()), 4),
            'mean_seed_sr1': round(float(np.mean(vm['sr1'])), 4),
            'mean_seed_to_x': round(float(np.mean(tos_seed)), 2),
            'seed_pairwise_cos': round(float(np.mean(cos_off)), 4),
        }

    # 1. Mode B v1 (H1_Fam1 config, tiny CPU micro-budget: d=32, envs=8, H=24, iters=8)
    t0 = time.perf_counter()
    ec1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010)
    rc1 = RewardConfig1H(w_cost_extra=1.20)
    sc1 = CVaRSHACConfig1H(d_model=32, d_critic=32, num_envs=8, horizon=24, total_iters=8, critic_epochs=2)
    env1 = Fast1HCryptoEnv(bundle, env_cfg=ec1, reward_cfg=rc1, device='cpu')
    w_v1 = []
    for sd in seeds:
        _, _, fl = train_cvar_shac_1h_fold_seed(bundle, split0, ec1, rc1, sc1, seed=sd, device='cpu', env_cached=env1)
        w_v1.append(fl['w_val_oos'])
    res_v1 = _eval_weights_val(w_v1, 6)
    res_v1['elapsed_sec'] = round(time.perf_counter() - t0, 2)

    # 2. Mode B v2.1 (Fam1 reb=12h & Fam2 reb=24h, same tiny CPU micro-budget: d=32, envs=8, H=48, iters=8)
    out = {'ModeB_v1_H1_Fam1_8iter': res_v1}
    for fam in (MODE_B_V2_FAMILIES[0], MODE_B_V2_FAMILIES[1], MODE_B_V2_FAMILIES[3]):
        t0 = time.perf_counter()
        ec2, rc2 = fam.build_env_cfg(), fam.build_reward_cfg()
        sc2 = fam.build_shac_cfg(CVaRSHACConfig1HV2(d_model=32, d_critic=32, d_micro=16, num_envs=8, horizon=48, total_iters=8, critic_epochs=2))
        # Override to exact 8-iter, H=48 for fair apples-to-apples tiny CPU micro-benchmark
        sc2.horizon = 48
        sc2.total_iters = 8
        sc2.num_envs = 8
        sc2.critic_step_stride = 4
        env2 = Fast1HCryptoEnv(bundle, env_cfg=ec2, reward_cfg=rc2, device='cpu')
        w_v2 = []
        for sd in seeds:
            _, _, fl = train_cvar_shac_1h_v2_fold_seed(bundle, split0, ec2, rc2, sc2, seed=sd, device='cpu', env_cached=env2)
            w_v2.append(fl['w_val_oos'])
        r2 = _eval_weights_val(w_v2, ec2.rebalance_bars)
        r2['elapsed_sec'] = round(time.perf_counter() - t0, 2)
        out[f'{fam.name}_8iter'] = r2
    return out


def main() -> None:
    bundle = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    split0 = compute_hourly_fold_splits(bundle.timestamps, REFITS)[0]
    print(f'Fold-0 strictly pre-2024: train=[{bundle.timestamps[split0.train_start]}..{bundle.timestamps[split0.train_end]}] '
          f'purged_val=[{bundle.timestamps[split0.val_start]}..{bundle.timestamps[split0.val_end-1]}]')
    g_audit = audit_v2_gradient_ratios(bundle, split0)
    print('\n=== MODE B v2.1 GRADIENT AUDIT (Fold-0 Train) ===')
    print(json.dumps(g_audit, indent=2))
    dyn = benchmark_fold0_purged_val_v1_vs_v2(bundle, split0)
    print('\n=== FOLD-0 PURGED-VAL 8-ITER x 3-SEED MICRO-BENCHMARK (STRICTLY PRE-2024!) ===')
    for k, v in dyn.items():
        print(
            f"{k:46s} | val 0x={v['ens_val_sr0']:+.3f} 1x={v['ens_val_sr1']:+.3f} 2x={v['ens_val_sr2']:+.3f} "
            f"| TO={v['ens_val_to_x']:5.1f}x (seed={v['mean_seed_to_x']:5.1f}x) | gross={v['ens_mean_gross']:.3f} "
            f"| seed_cos={v['seed_pairwise_cos']:+.3f} | {v['elapsed_sec']:.1f}s"
        )
    (OPT_DIR / 'round2_grad_and_fold0_val.json').write_text(
        json.dumps({'gradient_audit': g_audit, 'fold0_purged_val_benchmark': dyn}, indent=2) + '\n'
    )


if __name__ == '__main__':
    main()

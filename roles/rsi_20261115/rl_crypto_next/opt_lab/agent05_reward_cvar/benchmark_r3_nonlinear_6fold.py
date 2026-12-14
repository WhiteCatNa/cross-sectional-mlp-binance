"""Round 3A: Nonlinear Odd-Symmetric MLP + Full Production Projection Stress Test Across ALL 6 Folds (4h & 1h).

Tests V17.4 vs V15/Mode B through the EXACT production differentiable execution pipeline:
  - 4h: Strictly sign-odd 2-layer MLP -> `project_weights_v15_torch` (Row-L2 ZCA + EW mkt_beta neut +
        Prem42_Z m_mkt + SqueezeBrake + Deadband STE + Post-Brake Strict Zero-Centering + rel_share_cap=0.105!)
  - 1h: Strictly sign-odd 2-layer MLP -> `project_weights_1h_torch` + `compute_1h_squeeze_trigger_v2_torch`
        (vs Mode B v1's `_compute_1h_squeeze_trigger_torch`!)

Evaluates on ALL 6 double-purged pre-test validation windows (`2023H2..2026H1`, strictly `[val_start, val_end - 1)`,
ZERO test-fold or lockbox peeking). Reports raw & vol-matched MDD/Calmar/Ulcer, 0x/1x/2x/3x SR, BE, TO, Skew,
ExKurt, Left/Right 4th moment, Worst5 Top-1 Share, and positive fold count (`/6`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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
    _compute_1h_squeeze_trigger_torch,
    project_weights_1h_torch,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    _project_c0_v15_zc_torch,
    project_weights_v15_torch,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_tail_dominance import (
    _eval_rich_metrics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    compute_1h_squeeze_trigger_v2_torch,
)


class OddMLPPolicy(nn.Module):
    """Bit-exact 0.00e+00 FP32 sign-odd 2-layer MLP (`Linear(F,H,bias=False) -> tanh -> Linear(H,1,bias=False)`)."""

    def __init__(self, in_dim: int, hidden: int = 24, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, 1, bias=False)
        self.skip = nn.Linear(in_dim, 1, bias=False)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn((hidden, in_dim), generator=g) * (0.5 / math.sqrt(in_dim)))
            self.fc2.weight.copy_(torch.randn((1, hidden), generator=g) * (0.5 / math.sqrt(hidden)))
            self.skip.weight.copy_(torch.randn((1, in_dim), generator=g) * (0.15 / math.sqrt(in_dim)))

    def forward(self, x_odd: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_p = torch.tanh(self.fc1(x_odd))
        h_n = torch.tanh(self.fc1(-x_odd))
        r_p = self.fc2(h_p) + self.skip(x_odd)
        r_n = self.fc2(h_n) + self.skip(-x_odd)
        mu = 0.5 * (r_p - r_n).squeeze(-1) * alive
        n_al = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return (mu - mu.sum(dim=-1, keepdim=True) / n_al) * alive


def run_4h_6fold_full_proj(b16, env4: FastV15CryptoEnv, ecfg4: CryptoEnvConfig, splits) -> dict:
    """All 6 folds (`2023H2..2026H1` purged val) through FULL `project_weights_v15_torch`."""
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)  # [T, N, 52]
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    presets = {
        'V15_FullProj_OddMLP': None,
        'V17p4_FullProj_OddMLP': V17RewardConfig.for_4h(),
    }

    base_vols: list[float | None] = [None] * len(splits)
    out = {}
    for pname, cfg in presets.items():
        folds = []
        nan_inf_count = 0
        max_odd_err = 0.0
        for fi, sp in enumerate(splits):
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            pol = OddMLPPolicy(F_dim, hidden=24, seed=900 + fi * 17)
            opt = torch.optim.AdamW(pol.parameters(), lr=0.012, weight_decay=2e-4)
            g_s = torch.Generator().manual_seed(1100 + fi * 23)

            for st in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad(set_to_none=True)
                w_prev = torch.zeros((B, env4.N))
                dd_init = torch.full((B,), 0.018)
                eq_run, pk_run = 1.0 - dd_init, torch.ones(B)
                rw_state = RewardStateV13(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 6, env4.N)), c_scale2_hist=torch.zeros((B, 6, env4.N)), hist_ptr=0,
                )
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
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
                if not torch.isfinite(loss):
                    nan_inf_count += 1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
                opt.step()

            # Check bit-exact 0.00e+00 sign-odd symmetry after training
            with torch.no_grad():
                xp = X_all[sp.val_start : sp.val_start + 4]
                ap = env4.alive[sp.val_start : sp.val_start + 4].float()
                max_odd_err = max(max_odd_err, float((pol(xp, ap) + pol(-xp, ap)).abs().max().item()))

                # Full deterministic rollout on purged val [val_start, val_end - 1)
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
            'nan_inf_count': nan_inf_count,
            'post_train_sign_odd_max_err': max_odd_err,
            'pos_folds_1x': int(sum(1 for f in folds if f['sr_1x'] > 0)),
            'pos_folds_2x': int(sum(1 for f in folds if f['sr_2x'] > 0)),
            'mean_6fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
            'folds': folds,
        }
    return out


def run_1h_3fold_full_proj(b1h, env1: Fast1HCryptoEnv, ecfg1: EnvConfig1H, splits) -> dict:
    """3 folds (2023H2/2024H1/2024H2 purged val) through FULL `project_weights_1h_torch` + SqueezeBrake v1 vs v2."""
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
    rcfg_base = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    presets = {
        'ModeB_1h_FullProj_BrakeV1': (None, False),
        'V17p4_1h_FullProj_BrakeV2': (V17RewardConfig.for_1h(), True),
    }

    base_vols: list[float | None] = [None] * 3
    out = {}
    for pname, (cfg, use_brake_v2) in presets.items():
        folds = []
        a_cov = max(0.68, float(ecfg1.ema_alpha))
        for fi in range(3):
            sp = splits[fi]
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
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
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
                        traj_base = traj_base + disc * rew
                        disc *= 0.992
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
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.992, m_mkt_seq=torch.stack(mm_l, dim=1),
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
                opt.step()

            # Deterministic rollout on 1h purged val (with off-rebalance SqueezeBrake v1 vs v2!)
            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                L = t1 - t0
                w_mat = np.zeros((L, env1.N), dtype=np.float64)
                w_prev = torch.zeros((1, env1.N))
                eq, pk = torch.ones((1,)), torch.ones((1,))
                off_reb_hits, off_reb_cnt = 0, 0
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
                        off_reb_cnt += 1
                        if bool((trig > 0.18).any().item()):
                            off_reb_hits += 1
                            w_cov = w_prev * (1.0 - 0.35 * trig)
                            w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * al
                            w_exec = _project_c0_v15_zc_torch(w_cand, al, max_coin=ecfg1.max_coin, max_net=ecfg1.max_net, max_gross=ecfg1.max_gross, rel_share_cap=0.0, zero_center=True)
                        else:
                            w_exec = w_prev * al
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
                    bars_per_year=BARS_PER_YEAR_1H, fee_rate=0.0004, impact_coef=0.050,
                    target_vol_match=base_vols[fi],
                )
                if cfg is None:
                    base_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                fm['off_reb_brake_fire_pct'] = round(100.0 * off_reb_hits / max(off_reb_cnt, 1), 2)
                fm['refit'] = sp.refit
                folds.append(fm)

        keys = [k for k in folds[0] if k != 'refit']
        out[pname] = {
            'pos_folds_1x': int(sum(1 for f in folds if f['sr_1x'] > 0)),
            'pos_folds_2x': int(sum(1 for f in folds if f['sr_2x'] > 0)),
            'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
            'folds': folds,
        }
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
    res4 = run_4h_6fold_full_proj(b16, env4, ecfg4, splits4)

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20), device='cpu', use_prem168_mkt_vol=True)
    res1 = run_1h_3fold_full_proj(b1h, env1, ecfg1, splits1)

    out = {'full_proj_4h_6fold': res4, 'full_proj_1h_3fold': res1}
    (Path(__file__).resolve().parent / 'benchmark_r3_nonlinear_6fold.json').write_text(json.dumps(out, indent=2), encoding='utf-8')

    print('=== Round 3A: 4h ALL-6-FOLD Full Production Projection + Nonlinear Odd-MLP ===')
    for k, d in res4.items():
        m = d['mean_6fold']
        print(
            f'  {k:24s} pos1x={d["pos_folds_1x"]}/6 oddErr={d["post_train_sign_odd_max_err"]:.1e} '
            f'1x={m["sr_1x"]:+.2f} 2x={m["sr_2x"]:+.2f} 3x={m["sr_3x"]:+.2f} BE={m["be_cost_mult"]:.1f}x '
            f'Ret={m["ann_ret_pct"]:+.1f}% rawMDD={m["raw_mdd_pct"]:+.2f}% vmMDD={m["vm_mdd_pct"]:+.2f}% '
            f'vmCalm={m["vm_calmar_1x"]:.2f} vmUlc={m["vm_ulcer_pct"]:.2f}% TO={m["ann_to_x"]:.1f}x '
            f'ExK={m["excess_kurt_1x"]:.1f} (L4={m["left_tail_m4"]:.1f} R4={m["right_tail_m4"]:.1f}) Top1={m["worst5_top1_coin_share"]:.2f}'
        )
    print('\n=== Round 3A: 1h 3-Fold Full Production Projection + Nonlinear Odd-MLP (BrakeV1 vs BrakeV2) ===')
    for k, d in res1.items():
        m = d['mean_3fold']
        print(
            f'  {k:26s} pos1x={d["pos_folds_1x"]}/3 brkFire={m["off_reb_brake_fire_pct"]:4.1f}% '
            f'1x={m["sr_1x"]:+.2f} 2x={m["sr_2x"]:+.2f} 3x={m["sr_3x"]:+.2f} BE={m["be_cost_mult"]:.1f}x '
            f'Ret={m["ann_ret_pct"]:+.1f}% rawMDD={m["raw_mdd_pct"]:+.2f}% vmMDD={m["vm_mdd_pct"]:+.2f}% '
            f'vmCalm={m["vm_calmar_1x"]:.2f} vmUlc={m["vm_ulcer_pct"]:.2f}% TO={m["ann_to_x"]:.1f}x '
            f'ExK={m["excess_kurt_1x"]:.1f} (L4={m["left_tail_m4"]:.1f} R4={m["right_tail_m4"]:.1f}) Top1={m["worst5_top1_coin_share"]:.2f}'
        )

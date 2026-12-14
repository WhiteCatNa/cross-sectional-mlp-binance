"""Exact Drop-In V17 CVaR-SHAC Training Loop Hook & Cross-Universe Transfer Evaluator (Opt-04).

Colab L4/T4 GPU-ready (`allow_tf32=False`, zero host sync inside rollout loop, exact 0.00e+00 FP32
sign-odd/even & permutation equivariance) drop-in replacement for `train_cvar_shac_v15_fold_seed`.

Can be imported directly by Coordinator into `models_v17_gpu.py` / `train_v17_gpu.py` with zero
architectural breakage to `StreamNormSimplexV15Actor` or `EvenQuantileCritic10V14`.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    RewardStateV13,
    _foreach_polyak,
    compute_causal_s36_candidate_pool,
    quantile_huber_loss_v13,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    EvenQuantileCritic10V14,
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_FULL_IDX,
    CROWD_V15_IDX,
    PRICE_V15_FULL_IDX,
    V15_STATE_ODD_DIM,
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    StreamNormSimplexV15Actor,
    _project_c0_v15_zc_torch,
    build_v15_actor,
    build_v15_critic,
    deterministic_rollout_v15_actor,
    project_weights_v15_torch,
    reward_step_v15_torch,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    V17GeneralizationConfig,
    V17GeneralizationPipeline,
    compute_loss_landscape_sharpness,
    compute_weight_spectral_stats,
)


@dataclass
class CVaRSHACConfigV17(CVaRSHACConfigV15):
    """V17 CVaR-SHAC config extending V15 with Opt-04 Domain Generalization & Anti-Overfit controls."""

    use_v17_generalization: bool = True
    gen_cfg: V17GeneralizationConfig = field(default_factory=V17GeneralizationConfig)
    u16_equal_treatment: bool = True       # Never lock-in u16 coins or exempt u16 from symmetric tail clip!
    use_ema_swa_blend: bool = True         # Replace raw late-tail SWA with EMA+SWA weight-space averager
    compute_val_sharpness: bool = False    # Optional post-train double-purged validation sharpness diag
    sharpness_val_bars: int = 240
    sharpness_dirs: int = 3


def train_cvar_shac_v17_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV15,
    cfg: CVaRSHACConfigV17,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: FastV15CryptoEnv | None = None,
    eval_env_cached: FastV15CryptoEnv | None = None,
) -> tuple[StreamNormSimplexV15Actor, EvenQuantileCritic10V14, dict]:
    """Drop-in V17 GPU CVaR_20%-SHAC trainer with Opt-04 Anti-Overfit & Cross-Universe Pipeline.

    Preserves exact bit-exact 0.00e+00 FP32 equivariance (`allow_tf32=False`), zero CPU-GPU sync
    inside training iterations, double-purged validation (`[val_start, val_end - 1)`), and full
    C0 constraints on every rollout step.
    """
    enforce_exact_fp32_cuda_v14()
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    u16_idx_in_train = [i for i, s in enumerate(train_bundle.symbols) if s in set(eval_bundle.symbols)]
    unclipped_idx = [] if (cfg.use_v17_generalization and cfg.u16_equal_treatment) else u16_idx_in_train
    train_env = train_env_cached if train_env_cached is not None else FastV15CryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        train_clip_ret=0.20 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        train_clip_fund=0.0055 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        unclipped_coin_idx=unclipped_idx,
    )
    eval_env = eval_env_cached if eval_env_cached is not None else FastV15CryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=cfg.use_prem42_mkt_vol
    )

    actor = build_v15_actor(cfg, device=dev)
    critic = build_v15_critic(cfg, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_params, even_params, sub_params = actor.param_groups_v15()
    use_fused = (dev.type == 'cuda')
    opt_a = torch.optim.AdamW(
        [
            {'params': odd_params, 'lr': float(cfg.actor_lr), 'weight_decay': float(cfg.weight_decay)},
            {'params': even_params, 'lr': float(cfg.actor_lr) * float(cfg.even_lr_mult), 'weight_decay': float(cfg.weight_decay)},
            {'params': sub_params, 'lr': float(cfg.actor_lr) * float(cfg.subhead_lr_mult), 'weight_decay': float(cfg.weight_decay)},
        ],
        fused=use_fused,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay, fused=use_fused)

    n_it = int(cfg.total_iters)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(n_it - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + 1, 1)
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    # Setup Opt-04 V17 Generalization Pipeline (when enabled)
    pipe: V17GeneralizationPipeline | None = None
    probs_t: torch.Tensor | None = None
    sampler_diag: dict | None = None
    base_pool_mask: torch.Tensor | None = None
    static_coin_keep: torch.Tensor | None = None

    if bool(cfg.use_v17_generalization):
        pipe = V17GeneralizationPipeline(actor, total_iters=n_it, cfg=cfg.gen_cfg)
        probs_t, min_t_start, sampler_diag = pipe.prepare_fold_sampler(train_bundle, split, H, dev)
        # Causal clean candidate pool for u60 (zero u16 lock-in: u16 + clean u44 are all eligible for dropout!)
        if bool(cfg.use_s36_bagging) and train_env.N >= 24:
            u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
            pmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            pmask[u16_idx + clean_u44] = 1.0
            base_pool_mask = pmask.unsqueeze(0)
        elif not cfg.gen_cfg.sub_universe.enabled and train_env.N < 24 and 0.5 < float(cfg.u16_bag_frac) < 1.0:
            # Fallback to static u16 bagging only when SubUniverseCoinDropout is explicitly ablated off
            rng_np = np.random.default_rng(int(seed) + 313)
            k_keep = max(10, int(round(train_env.N * float(cfg.u16_bag_frac))))
            chosen = rng_np.choice(train_env.N, size=k_keep, replace=False).tolist()
            cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            cmask[chosen] = 1.0
            static_coin_keep = cmask.unsqueeze(0)
    else:
        # Exact V15/V16 baseline static bagging for apple-to-apple ablation
        if bool(cfg.use_s36_bagging) and train_env.N >= 24:
            u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
            rng_np = np.random.default_rng(int(seed) + 313)
            k_extra = min(int(cfg.s36_u44_sample), len(clean_u44))
            chosen_u44 = rng_np.choice(clean_u44, size=k_extra, replace=False).tolist() if k_extra > 0 else []
            cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            cmask[u16_idx + chosen_u44] = 1.0
            static_coin_keep = cmask.unsqueeze(0)
        elif train_env.N < 24 and 0.5 < float(cfg.u16_bag_frac) < 1.0:
            rng_np = np.random.default_rng(int(seed) + 313)
            k_keep = max(10, int(round(train_env.N * float(cfg.u16_bag_frac))))
            chosen = rng_np.choice(train_env.N, size=k_keep, replace=False).tolist()
            if train_bundle.btc_idx not in chosen:
                chosen[0] = int(train_bundle.btc_idx)
            cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            cmask[chosen] = 1.0
            static_coin_keep = cmask.unsqueeze(0)

    ch_drop_p = torch.zeros(V15_STATE_ODD_DIM, dtype=torch.float32, device=dev)
    if not cfg.hard_mask_price:
        for idx in PRICE_V15_FULL_IDX:
            ch_drop_p[idx] = float(cfg.drop_price_p)
    if not cfg.hard_mask_carry:
        for idx in CARRY_V15_FULL_IDX:
            ch_drop_p[idx] = float(cfg.drop_carry_p)
    if not cfg.hard_mask_crowd:
        for idx in CROWD_V15_IDX:
            ch_drop_p[idx] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    swa_windows = [
        (int(math.floor(n_it * 0.375)), int(math.floor(n_it * 0.625))),
        (int(math.floor(n_it * 0.5625)), int(math.floor(n_it * 0.8125))),
        (int(math.floor(n_it * 0.65)), n_it),
    ]
    swa_accs: list[dict[str, torch.Tensor] | None] = [None, None, None]
    swa_cnts: list[int] = [0, 0, 0]

    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))

    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)
    last_spec_pen_t = torch.tensor(0.0, device=dev)
    last_vrex_pen_t = torch.tensor(0.0, device=dev)
    c_stride = max(int(cfg.critic_step_stride), 1)

    for it in range(n_it):
        if pipe is not None and probs_t is not None:
            ep_state = pipe.begin_episode(
                train_env, probs_t, min_t_start, B,
                generator=gen_gpu,
                base_pool_mask=base_pool_mask if base_pool_mask is not None else static_coin_keep,
            )
            t_starts = ep_state['t_starts']
        else:
            ep_state = None
            t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)

        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B, device=dev, generator=gen_gpu))
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B, 1), device=dev, generator=gen_gpu))
        vol_mult_coin = torch.exp(-0.10 + 0.20 * torch.rand((B, train_env.N), device=dev, generator=gen_gpu))
        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0, 0.08,
        ) * (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)

        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask = (
            (torch.rand((B, 1, V15_STATE_ODD_DIM), device=dev, generator=gen_gpu) >= ch_drop_p.view(1, 1, -1)).to(torch.float32)
            if use_stream_drop
            else None
        )

        # Pair episode hyperparameters when antithetic pairing is active so both halves share exact env state
        if pipe is not None:
            cost_mult_b = pipe.aug.pair_antithetic_tensor(cost_mult_b, negate_second_half=False)
            vol_mult_b = pipe.aug.pair_antithetic_tensor(vol_mult_b, negate_second_half=False)
            vol_mult_coin = pipe.aug.pair_antithetic_tensor(vol_mult_coin, negate_second_half=False)
            dd_init = pipe.aug.pair_antithetic_tensor(dd_init, negate_second_half=False)
            if drop_mask is not None:
                drop_mask = pipe.aug.pair_antithetic_tensor(drop_mask, negate_second_half=False)
            if odd_ch_mask is not None:
                odd_ch_mask = pipe.aug.pair_antithetic_tensor(odd_ch_mask, negate_second_half=False)

        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_last_reb = torch.zeros_like(w_prev)
        rw_state = RewardStateV13(
            equity=1.0 - dd_init, peak=torch.ones(B, dtype=torch.float32, device=dev), ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev),
            c_scale2_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev), hist_ptr=0,
        )

        frac = float(it) / max(float(n_it - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac

        actor.train()
        opt_a.zero_grad(set_to_none=True)
        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        cum_coin_pnl = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        gate_reg_acc = torch.tensor(0.0, device=dev)
        n_reb_steps = 0
        discount = 1.0
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        buf_rew: list[torch.Tensor] = []
        a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))

        for h_step in range(H):
            t_obs = t_starts + h_step
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_raw = train_env.cov_shrunk[t_obs]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_raw, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step)

            if pipe is not None and ep_state is not None:
                st = pipe.transform_step(s_odd, s_even, train_env, t_obs, t_ret, ep_state)
                s_odd, s_even = st['s_odd'], st['s_even']
                alive_t = st['alive']
                cov_t = st['cov']
                p_corr_t = st['p_corr']
                mkt_beta_t = st['mkt_beta']
                v_eff_t = st['v_eff']
                vol_ref_t = st['vol_ref']
                v6_t = st['v6']
                v_ratio_t = st['v_ratio']
                mom18_t = st['mom18']
                mom42_t = st['mom42']
                oi_d42_t = st['oi_d42']
                ret1_t = st['ret1']
                funding_t = st['funding']
                # Avoid double vol-jitter when EquivariantAugmenter already applies coherent vol rescaling
                if pipe.aug.cfg.enabled:
                    cov_t_jit = cov_t
                    v_eff_jit = v_eff_t
                else:
                    cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)
                    v_eff_jit = v_eff_t * vol_mult_coin
            else:
                alive_t = train_env.alive[t_obs].to(torch.float32)
                if static_coin_keep is not None:
                    alive_t = alive_t * static_coin_keep
                    cm3 = static_coin_keep.unsqueeze(-1)
                    s_odd = s_odd * cm3
                    s_even = s_even * cm3
                cov_t = cov_raw
                cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)
                p_corr_t = train_env.p_corr[t_obs]
                mkt_beta_t = train_env.mkt_beta[t_obs]
                v_eff_jit = train_env.v_eff[t_obs] * vol_mult_coin
                vol_ref_t = train_env.vol_ref[t_obs]
                v6_t = train_env.v6[t_obs]
                v_ratio_t = train_env.v_ratio[t_obs]
                mom18_t = train_env.X_odd[t_obs, :, 3]
                mom42_t = train_env.X_odd[t_obs, :, 4]
                oi_d42_t = train_env.X_even[t_obs, :, 8]
                ret1_t = train_env.ret1[t_ret]
                funding_t = train_env.funding[t_ret]

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)
                if float(cfg.gate_reg_coef) > 0.0 and actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                    gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                    n_reb_steps += 1
                if noise_sd > 0.0:
                    if pipe is not None:
                        eps = pipe.aug.sample_exploration_noise(mu.shape, mu.dtype, dev, generator=gen_gpu)
                    else:
                        eps = torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu)
                    act_raw = mu + eps * noise_sd
                else:
                    act_raw = mu
                w_exec = project_weights_v15_torch(
                    act_raw, w_prev, alive_t, v_eff_jit, cov_t_jit, p_corr_t,
                    mkt_beta_t, eq_dd, mom18_t, mom42_t, oi_d42_t, v_ratio_t, env_cfg,
                    brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut, m_mkt_t=train_env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if h_step == 0 else None, apply_deadband=(h_step > 0),
                )
                dw_last_reb = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
            else:
                if float(cfg.brake_strength) > 0.0:
                    sgn_p = torch.sign(w_prev.detach())
                    opp42 = torch.relu(-sgn_p * mom42_t)
                    opp18 = torch.relu(-sgn_p * mom18_t)
                    oi_p = torch.clamp(oi_d42_t, 0.0, 1.0)
                    v6_s = torch.clamp(v_ratio_t - 1.15, 0.0, 1.0)
                    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                    trig = torch.maximum(
                        torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                        torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(v_ratio_t - 1.25, 0.0, 1.0),
                    )
                    w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                    w_exec = _project_c0_v15_zc_torch(
                        w_cand, alive_t, max_coin=float(env_cfg.max_coin),
                        max_net=0.05, max_gross=float(env_cfg.max_gross), rel_share_cap=0.0,
                        zero_center=bool(env_cfg.zero_center),
                    )
                else:
                    w_exec = w_prev * alive_t

            w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
            rew, rw_state = reward_step_v15_torch(
                rw_state, w_exec, w_prev_rew, ret1_t, funding_t,
                vol_ref_t, v6_t, mkt_beta_t,
                cov_t, alive_t, reward_cfg, cost_mult_b=cost_mult_b, m_mkt_t=train_env.m_mkt[t_obs],
            )
            traj_rew = traj_rew + discount * rew
            if pipe is not None and pipe.vrex.cfg.enabled:
                c_pnl_step = pipe.vrex.step_coin_net_pnl(
                    w_exec, w_prev_rew, ret1_t, funding_t, vol_ref_t, alive_t,
                    fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
                    funding_reward_mult=reward_cfg.funding_reward_mult, cost_mult_b=cost_mult_b,
                )
                cum_coin_pnl = cum_coin_pnl + discount * c_pnl_step
            discount *= float(cfg.gamma)
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            w_prev = w_exec

        t_term = torch.clamp(t_starts + H, max=train_env.T - 1)
        eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_term = train_env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_t, s_even_t = train_env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_t, port_vol_t, H)
        if pipe is not None and ep_state is not None:
            s_odd_t, s_even_t = pipe.transform_terminal_obs(s_odd_t, s_even_t, train_env, t_term, ep_state)
        elif static_coin_keep is not None:
            cm3 = static_coin_keep.unsqueeze(-1)
            s_odd_t = s_odd_t * cm3
            s_even_t = s_even_t * cm3

        term_cvar = target_critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=cfg.lambda_cvar)
        ep_val = traj_rew + discount * term_cvar
        if float(cfg.eta_dro) > 0.0 and k_dro < B:
            worst_vals = torch.topk(ep_val, k=k_dro, largest=False).values.mean()
            obj = (1.0 - float(cfg.eta_dro)) * ep_val.mean() + float(cfg.eta_dro) * worst_vals
        else:
            obj = ep_val.mean()
        act_reg = float(cfg.action_reg_coef) * (w_prev * w_prev).sum(dim=-1).mean()
        gate_reg = (float(cfg.gate_reg_coef) * gate_reg_acc / float(max(n_reb_steps, 1))) if n_reb_steps > 0 else 0.0
        spec_pen = pipe.weight_penalty(actor) if pipe is not None else torch.tensor(0.0, device=dev)
        vrex_pen = (
            pipe.vrex.episode_penalty(
                cum_coin_pnl, ep_state['vrex_groups'], target_vol_ann=reward_cfg.target_vol_ann, horizon=H
            )
            if (pipe is not None and ep_state is not None and pipe.vrex.cfg.enabled)
            else torch.tensor(0.0, device=dev)
        )
        actor_loss = -obj + act_reg + gate_reg + spec_pen + vrex_pen
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(odd_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(even_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(sub_params, float(cfg.max_grad_norm))
        opt_a.step()
        last_actor_loss_t = actor_loss.detach()
        last_spec_pen_t = spec_pen.detach()
        last_vrex_pen_t = vrex_pen.detach()

        with torch.no_grad():
            q_next_seq = [target_critic(buf_odd[h_s], buf_even[h_s]) for h_s in range(1, H)]
            q_next_seq.append(target_critic(s_odd_t.detach(), s_even_t.detach()))
            q_targets: list[torch.Tensor] = [torch.zeros((B, 10), device=dev) for _ in range(H)]
            running_q = q_next_seq[H - 1]
            for h_s in range(H - 1, -1, -1):
                r_h = buf_rew[h_s].unsqueeze(-1)
                running_q = r_h + float(cfg.gamma) * (
                    (1.0 - float(cfg.gae_lambda)) * q_next_seq[h_s] + float(cfg.gae_lambda) * running_q
                )
                q_targets[h_s] = running_q
            sel_h = list(range(0, H, c_stride))
            flat_odd = torch.cat([buf_odd[i] for i in sel_h], dim=0)
            flat_even = torch.cat([buf_even[i] for i in sel_h], dim=0)
            flat_targ = torch.cat([q_targets[i] for i in sel_h], dim=0)

        critic.train()
        for _ in range(int(cfg.critic_epochs)):
            opt_c.zero_grad(set_to_none=True)
            c_loss = quantile_huber_loss_v13(critic(flat_odd, flat_even), flat_targ, critic.taus, kappa=float(cfg.huber_kappa))
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg.max_grad_norm))
            opt_c.step()
            last_critic_loss_t = c_loss.detach()

        _foreach_polyak(target_critic, critic, float(cfg.tau))
        sched_a.step()
        sched_c.step()

        if pipe is not None:
            pipe.step_end(actor, it)
        with torch.no_grad():
            sd_now = actor.state_dict()
            for wi, (w0, w1) in enumerate(swa_windows):
                if w0 <= it < w1:
                    if swa_accs[wi] is None:
                        swa_accs[wi] = {k: v.detach().float().clone() for k, v in sd_now.items()}
                    else:
                        for k, v in sd_now.items():
                            swa_accs[wi][k].add_(v.detach().float())
                    swa_cnts[wi] += 1

    # Weight-space averaging finalization (EMA+SWA blend when enabled, else exact V15 SWA)
    ema_swa_info: dict | None = None
    swa_weights_used = [0.0, 0.0, 1.0]
    val_t0, val_t1 = int(split.val_start), int(split.val_end) - 1
    if pipe is not None and bool(cfg.use_ema_swa_blend):
        ema_swa_info = pipe.ema_swa.apply_to(actor, mode='blend')
    elif swa_accs[2] is not None and swa_cnts[2] > 0:
        inv_n = 1.0 / float(swa_cnts[2])
        actor.load_state_dict({k: (v * inv_n).to(dtype=actor.state_dict()[k].dtype) for k, v in swa_accs[2].items()})

    w_val_oos, val_summary = None, None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_v15_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
        vm_f = eval_val_r6_metrics_batch(
            w_val_oos[None, :, :], eval_bundle, split.val_start, split.val_end,
            fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {k: round(float(vm_f[k][0]), 4) for k in ('sr1', 'sr2', 'r6_sr', 'calmar2', 'J')}

    val_sharpness = None
    if bool(cfg.compute_val_sharpness) and (val_t1 - val_t0) >= 48:
        val_sharpness = compute_loss_landscape_sharpness(
            actor, eval_env, eval_bundle, split, cfg, reward_cfg,
            rhos=(0.015, 0.04), n_directions=int(cfg.sharpness_dirs),
            seed=int(seed) + 707, max_val_bars=int(cfg.sharpness_val_bars),
        )

    w_test_oos, roll_info = deterministic_rollout_v15_actor(
        actor, eval_env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    spec_stats = compute_weight_spectral_stats(actor)
    flog = {
        'refit': split.refit, 'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'spectral_pen_end': round(float(last_spec_pen_t.item()), 6),
        'vrex_pen_end': round(float(last_vrex_pen_t.item()), 6),
        'gate_mean': roll_info.get('gate_mean'), 'gate_std': roll_info.get('gate_std'),
        'swa_weights': swa_weights_used, 'ema_swa_info': ema_swa_info,
        'regime_sampler_diag': sampler_diag,
        'spectral_stats': {k: v for k, v in spec_stats.items() if k != 'per_layer'},
        'val_metrics': val_summary,
        'val_sharpness': val_sharpness,
        'w_val_oos': w_val_oos, 'w_test_oos': w_test_oos,
    }
    return actor, critic, flog


def eval_segment_metrics(
    bundle: CryptoMarketBundle,
    w_seg: np.ndarray,
    t_start: int,
    t_end: int,
    *,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> dict:
    """Honest single-fold segment evaluator: 0x/1x/2x/3x SR, BE, Ann Ret, MDD, Calmar, TO/y, ex-Top1/ex-TRX, XRP%, effN, +C, C0."""
    L, N = w_seg.shape
    assert L == int(t_end) - int(t_start)
    idx_all = np.arange(int(t_start), int(t_end))
    # Strictly causal next-bar return alignment: exclude final bar if idx + 1 >= T (zero same-bar leakage!)
    valid_steps = (idx_all + 1) < bundle.ret1.shape[0]
    idx = idx_all[valid_steps]
    t_ret = idx + 1

    we = np.asarray(w_seg[valid_steps], dtype=np.float64)
    L_eff = int(we.shape[0])
    wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r = np.asarray(bundle.ret1[t_ret], dtype=np.float64)
    f = np.asarray(bundle.funding[t_ret], dtype=np.float64)
    sig = np.asarray(bundle.vol_ref[idx], dtype=np.float64)

    gross_bar = np.sum(we * r - we * f, axis=1)
    cost1_bar = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef) * np.sum(sig * (dw ** 1.5), axis=1)
    nr1 = gross_bar - cost1_bar
    nr2 = gross_bar - 2.0 * cost1_bar
    nr3 = gross_bar - 3.0 * cost1_bar

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
        return float(np.mean(x) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0

    sr0, sr1, sr2, sr3 = _sr(gross_bar), _sr(nr1), _sr(nr2), _sr(nr3)
    slope = sr0 - sr1
    be_x = float(sr0 / max(slope, 1e-8)) if sr0 > 0.0 else 0.0

    years = float(L_eff) / float(BARS_PER_YEAR)
    eq1 = np.cumprod(np.maximum(1.0 + nr1, 1e-6))
    pk1 = np.maximum.accumulate(np.maximum(eq1, 1.0))
    mdd1 = float(np.min(eq1 / pk1 - 1.0) * 100.0)
    ann_ret1 = float(((eq1[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    calmar1 = float(ann_ret1 / max(-mdd1, 1e-4))
    ann_to = float(np.sum(dw) / max(years, 1e-4))

    coin_net = np.sum(we * r - we * f - (float(fee_rate) * dw + float(impact_coef) * sig * (dw ** 1.5)), axis=0)
    coin_gross = np.sum(np.abs(we), axis=0)
    g_shares = coin_gross / max(float(np.sum(coin_gross)), 1e-12)
    eff_n_gross = float(1.0 / max(float(np.sum(g_shares ** 2)), 1e-12))
    pos_coins = int(np.sum(coin_net > 0.0))

    def _ex_drop(drop_i: int) -> float:
        keep = [j for j in range(N) if j != drop_i]
        we_k, wp_k = we[:, keep], wp[:, keep]
        dw_k = np.abs(we_k - wp_k)
        gr_k = np.sum(we_k * r[:, keep] - we_k * f[:, keep], axis=1)
        c_k = float(fee_rate) * np.sum(dw_k, axis=1) + float(impact_coef) * np.sum(sig[:, keep] * (dw_k ** 1.5), axis=1)
        return round(_sr(gr_k - c_k), 4)

    top1_i = int(np.argmax(coin_net))
    ex_top1 = _ex_drop(top1_i)
    trx_i = bundle.symbols.index('TRXUSDT') if 'TRXUSDT' in bundle.symbols else None
    xrp_i = bundle.symbols.index('XRPUSDT') if 'XRPUSDT' in bundle.symbols else None

    dead_mask = ~bundle.alive[idx]
    dead_max = float(np.max(np.abs(we[dead_mask]))) if np.any(dead_mask) else 0.0
    c0_audit = {
        'max_coin': round(float(np.max(np.abs(we))), 6),
        'max_gross': round(float(np.max(np.sum(np.abs(we), axis=1))), 6),
        'max_abs_net': round(float(np.max(np.abs(np.sum(we, axis=1)))), 6),
        'dead_coin_max_abs_w': round(dead_max, 8),
    }
    return {
        'sr_0x': round(sr0, 4),
        'sr_1x': round(sr1, 4),
        'sr_2x': round(sr2, 4),
        'sr_3x': round(sr3, 4),
        'be_x': round(be_x, 2),
        'ann_ret_pct': round(ann_ret1, 2),
        'mdd_pct': round(mdd1, 2),
        'calmar': round(calmar1, 3),
        'ann_to_x': round(ann_to, 2),
        'ex_top1_1x': ex_top1,
        'ex_trx_1x': _ex_drop(trx_i) if trx_i is not None else None,
        'trx_gross_share_pct': round(float(g_shares[trx_i] * 100.0), 2) if trx_i is not None else None,
        'xrp_net_pnl_pct': round(float(coin_net[xrp_i] * 100.0), 2) if xrp_i is not None else None,
        'max_gross_share_pct': round(float(np.max(g_shares) * 100.0), 2),
        'eff_n_gross': round(eff_n_gross, 3),
        'pos_coins': pos_coins,
        'total_coins': N,
        'c0_audit': c0_audit,
    }


@torch.no_grad()
def eval_cross_universe_transfer(
    actor: StreamNormSimplexV15Actor,
    eval_envs: dict[str, tuple[FastV15CryptoEnv, CryptoMarketBundle]],
    split: CryptoFoldSplit,
    shac_cfg: CVaRSHACConfigV15,
) -> dict[str, dict]:
    """Evaluate a trained actor zero-shot across in-universe, OI/LSR-ablated, and disjoint u44 universes."""
    out: dict[str, dict] = {}
    for name, (env_k, b_k) in eval_envs.items():
        w_oos, info = deterministic_rollout_v15_actor(
            actor, env_k, t_start=split.test_start, t_end=split.test_end, cfg=shac_cfg, record_gates=True
        )
        m = eval_segment_metrics(b_k, w_oos, split.test_start, split.test_end)
        m['gate_mean'] = info.get('gate_mean')
        m['gate_std'] = info.get('gate_std')
        out[name] = m
    return out

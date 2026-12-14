"""V12 Multi-Horizon Orthogonal Ultra-Low-TO & Active-Gate Odd-Symmetric GPU RL Engine.

Engineered strictly from V1–V10 empirical forensics:
  1. Breaks the 0.78–0.88 inter-family correlation ceiling via genuine architectural & horizon diversity:
     - Slow-Horizon 48h rebalance (`rebalance_bars=12`) + 96h differentiable trajectory (`horizon=24`)
       to slash turnover (~10–15x/yr) and push 2x/3x stress Sharpe & Calmar to new highs.
     - Hard Non-Carry Orthogonal Sleeve (`hard_mask_carry=True`, `funding_reward_mult=0.0`) forcing
       pure Price/Idio + Crowding/Taker alpha (`rk_f42 ~ 0`) as a low-correlation squeeze hedge.
  2. Fixes V7–V9 regime gate collapse (`[0.33, 0.33, 0.33]` uniform flat gates) via `ActiveGateDualStreamV12Actor`:
     - Sharper initial gate temperature (`init_log_gate_temp=-0.7`) + strictly sign-even cross-batch
       gate-dispersion bonus (`lambda_gate_var`) so the gate genuinely adapts across calm vs squeeze bars
       while preserving bit-exact `0.00e+00` FP32 sign-flip equivariance.
  3. Zero-sync CUDA training loop + CPU B=1 OOS rollout + 9-Quantile `EvenQuantileCritic9` (`CVaR_15%`)
     + V11 anti-overfit bagging (75% coin subsampling, odd feature dropout, `B=32, d=64, 40it`).
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    MARKET_ODD_DIM,
    STATE_EVEN_DIM,
    STATE_ODD_DIM,
    CorrSqueezeCryptoEnv,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    RewardConfigV7,
    RewardState,
    compute_squeeze_eff_vol,
    deterministic_rollout_v7_actor,
    project_weights_torch,
    reward_step_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import (
    CARRY_ODD_IDX,
    CROWD_ODD_IDX,
    PORT_ODD_IDX,
    PRICE_ODD_IDX,
    QUANTILE_TAUS,
    DualResEvenFactorRouter,
    DualStreamRegimeGatedOddSymActor,
    EvenQuantileCritic,
    _ortho_init,
    _polyak_update,
    average_state_dicts,
    quantile_huber_loss,
)
from roles.rsi_20261115.rl_crypto_next.models_v9_gpu import enforce_exact_fp32_cuda
from roles.rsi_20261115.rl_crypto_next.models_v10_gpu import (
    QUANTILE_TAUS_9,
    EvenQuantileCritic9,
    _GateRecorderWrapper,
)
from roles.rsi_20261115.rl_crypto_next.models_v11_gpu import _even_rms_norm


class ActiveGateDualStreamV12Actor(nn.Module):
    """V12 Dual-Stream Odd-Symmetric Actor with Active Regime Gate & Optional Hard Carry Mask."""

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 1.5,
        k_fine: int = 8,
        tau_fine: float = 0.9,
        hard_mask_carry: bool = False,
        use_even_rms_norm: bool = False,
        init_log_gate_temp: float = -0.7,
        init_log_std: float = -2.0,
    ) -> None:
        super().__init__()
        self.hard_mask_carry = bool(hard_mask_carry)
        self.use_even_rms_norm = bool(use_even_rms_norm)
        self.register_buffer('idx_price', torch.tensor(PRICE_ODD_IDX + PORT_ODD_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(CARRY_ODD_IDX + PORT_ODD_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(CROWD_ODD_IDX + PORT_ODD_IDX, dtype=torch.long), persistent=False)

        self.enc_price = nn.Linear(len(PRICE_ODD_IDX) + 2, d_model, bias=False)
        self.enc_carry = nn.Linear(len(CARRY_ODD_IDX) + 2, d_model, bias=False)
        self.enc_crowd = nn.Linear(len(CROWD_ODD_IDX) + 2, d_model, bias=False)

        self.even_enc = nn.Sequential(
            nn.Linear(even_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        # Active regime gate receives mean, max, and dispersion (std) of even features across alive coins
        self.regime_gate_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.log_gate_temp = nn.Parameter(torch.full((1,), float(init_log_gate_temp)))

        self.router = DualResEvenFactorRouter(
            even_dim, d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine
        )
        self.odd_mid = nn.Linear(d_model, d_model, bias=False)
        self.mu_head = nn.Linear(d_model, 1, bias=False)

        self.gain_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.std_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.constant_(self.std_head[-1].bias, float(init_log_std))
        self.last_gates: torch.Tensor | None = None
        self.last_gates_live: torch.Tensor | None = None

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (self.std_head[-1], self.mu_head, self.regime_gate_mlp[-1]):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.regime_gate_mlp[-1], gain=1.0)
        _ortho_init(self.mu_head, gain=0.4)

    def _raw_odd_branch(
        self,
        s_odd: torch.Tensor,
        h_even: torch.Tensor,
        s_even: torch.Tensor,
        gates: torch.Tensor,
        alive: torch.Tensor,
        carry_scale: torch.Tensor,
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_p = torch.tanh(self.enc_price(s_odd.index_select(-1, self.idx_price))) * af
        h_k = torch.tanh(self.enc_crowd(s_odd.index_select(-1, self.idx_crowd))) * af
        if self.hard_mask_carry:
            # Renormalize strictly even price/crowd gate weights when carry is hard-masked
            gp = gates[..., 0:1]
            gk = gates[..., 2:3]
            denom = (gp + gk).clamp(min=1e-6)
            h_mix = ((gp / denom) * h_p + (gk / denom) * h_k) * 2.0
        else:
            h_c = torch.tanh(self.enc_carry(s_odd.index_select(-1, self.idx_carry))) * af * carry_scale
            h_mix = (gates[..., 0:1] * h_p + gates[..., 1:2] * h_c + gates[..., 2:3] * h_k) * 3.0
        h_r = self.router(h_mix, h_even, alive, s_even)
        z = h_mix + h_r
        if self.use_even_rms_norm:
            z = _even_rms_norm(z, alive)
        h_mid = torch.tanh(self.odd_mid(z)) * af
        return self.mu_head(h_mid).squeeze(-1)

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        h_even = self.even_enc(s_even) * af
        pool_mean = h_even.sum(dim=1) / n_alive
        diff = (h_even - pool_mean.unsqueeze(1)) * af
        pool_std = torch.sqrt((diff * diff).sum(dim=1) / n_alive + 1e-6) * has_alive
        big_neg = torch.finfo(h_even.dtype).min / 4.0
        h_masked = h_even.masked_fill((alive <= 0.5).unsqueeze(-1), big_neg)
        pool_max = h_masked.max(dim=1).values * has_alive
        pool_cat = torch.cat([pool_mean, pool_max, pool_std], dim=-1)

        temp = torch.exp(self.log_gate_temp.clamp(-1.4, 0.8))
        gates = torch.softmax(self.regime_gate_mlp(pool_cat) / temp, dim=-1)
        self.last_gates_live = gates
        self.last_gates = gates.detach()
        gates_b = gates.unsqueeze(1)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        raw_pos = self._raw_odd_branch(s_odd, h_even, s_even, gates_b, alive, carry_scale)
        raw_neg = self._raw_odd_branch(-s_odd, h_even, s_even, gates_b, alive, carry_scale)
        gain = (0.5 + 1.5 * torch.sigmoid(self.gain_head(h_even)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive

        log_std = self.std_head(h_even).squeeze(-1).clamp(-5.0, -0.3)
        std = torch.exp(log_std) * alive + (1.0 - alive) * 1e-4
        return mu, std


@dataclass
class CVaRSHACConfigV12:
    actor_type: str = 'dual_stream'  # 'dual_stream', 'active_gate_v12', 'ortho_nocarry_v12'
    d_model: int = 64
    d_critic: int = 64
    n_quantiles: int = 9
    k_coarse: int = 4
    tau_coarse: float = 1.5
    k_fine: int = 8
    tau_fine: float = 0.9
    num_envs: int = 32
    horizon: int = 24
    total_iters: int = 40
    critic_epochs: int = 4
    critic_batch_size: int = 192
    gamma: float = 0.992
    gae_lambda: float = 0.95
    tau: float = 0.05
    lambda_cvar: float = 0.32
    lambda_gate_var: float = 0.0
    huber_kappa: float = 1.0
    action_reg_coef: float = 0.003
    carry_dropout_p: float = 0.35
    hard_mask_carry: bool = False
    coin_subsample_frac: float = 0.75
    odd_feat_dropout_p: float = 0.15
    ckpt_selection: str = 'late_swa'
    swa_tail_frac: float = 0.35
    actor_lr: float = 0.0004
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.2
    weight_decay: float = 0.001
    max_grad_norm: float = 1.0
    action_noise_start: float = 0.04
    action_noise_end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_v12_actor(cfg: CVaRSHACConfigV12, device: torch.device | str = 'cpu') -> nn.Module:
    if cfg.actor_type == 'dual_stream' and not cfg.hard_mask_carry:
        return DualStreamRegimeGatedOddSymActor(
            odd_dim=STATE_ODD_DIM,
            even_dim=STATE_EVEN_DIM,
            d_model=cfg.d_model,
            k_coarse=cfg.k_coarse,
            tau_coarse=cfg.tau_coarse,
            k_fine=cfg.k_fine,
            tau_fine=cfg.tau_fine,
        ).to(device)
    return ActiveGateDualStreamV12Actor(
        odd_dim=STATE_ODD_DIM,
        even_dim=STATE_EVEN_DIM,
        d_model=cfg.d_model,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
        hard_mask_carry=(bool(cfg.hard_mask_carry) or cfg.actor_type == 'ortho_nocarry_v12'),
        use_even_rms_norm=False,
        init_log_gate_temp=-0.7 if cfg.actor_type == 'active_gate_v12' else 0.0,
    ).to(device)


def build_v12_critic(cfg: CVaRSHACConfigV12, device: torch.device | str = 'cpu') -> EvenQuantileCritic:
    if int(cfg.n_quantiles) == 9:
        return EvenQuantileCritic9(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic).to(device)
    return EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic, n_quantiles=int(cfg.n_quantiles)).to(device)


def train_cvar_shac_v12_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV7,
    cfg: CVaRSHACConfigV12,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: CorrSqueezeCryptoEnv | None = None,
    eval_env_cpu_cached: CorrSqueezeCryptoEnv | None = None,
) -> tuple[nn.Module, EvenQuantileCritic, dict]:
    """Zero-sync GPU V12 CVaR_15%-SHAC trainer + fast CPU B=1 OOS rollout."""
    enforce_exact_fp32_cuda()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    train_env = train_env_cached if train_env_cached is not None else CorrSqueezeCryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev
    )
    eval_env_cpu = eval_env_cpu_cached if eval_env_cpu_cached is not None else CorrSqueezeCryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu'
    )

    actor = build_v12_actor(cfg, device=dev)
    critic = build_v12_critic(cfg, device=dev)
    target_critic = copy.deepcopy(critic)
    taus = QUANTILE_TAUS_9 if int(critic.n_quantiles) == 9 else QUANTILE_TAUS

    opt_a = torch.optim.AdamW(actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + 1, 1)
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    step_offs = [torch.full((B,), h_s, dtype=torch.long, device=dev) for h_s in range(H + 1)]
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    coin_keep: torch.Tensor | None = None
    if 0.0 < float(cfg.coin_subsample_frac) < 1.0 and train_env.N >= 24:
        k_keep = max(16, int(round(train_env.N * float(cfg.coin_subsample_frac))))
        perm_c = torch.randperm(train_env.N, device=dev, generator=gen_gpu)
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[perm_c[:k_keep]] = 1.0
        coin_keep = cmask.unsqueeze(0)

    swa_states: list[dict[str, torch.Tensor]] = []
    swa_start = int(math.floor(cfg.total_iters * (1.0 - float(cfg.swa_tail_frac))))
    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)

    for it in range(int(cfg.total_iters)):
        t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)
        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_prev = torch.zeros_like(w_prev)
        rw_state = RewardState.zeros(B, dev)

        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask: torch.Tensor | None = None
        if float(cfg.odd_feat_dropout_p) > 0.0:
            m_keep = (torch.rand((B, 1, MARKET_ODD_DIM), device=dev, generator=gen_gpu) >= float(cfg.odd_feat_dropout_p)).to(torch.float32)
            p_keep = torch.ones((B, 1, STATE_ODD_DIM - MARKET_ODD_DIM), dtype=torch.float32, device=dev)
            odd_ch_mask = torch.cat([m_keep, p_keep], dim=-1)

        actor.train()
        opt_a.zero_grad(set_to_none=True)

        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        discount = 1.0
        gate_live_list: list[torch.Tensor] = []
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        buf_rew: list[torch.Tensor] = []

        for h_step in range(H):
            t_obs = t_starts + h_step
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = train_env.cov_shrunk[t_obs]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs(t_obs, w_prev, dw_prev, eq_dd, port_vol, step_offs[h_step])
            alive_t = train_env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3
            s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
            mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)
            if float(cfg.lambda_gate_var) > 0.0 and getattr(actor, 'last_gates_live', None) is not None:
                gate_live_list.append(actor.last_gates_live)
            if (h_step % reb) == 0:
                act_raw = (mu + torch.randn_like(mu) * noise_sd) if noise_sd > 0.0 else mu
                v_eff = compute_squeeze_eff_vol(
                    train_env.vol_ref[t_obs], train_env.v6[t_obs], alive_t,
                    squeeze_v6_mult=env_cfg.squeeze_v6_mult, vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor,
                )
                w_exec = project_weights_torch(
                    torch.tanh(act_raw), w_prev, alive_t, v_eff, cov_t, train_env.p_corr[t_obs], eq_dd, env_cfg, apply_deadband=True
                )
            else:
                w_exec = w_prev * alive_t

            rew, rw_state, _ = reward_step_torch(
                rw_state, w_exec, w_prev, train_env.ret1[t_ret], train_env.funding[t_ret],
                train_env.vol_ref[t_obs], train_env.btc_beta[t_obs], cov_t, alive_t, reward_cfg,
            )
            rew_reg = rew - float(cfg.action_reg_coef) * (mu * mu).mean(dim=-1)
            traj_rew = traj_rew + discount * rew_reg
            discount *= float(cfg.gamma)

            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            dw_prev = w_exec - w_prev
            w_prev = w_exec

        t_obs_end = torch.clamp(t_starts + H, max=train_env.T - 1)
        eq_dd_end = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_end = train_env.cov_shrunk[t_obs_end]
        p_vol_end = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, cov_end, w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_end, s_even_end = train_env.build_obs(t_obs_end, w_prev, dw_prev, eq_dd_end, p_vol_end, step_offs[H])
        if coin_keep is not None:
            cm3 = coin_keep.unsqueeze(-1)
            s_odd_end = s_odd_end * cm3
            s_even_end = s_even_end * cm3
        term_cvar = target_critic.cvar_value(s_odd_end, s_even_end, lambda_cvar=cfg.lambda_cvar)

        actor_loss = -(traj_rew + discount * term_cvar).mean()
        if float(cfg.lambda_gate_var) > 0.0 and gate_live_list:
            g_all = torch.cat(gate_live_list, dim=0)  # [H*B, 3]
            # Reward cross-regime gate specialization while keeping average load balanced
            g_std = torch.sqrt(g_all.var(dim=0, unbiased=False) + 1e-6).mean()
            g_mean_bal = ((g_all.mean(dim=0) - (1.0 / 3.0)) ** 2).mean()
            actor_loss = actor_loss - float(cfg.lambda_gate_var) * g_std + 0.5 * float(cfg.lambda_gate_var) * g_mean_bal

        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), float(cfg.max_grad_norm))
        opt_a.step()
        sched_a.step()
        last_actor_loss_t = actor_loss.detach()

        with torch.no_grad():
            b_o = torch.stack(buf_odd, dim=0)
            b_e = torch.stack(buf_even, dim=0)
            b_r = torch.stack(buf_rew, dim=0)
            all_o = torch.cat([b_o, s_odd_end.detach().unsqueeze(0)], dim=0)
            all_e = torch.cat([b_e, s_even_end.detach().unsqueeze(0)], dim=0)
            q_all = target_critic(all_o.view(-1, train_env.N, STATE_ODD_DIM), all_e.view(-1, train_env.N, STATE_EVEN_DIM)).view(H + 1, B, -1)
            q_targ = torch.empty((H, B, q_all.shape[-1]), dtype=torch.float32, device=dev)
            q_boot = q_all[H]
            for h_rev in range(H - 1, -1, -1):
                td_target = b_r[h_rev].unsqueeze(-1) + float(cfg.gamma) * q_boot
                q_targ[h_rev] = td_target
                q_boot = (1.0 - float(cfg.gae_lambda)) * q_all[h_rev] + float(cfg.gae_lambda) * td_target

        flat_o = b_o.view(H * B, train_env.N, STATE_ODD_DIM)
        flat_e = b_e.view(H * B, train_env.N, STATE_EVEN_DIM)
        flat_t = q_targ.view(H * B, -1)

        critic.train()
        bsz = min(int(cfg.critic_batch_size), H * B)
        for _ in range(int(cfg.critic_epochs)):
            perm = torch.randperm(H * B, device=dev, generator=gen_gpu)
            for s0 in range(0, H * B, bsz):
                idx = perm[s0:s0 + bsz]
                opt_c.zero_grad(set_to_none=True)
                c_loss = quantile_huber_loss(
                    critic(flat_o[idx], flat_e[idx]), flat_t[idx], taus=taus, kappa=float(cfg.huber_kappa)
                )
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg.max_grad_norm))
                opt_c.step()
                last_critic_loss_t = c_loss.detach()
        sched_c.step()
        _polyak_update(target_critic, critic, float(cfg.tau))

        if it >= swa_start:
            swa_states.append({k: v.detach().cpu().clone() for k, v in actor.state_dict().items()})

    if cfg.ckpt_selection == 'late_swa' and swa_states:
        avg_sd = average_state_dicts(swa_states)
        actor.load_state_dict({k: v.to(dev) for k, v in avg_sd.items()})
    else:
        avg_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    last_actor_loss = float(last_actor_loss_t.item())
    last_critic_loss = float(last_critic_loss_t.item())

    actor_cpu = build_v12_actor(cfg, device='cpu')
    actor_cpu.load_state_dict(avg_sd)
    actor_cpu.eval()
    rec = _GateRecorderWrapper(actor_cpu)
    w_test, info_test = deterministic_rollout_v7_actor(eval_env_cpu, rec, split.test_start, split.test_end, log_gates=False)

    gate_mean = gate_std = None
    if rec.gates:
        g_mat = np.stack(rec.gates, axis=0)
        gate_mean = [round(float(x), 4) for x in np.mean(g_mat, axis=0)]
        gate_std = [round(float(x), 4) for x in np.std(g_mat, axis=0)]

    w_full = np.zeros((eval_bundle.X_odd.shape[0], eval_bundle.X_odd.shape[1]), dtype=np.float32)
    w_full[split.test_start:split.test_end] = w_test
    prev_seg = np.maximum(np.arange(split.test_start, split.test_end) - 1, 0)
    we_seg = w_full[prev_seg]
    r_seg = eval_bundle.ret1[split.test_start:split.test_end]
    f_seg = eval_bundle.funding[split.test_start:split.test_end]
    wp = np.vstack([np.zeros((1, we_seg.shape[1]), dtype=np.float32), we_seg[:-1]])
    dw = np.abs(we_seg - wp)
    nr = np.sum(we_seg * r_seg - we_seg * f_seg, axis=1) - (
        reward_cfg.fee_rate * np.sum(dw, axis=1)
        + reward_cfg.impact_coef * np.sum(eval_bundle.vol_ref[prev_seg] * (dw ** 1.5), axis=1)
    )
    sd = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
    test_sr = float(np.mean(nr) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0

    log = {
        'refit': split.refit,
        'seed': int(seed),
        'actor_loss': round(last_actor_loss, 5),
        'critic_loss': round(last_critic_loss, 5),
        'test_sr_1x': round(test_sr, 4),
        'telem_mean': info_test.get('telem_mean', {}),
        'var_shares': info_test.get('var_shares', {}),
        'gate_mean': gate_mean,
        'gate_std': gate_std,
        'w_test_oos': w_test,
    }
    return actor, critic, log

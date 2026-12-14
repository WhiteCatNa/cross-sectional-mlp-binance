"""V10 GPU-Apex Odd-Symmetric Architecture (ResDualStreamOddSymActor + 9-Quantile Critic)
and Heavy-Batch Differentiable CVaR_15%-SHAC Trainer.

Enforces `allow_tf32 = False` on CUDA so A100/L4/T4 preserves bit-exact 0.00e+00 FP32 equivariance.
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

QUANTILE_TAUS_9: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95)


class ResDualStreamOddSymActor(nn.Module):
    """V10 Distilled Residual Dual-Stream Odd-Symmetric Actor.

    Combines:
      - 3 semantic odd encoders (Price/Idio, Carry/Basis, Crowding), zero bias
      - Enriched permutation-invariant regime gate on [mean_alive(h_even), max_alive(h_even)] with learnable temp
      - DualResEvenFactorRouter across coins
      - Residual 2-block odd head with exact 0.00e+00 FP32 antisymmetrization and dead-coin safety
    """

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_model: int = 96,
        k_coarse: int = 4,
        tau_coarse: float = 1.5,
        k_fine: int = 8,
        tau_fine: float = 0.9,
        init_log_std: float = -2.0,
    ) -> None:
        super().__init__()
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
        self.regime_gate_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        self.log_gate_temp = nn.Parameter(torch.zeros(1))

        self.router = DualResEvenFactorRouter(
            even_dim, d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine
        )
        self.odd_mid1 = nn.Linear(d_model, d_model, bias=False)
        self.odd_mid2 = nn.Linear(d_model, d_model, bias=False)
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

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (self.std_head[-1], self.mu_head):
                _ortho_init(m, gain=0.8)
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
        h_c = torch.tanh(self.enc_carry(s_odd.index_select(-1, self.idx_carry))) * af * carry_scale
        h_k = torch.tanh(self.enc_crowd(s_odd.index_select(-1, self.idx_crowd))) * af
        h_mix = (gates[..., 0:1] * h_p + gates[..., 1:2] * h_c + gates[..., 2:3] * h_k) * 3.0
        h_r = self.router(h_mix, h_even, alive, s_even)
        h1 = torch.tanh(self.odd_mid1(h_mix + h_r)) * af
        h2 = (h1 + 0.5 * torch.tanh(self.odd_mid2(h1))) * af
        return self.mu_head(h2).squeeze(-1)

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
        big_neg = torch.finfo(h_even.dtype).min / 4.0
        h_masked = h_even.masked_fill((alive <= 0.5).unsqueeze(-1), big_neg)
        pool_max = h_masked.max(dim=1).values * has_alive
        pool_cat = torch.cat([pool_mean, pool_max], dim=-1)

        temp = torch.exp(self.log_gate_temp.clamp(-1.0, 1.0))
        gates = torch.softmax(self.regime_gate_mlp(pool_cat) / temp, dim=-1)
        self.last_gates = gates.detach()
        gates_b = gates.unsqueeze(1)

        if drop_carry_mask is not None:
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


class EvenQuantileCritic9(EvenQuantileCritic):
    """9-quantile distributional critic predicting CVaR_15% (average of 5%, 10%, 20% quantiles)."""

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_critic: int = 96,
    ) -> None:
        super().__init__(odd_dim=odd_dim, even_dim=even_dim, d_critic=d_critic, n_quantiles=len(QUANTILE_TAUS_9))

    def cvar_value(self, s_odd: torch.Tensor, s_even: torch.Tensor, lambda_cvar: float = 0.30) -> torch.Tensor:
        q = self.forward(s_odd, s_even)
        q_mean = q.mean(dim=-1)
        q_tail = q[..., :3].mean(dim=-1)
        return q_mean - float(lambda_cvar) * (q_mean - q_tail)


@dataclass
class CVaRSHACConfigV10:
    actor_type: str = 'res_dual_stream'
    d_model: int = 96
    d_critic: int = 96
    n_quantiles: int = 9
    k_coarse: int = 4
    tau_coarse: float = 1.5
    k_fine: int = 8
    tau_fine: float = 0.9
    num_envs: int = 96
    horizon: int = 12
    total_iters: int = 80
    critic_epochs: int = 5
    critic_batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    tau: float = 0.05
    lambda_cvar: float = 0.30
    lambda_traj_sharpe: float = 0.0
    huber_kappa: float = 1.0
    action_reg_coef: float = 0.001
    carry_dropout_p: float = 0.30
    ckpt_selection: str = 'late_swa'
    swa_tail_frac: float = 0.35
    actor_lr: float = 0.00035
    critic_lr: float = 0.0007
    lr_min_ratio: float = 0.2
    weight_decay: float = 0.0001
    max_grad_norm: float = 1.0
    action_noise_start: float = 0.04
    action_noise_end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_v10_actor(cfg: CVaRSHACConfigV10, device: torch.device | str = 'cpu') -> nn.Module:
    if cfg.actor_type == 'dual_stream':
        return DualStreamRegimeGatedOddSymActor(
            odd_dim=STATE_ODD_DIM,
            even_dim=STATE_EVEN_DIM,
            d_model=cfg.d_model,
            k_coarse=cfg.k_coarse,
            tau_coarse=cfg.tau_coarse,
            k_fine=cfg.k_fine,
            tau_fine=cfg.tau_fine,
        ).to(device)
    return ResDualStreamOddSymActor(
        odd_dim=STATE_ODD_DIM,
        even_dim=STATE_EVEN_DIM,
        d_model=cfg.d_model,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
    ).to(device)


def build_v10_critic(cfg: CVaRSHACConfigV10, device: torch.device | str = 'cpu') -> EvenQuantileCritic:
    if int(cfg.n_quantiles) == 9:
        return EvenQuantileCritic9(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic).to(device)
    return EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic, n_quantiles=int(cfg.n_quantiles)).to(device)


class _GateRecorderWrapper(nn.Module):
    """Thin evaluation wrapper that records `last_gates` across OOS bars without duplicating rollout."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor
        self.gates: list[np.ndarray] = []

    def train(self, mode: bool = True):
        super().train(mode)
        self.actor.train(mode)
        return self

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor):
        out = self.actor(s_odd, s_even)
        if getattr(self.actor, 'last_gates', None) is not None:
            self.gates.append(self.actor.last_gates.detach().cpu().numpy()[0])
        return out


def probe_v10_equivariance(
    actor: nn.Module,
    critic: EvenQuantileCritic,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.30,
) -> dict:
    """Measure exact FP32 sign-flip & permutation equivariance on V10 actor & 9-quantile critic."""
    enforce_exact_fp32_cuda()
    dev = torch.device(device)
    was_a, was_c = actor.training, critic.training
    actor.eval()
    critic.eval()
    rng = np.random.default_rng(1010)

    max_mu_odd = max_std_even = max_q_even = max_cvar_even = max_perm_err = 0.0
    with torch.no_grad():
        for nc in n_coins_list:
            so = torch.tensor(rng.normal(0.0, 0.6, size=(4, nc, STATE_ODD_DIM)).astype(np.float32), device=dev)
            se = torch.tensor(np.abs(rng.normal(0.5, 0.4, size=(4, nc, STATE_EVEN_DIM))).astype(np.float32) + 0.05, device=dev)
            # Zero out the last coin in sample index 3 to verify dead-coin safety too
            se[3, -1] = 0.0
            so[3, -1] = 0.0

            mu_p, std_p = actor(so, se)
            mu_n, std_n = actor(-so, se)
            max_mu_odd = max(max_mu_odd, float((mu_p + mu_n).abs().max().item()))
            max_std_even = max(max_std_even, float((std_p - std_n).abs().max().item()))

            q_p, q_n = critic(so, se), critic(-so, se)
            cv_p = critic.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_even = max(max_q_even, float((q_p - q_n).abs().max().item()))
            max_cvar_even = max(max_cvar_even, float((cv_p - cv_n).abs().max().item()))

            perm = torch.tensor(rng.permutation(nc), dtype=torch.long, device=dev)
            mu_perm, _ = actor(so[:, perm], se[:, perm])
            max_perm_err = max(max_perm_err, float((mu_perm - mu_p[:, perm]).abs().max().item()))

    if was_a:
        actor.train()
    if was_c:
        critic.train()

    return {
        'mu_sign_odd_max_err': max_mu_odd,
        'std_sign_even_max_err': max_std_even,
        'q9_sign_even_max_err': max_q_even,
        'cvar_sign_even_max_err': max_cvar_even,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': (max_mu_odd == 0.0 and max_std_even == 0.0 and max_q_even == 0.0 and max_cvar_even == 0.0),
    }


def train_cvar_shac_v10_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV7,
    cfg: CVaRSHACConfigV10,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: CorrSqueezeCryptoEnv | None = None,
    eval_env_cached: CorrSqueezeCryptoEnv | None = None,
) -> tuple[nn.Module, EvenQuantileCritic, dict]:
    """Train one V10 fold-seed via zero-sync GPU CVaR_15%-SHAC + fast CPU B=1 OOS rollout."""
    enforce_exact_fp32_cuda()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    train_env = train_env_cached if train_env_cached is not None else CorrSqueezeCryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev
    )
    # Run B=1 OOS rollout on CPU to avoid ~12,000 `.item()` CUDA syncs + 30k tiny B=1 kernel launches
    if eval_env_cached is not None and eval_env_cached.device.type == 'cpu':
        eval_env_cpu = eval_env_cached
    else:
        eval_env_cpu = CorrSqueezeCryptoEnv(eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu')

    actor = build_v10_actor(cfg, device=dev)
    critic = build_v10_critic(cfg, device=dev)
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
    gen_dev = torch.Generator(device=dev)
    gen_dev.manual_seed(int(seed) + 17)

    swa_states: list[dict[str, torch.Tensor]] = []
    swa_start = int(math.floor(cfg.total_iters * (1.0 - float(cfg.swa_tail_frac))))
    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)

    for it in range(int(cfg.total_iters)):
        t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_dev)
        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_prev = torch.zeros_like(w_prev)
        rw_state = RewardState.zeros(B, dev)

        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_dev) < float(cfg.carry_dropout_p)).to(torch.float32)
            if float(cfg.carry_dropout_p) > 0.0
            else None
        )

        actor.train()
        opt_a.zero_grad(set_to_none=True)

        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        discount = 1.0
        step_net_rets: list[torch.Tensor] = []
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
            mu, _ = actor(s_odd, s_even, drop_carry_mask=drop_mask)

            alive_t = train_env.alive[t_obs].to(torch.float32)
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

            rew, rw_state, comps = reward_step_torch(
                rw_state, w_exec, w_prev, train_env.ret1[t_ret], train_env.funding[t_ret],
                train_env.vol_ref[t_obs], train_env.btc_beta[t_obs], cov_t, alive_t, reward_cfg,
            )
            step_net_rets.append(comps['net_ret'])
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
        term_cvar = target_critic.cvar_value(s_odd_end, s_even_end, lambda_cvar=cfg.lambda_cvar)

        actor_loss = -(traj_rew + discount * term_cvar).mean()
        if float(cfg.lambda_traj_sharpe) > 0.0:
            net_mat = torch.stack(step_net_rets, dim=0)  # [H, B]
            traj_sr = (net_mat.mean() / torch.sqrt(net_mat.var(unbiased=False) + 1e-8)) * math.sqrt(float(BARS_PER_YEAR))
            actor_loss = actor_loss - float(cfg.lambda_traj_sharpe) * traj_sr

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
            perm = torch.randperm(H * B, device=dev, generator=gen_dev)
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

    actor_cpu = build_v10_actor(cfg, device='cpu')
    actor_cpu.load_state_dict(avg_sd)
    actor_cpu.eval()
    rec = _GateRecorderWrapper(actor_cpu)
    w_test, info_test = deterministic_rollout_v7_actor(eval_env_cpu, rec, split.test_start, split.test_end, log_gates=False)

    gate_mean = gate_std = None
    if rec.gates:
        g_mat = np.stack(rec.gates, axis=0)
        gate_mean = [round(float(x), 4) for x in np.mean(g_mat, axis=0)]
        gate_std = [round(float(x), 4) for x in np.std(g_mat, axis=0)]

    # Strict 1-bar causal alignment verification segment metric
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

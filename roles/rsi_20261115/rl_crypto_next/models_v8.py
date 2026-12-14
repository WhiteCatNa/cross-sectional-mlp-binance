"""V8 Next-Gen Odd-Symmetric Temporal-Conv Actor & Hybrid Trajectory-Sharpe CVaR-SHAC Trainer.

Builds strictly on top of core_env.py and models_v7.py:
  - V8-H1 `TemporalConvDualStreamOddSymActor`: adds a strictly causal L=6 bar (24h) bias-free
    odd temporal convolution encoder (`sum_k W_k * x_{t-k}`) over recent odd market channels
    (capturing funding carry acceleration, order-flow velocity, and short-squeeze deceleration)
    before semantic gating + DualRes cross-asset factor routing, guaranteed 0.00e+00 FP32 oddness!
  - V8-H2 Hybrid Differentiable Trajectory-Sharpe + CVaR-SHAC Objective (`lambda_traj_sharpe`):
    supplements the 5-quantile CVaR terminal bootstrap with direct mini-batch annualized
    trajectory Sharpe gradient across the H-step differentiable rollout.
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
    eval_crypto_weight_matrix,
    project_weights_torch,
    reward_step_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import (
    CARRY_ODD_IDX,
    CROWD_ODD_IDX,
    PORT_ODD_IDX,
    PRICE_ODD_IDX,
    DualResEvenFactorRouter,
    EvenQuantileCritic,
    _ortho_init,
    _polyak_update,
    average_state_dicts,
    probe_v7_equivariance,
    quantile_huber_loss,
)


def build_causal_temporal_odd_window(
    X_odd: torch.Tensor,     # [T, N, 40]
    t_obs: torch.Tensor,     # [B]
    hist_len: int = 6,
) -> torch.Tensor:
    """Gather strictly causal `[B, L, N, 40]` odd market history using ONLY indices `<= t_obs`."""
    offsets = torch.arange(-(hist_len - 1), 1, dtype=torch.long, device=t_obs.device)  # [L] -> [-(L-1)..0]
    t_idx = torch.clamp(t_obs.unsqueeze(1) + offsets.unsqueeze(0), min=0)               # [B, L]
    return X_odd[t_idx]  # [B, L, N, 40]


class TemporalConvDualStreamOddSymActor(nn.Module):
    """V8-H1: Causal L-bar Temporal Conv1D + 3-Stream Semantic Gating + DualRes Factor Mixing.

    Guarantees IEEE-754 0.00e+00 FP32 sign-flip oddness on actor mean `mu` (and evenness on `std`),
    strict coin-permutation equivariance, and zero temporal future leakage.
    """

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_model: int = 64,
        hist_len: int = 6,
        k_coarse: int = 4,
        tau_coarse: float = 1.5,
        k_fine: int = 8,
        tau_fine: float = 0.9,
        init_log_std: float = -2.0,
    ) -> None:
        super().__init__()
        self.hist_len = int(hist_len)
        self.register_buffer('idx_price', torch.tensor(PRICE_ODD_IDX + PORT_ODD_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(CARRY_ODD_IDX + PORT_ODD_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(CROWD_ODD_IDX + PORT_ODD_IDX, dtype=torch.long), persistent=False)

        # Bias-free causal temporal mix over the last L=6 4h market odd snapshots (24h dynamics)
        self.temporal_mix = nn.Linear(MARKET_ODD_DIM * self.hist_len, MARKET_ODD_DIM, bias=False)
        # Initialize close to latest step (identity on t_obs) + small velocity residual
        with torch.no_grad():
            self.temporal_mix.weight.zero_()
            # Latest slice sits at indices [(hist_len-1)*40 : hist_len*40]
            s_last = (self.hist_len - 1) * MARKET_ODD_DIM
            self.temporal_mix.weight[:, s_last:s_last + MARKET_ODD_DIM] = 0.85 * torch.eye(MARKET_ODD_DIM)
            if self.hist_len >= 2:
                s_prev = (self.hist_len - 2) * MARKET_ODD_DIM
                self.temporal_mix.weight[:, s_prev:s_prev + MARKET_ODD_DIM] = 0.15 * torch.eye(MARKET_ODD_DIM)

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
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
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

        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and m not in (self.std_head[-1], self.temporal_mix, self.mu_head):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.mu_head, gain=0.4)

    def _combine_temporal(
        self,
        s_odd: torch.Tensor,                # [B, N, 42]
        m_odd_hist: torch.Tensor | None,    # [B, L, N, 40] or None
    ) -> torch.Tensor:
        m_cur = s_odd[..., :MARKET_ODD_DIM]
        p_cur = s_odd[..., MARKET_ODD_DIM:]
        if m_odd_hist is None:
            m_hist = m_cur.unsqueeze(1).expand(-1, self.hist_len, -1, -1)
        else:
            m_hist = m_odd_hist
        B, L, N, D = m_hist.shape
        # Reorder [B, N, L*D] so each asset applies temporal filter independently (permutation equivariant!)
        flat_hist = m_hist.permute(0, 2, 1, 3).reshape(B, N, L * D)
        m_dyn = torch.tanh(self.temporal_mix(flat_hist))
        # Blend instantaneous odd snapshot with bias-free temporal conv output
        m_eff = 0.5 * m_cur + 0.5 * m_dyn
        return torch.cat([m_eff, p_cur], dim=-1)

    def _raw_odd_branch(
        self,
        s_odd_eff: torch.Tensor,
        h_even: torch.Tensor,
        s_even: torch.Tensor,
        gates: torch.Tensor,
        alive: torch.Tensor,
        carry_scale: torch.Tensor,
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_p = torch.tanh(self.enc_price(s_odd_eff.index_select(-1, self.idx_price))) * af
        h_c = torch.tanh(self.enc_carry(s_odd_eff.index_select(-1, self.idx_carry))) * af * carry_scale
        h_k = torch.tanh(self.enc_crowd(s_odd_eff.index_select(-1, self.idx_crowd))) * af
        h_mix = (gates[..., 0:1] * h_p + gates[..., 1:2] * h_c + gates[..., 2:3] * h_k) * 3.0
        h_r = self.router(h_mix, h_even, alive, s_even)
        h = torch.tanh(self.odd_mid(h_mix + h_r)) * af
        return self.mu_head(h).squeeze(-1)

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        m_odd_hist: torch.Tensor | None = None,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h_even = self.even_enc(s_even) * af

        pool_even = h_even.sum(dim=1) / n_alive
        gates = torch.softmax(self.regime_gate_mlp(pool_even), dim=-1)
        self.last_gates = gates.detach()
        gates_b = gates.unsqueeze(1)

        if drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        hist_neg = None if m_odd_hist is None else -m_odd_hist
        eff_pos = self._combine_temporal(s_odd, m_odd_hist)
        eff_neg = self._combine_temporal(-s_odd, hist_neg)

        raw_pos = self._raw_odd_branch(eff_pos, h_even, s_even, gates_b, alive, carry_scale)
        raw_neg = self._raw_odd_branch(eff_neg, h_even, s_even, gates_b, alive, carry_scale)
        gain = (0.5 + 1.5 * torch.sigmoid(self.gain_head(h_even)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive

        log_std = self.std_head(h_even).squeeze(-1).clamp(-5.0, -0.3)
        std = torch.exp(log_std) * alive + (1.0 - alive) * 1e-4
        return mu, std


@dataclass
class CVaRSHACConfigV8:
    actor_type: str = 'temporal_dual_stream'  # 'temporal_dual_stream', 'dual_stream', or 'multires'
    hist_len: int = 6
    d_model: int = 64
    d_critic: int = 64
    k_coarse: int = 4
    tau_coarse: float = 1.5
    k_fine: int = 8
    tau_fine: float = 0.9
    num_envs: int = 12
    horizon: int = 12
    total_iters: int = 44
    critic_epochs: int = 4
    critic_batch_size: int = 72
    gamma: float = 0.99
    gae_lambda: float = 0.95
    tau: float = 0.05
    lambda_cvar: float = 0.25
    lambda_traj_sharpe: float = 0.35   # V8-H2: direct differentiable trajectory Sharpe term
    huber_kappa: float = 1.0
    action_reg_coef: float = 0.001
    carry_dropout_p: float = 0.25
    ckpt_selection: str = 'late_swa'
    swa_tail_frac: float = 0.35
    actor_lr: float = 0.0004
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.2
    weight_decay: float = 0.0001
    max_grad_norm: float = 1.0
    action_noise_start: float = 0.04
    action_noise_end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_v8_actor(cfg: CVaRSHACConfigV8, device: torch.device | str = 'cpu') -> nn.Module:
    if cfg.actor_type == 'temporal_dual_stream':
        return TemporalConvDualStreamOddSymActor(
            odd_dim=STATE_ODD_DIM,
            even_dim=STATE_EVEN_DIM,
            d_model=cfg.d_model,
            hist_len=cfg.hist_len,
            k_coarse=cfg.k_coarse,
            tau_coarse=cfg.tau_coarse,
            k_fine=cfg.k_fine,
            tau_fine=cfg.tau_fine,
        ).to(device)
    from roles.rsi_20261115.rl_crypto_next.models_v7 import DualStreamRegimeGatedOddSymActor, MultiResCryptoOddSymActor
    cls = DualStreamRegimeGatedOddSymActor if cfg.actor_type == 'dual_stream' else MultiResCryptoOddSymActor
    return cls(
        odd_dim=STATE_ODD_DIM,
        even_dim=STATE_EVEN_DIM,
        d_model=cfg.d_model,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
    ).to(device)


def deterministic_rollout_v8_actor(
    env: CorrSqueezeCryptoEnv,
    actor: nn.Module,
    start_bar: int,
    end_bar: int,
    *,
    hist_len: int = 6,
    log_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Deterministic causal OOS rollout supporting TemporalConv hist windows."""
    was_training = actor.training
    actor.eval()
    T_seg = end_bar - start_bar
    w_hist = np.zeros((T_seg, env.N), dtype=np.float32)

    w_prev = torch.zeros((1, env.N), dtype=torch.float32, device=env.device)
    dw_prev = torch.zeros_like(w_prev)
    rw_state = RewardState.zeros(1, env.device)
    r_cfg = env.reward_cfg
    e_cfg = env.env_cfg
    use_hist = isinstance(actor, TemporalConvDualStreamOddSymActor)

    comp_acc: dict[str, list[float]] = {}
    gate_acc: list[np.ndarray] = []

    with torch.no_grad():
        for local_t, t in enumerate(range(start_bar, end_bar)):
            t_obs = t
            t_ret = min(t + 1, env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = env.cov_shrunk[t_obs].unsqueeze(0)
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            t_tensor = torch.tensor([t_obs], dtype=torch.long, device=env.device)
            s_odd, s_even = env.build_obs(torch.tensor(t_obs, device=env.device), w_prev, dw_prev, eq_dd, port_vol, t_tensor)

            if use_hist:
                m_hist = build_causal_temporal_odd_window(env.X_odd, t_tensor, hist_len=hist_len)
                mu, _ = actor(s_odd, s_even, m_odd_hist=m_hist)
            else:
                mu, _ = actor(s_odd, s_even)

            if log_gates and hasattr(actor, 'last_gates') and actor.last_gates is not None:
                gate_acc.append(actor.last_gates.detach().cpu().numpy()[0])

            should_reb = (local_t % max(int(e_cfg.rebalance_bars), 1)) == 0
            alive_t = env.alive[t_obs].unsqueeze(0).to(torch.float32)
            if should_reb:
                v_eff = compute_squeeze_eff_vol(
                    env.vol_ref[t_obs].unsqueeze(0),
                    env.v6[t_obs].unsqueeze(0),
                    alive_t,
                    squeeze_v6_mult=e_cfg.squeeze_v6_mult,
                    vol_floor_rel=e_cfg.vol_floor_rel,
                    vol_floor=e_cfg.vol_floor,
                )
                w_exec = project_weights_torch(
                    torch.tanh(mu),
                    w_prev,
                    alive_t,
                    v_eff,
                    cov_t,
                    env.p_corr[t_obs].unsqueeze(0),
                    eq_dd,
                    e_cfg,
                    apply_deadband=True,
                )
            else:
                w_exec = w_prev * alive_t

            w_hist[local_t] = w_exec[0].cpu().numpy()
            rew, rw_state, comps = reward_step_torch(
                rw_state,
                w_exec,
                w_prev,
                env.ret1[t_ret].unsqueeze(0),
                env.funding[t_ret].unsqueeze(0),
                env.vol_ref[t_obs].unsqueeze(0),
                env.btc_beta[t_obs].unsqueeze(0),
                cov_t,
                alive_t,
                r_cfg,
            )
            for ck, cv in comps.items():
                comp_acc.setdefault(ck, []).append(float(cv.item()))
            comp_acc.setdefault('total_reward', []).append(float(rew.item()))
            dw_prev = w_exec - w_prev
            w_prev = w_exec

    if was_training:
        actor.train()

    tot_arr = np.asarray(comp_acc.get('total_reward', [0.0]), dtype=np.float64)
    var_tot = max(float(np.var(tot_arr)), 1e-12)
    telem_mean = {ck: round(float(np.mean(arr_l)), 5) for ck, arr_l in comp_acc.items()}
    var_shares = {}
    for ck, arr_l in comp_acc.items():
        if ck not in ('total_reward', 'net_ret') and len(arr_l) > 2:
            v = np.asarray(arr_l, dtype=np.float64)
            var_shares[ck] = round(float(np.cov(v, tot_arr)[0, 1]) / var_tot, 4)

    info: dict = {'telem_mean': telem_mean, 'var_shares': var_shares}
    if gate_acc:
        info['gate_mean'] = [round(float(x), 4) for x in np.mean(np.stack(gate_acc, axis=0), axis=0)]
    return w_hist, info


def probe_v8_equivariance(
    actor: nn.Module,
    critic: EvenQuantileCritic,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.25,
) -> dict:
    """Verify 0.00e+00 FP32 sign-flip & permutation equivariance including temporal odd history."""
    if not isinstance(actor, TemporalConvDualStreamOddSymActor):
        return probe_v7_equivariance(actor, critic, device=device, n_coins_list=n_coins_list, lambda_cvar=lambda_cvar)

    dev = torch.device(device)
    was_a = actor.training
    was_c = critic.training
    actor.eval()
    critic.eval()
    rng = np.random.default_rng(888)

    max_mu_odd = max_std_even = max_q_even = max_cvar_even = max_perm_err = 0.0
    with torch.no_grad():
        for nc in n_coins_list:
            so = torch.tensor(rng.normal(0.0, 0.6, size=(3, nc, STATE_ODD_DIM)).astype(np.float32), device=dev)
            se = torch.tensor(np.abs(rng.normal(0.5, 0.4, size=(3, nc, STATE_EVEN_DIM))).astype(np.float32) + 0.05, device=dev)
            mh = torch.tensor(rng.normal(0.0, 0.5, size=(3, actor.hist_len, nc, MARKET_ODD_DIM)).astype(np.float32), device=dev)

            mu_p, std_p = actor(so, se, m_odd_hist=mh)
            mu_n, std_n = actor(-so, se, m_odd_hist=-mh)
            max_mu_odd = max(max_mu_odd, float((mu_p + mu_n).abs().max().item()))
            max_std_even = max(max_std_even, float((std_p - std_n).abs().max().item()))

            q_p, q_n = critic(so, se), critic(-so, se)
            cv_p, cv_n = critic.cvar_value(so, se, lambda_cvar), critic.cvar_value(-so, se, lambda_cvar)
            max_q_even = max(max_q_even, float((q_p - q_n).abs().max().item()))
            max_cvar_even = max(max_cvar_even, float((cv_p - cv_n).abs().max().item()))

            perm = torch.tensor(rng.permutation(nc), dtype=torch.long, device=dev)
            mu_perm, _ = actor(so[:, perm], se[:, perm], m_odd_hist=mh[:, :, perm])
            max_perm_err = max(max_perm_err, float((mu_perm - mu_p[:, perm]).abs().max().item()))

    if was_a:
        actor.train()
    if was_c:
        critic.train()
    return {
        'mu_sign_odd_max_err': max_mu_odd,
        'std_sign_even_max_err': max_std_even,
        'q5_sign_even_max_err': max_q_even,
        'cvar_sign_even_max_err': max_cvar_even,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': (max_mu_odd == 0.0 and max_std_even == 0.0 and max_q_even == 0.0 and max_cvar_even == 0.0),
    }


def train_cvar_shac_v8_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV7,
    cfg: CVaRSHACConfigV8,
    *,
    seed: int,
    device: torch.device | str = 'cpu',
    train_env_cached: CorrSqueezeCryptoEnv | None = None,
    eval_env_cached: CorrSqueezeCryptoEnv | None = None,
) -> tuple[nn.Module, EvenQuantileCritic, dict]:
    """Train one V8 fold-seed via TemporalConv + Hybrid Trajectory-Sharpe CVaR-SHAC."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = torch.device(device)

    train_env = train_env_cached if train_env_cached is not None else CorrSqueezeCryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev
    )
    eval_env = eval_env_cached if eval_env_cached is not None else CorrSqueezeCryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev
    )

    actor = build_v8_actor(cfg, device=dev)
    critic = EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic).to(dev)
    target_critic = copy.deepcopy(critic)
    use_hist = isinstance(actor, TemporalConvDualStreamOddSymActor)

    opt_a = torch.optim.AdamW(actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + 1, int(cfg.hist_len))
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B = int(cfg.num_envs)
    H = int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    swa_states: list[dict[str, torch.Tensor]] = []
    swa_start = int(math.floor(cfg.total_iters * (1.0 - float(cfg.swa_tail_frac))))
    last_actor_loss = last_critic_loss = 0.0

    for it in range(int(cfg.total_iters)):
        t_starts = rng.integers(min_t_start, max_start, size=B)
        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_prev = torch.zeros_like(w_prev)
        rw_state = RewardState.zeros(B, dev)

        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = None
        if float(cfg.carry_dropout_p) > 0.0:
            drop_mask = torch.tensor((rng.random(B) < float(cfg.carry_dropout_p)).astype(np.float32), device=dev)

        actor.train()
        opt_a.zero_grad(set_to_none=True)

        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        discount = 1.0
        step_net_rets: list[torch.Tensor] = []
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        buf_rew: list[torch.Tensor] = []

        for h_step in range(H):
            t_obs = torch.tensor(t_starts + h_step, dtype=torch.long, device=dev)
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = train_env.cov_shrunk[t_obs]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs(t_obs, w_prev, dw_prev, eq_dd, port_vol, torch.full((B,), h_step, dtype=torch.long, device=dev))

            if use_hist:
                m_hist = build_causal_temporal_odd_window(train_env.X_odd, t_obs, hist_len=cfg.hist_len)
                mu, _ = actor(s_odd, s_even, m_odd_hist=m_hist, drop_carry_mask=drop_mask)
            else:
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

        t_obs_end = torch.clamp(torch.tensor(t_starts + H, dtype=torch.long, device=dev), max=train_env.T - 1)
        eq_dd_end = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_end = train_env.cov_shrunk[t_obs_end]
        p_vol_end = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, cov_end, w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_end, s_even_end = train_env.build_obs(
            t_obs_end, w_prev, dw_prev, eq_dd_end, p_vol_end, torch.full((B,), H, dtype=torch.long, device=dev)
        )
        term_cvar = target_critic.cvar_value(s_odd_end, s_even_end, lambda_cvar=cfg.lambda_cvar)

        # V8-H2: Differentiable multi-step Trajectory Sharpe term across H x B rollout returns
        net_mat = torch.stack(step_net_rets, dim=0)  # [H, B]
        traj_sr = (net_mat.mean() / torch.sqrt(net_mat.var(unbiased=False) + 1e-8)) * math.sqrt(float(BARS_PER_YEAR))
        actor_loss = -(traj_rew + discount * term_cvar).mean() - float(cfg.lambda_traj_sharpe) * traj_sr
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), float(cfg.max_grad_norm))
        opt_a.step()
        sched_a.step()
        last_actor_loss = float(actor_loss.item())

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

        flat_o, flat_e, flat_t = b_o.view(H * B, train_env.N, STATE_ODD_DIM), b_e.view(H * B, train_env.N, STATE_EVEN_DIM), q_targ.view(H * B, -1)
        critic.train()
        bsz = min(int(cfg.critic_batch_size), H * B)
        for _ in range(int(cfg.critic_epochs)):
            perm = torch.tensor(rng.permutation(H * B), dtype=torch.long, device=dev)
            for s0 in range(0, H * B, bsz):
                idx = perm[s0:s0 + bsz]
                opt_c.zero_grad(set_to_none=True)
                c_loss = quantile_huber_loss(critic(flat_o[idx], flat_e[idx]), flat_t[idx], kappa=float(cfg.huber_kappa))
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg.max_grad_norm))
                opt_c.step()
                last_critic_loss = float(c_loss.item())
        sched_c.step()
        _polyak_update(target_critic, critic, float(cfg.tau))

        if it >= swa_start:
            swa_states.append({k: v.detach().cpu().clone() for k, v in actor.state_dict().items()})

    if cfg.ckpt_selection == 'late_swa' and swa_states:
        actor.load_state_dict({k: v.to(dev) for k, v in average_state_dicts(swa_states).items()})

    w_test, info_test = deterministic_rollout_v8_actor(
        eval_env, actor, split.test_start, split.test_end, hist_len=cfg.hist_len, log_gates=True
    )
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
        'gate_mean': info_test.get('gate_mean'),
        'w_test_oos': w_test,
    }
    return actor, critic, log

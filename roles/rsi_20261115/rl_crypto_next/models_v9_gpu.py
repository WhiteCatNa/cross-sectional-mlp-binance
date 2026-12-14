"""V9 GPU-Scale Odd-Symmetric Architecture (EvenCrossAssetAttn + TemporalConv + DualStream)
and Heavy-Batch Differentiable CVaR-SHAC + Trajectory-Sharpe/Sortino Trainer.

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
    quantile_huber_loss,
)
from roles.rsi_20261115.rl_crypto_next.models_v8 import build_causal_temporal_odd_window


def enforce_exact_fp32_cuda() -> None:
    """Disable TF32 on Ampere/Ada GPUs so FP32 equivariance holds bit-for-bit."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


class EvenCrossAssetAttn(nn.Module):
    """V9-H1: Permutation-equivariant Multi-Head Attention where Q, K depend ONLY on sign-even
    state `s_even` and aggregate strictly sign-odd coin embeddings `h_odd`.
    """

    def __init__(self, even_dim: int, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f'd_model ({d_model}) must be divisible by n_heads ({n_heads})')
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(even_dim, d_model, bias=True)
        self.k_proj = nn.Linear(even_dim, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        for m in self.modules():
            _ortho_init(m, gain=0.7)

    def forward(self, h_odd: torch.Tensor, h_even: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        # h_odd: [B, N, D], h_even: [B, N, D], alive: [B, N]
        B, N, _ = h_odd.shape
        H, hd = self.n_heads, self.head_dim
        alive_b = alive > 0.5
        af = alive.unsqueeze(-1).to(h_odd.dtype)

        q = self.q_proj(h_even).view(B, N, H, hd).transpose(1, 2)  # [B, H, N, hd]
        k = self.k_proj(h_even).view(B, N, H, hd).transpose(1, 2)
        v = self.v_proj(h_odd).view(B, N, H, hd).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(hd))  # [B, H, N, N]
        big_neg = torch.finfo(h_odd.dtype).min / 4.0
        key_mask = (~alive_b).view(B, 1, 1, N)
        scores = scores.masked_fill(key_mask, big_neg)
        attn = torch.softmax(scores, dim=-1) * alive.view(B, 1, 1, N).to(h_odd.dtype)

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.d_model)
        return self.o_proj(ctx) * af


class ApexAttnTemporalDualOddSymActor(nn.Module):
    """V9 GPU-Scale Odd-Symmetric Actor (d=128, hist_len=8, Semantic Gating, DualRes + EvenCrossAssetAttn)."""

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_model: int = 128,
        hist_len: int = 8,
        n_heads: int = 4,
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

        self.temporal_mix = nn.Linear(MARKET_ODD_DIM * self.hist_len, MARKET_ODD_DIM, bias=False)
        with torch.no_grad():
            self.temporal_mix.weight.zero_()
            s0 = (self.hist_len - 1) * MARKET_ODD_DIM
            self.temporal_mix.weight[:, s0:s0 + MARKET_ODD_DIM] = 0.85 * torch.eye(MARKET_ODD_DIM)
            if self.hist_len >= 2:
                s1 = (self.hist_len - 2) * MARKET_ODD_DIM
                self.temporal_mix.weight[:, s1:s1 + MARKET_ODD_DIM] = 0.15 * torch.eye(MARKET_ODD_DIM)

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
        self.cross_attn = EvenCrossAssetAttn(d_model, d_model, n_heads=n_heads)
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

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (self.std_head[-1], self.temporal_mix, self.mu_head):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.mu_head, gain=0.4)

    def _combine_temporal(self, s_odd: torch.Tensor, m_odd_hist: torch.Tensor | None) -> torch.Tensor:
        if self.hist_len <= 1:
            return s_odd
        m_cur = s_odd[..., :MARKET_ODD_DIM]
        p_cur = s_odd[..., MARKET_ODD_DIM:]
        m_hist = m_cur.unsqueeze(1).expand(-1, self.hist_len, -1, -1) if m_odd_hist is None else m_odd_hist
        B, L, N, D = m_hist.shape
        m_dyn = torch.tanh(self.temporal_mix(m_hist.permute(0, 2, 1, 3).reshape(B, N, L * D)))
        return torch.cat([0.5 * m_cur + 0.5 * m_dyn, p_cur], dim=-1)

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
        h_a = self.cross_attn(h_mix, h_even, alive)
        h = torch.tanh(self.odd_mid(h_mix + 0.5 * h_r + 0.5 * h_a)) * af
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
class CVaRSHACConfigV9:
    actor_type: str = 'dual_stream'  # 'dual_stream', 'dual_attn', or 'temporal_dual_stream'
    hist_len: int = 1
    d_model: int = 96
    d_critic: int = 96
    n_heads: int = 4
    k_coarse: int = 4
    tau_coarse: float = 1.5
    k_fine: int = 8
    tau_fine: float = 0.9
    num_envs: int = 96
    horizon: int = 12
    total_iters: int = 72
    critic_epochs: int = 5
    critic_batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    tau: float = 0.05
    lambda_cvar: float = 0.25
    lambda_traj_sharpe: float = 0.0
    lambda_sortino: float = 0.0
    huber_kappa: float = 1.0
    action_reg_coef: float = 0.001
    carry_dropout_p: float = 0.25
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


def build_v9_actor(cfg: CVaRSHACConfigV9, device: torch.device | str = 'cpu') -> nn.Module:
    if cfg.actor_type in ('dual_attn', 'apex_attn_dual'):
        return ApexAttnTemporalDualOddSymActor(
            odd_dim=STATE_ODD_DIM,
            even_dim=STATE_EVEN_DIM,
            d_model=cfg.d_model,
            hist_len=cfg.hist_len,
            n_heads=cfg.n_heads,
            k_coarse=cfg.k_coarse,
            tau_coarse=cfg.tau_coarse,
            k_fine=cfg.k_fine,
            tau_fine=cfg.tau_fine,
        ).to(device)
    if cfg.actor_type == 'dual_stream':
        from roles.rsi_20261115.rl_crypto_next.models_v7 import DualStreamRegimeGatedOddSymActor
        return DualStreamRegimeGatedOddSymActor(
            odd_dim=STATE_ODD_DIM,
            even_dim=STATE_EVEN_DIM,
            d_model=cfg.d_model,
            k_coarse=cfg.k_coarse,
            tau_coarse=cfg.tau_coarse,
            k_fine=cfg.k_fine,
            tau_fine=cfg.tau_fine,
        ).to(device)
    from roles.rsi_20261115.rl_crypto_next.models_v8 import TemporalConvDualStreamOddSymActor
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


def deterministic_rollout_v9_actor(
    env: CorrSqueezeCryptoEnv,
    actor: nn.Module,
    start_bar: int,
    end_bar: int,
    *,
    hist_len: int = 8,
    log_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    from roles.rsi_20261115.rl_crypto_next.models_v8 import deterministic_rollout_v8_actor
    # Both V9 & V8 temporal actors share `m_odd_hist` keyword API; reuse shared rollout cleanly
    return deterministic_rollout_v8_actor_compat(env, actor, start_bar, end_bar, hist_len=hist_len, log_gates=log_gates)


def deterministic_rollout_v8_actor_compat(
    env: CorrSqueezeCryptoEnv,
    actor: nn.Module,
    start_bar: int,
    end_bar: int,
    *,
    hist_len: int = 8,
    log_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    was_training = actor.training
    actor.eval()
    T_seg = end_bar - start_bar
    w_hist = np.zeros((T_seg, env.N), dtype=np.float32)

    w_prev = torch.zeros((1, env.N), dtype=torch.float32, device=env.device)
    dw_prev = torch.zeros_like(w_prev)
    rw_state = RewardState.zeros(1, env.device)
    r_cfg = env.reward_cfg
    e_cfg = env.env_cfg
    use_hist = int(getattr(actor, 'hist_len', 1)) > 1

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
                    torch.tanh(mu), w_prev, alive_t, v_eff, cov_t, env.p_corr[t_obs].unsqueeze(0), eq_dd, e_cfg, apply_deadband=True
                )
            else:
                w_exec = w_prev * alive_t

            w_hist[local_t] = w_exec[0].cpu().numpy()
            rew, rw_state, comps = reward_step_torch(
                rw_state, w_exec, w_prev, env.ret1[t_ret].unsqueeze(0), env.funding[t_ret].unsqueeze(0),
                env.vol_ref[t_obs].unsqueeze(0), env.btc_beta[t_obs].unsqueeze(0), cov_t, alive_t, r_cfg,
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
    var_shares = {
        ck: round(float(np.cov(np.asarray(arr_l, dtype=np.float64), tot_arr)[0, 1]) / var_tot, 4)
        for ck, arr_l in comp_acc.items()
        if ck not in ('total_reward', 'net_ret') and len(arr_l) > 2
    }
    info: dict = {'telem_mean': telem_mean, 'var_shares': var_shares}
    if gate_acc:
        info['gate_mean'] = [round(float(x), 4) for x in np.mean(np.stack(gate_acc, axis=0), axis=0)]
    return w_hist, info


def probe_v9_equivariance(
    actor: nn.Module,
    critic: EvenQuantileCritic,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.25,
) -> dict:
    enforce_exact_fp32_cuda()
    dev = torch.device(device)
    was_a, was_c = actor.training, critic.training
    actor.eval()
    critic.eval()
    rng = np.random.default_rng(999)
    hist_len = int(getattr(actor, 'hist_len', 1))
    use_hist = hist_len > 1

    max_mu_odd = max_std_even = max_q_even = max_cvar_even = max_perm_err = 0.0
    with torch.no_grad():
        for nc in n_coins_list:
            so = torch.tensor(rng.normal(0.0, 0.6, size=(3, nc, STATE_ODD_DIM)).astype(np.float32), device=dev)
            se = torch.tensor(np.abs(rng.normal(0.5, 0.4, size=(3, nc, STATE_EVEN_DIM))).astype(np.float32) + 0.05, device=dev)
            if use_hist:
                mh = torch.tensor(rng.normal(0.0, 0.5, size=(3, hist_len, nc, MARKET_ODD_DIM)).astype(np.float32), device=dev)
                mu_p, std_p = actor(so, se, m_odd_hist=mh)
                mu_n, std_n = actor(-so, se, m_odd_hist=-mh)
            else:
                mh = None
                mu_p, std_p = actor(so, se)
                mu_n, std_n = actor(-so, se)
            max_mu_odd = max(max_mu_odd, float((mu_p + mu_n).abs().max().item()))
            max_std_even = max(max_std_even, float((std_p - std_n).abs().max().item()))

            q_p, q_n = critic(so, se), critic(-so, se)
            cv_p, cv_n = critic.cvar_value(so, se, lambda_cvar), critic.cvar_value(-so, se, lambda_cvar)
            max_q_even = max(max_q_even, float((q_p - q_n).abs().max().item()))
            max_cvar_even = max(max_cvar_even, float((cv_p - cv_n).abs().max().item()))

            perm = torch.tensor(rng.permutation(nc), dtype=torch.long, device=dev)
            if use_hist and mh is not None:
                mu_perm, _ = actor(so[:, perm], se[:, perm], m_odd_hist=mh[:, :, perm])
            else:
                mu_perm, _ = actor(so[:, perm], se[:, perm])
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


def train_cvar_shac_v9_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV7,
    cfg: CVaRSHACConfigV9,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: CorrSqueezeCryptoEnv | None = None,
    eval_env_cached: CorrSqueezeCryptoEnv | None = None,
) -> tuple[nn.Module, EvenQuantileCritic, dict]:
    """Train one V9 GPU-scale fold-seed with Heavy-Batch Trajectory-Sharpe/Sortino + CVaR-SHAC."""
    enforce_exact_fp32_cuda()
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

    actor = build_v9_actor(cfg, device=dev)
    critic = EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic).to(dev)
    target_critic = copy.deepcopy(critic)

    opt_a = torch.optim.AdamW(actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + 1, int(cfg.hist_len))
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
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
        drop_mask = (
            torch.tensor((rng.random(B) < float(cfg.carry_dropout_p)).astype(np.float32), device=dev)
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
            t_obs = torch.tensor(t_starts + h_step, dtype=torch.long, device=dev)
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = train_env.cov_shrunk[t_obs]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs(t_obs, w_prev, dw_prev, eq_dd, port_vol, torch.full((B,), h_step, dtype=torch.long, device=dev))
            if int(cfg.hist_len) > 1 and hasattr(actor, 'hist_len'):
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

        actor_loss = -(traj_rew + discount * term_cvar).mean()
        if float(cfg.lambda_traj_sharpe) > 0.0:
            net_mat = torch.stack(step_net_rets, dim=0)
            traj_sr = (net_mat.mean() / torch.sqrt(net_mat.var(unbiased=False) + 1e-8)) * math.sqrt(float(BARS_PER_YEAR))
            actor_loss = actor_loss - float(cfg.lambda_traj_sharpe) * traj_sr
        if float(cfg.lambda_sortino) > 0.0:
            net_mat = torch.stack(step_net_rets, dim=0)
            dn_mat = torch.relu(-net_mat)
            traj_sortino = (net_mat.mean() / torch.sqrt((dn_mat * dn_mat).mean() + 1e-8)) * math.sqrt(float(BARS_PER_YEAR))
            actor_loss = actor_loss - float(cfg.lambda_sortino) * traj_sortino
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), float(cfg.max_grad_norm))
        opt_a.step()
        sched_a.step()
        last_actor_loss = float(actor_loss.item())

        with torch.no_grad():
            b_o, b_e, b_r = torch.stack(buf_odd, dim=0), torch.stack(buf_even, dim=0), torch.stack(buf_rew, dim=0)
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
            perm = torch.randperm(H * B, device=dev)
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

    w_test, info_test = deterministic_rollout_v9_actor(
        eval_env, actor, split.test_start, split.test_end, hist_len=cfg.hist_len, log_gates=True
    )
    w_full = np.zeros((eval_bundle.X_odd.shape[0], eval_bundle.X_odd.shape[1]), dtype=np.float32)
    w_full[split.test_start:split.test_end] = w_test
    prev_seg = np.maximum(np.arange(split.test_start, split.test_end) - 1, 0)
    we_seg = w_full[prev_seg]
    r_seg, f_seg = eval_bundle.ret1[split.test_start:split.test_end], eval_bundle.funding[split.test_start:split.test_end]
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

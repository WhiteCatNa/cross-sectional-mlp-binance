"""V7 Odd-Symmetric & Distributional Neural Architectures and Differentiable CVaR-SHAC Trainer.

Includes:
  - MultiResCryptoOddSymActor (K_c=4, K_f=8 dual-resolution factor router, 0.00e+00 FP32 oddness)
  - DualStreamRegimeGatedOddSymActor (V7-H2: Price/Idio + Carry/Basis + Crowding streams with
    permutation-invariant even regime gating & training-only carry dropout, 0.00e+00 FP32 oddness)
  - EvenQuantileCritic (5-quantile QR-DQN critic with exact 0.00e+00 FP32 evenness)
  - Differentiable Short-Horizon CVaR-SHAC Trainer with CorrSqueezeDiffSim & Late-SWA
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
    eval_crypto_weight_matrix,
    project_weights_torch,
    reward_step_torch,
)

QUANTILE_TAUS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
PRICE_ODD_IDX: tuple[int, ...] = tuple(list(range(0, 19)) + list(range(35, 40)))  # 24 channels
CARRY_ODD_IDX: tuple[int, ...] = tuple(range(19, 30))                               # 11 channels (funding + premium)
CROWD_ODD_IDX: tuple[int, ...] = tuple(range(30, 35))                               # 5 channels (LSR / taker flow)
PORT_ODD_IDX: tuple[int, ...] = (40, 41)                                            # 2 portfolio channels


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not states:
        raise ValueError('Cannot average empty state list')
    if len(states) == 1:
        return {k: v.clone() for k, v in states[0].items()}
    avg: dict[str, torch.Tensor] = {}
    inv_n = 1.0 / float(len(states))
    for k in states[0].keys():
        t = states[0][k].float().clone()
        for s in states[1:]:
            t = t + s[k].float()
        avg[k] = (t * inv_n).to(states[0][k].dtype)
    return avg


def _polyak_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - float(tau)).add_(sp.data, alpha=float(tau))


class DualResEvenFactorRouter(nn.Module):
    """Permutation-invariant dual-resolution (K_c=4 coarse + K_f=8 fine) attention factor router."""

    def __init__(
        self,
        even_in: int,
        d_model: int,
        *,
        k_coarse: int = 4,
        tau_coarse: float = 1.5,
        k_fine: int = 8,
        tau_fine: float = 0.9,
    ) -> None:
        super().__init__()
        self.k_coarse = int(k_coarse)
        self.tau_coarse = float(tau_coarse)
        self.k_fine = int(k_fine)
        self.tau_fine = float(tau_fine)
        self.proj_coarse = nn.Linear(d_model, self.k_coarse, bias=True)
        self.proj_fine = nn.Linear(d_model, self.k_fine, bias=True)
        self.even_gate = nn.Sequential(
            nn.Linear(even_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_proj = nn.Linear(d_model * 3, d_model, bias=False)
        for m in self.modules():
            _ortho_init(m, gain=0.8)

    def forward(
        self,
        h_odd: torch.Tensor,      # [B, N, D] strictly odd
        h_even: torch.Tensor,     # [B, N, D] strictly even
        alive: torch.Tensor,      # [B, N] bool/float
        s_even: torch.Tensor,     # [B, N, E]
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1).to(h_odd.dtype)
        big_neg = torch.finfo(h_odd.dtype).min / 4.0
        alive_b = alive > 0.5

        lc = (self.proj_coarse(h_even) / self.tau_coarse).masked_fill(~alive_b.unsqueeze(-1), big_neg)
        ac = torch.softmax(lc, dim=1) * af
        fc = torch.einsum('bnk,bnd->bkd', ac, h_odd)
        u_c = torch.einsum('bnk,bkd->bnd', ac, fc)

        lf = (self.proj_fine(h_even) / self.tau_fine).masked_fill(~alive_b.unsqueeze(-1), big_neg)
        af_w = torch.softmax(lf, dim=1) * af
        ff = torch.einsum('bnk,bnd->bkd', af_w, h_odd)
        u_f = torch.einsum('bnk,bkd->bnd', af_w, ff)

        g = torch.sigmoid(self.even_gate(s_even))
        mixed = self.out_proj(torch.cat([h_odd, u_c * g, u_f * g], dim=-1)) * af
        return mixed


class MultiResCryptoOddSymActor(nn.Module):
    """Exact 0.00e+00 FP32 odd-symmetric actor with dual-resolution factor mixing."""

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 1.5,
        k_fine: int = 8,
        tau_fine: float = 0.9,
        init_log_std: float = -2.0,
    ) -> None:
        super().__init__()
        self.odd_enc = nn.Linear(odd_dim, d_model, bias=False)
        self.even_enc = nn.Sequential(
            nn.Linear(even_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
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
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.std_head[-1]:
                _ortho_init(m, gain=0.8)
        _ortho_init(self.mu_head, gain=0.4)

    def _raw_odd_branch(
        self,
        s_odd: torch.Tensor,
        h_even: torch.Tensor,
        s_even: torch.Tensor,
        alive: torch.Tensor,
    ) -> torch.Tensor:
        h_o = torch.tanh(self.odd_enc(s_odd)) * alive.unsqueeze(-1)
        h_r = self.router(h_o, h_even, alive, s_even)
        h = torch.tanh(self.odd_mid(h_o + h_r)) * alive.unsqueeze(-1)
        return self.mu_head(h).squeeze(-1)

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        drop_carry_mask: torch.Tensor | None = None,  # accepted for uniform API
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        h_even = self.even_enc(s_even) * alive.unsqueeze(-1)
        # Exact IEEE-754 0.00e+00 antisymmetrization
        raw_pos = self._raw_odd_branch(s_odd, h_even, s_even, alive)
        raw_neg = self._raw_odd_branch(-s_odd, h_even, s_even, alive)
        gain = (0.5 + 1.5 * torch.sigmoid(self.gain_head(h_even)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        # Cross-sectional alive zero-centering preserves exact oddness & permutation equivariance
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive

        log_std = self.std_head(h_even).squeeze(-1).clamp(-5.0, -0.3)
        std = torch.exp(log_std) * alive + (1.0 - alive) * 1e-4
        return mu, std


class DualStreamRegimeGatedOddSymActor(nn.Module):
    """V7-H2 Regime-Gated Multi-Stream Odd-Symmetric Actor (Price/Idio + Carry/Basis + Crowding).

    Splits market odd inputs into 3 semantic streams (with portfolio odd state concatenated to each),
    dynamically blends them via a permutation-invariant even regime gate `g(s_even) in Delta^3`,
    routes across assets via DualResEvenFactorRouter, and guarantees bit-exact 0.00e+00 FP32 oddness.
    """

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_model: int = 64,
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
        # Permutation-invariant portfolio-level regime gate -> weights [price, carry, crowd]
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

        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.std_head[-1]:
                _ortho_init(m, gain=0.8)
        _ortho_init(self.mu_head, gain=0.4)

    def _raw_odd_branch(
        self,
        s_odd: torch.Tensor,
        h_even: torch.Tensor,
        s_even: torch.Tensor,
        gates: torch.Tensor,       # [B, 1, 3]
        alive: torch.Tensor,
        carry_scale: torch.Tensor, # [B, 1, 1]
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_p = torch.tanh(self.enc_price(s_odd.index_select(-1, self.idx_price))) * af
        h_c = torch.tanh(self.enc_carry(s_odd.index_select(-1, self.idx_carry))) * af * carry_scale
        h_k = torch.tanh(self.enc_crowd(s_odd.index_select(-1, self.idx_crowd))) * af
        h_mix = (
            gates[..., 0:1] * h_p
            + gates[..., 1:2] * h_c
            + gates[..., 2:3] * h_k
        ) * 3.0  # preserve O(1) hidden norm under equal 1/3 gating
        h_r = self.router(h_mix, h_even, alive, s_even)
        h = torch.tanh(self.odd_mid(h_mix + h_r)) * af
        return self.mu_head(h).squeeze(-1)

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h_even = self.even_enc(s_even) * af

        # Permutation-invariant pooled even context -> regime weights over 3 semantic streams
        pool_even = (h_even.sum(dim=1) / n_alive)  # [B, D]
        gates = torch.softmax(self.regime_gate_mlp(pool_even), dim=-1)  # [B, 3]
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


class EvenQuantileCritic(nn.Module):
    """Distributional 5-quantile Critic predicting tau in QUANTILE_TAUS with exact 0.00e+00 FP32 evenness."""

    def __init__(
        self,
        odd_dim: int = STATE_ODD_DIM,
        even_dim: int = STATE_EVEN_DIM,
        d_critic: int = 64,
        n_quantiles: int = len(QUANTILE_TAUS),
    ) -> None:
        super().__init__()
        self.n_quantiles = int(n_quantiles)
        self.coin_mlp = nn.Sequential(
            nn.Linear(odd_dim + even_dim, d_critic),
            nn.GELU(),
            nn.Linear(d_critic, d_critic),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_critic * 2, d_critic),
            nn.GELU(),
            nn.Linear(d_critic, self.n_quantiles),
        )
        for m in self.modules():
            _ortho_init(m, gain=0.8)

    def _raw_eval(self, s_odd: torch.Tensor, s_even: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        x = torch.cat([s_odd, s_even], dim=-1)
        emb = self.coin_mlp(x) * af
        pooled = emb.sum(dim=1) / n_alive
        max_pool = (emb - (1.0 - af) * 1e4).max(dim=1).values
        return self.head(torch.cat([pooled, max_pool], dim=-1))

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor) -> torch.Tensor:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        # Exact IEEE-754 0.00e+00 sign-evenness across all 5 quantiles
        q_pos = self._raw_eval(s_odd, s_even, alive)
        q_neg = self._raw_eval(-s_odd, s_even, alive)
        return 0.5 * (q_pos + q_neg)

    def cvar_value(self, s_odd: torch.Tensor, s_even: torch.Tensor, lambda_cvar: float = 0.25) -> torch.Tensor:
        q = self.forward(s_odd, s_even)
        q_mean = q.mean(dim=-1)
        q_tail = q[..., 0]
        return q_mean - float(lambda_cvar) * (q_mean - q_tail)


def quantile_huber_loss(
    q_pred: torch.Tensor,   # [B, K]
    target: torch.Tensor,   # [B, K] or [B, 1]
    *,
    taus: tuple[float, ...] = QUANTILE_TAUS,
    kappa: float = 1.0,
) -> torch.Tensor:
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    if target.shape[1] == 1:
        target = target.expand(-1, q_pred.shape[1])
    u = target.unsqueeze(1) - q_pred.unsqueeze(2)  # [B, K_pred, K_targ]
    abs_u = torch.abs(u)
    huber = torch.where(abs_u <= kappa, 0.5 * u * u, kappa * (abs_u - 0.5 * kappa))
    tau_t = torch.tensor(taus, dtype=q_pred.dtype, device=q_pred.device).view(1, -1, 1)
    weight = torch.abs(tau_t - (u.detach() < 0.0).to(q_pred.dtype))
    return (weight * huber).mean()


# ---------------------------------------------------------------------------
# Equivariance Probe (N=60 and N=16)
# ---------------------------------------------------------------------------

def probe_v7_equivariance(
    actor: nn.Module,
    critic: EvenQuantileCritic,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.25,
) -> dict:
    """Measure exact FP32 sign-flip & coin-permutation equivariance on actor & 5-quantile critic."""
    dev = torch.device(device)
    was_a = actor.training
    was_c = critic.training
    actor.eval()
    critic.eval()
    rng = np.random.default_rng(777)

    max_mu_odd = 0.0
    max_std_even = 0.0
    max_q_even = 0.0
    max_cvar_even = 0.0
    max_perm_err = 0.0

    with torch.no_grad():
        for nc in n_coins_list:
            so = torch.tensor(rng.normal(0.0, 0.6, size=(4, nc, STATE_ODD_DIM)).astype(np.float32), device=dev)
            se = torch.tensor(np.abs(rng.normal(0.5, 0.4, size=(4, nc, STATE_EVEN_DIM))).astype(np.float32) + 0.05, device=dev)

            mu_p, std_p = actor(so, se)
            mu_n, std_n = actor(-so, se)
            max_mu_odd = max(max_mu_odd, float((mu_p + mu_n).abs().max().item()))
            max_std_even = max(max_std_even, float((std_p - std_n).abs().max().item()))

            q_p = critic(so, se)
            q_n = critic(-so, se)
            cvar_p = critic.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cvar_n = critic.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_even = max(max_q_even, float((q_p - q_n).abs().max().item()))
            max_cvar_even = max(max_cvar_even, float((cvar_p - cvar_n).abs().max().item()))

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
        'q5_sign_even_max_err': max_q_even,
        'cvar_sign_even_max_err': max_cvar_even,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': (max_mu_odd == 0.0 and max_std_even == 0.0 and max_q_even == 0.0 and max_cvar_even == 0.0),
    }


# ---------------------------------------------------------------------------
# Differentiable Short-Horizon CVaR-SHAC Trainer (V7)
# ---------------------------------------------------------------------------

@dataclass
class CVaRSHACConfigV7:
    actor_type: str = 'dual_stream'   # 'dual_stream' or 'multires'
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


def build_v7_actor(cfg: CVaRSHACConfigV7, device: torch.device | str = 'cpu') -> nn.Module:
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


def train_cvar_shac_v7_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV7,
    cfg: CVaRSHACConfigV7,
    *,
    seed: int,
    device: torch.device | str = 'cpu',
    train_env_cached: CorrSqueezeCryptoEnv | None = None,
    eval_env_cached: CorrSqueezeCryptoEnv | None = None,
) -> tuple[nn.Module, EvenQuantileCritic, dict]:
    """Train one fold-seed via differentiable short-horizon CVaR-SHAC with CorrSqueeze & Late-SWA."""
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

    actor = build_v7_actor(cfg, device=dev)
    critic = EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=cfg.d_critic).to(dev)
    target_critic = copy.deepcopy(critic)

    opt_a = torch.optim.AdamW(actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * frac))
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * cos

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    max_start = max(split.train_start + 1, split.train_end - int(cfg.horizon) - 2)
    B = int(cfg.num_envs)
    H = int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)

    swa_states: list[dict[str, torch.Tensor]] = []
    swa_start = int(math.floor(cfg.total_iters * (1.0 - float(cfg.swa_tail_frac))))
    last_actor_loss = 0.0
    last_critic_loss = 0.0

    for it in range(int(cfg.total_iters)):
        t_starts = rng.integers(split.train_start, max_start, size=B)
        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_prev = torch.zeros_like(w_prev)
        rw_state = RewardState.zeros(B, dev)

        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = None
        if float(cfg.carry_dropout_p) > 0.0:
            drop_np = (rng.random(B) < float(cfg.carry_dropout_p)).astype(np.float32)
            drop_mask = torch.tensor(drop_np, dtype=torch.float32, device=dev)

        actor.train()
        opt_a.zero_grad(set_to_none=True)

        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        discount = 1.0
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
            step_off = torch.full((B,), h_step, dtype=torch.long, device=dev)
            s_odd, s_even = train_env.build_obs(t_obs, w_prev, dw_prev, eq_dd, port_vol, step_off)

            mu, _ = actor(s_odd, s_even, drop_carry_mask=drop_mask)
            if (h_step % reb) == 0:
                if noise_sd > 0.0:
                    eps = torch.randn_like(mu) * noise_sd
                    act_raw = mu + eps
                else:
                    act_raw = mu
                alive_t = train_env.alive[t_obs].to(torch.float32)
                v_eff = compute_squeeze_eff_vol(
                    train_env.vol_ref[t_obs],
                    train_env.v6[t_obs],
                    alive_t,
                    squeeze_v6_mult=env_cfg.squeeze_v6_mult,
                    vol_floor_rel=env_cfg.vol_floor_rel,
                    vol_floor=env_cfg.vol_floor,
                )
                w_exec = project_weights_torch(
                    torch.tanh(act_raw),
                    w_prev,
                    alive_t,
                    v_eff,
                    cov_t,
                    train_env.p_corr[t_obs],
                    eq_dd,
                    env_cfg,
                    apply_deadband=True,
                )
            else:
                alive_t = train_env.alive[t_obs].to(torch.float32)
                w_exec = w_prev * alive_t

            rew, rw_state, _ = reward_step_torch(
                rw_state,
                w_exec,
                w_prev,
                train_env.ret1[t_ret],
                train_env.funding[t_ret],
                train_env.vol_ref[t_obs],
                train_env.btc_beta[t_obs],
                cov_t,
                alive_t,
                reward_cfg,
            )
            rew_reg = rew - float(cfg.action_reg_coef) * (mu * mu).mean(dim=-1)
            traj_rew = traj_rew + discount * rew_reg
            discount *= float(cfg.gamma)

            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())

            dw_prev = w_exec - w_prev
            w_prev = w_exec

        # Terminal state for critic CVaR bootstrap
        t_obs_end = torch.clamp(torch.tensor(t_starts + H, dtype=torch.long, device=dev), max=train_env.T - 1)
        eq_dd_end = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_end = train_env.cov_shrunk[t_obs_end]
        p_var_end = torch.einsum('bi,bij,bj->b', w_prev, cov_end, w_prev)
        p_vol_end = torch.sqrt(p_var_end.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_end, s_even_end = train_env.build_obs(
            t_obs_end, w_prev, dw_prev, eq_dd_end, p_vol_end, torch.full((B,), H, dtype=torch.long, device=dev)
        )

        with torch.no_grad():
            _ = target_critic(s_odd_end, s_even_end)
        term_cvar = target_critic.cvar_value(s_odd_end, s_even_end, lambda_cvar=cfg.lambda_cvar)
        actor_loss = -(traj_rew + discount * term_cvar).mean()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), float(cfg.max_grad_norm))
        opt_a.step()
        sched_a.step()
        last_actor_loss = float(actor_loss.item())

        # Critic quantile GAE/TD update on collected trajectory steps
        with torch.no_grad():
            b_o = torch.stack(buf_odd, dim=0)    # [H, B, N, O]
            b_e = torch.stack(buf_even, dim=0)   # [H, B, N, E]
            b_r = torch.stack(buf_rew, dim=0)    # [H, B]
            q_next = target_critic(s_odd_end.detach(), s_even_end.detach())  # [B, K]
            all_o = torch.cat([b_o, s_odd_end.detach().unsqueeze(0)], dim=0)
            all_e = torch.cat([b_e, s_even_end.detach().unsqueeze(0)], dim=0)
            q_all = target_critic(all_o.view(-1, train_env.N, STATE_ODD_DIM), all_e.view(-1, train_env.N, STATE_EVEN_DIM))
            q_all = q_all.view(H + 1, B, -1)
            q_targ = torch.empty((H, B, q_next.shape[-1]), dtype=torch.float32, device=dev)
            lam_g = float(cfg.gamma) * float(cfg.gae_lambda)
            q_boot = q_all[H]
            for h_rev in range(H - 1, -1, -1):
                r_bc = b_r[h_rev].unsqueeze(-1)
                td_target = r_bc + float(cfg.gamma) * q_boot
                q_targ[h_rev] = td_target
                q_boot = (1.0 - float(cfg.gae_lambda)) * q_all[h_rev] + float(cfg.gae_lambda) * td_target

        flat_o = b_o.view(H * B, train_env.N, STATE_ODD_DIM)
        flat_e = b_e.view(H * B, train_env.N, STATE_EVEN_DIM)
        flat_t = q_targ.view(H * B, -1)

        critic.train()
        n_samp = H * B
        bsz = min(int(cfg.critic_batch_size), n_samp)
        for _ in range(int(cfg.critic_epochs)):
            perm = torch.tensor(rng.permutation(n_samp), dtype=torch.long, device=dev)
            for s0 in range(0, n_samp, bsz):
                idx = perm[s0:s0 + bsz]
                opt_c.zero_grad(set_to_none=True)
                q_p = critic(flat_o[idx], flat_e[idx])
                c_loss = quantile_huber_loss(q_p, flat_t[idx], kappa=float(cfg.huber_kappa))
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg.max_grad_norm))
                opt_c.step()
                last_critic_loss = float(c_loss.item())
        sched_c.step()
        _polyak_update(target_critic, critic, float(cfg.tau))

        if it >= swa_start:
            swa_states.append({k: v.detach().cpu().clone() for k, v in actor.state_dict().items()})

    if cfg.ckpt_selection == 'late_swa' and swa_states:
        avg_sd = average_state_dicts(swa_states)
        actor.load_state_dict({k: v.to(dev) for k, v in avg_sd.items()})

    # Evaluate OOS test fold (strictly causal on eval_bundle = 16 coins)
    w_test, info_test = deterministic_rollout_v7_actor(
        eval_env, actor, split.test_start, split.test_end, log_gates=True
    )
    w_full = np.zeros((eval_bundle.X_odd.shape[0], eval_bundle.X_odd.shape[1]), dtype=np.float32)
    w_full[split.test_start:split.test_end] = w_test

    # Align weight w_full[t-1] with realized return ret1[t] across [test_start, test_end)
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

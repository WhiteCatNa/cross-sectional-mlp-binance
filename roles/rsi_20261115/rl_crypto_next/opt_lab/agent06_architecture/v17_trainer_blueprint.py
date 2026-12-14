"""Turnkey V17 Equivariant CVaR-SHAC Training & Rollout Blueprint (Colab L4/T4 Ready).

Strictly isolated inside `opt_lab/agent06_architecture/`.
Zero modifications to core repo files (`models_v*.py`, `train_v*.py`, `core_env.py`).
Ready for Coordinator integration & Colab L4/T4 GPU dispatch (`allow_tf32=False` enforced!).

Includes:
  - `CVaRSHACConfigV17` & `V17FamilySpec` + 4 orthogonal `V17_COLAB_FAMILIES` (-39%..-67% params vs V16!)
  - `FastV17CryptoEnv` (subclasses `FastV15CryptoEnv` read-only, adding O(1) causal exogenous window & panel views)
  - `deterministic_rollout_v17_actor` (one-shot `precompute_full_temporal_features` + `project_weights_v17_torch`)
  - `train_cvar_shac_v17_fold_seed` (drop-in CVaR-SHAC V17 trainer with S36 bagging, DRO, carry dropout, late SWA)
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass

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
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import eval_val_r6_metrics_batch
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_FULL_IDX,
    CROWD_V15_IDX,
    FastV15CryptoEnv,
    PRICE_V15_FULL_IDX,
    RewardConfigV15,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    _project_c0_v15_zc_torch,
    reward_step_v15_torch,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    EquivariantV17Actor,
    EvenQuantileCritic10V17,
    V17ArchConfig,
    build_v17_actor,
    build_v17_critic,
    enforce_exact_fp32_v17,
    project_weights_v17_torch,
)


@dataclass
class CVaRSHACConfigV17:
    """Complete V17 architecture + CVaR-SHAC training configuration."""

    # V17 Architectural hyperparameters
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 16
    seq_len: int = 16
    temp_scale: float = 0.35
    use_temporal: bool = True
    n_heads: int = 4
    d_qk: int = 6
    attn_scale: float = 0.45
    use_layerscale: bool = True
    use_regime_layerscale: bool = False
    layerscale_beta: float = 3.0
    alpha_attn_init: float = 0.12
    alpha_temp_init: float = 0.18
    alpha_max: float = 0.75
    tau_gate: float = 0.50
    odd_skip_scale: float = 0.25
    price_mode: str = 'full'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_inertial_head: bool = True
    inertial_mode: str = 'weight_space'
    inertia_g_min: float = 0.05
    inertia_g_max: float = 0.55
    deadzone_min: float = 0.025
    deadzone_max: float = 0.30

    # Risk & execution parameters (matching V16 Grand Apex)
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75

    # CVaR-SHAC optimization parameters
    num_envs: int = 16
    horizon: int = 24
    total_iters: int = 32
    critic_epochs: int = 3
    critic_step_stride: int = 1
    gamma: float = 0.985
    gae_lambda: float = 0.92
    tau: float = 0.10
    lambda_cvar: float = 0.32
    huber_kappa: float = 0.5
    eta_dro: float = 0.15
    dro_alpha: float = 0.25
    action_reg_coef: float = 0.0004
    gate_reg_coef: float = 1.0
    carry_dropout_p: float = 0.35
    drop_price_p: float = 0.03
    drop_carry_p: float = 0.15
    drop_crowd_p: float = 0.05
    cost_jitter_lo: float = 0.70
    cost_jitter_hi: float = 2.00
    vol_jitter_lo: float = 0.85
    vol_jitter_hi: float = 1.20
    dd_prior_prob: float = 0.65
    dd_prior_mean: float = 0.025
    use_s36_bagging: bool = True
    s36_u44_sample: int = 20
    u16_bag_frac: float = 0.80
    actor_lr: float = 0.00045
    even_lr_mult: float = 2.5
    subhead_lr_mult: float = 4.0
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.20
    weight_decay: float = 0.0002
    max_grad_norm: float = 5.0
    action_noise_start: float = 0.025
    action_noise_end: float = 0.0

    def to_arch_cfg(self) -> V17ArchConfig:
        return V17ArchConfig(
            odd_dim=V15_STATE_ODD_DIM,
            even_dim=V15_STATE_EVEN_DIM,
            d_model=self.d_model,
            d_critic=self.d_critic,
            d_temp=self.d_temp,
            temp_max_len=self.seq_len,
            temp_scale=self.temp_scale,
            use_temporal=self.use_temporal,
            n_heads=self.n_heads,
            d_qk=self.d_qk,
            attn_scale=self.attn_scale,
            use_layerscale=self.use_layerscale,
            use_regime_layerscale=self.use_regime_layerscale,
            layerscale_beta=self.layerscale_beta,
            alpha_attn_init=self.alpha_attn_init,
            alpha_temp_init=self.alpha_temp_init,
            alpha_max=self.alpha_max,
            tau_gate=self.tau_gate,
            odd_skip_scale=self.odd_skip_scale,
            price_mode=self.price_mode,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            use_inertial_head=self.use_inertial_head,
            inertial_mode=self.inertial_mode,
            inertia_g_min=self.inertia_g_min,
            inertia_g_max=self.inertia_g_max,
            deadzone_min=self.deadzone_min,
            deadzone_max=self.deadzone_max,
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class V17FamilySpec:
    """Turnkey V17 family specification mirroring V16's 4 orthogonal Grand-Apex pillars."""

    name: str
    use_60_transfer: bool
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 16
    seq_len: int = 16
    use_temporal: bool = True
    use_inertial_head: bool = True
    inertia_g_max: float = 0.55
    rebalance_bars: int = 6
    ema_alpha: float = 0.28
    deadband: float = 0.008
    vol_floor_rel: float = 0.82
    vol_power: float = 0.80
    horizon: int = 24
    total_iters: int = 32
    critic_step_stride: int = 1
    lambda_cvar: float = 0.32
    corr_lam: float = 0.35
    squeeze_v6_mult: float = 0.85
    funding_reward_mult: float = 0.85
    carry_dropout_p: float = 0.35
    price_mode: str = 'full'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    w_cost_extra: float = 1.00
    primary_tag: str = 'V17_APEX'

    def build_env_cfg(self) -> CryptoEnvConfig:
        return CryptoEnvConfig(
            rebalance_bars=self.rebalance_bars,
            ema_alpha=self.ema_alpha,
            deadband=self.deadband,
            vol_floor_rel=self.vol_floor_rel,
            vol_power=self.vol_power,
            corr_lam=self.corr_lam,
            squeeze_v6_mult=self.squeeze_v6_mult,
            zero_center=True,
        )

    def build_reward_cfg(self) -> RewardConfigV15:
        return RewardConfigV15(
            funding_reward_mult=self.funding_reward_mult,
            w_cost_extra=self.w_cost_extra,
        )

    def build_shac_cfg(self, base: CVaRSHACConfigV17 | None = None) -> CVaRSHACConfigV17:
        b = copy.deepcopy(base) if base is not None else CVaRSHACConfigV17()
        b.d_model = self.d_model
        b.d_critic = self.d_critic
        b.d_temp = self.d_temp
        b.seq_len = self.seq_len
        b.use_temporal = self.use_temporal
        b.use_inertial_head = self.use_inertial_head
        b.inertia_g_max = self.inertia_g_max
        b.horizon = self.horizon
        b.total_iters = self.total_iters
        b.critic_step_stride = self.critic_step_stride
        b.lambda_cvar = self.lambda_cvar
        b.carry_dropout_p = self.carry_dropout_p
        b.price_mode = self.price_mode
        b.carry_mode = self.carry_mode
        b.hard_mask_price = self.hard_mask_price
        b.hard_mask_carry = self.hard_mask_carry
        b.hard_mask_crowd = self.hard_mask_crowd
        b.use_prem42_mkt_vol = self.use_prem42_mkt_vol
        b.brake_strength = self.brake_strength
        b.ema_cover = self.ema_cover
        b.rel_share_cap = self.rel_share_cap
        b.beta_neut = self.beta_neut
        return b

    def to_dict(self) -> dict:
        return asdict(self)


# 4 Orthogonal Pre-Registered V17 Grand-Apex Colab Candidate Families (39% to 67% fewer params than V16!)
V17_COLAB_FAMILIES: tuple[V17FamilySpec, ...] = (
    V17FamilySpec(
        name='V17_Fam1_TempPairInert_d48_S36_24h',
        use_60_transfer=True, d_model=48, d_critic=48, d_temp=16, seq_len=16,
        inertia_g_max=0.55, rebalance_bars=6, horizon=24, total_iters=32,
        lambda_cvar=0.32, funding_reward_mult=0.85, carry_dropout_p=0.35,
        beta_neut=0.75, w_cost_extra=1.00, primary_tag='V17_1_FULL_D48',
    ),
    V17FamilySpec(
        name='V17_Fam2_u16_BasisOnly_Compact32_24h',
        use_60_transfer=False, d_model=32, d_critic=32, d_temp=12, seq_len=16,
        inertia_g_max=0.50, rebalance_bars=6, horizon=24, total_iters=28,
        lambda_cvar=0.32, funding_reward_mult=0.50, carry_dropout_p=0.0,
        carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True,
        beta_neut=0.90, w_cost_extra=1.20, primary_tag='V17_2_BASIS_D32',
    ),
    V17FamilySpec(
        name='V17_Fam3_u16_PriceBasis_Slow36h',
        use_60_transfer=False, d_model=48, d_critic=48, d_temp=16, seq_len=18,
        inertia_g_max=0.55, rebalance_bars=9, horizon=27, total_iters=30,
        critic_step_stride=2, lambda_cvar=0.32, funding_reward_mult=0.40,
        carry_dropout_p=0.30, carry_mode='basis_only', hard_mask_crowd=True,
        beta_neut=0.85, w_cost_extra=1.05, primary_tag='V17_3_PRICEBASIS_36H',
    ),
    V17FamilySpec(
        name='V17_Fam4_LowTO_Compact32_BetaNeut_S36_24h',
        use_60_transfer=True, d_model=32, d_critic=32, d_temp=12, seq_len=24,
        inertia_g_max=0.45, rebalance_bars=6, horizon=24, total_iters=32,
        lambda_cvar=0.35, funding_reward_mult=0.80, carry_dropout_p=0.40,
        beta_neut=0.88, w_cost_extra=1.25, primary_tag='V17_4_LOWTO_D32',
    ),
)


class FastV17CryptoEnv(FastV15CryptoEnv):
    """Zero-copy causal exogenous sequence extension over `FastV15CryptoEnv`."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Pre-assemble strictly causal exogenous market panels [T, N, 54] & [T, N, 37] (zeros in portfolio slots!)
        af = self.alive.to(torch.float32).unsqueeze(-1)
        z_po = torch.zeros((self.T, self.N, 2), dtype=torch.float32, device=self.device)
        z_pe = torch.zeros((self.T, self.N, 6), dtype=torch.float32, device=self.device)
        self.S_odd_exog = torch.cat([self.X_odd * af, z_po, self.D_odd * af], dim=-1)
        self.S_even_exog = torch.cat([self.X_even * af, z_pe, self.D_even * af], dim=-1)

    def build_exogenous_window_fast(
        self,
        t_obs: torch.Tensor,
        seq_len: int,
        *,
        coin_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather strictly causal `[B, L, N, 54/37]` exogenous market history ending at `t_obs`."""
        L = int(seq_len)
        lags = torch.arange(-(L - 1), 1, dtype=torch.long, device=self.device).unsqueeze(0)  # [1, L]
        t_raw = t_obs.unsqueeze(1) + lags  # [B, L]
        valid = (t_raw >= 0).to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [B, L, 1, 1]
        t_idx = t_raw.clamp(min=0, max=self.T - 1)
        seq_o = self.S_odd_exog[t_idx] * valid
        seq_e = self.S_even_exog[t_idx] * valid
        if coin_keep is not None:
            cm4 = coin_keep.unsqueeze(1).unsqueeze(-1)  # [1, 1, N, 1]
            seq_o = seq_o * cm4
            seq_e = seq_e * cm4
        return seq_o, seq_e


@torch.no_grad()
def deterministic_rollout_v17_actor(
    actor: EquivariantV17Actor,
    eval_env: FastV17CryptoEnv,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfigV17,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Zero-sync V17 deterministic rollout with one-shot `precompute_full_temporal_features` & weight-space inertia."""
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    t0_i, t1_i = int(t_start), int(t_end)
    L_out = t1_i - t0_i
    w_out = torch.zeros((L_out, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_last_reb = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(eval_env.env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(eval_env.env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef)
    gates_acc: list[torch.Tensor] = []
    hold_acc: list[float] = []

    # Strictly causal sparse one-shot temporal precomputation ONLY on rebalance bars (6x less precompute at reb=6!)
    pre_hp = pre_hn = pre_he = None
    reb_step_to_pos: dict[int, int] = {}
    if actor.temporal_enc is not None and cfg.use_temporal and cfg.seq_len >= 2:
        pre_offset = max(0, t0_i - int(cfg.seq_len) + 1)
        reb_k_list = list(range(0, L_out, reb))
        eval_rel_idx = [(t0_i + k) - pre_offset for k in reb_k_list]
        reb_step_to_pos = {k: pos for pos, k in enumerate(reb_k_list)}
        pre_hp, pre_hn, pre_he = actor.precompute_full_temporal_features(
            eval_env.S_odd_exog[pre_offset:t1_i],
            eval_env.S_even_exog[pre_offset:t1_i],
            seq_len=int(cfg.seq_len),
            eval_indices=eval_rel_idx,
        )

    t_idx_all = torch.arange(t0_i, t1_i, dtype=torch.long, device=dev)
    for k in range(L_out):
        t_i = t_idx_all[k : k + 1]
        t_ret = torch.clamp(t_i + 1, max=eval_env.T - 1)
        alive_t = eval_env.alive[t_i].to(torch.float32)

        if (k % reb) == 0:
            eq_dd = torch.clamp(1.0 - equity / peak.clamp(min=1e-4), min=0.0)
            cov_t = eval_env.cov_shrunk[t_i]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_last_reb, eq_dd, port_vol, k)

            if pre_hp is not None and pre_hn is not None and pre_he is not None:
                pos = reb_step_to_pos[k]
                pre_t = (pre_hp[pos : pos + 1], pre_hn[pos : pos + 1], pre_he[pos : pos + 1])
                mu, _ = actor(s_odd, s_even, precomputed_temp=pre_t)
            else:
                mu, _ = actor(s_odd, s_even)

            if record_gates and actor.last_gates is not None:
                gates_acc.append(actor.last_gates[0])

            w_exec = project_weights_v17_torch(
                mu, w_prev, alive_t, eval_env.v_eff[t_i], cov_t, eval_env.p_corr[t_i], eval_env.mkt_beta[t_i],
                eq_dd, eval_env.X_odd[t_i, :, 3], eval_env.X_odd[t_i, :, 4], eval_env.X_even[t_i, :, 8],
                eval_env.v_ratio[t_i], eval_env.env_cfg, actor=actor,
                brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut, m_mkt_t=eval_env.m_mkt[t_i],
                ema_alpha_override=1.0 if k == 0 else None, apply_deadband=(k > 0),
            )
            if record_gates and k > 0 and actor.inertial_head is not None:
                hold_acc.append(float(actor.inertial_head.last_hold_frac))
            dw_last_reb = w_exec - w_prev
        else:
            if float(cfg.brake_strength) > 0.0:
                sgn_p = torch.sign(w_prev)
                opp42 = torch.relu(-sgn_p * eval_env.X_odd[t_i, :, 4])
                opp18 = torch.relu(-sgn_p * eval_env.X_odd[t_i, :, 3])
                oi_p = torch.clamp(eval_env.X_even[t_i, :, 8], 0.0, 1.0)
                v6_s = torch.clamp(eval_env.v_ratio[t_i] - 1.15, 0.0, 1.0)
                gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                trig = torch.maximum(
                    torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                    torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(eval_env.v_ratio[t_i] - 1.25, 0.0, 1.0),
                )
                w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                w_exec = _project_c0_v15_zc_torch(
                    w_cand, alive_t, max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=0.05, max_gross=float(eval_env.env_cfg.max_gross), rel_share_cap=0.0,
                    zero_center=bool(eval_env.env_cfg.zero_center),
                )
            else:
                w_exec = w_prev * alive_t

        dw_abs = torch.abs(w_exec - w_prev) * alive_t
        net_ret = (
            torch.sum(w_exec * eval_env.ret1[t_ret], dim=-1)
            - torch.sum(w_exec * eval_env.funding[t_ret], dim=-1)
            - fee_r * torch.sum(dw_abs, dim=-1)
            - imp_c * torch.sum(eval_env.vol_ref[t_i] * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
        )
        equity = torch.clamp(equity * (1.0 + net_ret), min=0.05)
        peak = torch.maximum(peak, equity)
        w_out[k] = w_exec[0]
        w_prev = w_exec

    info: dict = {}
    if record_gates and gates_acc:
        g_mat = torch.stack(gates_acc, dim=0).cpu().numpy()
        info['gate_mean'] = [round(float(x), 4) for x in g_mat.mean(axis=0)]
        info['gate_std'] = [round(float(x), 4) for x in g_mat.std(axis=0)]
    if hold_acc:
        info['mean_hold_frac'] = round(float(np.mean(hold_acc)), 4)
    return w_out.cpu().numpy(), info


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
    train_env_cached: FastV17CryptoEnv | None = None,
    eval_env_cached: FastV17CryptoEnv | None = None,
) -> tuple[EquivariantV17Actor, EvenQuantileCritic10V17, dict]:
    """Turnkey V17 GPU CVaR_20%-SHAC fold-seed trainer (exact allow_tf32=False FP32)."""
    enforce_exact_fp32_v17()
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    u16_idx_in_train = [i for i, s in enumerate(train_bundle.symbols) if s in set(eval_bundle.symbols)]
    train_env = train_env_cached if train_env_cached is not None else FastV17CryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        train_clip_ret=0.18 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        train_clip_fund=0.0050 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        unclipped_coin_idx=u16_idx_in_train,
    )
    eval_env = eval_env_cached if eval_env_cached is not None else FastV17CryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=cfg.use_prem42_mkt_vol
    )

    arch_cfg = cfg.to_arch_cfg()
    actor = build_v17_actor(arch_cfg, device=dev)
    critic = build_v17_critic(arch_cfg, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_params, even_params, sub_params = actor.param_groups_v17()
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

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + int(cfg.seq_len), int(cfg.seq_len))
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    coin_keep: torch.Tensor | None = None
    if bool(cfg.use_s36_bagging) and train_env.N >= 24:
        u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
        rng_np = np.random.default_rng(int(seed) + 313)
        k_extra = min(int(cfg.s36_u44_sample), len(clean_u44))
        chosen_u44 = rng_np.choice(clean_u44, size=k_extra, replace=False).tolist() if k_extra > 0 else []
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[u16_idx + chosen_u44] = 1.0
        coin_keep = cmask.unsqueeze(0)
    elif train_env.N < 24 and 0.5 < float(cfg.u16_bag_frac) < 1.0:
        rng_np = np.random.default_rng(int(seed) + 313)
        k_keep = max(10, int(round(train_env.N * float(cfg.u16_bag_frac))))
        chosen = rng_np.choice(train_env.N, size=k_keep, replace=False).tolist()
        if train_bundle.btc_idx not in chosen:
            chosen[0] = int(train_bundle.btc_idx)
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[chosen] = 1.0
        coin_keep = cmask.unsqueeze(0)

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

    n_it = int(cfg.total_iters)
    swa_start = int(math.floor(n_it * 0.65))
    swa_acc: dict[str, torch.Tensor] | None = None
    swa_cnt = 0

    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))
    c_stride = max(int(cfg.critic_step_stride), 1)
    a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))
    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)

    for it in range(n_it):
        t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)
        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B, device=dev, generator=gen_gpu))
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B, 1), device=dev, generator=gen_gpu))
        vol_mult_coin = torch.exp(-0.10 + 0.20 * torch.rand((B, train_env.N), device=dev, generator=gen_gpu))

        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_last_reb = torch.zeros_like(w_prev)
        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0, 0.08,
        ) * (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)
        rw_state = RewardStateV13(
            equity=1.0 - dd_init, peak=torch.ones(B, dtype=torch.float32, device=dev), ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev),
            c_scale2_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev), hist_ptr=0,
        )

        frac = float(it) / max(float(n_it - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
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

        actor.train()
        opt_a.zero_grad(set_to_none=True)
        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        gate_reg_acc = torch.tensor(0.0, device=dev)
        n_reb_steps = 0
        discount = 1.0
        buf_odd, buf_even, buf_rew = [], [], []

        for h_step in range(H):
            t_obs = t_starts + h_step
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = train_env.cov_shrunk[t_obs]
            cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step)
            alive_t = train_env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                if cfg.use_temporal and cfg.seq_len >= 2:
                    seq_o, seq_e = train_env.build_exogenous_window_fast(t_obs, cfg.seq_len, coin_keep=coin_keep)
                    if odd_ch_mask is not None:
                        seq_o = seq_o * odd_ch_mask.unsqueeze(1)
                    mu, _ = actor(s_odd_in, s_even, seq_odd=seq_o, seq_even=seq_e, drop_carry_mask=drop_mask)
                else:
                    mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)

                if float(cfg.gate_reg_coef) > 0.0 and actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                    gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                    n_reb_steps += 1
                act_raw = (mu + torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu) * noise_sd) if noise_sd > 0.0 else mu
                w_exec = project_weights_v17_torch(
                    act_raw, w_prev, alive_t, train_env.v_eff[t_obs] * vol_mult_coin, cov_t_jit, train_env.p_corr[t_obs],
                    train_env.mkt_beta[t_obs], eq_dd, train_env.X_odd[t_obs, :, 3], train_env.X_odd[t_obs, :, 4],
                    train_env.X_even[t_obs, :, 8], train_env.v_ratio[t_obs], env_cfg, actor=actor,
                    brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut, m_mkt_t=train_env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if h_step == 0 else None, apply_deadband=(h_step > 0),
                )
                dw_last_reb = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
            else:
                if float(cfg.brake_strength) > 0.0:
                    sgn_p = torch.sign(w_prev.detach())
                    opp42 = torch.relu(-sgn_p * train_env.X_odd[t_obs, :, 4])
                    opp18 = torch.relu(-sgn_p * train_env.X_odd[t_obs, :, 3])
                    oi_p = torch.clamp(train_env.X_even[t_obs, :, 8], 0.0, 1.0)
                    v6_s = torch.clamp(train_env.v_ratio[t_obs] - 1.15, 0.0, 1.0)
                    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                    trig = torch.maximum(
                        torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                        torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(train_env.v_ratio[t_obs] - 1.25, 0.0, 1.0),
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
                rw_state, w_exec, w_prev_rew, train_env.ret1[t_ret], train_env.funding[t_ret],
                train_env.vol_ref[t_obs], train_env.v6[t_obs], train_env.mkt_beta[t_obs],
                cov_t, alive_t, reward_cfg, cost_mult_b=cost_mult_b, m_mkt_t=train_env.m_mkt[t_obs],
            )
            traj_rew = traj_rew + discount * rew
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
        if coin_keep is not None:
            cm3 = coin_keep.unsqueeze(-1)
            s_odd_t, s_even_t = s_odd_t * cm3, s_even_t * cm3

        term_cvar = target_critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=cfg.lambda_cvar)
        ep_val = traj_rew + discount * term_cvar
        if float(cfg.eta_dro) > 0.0 and k_dro < B:
            obj = (1.0 - float(cfg.eta_dro)) * ep_val.mean() + float(cfg.eta_dro) * torch.topk(ep_val, k=k_dro, largest=False).values.mean()
        else:
            obj = ep_val.mean()
        act_reg = float(cfg.action_reg_coef) * (w_prev * w_prev).sum(dim=-1).mean()
        gate_reg = (float(cfg.gate_reg_coef) * gate_reg_acc / float(max(n_reb_steps, 1))) if n_reb_steps > 0 else 0.0
        actor_loss = -obj + act_reg + gate_reg
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(odd_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(even_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(sub_params, float(cfg.max_grad_norm))
        opt_a.step()
        last_actor_loss_t = actor_loss.detach()

        with torch.no_grad():
            q_next_seq = [target_critic(buf_odd[h_s], buf_even[h_s]) for h_s in range(1, H)]
            q_next_seq.append(target_critic(s_odd_t.detach(), s_even_t.detach()))
            q_targets: list[torch.Tensor] = [torch.zeros((B, 10), device=dev) for _ in range(H)]
            running_q = q_next_seq[H - 1]
            for h_s in range(H - 1, -1, -1):
                r_h = buf_rew[h_s].unsqueeze(-1)
                running_q = r_h + float(cfg.gamma) * ((1.0 - float(cfg.gae_lambda)) * q_next_seq[h_s] + float(cfg.gae_lambda) * running_q)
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

        if it >= swa_start:
            with torch.no_grad():
                sd_now = actor.state_dict()
                if swa_acc is None:
                    swa_acc = {k: v.detach().float().clone() for k, v in sd_now.items()}
                else:
                    for k, v in sd_now.items():
                        swa_acc[k].add_(v.detach().float())
                swa_cnt += 1

    if swa_acc is not None and swa_cnt > 0:
        inv_n = 1.0 / float(swa_cnt)
        actor.load_state_dict({k: (v * inv_n).to(dtype=actor.state_dict()[k].dtype) for k, v in swa_acc.items()})

    val_t0, val_t1 = int(split.val_start), int(split.val_end) - 1
    w_val_oos, val_summary = None, None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_v17_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
        vm_f = eval_val_r6_metrics_batch(
            w_val_oos[None, :, :], eval_bundle, split.val_start, split.val_end,
            fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {k: round(float(vm_f[k][0]), 4) for k in ('sr1', 'sr2', 'r6_sr', 'calmar2', 'J')}

    w_test_oos, roll_info = deterministic_rollout_v17_actor(
        actor, eval_env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    flog = {
        'refit': split.refit, 'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'gate_mean': roll_info.get('gate_mean'), 'gate_std': roll_info.get('gate_std'),
        'mean_hold_frac': roll_info.get('mean_hold_frac'),
        'val_metrics': val_summary, 'w_val_oos': w_val_oos, 'w_test_oos': w_test_oos,
    }
    return actor, critic, flog

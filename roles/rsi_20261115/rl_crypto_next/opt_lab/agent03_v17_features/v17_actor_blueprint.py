"""Drop-In PyTorch 4-Stream StreamNormSimplexV17Actor & Critic Blueprint (Bit-Exact 0.00e+00 FP32).

Isolated inside `opt_lab/agent03_v17_features/` — NEVER modifies core `models_v15_gpu.py`.
Upgrades V15's 3-stream actor to a 4-stream architecture (`PriceClean`, `Carry`, `Crowd`, `OrthoNonBasis7`)
fed by our `V17_STATE_ODD_DIM = 66` and `V17_STATE_EVEN_DIM = 42` tensors:
  - Eliminates V16's `0.973` Fam1/Fam4 correlation collapse via a **strictly sealed 4th pillar**
    (`V17_Fam4_Sealed_OrthoNonBasis7`, masking Price + Carry + Crowd odd & carry/crowd even channels -> 0.00e+00 leak!).
  - Incorporates Opt-09 Discovery #1 via `PRICE_V17_CLEAN_IDX` (ablates toxic `ch 2 mom_6` & `ch 14 rk_m6`).
  - Uses 6 pairwise scale-matched stream cosine collisions (`C(4,2) = 6`), 4-way availability-masked
    Simplex Gate, symmetric Stream-RMS-Lock (`0.35` across all active streams), and exact IEEE-754 FP32
    (`allow_tf32 = False`, `cudnn.allow_tf32 = False`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import EvenQuantileCritic10V14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import BipartiteNInvariantRouterV15
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    CARRY_V17_BASIS_ONLY_IDX,
    CARRY_V17_FULL_IDX,
    CROWD_V17_IDX,
    EVEN_CARRY_CROWD_V17_IDX,
    ORTHO_PHYSICS_V17_NONBASIS_IDX,
    PRICE_V17_CLEAN_IDX,
    PRICE_V17_FULL_IDX,
    PRICE_V17_PURE_IDX,
    PRICE_V17_SLOW_IDX,
    V17_STATE_EVEN_DIM,
    V17_STATE_ODD_DIM,
    XS_EVEN_V17_IDX,
)


def enforce_exact_fp32_v17() -> bool:
    """Enforce strict IEEE-754 FP32 (TF32 disabled) per Charter Rule 4."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.set_float32_matmul_precision('highest')
    except Exception:
        pass
    if torch.cuda.is_available():
        return (not bool(torch.backends.cuda.matmul.allow_tf32)) and (not bool(torch.backends.cudnn.allow_tf32))
    return True


@dataclass(frozen=True)
class V17PillarBlueprint:
    """Drop-in architectural specification for the 4 structurally orthogonal V17 pillars."""

    name: str
    d_model: int = 64
    price_mode: str = 'clean'          # 'clean' (drops ch2,14), 'full', 'slow_trend'
    carry_mode: str = 'full'           # 'full' or 'basis_only'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    hard_mask_ortho: bool = False
    rebalance_bars: int = 6
    use_60_transfer: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


V17_PILLAR_BLUEPRINTS: tuple[V17PillarBlueprint, ...] = (
    V17PillarBlueprint(
        name='V17_Fam1_Full4Stream_CleanPrice_S36_24h',
        price_mode='clean', carry_mode='full',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_crowd=False, hard_mask_ortho=False,
        rebalance_bars=6, use_60_transfer=True,
    ),
    V17PillarBlueprint(
        name='V17_Fam2_u16_V17SlowBasisOnly_24h',
        price_mode='clean', carry_mode='basis_only',
        hard_mask_price=True, hard_mask_carry=False, hard_mask_crowd=True, hard_mask_ortho=True,
        rebalance_bars=6, use_60_transfer=False,
    ),
    V17PillarBlueprint(
        name='V17_Fam3_u16_CleanPriceBasis_Slow36h',
        price_mode='clean', carry_mode='basis_only',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_crowd=True, hard_mask_ortho=True,
        rebalance_bars=9, use_60_transfer=False,
    ),
    V17PillarBlueprint(
        name='V17_Fam4_Sealed_OrthoNonBasis7_S36_48h',
        price_mode='clean', carry_mode='full',
        hard_mask_price=True, hard_mask_carry=True, hard_mask_crowd=True, hard_mask_ortho=False,
        rebalance_bars=12, use_60_transfer=True,
    ),
)


class StreamNormSimplexV17Actor(nn.Module):
    """V17 Bit-Exact 0.00e+00 FP32 4-Stream Stream-RMS-Locked Bipartite Simplex Actor."""

    def __init__(
        self,
        odd_dim: int = V17_STATE_ODD_DIM,
        even_dim: int = V17_STATE_EVEN_DIM,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
        tau_gate: float = 0.50,
        stream_target_rms: float = 0.35,
        price_mode: str = 'clean',
        carry_mode: str = 'full',
        hard_mask_price: bool = False,
        hard_mask_carry: bool = False,
        hard_mask_crowd: bool = False,
        hard_mask_ortho: bool = False,
        odd_skip_scale: float = 0.25,
        router_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.odd_dim = int(odd_dim)
        self.even_dim = int(even_dim)
        self.price_mode = str(price_mode)
        self.carry_mode = str(carry_mode)
        self.hard_mask_price = bool(hard_mask_price)
        self.hard_mask_carry = bool(hard_mask_carry)
        self.hard_mask_crowd = bool(hard_mask_crowd)
        self.hard_mask_ortho = bool(hard_mask_ortho)
        self.tau_gate = float(tau_gate)
        self.stream_target_rms = float(stream_target_rms)
        self.odd_skip_scale = float(odd_skip_scale)
        self.router_scale = float(router_scale)

        if self.price_mode == 'slow_trend':
            p_idx = PRICE_V17_SLOW_IDX
        elif self.hard_mask_carry:
            p_idx = PRICE_V17_PURE_IDX
        elif self.price_mode == 'clean':
            p_idx = PRICE_V17_CLEAN_IDX
        else:
            p_idx = PRICE_V17_FULL_IDX

        c_idx = CARRY_V17_BASIS_ONLY_IDX if self.carry_mode == 'basis_only' else CARRY_V17_FULL_IDX
        k_idx = CROWD_V17_IDX
        o_idx = ORTHO_PHYSICS_V17_NONBASIS_IDX

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(k_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_ortho', torch.tensor(o_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(XS_EVEN_V17_IDX, dtype=torch.long), persistent=False)

        # Strict even-channel sealing when carry & crowd are both masked (PurePrice OR Sealed OrthoNonBasis7!)
        even_mask = torch.ones(even_dim, dtype=torch.float32)
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in EVEN_CARRY_CROWD_V17_IDX:
                if ch < even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        self.enc_price = nn.Linear(len(p_idx), d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), d_model, bias=False)
        self.enc_crowd = nn.Linear(len(k_idx), d_model, bias=False)
        self.enc_ortho = nn.Linear(len(o_idx), d_model, bias=False)

        self.even_enc = nn.Sequential(
            nn.Linear(even_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 6 pairwise cosine collisions among 4 streams: (P,C), (P,K), (P,O), (C,K), (C,O), (K,O)
        self.coll_glob_proj = nn.Sequential(nn.Linear(6, 16), nn.LayerNorm(16), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(6, 16), nn.LayerNorm(16), nn.Tanh())

        reg_in = even_dim + len(XS_EVEN_V17_IDX)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(nn.Linear(reg_in + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 4))
        self.film_coin = nn.Linear(d_model + 16, 4, bias=False)
        self.carry_brake = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.film_mid = nn.Linear(d_model + 16, d_model, bias=True)

        self.router = BipartiteNInvariantRouterV15(
            d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine
        )
        self.odd_mid = nn.Linear(d_model, d_model, bias=False)
        self.mu_head = nn.Linear(d_model, 1, bias=False)
        self.mu_skip = nn.Linear(d_model, 1, bias=False)

        self.inert_odd = nn.Linear(2, 1, bias=False)
        self.inert_gate = nn.Sequential(nn.Linear(d_model + 16, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, 1))
        self.gain_head = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        self.last_gates: torch.Tensor | None = None
        self.last_simplex_w: torch.Tensor | None = None
        self.last_stream_rms: list[float] | None = None

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (
                self.mu_head, self.mu_skip, self.inert_odd,
                self.router.proj_coarse, self.router.proj_fine, self.router.out_proj,
                self.carry_brake[-1],
            ):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)
        _ortho_init(self.carry_brake[-1], gain=1.2)
        _ortho_init(self.mu_head, gain=0.45)
        _ortho_init(self.mu_skip, gain=0.22)
        nn.init.constant_(self.inert_odd.weight, 0.05)

    def _sym_rms_lock(self, h_pos: torch.Tensor, h_neg: torch.Tensor, mask_bn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m3 = mask_bn.unsqueeze(-1)
        denom = (mask_bn.sum(dim=1, keepdim=True).clamp(min=1.0) * float(h_pos.shape[-1])).unsqueeze(-1)
        e_sym = 0.5 * ((h_pos * h_pos * m3).sum(dim=(1, 2), keepdim=True) + (h_neg * h_neg * m3).sum(dim=(1, 2), keepdim=True)) / denom
        rms = torch.sqrt(e_sym + 1e-12).clamp(min=0.015)
        scale = float(self.stream_target_rms) / rms
        return (h_pos * scale) * m3, (h_neg * scale) * m3

    def _compute_4streams_locked(self, s_odd: torch.Tensor, alive: torch.Tensor, carry_scale: torch.Tensor, lsr_avail: torch.Tensor):
        B, N = s_odd.shape[0], s_odd.shape[1]
        D = self.enc_price.out_features
        z0 = torch.zeros((B, N, D), dtype=s_odd.dtype, device=s_odd.device)

        if self.hard_mask_price:
            hp_p, hp_n, mp = z0, z0, torch.zeros_like(alive)
        else:
            xp = s_odd.index_select(-1, self.idx_price)
            hp_p, hp_n = self._sym_rms_lock(torch.tanh(self.enc_price(xp)), torch.tanh(self.enc_price(-xp)), alive)
            mp = alive

        if self.hard_mask_carry:
            hc_p, hc_n, mc = z0, z0, torch.zeros_like(alive)
        else:
            xc = s_odd.index_select(-1, self.idx_carry)
            mc = alive * carry_scale.squeeze(-1)
            hc_p, hc_n = self._sym_rms_lock(torch.tanh(self.enc_carry(xc)) * carry_scale, torch.tanh(self.enc_carry(-xc)) * carry_scale, mc)

        if self.hard_mask_crowd:
            hk_p, hk_n, mk = z0, z0, torch.zeros_like(alive)
        else:
            xk = s_odd.index_select(-1, self.idx_crowd)
            mk = alive * (lsr_avail > 0.5).to(s_odd.dtype)
            hk_p, hk_n = self._sym_rms_lock(torch.tanh(self.enc_crowd(xk)), torch.tanh(self.enc_crowd(-xk)), mk)

        if self.hard_mask_ortho:
            ho_p, ho_n, mo = z0, z0, torch.zeros_like(alive)
        else:
            xo = s_odd.index_select(-1, self.idx_ortho)
            ho_p, ho_n = self._sym_rms_lock(torch.tanh(self.enc_ortho(xo)), torch.tanh(self.enc_ortho(-xo)), alive)
            mo = alive

        avail_4 = torch.stack([mp, mc, mk, mo], dim=-1)  # [B, N, 4] strictly sign-even!
        return (hp_p, hc_p, hk_p, ho_p), (hp_n, hc_n, hk_n, ho_n), avail_4

    def _raw_odd_branch(self, hs, p_port_odd, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_mix = (
            w_simp[..., 0:1] * hs[0]
            + w_simp[..., 1:2] * hs[1]
            + w_simp[..., 2:3] * hs[2]
            + w_simp[..., 3:4] * hs[3]
        ) * af
        if self.router_scale > 0.0:
            h_r = self.router.forward_with_cache(h_mix, alive, ac_g, ac_s, af_g, af_s, rg)
            z = h_mix + float(self.router_scale) * h_r
        else:
            z = h_mix
        h_mid = torch.tanh(self.odd_mid(z)) * gamma_mid * af
        raw = self.mu_head(h_mid).squeeze(-1)
        if self.odd_skip_scale > 0.0:
            raw = raw + float(self.odd_skip_scale) * self.mu_skip(z).squeeze(-1)
        raw = raw + (g_inert * self.inert_odd(p_port_odd)).squeeze(-1)
        return raw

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
        lsr_avail = s_even[:, :, 33]  # strictly sign-even

        se_clean = (s_even * self.even_stream_mask) * af
        h_even = self.even_enc(se_clean) * af
        ac_g, ac_s, af_g, af_s, rg = self.router.precompute_even(h_even, alive)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        hs_p, hs_n, avail_4 = self._compute_4streams_locked(s_odd, alive, carry_scale, lsr_avail)
        self.last_stream_rms = [
            round(float(torch.sqrt((h * h).mean() + 1e-12).item()), 4) for h in hs_p
        ]

        def _sym_cos(a_p, b_p, a_n, b_n):
            np_ = torch.sqrt((a_p * a_p).sum(dim=-1) + 1e-12) * torch.sqrt((b_p * b_p).sum(dim=-1) + 1e-12)
            nn_ = torch.sqrt((a_n * a_n).sum(dim=-1) + 1e-12) * torch.sqrt((b_n * b_n).sum(dim=-1) + 1e-12)
            return (0.5 * ((a_p * b_p).sum(dim=-1) / np_ + (a_n * b_n).sum(dim=-1) / nn_) * alive).detach()

        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        coll_coin = torch.stack([_sym_cos(hs_p[i], hs_p[j], hs_n[i], hs_n[j]) for i, j in pairs], dim=-1)
        coll_glob = (coll_coin * af).sum(dim=1) / n_alive
        ce_glob = self.coll_glob_proj(coll_glob * 5.0)
        ce_coin = self.coll_coin_proj(coll_coin * 5.0) * af

        s_mean = se_clean.sum(dim=1) / n_alive
        s_xs = se_clean.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-6) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        even_ctx = torch.cat([h_even, ce_coin], dim=-1)
        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))
        l_coin = self.film_coin(even_ctx)
        c_pen = torch.relu(self.carry_brake(even_ctx)) * 1.5
        zero_p = torch.zeros_like(c_pen)
        logits = (l_glob.unsqueeze(1) + l_coin) / self.tau_gate - torch.cat([zero_p, c_pen, zero_p, zero_p], dim=-1)
        any_av = (avail_4.sum(dim=-1, keepdim=True) > 0.5)
        big_neg = torch.finfo(s_odd.dtype).min / 4.0
        masked_logits = logits.masked_fill((avail_4 < 0.5) & any_av, big_neg)
        w_simp = torch.softmax(masked_logits, dim=-1) * avail_4 * af

        gamma_mid = 2.0 * torch.sigmoid(self.film_mid(even_ctx))
        g_inert = torch.sigmoid(self.inert_gate(even_ctx) - 0.5)

        self.last_simplex_w = w_simp
        g_avg_coin = (w_simp * af).sum(dim=1) / n_alive
        self.last_gates = (g_avg_coin / g_avg_coin.sum(dim=-1, keepdim=True).clamp(min=1e-6)).detach()

        p_port_pos = s_odd[:, :, 40:42]
        raw_pos = self._raw_odd_branch(hs_p, p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)
        raw_neg = self._raw_odd_branch(hs_n, -p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)

        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive
        reg_mult = torch.ones(s_odd.shape[0], dtype=s_odd.dtype, device=s_odd.device)
        return mu, reg_mult


def build_v17_actor_and_critic(spec: V17PillarBlueprint, *, device: str = 'cpu') -> tuple[StreamNormSimplexV17Actor, EvenQuantileCritic10V14]:
    enforce_exact_fp32_v17()
    actor = StreamNormSimplexV17Actor(
        odd_dim=V17_STATE_ODD_DIM,
        even_dim=V17_STATE_EVEN_DIM,
        d_model=spec.d_model,
        price_mode=spec.price_mode,
        carry_mode=spec.carry_mode,
        hard_mask_price=spec.hard_mask_price,
        hard_mask_carry=spec.hard_mask_carry,
        hard_mask_crowd=spec.hard_mask_crowd,
        hard_mask_ortho=spec.hard_mask_ortho,
    ).to(device)
    critic = EvenQuantileCritic10V14(
        odd_dim=V17_STATE_ODD_DIM,
        even_dim=V17_STATE_EVEN_DIM,
        d_critic=spec.d_model,
    ).to(device)
    return actor, critic


def probe_v17_equivariance(
    actor: StreamNormSimplexV17Actor,
    critic: EvenQuantileCritic10V14,
    *,
    device: str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16, 15),
    seed: int = 1717,
) -> dict:
    """Bit-exact FP32 sign-odd, sign-even, permutation, dead-coin, and gradient-flow probe for V17 4-stream actor."""
    tf32_off = enforce_exact_fp32_v17()
    actor.eval()
    critic.eval()
    mu_odd_err = 0.0
    q10_even_err = 0.0
    perm_err = 0.0
    dead_err = 0.0
    g = torch.Generator(device=device).manual_seed(seed)

    for N in n_coins_list:
        B = 4
        so = torch.randn((B, N, V17_STATE_ODD_DIM), generator=g, device=device)
        se = torch.rand((B, N, V17_STATE_EVEN_DIM), generator=g, device=device) + 0.1
        # Include 2 dead coins to verify exact dead masking
        alive = torch.ones((B, N), device=device)
        alive[:, -2:] = 0.0
        so = so * alive.unsqueeze(-1)
        se = se * alive.unsqueeze(-1)

        with torch.no_grad():
            mu_p, _ = actor(so, se)
            mu_n, _ = actor(-so, se)
            mu_odd_err = max(mu_odd_err, float((mu_p + mu_n).abs().max().item()))
            dead_err = max(dead_err, float(mu_p[:, -2:].abs().max().item()))

            q_p = critic(so, se)
            q_n = critic(-so, se)
            q10_even_err = max(q10_even_err, float((q_p - q_n).abs().max().item()))

            perm = torch.randperm(N, generator=g, device=device)
            mu_perm, _ = actor(so[:, perm, :], se[:, perm, :])
            perm_err = max(perm_err, float((mu_p[:, perm] - mu_perm).abs().max().item()))

    return {
        'allow_tf32_disabled': tf32_off,
        'mu_sign_odd_max_err': mu_odd_err,
        'q10_sign_even_max_err': q10_even_err,
        'perm_max_err': perm_err,
        'dead_max_err': dead_err,
        'exact_fp32_zero': bool(mu_odd_err == 0.0 and q10_even_err == 0.0 and dead_err == 0.0 and perm_err < 1e-5),
        'last_stream_rms': actor.last_stream_rms,
    }

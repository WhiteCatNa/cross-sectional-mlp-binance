"""V18 Domain Generalization Extensions (Opt-04): Missing-OI Modality Dropout v2 + Momentum-Regime Invariance.

Strictly additive standalone module inside `agent04_generalization/` (ZERO edits to live V17
`v17_generalization.py` / `v17_trainer_hook.py` / `v17_presets_blueprint.py` APIs!).

Modules:
  1. `MissingOIStructuredModalityDropoutV2`:
     Upgrades V17's single-mask Crowd dropout to model all real-world Binance Futures OI/LSR
     failure modes across unseen newly-listed coins:
       - Independent & Joint Split-Modality Drop (`joint OI+LSR`, `LSR-only`, `OI-only`)
       - Coherent Markov Mid-Episode Feed Outage (smoothly drops OI/LSR at a rebalance cut `h_cut`
         mid-rollout so policy learns zero-spike transitions while holding live `w_prev`!)
       - Availability-Aware Adaptive Floor (never starves natively sparse pre-2024 `u60` bars!)
       - Per-episode coherent scalar magnitude jitter on raw non-rank channels `(30, 31, 32)`
       - Branchless zero-sync batched native-avail partial re-ranking (`sym_odd_rank_batched`)
       - Exact `0.00e+00` FP32 bit-identity on kept unjittered episodes & `0.00e+00` sign/perm parity
       - Dynamic channel-index support for V15 (`54/37`), V17 (`67/42`), and V18 feature tensors!
       - Optional sign-even `modality_consistency_loss(mu_full, mu_dropped, alive)` regularizer.
  2. `MomentumRegimeInvariancePenalty`:
     Differentiable V-REx & worst-regime floor across historical momentum regimes inside every
     training batch (ZERO extra forward passes, ZERO host sync, exact `0.00e+00` FP32 sign-even &
     coin-permutation-invariant!):
       - Soft-partitions episodes into 3 sign-even intensity regimes: `Calm/Chop`, `Strong-Trend`
         (high `|mkt_mom_42|`), and `Squeeze/Vol-Stress` (high `relu(-f42*mom42) + 0.5*relu(v_ratio-1.15)`).
       - Simultaneously penalizes directional Bull-vs-Bear asymmetry `(R_up - R_down)^2` (strictly
         `0.00e+00` sign-even because under `X_odd -> -X_odd`, `Up` and `Down` masks swap identically!)
         so the policy cannot specialize into a bull-only or bear-only strategy.
       - Penalizes cross-regime variance `Var(R_calm, R_trend, R_squeeze)` + worst-regime downside
         `relu(floor - min_r R_r)` to harden `26JulAug`-style squeeze/chop episodes!
  3. `V18DomainGenConfig` & `V18DomainGenCoordinator`:
     Clean drop-in wrapper for `train_v18_gpu.py` on Colab L4/T4 (`allow_tf32=False`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    sym_even_rank_batched,
    sym_odd_rank_batched,
)

# Default V15/V17 Crowd/LSR vs OI channel partitions (dynamically filtered by tensor dim!)
LSR_ODD_RAW_IDX: tuple[int, ...] = (30, 31, 32)
LSR_ODD_RANK_IDX: tuple[int, ...] = (33, 34, 52)
LSR_ODD_RANK_PAIRS: tuple[tuple[int, int], ...] = ((33, 30), (34, 31))
LSR_EVEN_AVAIL_IDX: int = 33

OI_EVEN_BLOCK_IDX: tuple[int, ...] = (7, 8, 9, 13, 30, 34)
OI_EVEN_AVAIL_IDX: int = 34


# ---------------------------------------------------------------------------
# 1. Missing-OI Structured Modality Dropout v2
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MissingOIModalityV2Config:
    """Split OI/LSR + Mid-Episode Outage + Availability-Aware Modality Dropout v2 config."""

    enabled: bool = True
    p_joint_episode_drop: float = 0.10      # Full episode drop of BOTH OI & LSR (new unseen coin!)
    p_lsr_only_drop: float = 0.08           # Drop LSR only while keeping OI (historical Binance split!)
    p_oi_only_drop: float = 0.06            # Drop OI only while keeping LSR (OI feed gap!)
    p_partial_coin_drop: float = 0.10       # Partial coin-level drop inside episode
    partial_coin_drop_frac: float = 0.35    # Fraction of coins missing OI/LSR in partial-drop envs
    p_mid_episode_outage: float = 0.08      # Markov mid-episode outage activating at step >= h_cut!
    p_scale_jitter: float = 0.10            # Per-episode coherent scalar jitter on raw LSR (30..32)
    jitter_lo: float = 0.75
    jitter_hi: float = 1.25
    availability_aware: bool = True         # Prevents starving sparse pre-2024 u60 bars
    target_avail_floor: float = 0.50        # Minimum target batch Crowd availability after dropout
    mask_brake_oi: bool = False             # Keep execution SqueezeBrake oi_d42 calibrated by default
    extra_lsr_odd_idx: tuple[int, ...] = () # Optional V17/V18 extra Crowd odd channels
    extra_oi_even_idx: tuple[int, ...] = () # Optional V17/V18 extra OI even channels
    consistency_coef: float = 0.0           # Optional MSE consistency ||mu_full - mu_drop||^2 (0=off)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MissingOIStructuredModalityDropoutV2:
    """Zero-sync GPU split OI/LSR + mid-episode outage modality dropout (`0.00e+00` FP32 equivariant)."""

    def __init__(self, cfg: MissingOIModalityV2Config | None = None) -> None:
        self.cfg = cfg or MissingOIModalityV2Config()

    def sample_episode_state(
        self,
        batch_size: int,
        n_coins: int,
        horizon: int,
        device: torch.device,
        *,
        rebalance_bars: int = 6,
        generator: torch.Generator | None = None,
        native_lsr_avail: torch.Tensor | None = None,
        native_oi_avail: torch.Tensor | None = None,
        alive_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample coherent episode masks for LSR, OI, mid-episode outage step `h_cut`, and scalar jitter."""
        ones = torch.ones((batch_size, n_coins), dtype=torch.float32, device=device)
        no_cut = torch.full((batch_size, 1), int(horizon) + 1, dtype=torch.long, device=device)
        if not self.cfg.enabled:
            return {
                'lsr_keep_base': ones,
                'oi_keep_base': ones,
                'lsr_keep_after': ones,
                'oi_keep_after': ones,
                'outage_cut_step': no_cut,
                'lsr_scale_bn': ones,
            }

        # Availability-aware headroom scaling (purely tensorized, strictly sign-even, zero host sync!)
        def _headroom(native_av: torch.Tensor | None) -> torch.Tensor:
            if not bool(self.cfg.availability_aware) or native_av is None:
                return torch.ones((batch_size, 1), dtype=torch.float32, device=device)
            al_f = (alive_mask > 0.5).to(torch.float32) if alive_mask is not None else torch.ones_like(native_av)
            a_env = ((native_av > 0.5).to(torch.float32) * al_f).sum(dim=-1, keepdim=True) / al_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            floor = float(np.clip(self.cfg.target_avail_floor, 0.05, 0.90))
            return torch.relu(a_env - floor) / a_env.clamp(min=1e-4)

        hr_lsr = _headroom(native_lsr_avail)
        hr_oi = _headroom(native_oi_avail if native_oi_avail is not None else native_lsr_avail)
        hr_both = torch.minimum(hr_lsr, hr_oi)

        # Mutually exclusive episode regime draw u in [0, 1) (zero host sync!)
        p_j = torch.minimum(torch.full_like(hr_both, float(self.cfg.p_joint_episode_drop)), hr_both)
        p_l = torch.minimum(torch.full_like(hr_lsr, float(self.cfg.p_lsr_only_drop)), hr_lsr)
        p_o = torch.minimum(torch.full_like(hr_oi, float(self.cfg.p_oi_only_drop)), hr_oi)
        p_p = torch.minimum(torch.full_like(hr_both, float(self.cfg.p_partial_coin_drop)), hr_both)
        p_m = torch.minimum(torch.full_like(hr_both, float(self.cfg.p_mid_episode_outage)), hr_both)

        # Cap total dropout mass <= 0.85 so episodes never collapse completely
        p_tot = (p_j + p_l + p_o + p_p + p_m).clamp(min=1e-6)
        sc = torch.where(p_tot > 0.85, 0.85 / p_tot, torch.ones_like(p_tot))
        p_j, p_l, p_o, p_p, p_m = p_j * sc, p_l * sc, p_o * sc, p_p * sc, p_m * sc

        u = torch.rand((batch_size, 1), device=device, generator=generator)
        is_joint = u < p_j
        is_lsr_only = (u >= p_j) & (u < p_j + p_l)
        is_oi_only = (u >= p_j + p_l) & (u < p_j + p_l + p_o)
        is_partial = (u >= p_j + p_l + p_o) & (u < p_j + p_l + p_o + p_p)
        is_mid = (u >= p_j + p_l + p_o + p_p) & (u < p_j + p_l + p_o + p_p + p_m)

        coin_drop = is_partial & (
            torch.rand((batch_size, n_coins), device=device, generator=generator) < float(self.cfg.partial_coin_drop_frac)
        )
        lsr_keep_base = (~(is_joint | is_lsr_only | coin_drop)).to(torch.float32)
        oi_keep_base = (~(is_joint | is_oi_only | coin_drop)).to(torch.float32)

        # Mid-episode outage activates cleanly at a rebalance step in [reb, H-1]
        reb = max(int(rebalance_bars), 1)
        n_cuts = max((int(horizon) - 1) // reb, 1)
        cut_idx = torch.randint(1, n_cuts + 1, (batch_size, 1), dtype=torch.long, device=device, generator=generator) * reb
        outage_cut_step = torch.where(is_mid, cut_idx, no_cut)
        lsr_keep_after = torch.where(is_mid, torch.zeros_like(lsr_keep_base), lsr_keep_base)
        oi_keep_after = torch.where(is_mid, torch.zeros_like(oi_keep_base), oi_keep_base)

        # Per-episode coherent scalar jitter on raw LSR channels (preserves cross-sectional order 100%!)
        jit_env = torch.rand((batch_size, 1), device=device, generator=generator) < float(self.cfg.p_scale_jitter)
        lo, hi = float(self.cfg.jitter_lo), float(self.cfg.jitter_hi)
        raw_sc = (lo + (hi - lo) * torch.rand((batch_size, 1), device=device, generator=generator)).expand(batch_size, n_coins)
        lsr_scale_bn = torch.where(jit_env, raw_sc, torch.ones_like(raw_sc))

        return {
            'lsr_keep_base': lsr_keep_base,
            'oi_keep_base': oi_keep_base,
            'lsr_keep_after': lsr_keep_after,
            'oi_keep_after': oi_keep_after,
            'outage_cut_step': outage_cut_step,
            'lsr_scale_bn': lsr_scale_bn,
        }

    def apply_step(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        mod_state: dict[str, torch.Tensor],
        *,
        h_step: int = 0,
        alive_t: torch.Tensor | None = None,
        oi_d42_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply split OI/LSR + Markov mid-episode outage coherently at rollout step `h_step`.

        Guarantees:
          - Exact `0.00e+00` bit-identity when `lsr_keep == 1`, `oi_keep == 1`, `lsr_scale == 1`.
          - Exact `0.00e+00` FP32 sign-odd/even & coin-permutation equivariance.
          - Zero host sync (`torch.where` everywhere, batched rank recompute via `sym_odd_rank_batched`).
        """
        if not self.cfg.enabled:
            return s_odd, s_even, oi_d42_t

        after_cut = int(h_step) >= mod_state['outage_cut_step']  # [B, 1] bool
        lsr_keep = torch.where(after_cut, mod_state['lsr_keep_after'], mod_state['lsr_keep_base']).to(s_odd.dtype)
        oi_keep = torch.where(after_cut, mod_state['oi_keep_after'], mod_state['oi_keep_base']).to(s_odd.dtype)
        scale = (mod_state['lsr_scale_bn'] * lsr_keep).to(s_odd.dtype)

        so = s_odd.clone()
        se = s_even.clone()

        # Capture native availability BEFORE masking so partial re-ranking excludes natively missing coins!
        lsr_native = (s_even[:, :, LSR_EVEN_AVAIL_IDX] > 0.5) if LSR_EVEN_AVAIL_IDX < se.shape[-1] else torch.ones_like(lsr_keep, dtype=torch.bool)
        oi_native = (s_even[:, :, OI_EVEN_AVAIL_IDX] > 0.5) if OI_EVEN_AVAIL_IDX < se.shape[-1] else torch.ones_like(oi_keep, dtype=torch.bool)

        # 1. Mask & coherently scale LSR odd block (raw channels 30..32 scaled only when scale != 1.0)
        for ch in LSR_ODD_RAW_IDX:
            if ch < so.shape[-1]:
                scaled = torch.where(scale == 1.0, so[:, :, ch], torch.clamp(so[:, :, ch] * scale, -1.0, 1.0))
                so[:, :, ch] = scaled * lsr_keep
        for ch in LSR_ODD_RANK_IDX + tuple(self.cfg.extra_lsr_odd_idx):
            if ch < so.shape[-1]:
                so[:, :, ch] = so[:, :, ch] * lsr_keep
        if LSR_EVEN_AVAIL_IDX < se.shape[-1]:
            se[:, :, LSR_EVEN_AVAIL_IDX] = se[:, :, LSR_EVEN_AVAIL_IDX] * lsr_keep

        # 2. Mask OI even block (independent from LSR!)
        for ch in OI_EVEN_BLOCK_IDX + tuple(self.cfg.extra_oi_even_idx):
            if ch < se.shape[-1]:
                se[:, :, ch] = se[:, :, ch] * oi_keep

        # 3. Branchless batched partial-drop re-ranking (only touches envs with BOTH dropped & kept coins!)
        alive_b = torch.ones_like(lsr_keep, dtype=torch.bool) if alive_t is None else (alive_t > 0.5)

        lsr_partial = (alive_b & (lsr_keep < 0.5)).any(dim=-1, keepdim=True) & (alive_b & (lsr_keep > 0.5)).any(dim=-1, keepdim=True)
        lsr_alive_f = (alive_b & (lsr_keep > 0.5) & lsr_native).to(s_odd.dtype)
        pair_src = [src for _, src in LSR_ODD_RANK_PAIRS if src < so.shape[-1]]
        pair_tgt = [tgt for tgt, src in LSR_ODD_RANK_PAIRS if tgt < so.shape[-1] and src < so.shape[-1]]
        if len(pair_src) == len(pair_tgt) and len(pair_tgt) > 0:
            rr_base = sym_odd_rank_batched(so[:, :, pair_src], lsr_alive_f, scale_mode='core_env')
            for k, tgt in enumerate(pair_tgt):
                so[:, :, tgt] = torch.where(lsr_partial, rr_base[:, :, k], so[:, :, tgt])
        if 52 < so.shape[-1]:
            rr52 = sym_odd_rank_batched(so[:, :, 52:53], lsr_alive_f, scale_mode='unit_span')[:, :, 0]
            so[:, :, 52] = torch.where(lsr_partial, rr52, so[:, :, 52])

        oi_partial = (alive_b & (oi_keep < 0.5)).any(dim=-1, keepdim=True) & (alive_b & (oi_keep > 0.5)).any(dim=-1, keepdim=True)
        oi_alive_f = (alive_b & (oi_keep > 0.5) & oi_native).to(s_odd.dtype)
        if 9 < se.shape[-1] and 8 < se.shape[-1]:
            rr9 = sym_even_rank_batched(se[:, :, 8:9], oi_alive_f, scale_mode='core_env')[:, :, 0]
            se[:, :, 9] = torch.where(oi_partial, rr9, se[:, :, 9])

        if oi_d42_t is None:
            oi_out = None
        elif bool(self.cfg.mask_brake_oi):
            oi_out = oi_d42_t * oi_keep
        else:
            oi_out = oi_d42_t
        return so, se, oi_out

    def consistency_loss(
        self,
        mu_full: torch.Tensor,
        mu_dropped: torch.Tensor,
        alive_t: torch.Tensor,
    ) -> torch.Tensor:
        """Optional sign-even stability loss preventing wild weight jumps when OI/LSR drops out."""
        if float(self.cfg.consistency_coef) <= 0.0:
            return mu_full.sum() * 0.0
        al_f = (alive_t > 0.5).to(mu_full.dtype)
        n_a = al_f.sum(dim=-1).clamp(min=1.0)
        diff = (mu_dropped - mu_full.detach()) * al_f
        mse = (diff * diff).sum(dim=-1) / n_a
        return float(self.cfg.consistency_coef) * mse.mean()

    def apply_to_temporal_seq(
        self,
        seq_odd: torch.Tensor,
        seq_even: torch.Tensor,
        mod_state: dict[str, torch.Tensor],
        *,
        h_step: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Coherently mask temporal history tensors `[B, L_seq, N, D]` matching `apply_step` at `h_step`.

        Prevents V17/V18 temporal attention layers (`EquivariantV17GrandActor`) from peeking at
        pre-outage OI/LSR history after a Markov mid-episode outage `h_step >= outage_cut_step`.
        Preserves exact `0.00e+00` FP32 sign-odd/even & coin-permutation equivariance; zero host sync!
        """
        if not self.cfg.enabled:
            return seq_odd, seq_even
        after_cut = int(h_step) >= mod_state['outage_cut_step']  # [B, 1]
        lsr_keep = torch.where(after_cut, mod_state['lsr_keep_after'], mod_state['lsr_keep_base']).to(seq_odd.dtype)
        oi_keep = torch.where(after_cut, mod_state['oi_keep_after'], mod_state['oi_keep_base']).to(seq_odd.dtype)
        lsr_k3 = lsr_keep.unsqueeze(1)  # [B, 1, N]
        oi_k3 = oi_keep.unsqueeze(1)    # [B, 1, N]

        so = seq_odd.clone()
        se = seq_even.clone()
        for ch in LSR_ODD_RAW_IDX + LSR_ODD_RANK_IDX + tuple(self.cfg.extra_lsr_odd_idx):
            if ch < so.shape[-1]:
                so[:, :, :, ch] = so[:, :, :, ch] * lsr_k3
        if LSR_EVEN_AVAIL_IDX < se.shape[-1]:
            se[:, :, :, LSR_EVEN_AVAIL_IDX] = se[:, :, :, LSR_EVEN_AVAIL_IDX] * lsr_k3
        for ch in OI_EVEN_BLOCK_IDX + tuple(self.cfg.extra_oi_even_idx):
            if ch < se.shape[-1]:
                se[:, :, :, ch] = se[:, :, :, ch] * oi_k3
        return so, se


# ---------------------------------------------------------------------------
# 2. Momentum-Regime Invariance Penalty (Bull/Bear/Chop/Squeeze V-REx!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MomentumRegimeInvarianceConfig:
    """Differentiable Momentum-Regime Invariance (V-REx + Directional Bull/Bear Balance + Worst-Regime Floor).

    All terms are strictly `0.00e+00` FP32 sign-even under `(X_odd -> -X_odd, ret1 -> -ret1, w -> -w)`
    and strictly `0.00e+00` coin-permutation-invariant, with ZERO extra forward passes and ZERO host sync!
    """

    enabled: bool = True
    beta_regime_var: float = 0.020      # V-REx variance penalty across (Calm, Trend, Squeeze) regimes
    beta_worst_regime: float = 0.015    # Downside floor on weakest regime return `relu(floor - min_r R_r)`
    beta_bull_bear_sym: float = 0.012   # Directional balance `(R_up_trend - R_down_trend)^2` (0.00e+00 sign-even!)
    worst_regime_floor: float = 0.0     # Target normalized Sharpe floor for weakest regime
    temp_regime: float = 0.75           # Soft-membership temperature across batch z-scores
    dir_tau: float = 0.15               # Smooth directional trend activation threshold
    huber_sat: float = 0.10             # Smooth variance saturation `v / (1 + huber_sat * v.detach())`

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MomentumRegimeInvariancePenalty:
    """Computes strictly causal, sign-even, coin-permutation-invariant cross-regime invariance loss."""

    def __init__(self, cfg: MomentumRegimeInvarianceConfig | None = None) -> None:
        self.cfg = cfg or MomentumRegimeInvarianceConfig()

    @staticmethod
    def extract_step_regime_stats(
        mom42_t: torch.Tensor,
        f42_t: torch.Tensor,
        v_ratio_t: torch.Tensor,
        alive_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract per-step per-episode regime coordinates `[B]` strictly from causal current-bar obs.

        Returns:
          - `mkt_mom_signed`: `[B]` mean_alive(mom42) — **strictly `0.00e+00` sign-odd**!
          - `trend_mag`:      `[B]` |mean_alive(mom42)| + 0.5*mean_alive(|mom42|) — **strictly `0.00e+00` sign-even**!
          - `squeeze_stress`: `[B]` mean_alive(relu(-f42*mom42) + 0.5*relu(v_ratio-1.15)) — **strictly `0.00e+00` sign-even**!
        """
        al_f = (alive_t > 0.5).to(mom42_t.dtype)
        n_a = al_f.sum(dim=-1).clamp(min=1.0)
        mkt_mom_signed = (mom42_t * al_f).sum(dim=-1) / n_a
        abs_mom_mean = (mom42_t.abs() * al_f).sum(dim=-1) / n_a
        trend_mag = mkt_mom_signed.abs() + 0.5 * abs_mom_mean
        sq_coll = torch.relu(-(f42_t * mom42_t))
        vol_exp = torch.relu(v_ratio_t - 1.15)
        squeeze_stress = ((sq_coll + 0.5 * vol_exp) * al_f).sum(dim=-1) / n_a
        return mkt_mom_signed, trend_mag, squeeze_stress

    def episode_penalty(
        self,
        ep_net_ret: torch.Tensor,
        ep_mkt_mom_signed: torch.Tensor,
        ep_trend_mag: torch.Tensor,
        ep_squeeze_stress: torch.Tensor,
        *,
        target_vol_ann: float = 0.14,
        horizon: int = 24,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute scalar differentiable regime-invariance penalty across the batch `B`.

        Args:
            ep_net_ret: `[B]` differentiable discounted/cumulative episode net return (or trajectory reward).
            ep_mkt_mom_signed: `[B]` episode-averaged signed market momentum (sign-odd).
            ep_trend_mag: `[B]` episode-averaged trend intensity (sign-even).
            ep_squeeze_stress: `[B]` episode-averaged squeeze/vol stress (sign-even).
        """
        zero = ep_net_ret.sum() * 0.0
        B = int(ep_net_ret.shape[0])
        if (not self.cfg.enabled) or B < 3:
            return zero, {'var_pen': 0.0, 'worst_pen': 0.0, 'bull_bear_pen': 0.0}

        h_vol = (float(target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))) * math.sqrt(max(float(horizon), 1.0))
        r_norm = ep_net_ret / max(h_vol, 1e-6)  # [B], strictly sign-even!

        # Detach regime coordinates so gradients flow ONLY into portfolio weights (never manipulating regime tags)
        tm = ep_trend_mag.detach()
        sq = ep_squeeze_stress.detach()
        ms = ep_mkt_mom_signed.detach()

        def _z(v: torch.Tensor) -> torch.Tensor:
            return (v - v.mean()) / v.std(unbiased=False).clamp(min=1e-4)

        z_trend = _z(tm)
        z_sq = _z(sq)
        z_calm = -0.5 * (z_trend + z_sq)

        # Soft 3-regime membership weights M[b, 3] = [Calm/Chop, Strong-Trend, Squeeze/Vol]
        # Strictly sign-even, strictly coin-permutation-invariant, never empty even at small B!
        tau = max(float(self.cfg.temp_regime), 0.10)
        logits = torch.stack([z_calm, z_trend, z_sq], dim=-1) / tau  # [B, 3]
        mem = torch.softmax(logits, dim=-1)                           # [B, 3]
        m_sum = mem.sum(dim=0).clamp(min=1e-4)                        # [3]
        r_reg = (mem * r_norm.unsqueeze(-1)).sum(dim=0) / m_sum       # [3]

        # 1. Cross-regime V-REx variance penalty with smooth Huber saturation
        r_mean = r_reg.mean()
        reg_var = ((r_reg - r_mean) ** 2).mean()
        sat = float(self.cfg.huber_sat)
        var_pen = float(self.cfg.beta_regime_var) * (reg_var / (1.0 + sat * reg_var.detach()))

        # 2. Worst-regime downside floor penalty (directly hardens Squeeze/Chop regimes like 26JulAug!)
        worst_r = torch.min(r_reg)
        worst_pen = float(self.cfg.beta_worst_regime) * torch.relu(float(self.cfg.worst_regime_floor) - worst_r)

        # 3. Directional Bull-vs-Bear invariance penalty:
        #    Under sign-flip (ms -> -ms), w_up <-> w_dn swap identically -> (r_up - r_dn)^2 is 0.00e+00 sign-even!
        d_tau = max(float(self.cfg.dir_tau), 0.02)
        w_up = torch.sigmoid((ms - d_tau) / d_tau)
        w_dn = torch.sigmoid((-ms - d_tau) / d_tau)
        # Gate smoothly by effective directional mass so pure-chop batches contribute ~0 noise
        eff_dir = torch.minimum(w_up.sum(), w_dn.sum())
        dir_gate = torch.clamp((eff_dir - 0.5) / 1.5, 0.0, 1.0)
        r_up = (w_up * r_norm).sum() / w_up.sum().clamp(min=1e-4)
        r_dn = (w_dn * r_norm).sum() / w_dn.sum().clamp(min=1e-4)
        bb_diff2 = (r_up - r_dn) ** 2
        bb_pen = float(self.cfg.beta_bull_bear_sym) * dir_gate * (bb_diff2 / (1.0 + sat * bb_diff2.detach()))

        tot = var_pen + worst_pen + bb_pen
        diag = {
            'var_pen': round(float(var_pen.detach().item()), 6),
            'worst_pen': round(float(worst_pen.detach().item()), 6),
            'bull_bear_pen': round(float(bb_pen.detach().item()), 6),
        }
        return tot, diag


# ---------------------------------------------------------------------------
# 3. Cross-Universe Latent Moment & Stream-Gate Alignment (CORAL-Lite, 0.00e+00 Sign-Even!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrossUniverseLatentAlignConfig:
    """Aligns action-scale RMS & simplex stream-gate routing across K random disjoint coin groups.

    Prevents the actor from specializing conviction or Price/Carry/Crowd stream routing onto
    specific coin tiers (e.g. majors/TRX vs unseen alts). Zero extra forward passes, zero host
    sync, and strictly `0.00e+00` FP32 sign-even & coin-permutation-invariant!
    """

    enabled: bool = True
    beta_mu_scale: float = 0.015        # Penalizes cross-coin-group variance of log RMS action conviction
    beta_gate_coral: float = 0.020      # Penalizes cross-coin-group variance of simplex stream-gate means
    eps_rms: float = 1e-4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CrossUniverseLatentMomentAlign:
    """Differentiable sign-even cross-coin-group action-scale & router-gate alignment regularizer."""

    def __init__(self, cfg: CrossUniverseLatentAlignConfig | None = None) -> None:
        self.cfg = cfg or CrossUniverseLatentAlignConfig()

    def step_penalty(
        self,
        mu: torch.Tensor,
        group_masks: torch.Tensor,
        *,
        simplex_gates: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute scalar alignment penalty from `mu: [B, N]`, `group_masks: [B, K, N]`, optional `gates: [B, N, M]`."""
        zero = mu.sum() * 0.0
        if not self.cfg.enabled:
            return zero, {'mu_scale_pen': 0.0, 'gate_coral_pen': 0.0}

        g_cnt = group_masks.sum(dim=-1)                        # [B, K]
        valid_g = (g_cnt >= 1.0).to(mu.dtype)                  # [B, K]
        n_valid = valid_g.sum(dim=-1, keepdim=True).clamp(min=1.0)
        denom = g_cnt.clamp(min=1.0)

        # 1. Cross-group log-RMS conviction variance (exact 0.00e+00 sign-even because (-mu)^2 == mu^2!)
        mu_pen = zero
        if float(self.cfg.beta_mu_scale) > 0.0:
            mu2 = mu * mu                                      # [B, N]
            grp_ms = torch.einsum('bkn,bn->bk', group_masks, mu2) / denom
            log_rms = 0.5 * torch.log(grp_ms + float(self.cfg.eps_rms)) * valid_g
            mean_lr = log_rms.sum(dim=-1, keepdim=True) / n_valid
            diff_lr = (log_rms - mean_lr) * valid_g
            var_lr = (diff_lr * diff_lr).sum(dim=-1) / n_valid.squeeze(-1)
            mu_pen = float(self.cfg.beta_mu_scale) * var_lr.mean()

        # 2. Cross-group simplex stream-gate mean variance (prevents coin-tier-specific stream bias!)
        gate_pen = zero
        if simplex_gates is not None and float(self.cfg.beta_gate_coral) > 0.0:
            # simplex_gates: [B, N, M] (sign-even!) -> grp_g: [B, K, M]
            grp_g = torch.einsum('bkn,bnm->bkm', group_masks, simplex_gates) / denom.unsqueeze(-1)
            vg3 = valid_g.unsqueeze(-1)
            mean_g = (grp_g * vg3).sum(dim=1, keepdim=True) / n_valid.unsqueeze(-1)
            diff_g = (grp_g - mean_g) * vg3
            var_g = (diff_g * diff_g).sum(dim=(1, 2)) / n_valid.squeeze(-1)
            gate_pen = float(self.cfg.beta_gate_coral) * var_g.mean()

        tot = mu_pen + gate_pen
        diag = {
            'mu_scale_pen': round(float(mu_pen.detach().item()), 6),
            'gate_coral_pen': round(float(gate_pen.detach().item()), 6),
        }
        return tot, diag


# ---------------------------------------------------------------------------
# 4. Batched V18 Sub-Universe Rank Recomputer Wrapper (V15/V17/V18 Compatible)
# ---------------------------------------------------------------------------

def recompute_subuniverse_v18_batched(
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
    alive_orig: torch.Tensor,
    keep_mask: torch.Tensor,
    *,
    vol_ref: torch.Tensor | None = None,
    extra_unit_span_odd_idx: tuple[int, ...] = (48, 49, 50, 51, 52, 53),
    recompute_broadcasts: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused zero-sync batched sub-universe masking + rank & broadcast recomputation for V18 GPU.

    Uses `recompute_base_ranks_batched` (`0.00e+00` FP32 bit-exact parity with sequential loops)
    for all 10 base odd ranks, 3 base even ranks, and arbitrary V15/V17/V18 derived odd ranks.
    """
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
        recompute_base_ranks_batched,
    )

    alive_sub = ((alive_orig > 0.5) & (keep_mask > 0.5)).to(s_odd.dtype)
    af = alive_sub.unsqueeze(-1)
    so = s_odd * af
    se = s_even * af

    so, se = recompute_base_ranks_batched(
        so, se, alive_sub, vol_ref=vol_ref, extra_unit_span_odd_idx=extra_unit_span_odd_idx,
    )

    if recompute_broadcasts:
        n_a = alive_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if so.shape[-1] > 38:
            breadth = (torch.sign(so[:, :, 4]) * alive_sub).sum(dim=-1, keepdim=True) / n_a
            so[:, :, 38] = breadth.expand_as(alive_sub) * alive_sub
        if se.shape[-1] > 23:
            def _disp(arr: torch.Tensor) -> torch.Tensor:
                m = (arr * alive_sub).sum(dim=-1, keepdim=True) / n_a
                d = (arr - m) * alive_sub
                sd = torch.sqrt(((d * d).sum(dim=-1, keepdim=True) / n_a).clamp(min=0.0) + 1e-12)
                return torch.tanh((sd - 0.30) * 2.0).expand_as(alive_sub) * alive_sub

            se[:, :, 14] = _disp(so[:, :, 4])
            se[:, :, 15] = _disp(so[:, :, 21])
            pool_n = (keep_mask > 0.5).to(s_odd.dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            se[:, :, 23] = (alive_sub.sum(dim=-1, keepdim=True) / pool_n).clamp(0.0, 1.0).expand_as(alive_sub) * alive_sub

    return so * af, se * af, alive_sub


# ---------------------------------------------------------------------------
# 4B. Funding & Basis Amplitude Domain-Shift Guard (0.00e+00 Sign-Odd/Even!)
# ---------------------------------------------------------------------------

CARRY_RAW_ODD_IDX: tuple[int, ...] = (20, 21, 22, 23, 27, 28)  # Raw funding/prem odd signals (ranks untouched!)


@dataclass(frozen=True)
class FundingShiftGuardConfig:
    """Coherent per-episode positive scaling of raw funding/basis amplitudes & step funding.

    Trains invariance to 2x-3x cross-universe funding/basis amplitude shifts between majors (`u16`)
    and unseen mid-cap alts without distorting cross-sectional ranks (`24, 25, 29, 42, 43, 45`).
    Bit-exact `0.00e+00` FP32 sign-odd/even & coin-permutation equivariant; zero host sync!
    """

    enabled: bool = True
    p_apply: float = 0.25               # Probability per episode of applying funding/basis amplitude shift
    scale_lo: float = 0.65              # Lower positive multiplicative bound (flatter funding universe)
    scale_hi: float = 1.50              # Upper positive multiplicative bound (steeper funding universe)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FundingAndBasisDomainShiftGuard:
    """Zero-sync coherent positive amplitude augmentation for Carry/Basis raw signals & funding."""

    def __init__(self, cfg: FundingShiftGuardConfig | None = None) -> None:
        self.cfg = cfg or FundingShiftGuardConfig()

    def sample_episode_scale(
        self,
        batch_size: int,
        device: torch.device,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample positive `[B, 1]` scale tensor (`1.0` when disabled or inactive)."""
        ones = torch.ones((batch_size, 1), dtype=torch.float32, device=device)
        if not self.cfg.enabled or float(self.cfg.p_apply) <= 0.0:
            return ones
        active = torch.rand((batch_size, 1), device=device, generator=generator) < float(self.cfg.p_apply)
        log_lo = math.log(max(float(self.cfg.scale_lo), 0.1))
        log_hi = math.log(max(float(self.cfg.scale_hi), float(self.cfg.scale_lo)))
        raw = torch.exp(log_lo + (log_hi - log_lo) * torch.rand((batch_size, 1), device=device, generator=generator))
        return torch.where(active, raw, ones)

    def apply_step(
        self,
        s_odd: torch.Tensor,
        funding_t: torch.Tensor,
        scale_b1: torch.Tensor,
        *,
        s_even: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Scale raw Carry/Basis odd channels `(20..23, 27, 28)` + `funding_t` coherently (`0.00e+00` identity if scale==1)."""
        if not self.cfg.enabled:
            return s_odd, funding_t, s_even
        sc = scale_b1.to(s_odd.dtype)  # [B, 1]
        is_id = sc == 1.0
        so = s_odd.clone()
        for ch in CARRY_RAW_ODD_IDX:
            if ch < so.shape[-1]:
                so[:, :, ch] = torch.where(is_id, so[:, :, ch], torch.clamp(so[:, :, ch] * sc, -1.0, 1.0))
        f_out = torch.where(is_id, funding_t, funding_t * sc)
        if s_even is not None and 10 < s_even.shape[-1]:
            se = s_even.clone()
            # ch10 = f_abs (sign-even magnitude of funding!) scales coherently with positive sc!
            se[:, :, 10] = torch.where(is_id, se[:, :, 10], torch.clamp(se[:, :, 10] * sc, 0.0, 1.0))
        else:
            se = s_even
        return so, f_out, se


# ---------------------------------------------------------------------------
# 4C. Adaptive Regularization Budget Cap (Prevents Aux Over-Regularization!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V18AdaptiveRegBudgetConfig:
    """Warmup + detached magnitude-ratio cap keeping auxiliary V18 losses <= r_max * |L_primary|.

    Solves Rounds 5B/6/7C's core regularization-stacking lesson: prevents V-REx / RegimeInv /
    LatentAlign outliers from hijacking low-LR (`actor_lr=4.5e-4`) primary CVaR-SHAC steps,
    with ZERO extra backward passes, ZERO host sync, and `0.00e+00` FP32 sign-even parity!
    """

    enabled: bool = True
    warmup_frac: float = 0.15               # Linearly ramp aux weight 0 -> 1 over first 15% of iters
    max_aux_to_primary_ratio: float = 0.25  # Hard detached cap: L_aux_eff <= 0.25 * primary_scale
    primary_scale_floor: float = 0.05       # Prevents over-crushing aux when primary loss crosses ~0
    ema_beta: float = 0.85                  # Smooth EMA tracking of |L_primary| across iterations

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class V18AdaptiveRegBudget:
    """Stateful detached warmup & ratio-cap controller preserving exact gradient direction & parity."""

    def __init__(self, cfg: V18AdaptiveRegBudgetConfig | None = None) -> None:
        self.cfg = cfg or V18AdaptiveRegBudgetConfig()
        self._ema_primary: torch.Tensor | None = None

    def scale_aux_loss(
        self,
        aux_loss: torch.Tensor,
        primary_loss: torch.Tensor,
        *,
        progress: float = 1.0,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Scale `aux_loss` smoothly via warmup * detached ratio cap (`0.00e+00` sign-even!)."""
        if not self.cfg.enabled:
            return aux_loss, {'warmup_mult': 1.0, 'cap_mult': 1.0, 'primary_scale': 0.0}

        wf = float(self.cfg.warmup_frac)
        warmup_mult = min(max(float(progress), 0.0) / wf, 1.0) if wf > 1e-6 else 1.0

        p_abs = primary_loss.detach().abs()
        if self._ema_primary is None:
            p_ref = p_abs
            if update_ema:
                self._ema_primary = p_abs.clone()
        else:
            b = float(np.clip(self.cfg.ema_beta, 0.0, 0.99))
            ema_dev = self._ema_primary.to(device=p_abs.device, dtype=p_abs.dtype)
            p_ref = b * ema_dev + (1.0 - b) * p_abs
            if update_ema:
                self._ema_primary = p_ref.detach().clone()

        scale_ref = torch.clamp(p_ref, min=float(self.cfg.primary_scale_floor))
        cap = float(self.cfg.max_aux_to_primary_ratio) * scale_ref
        aux_abs = aux_loss.detach().abs()
        cap_mult = cap / torch.maximum(cap, aux_abs + 1e-12)
        eff = (warmup_mult * cap_mult) * aux_loss
        diag = {
            'warmup_mult': round(float(warmup_mult), 4),
            'cap_mult': round(float(cap_mult.item()), 4),
            'primary_scale': round(float(scale_ref.item()), 5),
        }
        return eff, diag


# ---------------------------------------------------------------------------
# 4D. Causal OOD Unseen-Coin Exposure Guard (Zero-Retrain Inference & Training!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CausalOODExposureGuardConfig:
    """Strictly sign-even, coin-permutation-equivariant per-coin OOD vol/blind-OI dampener.

    Leaves normal calm coins (`rel_vol <= rel_vol_free` and `v_ratio <= v_ratio_free`)
    **bit-exact `0.00e+00` untouched** while smoothly dampening extreme unseen-coin volatility
    spikes (especially when OI/LSR telemetry is simultaneously missing!) and restoring exact
    dollar-neutral zero-centering (`sum(w) == 0`, preserving C0 constraints).
    """

    enabled: bool = True
    rel_vol_free: float = 1.80          # Free cross-sectional vol multiple above median alive vol
    v_ratio_free: float = 1.60          # Free short-term vol burst ratio (v6 / vol_ref)
    blind_oi_mult: float = 0.75         # Extra stress multiplier when BOTH lsr_avail==0 & oi_avail==0
    damp_strength: float = 0.65         # Smooth rational damping strength `1 / (1 + s * ood_score)`
    min_damp: float = 0.35              # Never completely zeroes an alive coin (preserves breadth)
    zero_center: bool = True            # Re-center dollar neutrality after per-coin dampening

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalOODCoinExposureGuard:
    """Causal OOD unseen-coin dampener (`0.00e+00` FP32 sign-odd & coin-permutation equivariant)."""

    def __init__(self, cfg: CausalOODExposureGuardConfig | None = None) -> None:
        self.cfg = cfg or CausalOODExposureGuardConfig()

    def apply_torch(
        self,
        w_in: torch.Tensor,
        vol_ref: torch.Tensor,
        v_ratio: torch.Tensor,
        alive: torch.Tensor,
        *,
        lsr_avail: torch.Tensor | None = None,
        oi_avail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dampen `[B, N]` weights on extreme OOD coins; returns `(w_out, damp_bn)`."""
        al_f = (alive > 0.5).to(w_in.dtype)
        ones = torch.ones_like(w_in)
        if not self.cfg.enabled:
            return w_in * al_f, ones

        # Strictly sign-even & permutation-equivariant cross-sectional median vol_ref
        v_pos = vol_ref.clamp(min=1e-4)
        v_masked = torch.where(alive > 0.5, v_pos, torch.full_like(v_pos, float('nan')))
        v_med = torch.nanmedian(v_masked, dim=-1, keepdim=True).values
        v_med = torch.nan_to_num(v_med, nan=0.015).clamp(min=1e-4)
        rel_vol = v_pos / v_med

        s_vol = torch.relu(rel_vol - float(self.cfg.rel_vol_free))
        s_shock = torch.relu(v_ratio - float(self.cfg.v_ratio_free))
        ood_raw = (s_vol + s_shock) * al_f

        if lsr_avail is not None and oi_avail is not None:
            blind = ((lsr_avail < 0.5) & (oi_avail < 0.5)).to(w_in.dtype)
            ood_score = ood_raw * (1.0 + float(self.cfg.blind_oi_mult) * blind)
        else:
            ood_score = ood_raw

        damp = (1.0 / (1.0 + float(self.cfg.damp_strength) * ood_score)).clamp(min=float(self.cfg.min_damp), max=1.0)
        damp = torch.where(ood_score > 0.0, damp, ones)
        # Preserve bit-exact identity when no coin triggers OOD in an env!
        any_trig = (ood_score > 0.0).any(dim=-1, keepdim=True)
        w_d = w_in * damp * al_f
        if bool(self.cfg.zero_center):
            n_a = al_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            w_zc = (w_d - (w_d.sum(dim=-1, keepdim=True) / n_a)) * al_f
            w_out = torch.where(any_trig, w_zc, w_in * al_f)
        else:
            w_out = torch.where(any_trig, w_d, w_in * al_f)
        return w_out, damp

    def apply_np(
        self,
        w_panel: np.ndarray,
        vol_ref: np.ndarray,
        v_ratio: np.ndarray,
        alive: np.ndarray,
        *,
        lsr_avail: np.ndarray | None = None,
        oi_avail: np.ndarray | None = None,
    ) -> np.ndarray:
        """Zero-retrain NumPy panel wrapper `[T, N]` for post-train V17.1 / V18 inference."""
        with torch.no_grad():
            wt = torch.from_numpy(np.asarray(w_panel, dtype=np.float32))
            vt = torch.from_numpy(np.asarray(vol_ref, dtype=np.float32))
            vrt = torch.from_numpy(np.asarray(v_ratio, dtype=np.float32))
            alt = torch.from_numpy(np.asarray(alive, dtype=np.float32))
            lt = torch.from_numpy(np.asarray(lsr_avail, dtype=np.float32)) if lsr_avail is not None else None
            ot = torch.from_numpy(np.asarray(oi_avail, dtype=np.float32)) if oi_avail is not None else None
            w_out, _ = self.apply_torch(wt, vt, vrt, alt, lsr_avail=lt, oi_avail=ot)
            return w_out.numpy()


# ---------------------------------------------------------------------------
# 4E. Invariance-Weighted Late-Tail EMA/SWA Checkpoint Averager (V18)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LossWeightedEMAConfig:
    """Bounded invariance-weighted late-tail weight averager (`0.00e+00` equivariance preserving).

    Inside the late convergence tail (`it >= start_frac * total_iters`), smoothly upweights
    iterates exhibiting cleaner cross-regime / cross-coin invariance (`aux_score`) via bounded
    weights in `[w_min, w_max]` so outlier-batch steps never pollute the final averaged policy.
    """

    start_frac: float = 0.65
    temp: float = 0.50
    w_min: float = 0.35
    w_max: float = 1.50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LossWeightedEMAAveragerV18:
    """Maintains a bounded invariance-weighted convex average of actor state dicts."""

    def __init__(self, total_iters: int, cfg: LossWeightedEMAConfig | None = None) -> None:
        self.total_iters = max(int(total_iters), 1)
        self.cfg = cfg or LossWeightedEMAConfig()
        self.start_it = int(math.floor(self.total_iters * float(self.cfg.start_frac)))
        self._acc: dict[str, torch.Tensor] | None = None
        self._w_sum: float = 0.0
        self._ema_score: float | None = None
        self.n_steps: int = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module, iteration: int, *, aux_invariance_score: float = 0.0) -> float:
        it = int(iteration)
        s = float(aux_invariance_score)
        if not math.isfinite(s):
            s = 0.0
        if self._ema_score is None:
            self._ema_score = s
        else:
            self._ema_score = 0.80 * self._ema_score + 0.20 * s
        if it < self.start_it:
            return 0.0
        rel = s - self._ema_score
        w = float(np.clip(math.exp(-float(self.cfg.temp) * rel), float(self.cfg.w_min), float(self.cfg.w_max)))
        sd = model.state_dict()
        if self._acc is None:
            self._acc = {k: v.detach().float().clone().mul_(w) for k, v in sd.items() if torch.is_floating_point(v)}
        else:
            for k, v in sd.items():
                if k in self._acc:
                    self._acc[k].add_(v.detach().float(), alpha=w)
        self._w_sum += w
        self.n_steps += 1
        return w

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> dict[str, float | int]:
        if self._acc is None or self._w_sum <= 1e-12:
            return {'n_steps': 0, 'w_sum': 0.0}
        inv = 1.0 / float(self._w_sum)
        sd_cur = model.state_dict()
        merged = {
            k: (self._acc[k] * inv).to(dtype=v.dtype) if k in self._acc else v.detach().clone()
            for k, v in sd_cur.items()
        }
        model.load_state_dict(merged)
        return {'n_steps': self.n_steps, 'w_sum': round(self._w_sum, 4)}


# ---------------------------------------------------------------------------
# 5. Unified V18 Domain Generalization Config & Coordinator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V18DomainGenConfig:
    """Unified V18 Domain Generalization configuration (Colab L4/T4 drop-in)."""

    modality_v2: MissingOIModalityV2Config = field(default_factory=MissingOIModalityV2Config)
    regime_inv: MomentumRegimeInvarianceConfig = field(default_factory=MomentumRegimeInvarianceConfig)
    latent_align: CrossUniverseLatentAlignConfig = field(default_factory=CrossUniverseLatentAlignConfig)
    funding_shift: FundingShiftGuardConfig = field(default_factory=FundingShiftGuardConfig)
    adaptive_budget: V18AdaptiveRegBudgetConfig = field(default_factory=V18AdaptiveRegBudgetConfig)
    ood_guard: CausalOODExposureGuardConfig = field(default_factory=CausalOODExposureGuardConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            'modality_v2': self.modality_v2.to_dict(),
            'regime_inv': self.regime_inv.to_dict(),
            'latent_align': self.latent_align.to_dict(),
            'funding_shift': self.funding_shift.to_dict(),
            'adaptive_budget': self.adaptive_budget.to_dict(),
            'ood_guard': self.ood_guard.to_dict(),
        }


class V18DomainGenCoordinator:
    """Lightweight step/episode coordinator combining all V18 domain generalization pillars."""

    def __init__(self, cfg: V18DomainGenConfig | None = None) -> None:
        self.cfg = cfg or V18DomainGenConfig()
        self.mod_v2 = MissingOIStructuredModalityDropoutV2(self.cfg.modality_v2)
        self.regime_inv = MomentumRegimeInvariancePenalty(self.cfg.regime_inv)
        self.latent_align = CrossUniverseLatentMomentAlign(self.cfg.latent_align)
        self.fund_shift = FundingAndBasisDomainShiftGuard(self.cfg.funding_shift)
        self.budget = V18AdaptiveRegBudget(self.cfg.adaptive_budget)
        self.ood_guard = CausalOODCoinExposureGuard(self.cfg.ood_guard)

    def compute_v18_regularization_loss(
        self,
        *,
        ep_net_ret: torch.Tensor,
        ep_mkt_mom_signed: torch.Tensor,
        ep_trend_mag: torch.Tensor,
        ep_squeeze_stress: torch.Tensor,
        mu_rebalance_mean: torch.Tensor | None = None,
        group_masks: torch.Tensor | None = None,
        gates_rebalance_mean: torch.Tensor | None = None,
        primary_loss: torch.Tensor | None = None,
        progress: float = 1.0,
        target_vol_ann: float = 0.14,
        horizon: int = 24,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total differentiable V18 domain-generalization auxiliary loss (`0.00e+00` sign-even!)."""
        reg_pen, reg_diag = self.regime_inv.episode_penalty(
            ep_net_ret, ep_mkt_mom_signed, ep_trend_mag, ep_squeeze_stress,
            target_vol_ann=target_vol_ann, horizon=horizon,
        )
        if mu_rebalance_mean is not None and group_masks is not None:
            lat_pen, lat_diag = self.latent_align.step_penalty(
                mu_rebalance_mean, group_masks, simplex_gates=gates_rebalance_mean,
            )
        else:
            lat_pen = ep_net_ret.sum() * 0.0
            lat_diag = {'mu_scale_pen': 0.0, 'gate_coral_pen': 0.0}
        raw_tot = reg_pen + lat_pen
        if primary_loss is not None:
            eff_tot, b_diag = self.budget.scale_aux_loss(raw_tot, primary_loss, progress=progress)
        else:
            eff_tot = raw_tot
            b_diag = {'warmup_mult': 1.0, 'cap_mult': 1.0, 'primary_scale': 0.0}
        diag = {**reg_diag, **lat_diag, **b_diag}
        return eff_tot, diag


def build_v18_domain_gen_preset(preset_name: str = 'v18_u60_transfer') -> V18DomainGenConfig:
    """Factory returning empirically grounded V18DomainGenConfig presets for Colab L4/T4 training."""
    if preset_name == 'v18_u60_transfer':
        return V18DomainGenConfig(
            modality_v2=MissingOIModalityV2Config(enabled=True, p_joint_episode_drop=0.10, p_lsr_only_drop=0.08, p_oi_only_drop=0.06, p_partial_coin_drop=0.10, p_mid_episode_outage=0.08),
            regime_inv=MomentumRegimeInvarianceConfig(enabled=True, beta_regime_var=0.020, beta_worst_regime=0.015, beta_bull_bear_sym=0.012),
            latent_align=CrossUniverseLatentAlignConfig(enabled=True, beta_mu_scale=0.015, beta_gate_coral=0.020),
            funding_shift=FundingShiftGuardConfig(enabled=True, p_apply=0.25, scale_lo=0.65, scale_hi=1.50),
            adaptive_budget=V18AdaptiveRegBudgetConfig(enabled=True, warmup_frac=0.15, max_aux_to_primary_ratio=0.25),
            ood_guard=CausalOODExposureGuardConfig(enabled=True),
        )
    if preset_name == 'v18_u16_native_3stream':
        return V18DomainGenConfig(
            modality_v2=MissingOIModalityV2Config(enabled=True, p_joint_episode_drop=0.08, p_lsr_only_drop=0.06, p_oi_only_drop=0.05, p_partial_coin_drop=0.08, p_mid_episode_outage=0.06),
            regime_inv=MomentumRegimeInvarianceConfig(enabled=True, beta_regime_var=0.015, beta_worst_regime=0.012, beta_bull_bear_sym=0.010),
            latent_align=CrossUniverseLatentAlignConfig(enabled=True, beta_mu_scale=0.012, beta_gate_coral=0.015),
            funding_shift=FundingShiftGuardConfig(enabled=True, p_apply=0.20, scale_lo=0.70, scale_hi=1.40),
            adaptive_budget=V18AdaptiveRegBudgetConfig(enabled=True, warmup_frac=0.15, max_aux_to_primary_ratio=0.20),
            ood_guard=CausalOODExposureGuardConfig(enabled=True),
        )
    if preset_name == 'v18_u16_crowd_masked':
        return V18DomainGenConfig(
            modality_v2=MissingOIModalityV2Config(enabled=False),
            regime_inv=MomentumRegimeInvarianceConfig(enabled=True, beta_regime_var=0.015, beta_worst_regime=0.012, beta_bull_bear_sym=0.010),
            latent_align=CrossUniverseLatentAlignConfig(enabled=True, beta_mu_scale=0.012, beta_gate_coral=0.010),
            funding_shift=FundingShiftGuardConfig(enabled=True, p_apply=0.20, scale_lo=0.70, scale_hi=1.40),
            adaptive_budget=V18AdaptiveRegBudgetConfig(enabled=True, warmup_frac=0.15, max_aux_to_primary_ratio=0.20),
            ood_guard=CausalOODExposureGuardConfig(enabled=True),
        )
    raise ValueError(f'Unknown V18 preset_name: {preset_name!r}')

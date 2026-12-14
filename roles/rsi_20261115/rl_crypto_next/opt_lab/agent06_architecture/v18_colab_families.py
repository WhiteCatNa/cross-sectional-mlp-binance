"""V18 4-Family Orthogonal Colab Deployment Specification (`Opt-16` Turnkey Portfolio).

Strictly isolated standalone module inside `opt_lab/agent06_architecture/`.
Zero edits to frozen `v17_arch.py`; Cloud Rule V4 compliant (`verify_v18_families_tiny` runs in `< 0.5s` on `B=2, L=8, N=6`).

Orthogonal 4-Pillar V18 Ensemble Design (All < 34k params = -48%..-66% vs V16!):
  - Fam0 (`V18_Grand4Stream_u60`):         u60 -> u16 transfer, all 4 isolated streams, cap_mom=0.45, 24h cadence
  - Fam1 (`V18_MomSealed_BasisNB_u16`):    u16-native, Momentum HARD-SEALED, pure Basis + NonBasis + Crowd, 24h cadence
  - Fam2 (`V18_CarrySealed_NBComp_u60`):   u60 -> u16 transfer, Carry HARD-SEALED, NonBasis-led compact d12 (cap_mom=0.35)
  - Fam3 (`V18_OISealed_Slow36h_u16`):     u16-native, Crowd/OI HARD-SEALED (100% outage-immune!), slow 36h cadence, g_max=0.45
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    V18ArchConfig,
    build_v18_actor,
    build_v18_critic,
    enforce_exact_fp32_v18,
)

# 12 fresh seeds strictly disjoint from V15, V16, and V17 seed pools!
SEEDS_V18_GPU: tuple[int, ...] = (
    18011, 18023, 18037, 18049, 18061, 18077,
    18089, 18103, 18119, 18131, 18143, 18169,
)


@dataclass(frozen=True)
class V18ColabFamilySpec:
    """Turnkey orthogonal family specification for V18 Colab L4/T4 multi-seed execution."""

    name: str
    use_60_transfer: bool
    d_stream: int = 16
    d_even: int = 40
    d_critic: int = 48
    d_temp: int = 12
    seq_len: int = 16
    price_mode: str = 'clean'
    carry_mode: str = 'full'
    cap_mom: float = 0.45
    hard_mask_mom: bool = False
    hard_mask_carry: bool = False
    hard_mask_nonbasis: bool = False
    hard_mask_crowd: bool = False
    rebalance_bars: int = 6
    horizon: int = 24
    inertia_g_max: float = 0.55
    w_ent_aux: float = 0.015
    w_orth_aux: float = 0.020
    tail_weight_critic: float = 1.35

    def to_arch_cfg(self) -> V18ArchConfig:
        return V18ArchConfig(
            odd_dim=67,
            even_dim=42,
            price_mode=self.price_mode,
            carry_mode=self.carry_mode,
            d_stream=self.d_stream,
            d_even=self.d_even,
            d_critic=self.d_critic,
            d_temp=self.d_temp,
            temp_max_len=self.seq_len,
            cap_mom=self.cap_mom,
            hard_mask_mom=self.hard_mask_mom,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_nonbasis=self.hard_mask_nonbasis,
            hard_mask_crowd=self.hard_mask_crowd,
            inertia_g_max=self.inertia_g_max,
            use_gram_schmidt_orth=not self.hard_mask_mom,
            use_temporal=True,
            use_inertial_head=True,
            inertial_mode='weight_space',
        )

    def to_dict(self) -> dict:
        return asdict(self)


V18_COLAB_FAMILIES: tuple[V18ColabFamilySpec, ...] = (
    V18ColabFamilySpec(
        name='Fam0_V18_Grand4Stream_u60',
        use_60_transfer=True,
        d_stream=16,
        d_even=40,
        d_critic=48,
        d_temp=12,
        cap_mom=0.45,
        rebalance_bars=6,
        horizon=24,
        inertia_g_max=0.55,
    ),
    V18ColabFamilySpec(
        name='Fam1_V18_MomSealed_BasisNB_u16',
        use_60_transfer=False,
        d_stream=16,
        d_even=40,
        d_critic=48,
        d_temp=12,
        carry_mode='basis_only',
        hard_mask_mom=True,
        rebalance_bars=6,
        horizon=24,
        inertia_g_max=0.50,
    ),
    V18ColabFamilySpec(
        name='Fam2_V18_CarrySealed_NBComp_u60',
        use_60_transfer=True,
        d_stream=12,
        d_even=32,
        d_critic=32,
        d_temp=8,
        cap_mom=0.35,
        hard_mask_carry=True,
        rebalance_bars=6,
        horizon=24,
        inertia_g_max=0.50,
    ),
    V18ColabFamilySpec(
        name='Fam3_V18_OISealed_Slow36h_u16',
        use_60_transfer=False,
        d_stream=16,
        d_even=40,
        d_critic=48,
        d_temp=12,
        carry_mode='basis_only',
        cap_mom=0.45,
        hard_mask_crowd=True,
        rebalance_bars=9,
        horizon=36,
        inertia_g_max=0.45,
    ),
)


def verify_v18_families_tiny() -> dict:
    """Tiny (<0.5s) verification of all 4 orthogonal V18 families (parity, hard-sealing, monotonicity, seed disjointness)."""
    t0 = time.perf_counter()
    enforce_exact_fp32_v18()
    torch.set_num_threads(2)

    from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import SEEDS_V15_GPU
    from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import SEEDS_V16_GPU
    from roles.rsi_20261115.rl_crypto_next.train_v17_gpu import SEEDS_V17_GPU

    assert len(SEEDS_V18_GPU) == len(set(SEEDS_V18_GPU)) == 12
    assert set(SEEDS_V18_GPU).isdisjoint(set(SEEDS_V15_GPU))
    assert set(SEEDS_V18_GPU).isdisjoint(set(SEEDS_V16_GPU))
    assert set(SEEDS_V18_GPU).isdisjoint(set(SEEDS_V17_GPU))

    g = torch.Generator().manual_seed(1815)
    B, L, N = 2, 8, 6
    seq_o = torch.randn((B, L, N, 67), generator=g) * 0.7
    seq_e = torch.rand((B, L, N, 42), generator=g) + 0.1
    seq_o[:, :, -1, :] = 0.0
    seq_e[:, :, -1, :] = 0.0
    seq_e[:, :, :-1, 33] = 1.0
    seq_e[:, :, -2, 33] = 0.0  # coin 4 missing OI

    fam_reports = []
    for spec in V18_COLAB_FAMILIES:
        torch.manual_seed(1815)
        acfg = spec.to_arch_cfg()
        actor = build_v18_actor(acfg, device='cpu').eval()
        critic = build_v18_critic(acfg, device='cpu').eval()
        a_p = sum(p.numel() for p in actor.parameters())
        c_p = sum(p.numel() for p in critic.parameters())
        assert a_p + c_p < 34500, (spec.name, a_p + c_p)

        with torch.no_grad():
            so, se = seq_o[:, -1], seq_e[:, -1]
            mp, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
            mn, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
            odd_err = float((mp + mn).abs().max().item())
            perm = torch.tensor([2, 5, 0, 4, 1, 3], dtype=torch.long)
            m_perm, _ = actor(so[:, perm], se[:, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
            perm_err = float((m_perm - mp[:, perm]).abs().max().item())

            qp, qn = critic(so, se), critic(-so, se)
            q_even = float((qp - qn).abs().max().item())
            min_gap = float((qp[:, 1:] - qp[:, :-1]).min().item())

            # Hard-sealed stream 0.00e+00 immunity proof (corrupt sealed channels with ±1e5 across ALL L bars!)
            seal_err = 0.0
            so_c, se_c = seq_o.clone(), seq_e.clone()
            if spec.hard_mask_mom:
                for ch in actor.layout.idx_mom:
                    so_c[:, :, :, ch] = 1e5
            if spec.hard_mask_carry:
                for ch in actor.layout.idx_carry:
                    so_c[:, :, :, ch] = -1e5
            if spec.hard_mask_crowd:
                for ch in actor.layout.idx_crowd:
                    so_c[:, :, :, ch] = 1e5
                for ch in actor.layout.idx_even_oi:
                    if ch != actor.layout.lsr_avail_even_idx:
                        se_c[:, :, :-1, ch] = 1e5  # live coins only
            if spec.hard_mask_mom or spec.hard_mask_carry or spec.hard_mask_crowd:
                m_c, _ = actor(so_c[:, -1], se_c[:, -1], seq_odd=so_c, seq_even=se_c)
                seal_err = float((mp - m_c).abs().max().item())

            assert odd_err == 0.0 and q_even == 0.0 and seal_err == 0.0
            assert perm_err < 1e-6 and min_gap >= 9.9e-5

        fam_reports.append({
            'name': spec.name,
            'use_60_transfer': spec.use_60_transfer,
            'rebalance_bars': spec.rebalance_bars,
            'horizon': spec.horizon,
            'actor_params': a_p,
            'critic_params': c_p,
            'total_params': a_p + c_p,
            'param_vs_v16_pct': round(100.0 * ((a_p + c_p) / 64992.0 - 1.0), 2),
            'odd_err': odd_err,
            'q_even_err': q_even,
            'perm_err': round(perm_err, 9),
            'hard_seal_1e5_err': seal_err,
            'min_q_gap': round(min_gap, 6),
        })

    return {
        'round': 15,
        'version': 'v18.7',
        'seeds_v18_disjoint_from_v15_v16_v17': True,
        'n_families': len(fam_reports),
        'families': fam_reports,
        'elapsed_sec': round(time.perf_counter() - t0, 3),
    }


if __name__ == '__main__':
    print(json.dumps(verify_v18_families_tiny(), indent=2))

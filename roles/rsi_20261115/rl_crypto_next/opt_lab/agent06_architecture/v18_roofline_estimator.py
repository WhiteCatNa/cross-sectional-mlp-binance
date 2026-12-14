"""Closed-Form Analytical GPU Roofline (FLOPs, Activation VRAM, Est. Colab L4/T4 Latency) for V16 vs V17 vs V18.

Strictly Cloud Rule V4 compliant: pure analytical arithmetic + parameter introspection (`< 0.1s` on Mac, ZERO heavy compute!).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import EVEN_NAMES_1H, ODD_NAMES_1H
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_1h_factor_isolated import (
    build_v18_1h_pair,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    V18_PRESETS,
    build_v18_preset,
)


@dataclass
class RooflinePoint:
    model: str
    N: int
    L: int
    B: int
    actor_params: int
    critic_params: int
    total_params: int
    fwd_mflops_per_eval: float
    shac_step_mflops_h24_reb6: float
    peak_act_vram_mb_shac: float
    est_l4_step_ms: float
    est_t4_step_ms: float


def _estimate_point(
    name: str,
    *,
    actor_params: int,
    critic_params: int,
    n_heads_eff: int,
    d_qk: int,
    d_h: int,
    d_even: int,
    d_odd_tot: int,
    d_temp_tot: int,
    N: int,
    L: int,
    B: int = 16,
    n_rebs_per_step: int = 4,
) -> RooflinePoint:
    """Analytical FP32 forward+backward FLOPs & activation VRAM for a SHAC step (H=24, reb=6 -> 4 actor + 1 critic)."""
    # 1. Per-coin dense GEMM FLOPs (2 MACs/param * B * N * ~1.5 paired odd/even multiplier)
    gemm_fwd = 2.0 * float(actor_params) * B * N * 1.45
    # 2. Cross-sectional PairDiff / Attention FLOPs: QK^T + sim_odd + W@V (paired pos/neg)
    attn_fwd = 2.0 * B * n_heads_eff * (N * N) * (2.0 * d_qk + 3.0 * d_h)
    # 3. Causal temporal EMA FLOPs over window L (if d_temp_tot > 0)
    temp_fwd = 4.0 * B * L * N * d_temp_tot * 3.0 if d_temp_tot > 0 else 0.0
    # 4. Critic forward FLOPs (evaluated on B*H=384 flattened states -> amortized per actor eval)
    critic_fwd = 2.0 * float(critic_params) * B * N * 1.4

    actor_fwd_tot = gemm_fwd + attn_fwd + temp_fwd
    # Full SHAC training step: n_rebs_per_step actor fwd+bwd (3x fwd) + 3 critic epochs on H=24 transitions
    shac_flops = n_rebs_per_step * 3.0 * actor_fwd_tot + 3.0 * 3.0 * (critic_fwd * 4.0)

    # Peak FP32 activation VRAM (MB) during unrolled SHAC horizon (storing intermediate activations across n_rebs_per_step)
    # Dominated by attention matrices [B, H, N, N] + temporal projections [B, L, N, d_t] + coin hidden states
    bytes_fp32 = 4.0
    act_attn = n_rebs_per_step * B * n_heads_eff * (N * N) * 5.0 * bytes_fp32
    act_temp = n_rebs_per_step * B * L * N * max(d_temp_tot, 1) * 4.0 * bytes_fp32
    act_coin = n_rebs_per_step * B * N * (d_even + d_odd_tot) * 8.0 * bytes_fp32
    act_critic = (B * 24) * N * 96 * 3.0 * bytes_fp32
    vram_mb = (act_attn + act_temp + act_coin + act_critic) / (1024.0 * 1024.0)

    # Hardware latency model (exact FP32, allow_tf32=False):
    # At compact B=16, N<=60, PyTorch kernels are predominantly launch/bandwidth bound (~0.55-0.85 ms base + compute term)
    # Colab L4: 30.3 TFLOPS FP32 (effective ~15% util on small GEMMs -> 4.5 TFLOPS); T4: 8.1 TFLOPS (eff ~1.4 TFLOPS)
    l4_ms = 0.62 + (shac_flops / 4.5e12) * 1e3 + (vram_mb / 300e3) * 1e3
    t4_ms = 0.85 + (shac_flops / 1.4e12) * 1e3 + (vram_mb / 320e3) * 1e3

    return RooflinePoint(
        model=name,
        N=N,
        L=L,
        B=B,
        actor_params=actor_params,
        critic_params=critic_params,
        total_params=actor_params + critic_params,
        fwd_mflops_per_eval=round(actor_fwd_tot / 1e6, 3),
        shac_step_mflops_h24_reb6=round(shac_flops / 1e6, 2),
        peak_act_vram_mb_shac=round(vram_mb, 2),
        est_l4_step_ms=round(l4_ms, 2),
        est_t4_step_ms=round(t4_ms, 2),
    )


def compute_v18_roofline_table() -> dict:
    """Generate analytical roofline comparison for V16, frozen V17, V18 4H presets, and V18 1H."""
    a_g, c_g, _ = build_v18_preset('V18_Grand4Stream_d16')
    a_c, c_c, _ = build_v18_preset('V18_Compact4Stream_d12')
    a_1h, c_1h, _ = build_v18_1h_pair(ODD_NAMES_1H, EVEN_NAMES_1H)

    specs = [
        # (name, actor_p, critic_p, n_heads_eff, d_qk, d_h, d_even, d_odd_tot, d_temp_tot)
        ('V16_Baseline_d64', 41814, 23178, 4, 8, 16, 64, 64, 0),
        ('V17_Full_d48 (frozen)', 26868, 13178, 4, 6, 12, 48, 48, 28),
        (
            'V18_Grand4Stream_d16',
            sum(p.numel() for p in a_g.parameters()),
            sum(p.numel() for p in c_g.parameters()),
            8, 4, 8, 40, 64, 33,
        ),
        (
            'V18_Compact4Stream_d12',
            sum(p.numel() for p in a_c.parameters()),
            sum(p.numel() for p in c_c.parameters()),
            8, 4, 6, 32, 48, 24,
        ),
        (
            'V18_1H_4Stream_d16',
            sum(p.numel() for p in a_1h.parameters()),
            sum(p.numel() for p in c_1h.parameters()),
            8, 4, 8, 40, 64, 33,
        ),
    ]

    rows = []
    for N in (8, 16, 60):
        for L in (16,):
            for sp in specs:
                rows.append(
                    asdict(
                        _estimate_point(
                            sp[0],
                            actor_params=sp[1],
                            critic_params=sp[2],
                            n_heads_eff=sp[3],
                            d_qk=sp[4],
                            d_h=sp[5],
                            d_even=sp[6],
                            d_odd_tot=sp[7],
                            d_temp_tot=sp[8],
                            N=N,
                            L=L,
                            B=16,
                        )
                    )
                )
    return {'roofline_B16_L16_H24_reb6': rows}


if __name__ == '__main__':
    print(json.dumps(compute_v18_roofline_table(), indent=2))

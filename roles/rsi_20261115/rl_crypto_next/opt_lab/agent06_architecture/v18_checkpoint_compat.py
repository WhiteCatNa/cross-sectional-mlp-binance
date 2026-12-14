"""V18 Safe Checkpoint Serialization (`weights_only=True` Compatible) & Bit-Exact Replay Verifier.

Strictly isolated standalone module inside `opt_lab/agent06_architecture/`.
Zero edits to frozen `v17_arch.py`; Cloud Rule V4 compliant (`< 0.5s` tiny verification on Mac).
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import asdict

import torch

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import EVEN_NAMES_1H, ODD_NAMES_1H
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_1h_factor_isolated import (
    build_v18_1h_pair,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    FactorIsolatedV18Actor,
    MonotoneQuantileCriticV18,
    V18ArchConfig,
    V18StreamLayout,
    build_v18_preset,
    enforce_exact_fp32_v18,
)


def compute_v18_weights_sha256(actor: FactorIsolatedV18Actor, critic: MonotoneQuantileCriticV18) -> str:
    """Deterministic SHA-256 fingerprint over sorted FP32 parameter tensors (for strict Colab->Audit replay)."""
    h = hashlib.sha256()
    for prefix, mod in (('actor.', actor), ('critic.', critic)):
        for k, v in sorted(mod.state_dict().items()):
            h.update((prefix + k).encode('utf-8'))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pack_v18_checkpoint(
    actor: FactorIsolatedV18Actor,
    critic: MonotoneQuantileCriticV18,
    *,
    extra_meta: dict | None = None,
) -> dict:
    """Pack pure-primitive + Tensor checkpoint dict compatible with `torch.load(..., weights_only=True)`."""
    layout_dict = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in asdict(actor.layout).items()
    }
    return {
        'arch_version': 'v18.9',
        'cfg': actor.cfg.to_dict(),
        'layout': layout_dict,
        'actor_state_dict': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
        'critic_state_dict': {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()},
        'weights_sha256': compute_v18_weights_sha256(actor, critic),
        'extra_meta': dict(extra_meta) if extra_meta is not None else {},
    }


def unpack_v18_checkpoint(
    payload: dict,
    *,
    device: torch.device | str = 'cpu',
    verify_sha256: bool = True,
) -> tuple[FactorIsolatedV18Actor, MonotoneQuantileCriticV18, V18ArchConfig]:
    """Reconstruct exact 4H or 1H V18 Actor & Monotone Critic from checkpoint payload without external metadata."""
    enforce_exact_fp32_v18()
    cfg = V18ArchConfig(**payload['cfg'])
    ld = payload['layout']
    layout = V18StreamLayout(
        odd_dim=int(ld['odd_dim']),
        even_dim=int(ld['even_dim']),
        idx_mom=tuple(int(x) for x in ld['idx_mom']),
        idx_carry=tuple(int(x) for x in ld['idx_carry']),
        idx_nonbasis=tuple(int(x) for x in ld['idx_nonbasis']),
        idx_crowd=tuple(int(x) for x in ld['idx_crowd']),
        idx_xs_even=tuple(int(x) for x in ld['idx_xs_even']),
        idx_even_oi=tuple(int(x) for x in ld['idx_even_oi']),
        idx_even_carry=tuple(int(x) for x in ld['idx_even_carry']),
        lsr_avail_even_idx=int(ld['lsr_avail_even_idx']) if ld['lsr_avail_even_idx'] is not None else None,
        port_w_prev_idx=int(ld['port_w_prev_idx']),
        port_dw_prev_idx=int(ld['port_dw_prev_idx']),
        port_even_start=int(ld['port_even_start']),
        port_even_end=int(ld['port_even_end']),
        align_odd_indices=tuple(int(x) for x in ld['align_odd_indices']),
    )
    layout.validate_disjoint()

    actor = FactorIsolatedV18Actor(cfg=cfg, layout=layout).to(device)
    critic = MonotoneQuantileCriticV18(
        layout=layout,
        d_critic=cfg.d_critic,
        d_odd_sub=max(16, cfg.d_critic // 2),
        n_quantiles=cfg.n_quantiles,
        mono_eps=cfg.mono_eps,
    ).to(device)
    actor.load_state_dict(payload['actor_state_dict'], strict=True)
    critic.load_state_dict(payload['critic_state_dict'], strict=True)
    if verify_sha256 and 'weights_sha256' in payload:
        got_sha = compute_v18_weights_sha256(actor, critic)
        if got_sha != payload['weights_sha256']:
            raise ValueError(f'V18 checkpoint SHA-256 mismatch: expected {payload["weights_sha256"]}, got {got_sha}')
    return actor, critic, cfg


def verify_checkpoint_roundtrip_tiny() -> dict:
    """Tiny (<0.5s) `weights_only=True` BytesIO round-trip & bit-exact determinism proof across 4H & 1H V18."""
    t0 = time.perf_counter()
    enforce_exact_fp32_v18()
    torch.set_num_threads(2)

    cases = [
        ('V18_Grand4Stream_d16', lambda: build_v18_preset('V18_Grand4Stream_d16', device='cpu')[:2]),
        ('V18_Compact4Stream_d12', lambda: build_v18_preset('V18_Compact4Stream_d12', device='cpu')[:2]),
        ('V18_1H_4Stream_d16', lambda: build_v18_1h_pair(ODD_NAMES_1H, EVEN_NAMES_1H, device='cpu')[:2]),
    ]

    rows = []
    for name, factory in cases:
        torch.manual_seed(1899)
        actor, critic = factory()
        actor.eval()
        critic.eval()

        g = torch.Generator().manual_seed(1899)
        seq_o = torch.randn((2, 8, 6, actor.odd_dim), generator=g) * 0.7
        seq_e = torch.rand((2, 8, 6, actor.even_dim), generator=g) + 0.1
        seq_o[:, :, -1, :] = 0.0
        seq_e[:, :, -1, :] = 0.0

        with torch.no_grad():
            mu1, _ = actor(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
            q1 = critic(seq_o[:, -1], seq_e[:, -1])

        buf = io.BytesIO()
        payload = pack_v18_checkpoint(actor, critic, extra_meta={'preset': name})
        torch.save(payload, buf)
        size_kb = round(buf.tell() / 1024.0, 2)
        buf.seek(0)
        reloaded = torch.load(buf, map_location='cpu', weights_only=True)
        actor2, critic2, _ = unpack_v18_checkpoint(reloaded, device='cpu', verify_sha256=True)
        actor2.eval()
        critic2.eval()

        with torch.no_grad():
            mu2, _ = actor2(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
            q2 = critic2(seq_o[:, -1], seq_e[:, -1])
            mu_err = float((mu1 - mu2).abs().max().item())
            q_err = float((q1 - q2).abs().max().item())
            assert mu_err == 0.0 and q_err == 0.0, (name, mu_err, q_err)

        rows.append({
            'model': name,
            'ckpt_size_kb': size_kb,
            'weights_only_safe': True,
            'sha256_prefix': payload['weights_sha256'][:16],
            'actor_roundtrip_err': mu_err,
            'critic_roundtrip_err': q_err,
        })

    return {
        'round': 17,
        'version': 'v18.9',
        'results': rows,
        'elapsed_sec': round(time.perf_counter() - t0, 3),
    }


if __name__ == '__main__':
    print(json.dumps(verify_checkpoint_roundtrip_tiny(), indent=2))

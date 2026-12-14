"""Tiny synthetic unit tests (< 1s, Mac-safe under Cloud Rule V4) for `v18_torch_exec_loss.py`."""
from __future__ import annotations

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
    reconstruct_causal_quote_vol_from_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_torch_exec_loss import (
    DifferentiableV18SoftThrottle,
    LOCKED_V18_TORCH_25M_CFG,
    V18TorchExecFrictionConfig,
    compute_v18_scale_adaptive_exec_cost_torch,
    compute_v18_scale_adaptive_limits_torch,
    reconstruct_causal_qvol_torch,
)


def _enforce_cpu_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def test_reconstruct_qvol_torch_numpy_parity_and_invariants():
    """Verify exact NumPy/Torch parity, 0.00e+00 coin-perm, and 0.00e+00 prefix causality on tiny synthetic tensors."""
    _enforce_cpu_fp32()
    rng = np.random.default_rng(20260821)
    T, N, C = 16, 8, 24
    x_even_np = rng.uniform(-0.95, 0.95, size=(T, N, C)).astype(np.float32)
    alive_np = np.ones((T, N), dtype=bool)
    alive_np[12:, 7] = False

    qv_np = reconstruct_causal_quote_vol_from_bundle(x_even_np, alive_np)
    qv_th = reconstruct_causal_qvol_torch(torch.from_numpy(x_even_np), torch.from_numpy(alive_np))
    rel_err = float(np.max(np.abs(qv_np - qv_th.numpy()) / np.maximum(qv_np, 1.0)))
    assert rel_err < 1e-5
    assert float(qv_th[12:, 7].abs().max().item()) == 0.0

    # Exact 0.00e+00 coin-permutation equivariance
    perm = torch.tensor([5, 1, 7, 0, 4, 2, 6, 3], dtype=torch.long)
    inv = torch.argsort(perm)
    qv_p = reconstruct_causal_qvol_torch(
        torch.from_numpy(x_even_np)[:, perm, :],
        torch.from_numpy(alive_np)[:, perm],
    )
    assert float((qv_th - qv_p[:, inv]).abs().max().item()) == 0.0

    # Exact 0.00e+00 prefix causality
    x_fut = x_even_np.copy()
    x_fut[8:] = -0.99
    qv_fut = reconstruct_causal_qvol_torch(torch.from_numpy(x_fut), torch.from_numpy(alive_np))
    assert float((qv_th[:8] - qv_fut[:8]).abs().max().item()) == 0.0


def test_v18_torch_exec_cost_odd_grad_perm_exact_and_zero_dw_finite():
    """Verify 0.00e+00 sign-EVEN cost, 0.00e+00 sign-ODD grad, 0.00e+00 coin-perm, and finite grad at dw == 0."""
    _enforce_cpu_fp32()
    g = torch.Generator().manual_seed(20260822)
    B, T, N = 3, 10, 8
    w_prev = (torch.randn((B, T, N), generator=g) * 0.05).clamp(-0.15, 0.15)
    w_exec = (w_prev + torch.randn((B, T, N), generator=g) * 0.04).clamp(-0.18, 0.18)
    # Inject exact dw == 0 slice to prove zero NaN/Inf gradient at zero turnover!
    w_exec[:, 0, :] = w_prev[:, 0, :]
    vol_ref = torch.full((B, T, N), 0.025)
    alive = torch.ones((B, T, N), dtype=torch.bool)
    alive[:, 7:, 6] = False
    base_liq = torch.tensor([200e6, 120e6, 15e6, 4e6, 2e6, 1.2e6, 0.6e6, 0.4e6], dtype=torch.float32)
    qvol = base_liq.view(1, 1, N).expand(B, T, N).clone()

    # Forward + backward on (+w, +w_prev)
    w_a = w_exec.clone().detach().requires_grad_(True)
    res_a = compute_v18_scale_adaptive_exec_cost_torch(w_a, w_prev, vol_ref, alive, quote_vol=qvol, cfg=LOCKED_V18_TORCH_25M_CFG)
    res_a['total_cost'].sum().backward()
    grad_a = w_a.grad.detach().clone()
    assert torch.isfinite(grad_a).all()
    # At exact dw == 0, gradient must be exact 0.0 (smooth Charbonnier symmetry!)
    assert float(grad_a[:, 0, :].abs().max().item()) == 0.0

    # Forward + backward on (-w, -w_prev): EVEN cost & exact 0.00e+00 ODD gradient!
    w_f = (-w_exec).clone().detach().requires_grad_(True)
    res_f = compute_v18_scale_adaptive_exec_cost_torch(w_f, -w_prev, vol_ref, alive, quote_vol=qvol, cfg=LOCKED_V18_TORCH_25M_CFG)
    res_f['total_cost'].sum().backward()
    grad_f = w_f.grad.detach().clone()
    assert float((res_a['total_cost'] - res_f['total_cost']).abs().max().item()) == 0.0
    assert float((grad_a + grad_f).abs().max().item()) == 0.0

    # Exact 0.00e+00 coin-permutation invariance in BOTH forward & backward!
    perm = torch.tensor([6, 2, 7, 0, 5, 1, 4, 3], dtype=torch.long)
    inv = torch.argsort(perm)
    w_p = w_exec[:, :, perm].clone().detach().requires_grad_(True)
    res_p = compute_v18_scale_adaptive_exec_cost_torch(
        w_p, w_prev[:, :, perm], vol_ref[:, :, perm], alive[:, :, perm], quote_vol=qvol[:, :, perm], cfg=LOCKED_V18_TORCH_25M_CFG
    )
    res_p['total_cost'].sum().backward()
    assert float((res_a['total_cost'] - res_p['total_cost']).abs().max().item()) == 0.0
    assert float((grad_a - w_p.grad[:, :, inv]).abs().max().item()) == 0.0

    # Microstructure realism: equal dw on thin alt ($0.4M) MUST have strictly higher marginal impact grad than BTC ($200M)
    w_eq = torch.full((1, N), 0.04, requires_grad=True)
    w_z = torch.zeros((1, N))
    res_eq = compute_v18_scale_adaptive_exec_cost_torch(
        w_eq, w_z, torch.full((1, N), 0.025), torch.ones((1, N), dtype=torch.bool),
        quote_vol=base_liq.view(1, N), cfg=LOCKED_V18_TORCH_25M_CFG,
    )
    res_eq['ac_impact_cost'].sum().backward()
    g_eq = w_eq.grad.detach()[0]
    assert float(g_eq[7]) > float(g_eq[0]) * 15.0  # sqrt(200M / 0.4M) = 22.36x higher marginal AC cost!


def test_differentiable_v18_soft_throttle_odd_perm_and_scale_adaptive_bound():
    """Verify DifferentiableV18SoftThrottle preserves 0.00e+00 sign-odd, 0.00e+00 coin-perm, and |dw| <= lim_soft."""
    _enforce_cpu_fp32()
    g = torch.Generator().manual_seed(20260823)
    B, N = 4, 8
    w_prev = (torch.randn((B, N), generator=g) * 0.04).clamp(-0.12, 0.12)
    w_tgt = (torch.randn((B, N), generator=g) * 0.12).clamp(-0.18, 0.18)
    alive = torch.ones((B, N), dtype=torch.bool)
    alive[2, 7] = False
    vol_ref = torch.full((B, N), 0.03)
    base_liq = torch.tensor([200e6, 100e6, 10e6, 3e6, 1.5e6, 1.0e6, 0.5e6, 0.3e6], dtype=torch.float32)
    qvol = base_liq.view(1, N).expand(B, N).clone()

    layer = DifferentiableV18SoftThrottle(V18TorchExecFrictionConfig(target_aum_usd=25e6))
    wt_a = w_tgt.clone().detach().requires_grad_(True)
    out_a = layer(wt_a, w_prev, alive, vol_ref, quote_vol=qvol)
    (out_a ** 2).sum().backward()
    grad_a = wt_a.grad.detach().clone()
    assert torch.isfinite(grad_a).all() and float(grad_a.abs().max().item()) > 1e-4

    # Exact 0.00e+00 sign-odd forward & backward!
    wt_f = (-w_tgt).clone().detach().requires_grad_(True)
    out_f = layer(wt_f, -w_prev, alive, vol_ref, quote_vol=qvol)
    (out_f ** 2).sum().backward()
    assert float((out_a + out_f).abs().max().item()) == 0.0
    assert float((grad_a + wt_f.grad).abs().max().item()) == 0.0

    # Exact 0.00e+00 coin-permutation equivariance!
    perm = torch.tensor([4, 7, 1, 5, 0, 6, 2, 3], dtype=torch.long)
    inv = torch.argsort(perm)
    out_p = layer(w_tgt[:, perm], w_prev[:, perm], alive[:, perm], vol_ref[:, perm], quote_vol=qvol[:, perm])
    assert float((out_a - out_p[:, inv]).abs().max().item()) == 0.0

    # Strict step bound: |out - w_prev| <= lim_soft <= lim_hard everywhere on alive coins!
    g_ref = torch.maximum(
        (w_tgt.abs() * alive.float()).sum(dim=-1),
        (w_prev.abs() * alive.float()).sum(dim=-1),
    ).clamp(min=0.10)
    lim_soft, lim_hard = compute_v18_scale_adaptive_limits_torch(qvol, alive, g_ref=g_ref, cfg=layer.cfg)
    step = ((out_a.detach() - w_prev) * alive.float()).abs()
    assert float((step - lim_soft).max().item()) <= 1e-6
    assert float((step - lim_hard).max().item()) <= 1e-6

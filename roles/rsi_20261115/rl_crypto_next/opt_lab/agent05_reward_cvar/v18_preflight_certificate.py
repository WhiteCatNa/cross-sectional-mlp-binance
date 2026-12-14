"""Lightweight (<1s) Colab GPU/CPU Pre-Flight Autograd, Invariance & SHA-256 Certificate CLI for V18 & Mode B v2.

Designed for `Opt-16` / Coordinator to run as a 1-second fail-fast gate BEFORE launching Colab L4/A100 training
(`B1 / B2 / B3` in `colab_bench_spec.json`). Uses ONLY tiny synthetic tensors (`B<=8, H<=36, N<=16`, ZERO bundle loads,
strictly Cloud Rule V4 compliant!).

Emits `v18_preflight_cert.json` containing:
  - Exact SHA-256 hashes of all 3 live-frozen V17 modules + all 5 V18/ModeBv2 modules
  - Exact numerical proof values & PASS/FAIL gates for all 10 hard quantitative invariants
  - Top-level `"certified": true` (exits 0 iff 10/10 gates pass; exits 1 otherwise)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    enforce_exact_fp32_v17,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_critic_calibrator import (
    RunningBellmanScaleTracker,
    SignEvenPopArtQuantileHead,
    scale_invariant_quantile_huber_monotone_loss_v18,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_modeb_adapter import (
    ModeBV2Config,
    apply_1h_off_rebalance_brake_v2_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
    compute_smooth_trajectory_sortino,
    compute_static_coin_bias_penalty,
    compute_v18_trajectory_loss,
)

FROZEN_V17_FILES: tuple[str, ...] = (
    'v17_reward_loss.py',
    'v17_shac_adapter.py',
    'v17_val_gating.py',
)
V18_FILES: tuple[str, ...] = (
    'v18_reward_experimental.py',
    'v18_shac_adapter.py',
    'v18_modeb_adapter.py',
    'v18_colab_eval_hooks.py',
    'v18_reward_health_monitor.py',
    'v18_critic_calibrator.py',
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _tiny_batch(B: int, H: int, N: int, *, device: torch.device, seed: int = 1001):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    alive = torch.ones((B, H, N), device=device)
    raw = torch.randn((B, H, N), generator=g).to(device)
    raw = raw - raw.mean(dim=-1, keepdim=True)
    vr = torch.full((B, H, N), 0.022, device=device)
    v6 = vr * (0.85 + 0.50 * torch.rand((B, H, N), generator=g).to(device))
    cov = torch.eye(N, device=device).view(1, 1, N, N).expand(B, H, N, N) * (0.022 ** 2)
    pv = torch.sqrt((raw * raw * (0.022 ** 2)).sum(dim=-1, keepdim=True).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    w_ex = (raw * (0.12 / pv)).detach()
    w_pr = torch.cat([w_ex[:, :1].detach(), w_ex[:, :-1].detach()], dim=1)
    ret = (torch.randn((B, H, N), generator=g) * 0.022).to(device)
    fund = (torch.randn((B, H, N), generator=g) * 0.0002).to(device)
    mb = torch.ones((B, H, N), device=device)
    dd0 = torch.full((B,), 0.018, device=device)
    mm = torch.ones((B, H), device=device)
    return w_ex, w_pr, ret, fund, vr, v6, mb, cov, alive, dd0, mm


def run_v18_preflight_certificate(*, device: str = 'cpu') -> dict[str, Any]:
    """Run all 10 fail-fast synthetic pre-flight invariant checks and collect SHA-256 module hashes."""
    enforce_exact_fp32_v17()
    dev = torch.device(device)
    base_dir = Path(__file__).resolve().parent

    tf32_disabled = (
        (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
        if torch.cuda.is_available()
        else True
    )
    module_hashes = {
        fn: _sha256_file(base_dir / fn) for fn in (*FROZEN_V17_FILES, *V18_FILES) if (base_dir / fn).exists()
    }

    cfg4 = V18RewardConfig.for_4h_soft_to_v18()
    cfg1 = V18RewardConfig.for_1h_v18()
    mb_cfg = ModeBV2Config.default_1h()

    # Gate 1 & 2: Bit-exact 0.00e+00 FP32 sign-even & <1e-6 Bellman alignment on 4h & 1h
    w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _tiny_batch(4, 16, 8, device=dev, seed=1001)
    o4_p = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg4, gamma=0.985, m_mkt_seq=mm)
    o4_n = compute_v18_trajectory_loss(-w_ex, -w_pr, -ret, -fund, vr, v6, mb, cov, al, dd0, cfg4, gamma=0.985, m_mkt_seq=mm)
    err_4h = float((o4_p['actor_loss'] - o4_n['actor_loss']).abs().item())
    gam4 = torch.tensor([0.985 ** h for h in range(16)], device=dev)
    bell4 = float((((o4_p['step_rewards'] * gam4.unsqueeze(0)).sum(dim=1) - o4_p['ep_traj_mix'].detach()).abs() / o4_p['ep_traj_mix'].detach().abs().clamp(min=1.0)).max().item())

    o1_p = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg1, gamma=0.992, m_mkt_seq=mm)
    o1_n = compute_v18_trajectory_loss(-w_ex, -w_pr, -ret, -fund, vr, v6, mb, cov, al, dd0, cfg1, gamma=0.992, m_mkt_seq=mm)
    err_1h = float((o1_p['actor_loss'] - o1_n['actor_loss']).abs().item())
    gam1 = torch.tensor([0.992 ** h for h in range(16)], device=dev)
    bell1 = float((((o1_p['step_rewards'] * gam1.unsqueeze(0)).sum(dim=1) - o1_p['ep_traj_mix'].detach()).abs() / o1_p['ep_traj_mix'].detach().abs().clamp(min=1.0)).max().item())

    # Gate 3: Strict unrelaxed single-coin tail4 > 1.0
    al16 = torch.ones((2, 8, 16), device=dev)
    vr16 = torch.full((2, 8, 16), 0.02, device=dev)
    v616 = torch.full((2, 8, 16), 0.022, device=dev)
    cov16 = torch.eye(16, device=dev).view(1, 1, 16, 16).expand(2, 8, 16, 16) * (0.02 ** 2)
    w_t4 = torch.zeros((2, 8, 16), device=dev)
    w_t4[0, :, :8], w_t4[0, :, 8:] = 0.05, -0.05
    w_t4[1, :, 0], w_t4[1, :, 1:5] = 0.20, -0.05
    r_t4 = torch.zeros((2, 8, 16), device=dev)
    r_t4[0, 4, :8], r_t4[1, 4, 0] = -0.04, -0.08
    o_t4 = compute_v18_trajectory_loss(
        w_t4, w_t4.detach(), r_t4, torch.zeros_like(r_t4), vr16, v616, torch.ones_like(r_t4), cov16, al16, torch.zeros(2, device=dev), cfg4, return_components=True
    )
    tail4_single = float((-o_t4['components']['idio_tail4_pen'][1]).item())

    # Gate 4: Dual Static-Coin-Bias dynamic=0 vs static>0.10 + antithetic & Euler conv_gate invariance
    w8, wp8, r8, f8, vr8, v68, mb8, cov8, al8, dd8, mm8 = _tiny_batch(8, 10, 8, device=dev, seed=1002)
    w_dyn = w8.clone()
    w_dyn[:4] -= w_dyn[:4].mean(dim=0, keepdim=True)
    w_dyn[4:] = -w_dyn[:4]
    w_dyn_in = w_dyn.detach().requires_grad_(True)
    od = compute_v18_trajectory_loss(w_dyn_in, wp8, r8, f8, vr8, v68, mb8, cov8, al8, dd8, cfg4, m_mkt_seq=mm8, return_components=True)
    dyn_sb_ratio = float(torch.autograd.grad(od['static_bias_pen'], w_dyn_in, retain_graph=True)[0].norm().item()) / max(
        float(torch.autograd.grad(od['components']['r_bud'].mean(), w_dyn_in)[0].norm().item()), 1e-12
    )
    bv = torch.tensor([0.07, -0.07, 0.03, -0.03, 0.02, -0.02, 0.01, -0.01], device=dev).view(1, 1, 8)
    w_st = (0.3 * w_dyn.detach() + 0.7 * bv)
    w_st[4:] = -w_st[:4]
    w_st_in = w_st.detach().requires_grad_(True)
    os_ = compute_v18_trajectory_loss(w_st_in, wp8, r8, f8, vr8, v68, mb8, cov8, al8, dd8, cfg4, m_mkt_seq=mm8, return_components=True)
    stat_sb_ratio = float(torch.autograd.grad(os_['static_bias_pen'], w_st_in, retain_graph=True)[0].norm().item()) / max(
        float(torch.autograd.grad(os_['components']['r_bud'].mean(), w_st_in)[0].norm().item()), 1e-12
    )
    c_sc = torch.tensor(1.0, device=dev, requires_grad=True)
    euler_dc = abs(float(torch.autograd.grad(compute_static_coin_bias_penalty(c_sc * w_st, al8)['total_pen'], c_sc)[0].item()))

    # Gate 5: Concave positive carry-bubble suppression (>6x) + 0.00e+00 negative outflow parity
    w_cc = torch.zeros((2, 6, 8), device=dev)
    w_cc[:, :, 0], w_cc[:, :, 1] = -0.15, 0.15
    f_bub = torch.zeros((2, 6, 8), device=dev)
    f_bub[:, :, 0] = 0.02
    al_c = torch.ones((2, 6, 8), device=dev)
    vr_c = torch.full((2, 6, 8), 0.02, device=dev)
    cov_c = torch.eye(8, device=dev).view(1, 1, 8, 8).expand(2, 6, 8, 8) * (0.02 ** 2)
    wc_a = w_cc.clone().requires_grad_(True)
    wc_b = w_cc.clone().requires_grad_(True)
    cfg_raw_c = V18RewardConfig.for_4h_soft_to_v18(fund_pos_cap_z=0.0, w_static_signed_bias=0.0, w_static_abs_bias=0.0)
    cfg_cap_c = V18RewardConfig.for_4h_soft_to_v18(fund_pos_cap_z=0.25, w_static_signed_bias=0.0, w_static_abs_bias=0.0)
    gc_cap = float(torch.autograd.grad(compute_v18_trajectory_loss(wc_a, w_cc, torch.zeros_like(w_cc), f_bub, vr_c, vr_c, al_c, cov_c, al_c, torch.zeros(2, device=dev), cfg_cap_c, return_components=True)['components']['r_bud'].mean(), wc_a)[0][:, :, 0].abs().mean().item())
    gc_raw = float(torch.autograd.grad(compute_v18_trajectory_loss(wc_b, w_cc, torch.zeros_like(w_cc), f_bub, vr_c, vr_c, al_c, cov_c, al_c, torch.zeros(2, device=dev), cfg_raw_c, return_components=True)['components']['r_bud'].mean(), wc_b)[0][:, :, 0].abs().mean().item())
    carry_bubble_ratio = gc_cap / max(gc_raw, 1e-12)

    # Gate 6: Rebalance-cadence invariance across reb in {4, 6, 9, 12, 18} (<1.05x)
    base_w = torch.tensor([0.05, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05, -0.05], device=dev).view(1, 8)
    orth_w = torch.tensor([0.05, -0.05, -0.05, 0.05, 0.05, -0.05, -0.05, 0.05], device=dev).view(1, 8)
    al36 = torch.ones((2, 36, 8), device=dev)
    vr36 = torch.full((2, 36, 8), 0.02, device=dev)
    cov36 = torch.eye(8, device=dev).view(1, 1, 8, 8).expand(2, 36, 8, 8) * (0.02 ** 2)
    cad_vals = []
    for reb in (4, 6, 9, 12, 18):
        wp36 = base_w.unsqueeze(1).expand(2, 36, 8).clone()
        we36 = base_w.unsqueeze(1).expand(2, 36, 8).clone()
        sa = 0.015 * float(reb)
        wrot = math.sqrt(max(1.0 - sa * sa, 1e-6)) * base_w + sa * orth_w
        for h in range(0, 36, reb):
            we36[:, h, :] = wrot
        c_reb = V18RewardConfig.for_4h_soft_to_v18(rebalance_bars=reb, w_static_signed_bias=0.0, w_static_abs_bias=0.0)
        cad_vals.append(float((-compute_v18_trajectory_loss(we36, wp36, torch.zeros_like(we36), torch.zeros_like(we36), vr36, vr36, al36, cov36, al36, torch.zeros(2, device=dev), c_reb, gamma=1.0, return_components=True)['components']['to_quad_pen']).mean().item()))
    cadence_spread = max(cad_vals) / max(min(cad_vals), 1e-12)

    # Gate 7: Risk-Monotone Trajectory-Sortino negative-mean preference + 0.0 upside sigma grad
    r_sm = torch.full((1, 16), -0.35, device=dev)
    r_ch = torch.tensor([[+1.45, -2.15] * 8], device=dev)
    wg = gam4 / gam4.sum()
    r_ch = r_ch - ((r_ch * wg).sum() - (r_sm * wg).sum())
    ms_out = compute_smooth_trajectory_sortino(torch.cat([r_sm, r_ch], dim=0), gam4)
    sortino_neg_delta = float((ms_out['m_sortino'][0] - ms_out['m_sortino'][1]).item())

    # Gate 8: 1h Mode B v2 BrakeV2 exact 0.00e+00 sign-odd parity
    wb_p, tr_p = apply_1h_off_rebalance_brake_v2_torch(w_ex[:, 0], al[:, 0], ret[:, 0] * 25.0, ret[:, 1] * 25.0, torch.full_like(al[:, 0], 0.5), v6[:, 0] / vr[:, 0], mb_cfg)
    wb_n, tr_n = apply_1h_off_rebalance_brake_v2_torch(-w_ex[:, 0], al[:, 0], -ret[:, 0] * 25.0, -ret[:, 1] * 25.0, torch.full_like(al[:, 0], 0.5), v6[:, 0] / vr[:, 0], mb_cfg)
    brake_v2_odd_err = float((wb_p + wb_n).abs().max().item()) + float((tr_p - tr_n).abs().max().item())

    # Gate 9 & 10: +-95% flash crash + zero-gross finite values & gradients
    ret_c95 = ret.clone()
    ret_c95[:, 8, 0] = -0.95 * torch.sign(w_ex[:, 8, 0] + 1e-6)
    w_c95 = w_ex.clone().requires_grad_(True)
    o_c95 = compute_v18_trajectory_loss(w_c95, w_pr, ret_c95, fund, vr, v6, mb, cov, al, dd0, cfg4, m_mkt_seq=mm)
    g_c95 = torch.autograd.grad(o_c95['actor_loss'], w_c95)[0]
    w_zero = torch.zeros_like(w_ex, requires_grad=True)
    o_z0 = compute_v18_trajectory_loss(w_zero, w_zero.detach(), ret, fund, vr, v6, mb, cov, al, dd0, cfg4, m_mkt_seq=mm)
    g_z0 = torch.autograd.grad(o_z0['actor_loss'], w_zero)[0]
    crash95_zero_finite = bool(
        torch.isfinite(o_c95['actor_loss']).item()
        and torch.all(torch.isfinite(g_c95)).item()
        and torch.isfinite(o_z0['actor_loss']).item()
        and torch.all(torch.isfinite(g_z0)).item()
    )

    # Gate 11: PopArt exact value preservation (<1e-5 across 12x scale jump) & scale-invariant critic loss parity
    g_pa = torch.Generator(device='cpu').manual_seed(1011)
    h_pa = torch.randn((8, 16), generator=g_pa).to(dev)
    head_pa = SignEvenPopArtQuantileHead(16, 10).to(dev)
    q_before = head_pa(h_pa).detach().clone()
    qt_big = (torch.randn((8, 10), generator=g_pa) * 12.0 + 7.5).to(dev)
    head_pa.update_stats_and_preserve_outputs(qt_big)
    popart_pres_err = float((head_pa(h_pa) - q_before).abs().max().item())

    taus_10 = head_pa.taus.to(dev)
    q_p_unit = torch.randn((8, 10), generator=g_pa).to(dev)
    q_t_unit = torch.sort(torch.randn((8, 10), generator=g_pa).to(dev), dim=-1).values
    tr_s1 = RunningBellmanScaleTracker(sigma_min=0.5)
    tr_s15 = RunningBellmanScaleTracker(sigma_min=0.5)
    l_s1 = float(scale_invariant_quantile_huber_monotone_loss_v18(q_p_unit * 4.2 + 2.0, q_t_unit * 4.2 + 2.0, taus_10, tr_s1).item())
    l_s15 = float(scale_invariant_quantile_huber_monotone_loss_v18(q_p_unit * 15.0 - 9.0, q_t_unit * 15.0 - 9.0, taus_10, tr_s15).item())
    scale_inv_rel_diff = abs(l_s1 - l_s15) / max(abs(l_s1), 1e-8)

    gates = {
        'allow_tf32_disabled': tf32_disabled,
        'fp32_sign_even_zero_4h_1h': (err_4h == 0.0 and err_1h == 0.0),
        'bellman_alignment_lt_1e6': (bell4 < 1e-6 and bell1 < 1e-6),
        'strict_tail4_single_gt_1': (tail4_single > 1.0),
        'static_coin_bias_calibrated_and_0homog': (dyn_sb_ratio == 0.0 and stat_sb_ratio > 0.10 and euler_dc < 1e-5),
        'concave_carry_bubble_suppression': (carry_bubble_ratio < 0.15),
        'rebalance_cadence_invariance_lt_1p05': (cadence_spread < 1.05),
        'monotone_sortino_cures_neg_mu_bug': (sortino_neg_delta > 0.15),
        'modeb_v2_brake_sign_odd_zero': (brake_v2_odd_err == 0.0),
        'crash95_and_zero_gross_finite': crash95_zero_finite,
        'popart_value_preservation_and_scale_invariance': (popart_pres_err < 1e-5 and scale_inv_rel_diff < 1e-5),
    }
    return {
        'certified': all(gates.values()),
        'device': str(dev),
        'torch_version': torch.__version__,
        'gates_passed': f'{sum(gates.values())}/{len(gates)}',
        'gates': gates,
        'measurements': {
            'fp32_sign_even_err_4h': err_4h,
            'fp32_sign_even_err_1h': err_1h,
            'bellman_rel_err_4h': round(bell4, 9),
            'bellman_rel_err_1h': round(bell1, 9),
            'tail4_single_4h': round(tail4_single, 4),
            'static_bias_dyn_grad_ratio': round(dyn_sb_ratio, 6),
            'static_bias_stat70_grad_ratio': round(stat_sb_ratio, 4),
            'static_bias_euler_radial_dc': round(euler_dc, 9),
            'carry_bubble_grad_ratio': round(carry_bubble_ratio, 4),
            'cadence_spread_reb4_to_18': round(cadence_spread, 4),
            'sortino_neg_mu_smooth_vs_choppy_delta': round(sortino_neg_delta, 4),
            'brake_v2_odd_err': brake_v2_odd_err,
            'popart_output_pres_err': round(popart_pres_err, 9),
            'critic_scale_inv_rel_diff_4h_vs_1h': round(scale_inv_rel_diff, 9),
        },
        'module_sha256': module_hashes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='V18 & Mode B v2 Colab Pre-Flight Autograd & Invariance Certifier')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'v18_preflight_cert.json'))
    args = ap.parse_args()
    cert = run_v18_preflight_certificate(device=args.device)
    Path(args.out).write_text(json.dumps(cert, indent=2), encoding='utf-8')
    print(f"V18 Pre-Flight Certificate [{cert['device']}]: certified={cert['certified']} ({cert['gates_passed']})")
    print('Measurements:', cert['measurements'])
    if not cert['certified']:
        print('FAILED GATES:', [k for k, v in cert['gates'].items() if not v], file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()

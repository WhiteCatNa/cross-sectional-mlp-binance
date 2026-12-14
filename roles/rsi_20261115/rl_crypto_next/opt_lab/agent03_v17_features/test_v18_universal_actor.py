"""Tiny Synthetic (< 2s on Mac, Cloud Rule V4 Compliant) PyTorch Verification for `v18_universal_actor.py`."""
from __future__ import annotations

import time

import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_actor import (
    V18_FORBIDDEN_CARRY_EVEN_IDX,
    V18_PILLAR_BLUEPRINTS,
    build_v18_universal_actor_and_critic,
    enforce_exact_fp32_v18,
    probe_v18_actor_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
    ORTHO_V18_PURE_NONBASIS_IDX,
    V18_EXT_STATE_EVEN_DIM,
    V18_EXT_STATE_ODD_DIM,
)


def test_v18_all_4_pillars_fp32_equivariance_and_50x_oi_immunity() -> None:
    """All 4 V18 pillars pass exact 0.00e+00 FP32 odd/even/dead, <1e-5 perm, and 0.00e+00 50x OI/LSR/BTC leak."""
    t0 = time.perf_counter()
    assert enforce_exact_fp32_v18()
    for i, spec in enumerate(V18_PILLAR_BLUEPRINTS):
        actor, critic = build_v18_universal_actor_and_critic(spec, device='cpu')
        pr = probe_v18_actor_invariants(actor, critic, device='cpu', n_coins_list=(6, 8), seed=1900 + i)
        assert pr['exact_fp32_zero'], (spec.name, pr)
        assert pr['oi_actor_50x_leak'] == 0.0, (spec.name, pr)
        assert pr['oi_critic_50x_leak'] == 0.0, (spec.name, pr)
    assert (time.perf_counter() - t0) < 3.0


def test_v18_fam4_sealed_pure10_zero_leak_under_50x_price_carry_noise() -> None:
    """V18_Fam4_Sealed_Pure10_OIFree_S36_48h MUST have 0.00e+00 leak under 50x noise on all non-Pure10 channels."""
    spec4 = V18_PILLAR_BLUEPRINTS[3]
    assert spec4.name == 'V18_Fam4_Sealed_Pure10_OIFree_S36_48h'
    actor, _ = build_v18_universal_actor_and_critic(spec4, device='cpu')
    actor.eval()

    g = torch.Generator().manual_seed(1944)
    B, N = 2, 8
    so = torch.randn((B, N, V18_EXT_STATE_ODD_DIM), generator=g)
    se = torch.rand((B, N, V18_EXT_STATE_EVEN_DIM), generator=g) + 0.1
    alive = torch.ones((B, N))
    alive[:, -1] = 0.0
    so = so * alive.unsqueeze(-1)
    se = se * alive.unsqueeze(-1)

    so_cor = so.clone()
    se_cor = se.clone()
    keep_odd = set(ORTHO_V18_PURE_NONBASIS_IDX) | {40, 41}  # Pure10 + portfolio odd inertia
    for ch in range(V18_EXT_STATE_ODD_DIM):
        if ch not in keep_odd:
            so_cor[:, :, ch] = torch.randn((B, N), generator=g) * 50.0 * alive
    for ch in V18_FORBIDDEN_CARRY_EVEN_IDX:
        se_cor[:, :, ch] = torch.randn((B, N), generator=g) * 50.0 * alive

    with torch.no_grad():
        mu1, _ = actor(so, se)
        mu2, _ = actor(so_cor, se_cor)
    assert float((mu1 - mu2).abs().max().item()) == 0.0
    # Simplex weight must place 100% weight on OrthoPure10 (stream index 2) on all alive coins!
    w = actor.last_simplex_w[:, :-1, :]
    assert float(w[:, :, 0].abs().max().item()) == 0.0
    assert float(w[:, :, 1].abs().max().item()) == 0.0
    assert float((w[:, :, 2] - 1.0).abs().max().item()) < 1e-6


def test_v18_fam1_automatic_missing_basis_simplex_masking() -> None:
    """When Carry channels are zeroed (spot/missing-basis midcaps), Fam1 automatically masks Carry weight to 0.0."""
    spec1 = V18_PILLAR_BLUEPRINTS[0]
    actor, _ = build_v18_universal_actor_and_critic(spec1, device='cpu')
    actor.eval()

    g = torch.Generator().manual_seed(1955)
    B, N = 2, 8
    so = torch.randn((B, N, V18_EXT_STATE_ODD_DIM), generator=g)
    se = torch.rand((B, N, V18_EXT_STATE_EVEN_DIM), generator=g) + 0.1
    # Zero ALL carry indices on so
    so[:, :, actor.idx_carry] = 0.0

    with torch.no_grad():
        mu_p, _ = actor(so, se)
        mu_n, _ = actor(-so, se)
        w = actor.last_simplex_w

    # Carry weight (stream index 1) MUST be identically 0.0; remaining two streams sum to 1.0
    assert float(w[:, :, 1].abs().max().item()) == 0.0
    assert float((w.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    # Exact sign-odd parity still preserved under missing Carry!
    assert float((mu_p + mu_n).abs().max().item()) == 0.0


def test_v18_variable_n_gradient_flow_no_nan() -> None:
    """Single V18 actor+critic trains cleanly with finite gradients across variable basket sizes N=(6, 8)."""
    spec1 = V18_PILLAR_BLUEPRINTS[0]
    actor, critic = build_v18_universal_actor_and_critic(spec1, device='cpu')
    actor.train()
    critic.train()

    g = torch.Generator().manual_seed(1966)
    for N in (6, 8):
        so = torch.randn((2, N, V18_EXT_STATE_ODD_DIM), generator=g)
        se = torch.rand((2, N, V18_EXT_STATE_EVEN_DIM), generator=g) + 0.1
        actor.zero_grad()
        critic.zero_grad()
        mu, _ = actor(so, se)
        q = critic(so, se)
        loss = (mu ** 2).mean() + (q ** 2).mean()
        loss.backward()
        a_grads = [p.grad for p in actor.parameters() if p.grad is not None]
        c_grads = [p.grad for p in critic.parameters() if p.grad is not None]
        assert len(a_grads) > 0 and len(c_grads) > 0
        assert all(torch.isfinite(gr).all() for gr in a_grads)
        assert all(torch.isfinite(gr).all() for gr in c_grads)


def _assemble_rl_state(bundle, d_odd, d_even, t_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble exact [B, N, 68] odd & [B, N, 43] even RL state tensors matching models_v15/v17 layout."""
    B = len(t_indices)
    N = bundle.alive.shape[1]
    al = bundle.alive[t_indices].astype('float32')[:, :, None]
    # Zero portfolio state (2 odd, 6 even) at t_indices with alive mask
    p_odd = torch.zeros((B, N, 2), dtype=torch.float32)
    p_even = torch.zeros((B, N, 6), dtype=torch.float32)
    so = torch.cat([
        torch.from_numpy(bundle.X_odd[t_indices]),
        p_odd,
        torch.from_numpy(d_odd[t_indices]),
    ], dim=-1) * torch.from_numpy(al)
    se = torch.cat([
        torch.from_numpy(bundle.X_even[t_indices]),
        p_even,
        torch.from_numpy(d_even[t_indices]),
    ], dim=-1) * torch.from_numpy(al)
    assert so.shape == (B, N, V18_EXT_STATE_ODD_DIM)
    assert se.shape == (B, N, V18_EXT_STATE_EVEN_DIM)
    return so, se


def test_v18_e2e_bundle_to_actor_critic_parity_oi_immunity_and_spot_mask() -> None:
    """End-to-End seam proof: raw bundle -> compute_derived_physics_v18_panels -> [B,N,68/43] -> V18 Actor & Critic.

    Verifies across staggered IPO + 10-sigma outlier BTC-absent midcap bundle:
      1. 0.00e+00 end-to-end sign-odd mu & sign-even q10 parity on raw bundle flip.
      2. 0.00e+00 end-to-end OI/LSR immunity on ALL 4 V18 pillars (wiping OI/LSR on raw bundle!).
      3. Automatic 0.000000 Carry Simplex weight on Fam1 when basis/funding are wiped on raw bundle!
    """
    import copy
    import numpy as np
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.test_v18_universal_physics import (
        _make_synth_bundle,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_colab_bench_runner import (
        make_oi_zeroed_bundle,
        make_spot_no_basis_bundle,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
        compute_derived_physics_v18_panels,
    )

    b = _make_synth_bundle(T=64, N=8, seed=1977, btc_idx=-1, staggered_ipo=False, outlier_spike=True)
    b.alive[:15, -1] = False
    b.X_odd = np.where(b.alive[:, :, None], b.X_odd, 0.0)
    b.X_even = np.where(b.alive[:, :, None], b.X_even, 0.0)
    b.ret1 = np.where(b.alive, b.ret1, 0.0)

    b_flip = copy.copy(b)
    b_flip.X_odd = -b.X_odd
    b_flip.ret1 = -b.ret1
    b_flip.funding = -b.funding

    b_no_oi = make_oi_zeroed_bundle(b)
    b_spot = make_spot_no_basis_bundle(b)

    t_idx = [40, 50, 60]
    do, de, _ = compute_derived_physics_v18_panels(b, include_v15_base=True, core_es_min_alive=16)
    do_f, de_f, _ = compute_derived_physics_v18_panels(b_flip, include_v15_base=True, core_es_min_alive=16)
    do_oi, de_oi, _ = compute_derived_physics_v18_panels(b_no_oi, include_v15_base=True, core_es_min_alive=16)
    do_sp, de_sp, _ = compute_derived_physics_v18_panels(b_spot, include_v15_base=True, core_es_min_alive=16)

    so, se = _assemble_rl_state(b, do, de, t_idx)
    so_f, se_f = _assemble_rl_state(b_flip, do_f, de_f, t_idx)
    so_oi, se_oi = _assemble_rl_state(b_no_oi, do_oi, de_oi, t_idx)
    so_sp, se_sp = _assemble_rl_state(b_spot, do_sp, de_sp, t_idx)

    for spec in V18_PILLAR_BLUEPRINTS:
        actor, critic = build_v18_universal_actor_and_critic(spec, device='cpu')
        actor.eval()
        critic.eval()
        with torch.no_grad():
            mu, _ = actor(so, se)
            mu_f, _ = actor(so_f, se_f)
            mu_oi, _ = actor(so_oi, se_oi)
            q = critic(so, se)
            q_f = critic(so_f, se_f)
            q_oi = critic(so_oi, se_oi)
        # 1. End-to-end bundle sign flip -> bit-exact 0.00e+00 parity
        assert float((mu + mu_f).abs().max().item()) == 0.0, spec.name
        assert float((q - q_f).abs().max().item()) == 0.0, spec.name
        # 2. End-to-end raw bundle OI/LSR wipe -> bit-exact 0.00e+00 diff on BOTH Actor & Critic!
        assert float((mu - mu_oi).abs().max().item()) == 0.0, spec.name
        assert float((q - q_oi).abs().max().item()) == 0.0, spec.name
        # 3. On Fam1 under spot/missing-basis raw bundle -> Carry Simplex weight == 0.000000!
        if spec.name == 'V18_Fam1_Universal3Stream_NoOI_S36_24h':
            with torch.no_grad():
                mu_sp, _ = actor(so_sp, se_sp)
                w_sp = actor.last_simplex_w
            assert torch.isfinite(mu_sp).all()
            assert float(w_sp[:, :, 1].abs().max().item()) == 0.0
            assert float((w_sp.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


def test_v18_lean_16x12_e2e_zero_legacy_parity_spot_and_param_budget() -> None:
    """Zero-Legacy Ultra-Lean 16x12 V18 Actor: <20K params, 0.00e+00 E2E parity, 0.00e+00 OI/LSR/btc_beta leak!"""
    import copy
    import numpy as np
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.test_v18_universal_physics import (
        _make_synth_bundle,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_colab_bench_runner import (
        make_oi_zeroed_bundle,
        make_spot_no_basis_bundle,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_actor import (
        V18_LEAN_EVEN_DIM,
        V18_LEAN_ODD_DIM,
        V18_LEAN_PILLAR_BLUEPRINTS,
        build_v18_lean_actor_and_critic,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
        compute_v18_universal_physics_panels,
    )

    b = _make_synth_bundle(T=64, N=8, seed=1991, btc_idx=-1, outlier_spike=True)
    b.alive[:15, -1] = False
    b.X_odd = np.where(b.alive[:, :, None], b.X_odd, 0.0)
    b.X_even = np.where(b.alive[:, :, None], b.X_even, 0.0)
    b.ret1 = np.where(b.alive, b.ret1, 0.0)

    # Corrupt OI, LSR AND btc_beta (50x!) to prove ZERO V13/V15/btc_beta dependency!
    b_cor = make_oi_zeroed_bundle(b)
    rng = np.random.default_rng(1992)
    b_cor.btc_beta = (rng.normal(0.0, 50.0, size=b.btc_beta.shape)).astype(np.float32)

    b_flip = copy.copy(b)
    b_flip.X_odd = -b.X_odd
    b_flip.ret1 = -b.ret1
    b_flip.funding = -b.funding
    b_spot = make_spot_no_basis_bundle(b)

    def _lean_state(bndl, t_idx):
        od, ev, _ = compute_v18_universal_physics_panels(bndl, core_es_min_alive=16)
        B, N = len(t_idx), bndl.alive.shape[1]
        al = torch.from_numpy(bndl.alive[t_idx].astype('float32')[:, :, None])
        so = torch.cat([torch.from_numpy(od[t_idx]), torch.zeros((B, N, 2))], dim=-1) * al
        se = torch.cat([torch.from_numpy(ev[t_idx]), torch.zeros((B, N, 6))], dim=-1) * al
        assert so.shape == (B, N, V18_LEAN_ODD_DIM) and se.shape == (B, N, V18_LEAN_EVEN_DIM)
        return so, se

    t_idx = [40, 50, 60]
    so, se = _lean_state(b, t_idx)
    so_c, se_c = _lean_state(b_cor, t_idx)
    so_f, se_f = _lean_state(b_flip, t_idx)
    so_s, se_s = _lean_state(b_spot, t_idx)

    for spec in V18_LEAN_PILLAR_BLUEPRINTS:
        actor, critic = build_v18_lean_actor_and_critic(spec, device='cpu')
        n_params = sum(p.numel() for p in actor.parameters())
        assert n_params < 20000, (spec.name, n_params)
        actor.eval()
        critic.eval()
        with torch.no_grad():
            mu, _ = actor(so, se)
            mu_c, _ = actor(so_c, se_c)
            mu_f, _ = actor(so_f, se_f)
            q = critic(so, se)
            q_c = critic(so_c, se_c)
            q_f = critic(so_f, se_f)
            perm = torch.tensor([3, 1, 7, 0, 5, 2, 6, 4], dtype=torch.long)
            mu_pm, _ = actor(so[:, perm, :], se[:, perm, :])
        assert float((mu + mu_f).abs().max().item()) == 0.0, spec.name
        assert float((q - q_f).abs().max().item()) == 0.0, spec.name
        assert float((mu - mu_c).abs().max().item()) == 0.0, spec.name
        assert float((q - q_c).abs().max().item()) == 0.0, spec.name
        assert float((mu[:, perm] - mu_pm).abs().max().item()) < 1e-5, spec.name
        if not spec.hard_mask_carry:
            with torch.no_grad():
                mu_sp, _ = actor(so_s, se_s)
                w_sp = actor.last_simplex_w
            assert torch.isfinite(mu_sp).all()
            assert float(w_sp[:, :, 1].abs().max().item()) == 0.0
            assert float((w_sp.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

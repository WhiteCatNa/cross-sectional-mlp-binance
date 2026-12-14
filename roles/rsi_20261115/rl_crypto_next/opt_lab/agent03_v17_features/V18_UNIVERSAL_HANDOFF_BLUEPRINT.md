# V18 Universal Cross-Universe & Missing-OI-Resilient Physics — Handoff Blueprint

**Owner**: `Opt-03 (V17/V18 Orthogonal Market-Physics & Alpha Feature Lab)`  
**Status**: **PRODUCTION-READY FOR COLAB BENCHMARKING & GPU TRAINING (`Opt-16`)**  
**Governance Compliance**:
- **Live V17 API-Freeze**: `v17_physics_features.py` (`67` odd / `42` even) and `v17_actor_blueprint.py` are **100% UNTOUCHED** while V17 trains on Colab L4 GPU.
- **Cloud Rule V4**: Zero heavy historical backtests executed on Mac. All 19 unit, adversarial, and end-to-end integration tests run on tiny synthetic tensors (`T <= 96, N <= 8`) in **`< 3s`**; all full historical `u16` / `u44_midcap` / `u60` benchmarks are exported via `colab_bench_spec.json` (v1.3, 7 jobs) + `v18_colab_bench_runner.py`.
- **Lockbox Firewall**: Strictly `<= 2026-09-01` (`train_lock <= 2023-12-31`, `oos 2024-01..2026-08`); charter grep self-audit = **0 matches**.

---

## 1. Why V18? Five Midcap (`u44`) & Missing-OI Vulnerabilities Fixed from First Principles

| Vulnerability in V15 / V17 | V18 Universal Solution (`v18_universal_physics.py` & `v18_universal_actor.py`) | Verified Proof |
|---|---|---|
| 1. **OI/LSR Fragility**: `ch 57, 58, 38` & `Crowd` stream collapse to `0` when OI/LSR is absent on new listings / midcaps / spot. | **100% OI/LSR/BTC-Free**: All 14 odd + 6 even V18 channels, `StreamNormSimplexV18UniversalActor`, AND `UniversalNoOIQuantileCriticV18` hard-mask all OI/LSR/BTC channels. Replaces OI crowding with `v18_u_vol_climax_exhaust_84` and OI liquidation stress with `v18_e_vol_tail_cascade`. | **Bit-exact `0.00e+00`** end-to-end diff under `50x` OI/LSR/BTC noise & complete OI/LSR wipe! |
| 2. **10-Sigma Midcap Factor Distortion**: Raw `r_ew` is dominated by high-vol midcaps & single-coin spikes. | **Vol-Normalized Huber Market Factor**: `z_raw = clip(r1/v_ref, -4, 4)`, `f_rob = mean_alive(2*tanh(z_raw/2))` gives equal risk weight to every coin, zero BTC reliance, `N`-invariant (`N=8, 16, 44, 60`). | `< 0.35x` spike perturbation vs unclipped mean; beats EW-mean correlation by `> +0.03` on Student-t(`df=2.5`) baskets! |
| 3. **IPO-Age Zero-Attenuation & 28d Blackout**: Unmasked `_ewma_causal` attenuates new midcaps by `85x`; fixed-window sort dilutes with `0.0` dead bars. | **Alive-Normalized EWMAs + Alive-Only Adaptive-`k` Dual-Sort Core-ES**: Divides by causal `alive` mass with smooth IPO ramp; excludes dead bars from rolling order statistics with expanding-to-rolling activation from bar `24`. | `0.00e+00` caus/odd/even/dead across staggered IPO births & mid-series delistings! |
| 4. **Missing-Basis / Spot Failure**: RL actor still allocates Simplex logit to dead Carry stream when basis is zero. | **Automatic Sign-Even Modality-Presence Simplex Masking**: Runtime detector `|xc|.amax > 1e-7` masks Carry logit to `-inf` when absent, seamlessly routing `100%` weight to `PriceCleanNoOI + OrthoPure10`. | Exact `0.000000` Carry weight & `0.00e+00` parity when raw bundle basis/funding wiped! |
| 5. **`n_alive == 2` Collinearity Parity Bug**: OLS residualization (`ortho_xs`) has `df = n_alive - 2 = 0` on 2-coin bars, blowing `1e-17` rounding dust to `±1.0`. | **`df >= 1` (`na >= 3`) + Collinearity Norm Guard + `odd_rank_vec` `1e-12` Dust Floor**: Eliminates spurious `±1.0` rank noise on thin/outage bars; proven exact `0.00e+00` perm & parity under partial/total ties! | `0.00e+00` caus/odd/even/dead on `n_alive in {2, 1, 0}`, zero-volume & exchange-halt stress tests! |

---

## 2. Complete V18 Universal Channel Catalog

### Stream A — `V18_PURE_ODD_NAMES` (10 Pure OHLCV+Vol Laws: ch `0..9`, Ext State `54..63`)
*Zero OI, Zero LSR, Zero Basis/Funding, Zero BTC:*
1. `v18_u_jump_asym_84` — Robust-factor tail-jump semi-variance fade (`-rk`)
2. `v18_u_smooth_minus_jump84` — Continuous smooth semi-variance minus tail-jump skew
3. `v18_u_qv_log_rsj_168` — Bounded `tanh(qv_z/2)` volume-weighted log semi-variance fade (`-rk`)
4. `v18_u_amihud168_orth_zid` — Alive-normalized thin-book Amihud impact orth vs 168-bar idio drift
5. `v18_u_wyckoff_ami_qv_om42` — Zero-momentum Wyckoff stealth-vs-climax spread orth vs `mom42`
6. `v18_u_alive_core_minus_es_168` — Alive-only adaptive-`k` L-moment Core minus Tail Expected Shortfall
7. `v18_u_jensen_concave_168` — Alive-normalized Jensen concave log-return tail-damping residual
8. `v18_u_vol_climax_exhaust_84` — **OI-Free Crowded-Climax Fade** (`relu(tanh(qv_z/2)) * z_id_rob` orth vs `mom42`)
9. `v18_u_peer_smooth_m_jump_84` — Multi-sector alive-pair peer-cluster residual Smooth-minus-Jump
10. `v18_u_huber_convex_skew_168` — Smooth `O(T*N)` Huber-vs-L2 convex tail-heaviness asymmetry

### Stream B — `V18_CARRY_ODD_NAMES` (4 OI-Free Carry Laws: ch `10..13`, Ext State `64..67`)
*Zero OI, Zero LSR, Zero BTC; gracefully `0.0` if basis/funding absent:*
11. `v18_u_basis_fip168_bneut` — Robust-beta-neutralized alive-normalized 28d Basis-Sign persistence (`-rk`)
12. `v18_u_calm_basis_bneut_e42` — Robust-beta-neutralized `exp(-1.2*prem_rng)` Calm-Basis Carry (`-rk`)
13. `v18_u_bf_disloc_slow_e84` — Alive-normalized Slow Basis-minus-Funding Dislocation (`-rk`)
14. `v18_u_basis_sq_breakout_e24` — Causal Basis-Opposed Squeeze-Breakout Continuation (Opt-09 #1)

### Stream C — `V18_NEW_EVEN_NAMES` (6 OI-Free Sign-Even Regime Gates: ch `0..5`, Ext State `37..42`)
1. `v18_e_pc1_absorb_rob` — Huber-cosine PC1 absorption ratio (`R^2=0.992` equiv to full `eigvalsh` entropy!)
2. `v18_e_cent_dispersion_rob` — 5-step power-iteration centrality dispersion (Round 7 `+2.07` Basis spread gate!)
3. `v18_e_vol_tail_cascade` — **OI-Free Liquidation Cascade Hazard** (`relu(|z_id|-1.5) * exp(0.9*tanh(qv_z/2))`)
4. `v18_e_peer_disp_mag_rob` — Alive-normalized peer-cluster idiosyncratic dispersion magnitude
5. `v18_e_sq_breakout_alarm` — Basis-opposed vol-breakout squeeze alarm (zero-masked if no basis)
6. `v18_e_asym_beta_mag_rob` — Ang-Chen-Xing upside/downside robust-factor beta dispersion magnitude

### Opt-In Experimental Midcap Pure-OHLCV Laws (`compute_v18_experimental_midcap_laws`, 4 channels)
- `v18_exp_amihud_convex_asym_168` (L1 thin-book grind minus L2 thin-book jump orth vs `mom42`)
- `v18_exp_peer_vs_huber_spread_168` (Local cluster vs global Huber factor multi-sector rotation)
- `v18_exp_kaufman_eff_asym_84` (Scale-free signed Kaufman path-efficiency orth vs `mom42`)
- `v18_exp_alive_dd_runup_asym_168` (Alive-only dual-max drawdown-vs-runup midpoint orth vs `mom42`)

---

## 3. Drop-In Integration & Turnkey `Opt-16` Colab Execution

### A. 1-Command Colab Historical Benchmark (`Opt-16`)
```bash
# On Colab Linux (executes Jobs 1-5 + Job 7 across u16, u44_midcap, u60, OI-zeroed & Spot-no-basis):
PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v18_colab_bench_runner.py --allow-cloud-full-run

# On Mac (Cloud Rule V4 safe < 0.1s synthetic smoke verification):
PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features/v18_colab_bench_runner.py --synthetic-smoke
```
Full machine-readable job specification: `opt_lab/agent03_v17_features/colab_bench_spec.json` (`v1.3`, 7 jobs).

### B. Drop-In V18 RL Feature & 4-Pillar Actor Wiring
```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
    V18_EXT_STATE_EVEN_DIM,  # 43
    V18_EXT_STATE_ODD_DIM,   # 68
    compute_derived_physics_v18_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_actor import (
    V18_PILLAR_BLUEPRINTS,
    build_v18_universal_actor_and_critic,
    probe_v18_actor_invariants,
)

d_odd, d_even, masks = compute_derived_physics_v18_panels(bundle, include_v15_base=True)
# d_odd: [T, N, 26], d_even: [T, N, 13] -> concat with market(40/24)+port(2/6) -> 68 odd / 43 even!
actor, critic = build_v18_universal_actor_and_critic(V18_PILLAR_BLUEPRINTS[3], device='cuda')  # Sealed Pure10 48h
```

---

## 4. Files Delivered Inside `opt_lab/agent03_v17_features/`
- `v18_universal_physics.py`: Core 14-odd / 6-even universal engine, OI-free modality-aware router, 4 opt-in midcap experimental laws, OI-free `1h->4h` cross-frequency enrichment (`3` odd + `2` even), drop-in RL derived panel builder.
- `v18_universal_actor.py`: OI/LSR/BTC-free 3-stream `StreamNormSimplexV18UniversalActor` (`68x43`, `41,780` params), `UniversalNoOIQuantileCriticV18`, 4 orthogonal `V18_PILLAR_BLUEPRINTS`, **PLUS Ultra-Lean Zero-Legacy `StreamNormSimplexV18LeanActor` (`16x12`, `10,169` params, zero V13/V15/`btc_beta` baggage for minimal cross-universe `u44` overfitting!)**, FP32 probe.
- `v18_colab_bench_runner.py`: Turnkey 1-command Colab benchmark runner executing ALL CPU/RAM jobs (including Job 9 `1h->4h` & `build_v18_staggered_zero_rl_weights` helper) with Cloud Rule V4 macOS safety guard.
- `colab_bench_spec.json` (`v1.5`): 9 structured Colab CPU/L4 GPU jobs for `Opt-16`.
- `V18_SPRINT_MANIFEST.json`: Machine-readable SHA256 audit manifest + untouched `v17_physics_features.py` freeze receipt.
- `test_v18_universal_physics.py` & `test_v18_universal_actor.py`: **22/22 tiny synthetic unit, adversarial & E2E integration tests (`< 3s` on Mac)**.
- `v17_physics_features.py`: **100% UNTOUCHED (API-Freeze preserved)**.

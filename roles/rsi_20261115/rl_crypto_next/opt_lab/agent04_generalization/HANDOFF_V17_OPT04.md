# HANDOFF: V17 Opt-04 Anti-Overfit & Cross-Universe Domain Generalization Suite

> **Owner**: `Opt-04` (`roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/`)  
> **Target Integration**: Coordinator's `train_v17_gpu.py` (Colab L4 24GB / Tesla T4 16GB)  
> **Status**: Production-ready, zero-sync GPU vectorized, exact `0.00e+00` FP32 equivariant, `13/13` unit tests passing, empirically validated across Rounds 1–6 (4-seed ensembles on `u16`, `u16_noOI`, and 30 never-seen coins in `u60 \ u16`).

---

## 1. Module Inventory (All Self-Contained in `agent04_generalization/`)

| File | Role |
|---|---|
| [v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_generalization.py) | All 6 generalization modules + unified `V17GeneralizationPipeline` + causal sub-universe / OI-ablated bundle builders. |
| [v17_trainer_hook.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_trainer_hook.py) | Exact drop-in `CVaRSHACConfigV17`, `train_cvar_shac_v17_fold_seed`, `eval_segment_metrics`, `eval_cross_universe_transfer`. |
| [v17_presets_blueprint.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/v17_presets_blueprint.py) | Calibrated `build_v17_gen_config(..., recipe='calibrated_core'|'full_gpu_calibrated')`, 4 drop-in `V17_OPT04_FAMILY_PRESETS`, and `COLAB_INTEGRATION_BLUEPRINT`. |
| [test_v17_generalization.py](file:///Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114/roles/rsi_20261115/rl_crypto_next/opt_lab/agent04_generalization/test_v17_generalization.py) | 13 deterministic unit tests locking `0.00e+00` FP32 sign/causal invariance, `<1e-5` permutation invariance, C0 compliance, and preset integrity. |

---

## 2. Exact Drop-In Integration for `train_v17_gpu.py`

### Option A — Direct Trainer Call (Fastest 5-Line Drop-In)

```python
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_presets_blueprint import (
    V17_OPT04_FAMILY_PRESETS,
    build_v17_gen_config,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
    CVaRSHACConfigV17,
    eval_cross_universe_transfer,
    train_cvar_shac_v17_fold_seed,
)

enforce_exact_fp32_cuda_v14()  # allow_tf32 = False on matmul & cudnn

preset = V17_OPT04_FAMILY_PRESETS[0]  # V17_Fam1_DomainGen_StreamNorm_SubU60_24h
ecfg = preset.build_env_cfg()
rcfg = preset.build_reward_cfg()
shac_cfg = preset.build_shac_v17_cfg(recipe='calibrated_core')  # or 'full_gpu_calibrated' for B>=16, iters>=32

actor, critic, fold_log = train_cvar_shac_v17_fold_seed(
    train_bundle=b60,      # or b16 for u16-native sleeves
    eval_bundle=b16,
    split=split,
    env_cfg=ecfg,
    reward_cfg=rcfg,
    cfg=shac_cfg,
    seed=seed,
    device='cuda',
    train_env_cached=env_train,
    eval_env_cached=env_eval,
)
```

### Option B — Embedding `V17GeneralizationPipeline` Inside a Custom `train_v17_gpu.py` Loop

1. **Before `for it in range(cfg.total_iters)`**:
   - Build `pipe = V17GeneralizationPipeline(actor, total_iters=cfg.total_iters, cfg=gen_cfg)`
   - Build causal sampling weights once per fold: `probs_t, min_t, sdiag = pipe.prepare_fold_sampler(train_bundle, split, horizon=cfg.horizon, device=dev)`
   - Set `u16_equal_treatment=True` (zero unclipped-coin privilege on `u60`, zero `u16` lock-in).
2. **At start of each iteration `it`**:
   - `ep = pipe.begin_episode(train_env, probs_t, min_t, batch_size=cfg.num_envs, generator=gen)`
   - Initialize `coin_ep_pnl = torch.zeros((B, N), device=dev)` if `pipe.vrex.cfg.enabled`.
3. **At each rollout step `h_step`**:
   - Build raw obs `s_odd, s_even = train_env.build_obs_fast(...)`
   - Transform causally & equivariantly: `st = pipe.transform_step(s_odd, s_even, train_env, t_obs, t_ret, ep)`
   - Sample exploration noise via `pipe.aug.sample_exploration_noise((B, N), torch.float32, dev, generator=gen)` (guarantees Rao-Blackwellized first-order noise cancellation `g^T eps -> 0` when `antithetic_noise` is enabled!).
   - Pass `st['alive'], st['v_eff'], st['cov'], st['p_corr'], st['mkt_beta'], st['mom18'], st['mom42'], st['oi_d42'], st['v_ratio']` to `project_weights_v15_torch(...)` and `st['ret1'], st['funding'], st['vol_ref'], st['v6'], st['mkt_beta'], st['cov'], st['alive']` to `reward_step_v15_torch(...)`.
   - Accumulate per-coin net PnL: `coin_ep_pnl = coin_ep_pnl + pipe.vrex.step_coin_net_pnl(w_exec, w_prev_rew, st['ret1'], st['funding'], st['vol_ref'], st['alive'])`.
4. **Terminal critic obs & loss**:
   - `so_t, se_t = pipe.transform_terminal_obs(so_t, se_t, train_env, t_term, ep)`
   - `loss = actor_cvar_loss + pipe.weight_penalty(actor) + pipe.vrex.episode_penalty(coin_ep_pnl, ep['vrex_groups'], horizon=cfg.horizon)`
   - After `opt_actor.step()`: call `pipe.step_end(actor, it)` to update EMA/SWA shadow weights.
5. **After final iter**:
   - Call `pipe.ema_swa.apply_to(actor, mode='blend')` (50/50 EMA + SWA blend over final 45%/35% of iters; preserves exact `0.00e+00` equivariance!).
6. **Cache Signature Hygiene**:
   - Always hash `cfg.gen_cfg.to_dict()` + `u16_equal_treatment` + `use_ema_swa_blend` into the checkpoint filename signature so V17 checkpoints never collide with V16!

---

## 3. Recommended Configuration Matrix (Validated Rounds 1–6)

| Training Regime | Recommended Recipe | Active Modules | Why (Empirical Evidence) |
|---|---|---|---|
| **`u60 -> u16` Transfer** (`V17_Fam1`, `V17_Fam4`) | `recipe='calibrated_core'` (`use_60_transfer=True`) | `SubUniverseCoinDropout(14..28)` + `AvailModDrop(0.18/0.12, floor=0.50)` + `CrossUniverseVREx(0.022/0.015)` + `SpecOrtho(0.005/0.0015)+EMA/SWA` | Kills P1 static-mask rank staleness (`rk_f42` MAE `0.253 -> 0.000000`), kills sparse-LSR pre-2024 Crowd starvation (`availability_aware=True`), prevents coin memorization (`VREx`), smooths weights (`EMA/SWA`). |
| **`u16`-Native 3-Stream** | `recipe='calibrated_core'` (`use_60_transfer=False, hard_mask_crowd=False`) | **Core Triad**: `AvailModDrop(0.18/0.12)` + `CrossUniverseVREx(0.022/0.015)` + `SpecOrtho(0.005/0.0015)+EMA/SWA` | Round 6 Champion `J1`: `u16 +2.38` (vs `+0.38`), `noOI +2.11` (vs `+0.70`), **30 never-seen coins `+2.04` (2x `+1.80`, Bear `+2.87`)**, **0/12 negative seeds**, **0.0% runtime overhead**. |
| **`u16`-Native Crowd-Masked** (`V17_Fam2` Basis, `V17_Fam3` Price+Basis) | `recipe='calibrated_core'` (`use_60_transfer=False, hard_mask_crowd=True`) | Auto-disables `ModalityDrop`; activates gentle `SubUniverseDrop(0.08..0.16, min=12)` + `CrossUniverseVREx` + `SpecOrtho+EMA/SWA` | Fills the vacated regularization budget safely without starving `N=16` cross-sections. |
| **Large-Batch GPU Sweep (`B>=16, iters>=32`)** | `recipe='full_gpu_calibrated'` | Adds Rao-Blackwellized `EquivAug(0.82..1.22)` + gentle `RegimeSampler(0.70/0.12/0.18)` | When `B>=16`, antithetic pairing retains `>= 8` unique episodes/iter while cancelling first-order exploration noise `g^T eps -> 0`. |

---

## 4. Hard Guarantees & GPU Runtime Profile

- **Determinism & Equivariance**: `enforce_exact_fp32_cuda_v14()` (`allow_tf32=False`), exact `0.00e+00` FP32 sign-odd/even equivariance, `< 1e-5` coin-permutation equivariance across `N in {60, 28, 16, 15, 11}`.
- **Zero Host-Device Sync Inside Rollout Loop**: All `SubUniverseCoinDropout`, `StructuredModalityDropout`, `EquivariantAugmenter`, and `CrossUniverseVREx` ops use pure tensorized GPU RNG + branchless `torch.where` (zero `.item()` or `np.random` inside `for it in range(total_iters)`).
- **Zero Leakage**: `RegimeBalancedSampler` uses strictly `t < split.train_end` (`0.00e+00` prefix causality verified by unit test); `compute_loss_landscape_sharpness` uses double-purged `[val_start, val_end - 1)`.
- **Recommended Colab Workers**: L4 24GB = `4` parallel seed workers; T4 16GB (`u60`) = `2` workers; T4 16GB (`u16`) = `4` workers; `12` fresh GPU seeds `(11313..12424)`.

---

## 5. Summary of Round 1–6 Evidence Trail (All Strictly `<= 2026-09-01`)

1. **Round 1 Audit (`ROUND_1_REPORT.json`)**: Exposed V14–V16's P1 `u60->u16` static-mask rank-staleness (`rk_f42` MAE `0.253`, bias `+0.230`; `rk_ls_taker` MAE `0.323`), persistent #1 TRX concentration (`8.9–10.2%` across all 4 flagships), and `u16` vs `u44` OI/LSR availability shift (`100.0%` vs `80.9%` OOS, `36.9–42.1%` pre-2024).
2. **Round 2 Ablation (`ROUND_2_REPORT.json`)**: Proved Rao-Blackwellized `antithetic_noise` beats independent sign-flip across all metrics; verified `0.00e+00` equivariance and C0 compliance across all modules.
3. **Round 3 `u60` Transfer (`ROUND_3_REPORT.json`)**: Fixed `core_env (/N)` vs `unit_span (/(N-1))` rank parity to `MAE < 1e-6`, invented **Availability-Aware Target Modality Dropout** (curing pre-2024 sparse-LSR Crowd starvation), and decoupled `mask_brake_oi=False`.
4. **Round 4 `CrossUniverseVREx` (`ROUND_4_REPORT.json`)**: Resolved Supervisor 2's P1 test catch cleanly; introduced zero-extra-forward-pass **Cross-Universe Coin-Group V-REx** (`0.00e+00` sign-even, strictly penalizes single-coin PnL concentration).
5. **Round 5 Converged 30-Unseen-Coin Lab (`ROUND_5_CONVERGED_REPORT.json`)**: Fixed last GPU `.item()` sync branches; proved **12/12 individual module wins** (`L1..L6` all beat V16 on both `u16` and 30 never-seen coins `u44_A15` + `u44_B15`).
6. **Round 6 Joint Budget Calibration (`ROUND_6_REPORT.json`)**: Identified `J1_CoreTriad_Mod_VREx_EMA` (`+2.38` u16, `+2.11` noOI, `+2.04` on 30 never-seen coins, `2x +1.80`, `Bear +2.87`, `0/12` negative seeds, `0.0%` overhead) and documented the honest `Train/Val` regime-fit question for Round 7 multi-fold & `u45->u16/u15` stress verification.

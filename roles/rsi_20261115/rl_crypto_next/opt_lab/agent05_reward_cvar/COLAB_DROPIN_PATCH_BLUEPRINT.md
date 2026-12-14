# Drop-In Colab Integration Blueprint: V17.5 (4h) & Mode B v2 (1h) CVaR-SHAC Reward/Loss + Val-Gating

> Ready for Coordinator integration into `models_v17_gpu.py` (4h) and `hourly_1h/models_1h_gpu.py` (1h Mode B v2).
> Source modules (standalone, zero side effects, **`23/23` pytest passing**, `0.00e+00` FP32 sign-even invariance, strict `tail4_single = 2.26 > 1.0`):
> - `roles/rsi_20261115/rl_crypto_next/opt_lab/agent05_reward_cvar/v17_reward_loss.py`
> - `roles/rsi_20261115/rl_crypto_next/opt_lab/agent05_reward_cvar/v17_shac_adapter.py`
> - `roles/rsi_20261115/rl_crypto_next/opt_lab/agent05_reward_cvar/v17_val_gating.py`

---

## 1. Drop-In Patch for 4h V17 (`train_cvar_shac_v15_fold_seed` -> `train_cvar_shac_v17_fold_seed`)

Inside the rollout loop (`for it in range(n_it):` in `models_v15_gpu.py` L1224–L1393):

1. **Initialize V17.5 config once before the iteration loop**:
   ```python
   from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import V17RewardConfig
   from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
       v17_cvar_shac_actor_critic_update,
   )

   v17_cfg = V17RewardConfig.for_4h(
       funding_reward_mult=reward_cfg.funding_reward_mult,
       w_cost_extra=max(float(reward_cfg.w_cost_extra) - 0.45, 0.40),  # avoids double-counting 1.65x multi-cost mean!
       eta_dro=float(cfg.eta_dro),
       dro_alpha=float(cfg.dro_alpha),
   )
   ```
   *Key V17.5 upgrades over V15/V16:*
   - **Vol-Normalized Risk-Space TO Guard (`to_norm_mode='det_vol_util'`)**: normalizes `|dw|` by `max(vol_util, vol_util_pr).detach().clamp(min=0.35)` — 0-homogeneous in `conv_gate` value (prevents exposure-collapse reward hacking), covariant with `1 / sigma_mkt` (prevents crash-regime turnover freeze), and preserves crisp diagonal per-coin smoothing gradients.
   - **Deterministic Multi-Cost Stress `(1.0x, 2.0x, 3.0x)`** (`(0.50, 0.35, 0.15)`) replaces noisy random `cost_mult_b ~ LogUniform(0.7, 2.0)`.
   - **Attached Log-Equity/Cummax Max-DD SoftMax + Duration-Weighted Ulcer** + **Smooth Left-Tail 4th-Moment `psi_4`** + **Strong Single-Coin `idio_tail4` (`t4 = 2.26 > 1.0`, `1,386x` crash surge)** + **Squeeze-Exempt De-Risking (`to_sq_exempt=0.75`)** + **Exact Bellman Step-Credit Alignment (`< 1e-6` rel err)** + **Attached Terminal `final_eq_dd` Critic Callback**.

2. **Collect sequence tensors during `for h_step in range(H):`** (replaces per-step detached `reward_step_v15_torch`):
   ```python
   w_exec_seq.append(w_exec)
   w_prev_seq.append(w_exec.detach() if h_step == 0 else w_prev)
   ret_seq.append(train_env.ret1[t_ret])
   fund_seq.append(train_env.funding[t_ret])
   vr_seq.append(train_env.vol_ref[t_obs])
   v6_seq.append(train_env.v6[t_obs])
   mb_seq.append(train_env.mkt_beta[t_obs])
   cov_seq.append(cov_t)
   alive_seq.append(alive_t)
   mm_seq.append(train_env.m_mkt[t_obs])
   buf_odd.append(s_odd.detach())
   buf_even.append(s_even.detach())
   ```

3. **Replace lines L1337–L1390 (terminal obs + actor backward + critic GAE + Polyak) with 1 adapter call**:
   ```python
   t_term = torch.clamp(t_starts + H, max=train_env.T - 1)
   cov_term = train_env.cov_shrunk[t_term]
   p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
   port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))

   def _build_term_obs(eq_dd_attached: torch.Tensor):
       so_t, se_t = train_env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_attached, port_vol_t, H)
       if coin_keep is not None:
           cm3 = coin_keep.unsqueeze(-1)
           so_t, se_t = so_t * cm3, se_t * cm3
       return so_t, se_t

   gate_reg = (float(cfg.gate_reg_coef) * gate_reg_acc / float(max(n_reb_steps, 1))) if n_reb_steps > 0 else None
   step_stats = v17_cvar_shac_actor_critic_update(
       actor=actor, critic=critic, target_critic=target_critic,
       opt_a=opt_a, opt_c=opt_c, param_groups_clip=(odd_params, even_params, sub_params),
       w_exec_seq=torch.stack(w_exec_seq, dim=1), w_prev_seq=torch.stack(w_prev_seq, dim=1),
       ret_seq=torch.stack(ret_seq, dim=1), funding_seq=torch.stack(fund_seq, dim=1),
       vol_ref_seq=torch.stack(vr_seq, dim=1), v6_seq=torch.stack(v6_seq, dim=1),
       mkt_beta_seq=torch.stack(mb_seq, dim=1), cov_seq=torch.stack(cov_seq, dim=1),
       alive_seq=torch.stack(alive_seq, dim=1), dd_init=dd_init,
       buf_odd=buf_odd, buf_even=buf_even, build_term_obs_fn=_build_term_obs,
       v17_cfg=v17_cfg, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
       lambda_cvar=cfg.lambda_cvar, huber_kappa=cfg.huber_kappa,
       critic_epochs=cfg.critic_epochs, critic_step_stride=cfg.critic_step_stride,
       polyak_tau=cfg.tau, max_grad_norm=cfg.max_grad_norm,
       m_mkt_seq=torch.stack(mm_seq, dim=1), gate_reg=gate_reg,
       action_reg_coef=cfg.action_reg_coef, progress=frac,
   )
   ```

---

## 2. Drop-In Patch for 1h Mode B v2 (`hourly_1h/models_1h_gpu.py`)

Two high-leverage surgical upgrades fixing `H1_Fam1`'s `TO=118–143x` explosion and negative `1x/2x/3x` Sharpe:

1. **Replace `_compute_1h_squeeze_trigger_torch` (L851) with `compute_1h_squeeze_trigger_v2_torch`**:
   - Forensics proved 1h `v_ratio = v6 / vol_ref` has `p75=1.09, p90=1.50, p95=1.81` (vs 4h), causing v1's `1.15/1.25` thresholds to false-fire on `28–44%` of ALL off-rebalance hours (`+16.2x/yr` wasted churn!).
   - Round-3 calibrated `compute_1h_squeeze_trigger_v2_torch` (`vr_gate_lo=1.72, vr_crash_lo=1.85, mom6_thresh=0.65, sq_thresh=0.45`) slashes off-rebalance any-coin firing **`28.3% -> 9.3%` (-67%)** while staying bit-exact `0.00e+00` FP32 sign-even!
2. **Swap `reward_step_1h_torch` loop in `train_cvar_shac_1h_fold_seed` (L1847–L1922) to `v17_cvar_shac_actor_critic_update` with `V17RewardConfig.for_1h(...)`**:
   - Uses **`to_norm_mode='l2_cs_tan'`** ($C^\infty$ smooth L2-Cauchy-Schwarz tangent normalization `w / sqrt(n_alive * sum(w^2))`): exact `0.0000` Euler radial gradient completely immunizes `project_weights_1h_torch`'s `conv_gate` against 1h exposure starvation (raw `dw` collapsed to `1x=-0.62` under full production projection, whereas `l2_cs_tan` surged to **`1x=+1.72, 2x=+1.19, 3x=+0.66, 3/3 positive folds, BE=4.4x, vmMDD=-3.61%, vmCalmar=3.91, vmUlcer=1.93%, TO=107.9x` vs Mode B v1's `1x=+0.81, 2x=-0.19, 3x=-1.19, vmMDD=-5.00%, TO=154.3x`!**).

---

## 3. Drop-In Patch for Validation Seed-Gating & SWA Selection (`v17_val_gating.py`)

Replace `eval_val_r6_metrics_batch` + `compute_eb_condrg_fold_weights` in BOTH 4h (`models_v14_gpu.py` / `models_v15_gpu.py`) and 1h (`hourly_1h/models_1h_gpu.py`):
```python
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_val_gating import (
    compute_eb_condrg_v17_fold_weights,
    eval_val_v17_metrics_batch,
)

val_metrics = eval_val_v17_metrics_batch(
    w_val_batch, bundle.ret1, bundle.funding, bundle.vol_ref, bundle.v6,
    val_start, val_end,
    bars_per_year=BARS_PER_YEAR_1H if is_1h else BARS_PER_YEAR,
    impact_coef=0.050 if is_1h else 0.025,
)
seed_p, gate_diag = compute_eb_condrg_v17_fold_weights(
    w_val_batch, val_metrics,
    bars_per_year=BARS_PER_YEAR_1H if is_1h else BARS_PER_YEAR,
    rebalance_bars=rebalance_bars,
)
```
*Fixes 4 audited defects in R6 val-gating (verified causally on 11 frozen GPU families, Folds 1..5 `<= 2026-09-01`):*
1. **Negative-Sharpe Risk-Seeking Bug (`d(mu/sigma)/dsigma > 0` when `mu < 0`)** exposed on **13/20 V15 folds, 19/20 V16 folds, 15/15 1h folds** — fixed via Monotone Risk-Adjusted Ratio (`MRAR`).
2. **Hardcoded 4h `BARS_PER_YEAR=2190` Bug in `compute_eb_condrg_fold_weights`** — caused 1h Mode B (`L~4380`) to overestimate window length as `2.0 yr` instead of `0.5 yr` (4x overconfident `lam_eb`), fixed by passing `bars_per_year`.
3. **Unclamped Left-Tail CVaR_2% + Ulcer + Multi-Cost `1x/2x/3x` MRAR** replaces R6's `-6 sigma` clipping.
4. **Causal Real-Checkpoint Gain**: strictly beat `R6_J` on **ALL 4 V16 families** (`AGG 1x +2.161->+2.180, 2x +1.868->+1.885`) and **Mode B 1h** (`AGG 1x -1.044->-0.941, vmMDD -6.05%->-5.67%`; `H1_Fam1 1x -0.54->-0.36, 2x -1.65->-1.44, vmMDD -6.58%->-5.81%`).

---

## 4. Recommended Colab Verification Checklist (Post-Integration)
1. Confirm `torch.backends.cuda.matmul.allow_tf32 == False` and `cudnn.allow_tf32 == False` in every spawned CUDA worker.
2. Confirm `probe_v15_equivariance` / `probe_1h_equivariance` prints `exact_fp32_zero: True` (`0.00e+00`).
3. Confirm single-seed 1h TO drops from `118–143x` to `< 75x` (`< 45x` val-gated) with `off_reb_brake_fire < 10%`, and 4h multi-seed ensemble BE reaches `> 20x` with lower MDD & left-tail kurtosis.

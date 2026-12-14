# Opt-05 Round 1 Summary — V15/V16 & 1h Gradient Audit + V17 Differentiable Tail-Convexity & Drawdown-Duration Loss

> Workspace: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent05_reward_cvar/`
> Data Scope: Strictly frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz`, `u16_binance_1h_bundle.npz`) and Fold-0 pre-2024 train/purged-val only.
> Verification: `pytest test_v17_reward_loss.py` — **13/13 PASSED** (`0.00e+00` FP32 sign-even loss, `0.00e+00` sign-odd grad, `0.00e+00` dead-coin masking, `< 1e-6` coin-perm invariance, zero NaN/Inf at `±30%/±60%/±95%` crashes).

---

## 1. Exact Mathematical & Gradient Audit Findings (V15/V16 4h & Mode B 1h)

Running exact PyTorch autograd attribution on real Fold-0 training trajectories (`B=32, H=24`, `StreamNormSimplexV15Actor` & `StreamNorm1HActor`) uncovered **4 root-cause structural defects** in the current CVaR-SHAC reward:

1. **Myopic 1-Bar Equity/Peak/Ulcer Gradient Severing (13x–20x Signal Loss)**:
   - `reward_step_v15_torch` (L801) and `reward_step_1h_torch` (L1059–1061) `.detach()` `equity`, `peak`, and `ema_dd` every step.
   - Measured `ulcer_pen` gradient ratio vs `r_bud`: **`0.10%` (1/966th)** in 4h and **`0.011%` (1/9,400th)** in 1h!
   - Simply attaching the trajectory state boosts Ulcer gradient **13.3x** normally (**19.9x** under `-30%` crash) in 4h and **17.8x** in 1h.
2. **Two Mathematically Dead Reward Terms (`0.0000` Gradient Every Epoch) + `-12σ` Clamp Death**:
   - `conc_pen` (HHI): `rel_share_cap=0.105` enforces $\mathrm{HHI} \le 0.105$, strictly below `hhi_free = 1/(0.45*16) = 0.1389` $\implies \mathrm{relu}(\mathrm{HHI} - \mathrm{hhi\_free}) \equiv 0$.
   - `net_pen`: `_project_c0_v15_zc_torch` enforces $|net| \le 0.05 < \text{net\_free} = 0.06 \implies \text{identically } 0$.
   - `r_risk = r_raw.clamp(-12, 12)` kills quadratic variance/downside gradients on extreme crashes beyond `-12σ`.
3. **Why `Hier2L_Balanced` Has `kurt ~ 30-32` (`V16_Fam1 kurt = 41.7`) & `JulAug26` Squeeze Drops**:
   - Empirical worst-bar forensics on `V16_Hier2L_Bal` (`skew=+1.76`, `excess_kurt=29.36`) and `V16_Fam1` (`skew=+2.15`, `excess_kurt=41.66`, `JulAug=-1.45`) show **77%–93% of every `-5σ..-9σ` crash bar came from ONE single coin** (`XLMUSDT -15%`, `ETCUSDT +18.9%`, `DOGEUSDT +7.5%`).
   - Meanwhile, V15's `dn_pen` is only **`1.5%`** of `r_bud` normally (**`9.5%`** even under a `-30%` crash), with ZERO asymmetric left-tail 4th-moment term and ZERO smooth idiosyncratic single-coin shock dispersion guard.
4. **Why `H1_Fam1` Exploded to `TO = 118–143x` per seed despite `w_cost_extra = 1.20`**:
   - Per-seed OOS turnover breakdown: `127.0x` on 6h rebalance bars (`mod6 == 0`, rotating ~114% of gross every 6h!) + `16.2x` on off-rebalance hours where 1h SqueezeBrake fires `30.1%` of ALL hours (`43.8%` at init).
   - Gradient cause: total 1h cost gradient (`base_cost + cost_pen`) is only **`5.5%`** of `price_term` (`0.706` vs `13.081` = **18.5:1 gradient drown**), linear `L1` fee imposes zero convex penalty on 6h sign flips, `h_step=0` has free entry, and random `cost_jitter` (`0.7..2.0x`) never stresses `3x` cost.

---

## 2. V17 Differentiable Objective Architecture (`v17_reward_loss.py`)

All 5 V17 innovations are **bit-exact `0.00e+00` FP32 sign-even invariant**, **FP64-accumulated coin-permutation invariant (`< 1e-6`)**, and **NaN/Inf-proof** through `±95%` crashes:

1. **Attached Log-Equity Drawdown-Duration & Max-DD SoftMax (`compute_attached_dd_trajectory`)**:
   - Smooth log-return `smooth_log_return` + exact `cummax` peak (verified **exact `0.0000` gradient** on pre-peak gains, monotonically decaying negative recovery gradients on post-peak underwater bars!).
   - Smooth Max-DD SoftMax: $\mathrm{SoftMaxDD}_\beta = (\mathrm{logsumexp}(\beta \tilde{d}_t) - \log H)/\beta$, quadratically penalized (zero vol collapse at 0-DD).
   - Duration-Weighted Ulcer: $\frac{1}{H}\sum_t \phi_2(\tilde{d}_t)\cdot(1 + \alpha_{\mathrm{dur}}\cdot \mathrm{cum\_uw}_t / H)$.
2. **Asymmetric Downside-Semivariance & Smooth Left-Tail 4th-Moment Penalty**:
   - Pseudo-Huber bounded semivariance `smooth_bounded_quad` + Huberized left-tail quartic $\psi_4(u) = u^4 / (1 + (u/M_4)^3)$ for $u = \mathrm{relu}(-z - 1.25)$.
   - **Identically `0.0`** on the entire positive right tail (preserves positive upside skew `> +1.0`!), true quartic $O(u^4)$ in $[-5\sigma, -1.25\sigma]$, bounded linear slope $M_4^3$ as $z \to -\infty$ (zero gradient death & zero explosion!).
3. **Deterministic Multi-Cost Stress Curriculum (`0.50*L(1x) + 0.35*L(2x) + 0.15*L(3x)`)**:
   - Evaluates the full nonlinear DD/tail trajectory at `1x`, `2x`, and `3x` cost simultaneously with ZERO extra actor forward passes (plus optional dynamic early$\to$late ramp), exploiting Jensen convexity to push Breakeven cost multiple `> 20x`.
4. **Smooth Squeeze-Dispersion Guard + Active HHI Breadth**:
   - Continuous asymmetric idiosyncratic dispersion `sum_i phi_2(|w_i r_i|/bar_vol) * (1 + 1.5*sig(-p_i/0.5))` + single-coin 4th-moment blowup guard `idio_tail4` activating above `0.55 * bar_vol` (silent for diversified coins, **1.46x `r_bud` gradient surge** on single-coin `-30%` blowup!).
   - Fixes dead `conc_pen` with `hhi_free_frac = 0.72` (`hhi_free = 0.0868 < rel_share_cap = 0.105`).
5. **Time-Scale Invariant Convex Turnover Guard + Scale-Free Smooth Entropic-CVaR DRO**:
   - Per-coin quadratic whipsaw penalty `to_quad_pen` + annualized trajectory turnover budget barrier `to_budget_pen` (`28x` 4h / `32x` 1h) delivering **`0.80x` restoring gradient** when 1h TO hits `100x` and **`0.00x`** once `TO <= 32x`.
   - Scale-free standardized Entropic-CVaR DRO (`s_scale = std(ep_val).detach().clamp(min=1.0)`) preventing single-outlier gradient blowups.

---

## 3. Verified Gradient Ratios & Fold-0 Purged Val Micro-Benchmark

| Term (ratio vs `r_bud`) | V15 (4h Norm) | **V17 (4h Norm)** | **V17 (4h -30% Crash)** | 1h Mode B (Norm) | **V17-1h (Norm @100x TO)** |
|---|---:|---:|---:|---:|---:|
| `r_bud` (return driver) | `1.000` | **`1.000`** | **`1.000`** | `1.000` | **`1.000`** |
| Attached DD (`maxdd+ulcer+vel`) | `0.032` (`ulcer=0.001`) | **`0.347`** | **`0.556`** | `0.011` (`ulcer=0.0001`) | **`0.155`** |
| Downside + Left-Kurt4 | `0.015` (`kurt4=0`) | **`0.041`** | **`0.50+`** | `0.012` (`kurt4=0`) | **`0.045`** (`0.358` crash) |
| Squeeze-Dispersion + `sq_roll/1` | `0.036` | **`0.268`** | **`2.663`** | `0.049` | **`0.373`** (`1.388` crash) |
| Cost + Convex TO Guard | `0.022` | **`0.226`** | **`0.175`** | `0.055` | **`1.049`** (`0.088` once TO<=32x) |
| Active HHI Breadth | `0.000` (DEAD) | **`0.006`** (LIVE) | **`0.005`** | `0.000` (DEAD) | **`0.004`** (LIVE) |

**Fold-0 Purged Val Micro-Benchmark (52-feature odd linear policy, 30 steps, strictly `<= 2024-01-01`)**:
- **V15**: `0x/1x/2x/3x SR = +1.43 / +1.08 / +0.72 / +0.36`, `BE = 4.02x`, `Ret = +11.2%`, `MDD = -5.57%`, `Calmar = 2.01`, `Ulcer = 2.56%`, `TO = 84.6x`, `Skew = +1.13`, `ExKurt = 13.61`, `CVaR5% = -49.0 bps`, `Worst5 Top-1 Coin Share = 79.6%`.
- **V17**: `0x/1x/2x/3x SR = +1.73 / +1.38 / +1.04 / +0.70` (**`+0.31/+0.32/+0.34`**), `BE = 5.04x`, `Ret = +14.7%` (**`+3.5%`**), `MDD = -6.01%`, `Calmar = 2.45` (**`+22%`**), `Ulcer = 2.47%`, `TO = 81.0x`, `Skew = +1.05` (preserved!), `ExKurt = 12.05` (**`-11.5%`**), `CVaR5% = -47.6 bps`, **`Worst5 Top-1 Coin Share = 58.8%` (`-20.8 pp`!)**.

## 4. Next Round (Round 2) Plan
1. Run 1h Fold-0 purged val micro-benchmark proving V17-1h suppresses `H1_Fam1`-style `100-143x` TO to `< 35x` and turns 1h `1x/2x` Sharpe positive.
2. Sweep Pareto frontier of `(w_to_budget, w_to_quad, w_maxdd_softmax, w_left_kurt4, w_idio_tail4)` across Fold 0..2 pre-OOS / purged-val windows to simultaneously push **BE > 15-20x**, **MDD < V15**, and **excess kurtosis down further** without losing Sharpe/return.
3. Audit **critic target alignment** (how non-additive trajectory DD/Ulcer penalties interact with `EvenQuantileCritic10V14` & `CVaR1HCritic` GAE quantile targets) and draft exact drop-in Colab patch blueprints for `train_v17_gpu.py` & `hourly_1h/models_1h_gpu.py`.

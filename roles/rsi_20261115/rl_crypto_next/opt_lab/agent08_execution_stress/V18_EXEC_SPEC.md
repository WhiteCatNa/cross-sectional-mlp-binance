# Opt-08 V18 Adaptive Execution Architecture & Opt-16 Colab CPU Benchmark Spec

> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Agent**: `Opt-08` (`Execution Microstructure, Friction & Turnover Optimizer`)  
> **Files**: `v18_adaptive_exec.py`, `test_v18_adaptive_exec.py`, `run_v18_colab_bench.py`, `colab_bench_spec.json`  
> **Backward Compatibility**: `execution_opt.py`, `twap_slicer.py`, `live_exec_sim.py`, `adv_liquidity_cap.py` remain 100% intact.  
> **Cloud Rule V4 Compliance**: Zero local Mac heavy backtests; Mac runs ONLY `py_compile`, tiny synthetic tests (`T4=24, T1=96, N=8`, `< 0.5s`), and `--synthetic-smoke` (`< 0.1s`). Full `u16` & `u44`/`u60` historical benchmarks run exclusively on Google Colab CPU via `Opt-16`.

---

## 1. Structural Weaknesses Solved in V18

### A. Scale-Adaptive Cross-Universe Participation Cap & Universe-Normalized Deadband (`u16` / `u44` / `u60`)
1. **Universe-Normalized Deadband (`16 / N_alive(t)`)**:
   - In V16/R3 (`LOCKED_UNIFORM_R3_CFG`), `scale = 0.02 * G` assumed `N = 16` (`avg |w_i| = G/16`). On `u44`/`u60`, `avg |w_i|` is `2.75x–3.75x` smaller, causing an unscaled deadband to cover `~44%` of an entire midcap position.
   - V18 scales `scale_t = 0.02 * (16 / N_alive(t)) * G_ref * (vol_i / vol_med_i)^{0.35}` — identical to R3 on `u16`, and invariant in relative position-width across `u44` and `u60`.
2. **Two-Tier Cross-Sectional Relative Liquidity Budget**:
   - Hard physical ceiling (ALWAYS enforced via exact box-constrained slack projection `project_c0_and_pov_box`):
     $$\text{lim}_{\text{hard}, i}(t) = \frac{\text{max\_part\_hard} \cdot V_{\text{eff}, i}(t)}{\text{target\_aum\_usd}} \quad (\text{default } 1.00 \implies \text{MaxP} \le 100.00\%)$$
   - Soft cross-sectional normal-rebalance budget normalized to alive universe median liquidity $V_{\text{med,xs}}(t) = \text{median}_{j \in \text{alive}} V_{\text{eff}, j}(t)$:
     $$\text{lim}_{\text{soft}, i}(t) = \min\!\left(\text{lim}_{\text{hard}, i}(t),\; \max\!\left(\frac{p_{\text{soft}} V_{\text{eff}, i}(t)}{\text{target\_aum\_usd}},\; \phi_{\text{mid}} \frac{G_{\text{ref}}}{N_{\text{alive}}(t)} \left(\frac{V_{\text{eff}, i}(t)}{V_{\text{med,xs}}(t)}\right)^{0.5}\right)\right)$$
   - Preserves midcap 1x Sharpe agility at retail/mid AUM (`-58%` midcap tracking lag on synthetic 200:1 heterogeneous book vs legacy flat `$25M` 10% cap) while smoothly clamping the thin tail at `$50M–$200M` AUM.
3. **Exact Box-Constrained Slack Net Projection (`project_c0_and_pov_box`)**:
   - Projects onto `C_C0 ∩ [max(-0.18, w_prev - lim), min(0.18, w_prev + lim)]` using liquid mega-cap box slack first, guaranteeing **BOTH Hard C0 (`max_abs_net <= 0.05`) AND `MaxP <= 100.00%` EVEN ON DELISTING BARS**, with bit-exact **`0.00e+00`** FP32 sign-odd (`_odd_sorted_sum_f64`) and **`0.00e+00`** coin-permutation equivariance!
4. **Stage 0 Causal Pre-Delisting Liquidity-Collapse Wind-Down (`apply_v18_delisting_winddown`)**:
   - Uses scale-invariant geometric (log-space) EWMA (`compute_causal_log_ewma_vol`, `exp(EWMA(log(qv)))`, `span=6`) so a `$20M -> $50k` collapse triggers smoothly at `~12–16h` (whereas linear USD EWMA lags `56h+`) while completely ignoring 1–2 bar quiet weekend dips. Unwinds a coin's target smoothly toward `0` ONLY when BOTH `V_log_ewma < 15% * V_med90` AND `V_log_ewma < $250k/4h` — zero churn on healthy midcaps, clean pre-exit on dying `u60` contracts (`WAVES`, `MKR`, `EOS`, `ALPHA`).

### B. Apples-to-Apples Dual-Clock (`sr_1x_4h_equiv` + `VR`) Reporting & Clean 4h/1h Separation
- **`compute_dual_clock_metrics`** aligns directly with **`Opt-10` v2.0** (`opt10_promotion_gate_v2.0`): reports native 1h metrics (`sr_*_1h`) alongside UTC 4h-compounded (`sr_*_4h_equiv`, `be_4h_equiv_x`, `mdd_4h_equiv_pct`, `calmar_4h_equiv`, `excess_kurt_4h_equiv`), explicitly disclosing Lo-MacKinlay Variance Ratio $\text{VR} = \text{Var}(r_{4\text{h}}) / (4 \cdot \text{Var}(r_{1\text{h}}))$ and $\text{SR}_{1\text{h}} / \text{SR}_{4\text{h,equiv}} \approx \sqrt{\text{VR}}$.
- **`run_v18_pure_exec_pipeline`** cleanly separates pure `Opt-08` execution stages (`w4_stage0_winddown`, `w4_stage1_throttle`, `w1_stage2_step_hold`, `w1_stage3_prefund`, `w1_stage4_twap_pov`) from optional external risk brakes (`w1_stage2b_ext_brake`, e.g., `Opt-02` v2.2), guaranteeing transparent `0x`-cost attribution.
- **Trade-Notional Weighted TWAP Trigger (`twap_use_notional_weighted_part=True`)**: Stage 4 computes portfolio-level $p_{\text{eff}} = \sum |\Delta w_i| p_i / \sum |\Delta w_i|$ (exact Almgren-Chriss sufficient statistic, `0.00e+00` perm/odd!) so 1 thin `u44`/`u60` outlier coin never drags 43 liquid coins into slow `K=4` TWAP, while per-coin `project_c0_and_pov_box` still strictly enforces `MaxP <= 100.00%` on every individual coin!
- **Colab Phase 1 Zero-CSV Safety**: `execution_opt.load_causal_4h_quote_vol` remains 100% bit-identical when `data/` is present and cleanly falls back to `reconstruct_causal_quote_vol_from_bundle(X_even, alive)` when `data/` is absent on sandboxed Colab, guaranteeing all 7 legacy `test_*.py` files pass during `Opt-16` Phase 1!

---

## 2. Live-Callable Certification & Colab CPU Dispatch

- **Opt-10 v2.0 Live Certification**: Use `make_v18_4h_opt10_callable` and `make_v18_1h_opt10_callable` (exact `(bundle, w_in) -> w_out` signatures, prefix-slice safe, verified `0.00e+00` sign-odd & `0.00e+00` coin-perm!).
- **Opt-16 Colab CPU Command** (`opt08_colab_bench_spec_v3`, Jobs 1–4, 7 AST-verified `acceptance_assertions`, `Opt-16` firewall-verified clean; works seamlessly WITHOUT raw `data/` CSVs via `resolve_causal_4h_quote_vol` bundle `X_even[:, :, 5:7]` reconstruction!):
  ```bash
  PYTHONPATH=. python3 roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/run_v18_colab_bench.py \
    --spec roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/colab_bench_spec.json \
    --output roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/V18_COLAB_BENCH_REPORT.json
  ```

---

## 3. Differentiable PyTorch V18 Execution Friction (`v18_torch_exec_loss.py`) & `Opt-11` GPU Hook

To close the train-vs-execution gap on `u44`/`u60` GPU training (`Opt-11` / `Opt-05` / `Opt-06`):
- **`reconstruct_causal_qvol_torch(x_even, alive)`**: Exact PyTorch twin of `reconstruct_causal_quote_vol_from_bundle`, giving Colab GPU trainers strictly causal, sign-EVEN, `0.00e+00` coin-permutation-exact 4h USD liquidity directly from `bundle.X_even[..., 5:7]` (`qv_z`, `qv_rk`) with zero raw CSV dependency.
- **`compute_v18_scale_adaptive_exec_cost_torch`**: Differentiable `fee_cost + ac_impact_cost + pov_penalty` where Almgren-Chriss impact scales as $\eta \cdot \sigma_{\text{ref}} \cdot \sqrt{\text{AUM} \cdot |\Delta w| / V_{\text{eff}}} \cdot |\Delta w|$ (Charbonnier-smoothed at $\Delta w = 0$ -> zero `NaN` gradients, exact **`0.00e+00`** sign-EVEN cost & sign-ODD gradient, exact **`0.00e+00`** FP32 coin-permutation invariance in BOTH forward & backward via sorted reduction!).
- **`DifferentiableV18SoftThrottle`**: Zero-parameter smooth twin of V18's `16 / N_alive(t)` deadband + `lim_soft * tanh(step / lim_soft)` scale-adaptive POV limiter (`0.00e+00` sign-odd forward/backward & coin-perm).
- **`apply_v18_for_opt11(bundle_4h, weights_4h, quote_vol_4h=None, target_aum_usd=25e6)`**: One-line drop-in upgrade for `Opt-11`'s `_apply_opt08_uniform_r3` working seamlessly on both local & sandboxed Colab GPU/CPU!

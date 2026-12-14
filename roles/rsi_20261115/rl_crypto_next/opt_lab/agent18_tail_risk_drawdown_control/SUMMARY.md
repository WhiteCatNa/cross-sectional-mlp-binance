# Opt-18 Summary — Un-Levered Scale-Down-Only Tail-Kurtosis & Drawdown Velocity Shield (Round 3)

- **Agent**: `Opt-18` (`Un-Levered Scale-Down-Only Tail-Risk & MDD Control Lab`)
- **Workspace**: `roles/rsi_20261115/rl_crypto_next/opt_lab/agent18_tail_risk_drawdown_control/`
- **Deliverables**:
  - `scale_down_tail_shield.py` — Unified online step-by-step (`TailShieldOnline.step` + exact JSON `state_dict()`/`load_state_dict()`) + batch NumPy (`apply_scale_down_tail_shield` / `apply_scale_down_tail_shield_bundle`) + Batched/Online PyTorch (`ScaleDownTailShieldTorch.init_state` / `.step` / `.forward`), symmetric `NaN`/`+/-Inf`/degenerate-bar hardening, Heavy-Side Hard C0 projection, 4 presets (`balanced`, `fortress`, `light_guard`, `for_1h`), reference pro-cyclical vol-target comparator, and `Opt-16`-compatible Colab CPU CLI runner (with local Cloud Rule V4 safety guard).
  - `test_scale_down_tail_shield.py` — **10/10 pytest PASS in 1.73s** (`T <= 96, N <= 8`, zero historical bundle loads on Mac).
  - `colab_bench_spec.json` — Exported Colab CPU benchmark matrix for `Opt-16` (`u16` & `u60`, strictly `<= 2026-09-01`, `firewall_ok=True`, 7/7 symbols verified via `Opt-16`'s `remote_optlab_suite.py`, 2 CPU commands extracted).
  - `ROUND_1_REPORT.json`, `ROUND_2_REPORT.json`, `ROUND_3_REPORT.json` — Full multi-round synthetic stress, 12-seed Monte Carlo, and 7-point plateau audit artifacts.
- **Cross-Lab Integration Verified (Read-Only)**: `Opt-11` (`agent11_v18_integrator/models_v18_gpu.py`) already imports `TailShieldConfig` and `apply_scale_down_tail_shield_bundle` cleanly; all public signatures remain 100% backward-compatible.

---

## 1. Mathematical Architecture & Round 2 Breakthroughs

To eliminate pro-cyclical vol-target leverage chasing (`max_mult > 1.0`) and static-drift amplification, the shield enforces a hard contraction bound on every bar $t$:

$$0.0 \le s_{\min} \le s_t \le 1.0, \qquad w_t^{\text{out}} = s_t \cdot \Pi_{\mathrm{C0}}(w_t)$$

### Four Strictly Causal ($\le t - \text{lag}$), `0.00e+00` Sign-Even, Scale-Free Risk Pillars
1. **Pillar 1 — Downside-Tilted EWMA Realized Variance Ceiling & 4th-Root Time-Matched Asymmetric Tail-Kurtosis (Round 2 Upgrade)**:
   - Exploits the exact algebraic identity that portfolio return $r_t^{\text{unit}} = \hat{w}_{t-1}^\top (r_t - f_t)$ is **bit-exact `0.00e+00` sign-even** under simultaneous $(-w, -r, -f)$!
   - Uses full `1.0` weight on negative-return energy and `var_upside_weight=0.50` / `kurt_upside_weight=0.25` on positive-return energy, analytically normalized by exact Gaussian baselines $M_2 = \frac{1+\lambda_v}{2}$ and $M_4 = \frac{3(1+\lambda_k^2)}{2}$ so calm Gaussian ratios remain strictly unbiased at `1.000`.
   - **Exact $p$-Root Time-Constant Matching**: Because $m_4(t)^{1/4}$ decays with effective halflife $4 \cdot h_k$, setting $h_k = h_{\text{fast}} / 2$ matches the exact amplitude decay halflife $2 h_{\text{fast}}$ of $\sqrt{v_{\text{fast}}(t)}$ — eliminating multi-day post-crash kurtosis hangover with **zero extra parameters**!
   - Sensed on the unshielded unit-gross direction $\hat{w}_t = w_t^{\text{base}} / \|w_t^{\text{base}}\|_1$ (zero self-blinding feedback loop; **`0.0000` scale drift on calm 3x gross ramps**).
   - Optional absolute annualized vol ceiling $\min(1.0, \sigma_{\text{ceil}} / \hat{\sigma}_{\text{port,ann}})$ strictly $\le 1.0$.
2. **Pillar 2 — Cross-Sectional $L_2/L_4$ Dispersion Spike Guard**:
   - Symmetric fast/slow EWMA of $d_t = \sqrt{\max((d_t^{\text{cs},2})^2, (d_t^{\text{cs},4})^2) + \eta_{\text{sys}}^2 \bar{z}_t^2}$ on vol-normalized returns $\tilde{z}_{t,i} = r_{t,i}/\sigma_{\text{ref},t,i}$. Catches both single-coin short squeezes ($L_4$ across $N \in \{8,16,60\}$) and systemic liquidation cascades ($|\bar{z}_t|$) with zero peak-hold upward bias.
3. **Pillar 3 — Shadow+Shielded Drawdown Velocity & Vol-Normalized Depth**:
   - Tracks EWMA of $\max(\Delta D_t^{\text{out}}, \Delta D_t^{\text{raw}}) / \sigma_{t-1}^{\text{slow}}$ (shadow max prevents premature re-entry while unshielded alpha is still crashing) plus normalized shielded drawdown depth $D_t^{\text{out}} / \sigma_{\text{ann},t-1}^{\text{slow}}$.
4. **Pillar 4 — Bounded Rational Contraction + Instantaneous Calm-Bar Confirmation Hysteresis (Round 2 Upgrade)**:
   - Smooth Lipschitz-1 contraction $s_t^{\text{raw}} = \mathrm{clip}\!\left(s_{\text{abs},t}\cdot\left(s_{\min} + \frac{1-s_{\min}}{1+U_t}\right), s_{\min}, 1.0\right)$ with zero sharp explosive exponents.
   - Instantaneous single-bar calm confirmation ($e_{\text{asym}}/v_{\text{slow}} \le 2.25^2$, $d_{\text{inst}} \le \theta_{\text{disp}}$, $d_{\text{imp}} \le 1.80\sigma$) decouples dead-cat cooldown (`cooldown_bars=4`) from slow EWMA decay: guarantees **`0.0000` upward whipsaw** on any 1–3 bar dead-cat bounce while unlocking smooth slew-limited recovery promptly once genuine calm sustains.
5. **True Online Step-by-Step Parity (Round 2 Upgrade)**:
   - Both `TailShieldOnline.step()` (NumPy) and `ScaleDownTailShieldTorch.step()` (PyTorch) run strictly O(N) bar-by-bar with **`0.00e+00`** batch-vs-online parity.

---

## 2. Verified Invariants (`pytest -q` -> 8/8 PASS in 1.92s, `T <= 96, N <= 8`)

| Invariant | Verified Bound | Scope |
|---|---|---|
| Strict Scale-Down-Only | `0.0 <= scale_floor <= scale_t <= 1.0` | All 10 presets/configs (incl. `for_1h`, `scale_floor=0.0`, `ezc=True`) |
| Sign-Odd Equivariance (`w(-r,-f,-w) == -w(r,f,w)`) | **`0.00e+00` exact** | NumPy & PyTorch, `ezc in {F,T}`, `lag in {0,1}`, `kurt_up in {0.0,0.25,1.0}` |
| Causal Prefix Invariance (`< t0`) | **`0.00e+00` exact** | `lag=0` and strict `lag=1` (`<= t0` unchanged) |
| Online Step-by-Step vs Batch Parity | **`0.00e+00` exact** (NumPy), `< 1e-11` (PyTorch FP64) | `lag in {0, 1}`, batched `B=2` |
| Hard C0 Compliance | `max_coin<=0.18`, `max_gross<=2.0`, `max_abs_net<=0.05` (`0.0` EZC), `dead==0`, `pre_oos==0` | All 10 presets |
| Coin-Permutation Equivariance | `< 1e-6` weights, `< 1e-10` scale | `N=8` random permutation |
| Zero Static-Drift Amplification | `max_gross_out == 0.5200 == base_gross` (`1.000x`) | Contrast: Pro-cyclical VT amplified `2.50x` (`1.2600`) |
| Cloud Rule V4 Local Guard | Raises `RuntimeError` without `OPTLAB_REMOTE_COLAB=1` | Verified via pytest + synthetic dry-run CLI |

---

## 3. Round 1 -> Round 2 8-Regime Synthetic Stress Progression (`T=96, N=8`, `ROUND_2_REPORT.json`)

| Stress Regime | Unshielded Raw | Comparator (VT `2.5x` / No-Hyst / Sym) | Opt-18 Round 1 | Opt-18 Round 2 | R2 Gain |
|---|---|---|---|---|---|
| **R1 Calm Gaussian Alpha** | SR `+21.99`, MDD `-0.65%` | — | `96.6%` at `1.0`, TV `0.181`, SR `+22.00` | **`97.7%` at `1.0`, TV `0.094` (-48%), SR `+22.00`** | Near-exact pass-through (`mean_s=0.9992`) |
| **R2 Vol-Target Trap** | MDD `-21.41%`, Ret `-16.57%` | VT: MDD `-9.62%`, Ret `-7.86%`, `exK=46.94`, TO `1205x` | MDD `-8.41%`, Ret `-6.41%`, `exK=17.17` | **MDD `-8.20%`, Ret `-5.98%`, `exK=17.03` (-63.7% vs VT), TO `964x`** | Better MDD (+13.2pp vs Raw, +1.4pp vs VT) & Ret (+1.9pp vs VT) |
| **R3 Dead-Cat Bounce** | SR `-5.68`, Ret `-8.00%`, MDD `-16.36%` | No-Hyst: MDD `-6.44%`, TV `1.560` | SR `+1.29`, Ret `+0.83%`, MDD `-6.58%`, Calm `3.53` | **SR `+2.20`, Ret `+1.48%`, MDD `-6.39%`, Calm `6.99`, bounce whipsaw `0.0000`** | **+0.91 SR, +77% Ret, 2x Calmar, better MDD, 0.000 whipsaw** |
| **R4 CS Dispersion Squeeze** | MDD `-2.29%`, `exK=13.32` | — | MDD `-1.73%`, `exK=4.19` | **MDD `-1.73%`, `exK=3.67` (-72.4% vs Raw)** | Sharper squeeze kurtosis cut |
| **R5 Persistent Chop Bleed** | MDD `-26.13%`, Ret `-25.45%` | — | MDD `-16.46%`, Ret `-15.76%` | **MDD `-15.01%` (+11.1pp), Ret `-14.28%`, TO `-27.5%`** | +1.45pp extra chop MDD reduction |
| **R6 Static-Drift Zero-Alpha** | `gross=0.5200` | VT: `max_gross=1.2600` (`2.50x`) | `max_gross=0.5200` (`1.000x`) | **`max_gross=0.5200` (`1.000x` exact)** | Zero static-drift amplification |
| **R7 Pos-Skew Windfall** | — | Sym: Ret `+9.31%`, Calm `923.5`, `u_k=0.513` | — | **Asym: Ret `+10.50%` (+1.19pp), Calm `1246.8` (+35%), `u_k=0.305` (-41%)** | Preserves positive-skew alpha with `0.00e+00` oddness |
| **R8 3x Gross Ramp + Triple Cascade** | MDD `-17.41%`, Ret `-15.71%` | — | — | **MDD `-6.32%` (+11.1pp), ramp drift `0.0000`, 2-bar & 3-bar bounce whipsaw `0.0000`** | Exact gross-ramp invariance + multi-wave anti-whipsaw |

---

## 4. Round 3 Production Hardening, 12-Seed Monte Carlo & 7-Point Flat Plateau (`ROUND_3_REPORT.json`)

1. **Exact JSON Checkpoint Pause/Resume (`state_dict()` / `load_state_dict()`)**:
   - Mid-crash pause (`t=31`), JSON round-trip, and stream resume matches uninterrupted batch output with **`0.00e+00`** exact weight and scale error across both `lag=0` and `lag=1`.
2. **Symmetric `NaN` / `+/-Inf` / Degenerate-Bar Hardening (NumPy & PyTorch)**:
   - Corrupted `NaN`/`+Inf`/`-Inf` ticks in `ret1`, `weights`, `vol_ref`, `funding`, all-dead-coin bars, and single-alive-coin bars never emit `NaN`/`Inf`, maintain `0.0 <= scale_t <= 1.0`, and preserve **`0.00e+00`** sign-odd equivariance.
3. **12-Seed Monte Carlo (`T=64, N=8`, Vol-Target Trap + Dead-Cat Bounce)**:
   - Mean MDD: Raw **`-15.05%`** -> Pro-Cyclical VT **`-8.41%`** -> Opt-18 Shield **`-6.64%`** (**+8.40pp vs Raw, +1.76pp vs VT; 12/12 win rate**).
   - Mean Excess Kurtosis: VT **`32.63`** -> Opt-18 Shield **`19.30`** (**-40.9% vs VT; 12/12 win rate**).
   - Mean Turnover: VT **`1013x`** -> Opt-18 Shield **`827x`** (**-18.4%**).
   - Dead-cat bounce upward whipsaw: **`0.0000` on 12/12 seeds**.
4. **7-Point `+/-15%` Flat Parameter Plateau (`var_ratio_th`, `kurt_th`, `cooldown_bars in {2,4,6}`)**:
   - Raw MDD `-17.78%` -> all 7 points lie strictly in **`[-7.73%, -7.68%]`** (**`mdd_std = 0.0162%`**!), all with **`0.0000` dead-cat bounce whipsaw**.

Ready for `Opt-16` Colab CPU historical bundle benchmarking (`u16` & `u60`, strictly `<= 2026-09-01`) and `Opt-11` V18 synthesis.

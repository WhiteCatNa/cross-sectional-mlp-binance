# Supervised 10-Agent Continuous Optimization Charter (`opt_lab/`)

> Coordinator: Main Agent | Continuous Supervisors: Auditor 1 (Quant/Causality/Anti-Overfit) & Auditor 2 (Infra/GPU/Integrity/Scope)
> Model Policy: 100% `neon-4-high` (`Model="inherit"`).

## 1. Strict Supervision & Safety Rules (ALL 10 Agents MUST Obey)
1. **Isolated Workspace Only**: Agent `k` (`01..10`) may ONLY create/edit files inside its OWN folder:
   `roles/rsi_20261115/rl_crypto_next/opt_lab/agent{k}_<slug>/`
   NEVER edit core files (`models_v*.py`, `train_v*.py`, `hourly_1h/*.py`, `runs/rl_crypto_*.json`, `checkpoints/rl_crypto_next/*.npz`, `RL_CRYPTO_NEXT_SUMMARY.md`) directly! Instead, write runnable, unit-tested standalone modules, patch blueprints, JSON benchmark reports, and `HANDOFF_ROUND_<r>.md` inside your own `agent{k}_*/` folder. Coordinator integrates supervisor-approved winners cleanly!
2. **ZERO Blind-Lockbox Peeking (CRITICAL ANTI-OVERFIT LAW)**:
   - **STRICTLY FORBIDDEN** to read, load, or tune on ANY file inside `roles/rsi_20261115/rl_crypto_next/blind_oos_audit/` or `checkpoints/rl_crypto_next/blind_oos_audit/` (`u16_4h_blind_forward_202612.npz`, `unseen16_4h_blind_bundle.npz`, or `rl_crypto_blind_oos_audit_results.json`)!
   - All optimization research, ablations, and diagnostics MUST use ONLY the frozen `<= 2026-09-01` bundles (`bundles/u16_binance_4h_bundle.npz`, `bundles/u60_binance_4h_bundle.npz`, `checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz`) and existing `<= 2026-09-01` V7–V16 / Mode A / Mode B checkpoints.
   - Supervisors continuously grep `opt_lab/` for ANY reference to `blind_oos_audit` or `202612` or `unseen16`; ANY violation is an immediate `[P0 BLOCKER]`!
3. **ZERO Local CPU RL Training & ZERO Direct Colab CLI Calls**:
   - NEVER launch multi-fold RL training on local CPU, and NEVER call `/Users/jiangzhiwei/.local/bin/colab` directly (only Coordinator dispatches Colab L4/T4 GPU jobs so GPU sessions never collide).
   - Fast local CPU work IS encouraged: vectorized numpy/PyTorch micro-benchmarks (<= 60s), causal prefix & `0.00e+00` FP32 odd-symmetry/perm-equivariance unit tests, exact checkpoint post-processing/ensemble/execution evaluation on `<= 2026-09-01` `.npz` weight matrices, factor attribution, and statistical validation (SPA/DSR/PBO/CSCV).
4. **Hard Quantitative Invariants (Enforced by Supervisors & Agent 10)**:
   - `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False` in all GPU code.
   - Exact causal prefix invariance (`max_abs_diff == 0.00e+00` on `< t0` when corrupting `>= t0`).
   - Exact sign-odd equivariance (`||w(-X) + w(X)||_inf < 1e-6`, target `0.00e+00`) and coin-permutation equivariance (`< 1e-5`).
   - Hard C0 constraints: `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05` (with zero-centering), `dead_coin_max_abs_w == 0.0`, `pre_oos_max_abs_w == 0.0`.
   - Honest reporting: always report `0x/1x/2x/3x` Sharpe, BE cost mult, Ann Ret, MDD, Calmar, TO/yr, ex-TRX 1x, XRP%, Bear SR, JulAug26 squeeze SR, positive coin count, and bootstrap CI / DSR where applicable. Never cherry-pick!
5. **Protected Paths (NEVER TOUCH)**:
   `paper_eswa/`, `multi_asset/`, `data/`, `causal_data.py`, `evaluators.py`, `runs/unified_*`, frozen 4h bundles (`bundles/u16_binance_4h_bundle.npz`, `bundles/u60_binance_4h_bundle.npz`), and NEVER run `git commit` or `git push`.

## 2. Continuous Non-Stop Iteration Protocol
- Every optimization agent runs **continuously across multiple rounds (Round 1, Round 2, Round 3, ...)** until Coordinator sends `STOP`:
  - Each round: (a) Diagnose current bottleneck using real repo code & checkpoint artifacts -> (b) Implement a concrete, testable improvement in your own `agent{k}_*/` folder -> (c) Run real local verification/benchmarks/pytest (<= 60s per command) -> (d) Write `ROUND_<r>_REPORT.json` & `ROUND_<r>_SUMMARY.md` -> (e) Send concise structured report to Coordinator (`send_message`) -> (f) Wait briefly via `schedule(DurationSeconds=90, TimerCondition='any', Prompt='Start next optimization round...')` so Coordinator/Supervisors can inject feedback or redirect you, then AUTOMATICALLY launch the next deeper optimization round!
- **Supervisors (`Auditor 1` & `Auditor 2`)**: Audit every new file/report across `opt_lab/agent{01..10}_*/` every 150s continuously until Coordinator sends `STOP`, flagging any `[P0 BLOCKER]` / `[P1 BUG]` / `[P2 RISK]` immediately!

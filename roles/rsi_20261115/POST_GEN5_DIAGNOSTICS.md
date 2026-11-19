# Post-Gen5 Diagnostics (M only, NOT pre-registered, NOT eligible for promotion)

Recorded 2026-11-17 before the single locked forward_oos run. All numbers below are from
ad-hoc M-window (2024-01-01..2026-08-31) scans using the saved score panels in `runs/scores/`.
Because many variants were inspected, they carry selection bias and are recorded only as
hypotheses for a future pre-registered generation.

## Root causes identified
1. **Residual corrector learns an anti-anchor term.** Ridge beta on `zb*disagree` was stably
   negative (~-0.10 Gen3, ~-0.15 Gen5) and `corr(zb*disagree, yz7 - zb)` ≈ -0.76..-0.85 in every
   regime. Because the regression target `yz7 - zb` contains `-zb`, the state features that are
   functions of `zb` mostly learn to shrink the base score, not new alpha. The self-gate never
   closed (trailing IC 0.22 -> 0.57) because predicting `-zb` is trivially "skillful".
2. **Orthogonalised fix removes the artefact but also the gain.** Projecting targets/features
   onto the complement of `zb` drove trailing residual IC to ~0 (|ew_ic| <= 0.006); result
   `w16+ortho_resid(smRaw,ctx)` N=1.6543 / I7=2.4881 / MS=2.4815 — still below width16.
3. **Smooth iTransformer alpha is regime-specific.** Solo MS 2025Sep_2026Aug = 2.27 (> w16 2.00),
   but 2024 Neural 0.49 and 2025_JanAug Neural 1.21; corr with w16 in 2025S-26A = 0.69.
4. **Static linear blends trade Neural vs Exec.** Best Neural observed was
   `0.55*w16 + 0.20*ctx24 + 0.25*EMA0.25(smooth)` N=1.7944, but I7=2.3173 / MS=2.2989
   (both below w16 2.5037 / 2.5468). No scanned variant beat w16 on both sleeves.

## Verdict
No candidate beats width16 jointly on Neural and Iter7/Iter8 execution on M. Champion unchanged.

## Locked one-shot forward_oos (2026-09-01..2026-11-14), run once, zero tuning
Source: `forward_oos_eval.json`. Sharpe at 1x cost (all configs hit max_ex_ante_vol = 0.05 cap, not exceeded):

| Config | 1x Sharpe | 1x Return | MDD |
| --- | --- | --- | --- |
| baseline_w16_neural | -2.696 | -2.59% | -3.60% |
| baseline_iter7_vhl15 | -2.053 | -2.27% | -3.30% |
| baseline_iter8_multiscale | -1.973 | -2.21% | -3.09% |
| gen4_smooth_itrans_neural | -3.216 | -2.43% | -2.74% |
| gen4_w16_smooth_neural | -2.663 | -2.03% | -2.62% |
| gen5_meta_iter8 | -2.331 | -2.53% | -3.44% |
| gen5_meta_resid_neural | -4.051 | -3.97% | -4.26% |

Every config, baselines included, lost money in this ~2.5-month window. No RSI candidate
beat the Iter 8 baseline. The window is short, so this is weak evidence, but it supports
keeping width16 / Iter 8 as champion.

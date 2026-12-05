# ESWA figure extraction protocol

The supplied `paper_figures_spec.md` fixes the models, evaluation windows and portfolio variants before extraction. The figures use frozen walk-forward results as descriptive evidence. Newey–West inference and DSR are statistical evidence and statistical sensitivity, respectively. No training, tuning, or new evaluation window is included.

- Equity score fraction uses archived raw TS predictions on active, finite US-equity asset-days in the registered OOS calendar years. The denominator includes exact-zero scores. Equal weight and risk parity are long-only allocation references. Fig. 2b uses EMA045 for Ridge and LightGBM, PilNet for Ext7 and V26–V28 families, and PilAdp for the V24 family. Block variants for those same families are shown separately.
- Sleeve Sharpe uses the unchanged V28 simulator, EMA 0.045, one of TS, XS and WC at weight 1 and the other two at weight 0. Use the simulator's registered cost-1 statistics and default portfolio parameters.
- Newey–West stars use archived two-sided alpha p-values. Missing model-level tests are marked as unavailable. Pairwise tests address a different estimand and are excluded from the bars.
- The Fig. 4a frontier minimizes absolute maximum drawdown and maximizes Calmar over the displayed saved variants. Named stars identify the requested comparators, with frontier membership computed independently.
- Fig. 6a changes compare corresponding V28 and V27 primary slots, using saved Ex-SPY DSR at effective trial count 150. Fig. 6b pairs variants within the same family or ensemble using the saved Calmar values.

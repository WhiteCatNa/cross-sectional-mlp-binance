"""End-to-end self-test of the forward-evaluation path using the FROZEN width16 model.

If this reproduces the known baseline_16w forward Sharpe (-2.6963) through exactly the same
inference -> ensemble -> map -> replay code path that forward_eval.py uses for width32, then the
plumbing is validated; only the model weights differ in the real run.

Read-only: no training, no network, no changes to width32 state.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "roles/forward_oos_20261114"))

import pipeline as P  # noqa: E402
import torch  # noqa: E402
from xs_seq_models import TFT, predict_with  # noqa: E402

FROZEN = Path('/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/local_runs/tft_ablation_20261108_02')
REFIT = '2026-07-01'
EXPECTED = -2.6963
TOL = 1e-3


def main() -> None:
    import institutional_execution as ie
    from data_loader import load_funding_rate, load_klines
    from universe import DynamicMarket
    from xs_models import ensemble_scores

    _, _, cache = P.frozen_cache()
    torch.set_num_threads(1)
    abl = P.ablation_protocol()
    feats = np.load(P.ART / 'extended_features.npz', allow_pickle=True)
    ts = np.datetime64  # silence unused
    timestamps = np.array(feats['timestamps_ns'])
    mask = np.asarray(feats['mask'], dtype=bool)
    import pandas as pd
    idx = pd.DatetimeIndex(pd.to_datetime(timestamps))
    fwd_rows = np.flatnonzero((idx >= pd.Timestamp(P.START)) & (idx < pd.Timestamp(P.FWD_LAST_ROW)))
    paths = np.full((3, len(fwd_rows), mask.shape[1], 7), np.nan)
    for si in range(3):
        folder = FROZEN / 'jobs/tft_rank_cost_state' / REFIT / f'seed_{si}'
        model = TFT(24, d=16, n_nodes=60)
        model.load_state_dict(torch.load(folder / 'state_dict.pt', map_location='cpu', weights_only=True))
        assert sum(x.numel() for x in model.parameters()) == 52781
        for i, row in enumerate(fwd_rows):
            _, path = predict_with(model, feats['enhanced'], mask, np.asarray([row]), return_path=True)
            paths[si, i] = path[0]
        del model
    ens = ensemble_scores([ie.horizon_weighted_scores(paths[s], gamma=1.0) for s in range(3)])
    grid = np.full((len(idx), 60), np.nan)
    grid[fwd_rows] = ens
    market = DynamicMarket(list(abl['trading_symbols']), data_dir=P.DATA_LIVE, extras=True,
                           extras_lag_days=2, end=P.MARKET_END)
    data = {}
    for s in market.symbols:
        k = load_klines(s, P.DATA_LIVE)
        k.attrs['funding_events'] = load_funding_rate(s, P.DATA_LIVE).attrs['funding_events']
        data[s] = k
    exec_scores = P.map_panel_to_exec(idx, abl['training_symbols'], market, grid)
    spec = {'neural_weights': {'tft': 1.0}, 'factor_key': None, 'neural_fraction': 1.0}
    rep = ie.replay(market, data, {'tft': exec_scores}, spec, P.START, P.FWD_LAST_ROW, cost_multiplier=1, band=0.005)
    canon = P.load_canonical_metrics()
    common, _ = canon.equity_stats(rep.result.equity_curve, P.START, 10000.0)
    sharpe = float(common['sharpe_ratio'])
    out = {'expected': EXPECTED, 'reproduced': round(sharpe, 4), 'abs_diff': round(abs(sharpe - EXPECTED), 6),
           'passes': abs(sharpe - EXPECTED) <= TOL, 'decision_days': int(len(rep.decisions)),
           'note': 'width16 frozen checkpoints through the width32 forward path'}
    (HERE / 'self_test_pipeline.json').write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

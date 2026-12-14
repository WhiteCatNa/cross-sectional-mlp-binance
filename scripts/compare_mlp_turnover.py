"""Paired, offline walk-forward comparison with shared predictions and accounting."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDS = [('2023', '2023-01-01', '2024-01-01'),
         ('2024', '2024-01-01', '2025-01-01'),
         ('2025_JanAug', '2025-01-01', '2025-09-01')]


def run_pair(task):
    fold, start, end, seed, epochs, output = task
    import numpy as np
    import pandas as pd
    import torch
    import config
    from data_loader import load_all_data, align_dataframes, calculate_returns
    from features import build_feature_matrix
    from strategy import CrossSectionalMLPStrategy
    from backtest import Backtester
    torch.set_num_threads(2)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config.MLP_EPOCHS = epochs
    out = Path(output) / f'{fold}_seed{seed}'
    out.mkdir(exist_ok=True)
    began = time.perf_counter()
    with (out / 'train.log').open('w') as log, contextlib.redirect_stdout(log):
        # Truncate before feature/label engineering; no test-period observations used.
        raw = {s: df.loc[df.index < pd.Timestamp(end)].copy() for s, df in load_all_data().items()}
        data = align_dataframes(raw)
        index = next(iter(data.values())).index
        train_end = index[index < pd.Timestamp(start)][-1]
        data = build_feature_matrix(calculate_returns(data))
        # A next-observation return spanning a historical gap is not a 4h label.
        for frame in data.values():
            step = frame.index.to_series().shift(-1) - frame.index.to_series()
            frame.loc[step.ne(pd.Timedelta(hours=4)), 'return_next'] = np.nan
        strategy = CrossSectionalMLPStrategy()
        strategy.train(data, train_end_date=train_end)
        pp = strategy.predict_all(data)
        pd.DataFrame(pp).loc[start:].to_csv(out / 'predictions.csv')
        torch.save({'state': strategy.model.state_dict(), 'mean': torch.from_numpy(strategy.X_mean),
                    'std': torch.from_numpy(strategy.X_std), 'features': strategy.feature_cols}, out / 'model.pt')
        # Include the last pre-evaluation candle as a pending signal only.
        eval_data = {s: df.loc[train_end:].copy() for s, df in data.items()}
        # The engine's warm-up is unnecessary: features have the full causal history.
        config.LOOKBACK_BARS = 0
        records = []
        for multiplier in (1, 2):
            for name, policy in [('baseline', {}), ('optimized', {'retain_rank': 8, 'no_trade_band': .005})]:
                engine = Backtester(trading_fee=config.TRADING_FEE * multiplier,
                                    slippage=config.SLIPPAGE * multiplier,
                                    liquidate_at_end=True, decision_hour=0, **policy)
                # Use an absolute UTC hour so slicing never shifts daily decisions.
                pred = {s: values.reindex(eval_data[s].index).copy() for s, values in pp.items()}
                # Preserve the old default's 00:00 candle signal, now executed
                # at the following 04:00 open, identically in both arms.
                result = engine.run(eval_data, pred, start=train_end)
                m = result.metrics
                equity = result.equity_curve
                positions = result.positions_history
                trades = pd.DataFrame(result.trades)
                expected = 10000 + m['price_pnl'] + m['funding_pnl'] - m['trading_cost']
                assert abs(expected - equity.iloc[-1]) < 1e-6
                assert np.isfinite(list(m.values())).all() and equity.min() > 0
                assert pd.to_datetime(trades.timestamp).min() >= pd.Timestamp(start)
                tag = f'{name}_cost{multiplier}'
                equity.to_csv(out / f'{tag}_equity.csv')
                trades.to_csv(out / f'{tag}_trades.csv', index=False)
                positions.to_csv(out / f'{tag}_positions.csv', index=False)
                result.funding_history.to_csv(out / f'{tag}_funding.csv', index=False)
                records.append(dict(fold=fold, start=start, end_exclusive=end, seed=seed,
                    variant=name, cost_multiplier=multiplier, **m,
                    traded_notional=float(trades.value.sum()),
                    mean_gross=float(positions.leverage.mean()),
                    mean_abs_net=float(positions.net_exposure.abs().mean()),
                    first_trade=str(trades.timestamp.min()),
                    evaluation_bars=len(equity), elapsed_seconds=time.perf_counter()-began))
        (out / 'metrics.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    import pandas as pd
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        parser.error('use a fresh output directory')
    manifest = dict(folds=FOLDS, seeds=list(range(args.seeds)), epochs_cap=args.epochs,
        baseline=dict(retain_rank=None, no_trade_band=0), optimized=dict(retain_rank=8, no_trade_band=.005),
        shared_predictions=True, daily_signal='00:00 UTC candle closes at 04:00; next 04:00 UTC open execution',
        funding='raw settlement milliseconds; exact-open old units, intrabar post-open units; open-price proxy',
        costs=[1,2], initial_capital_each_fold=10000, terminal_liquidation=True,
        future_test_period_used=False, training_label_gap_filter=True,
        limitation='Historical training gaps remain in rolling-feature row windows; fixed survivor 16-symbol universe. '
                   '30-epoch initial comparison; previously inspected historical validation, not fresh OOS evidence.',
        python=sys.executable, commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                       for f in ['backtest.py','position_manager.py','data_loader.py','model.py','strategy.py']})
    (out / 'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    tasks=[(*fold,seed,args.epochs,str(out)) for fold in FOLDS for seed in range(args.seeds)]
    all_rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(run_pair,tasks):
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(out/'metrics.csv',index=False)
            print(f"Finished {rows[0]['fold']} seed {rows[0]['seed']} ({rows[0]['elapsed_seconds']:.1f}s)",flush=True)
    df=pd.DataFrame(all_rows)
    columns=['total_return','sharpe_ratio','max_drawdown','trading_cost','funding_pnl',
             'total_trades','traded_notional','mean_gross','mean_abs_net','volatility','price_pnl']
    df.groupby(['fold','cost_multiplier','variant'])[columns].agg(['mean','std']).to_csv(out/'summary.csv')
    base=df[df.variant.eq('baseline')].set_index(['fold','seed','cost_multiplier'])
    opt=df[df.variant.eq('optimized')].set_index(['fold','seed','cost_multiplier'])
    delta=opt[columns]-base[columns]
    delta['cost_reduction_fraction']=1-opt.trading_cost/base.trading_cost
    delta['notional_reduction_fraction']=1-opt.traded_notional/base.traded_notional
    delta.to_csv(out/'paired_deltas.csv')
    delta.groupby(['fold','cost_multiplier']).mean().to_csv(out/'paired_summary.csv')
    print('DONE',str(out),flush=True)


if __name__=='__main__':
    main()

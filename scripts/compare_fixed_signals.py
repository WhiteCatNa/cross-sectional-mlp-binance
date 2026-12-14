"""Frozen funding/momentum combinations versus unchanged cached MLP models."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
WINDOWS=(('2024','2024-01-01','2025-01-01'),
         ('2025_JanAug','2025-01-01','2025-09-01'),
         ('2025Sep_2026Aug','2025-09-01','2026-09-01'))
OLD=ROOT/'local_runs/mlp_compare_20261107_01'
PRIOR=ROOT/'local_runs/factor_signal_20261107_02'
_DATA=_FACTORS=_SCORES=_CACHE=None


def baseline_dir(window):
    return PRIOR/'mlp_holdout' if window=='2025Sep_2026Aug' else OLD


def initialize():
    global _DATA,_FACTORS,_SCORES,_CACHE
    from signal_research import load_inputs
    from fixed_signal_combinations import COMBINATIONS,combination_scores
    _DATA,_FACTORS=load_inputs('2026-09-01')
    _SCORES={name:combination_scores(_FACTORS,name) for name in COMBINATIONS}
    _CACHE={}


def job(task):
    window,start,end,variant,seed,cost,out=task
    import numpy as np
    import pandas as pd
    from signal_research import evaluate,rank_scores,blend_scores
    began=time.perf_counter()
    if seed<0:
        scores=_SCORES[variant]
    else:
        key=(window,seed)
        if key not in _CACHE:
            _CACHE[key]=pd.read_csv(baseline_dir(window)/f'{window}_seed{seed}'/'predictions.csv',
                                   index_col=0,parse_dates=True).astype(np.float32)
        pp=_CACHE[key]
        if variant=='current_mlp':scores=pp
        elif variant=='rank_mlp_control':scores=rank_scores(pp)
        else:scores=blend_scores(pp,_SCORES[variant.removeprefix('mlp_plus_')])
    folder=Path(out)/window;folder.mkdir(exist_ok=True)
    m=evaluate(_DATA,scores,start,end,cost,save_prefix=folder/f'{variant}_seed{seed}_cost{cost}')
    if variant=='current_mlp':
        if window=='2025Sep_2026Aug':
            expected=pd.read_csv(PRIOR/'comparison.csv').query('window==@window and variant=="current_mlp" and seed==@seed and cost_multiplier==@cost').iloc[0]
        else:
            expected=pd.read_csv(OLD/'metrics.csv').query('fold==@window and variant=="optimized" and seed==@seed and cost_multiplier==@cost').iloc[0]
        for field in ['total_return','trading_cost','funding_pnl','mean_gross']:
            assert abs(m[field]-expected[field])<1e-7,(window,seed,cost,field)
    return dict(window=window,start=start,end_exclusive=end,variant=variant,seed=seed,
                cost_multiplier=cost,elapsed_seconds=time.perf_counter()-began,**m)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    import pandas as pd
    from fixed_signal_combinations import COMBINATIONS,PRIMARY
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'preregistration.json').exists():parser.error('Use a fresh output directory')
    source=['fixed_signal_combinations.py','scripts/compare_fixed_signals.py','signal_research.py',
            'backtest.py','position_manager.py','data_loader.py','xs_features.py','universe.py','model.py','strategy.py',
            'config.py','features.py','accounting.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in source}
    # Freeze and verify the baseline before reading new comparison results.
    old=json.loads((OLD/'manifest.json').read_text())
    for f,h in old['source_hashes'].items():assert hashes[f]==h,f
    predictions=[baseline_dir(w)/f'{w}_seed{s}'/'predictions.csv' for w,_,_ in WINDOWS for s in range(5)]
    prereg=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        combinations={k:dict(v) for k,v in COMBINATIONS.items()},primary=PRIMARY,
        primary_hybrid='mlp_plus_'+PRIMARY,mlp_blend_weights=[.5,.5],windows=WINDOWS,
        directions_from='Previously recorded 2023 training screen only: max_28 +1, nr_28d +1, fund_28d -1',
        selection_rule='No reselection, weight fitting, stopping or dropping arms after validation or later results',
        primary_comparison_rule='Report both later windows and both cost levels; no claim of robust improvement unless return and Sharpe improve in BOTH windows at BOTH cost levels, without larger mean absolute maximum drawdown',
        profitability_rule='Standalone net return positive in both later windows at normal and doubled costs',
        historical_reuse='All periods were previously inspected; this is a new frozen comparison, NOT fresh independent OOS',
        policy=dict(retain_rank=8,no_trade_band=.005,decision_hour=0,terminal_liquidation=True),
        universe='same fixed 16 symbols',seeds=list(range(5)),model_epochs_cap=30,no_retraining=True,
        costs=[1,2],funding='same raw-event timing and candle-open price proxy as previous runs',
        controls=['current_mlp','rank_mlp_control'],source_hashes=hashes,
        cached_prediction_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in predictions},
        training_screen_sha256=hashlib.sha256((PRIOR/'training_screen.csv').read_bytes()).hexdigest())
    (out/'preregistration.json').write_text(json.dumps(prereg,indent=2))
    # Every fixed arm is run, regardless of the preceding window's result.
    tasks=[]
    for w,start,end in WINDOWS:
        arms=[(name,-1) for name in COMBINATIONS]
        arms += [(name,s) for s in range(5) for name in
                 ['current_mlp','rank_mlp_control']+['mlp_plus_'+k for k in COMBINATIONS]]
        tasks += [(w,start,end,name,seed,cost,str(out)) for name,seed in arms for cost in [1,2]]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        for i,row in enumerate(pool.map(job,tasks),1):
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
            if i%10==0 or i==len(tasks):print(f'Completed {i}/{len(tasks)}: {row["window"]}',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==204
    cols=['total_return','annual_return','sharpe_ratio','max_drawdown','trading_cost','price_pnl',
          'funding_pnl','mean_gross','mean_abs_net','volatility','traded_notional','total_trades']
    means=df.groupby(['window','cost_multiplier','variant'])[cols].mean().reset_index()
    means.to_csv(out/'means.csv',index=False)
    paired=[]
    for name in COMBINATIONS:
        for window,_,_ in WINDOWS:
            for cost in [1,2]:
                base=df.query('variant=="current_mlp" and window==@window and cost_multiplier==@cost').set_index('seed')
                variant='mlp_plus_'+name
                blend=df.query('variant==@variant and window==@window and cost_multiplier==@cost').set_index('seed')
                delta=blend[cols]-base[cols]
                for seed,r in delta.iterrows():paired.append(dict(combination=name,window=window,cost_multiplier=cost,seed=seed,**r))
    pd.DataFrame(paired).to_csv(out/'hybrid_paired_deltas.csv',index=False)
    later=means[means.window.ne('2024')]
    def robust(variant):
        a=later[later.variant.eq(variant)].set_index(['window','cost_multiplier'])
        b=later[later.variant.eq('current_mlp')].set_index(['window','cost_multiplier'])
        return bool(((a.total_return>b.total_return)&(a.sharpe_ratio>b.sharpe_ratio)&(a.max_drawdown>=b.max_drawdown)).all())
    summary=dict(primary=PRIMARY,primary_factor_robust_improvement=robust(PRIMARY),
        primary_hybrid_robust_improvement=robust('mlp_plus_'+PRIMARY),
        standalone_profitability={k:bool((later[later.variant.eq(k)].total_return>0).all()) for k in COMBINATIONS},
        means=means.to_dict('records'),baseline_reproduction='all three windows, five seeds, both costs matched previous runs to 1e-7',
        note='Fixed arms, fixed weights, historical periods already inspected; no new independent OOS claim')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('COMPLETE',str(out),flush=True)


if __name__=='__main__':main()

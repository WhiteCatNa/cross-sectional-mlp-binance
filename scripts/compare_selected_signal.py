"""Compare a frozen factor with the current MLP; called after selection only."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from signal_research import load_inputs, evaluate, blend_scores, rank_scores
from scripts.compare_mlp_turnover import run_pair


def compare(out, winner, workers=2, reuse_models=False):
    root=Path(__file__).resolve().parents[1]
    old=root/'local_runs/mlp_compare_20261107_01'
    old_manifest=json.loads((old/'manifest.json').read_text())
    (out/'comparison_plan.json').write_text(json.dumps(dict(
        selected=winner,arms=['current_mlp','rank_mlp_control','factor_only','factor_mlp_50_50'],
        note='Rank-only MLP control separates rank normalization from incremental factor signal. '
             'Plan saved before any held-out comparison.',
        prediction_storage='Restore CSV predictions to float32, the original Torch output dtype, before reproducing the baseline',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    for f,h in old_manifest['source_hashes'].items():
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h, f'Baseline source changed: {f}'
    held=out/'mlp_holdout';held.mkdir(exist_ok=True)
    tasks=[('2025Sep_2026Aug','2025-09-01','2026-09-01',seed,30,str(held)) for seed in range(5)]
    # Same original MLP architecture, 30-epoch budget and seeds as last comparison.
    if not reuse_models:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rows in pool.map(run_pair,tasks):
                print('Holdout model complete seed',rows[0]['seed'],flush=True)
    else:
        for seed in range(5):
            saved=json.loads((held/f'2025Sep_2026Aug_seed{seed}'/'metrics.json').read_text())
            assert len(saved)==4 and all(r['seed']==seed and r['start']=='2025-09-01' for r in saved)
    data,factors=load_inputs('2026-09-01')
    factor=winner['sign']*factors[winner['factor']]
    records=[]
    windows=[('2025_JanAug','2025-01-01','2025-09-01',old),
             ('2025Sep_2026Aug','2025-09-01','2026-09-01',held)]
    old_metrics=pd.read_csv(old/'metrics.csv')
    for label,start,end,base_root in windows:
        folder=out/label;folder.mkdir(exist_ok=True)
        for cost in [1,2]:
            m=evaluate(data,factor,start,end,cost,folder/f'factor_only_cost{cost}')
            records.append(dict(window=label,start=start,end_exclusive=end,variant='factor_only',
                                seed=-1,cost_multiplier=cost,**m))
        for seed in range(5):
            pp=pd.read_csv(base_root/f'{label}_seed{seed}'/'predictions.csv',index_col=0,parse_dates=True).astype(np.float32)
            combo=blend_scores(pp,factor)
            for cost in [1,2]:
                for variant,scores in [('current_mlp',pp),('rank_mlp_control',rank_scores(pp)),('factor_mlp_50_50',combo)]:
                    m=evaluate(data,scores,start,end,cost,folder/f'{variant}_seed{seed}_cost{cost}')
                    if variant=='current_mlp' and label=='2025_JanAug':
                        expected=old_metrics.query('fold==@label and seed==@seed and cost_multiplier==@cost and variant=="optimized"').iloc[0]
                        for key in ['total_return','trading_cost','funding_pnl','mean_gross']:
                            assert abs(m[key]-expected[key])<1e-7, (seed,cost,key,m[key],expected[key])
                    records.append(dict(window=label,start=start,end_exclusive=end,variant=variant,
                                        seed=seed,cost_multiplier=cost,**m))
            pd.DataFrame(records).to_csv(out/'comparison.csv',index=False)
            print('Comparison complete',label,'seed',seed,flush=True)
    df=pd.DataFrame(records)
    cols=['total_return','sharpe_ratio','max_drawdown','trading_cost','funding_pnl',
          'price_pnl','total_trades','mean_gross','mean_abs_net','traded_notional','volatility']
    df.groupby(['window','cost_multiplier','variant'])[cols].agg(['mean','std']).to_csv(out/'comparison_summary.csv')
    base=df[df.variant=='current_mlp'].set_index(['window','seed','cost_multiplier'])
    blend=df[df.variant=='factor_mlp_50_50'].set_index(['window','seed','cost_multiplier'])
    delta=blend[cols]-base[cols]
    delta.to_csv(out/'blend_paired_deltas.csv')
    rank=df[df.variant=='rank_mlp_control'].set_index(['window','seed','cost_multiplier'])
    vs_rank=blend[cols]-rank[cols]
    vs_rank.to_csv(out/'blend_vs_rank_control.csv')
    summary={'winner':winner,'gate_passed':json.loads((out/'gate.json').read_text())['passed'],
        'baseline_reproduction':'2025 Jan-Aug all 5 seeds and both costs matched prior run to 1e-7',
        'means':df.groupby(['window','cost_multiplier','variant'])[cols].mean().reset_index().to_dict('records'),
        'blend_pair_wins':delta.reset_index().groupby(['window','cost_multiplier']).apply(
            lambda d:int((d.total_return>0).sum()),include_groups=False).reset_index(name='wins_out_of_5').to_dict('records'),
        'blend_vs_rank_control_wins':vs_rank.reset_index().groupby(['window','cost_multiplier']).apply(
            lambda d:int((d.total_return>0).sum()),include_groups=False).reset_index(name='wins_out_of_5').to_dict('records')}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('ALL COMPARISONS COMPLETE',str(out),flush=True)

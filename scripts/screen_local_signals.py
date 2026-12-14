"""Train-only factor selection, frozen validation, then comparison with current MLP."""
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
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
_DATA=_FACTORS=None


def init_screen():
    global _DATA,_FACTORS
    from signal_research import load_inputs
    _DATA,_FACTORS=load_inputs('2024-01-01')


def screen(task):
    factor,sign=task
    from signal_research import evaluate
    scores=sign*_FACTORS[factor]
    rows=[]
    for cost in [1,2]:
        m=evaluate(_DATA,scores,'2023-01-01','2024-01-01',cost)
        rows.append(dict(factor=factor,sign=sign,cost_multiplier=cost,**m))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    import pandas as pd
    from signal_research import FACTORS, load_inputs, evaluate, select_training_candidate, passes_gate
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():parser.error('Use a fresh directory')
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),factors=FACTORS,
        trials=len(FACTORS)*2,training=['2023-01-01','2024-01-01'],validation=['2024-01-01','2025-01-01'],
        comparison=[['2025-01-01','2025-09-01'],['2025-09-01','2026-09-01']],
        selection='highest 2023 normal-cost net Sharpe; >=90% coverage, >=200 active days; no validation reselection',
        gate='normal Sharpe >=0.5 and net return >0 in training and validation; both doubled-cost returns >0',
        arms=['current_optimized_mlp','factor_only','mlp_factor_rank_50_50'],
        factor_policy=dict(retain_rank=8,no_trade_band=.005),extras_lag_days=2,
        costs=[1,2],universe='same fixed 16 symbols as MLP',
        limitation='Historical periods may have been inspected in repository research. Holdout only for this factor-selection workflow. Multiple factor trials are not evidence of significance.',
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['signal_research.py','xs_features.py','universe.py','backtest.py','position_manager.py','data_loader.py','model.py','strategy.py']})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_screen) as pool:
        for result in pool.map(screen,[(f,s) for f in FACTORS for s in [1,-1]]):
            rows.extend(result)
            pd.DataFrame(rows).to_csv(out/'training_screen.csv',index=False)
            print('Screened',result[0]['factor'],result[0]['sign'],flush=True)
    winner=select_training_candidate(rows)
    winner['frozen_utc']=datetime.now(timezone.utc).isoformat()
    (out/'selection.json').write_text(json.dumps(winner,indent=2))
    print('FROZEN WINNER',winner,flush=True)
    # Only the frozen winner is allowed to enter validation.
    data,factors=load_inputs('2025-01-01')
    validation=[]
    for cost in [1,2]:
        validation.append(dict(cost_multiplier=cost,**evaluate(data,winner['sign']*factors[winner['factor']],
            '2024-01-01','2025-01-01',cost,save_prefix=out/f'validation_cost{cost}')))
    training=[r for r in rows if r['factor']==winner['factor'] and r['sign']==winner['sign']]
    gate=dict(selected=winner,passed=passes_gate(training,validation),training=training,validation=validation,
              policy='Winner remains frozen even if rejected; later comparison is exploratory in that case')
    (out/'gate.json').write_text(json.dumps(gate,indent=2))
    print('VALIDATION_GATE',gate['passed'],flush=True)
    # Baseline preparation/comparison deliberately runs only after selection and gate files exist.
    from scripts.compare_selected_signal import compare
    compare(out,winner,args.workers)


if __name__=='__main__':main()

"""User-requested preview of the first fully completed refit; then stop training."""
from pathlib import Path
import importlib.util
import json
import os
import signal
import subprocess
import time
import traceback

ROOT=Path('/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance')
OUT=ROOT/'local_runs/tft_ablation_20261108_02'
DEST=OUT/'preview_2024H1'
PID=3222
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xs_models import ensemble_scores
from institutional_execution import replay


def main():
    DEST.mkdir(exist_ok=False)
    try:
        spec=importlib.util.spec_from_file_location('preview_runner', ROOT/'scripts/run_tft_ablation.py')
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        protocol=json.loads(runner.PROTOCOL.read_text())
        manifest=runner.verify_manifest(OUT)
        cache=runner.read_cache(OUT,manifest)
        panel=cache['panel'];predictions={};source_jobs={}
        for arm in protocol['arms']:
            group=[];reference=None
            for seed in protocol['seeds']:
                p=OUT/'jobs'/arm/'2024-01-01'/f'seed_{seed}'
                meta=json.loads((p/'job.json').read_text());plan=meta['plan']
                assert plan['seed']==seed and plan['variant']==arm and plan['refit']=='2024-01-01'
                assert plan['manifest_identity']==manifest['identity']
                assert plan['prediction_end_exclusive']=='2024-07-01'
                rows=np.array(plan['prediction_rows'],dtype=int)
                if reference is not None: assert np.array_equal(rows,reference)
                reference=rows
                group.append(runner.validate_job(p,plan,len(panel.symbols)))
                source_jobs[f'{arm}/seed_{seed}']={'job_receipt_sha256':runner.sha(p/'job.json'),'scores_sha256':runner.sha(p/'scores.npy')}
            full=np.full(panel.mask.shape,np.nan)
            full[reference]=ensemble_scores(group)
            predictions[arm]=full
        market,data=runner.load_execution_market(protocol)
        scores=runner.execution_scores(panel,market,protocol,predictions)
        labels={'tft_original':'Original TFT','tft_rank_cost':'TFT: rank + cost','tft_rank_cost_state':'TFT: rank + cost + state'}
        colors={'tft_original':'#3569a8','tft_rank_cost':'#b37428','tft_rank_cost_state':'#397b63'}
        fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
        rows_out=[];masks={}
        for ax,cost in zip(axes,[1,2]):
            for arm in protocol['arms']:
                spec={'neural_weights':{arm:1.},'factor_key':None,'neural_fraction':1.}
                result=replay(market,data,scores,spec,'2024-01-01','2024-07-01',cost_multiplier=cost)
                eq=result.result.equity_curve
                eq.to_csv(DEST/f'{arm}_cost{cost}_equity.csv.gz',compression='gzip')
                d=result.decisions
                mask=d[['signal_time']+[f'E_{s}' for s in market.symbols]].reset_index(drop=True)
                if cost in masks: assert mask.equals(masks[cost])
                masks[cost]=mask
                metric=result.result.metrics
                row={'variant':arm,'cost_multiplier':cost,**metric}
                rows_out.append(row)
                ax.plot(eq.index,eq.values,color=colors[arm],linewidth=1.65,label=f"{labels[arm]}  ({metric['total_return']:+.2%})")
            ax.axhline(10000,color='0.55',linewidth=.8,linestyle='--')
            ax.set_title('Normal trading costs (4 bp fee + 5 bp slippage)' if cost==1 else 'Double trading costs (funding unchanged)',loc='left',fontsize=11)
            ax.set_ylabel('Net equity (USDT)')
            ax.grid(alpha=.2);ax.legend(loc='best',fontsize=9,frameon=False)
        axes[-1].set_xlabel('Date (UTC)')
        fig.suptitle('Partial preview: Jan-Jun 2024 | three matched seeds per model',fontsize=14)
        fig.text(.08,.02,'Common 16-coin replay; 5% ex-ante risk; next-open fills; raw-event funding.\nOnly the first completed refit window. This is not the full formal comparison.',fontsize=9,color='0.35')
        fig.tight_layout(rect=(0,.07,1,.95))
        fig.savefig(DEST/'net_equity_preview.png',dpi=160)
        fig.savefig(DEST/'net_equity_preview.pdf')
        plt.close(fig)
        pd.DataFrame(rows_out).to_csv(DEST/'preview_metrics.csv',index=False)
        runner.verify_manifest(OUT)
        receipt={'status':'partial_preview_only','window':['2024-01-01','2024-07-01'],'completed_training_jobs_used':9,'seeds_per_arm':3,'replays':6,'manifest_identity':manifest['identity'],'source_jobs':source_jobs,'not_full_formal_comparison':True,'no_parameter_selection':True}
        (DEST/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({'preview':str(DEST/'net_equity_preview.png'),'metrics':[{'variant':r['variant'],'cost':r['cost_multiplier'],'return':r['total_return'],'max_drawdown':r['max_drawdown'],'sharpe':r['sharpe_ratio']} for r in rows_out]},ensure_ascii=False),flush=True)
    finally:
        stopped=False
        try:
            args=subprocess.check_output(['ps','-p',str(PID),'-o','args='],text=True).strip()
            if args.endswith('Python -u scripts/run_tft_ablation.py train'):
                os.kill(PID,signal.SIGINT);stopped=True
        except (subprocess.CalledProcessError,ProcessLookupError):
            pass
        stop={'user_requested_stop':True,'signal_sent':stopped,'pid':PID,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'reason':'user asked to see partial curves then stop training','preview_directory':str(DEST),'completed_checkpoints_preserved':True}
        (OUT/'STOP_REQUESTED_BY_USER.json').write_text(json.dumps(stop,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(stop,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

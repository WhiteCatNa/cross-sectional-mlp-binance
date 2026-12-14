"""Standalone figure for frozen factor screening and held-out comparison."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    args=parser.parse_args();root=args.run_dir
    gate=json.loads((root/'gate.json').read_text())
    df=pd.read_csv(root/'training_screen.csv')
    top=df[df.cost_multiplier==1].sort_values('sharpe_ratio',ascending=False).head(10).iloc[::-1]
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    ax=axes[0,0]
    labels=[f'{r.factor} ({int(r.sign):+d})' for r in top.itertuples()]
    colors=['#bf6b2a' if f==gate['selected']['factor'] and int(s)==gate['selected']['sign'] else '#8b99a6'
            for f,s in zip(top.factor,top.sign)]
    ax.barh(labels,top.sharpe_ratio,color=colors)
    ax.set(title='2023 selection only: top 10 of 74 signed factors',xlabel='Net Sharpe (normal costs)',ylabel='Factor and direction')
    ax.grid(axis='x',alpha=.2)
    ax=axes[0,1]
    positions=np.arange(2)
    for i,(cost,color) in enumerate([(1,'#315978'),(2,'#bf6b2a')]):
        values=[next(r['total_return'] for r in gate[phase] if r['cost_multiplier']==cost)*100
                for phase in ['training','validation']]
        bars=ax.bar(positions+(i-.5)*.3,values,width=.3,color=color,label=f'cost x{cost}')
        ax.bar_label(bars,fmt='%.1f%%',padding=3,fontsize=9)
    ax.axhline(0,color='gray',lw=.8)
    ax.set_xticks(positions,['2023: selection','2024: frozen validation'])
    ax.set(title=f"Frozen {gate['selected']['factor']} candidate: gate {'PASSED' if gate['passed'] else 'FAILED'}",
           xlabel='Fixed historical split',ylabel='Net period return (%)')
    ax.legend(frameon=False)
    variants={'current_mlp':('Current MLP','#666666'),
              'rank_mlp_control':('Rank-only MLP control','#315978'),
              'factor_only':('Factor only','#bf6b2a'),
              'factor_mlp_50_50':('Factor + MLP 50:50','#438266')}
    for ax,window in zip(axes[1],['2025_JanAug','2025Sep_2026Aug']):
        for variant,(label,color) in variants.items():
            if variant=='factor_only':
                paths=[root/window/'factor_only_cost1_equity.csv']
            else:
                paths=[root/window/f'{variant}_seed{s}_cost1_equity.csv' for s in range(5)]
            panel=pd.concat([pd.read_csv(p,index_col=0,parse_dates=True).iloc[:,0].rename(str(i))
                             for i,p in enumerate(paths)],axis=1)
            ax.plot(panel.index,panel.mean(axis=1),label=label,color=color,lw=1.5)
        ax.axhline(10000,color='gray',ls='--',lw=.7)
        ax.set(title=f'{window}: equity after normal costs and funding',xlabel='Date (UTC)',ylabel='Equity (USDT)')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Local signal research: training-only selection, fixed validation and later comparison',fontsize=15)
    fig.supxlabel('Source: local 16-symbol 4h bars. Extras lag 2 days; next-open execution; funding uses open-price proxy.\n'
                  'MLP/rank/blend curves = 5-seed means, 30-epoch cap; factor is deterministic. Historical holdout only for this workflow.',fontsize=9)
    fig.savefig(root/'signal_comparison.png',dpi=160)
    fig.savefig(root/'signal_comparison.pdf')
    print(root/'signal_comparison.png')


if __name__=='__main__':main()

"""Export a static, reproducible figure from compare_mlp_turnover artifacts."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    args=parser.parse_args()
    root=args.run_dir
    df=pd.read_csv(root/'metrics.csv')
    normal=df[df.cost_multiplier.eq(1)]
    fig, axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    colors={'baseline':'#315978','optimized':'#bf6b2a'}
    for col,fold in enumerate(df.fold.unique()):
        ax=axes[0,col]
        for variant in colors:
            curves=[]
            for seed in sorted(df.seed.unique()):
                path=root/f'{fold}_seed{seed}'/f'{variant}_cost1_equity.csv'
                series=pd.read_csv(path,index_col=0,parse_dates=True).iloc[:,0]
                curves.append(series.rename(str(seed)))
            panel=pd.concat(curves,axis=1)
            ax.plot(panel.index,panel.mean(axis=1),label=variant,color=colors[variant],lw=1.6)
            ax.fill_between(panel.index,panel.min(axis=1),panel.max(axis=1),color=colors[variant],alpha=.10)
        ax.axhline(10000,color='gray',lw=.7,ls='--')
        ax.set(title=f'{fold}: mean equity, normal costs',ylabel='Equity (USDT)',xlabel='Date (UTC)')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.legend(frameon=False,fontsize=9)
        ax.grid(axis='y',alpha=.2)
        ax=axes[1,col]
        window=normal[normal.fold.eq(fold)].groupby('variant').mean(numeric_only=True)
        fields=['trading_cost','traded_notional','mean_gross']
        ratios=[100*window.loc['optimized',f]/window.loc['baseline',f] for f in fields]
        ax.bar(np.arange(3),ratios,color=colors['optimized'],width=.5)
        ax.axhline(100,color=colors['baseline'],ls='--',label='baseline = 100%')
        ax.set_xticks(np.arange(3),['Trading cost','Traded notional','Mean gross exposure'])
        ax.tick_params(axis='x',labelsize=8)
        ax.set(ylabel='Optimized / baseline (%)',xlabel='Metric (mean across 5 seeds)',
               title=f'{fold}: cost and exposure comparison',ylim=(0,max(115,max(ratios)+10)))
        for i,value in enumerate(ratios):ax.text(i,value+2,f'{value:.1f}%',ha='center',fontsize=9)
        ax.legend(frameon=False,fontsize=9)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('MLP turnover experiment: shared predictions, funding + next-open execution',fontsize=15)
    fig.supxlabel('Source: local 4h bars; 2023-01 through 2025-08. 5 seeds, max 30 epochs. '
                   'Shading = seed range, not confidence interval. Funding uses open-price proxy.',fontsize=9)
    fig.savefig(root/'comparison.png',dpi=160)
    fig.savefig(root/'comparison.pdf')
    print(root/'comparison.png')


if __name__=='__main__':main()

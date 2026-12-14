"""Export every predeclared factor and hybrid arm, without winner selection."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


def curve(folder,name,seed_count):
    seeds=range(seed_count) if seed_count>1 else [-1]
    return pd.concat([pd.read_csv(folder/f'{name}_seed{s}_cost1_equity.csv',index_col=0,parse_dates=True)
                      .iloc[:,0].rename(str(s)) for s in seeds],axis=1).mean(axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir',type=Path)
    root=p.parse_args().run_dir
    combos={'funding_28d':('Low funding 28d','#315978'),
            'momentum_28d':('Normalized momentum 28d','#bf6b2a'),
            'funding_momentum_equal':('Funding + momentum 50:50','#438266'),
            'top3_equal':('Training top 3 equal','#85618c')}
    fig,axes=plt.subplots(2,3,figsize=(16,10),layout='constrained')
    for col,window in enumerate(['2024','2025_JanAug','2025Sep_2026Aug']):
        folder=root/window;base=curve(folder,'current_mlp',5)
        for row in [0,1]:
            ax=axes[row,col]
            ax.plot(base.index,base,label='Current MLP (5-seed mean)',color='#555555',lw=1.6)
            for name,(label,color) in combos.items():
                series=curve(folder,name if row==0 else 'mlp_plus_'+name,1 if row==0 else 5)
                ax.plot(series.index,series,label=label,color=color,lw=2 if name=='funding_momentum_equal' else 1.2)
            ax.axhline(10000,color='gray',ls='--',lw=.6)
            mode='Factor only' if row==0 else '50% MLP + 50% factor ranks'
            ax.set(title=f'{window}: {mode}',xlabel='Date (UTC)',ylabel='Equity (USDT, normal costs)')
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.grid(axis='y',alpha=.2)
            ax.legend(frameon=False,fontsize=7,loc='best')
    fig.suptitle('Fixed funding/momentum combinations: all predeclared arms versus current MLP',fontsize=15)
    fig.supxlabel('Source: local 16-symbol 4h data, 2024-01 to 2026-08. Next-open execution; fees, slippage and funding included.\n'
                  'Primary = funding/momentum 50:50. Factor curves deterministic; MLP/hybrids are 5-seed means. '
                  'Funding uses open-price proxy. Previously inspected history.',fontsize=9)
    fig.savefig(root/'fixed_signal_comparison.png',dpi=160)
    fig.savefig(root/'fixed_signal_comparison.pdf')
    print(root/'fixed_signal_comparison.png')


if __name__=='__main__':main()

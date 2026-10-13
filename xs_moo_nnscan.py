"""xs_moo：每个神经网络单独运行、不同目标波动下的训练期/验证期表现（results/xs_moo/nn_vol_scan.csv）"""
import numpy as np, pandas as pd
import xs_moo as x
b = x.cached_book()
PROD = dict(frac=0.3, smooth=0.5, band=0.005, max_net=0.5, rebal=1)
rows=[]
for s in x.NN:
    for tv in np.round(np.arange(0.03,0.301,0.005),3):
        p={f'w_{s}':1,**PROD,'tv':tv}
        tr=x.stats(x.run_params(b,p,[s],x.TRAIN),x.FOLDS); va=x.stats(x.run_params(b,p,[s],x.VAL))
        rows.append(dict(model=s,tv=tv,pos_folds=sum(tr[f'f{k}']>0 for k in range(5)),**{f'tr_{a}':tr[a] for a in ('annual','mdd','sharpe','turnover')},**{f'va_{a}':va[a] for a in ('annual','mdd','sharpe','turnover')}))
d=pd.DataFrame(rows); d.to_csv('results/xs_moo/nn_vol_scan.csv',index=False)
pd.set_option('display.width',250)
out=[]
for s in x.NN:
    g=d[d.model==s]; ok=g[(g.tr_mdd>=-0.10)&(g.va_mdd>=-0.10)]
    mx=ok.tv.max() if len(ok) else np.nan
    for tv in [0.045, mx]:
        r=g[g.tv==tv]
        if len(r): out.append(r.iloc[0])
print(pd.DataFrame(out).round(3).to_string(index=False))

"""xs_moo：各候选在不同目标波动下的训练期/验证期表现（结果 results/xs_moo/vol_scan.csv）"""
import json, numpy as np, pandas as pd
import xs_moo as x
b = x.cached_book()
PROD = dict(frac=0.3, smooth=0.5, band=0.005, max_net=0.5, rebal=1)
REC = dict(frac=0.2, smooth=0.2, band=0.0025, max_net=0.25, rebal=1)
cases = {
 '神经网络等权(5个)': ({s:1 for s in ['stec_tft','tft','listnet_h7','attn_listnet_h1','sharpe_net_h1']}, PROD),
 '搜索推荐点': ({'stec_tft':1,'attn_listnet_h1':.5,'sharpe_net_h1':.5,'mom56':1}, REC),
 '横截面因子等权(mom56+baz+lowvol)': ({'mom56':1,'baz':1,'lowvol':1}, PROD),
 'mom56': ({'mom56':1}, PROD), 'baz': ({'baz':1}, PROD), 'lowvol': ({'lowvol':1}, PROD),
 '横截面动量族': ({'xsmom':1}, PROD),
}
rows=[]
for name,(w,k) in cases.items():
    for tv in np.round(np.arange(0.03,0.401,0.005),3):
        p={**{f'w_{s}':v for s,v in w.items()},**k,'tv':tv}
        tr=x.stats(x.run_params(b,p,list(w),x.TRAIN)); va=x.stats(x.run_params(b,p,list(w),x.VAL))
        rows.append(dict(case=name,tv=tv,**{f'tr_{a}':tr[a] for a in ('annual','mdd','sharpe','turnover','vol')},**{f'va_{a}':va[a] for a in ('annual','mdd','sharpe','turnover','vol')}))
d=pd.DataFrame(rows); d.to_csv('results/xs_moo/vol_scan.csv',index=False)
pd.set_option('display.width',250)
for name in cases:
    g=d[d.case==name]
    ok=g[(g.tr_mdd>=-0.10)&(g.va_mdd>=-0.10)]
    mx=ok.tv.max() if len(ok) else None
    print('\n##',name,'max tv with both MDD<=10%:',mx)
    sel=g[g.tv.isin([0.045,0.08,0.12]+([mx] if mx else []))]
    print(sel[['tv','tr_annual','tr_mdd','tr_sharpe','tr_turnover','va_annual','va_mdd','va_sharpe','va_turnover','tr_vol']].round(3).to_string(index=False))

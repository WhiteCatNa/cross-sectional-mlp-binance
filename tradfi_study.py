"""传统金融（TradFi）永续合约描述性研究

这些合约最早 2025-03 上市，多数只有 5~8 个月历史，完全落在测试期内，没有独立的训练/验证样本。
因此这里只做描述统计与机会识别，不做参数选择，结论只能作为"值得前向跟踪"的线索。

输出 results/tradfi/：
- summary.csv      每个合约：历史长度、日成交额、年化波动、资金费年化、与 BTC 的日相关、周末占比收益
- gold_spreads.csv 同一标的（黄金 XAU / PAXG / XAUT）合约间价差的统计：均值回归半衰期、价差波动
"""
from pathlib import Path

import numpy as np
import pandas as pd

from accounting import BARS_PER_DAY
from download import TRADFI_SYMBOLS
from universe import DynamicMarket

OUT = Path(__file__).parent / "results" / "tradfi"


def daily_close(m: DynamicMarket) -> pd.DataFrame:
    df = pd.DataFrame(m.close, index=m.index, columns=m.symbols)
    return df.resample("1D").last()


def half_life(x: pd.Series) -> float:
    """AR(1) 均值回归半衰期（单位同 x 的采样间隔）"""
    x = x.dropna()
    if len(x) < 30:
        return np.nan
    dx, lag = x.diff().dropna(), x.shift(1).dropna()
    lag = lag.loc[dx.index]
    beta = np.polyfit(lag - lag.mean(), dx, 1)[0]
    return float(-np.log(2) / beta) if beta < 0 else np.inf


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = DynamicMarket(TRADFI_SYMBOLS + ["BTCUSDT"])
    d = daily_close(m)
    ret = np.log(d).diff()
    fund = pd.DataFrame(m.funding, index=m.index, columns=m.symbols)
    qv = pd.DataFrame(m.quote_vol, index=m.index, columns=m.symbols).resample("1D").sum()

    rows = []
    for s in [x for x in m.symbols if x != "BTCUSDT"]:
        r = ret[s].dropna()
        if len(r) < 20:
            continue
        live = fund.loc[r.index.min():r.index.max(), s]
        years = len(r) / 365
        wk = r[r.index.dayofweek >= 5]
        rows.append({
            "symbol": s, "start": r.index.min().date(), "days": len(r),
            "median_daily_quote_vol_musd": qv[s].loc[r.index].median() / 1e6,
            "ann_vol": r.std() * np.sqrt(365),
            "ann_funding": live.sum() / years,
            "funding_pos_share": (live[live != 0] > 0).mean(),
            "corr_btc": r.corr(ret["BTCUSDT"].loc[r.index]),
            "weekend_var_share": (wk ** 2).sum() / (r ** 2).sum(),
            "buyhold_ann_return": np.exp(r.sum() / years) - 1,
        })
    summ = pd.DataFrame(rows).sort_values("start")
    summ.to_csv(OUT / "summary.csv", index=False)

    # 黄金三合约价差（4h 对数价差）
    lp = pd.DataFrame(np.log(m.close), index=m.index, columns=m.symbols)
    spreads = []
    for a, b in [("XAUUSDT", "PAXGUSDT"), ("XAUUSDT", "XAUTUSDT"), ("PAXGUSDT", "XAUTUSDT")]:
        if a not in lp or b not in lp:
            continue
        sp = (lp[a] - lp[b]).dropna()
        if len(sp) < 60:
            continue
        spreads.append({
            "pair": f"{a}-{b}", "bars": len(sp), "mean_bp": sp.mean() * 1e4, "std_bp": sp.std() * 1e4,
            "abs_4h_change_bp": sp.diff().abs().mean() * 1e4, "half_life_bars_4h": half_life(sp),
            "funding_diff_ann": (fund[a] - fund[b]).loc[sp.index].sum() / (len(sp) / (BARS_PER_DAY * 365)),
        })
    pd.DataFrame(spreads).to_csv(OUT / "gold_spreads.csv", index=False)

    pd.set_option("display.width", 250)
    fmt = summ.copy()
    for c in ["ann_vol", "ann_funding", "funding_pos_share", "weekend_var_share", "buyhold_ann_return"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    for c in ["median_daily_quote_vol_musd", "corr_btc"]:
        fmt[c] = fmt[c].map("{:.2f}".format)
    print(fmt.to_string(index=False))
    print("\n黄金合约价差:")
    print(pd.DataFrame(spreads).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

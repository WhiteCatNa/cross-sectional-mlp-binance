"""前向检验 + 最新信号（使用 update_data.py 更新后的 data_live/）

- 前向区间：研究数据截止（2026-08-31）之后的全新数据；任何参数都没有在这段数据上选择过
- 模拟组合从前向区间第一个决策点空仓起步，配置与 ensemble_strategy.py 的默认配置完全相同
- 输出最新决策点的目标仓位（可用于模拟盘/实盘下单），以及黄金 XAU-PAXG 价差监控

注意：前向区间只有几周时，夏普的标准误极大（约 sqrt(365/天数)），结果只用于累计证据，不用于调参。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config_rl as config
from download import SYMBOLS
from ensemble_strategy import Ensemble, metrics, H
from universe import DynamicMarket

LIVE = Path(__file__).parent / "data_live"
OUT = config.RESULTS_DIR / "forward"
FORWARD_START = "2026-08-31 20:00"  # 研究数据的最后一根 K 线；前向区间从其后第一个决策点开始
DEFAULT = dict(target_vol=0.20, smooth=0.5, cost='tiered', min_dqv=50e6, band=0.005, max_gross=None, max_net=0.5)


def gold_monitor(days: int = 30) -> dict:
    m = DynamicMarket(["XAUUSDT", "PAXGUSDT"], data_dir=LIVE)
    lp = pd.DataFrame(np.log(m.close), index=m.index, columns=m.symbols).dropna()
    fund = pd.DataFrame(m.funding, index=m.index, columns=m.symbols)
    spread = lp["XAUUSDT"] - lp["PAXGUSDT"]
    win = spread.iloc[-6 * days:]
    f7 = fund.iloc[-6 * 7:]
    return {
        "time": str(spread.index[-1]),
        "spread_bp": spread.iloc[-1] * 1e4,
        "zscore_30d": (spread.iloc[-1] - win.mean()) / (win.std() + 1e-12),
        "funding_diff_7d_ann": (f7["XAUUSDT"] - f7["PAXGUSDT"]).sum() / 7 * 365,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=FORWARD_START)
    args = ap.parse_args()

    market = DynamicMarket(SYMBOLS, data_dir=LIVE)
    ens = Ensemble(market, **DEFAULT)
    df = ens.run((args.start, None))
    if df.empty:
        print("前向区间还没有完整的持有期")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "forward_returns.csv", index=False)

    m = metrics(df)
    days = len(df) * H / 6
    eq = (1 + df["net"]).cumprod()
    # 对照：BTC 持有
    b = market.symbols.index("BTCUSDT")
    t0 = market.index.get_loc(df["timestamp"].iloc[0])
    t1 = t0 + len(df) * H
    btc = market.close[t1, b] / market.close[t0, b] - 1

    print(f"前向区间 {df['timestamp'].iloc[0]} ~ {market.index[t1]}（{days:.0f} 天，从未参与任何参数选择）")
    print(f"  策略累计 {eq.iloc[-1] - 1:+.2%}  年化波动 {m['volatility']:.1%}  最大回撤 {m['max_drawdown']:.2%}  "
          f"日均换手 {m['avg_turnover']:.2f}  期间成本 {df['cost'].sum():.2%}")
    print(f"  同期 BTC 持有 {btc:+.2%}")
    print(f"  （{days:.0f} 天样本的夏普标准误约 ±{np.sqrt(365 / days):.1f}，此处不报告夏普）")

    # 最新决策点的目标仓位：沿用回测里的平滑、不调仓区间与可交易约束
    t = market.T - 1
    target, E = ens.target_weights(t)
    w = ens.smooth * np.nan_to_num(target) + (1 - ens.smooth) * ens.last_weights
    if ens.band > 0:
        w = np.where(np.abs(w - ens.last_positions) < ens.band, ens.last_positions, w)
    w[~E] = 0.0
    sig = pd.Series(w, index=market.symbols)
    sig = sig[sig.abs() > 1e-4].sort_values()
    sig.rename("weight").to_csv(OUT / "latest_weights.csv")
    print(f"\n最新目标仓位（{market.index[t]}，权益占比；总杠杆 {sig.abs().sum():.2f}，净敞口 {sig.sum():+.2f}）:")
    print("  " + "  ".join(f"{s.replace('USDT', '')} {v:+.1%}" for s, v in sig.items()))

    g = gold_monitor()
    pd.Series(g).to_csv(OUT / "gold_monitor.csv")
    print(f"\n黄金价差 XAU-PAXG（{g['time']}）: {g['spread_bp']:+.1f}bp，30 天 z 值 {g['zscore_30d']:+.2f}，"
          f"近 7 天资金费差年化 {g['funding_diff_7d_ann']:+.1%}（正值表示做空 XAU、做多 PAXG 可收取）")


if __name__ == "__main__":
    main()

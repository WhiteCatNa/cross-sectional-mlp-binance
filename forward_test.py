"""前向检验 + 最新信号（使用 update_data.py 更新后的 data_live/）

- 前向区间：研究数据截止（2026-08-31）之后的全新数据；任何参数都没有在这段数据上选择过
- 模拟组合从前向区间第一个决策点空仓起步，配置即 ensemble_strategy.DEFAULT_CONFIG（与回测完全相同）
- 最新目标仓位按回测网格计算（Ensemble.latest_decision）：决策 K 线开盘于 00:00 UTC、在其收盘（04:00 UTC）时调仓，
  平滑与不调仓区间的状态与连续回测一致。若数据没有跟上墙上时钟，会明确提示仓位已过期
- 黄金 XAU-PAXG 价差监控

注意：前向区间只有几周时，夏普的标准误极大（约 sqrt(365/天数)），结果只用于累计证据，不用于调参。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config_rl as config
from download import SYMBOLS
from accounting import BAR, BARS_PER_DAY as D
from ensemble_strategy import Ensemble, H, expected_decision_time, metrics
from universe import DynamicMarket

LIVE = Path(__file__).parent / "data_live"
OUT = config.RESULTS_DIR / "forward"
FORWARD_START = "2026-08-31 20:00"  # 研究数据的最后一根 K 线；前向区间从其后第一个决策点开始


def gold_monitor(days: int = 30) -> dict:
    m = DynamicMarket(["XAUUSDT", "PAXGUSDT"], data_dir=LIVE)
    lp = pd.DataFrame(np.log(m.close), index=m.index, columns=m.symbols).dropna()
    fund = pd.DataFrame(m.funding, index=m.index, columns=m.symbols)
    spread = lp["XAUUSDT"] - lp["PAXGUSDT"]
    win = spread.iloc[-D * days:]
    f7 = fund.iloc[-D * 7:]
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
    ens = Ensemble(market)                      # 默认参数即生产配置
    latest = ens.latest_decision(args.start)
    df = latest['history']
    OUT.mkdir(parents=True, exist_ok=True)

    if df.empty:
        print("前向区间还没有完整的持有期")
    else:
        df.to_csv(OUT / "forward_returns.csv", index=False)
        m = metrics(df)
        days = len(df) * H / D
        eq = (1 + df["net"]).cumprod()
        b = market.symbols.index("BTCUSDT")
        t0 = market.index.get_loc(df["timestamp"].iloc[0])
        t1 = t0 + len(df) * H
        btc = market.close[t1, b] / market.close[t0, b] - 1
        print(f"前向区间 {df['timestamp'].iloc[0]} ~ {market.index[t1]}（{days:.0f} 天，从未参与任何参数选择）")
        print(f"  策略累计 {eq.iloc[-1] - 1:+.2%}  年化波动 {m['volatility']:.1%}  最大回撤 {m['max_drawdown']:.2%}  "
              f"日均换手 {m['avg_turnover']:.2f}  期间成本 {df['cost'].sum():.2%}")
        print(f"  同期 BTC 持有 {btc:+.2%}")
        print(f"  （{days:.0f} 天样本的夏普标准误约 ±{np.sqrt(365 / days):.1f}，此处不报告夏普）")

    ts, w = latest['timestamp'], latest['weights']
    sig = pd.Series(w, index=market.symbols)
    sig = sig[sig.abs() > 1e-4].sort_values()
    sig.rename("weight").to_frame().assign(decision_bar=ts).to_csv(OUT / "latest_weights.csv")
    print(f"\n最新目标仓位（决策 K 线开盘 {ts}，于 {ts + BAR} UTC 收盘时调仓；权益占比；"
          f"总杠杆 {sig.abs().sum():.2f}，净敞口 {sig.sum():+.2f}）:")
    print("  " + "  ".join(f"{s.replace('USDT', '')} {v:+.1%}" for s, v in sig.items()))
    expected = expected_decision_time()
    if ts < expected:
        lag = (expected - ts) / pd.Timedelta('1D')
        print(f"  ⚠ 数据落后 {lag:.0f} 天：按当前时间应已可对 {expected} 的 K 线作决策，但 data_live 只到 {market.index[-1]}。"
              f"上面的仓位已过期，不要据此下单；先运行 update_data.py")

    g = gold_monitor()
    pd.Series(g).to_csv(OUT / "gold_monitor.csv")
    print(f"\n黄金价差 XAU-PAXG（{g['time']}）: {g['spread_bp']:+.1f}bp，30 天 z 值 {g['zscore_30d']:+.2f}，"
          f"近 7 天资金费差年化 {g['funding_diff_7d_ann']:+.1%}（正值表示做空 XAU、做多 PAXG 可收取）")


if __name__ == "__main__":
    main()

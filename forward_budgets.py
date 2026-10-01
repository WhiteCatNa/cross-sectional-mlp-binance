"""风险预算的前向对比：round5（生产配置）vs trend1_carry2（去掉横截面动量、资金费套利加倍）

预注册与判定规则见 results/forward/PREREGISTRATION_budgets.md；满 180 天之前只记录、不做决定。

    python update_data.py --no-tradfi
    python forward_budgets.py
"""
import numpy as np
import pandas as pd

import config_rl as config
from download import SYMBOLS
from ensemble_strategy import ROUND5, Ensemble, metrics
from forward_test import FORWARD_START, LIVE
from universe import DynamicMarket

CANDIDATES = {'round5': ROUND5, 'trend1_carry2': {'trend': 1, 'carry': 2}}
DECIDE_AFTER_DAYS = 180
OUT = config.RESULTS_DIR / "forward" / "budgets"


def decide(rows: dict) -> list:
    """预注册的三条判定，返回 (条件, 是否满足) 列表"""
    base, cand = rows['round5'], rows['trend1_carry2']
    return [('候选前向夏普 > 对照', cand['sharpe_ratio'] > base['sharpe_ratio']),
            ('候选前向最大回撤不比对照深', abs(cand['max_drawdown']) <= abs(base['max_drawdown'])),
            ('候选前向累计收益 > 0', cand['cum_return'] > 0)]


def main():
    m = DynamicMarket(SYMBOLS, data_dir=LIVE)
    daily, rows = {}, {}
    for name, budget in CANDIDATES.items():
        df = Ensemble(m, budget=budget).run((FORWARD_START, None))     # 其余参数 = 生产配置 DEFAULT_CONFIG
        if df.empty:
            print("前向区间还没有完整的持有期")
            return
        daily['timestamp'] = df['timestamp']
        daily[name] = df['net'].values
        mt = metrics(df)
        rows[name] = {'cum_return': (1 + df['net']).prod() - 1, 'max_drawdown': mt['max_drawdown'],
                      'volatility': mt['volatility'], 'sharpe_ratio': mt['sharpe_ratio'],
                      'avg_turnover': mt['avg_turnover']}
    days = len(daily['timestamp'])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(daily).to_csv(OUT / "daily_returns.csv", index=False)
    report = pd.DataFrame(rows).T.rename_axis('budget').reset_index()
    report.insert(0, 'days', days)
    report.to_csv(OUT / "summary.csv", index=False)

    start, end = daily['timestamp'].iloc[0], daily['timestamp'].iloc[-1] + pd.Timedelta('1D')
    print(f"前向区间 {start:%Y-%m-%d} ~ {end:%Y-%m-%d}（{days} 天），两者日收益相关 "
          f"{np.corrcoef(daily['round5'], daily['trend1_carry2'])[0, 1]:.2f}")
    fmt = report.copy()
    for c in ('cum_return', 'max_drawdown', 'volatility'):
        fmt[c] = fmt[c].map('{:+.2%}'.format)
    for c in ('sharpe_ratio', 'avg_turnover'):
        fmt[c] = fmt[c].map('{:.2f}'.format)
    print(fmt.to_string(index=False))
    if days < DECIDE_AFTER_DAYS:
        print(f"\n只记录、不做决定：满 {DECIDE_AFTER_DAYS} 天才按预注册规则判断（还差 {DECIDE_AFTER_DAYS - days} 天）")
        return
    checks = decide(rows)
    for name, ok in checks:
        print(f"  {'✓' if ok else '✗'} {name}")
    print("结论：" + ("换成 trend1_carry2（写一份采用说明后再改 DEFAULT_CONFIG）" if all(ok for _, ok in checks)
                    else "保持 round5"))


if __name__ == "__main__":
    main()

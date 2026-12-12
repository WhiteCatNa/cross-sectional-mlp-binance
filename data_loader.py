"""数据加载与预处理"""
import pandas as pd
from pathlib import Path
from typing import Dict, List
import config
from accounting import funding_buckets


def load_klines(symbol: str, data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """加载 K 线数据"""
    file = data_dir / f"{symbol}_klines.csv.gz"
    if not file.exists():
        return pd.DataFrame()

    df = pd.read_csv(file, compression='gzip')
    df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
    df = df.set_index('timestamp')
    df = df[['open', 'high', 'low', 'close', 'volume', 'quote_volume']]
    df = df.astype(float)
    return df


def load_funding_rate(symbol: str, data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """资金费按 4h K 线桶归集（与 universe.DynamicMarket 同一实现，见 accounting.funding_buckets）：
    funding_settle = 桶内结算之和（记账用），funding_rate = 桶内最后一次费率（特征用）。
    旧版按整点精确匹配 K 线，会丢掉 2h/4h 结算周期里不在 4h 整点上的结算"""
    file = data_dir / f"{symbol}_funding.csv.gz"
    if not file.exists():
        return pd.DataFrame()

    df = pd.read_csv(file, compression='gzip')
    if df.empty:
        return pd.DataFrame()

    t, r = df['calc_time'].values, df['last_funding_rate'].values
    out = pd.DataFrame({'funding_rate': funding_buckets(t, r, how='last'),
                        'funding_settle': funding_buckets(t, r, how='sum')})
    out.index.name = 'timestamp'
    # Preserve actual settlement times for next-open execution accounting.
    # Immutable tuples avoid ambiguous DataFrame.attrs equality during joins.
    out.attrs['funding_events'] = tuple(zip(map(int, t), map(float, r)))
    return out


def load_all_data() -> Dict[str, pd.DataFrame]:
    """加载所有币种的数据"""
    data = {}
    for symbol in config.SYMBOLS:
        klines = load_klines(symbol)
        if klines.empty:
            continue

        funding = load_funding_rate(symbol)
        if not funding.empty:
            # 合并到 K 线：结算之和用于资金费成本（无结算的 K 线为 0），最近一次费率前向填充作为特征
            klines = klines.join(funding, how='left')
            klines['funding_settle'] = klines['funding_settle'].fillna(0.0)
            klines['funding_rate'] = klines['funding_rate'].ffill()
            klines.attrs['funding_events'] = funding.attrs['funding_events']
        else:
            klines['funding_rate'] = 0.0
            klines['funding_settle'] = 0.0
            klines.attrs['funding_missing'] = True

        data[symbol] = klines

    return data


def align_dataframes(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """对齐所有币种的时间索引"""
    if not data:
        return {}

    # 找到共同的时间索引
    common_index = None
    for df in data.values():
        if common_index is None:
            common_index = df.index
        else:
            common_index = common_index.intersection(df.index)

    # 对齐所有数据
    aligned = {}
    for symbol, df in data.items():
        aligned[symbol] = df.loc[common_index]

    return aligned


def calculate_returns(data: Dict[str, pd.DataFrame], periods: List[int] = [1]) -> Dict[str, pd.DataFrame]:
    """计算收益率"""
    for symbol, df in data.items():
        for period in periods:
            df[f'return_{period}'] = df['close'].pct_change(period)
        df['return_next'] = df['close'].pct_change().shift(-1)  # 下一期收益（预测目标）

    return data


if __name__ == "__main__":
    print("加载数据...")
    data = load_all_data()
    print(f"加载了 {len(data)} 个币种")

    print("\n对齐数据...")
    data = align_dataframes(data)

    print("\n计算收益率...")
    data = calculate_returns(data)

    for symbol, df in list(data.items())[:3]:
        print(f"\n{symbol}:")
        print(df.tail())

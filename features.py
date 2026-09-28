"""特征工程：计算横截面因子"""
import pandas as pd
import numpy as np
from typing import Dict
import config


def calculate_momentum(df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
    """计算动量因子"""
    if periods is None:
        periods = config.MOMENTUM_PERIODS

    for period in periods:
        df[f'momentum_{period}'] = df['close'].pct_change(period)

    return df


def calculate_volatility(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    """计算波动率因子"""
    if period is None:
        period = config.VOLATILITY_PERIOD

    df['volatility'] = df['close'].pct_change().rolling(period).std()
    df['volatility_rank'] = df['close'].pct_change().rolling(period).std() / df['close']

    return df


def calculate_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """计算成交量特征"""
    df['volume_ma_ratio'] = df['volume'] / df['volume'].rolling(24).mean()
    df['quote_volume_change'] = df['quote_volume'].pct_change(6)
    df['volume_price_corr'] = df['close'].pct_change().rolling(24).corr(df['volume'].pct_change())

    return df


def calculate_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """计算价格特征"""
    df['close_to_high'] = (df['high'] - df['close']) / df['close']
    df['close_to_low'] = (df['close'] - df['low']) / df['close']
    df['daily_range'] = (df['high'] - df['low']) / df['close']

    # MA 交叉
    df['ma_6'] = df['close'].rolling(6).mean()
    df['ma_24'] = df['close'].rolling(24).mean()
    df['ma_cross'] = (df['ma_6'] - df['ma_24']) / df['ma_24']

    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))

    return df


def calculate_funding_features(df: pd.DataFrame) -> pd.DataFrame:
    """计算资金费率特征"""
    df['funding_rate_ma'] = df['funding_rate'].rolling(7).mean()  # 7次费率的平均
    df['funding_rate_std'] = df['funding_rate'].rolling(7).std()
    df['funding_rate_extreme'] = np.abs(df['funding_rate']) > config.FUNDING_RATE_THRESHOLD

    return df


def calculate_all_features(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """计算所有特征"""
    for symbol, df in data.items():
        df = calculate_momentum(df)
        df = calculate_volatility(df)
        df = calculate_volume_features(df)
        df = calculate_price_features(df)
        df = calculate_funding_features(df)
        data[symbol] = df

    return data


def calculate_cross_sectional_rank(data: Dict[str, pd.DataFrame], factor: str) -> Dict[str, pd.DataFrame]:
    """计算横截面排名（0-1 归一化）"""
    # 收集所有币种在每个时间点的因子值
    factor_df = pd.DataFrame({symbol: df[factor] for symbol, df in data.items()})

    # 横截面排名（升序，小值排名低）
    rank_df = factor_df.rank(axis=1, pct=True)

    # 将排名写回原始数据
    for symbol in data.keys():
        data[symbol][f'{factor}_rank'] = rank_df[symbol]

    return data


def build_feature_matrix(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """构建特征矩阵并计算横截面排名"""
    # 计算基础特征
    data = calculate_all_features(data)

    # 对关键因子计算横截面排名
    rank_factors = ['momentum_6', 'momentum_12', 'momentum_24', 'volatility',
                    'volume_ma_ratio', 'funding_rate_ma', 'rsi']

    for factor in rank_factors:
        data = calculate_cross_sectional_rank(data, factor)

    return data


if __name__ == "__main__":
    from data_loader import load_all_data, align_dataframes, calculate_returns

    print("加载数据...")
    data = load_all_data()
    data = align_dataframes(data)
    data = calculate_returns(data)

    print("\n计算特征...")
    data = build_feature_matrix(data)

    # 显示示例
    symbol = list(data.keys())[0]
    print(f"\n{symbol} 特征示例:")
    feature_cols = [col for col in data[symbol].columns if 'rank' in col or 'momentum' in col or 'rsi' in col]
    print(data[symbol][feature_cols].tail(10))

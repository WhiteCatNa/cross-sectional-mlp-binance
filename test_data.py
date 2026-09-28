"""快速测试：数据加载和特征工程"""
import numpy as np
import pandas as pd
from data_loader import load_all_data, align_dataframes, calculate_returns
from features import build_feature_matrix

print("=" * 60)
print("数据加载和特征测试")
print("=" * 60)

# 加载数据
print("\n[1/3] 加载数据...")
data = load_all_data()
print(f"✓ 加载了 {len(data)} 个币种")

symbols = list(data.keys())
for symbol in symbols[:5]:
    df = data[symbol]
    print(f"  {symbol}: {len(df)} 条记录, 时间范围 {df.index[0]} 至 {df.index[-1]}")

# 对齐数据
print("\n[2/3] 对齐和预处理...")
data = align_dataframes(data)
data = calculate_returns(data)

common_index = list(data.values())[0].index
print(f"✓ 共同时间范围: {common_index[0]} 至 {common_index[-1]}")
print(f"  共 {len(common_index)} 个时间点")

# 计算特征
print("\n[3/3] 计算特征...")
data = build_feature_matrix(data)

# 显示特征统计
sample_symbol = symbols[0]
df = data[sample_symbol]

feature_cols = [col for col in df.columns if 'rank' in col or 'momentum' in col]
print(f"\n{sample_symbol} 特征示例（最近 5 个时间点）:")
print(df[feature_cols].tail())

# 检查缺失值
print("\n特征完整性检查:")
for symbol in symbols[:3]:
    df = data[symbol]
    total_rows = len(df)
    missing_counts = df[feature_cols].isnull().sum()
    non_missing = total_rows - missing_counts.max()
    coverage = non_missing / total_rows * 100
    print(f"  {symbol}: {non_missing}/{total_rows} 行完整 ({coverage:.1f}%)")

print("\n" + "=" * 60)
print("✓ 数据准备完成！")
print("=" * 60)

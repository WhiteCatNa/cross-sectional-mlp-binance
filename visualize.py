"""可视化回测结果"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from statistics import NormalDist
import config

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'SimHei', 'DejaVu Sans']  # 中文标签
plt.rcParams['axes.unicode_minus'] = False


def plot_equity_curve(equity_curve: pd.Series, save_path: Path = None):
    """绘制权益曲线"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [3, 1]})

    # 权益曲线
    ax1.plot(equity_curve.index, equity_curve.values, label='策略权益', linewidth=2)
    ax1.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', label='初始资金', alpha=0.7)
    ax1.set_title('权益曲线', fontsize=14, fontweight='bold')
    ax1.set_ylabel('权益 (USDT)', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    # 回撤曲线
    cummax = equity_curve.cummax()
    drawdown = (equity_curve - cummax) / cummax
    ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red', label='回撤')
    ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=1.5)
    ax2.axhline(y=-config.MAX_DRAWDOWN_LIMIT, color='orange', linestyle='--',
                label=f'回撤限制 {config.MAX_DRAWDOWN_LIMIT:.1%}', linewidth=2)
    ax2.set_title('回撤', fontsize=14, fontweight='bold')
    ax2.set_ylabel('回撤', fontsize=12)
    ax2.set_xlabel('日期', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"权益曲线已保存: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_returns_distribution(equity_curve: pd.Series, save_path: Path = None):
    """绘制收益率分布"""
    returns = equity_curve.pct_change().dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 直方图
    axes[0].hist(returns, bins=50, alpha=0.7, edgecolor='black')
    axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='零收益')
    axes[0].set_title('收益率分布', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('收益率', fontsize=12)
    axes[0].set_ylabel('频数', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)

    # QQ 图（不依赖 scipy）：样本分位数 vs 标准正态理论分位数，以及最小二乘拟合线
    sample = np.sort(returns.values)
    n = len(sample)
    theory = np.array([NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)])
    slope, intercept = np.polyfit(theory, sample, 1)
    axes[1].scatter(theory, sample, s=6, alpha=0.6)
    axes[1].plot(theory, slope * theory + intercept, color='red', linewidth=1.5)
    axes[1].set_xlabel('理论分位数', fontsize=12)
    axes[1].set_ylabel('样本分位数', fontsize=12)
    axes[1].set_title('正态 Q-Q 图', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"收益率分布图已保存: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_positions_heatmap(positions_history: pd.DataFrame, save_path: Path = None):
    """绘制仓位热力图"""
    # 提取仓位列
    position_cols = [col for col in positions_history.columns if col in config.SYMBOLS]

    if not position_cols:
        print("没有仓位数据")
        return

    positions = positions_history[['timestamp'] + position_cols].set_index('timestamp')

    # 只显示有持仓的币种
    active_symbols = positions.columns[(positions != 0).any()]

    if len(active_symbols) == 0:
        print("没有活跃仓位")
        return

    fig, ax = plt.subplots(figsize=(14, max(8, len(active_symbols) * 0.4)))

    mat = positions[active_symbols].T.values.astype(float)
    lim = float(np.nanmax(np.abs(mat))) or 1.0                       # 以 0 为中心的对称色阶
    im = ax.imshow(mat, aspect='auto', cmap='RdYlGn', vmin=-lim, vmax=lim, interpolation='nearest')
    fig.colorbar(im, ax=ax, label='仓位 (资金占比)')
    ax.set_yticks(range(len(active_symbols)))
    ax.set_yticklabels(active_symbols)
    ticks = np.linspace(0, mat.shape[1] - 1, num=min(8, mat.shape[1])).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(pd.Timestamp(positions.index[i]).date()) for i in ticks], rotation=30)

    ax.set_title('仓位热力图', fontsize=14, fontweight='bold')
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel('币种', fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"仓位热力图已保存: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_leverage_over_time(positions_history: pd.DataFrame, save_path: Path = None):
    """绘制杠杆率随时间变化"""
    if 'leverage' not in positions_history.columns:
        print("没有杠杆数据")
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(positions_history['timestamp'], positions_history['leverage'],
            linewidth=2, label='实际杠杆')
    ax.axhline(y=config.MAX_LEVERAGE, color='red', linestyle='--',
               linewidth=2, label=f'最大杠杆 {config.MAX_LEVERAGE}x')

    ax.set_title('杠杆率变化', fontsize=14, fontweight='bold')
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('杠杆倍数', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"杠杆率图已保存: {save_path}")
    else:
        plt.show()

    plt.close()


def generate_all_plots():
    """生成所有图表"""
    results_dir = config.RESULTS_DIR

    if not results_dir.exists():
        print(f"结果目录不存在: {results_dir}")
        return

    # 加载数据
    equity_curve = pd.read_csv(results_dir / "equity_curve.csv", index_col=0, parse_dates=True).squeeze()
    positions_history = pd.read_csv(results_dir / "positions_history.csv", parse_dates=['timestamp'])

    plots_dir = results_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    print("生成图表...")

    # 权益曲线
    plot_equity_curve(equity_curve, plots_dir / "equity_curve.png")

    # 收益率分布
    plot_returns_distribution(equity_curve, plots_dir / "returns_distribution.png")

    # 仓位热力图
    plot_positions_heatmap(positions_history, plots_dir / "positions_heatmap.png")

    # 杠杆率
    plot_leverage_over_time(positions_history, plots_dir / "leverage_over_time.png")

    print(f"\n所有图表已保存到 {plots_dir}")


if __name__ == "__main__":
    generate_all_plots()

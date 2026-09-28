"""可视化强化学习训练过程"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import config_rl as config

plt.style.use("seaborn-v0_8-whitegrid")  # matplotlib 自带样式，无需 seaborn
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_training_curves(history_path: Path = None):
    """绘制训练曲线"""
    if history_path is None:
        history_path = config.RESULTS_DIR / "training_history.csv"

    if not history_path.exists():
        print(f"训练历史文件不存在: {history_path}")
        return

    df = pd.read_csv(history_path)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 奖励曲线
    ax = axes[0, 0]
    ax.plot(df['episode'], df['reward'], alpha=0.6, linewidth=1)
    ax.plot(df['episode'], df['reward'].rolling(20).mean(), linewidth=2, label='Moving Avg (20)')
    ax.set_title('训练奖励', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. 年化收益率
    ax = axes[0, 1]
    ax.plot(df['episode'], df['annual_return'] * 100, alpha=0.6, linewidth=1)
    ax.plot(df['episode'], (df['annual_return'] * 100).rolling(20).mean(),
            linewidth=2, label='Moving Avg (20)')
    ax.axhline(y=config.TARGET_ANNUAL_RETURN * 100, color='red', linestyle='--',
               linewidth=2, label=f'Target {config.TARGET_ANNUAL_RETURN:.0%}')
    ax.set_title('年化收益率', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Annual Return (%)')
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. 夏普率
    ax = axes[1, 0]
    ax.plot(df['episode'], df['sharpe_ratio'], alpha=0.6, linewidth=1)
    ax.plot(df['episode'], df['sharpe_ratio'].rolling(20).mean(),
            linewidth=2, label='Moving Avg (20)')
    ax.axhline(y=config.TARGET_SHARPE_RATIO, color='red', linestyle='--',
               linewidth=2, label=f'Target {config.TARGET_SHARPE_RATIO:.1f}')
    ax.set_title('夏普率', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Sharpe Ratio')
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. 最大回撤
    ax = axes[1, 1]
    ax.plot(df['episode'], df['max_drawdown'] * 100, alpha=0.6, linewidth=1)
    ax.plot(df['episode'], (df['max_drawdown'] * 100).rolling(20).mean(),
            linewidth=2, label='Moving Avg (20)')
    ax.axhline(y=-config.TARGET_MAX_DRAWDOWN * 100, color='red', linestyle='--',
               linewidth=2, label=f'Target < {config.TARGET_MAX_DRAWDOWN:.0%}')
    ax.set_title('最大回撤', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Max Drawdown (%)')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plots_dir = config.RESULTS_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)
    save_path = plots_dir / "training_curves.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练曲线已保存: {save_path}")
    plt.close()


def plot_loss_curves(history_path: Path = None):
    """绘制损失曲线"""
    if history_path is None:
        history_path = config.RESULTS_DIR / "training_history.csv"

    if not history_path.exists():
        print(f"训练历史文件不存在: {history_path}")
        return

    df = pd.read_csv(history_path)

    if 'policy_loss' not in df.columns:
        print("没有损失数据")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 策略损失
    ax = axes[0]
    ax.plot(df['episode'], df['policy_loss'], linewidth=2)
    ax.set_title('策略损失', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Policy Loss')
    ax.grid(alpha=0.3)

    # 价值损失
    ax = axes[1]
    ax.plot(df['episode'], df['value_loss'], linewidth=2)
    ax.set_title('价值损失', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Value Loss')
    ax.grid(alpha=0.3)

    # 熵
    ax = axes[2]
    ax.plot(df['episode'], df['entropy'], linewidth=2)
    ax.set_title('熵（探索度）', fontsize=14, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Entropy')
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plots_dir = config.RESULTS_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)
    save_path = plots_dir / "loss_curves.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"损失曲线已保存: {save_path}")
    plt.close()


def plot_performance_comparison():
    """绘制验证集/测试集上 RL 与基准策略的指标对比"""
    eval_path = config.RESULTS_DIR / "evaluation_results.csv"

    if not eval_path.exists():
        print(f"评估结果文件不存在: {eval_path}")
        return

    df = pd.read_csv(eval_path)
    metrics = ['annual_return', 'sharpe_ratio', 'max_drawdown']
    labels = ['年化收益率 (%)', '夏普率', '最大回撤 (%)']
    targets = [config.TARGET_ANNUAL_RETURN * 100, config.TARGET_SHARPE_RATIO, -config.TARGET_MAX_DRAWDOWN * 100]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, label, target in zip(axes, metrics, labels, targets):
        pivot = df.pivot(index='strategy', columns='split', values=metric)
        if metric != 'sharpe_ratio':
            pivot = pivot * 100
        pivot.plot(kind='bar', ax=ax, alpha=0.8, rot=0)
        ax.axhline(y=target, color='red', linestyle='--', linewidth=1.5, label='目标')
        ax.axhline(y=0, color='black', linewidth=0.8)
        ax.set_title(label, fontsize=14, fontweight='bold')
        ax.set_xlabel('')
        ax.legend()
        ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plots_dir = config.RESULTS_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)
    save_path = plots_dir / "performance_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"性能对比图已保存: {save_path}")
    plt.close()


def plot_equity_curves():
    """绘制 RL 在验证集和测试集上的权益曲线"""
    fig, ax = plt.subplots(figsize=(14, 5))
    found = False
    for split in ['val', 'test']:
        path = config.RESULTS_DIR / f"equity_{split}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=['timestamp'])
        ax.plot(df['timestamp'], df['equity'], linewidth=1.5, label={'val': '验证集', 'test': '测试集'}[split])
        found = True
    if not found:
        plt.close()
        return
    ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', linewidth=1)
    ax.set_title('RL 策略权益曲线（样本外）', fontsize=14, fontweight='bold')
    ax.set_ylabel('权益 (USDT)')
    ax.legend()
    ax.grid(alpha=0.3)
    plots_dir = config.RESULTS_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)
    save_path = plots_dir / "equity_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"权益曲线已保存: {save_path}")
    plt.close()


def generate_all_plots():
    """生成所有图表"""
    print("生成训练可视化...")

    plot_training_curves()
    plot_loss_curves()
    plot_performance_comparison()
    plot_equity_curves()

    print("\n所有图表已生成完成！")


if __name__ == "__main__":
    generate_all_plots()

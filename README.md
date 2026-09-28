# Binance Futures 强化学习量化策略

基于**强化学习 (PPO) + 横截面因子**的币安永续合约量化交易策略。

## 🎯 目标

- **年化收益率**: ≥ 100%
- **夏普率**: ≥ 3.0
- **最大回撤**: < 5%

## 📁 项目结构

```
├── download.py              # 数据下载脚本
├── config.py               # 基础策略配置
├── config_rl.py            # 强化学习配置
├── data_loader.py          # 数据加载与预处理
├── features.py             # 特征工程（横截面因子）
├── rl_environment.py       # 强化学习交易环境
├── rl_agent.py             # PPO 智能体实现
├── rl_train.py             # 训练流程
├── rl_visualize.py         # 训练可视化
├── model.py                # MLP 模型（备用）
├── position_manager.py     # 仓位管理
├── backtest.py             # 回测引擎
├── strategy.py             # 传统 MLP 策略（备用）
├── visualize.py            # 回测可视化
└── requirements.txt        # 依赖包
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载数据

下载 2021-01 至 2026-08 的币安永续合约数据（4h K线 + 资金费率）：

```bash
python download.py
```

### 3. 训练强化学习模型

```bash
python rl_train.py --episodes 1000
```

训练过程会：
- 在训练集上随机起点采样 episode，每 `EVAL_EVERY` 个 episode 在验证集上评估
- 按**验证集夏普率**保存最佳模型到 `checkpoints/best_model.pth`，每 100 个 episode 保存检查点
- 记录训练历史到 `results/training_history.csv`
- 最后在验证集和测试集上对比 RL 与基准（等权多头、横截面动量），结果写入 `results/evaluation_results.csv`，权益曲线写入 `results/equity_{val,test}.csv`

### 4. 可视化结果

```bash
python rl_visualize.py
```

生成的图表保存在 `results/plots/` 目录：
- `training_curves.png`: 训练指标曲线
- `loss_curves.png`: 损失函数曲线
- `performance_comparison.png`: RL 与基准在验证/测试集上的指标对比
- `equity_curves.png`: RL 样本外权益曲线

## 🧠 策略原理

### 强化学习框架

- **算法**: PPO (Proximal Policy Optimization)
- **状态空间**: 
  - 每个币种的横截面因子（动量、波动率、RSI、资金费率等）
  - 全局状态（权益、回撤、波动率、持仓情况等）
- **动作空间**: 每个币种的仓位分配（连续动作，范围 [-1, 1]）
- **奖励函数**（均值-方差效用，收益已扣除手续费/滑点/资金费）:
  ```
  reward = REWARD_SCALE × (净收益 - RISK_AVERSION × 净收益² - DRAWDOWN_PENALTY × 回撤增量)
  ```
- **时间约定**: 在第 t 根 K 线收盘用已知特征决策，持有到 t+H 根（H = `REBALANCE_INTERVAL`，默认 6 根 = 1 天），无未来信息
- **数据切分**: 训练集 ~2024-06-30 / 验证集 ~2025-08-31（选模型）/ 测试集 至数据终点（只报告一次）

### 横截面因子

1. **动量因子**: 多时间尺度（6/12/24/48 期）
2. **波动率因子**: 滚动标准差
3. **成交量因子**: 成交量均值比、量价相关性
4. **技术指标**: RSI、MA 交叉
5. **资金费率**: 资金费率均值和极端值
6. **横截面排名**: 对每个因子计算币种间排名

### 风控机制

- **单品种仓位限制**: 20%
- **总仓位限制**: 多头/空头各 100%
- **最大杠杆**: 3x
- **回撤控制**: 回撤超过 `EMERGENCY_STOP_DRAWDOWN`（4.5%）时仓位减半

## 📊 数据

- **数据源**: [Binance Vision](https://data.binance.vision/)（公开数据，无需 API Key）
- **币种池**: 16 个主流永续合约（2021 年前上市，避免幸存者偏差）
- **时间范围**: 2021-01 至 2026-08
- **K 线周期**: 4 小时
- **资金费率**: 8 小时一次

## ⚙️ 配置参数

关键参数在 [`config_rl.py`](config_rl.py) 中配置：

```python
# 训练参数
NUM_EPISODES = 1000          # 训练回合数
LEARNING_RATE = 3e-4         # 学习率
GAMMA = 0.99                 # 折扣因子

# 奖励函数
REWARD_SCALE = 100.0         # 奖励缩放
RISK_AVERSION = 5.0          # 方差惩罚
DRAWDOWN_PENALTY = 2.0       # 回撤加深惩罚

# 数据切分
TRAIN_END = "2024-06-30"
VAL_END = "2025-08-31"

# 风控参数
MAX_POSITION_SIZE = 0.20     # 单品种最大仓位
MAX_DRAWDOWN_LIMIT = 0.05    # 最大回撤限制
```

## 📈 性能指标

训练完成后，模型会在测试集上评估以下指标：

- **总收益率**: 回测期间累计收益
- **年化收益率**: 换算成年化
- **夏普率**: 风险调整后收益
- **最大回撤**: 权益曲线最大跌幅
- **波动率**: 收益率标准差（年化）
- **Calmar 比率**: 年化收益 / 最大回撤

## 📉 当前结果（1000 episodes，seed 42）

| 区间 | 策略 | 年化 | 夏普 | 最大回撤 |
|---|---|---|---|---|
| 验证 2024-07 ~ 2025-08 | RL(PPO) | -12.2% | -0.74 | -28.1% |
| 验证 | 等权多头 | 45.1% | 1.09 | -35.1% |
| 测试 2025-09 ~ 2026-08 | RL(PPO) | -27.5% | -2.58 | -35.9% |
| 测试 | 等权多头 | -28.2% | -1.02 | -41.4% |
| 测试 | 横截面动量 | -16.5% | -1.21 | -32.3% |

目标尚未达成。特征 IC 分析显示低波动（IC≈-0.07）与短期反转（IC≈-0.03）在各区间稳定，
但高波动币种的右尾暴涨使简单多空组合亏损。

## 🔄 备用方案

如果强化学习训练时间过长或效果不理想，可以使用传统的**横截面 + MLP** 策略：

```bash
python strategy.py
```

该方案使用监督学习（MLP）预测未来收益，结合横截面排名选股和动态仓位管理。

## 🛠️ 进阶使用

### 继续训练

从检查点继续训练：

```python
from rl_agent import PPOAgent
import config_rl as config

agent = PPOAgent(config.STATE_DIM, config.ACTION_DIM)
agent.load('checkpoints/checkpoint_ep500.pth')
# 继续训练...
```

### 超参数调优

修改 [`config_rl.py`](config_rl.py) 中的参数：
- 增加 `NUM_EPISODES` 延长训练
- 调整奖励权重优化目标
- 修改 `HIDDEN_SIZE` 改变网络容量
- 调整 `LEARNING_RATE` 控制学习速度

### 实盘部署

训练好的模型可以通过以下方式部署：

1. 加载最佳模型
2. 连接币安 API
3. 按照调仓周期（默认 6 根 K 线 = 1 天）执行交易
4. 实时监控风控指标

## 📝 注意事项

- 历史回测结果不代表未来表现
- 实盘交易需考虑滑点、手续费、资金费率等成本
- 建议先在模拟盘测试
- 定期监控策略表现，及时调整

## 📄 许可

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**免责声明**: 本项目仅供学习和研究使用，不构成投资建议。加密货币交易风险极高，请谨慎投资。

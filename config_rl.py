"""强化学习 / 组合策略配置

与 MLP 策略共享的常量（路径、16 币列表、K 线周期、因子窗口、手续费与滑点、调仓间隔等）只在 config.py 定义，
这里直接导入，避免两份配置各改各的。本文件只放强化学习与组合策略自己的参数。
注意：MAX_POSITION_SIZE 在两边含义不同（MLP 单品种上限 15%，RL 单品种上限 20%），因此各自定义。
"""
from pathlib import Path

from config import (  # noqa: F401  共享常量，唯一来源是 config.py
    DATA_DIR, MODEL_DIR, RESULTS_DIR, SYMBOLS, INTERVAL, LOOKBACK_BARS,
    MOMENTUM_PERIODS, VOLATILITY_PERIOD, FUNDING_RATE_THRESHOLD,
    MAX_LEVERAGE, MAX_DRAWDOWN_LIMIT, REBALANCE_INTERVAL,
    INITIAL_CAPITAL, TRADING_FEE, SLIPPAGE,
)

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

# 强化学习参数
N_FEATURES = 15  # 每个币种的特征数（见 rl_environment.FEATURE_COLS）
N_GLOBAL = 4  # 全局状态：回撤、近期波动、多头敞口、空头敞口
STATE_DIM = len(SYMBOLS) * (N_FEATURES + 1) + N_GLOBAL  # +1 为该币种当前仓位
ACTION_DIM = len(SYMBOLS)  # 每个币种一个动作（仓位）
HIDDEN_SIZE = 256  # Actor-Critic 共享层宽度（共享层固定两层，见 rl_agent.ActorCritic）

# PPO 参数
LEARNING_RATE = 3e-4
GAMMA = 0.99  # 折扣因子
GAE_LAMBDA = 0.95  # GAE 参数
CLIP_EPSILON = 0.2  # PPO clip 参数
ENTROPY_COEF = 0.001  # 熵正则化（0.01 时熵项主导，动作 std 越训越大）
LOG_STD_INIT = -1.0  # 动作标准差初值 exp(-1)≈0.37
LOG_STD_MIN = -3.0  # std 下限 ≈0.05
LOG_STD_MAX = -0.5  # std 上限 ≈0.61，防止策略退化为纯噪声
VALUE_LOSS_COEF = 0.5
MAX_GRAD_NORM = 0.5

# 数据切分（按时间，避免未来信息泄露）
TRAIN_END = "2024-06-30"  # 训练集: 数据起点 ~ TRAIN_END
VAL_END = "2025-08-31"  # 验证集: TRAIN_END ~ VAL_END（选模型）；测试集: VAL_END ~ 数据终点

# 训练参数
NUM_EPISODES = 1000
EPISODE_LENGTH = 180  # 每个 episode 的决策步数（1 步 = REBALANCE_INTERVAL 根 K 线，180 步 ≈ 半年）
ROLLOUT_STEPS = 2048  # 每次 PPO 更新前收集的步数
EVAL_EVERY = 10  # 每多少个 episode 在验证集上评估一次
BATCH_SIZE = 64
UPDATE_EPOCHS = 10  # 每次更新的轮数
BUFFER_SIZE = 10000

# 仓位约束（RL 环境）
MAX_POSITION_SIZE = 0.20  # 单品种最大仓位 20%
MAX_TOTAL_LONG = 1.0  # 多头总仓位上限 100%
MAX_TOTAL_SHORT = 1.0  # 空头总仓位上限 100%（多空上限合计 2 倍，因此 RL 环境里 MAX_LEVERAGE=3 实际不起作用）

# 奖励函数参数: reward = REWARD_SCALE * (log(1+净收益) - DRAWDOWN_PENALTY*回撤增量)
REWARD_SCALE = 100.0
DRAWDOWN_PENALTY = 0.0  # 回撤加深时的额外惩罚；>0 会把最优敞口压向空仓（2.0 时任何正敞口期望奖励为负）

# 风控参数（RL 环境）
EMERGENCY_STOP_DRAWDOWN = 0.045  # 紧急止损回撤阈值 4.5%
DRAWDOWN_DELEVER = False  # 回撤超阈值时仓位减半；默认关闭（只在创新高复位，实测几乎永久触发）

# 目标指标（最初设定；同时达成需要样本外真实夏普 5~6，见 README 的差距诊断）
TARGET_ANNUAL_RETURN = 1.0  # 100%
TARGET_SHARPE_RATIO = 3.0
TARGET_MAX_DRAWDOWN = 0.05

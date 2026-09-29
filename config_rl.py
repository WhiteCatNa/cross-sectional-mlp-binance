"""强化学习策略配置"""
from pathlib import Path

# 路径
DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

# 数据参数 - 基于实际下载的数据
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT",
    "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "BCHUSDT", "TRXUSDT", "ETCUSDT",
    "XLMUSDT", "ATOMUSDT",
]
INTERVAL = "4h"
LOOKBACK_BARS = 180

# 因子参数
MOMENTUM_PERIODS = [6, 12, 24, 48]  # 多时间尺度动量
VOLATILITY_PERIOD = 24
FUNDING_RATE_THRESHOLD = 0.0005

# 强化学习参数
N_FEATURES = 15  # 每个币种的特征数（见 rl_environment.FEATURE_COLS）
N_GLOBAL = 4  # 全局状态：回撤、近期波动、多头敞口、空头敞口
STATE_DIM = len(SYMBOLS) * (N_FEATURES + 1) + N_GLOBAL  # +1 为该币种当前仓位
ACTION_DIM = len(SYMBOLS)  # 每个币种一个动作（仓位）
HIDDEN_SIZE = 256
NUM_LAYERS = 3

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

# 仓位约束
MAX_POSITION_SIZE = 0.20  # 单品种最大仓位 20%
MAX_TOTAL_LONG = 1.0  # 多头总仓位上限 100%
MAX_TOTAL_SHORT = 1.0  # 空头总仓位上限 100%
MAX_LEVERAGE = 3.0  # 最大杠杆

# 奖励函数参数: reward = REWARD_SCALE * (log(1+净收益) - DRAWDOWN_PENALTY*回撤增量)
REWARD_SCALE = 100.0
DRAWDOWN_PENALTY = 0.0  # 回撤加深时的额外惩罚；>0 会把最优敞口压向空仓（2.0 时任何正敞口期望奖励为负）

# 风控参数
STOP_LOSS_PCT = 0.04  # 单品种止损 4%
MAX_DRAWDOWN_LIMIT = 0.05  # 最大回撤限制 5%
EMERGENCY_STOP_DRAWDOWN = 0.045  # 紧急止损回撤阈值 4.5%
DRAWDOWN_DELEVER = False  # 回撤超阈值时仓位减半；默认关闭（只在创新高复位，实测几乎永久触发）

# 回测参数
INITIAL_CAPITAL = 10000
TRADING_FEE = 0.0004
SLIPPAGE = 0.0005
REBALANCE_INTERVAL = 6  # 每 6 根 K 线调仓

# 目标指标
TARGET_ANNUAL_RETURN = 1.0  # 100%
TARGET_SHARPE_RATIO = 3.0
TARGET_MAX_DRAWDOWN = 0.05

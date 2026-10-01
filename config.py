"""策略配置"""
from pathlib import Path

# 路径
DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"

# 数据参数 - 基于实际下载的数据
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT",
    "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "BCHUSDT", "TRXUSDT", "ETCUSDT",
    "XLMUSDT", "ATOMUSDT",
]
INTERVAL = "4h"
LOOKBACK_BARS = 180  # 30 天（4h * 6 * 30）

# 因子参数
MOMENTUM_PERIODS = [6, 12, 24, 48]  # 1天、2天、4天、8天
VOLATILITY_PERIOD = 24  # 4天
FUNDING_RATE_THRESHOLD = 0.0005

# MLP 参数
MLP_HIDDEN_LAYERS = [128, 64, 32]
MLP_DROPOUT = 0.3
MLP_EPOCHS = 100
MLP_BATCH_SIZE = 256
TRAIN_TEST_SPLIT = 0.8

# 横截面注意力模型参数（strategy.py --model attention）
ATTN_D_MODEL = 32  # 每个币的表示维度
ATTN_HEADS = 4  # 注意力头数
ATTN_LAYERS = 1  # 自注意力层数
ATTN_DROPOUT = 0.1
ATTN_EPOCHS = 60
ATTN_BATCH_SIZE = 256  # 每批的时点数（每个时点含全部币）

# 仓位参数
MAX_POSITION_SIZE = 0.15  # 单品种最大仓位 15%
TARGET_VOLATILITY = 0.20  # 年化波动率目标 20%
MAX_LEVERAGE = 3  # 最大杠杆

# 风控参数
STOP_LOSS_PCT = 0.03  # 单品种止损 3%
MAX_DRAWDOWN_LIMIT = 0.05  # 组合最大回撤限制 5%
POSITION_REDUCE_THRESHOLD = 0.04  # 回撤达到 4% 时减仓（仅 DRAWDOWN_DELEVER=True 时生效）
DRAWDOWN_DELEVER = False  # 回撤减仓规则默认关闭：回撤按历史最高点计算，只在创新高时复位，
                          # 样本外 87% 的时间仓位被压到 20%，等于长期 0.2 倍仓位
REBALANCE_INTERVAL = 6  # 每 6 根 K 线（1天）调仓一次

# 回测参数
INITIAL_CAPITAL = 10000  # 初始资金 USDT
TRADING_FEE = 0.0004  # 单边手续费 0.04%
SLIPPAGE = 0.0005  # 滑点 0.05%

# 选币参数
TOP_N_LONG = 5  # 做多前 5 名
TOP_N_SHORT = 5  # 做空后 5 名

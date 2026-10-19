"""测试期（2025-09 起）按实盘口径重训 5 个神经网络：每日文件类特征滞后 2 天，10 个种子

    python nn_ew_holdout_lag.py [--workers 4]

与 xs_moo_holdout.py train 相同（重训时点 2025-07-01、2026-01-01、2026-07-01），只是特征滞后 2 天，
检查点和打分写 results/xs_moo/holdout_lag2/。nn_ew_backtest.py 用它算测试期的实盘口径成绩。
"""
import argparse
import os

import universe
import xs_moo_holdout as H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    universe.EXTRAS_LAG_DAYS = 2
    H.OUT = H.OUT.parent / "holdout_lag2"
    H.cmd_train(a.workers)


if __name__ == "__main__":
    main()

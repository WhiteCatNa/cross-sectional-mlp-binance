"""成品与研究共用的核心函数（整合方案第 1 步：成品 nn_ew_live.py 不再 import 研究脚本）

原来分别在 xs_nn_study（split_rows、block）、xs_seq_study（zscore_paths）、xs_moo_forward（check_gaps）里，
逐字搬过来；研究脚本改为从这里 import，行为与数字不变。
"""
import numpy as np
import pandas as pd

INNER_VAL = 0.2
GAP_WINDOWS = [("2022-02-26", "2022-03-01"), ("2022-04-01", "2022-04-03")]   # issue #9 的数据源缺口


def split_rows(p, refit: pd.Timestamp, h: int, inner: float = INNER_VAL):
    """重训时点 refit 的训练日期：标签在 refit 之前完全可知、当期至少 MIN_LIST 个有效币。
    最后 inner 比例的日期做早停用的内部验证；训练段只保留标签在内部验证段开始前已知的日期（清除重叠标签）"""
    import xs_models                                   # 要 torch；check_gaps 不需要，所以放在函数里
    known = np.asarray(p.label_end[h] <= refit)
    n_valid = (p.mask & np.isfinite(p.fwd[h])).sum(axis=1)
    rows = np.flatnonzero(known & (n_valid >= xs_models.MIN_LIST))
    if len(rows) < 20:
        raise ValueError(f"{refit:%Y-%m-%d} 之前可用的训练日期只有 {len(rows)} 个")
    cut = rows[int(len(rows) * (1 - inner))]
    va = rows[rows >= cut]
    tr = rows[(rows < cut) & np.asarray(p.label_end[h][rows] <= p.timestamps[cut])]
    return tr, va


def block(p, rows, h):
    return {'X': p.X[rows], 'mask': p.mask[rows], 'y': p.fwd[h][rows], 'r1': p.fwd[1][rows], 'cost': p.cost[rows]}


def zscore_paths(Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """每个预测期在当天可交易且标签有效的币上做横截面 z 分数（截断 ±3），无效处为 NaN"""
    import xs_models
    return np.stack([xs_models.xs_zscore(Y[:, :, h], mask & np.isfinite(Y[:, :, h])) for h in range(Y.shape[2])],
                    axis=2)


def check_gaps(m, windows=GAP_WINDOWS) -> list:
    """缺口窗口前后都在交易、窗口里却有缺失 K 线的币"""
    bad = []
    for lo, hi in windows:
        a, b = m.index.searchsorted(pd.Timestamp(lo)), m.index.searchsorted(pd.Timestamp(hi))
        if b <= a:
            continue
        live = (m.first_idx < a) & (m.last_idx >= b)
        bad += [m.symbols[j] for j in np.flatnonzero(live & ~m.alive[a:b].all(axis=0))]
    return sorted(set(bad))

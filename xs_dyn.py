"""神经网络信号的动态组合：按各信号自身最近的样本外净表现调整族预算（只用已实现的收益，滞后 2 个决策点）

    python xs_dyn.py              # 输出 results/xs_new/dyn.csv

候选族 = xs_moo 的 5 个神经网络（10 种子）+ xs_new 的新模型（5 种子）。每个族先单独跑一遍全区间（生产旋钮），
得到逐决策点的净收益；第 k 个决策点的预算 ∝ max(滚动窗口内的夏普, 0)（窗口不足 60 个决策点时等权，全部 ≤ 0 时等权）。
总预算之后照常缩放到目标波动，所以只有相对权重起作用。
"""
import numpy as np
import pandas as pd

import config_rl as config
import xs_moo
from accounting import hold
from ensemble_strategy import Ensemble
from xs_moo import FOLDS, TRAIN, VAL, FastBook, cap_net, stats
from xs_new_study import BASE_NN, OUT

NEW = ['master', 'itrans', 'cae', 'lgbm_rank', 'tft_ic', 'tft_listnet', 'tft_sharpe']
LAG = 2
MIN_HIST = 60


def run_dynamic(book, weights, span, target_vol, smooth=0.5, band=0.005, max_net=0.5):
    """weights: {族: [决策点] 预算}，其余同 FastBook.run（rebal_every=1）"""
    lo = int(book.index.searchsorted(pd.Timestamp(span[0]), side='right'))
    hi = int(book.index.searchsorted(pd.Timestamp(span[1]), side='right')) - xs_moo.H
    sel = np.flatnonzero((book.bars >= lo) & (book.bars < hi))
    pos, prev_w = np.zeros(book.N), None
    nets, turns = np.empty(len(sel)), np.empty(len(sel))
    for j, k in enumerate(sel):
        E, idx, cov = book.ctx[k]
        w = np.zeros(book.N)
        if len(idx) >= 2:
            total = sum(b[k] * book.U[f][k] for f, b in weights.items() if b[k])
            if np.ndim(total):
                w[idx] = Ensemble.scale(total, cov, target_vol, max_gross=config.MAX_LEVERAGE)
                w = cap_net(w, max_net)
        w = np.nan_to_num(w)
        w = w if prev_w is None else smooth * w + (1 - smooth) * prev_w
        w = np.where(np.abs(w - pos) < band, pos, w)
        w[~E] = 0.0
        prev_w = w
        nets[j], pos, turns[j], _ = hold(w, pos, book.ar[k], book.fund[k], book.cost[k])
    return pd.DataFrame({'timestamp': book.ts[sel], 'net': nets, 'turnover': turns})


def trailing_weights(R: pd.DataFrame, window: int, mode: str) -> dict:
    """R：[决策点, 族] 单独运行的净收益。返回每个决策点的预算（只用滞后 LAG 个决策点及更早的收益）"""
    past = R.shift(LAG)
    mu = past.rolling(window, min_periods=MIN_HIST).mean()
    sd = past.rolling(window, min_periods=MIN_HIST).std()
    sh = mu / sd
    if mode == 'sharpe+':
        w = sh.clip(lower=0)
    elif mode == 'top3':
        w = (sh.rank(axis=1, ascending=False) <= 3).astype(float).where(sh.notna())
    else:
        raise ValueError(mode)
    w = w.where(w.sum(axis=1) > 0)                         # 历史不足或全部 ≤ 0：等权
    w = w.fillna(1.0)
    return {c: w[c].values for c in R.columns}


def main():
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    pos = m.index.get_indexer(p.timestamps)
    sig = xs_moo.load_signals(m, p, names=set(BASE_NN), seeds='10')
    for n in NEW:
        a = np.full((m.T, m.N), np.nan)
        a[pos] = pd.read_csv(OUT / f"scores_{n}.csv.gz", index_col=0, parse_dates=True).reindex(
            index=p.timestamps, columns=p.symbols).values
        sig[n] = a
    book = FastBook(m, sig, fracs=(0.3,))
    full = (TRAIN[0], VAL[1])
    fams = {n: f"{n}@0.3" for n in sig}
    # 单独运行的净收益（目标波动不影响相对夏普；用 4.5%）
    R = pd.DataFrame({n: book.run({f: 1.0}, full)['net'].values for n, f in fams.items()})
    ts = book.run({fams['tft']: 1.0}, full)['timestamp']
    # 全区间的决策点下标 -> book 的下标
    lo = int(book.index.searchsorted(pd.Timestamp(full[0]), side='right'))
    offset = int(np.flatnonzero(book.bars >= lo)[0])
    rows = []

    def add(name, weights_by_fam, tv):
        W = {fams[n]: np.concatenate([np.zeros(offset), v, np.zeros(len(book.bars) - offset - len(v))])
             for n, v in weights_by_fam.items()}
        tr = stats(run_dynamic(book, W, TRAIN, tv), FOLDS)
        va = stats(run_dynamic(book, W, VAL, tv))
        rows.append({'case': name, 'tv': tv, 'tr_sharpe': tr['sharpe'], 'tr_annual': tr['annual'],
                     'tr_mdd': tr['mdd'], 'tr_turnover': tr['turnover'],
                     'tr_pos_folds': sum(tr[f'f{k}'] > 0 for k in range(len(FOLDS))),
                     'va_sharpe': va['sharpe'], 'va_annual': va['annual'], 'va_mdd': va['mdd'],
                     'va_turnover': va['turnover']})
        print(rows[-1], flush=True)

    ones = lambda names: {n: np.ones(len(R)) for n in names}
    pools = {'5 网络': BASE_NN, '5 网络 + 新模型': BASE_NN + NEW}
    for tv in (0.045, 0.07):
        add('等权 5 网络（对照）', ones(BASE_NN), tv)
        add('等权 5 网络 + 新模型', ones(BASE_NN + NEW), tv)
        for pname, names in pools.items():
            for window in (90, 180, 365):
                for mode in ('sharpe+', 'top3'):
                    add(f'{pname} 动态 {mode} 窗口 {window}', trailing_weights(R[names], window, mode), tv)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "dyn.csv", index=False)
    pd.set_option('display.width', 250)
    print(d.round(3).to_string(index=False))
    R.assign(timestamp=ts.values).to_csv(OUT / "solo_returns.csv", index=False)


if __name__ == "__main__":
    main()

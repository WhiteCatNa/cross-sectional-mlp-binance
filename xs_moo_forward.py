"""xs_moo 候选组合的前向跟踪（方案见 PROGRESS.md"前向跟踪方案"）

    python update_data.py --no-tradfi    # 先刷新 data_live/（需要能连币安，云端不行）
    python xs_moo_forward.py --workers 8

最终配置（用户 2026-10-14 选定）：第二轮推荐点 @11%（results/xs_moo/round2/recommended.json）；同时记录预承诺的默认配置
（5 个神经网络等权 @7%），以及 xs_max 的候选（最终配置 + 横截面资金费两因子 @10.5%），和 xs_more 的候选
（同样的信号，但 20 个种子集成 @9%：神经网络再补训种子 10~19，与种子 0~9 的打分等权平均），都从 FORWARD_START
之后第一个决策点空仓起步。
模型冻结：结构、超参数、10 个种子与测试期相同；重训时点为每年 1 月 1 日、7 月 1 日，只用重训时点前已知的标签
（与 xs_moo_holdout 同一套 _job），前向数据不参与任何训练或选择。每个 (模型, 重训时点) 的 10 种子打分写检查点
results/xs_moo/forward/ckpt_<模型>_<重训时点>.npy；数据变长后同一重训时点的模型不变，但要预测的日期变多，
所以检查点按"预测到哪一天"区分，过期的会重算。
满 180 天之前只记录数字，不做决定。

2026-10-15 项目审查后的改动（/mnt/project-files/项目审查/项目审查报告.md）：
- 溢价指数、持仓量等来自每日文件的数据次日才发布，这里统一滞后 EXTRAS_LAG_DAYS 天（训练与预测同口径），
  前向成绩才是实盘当天真能做到的。注意：这和测试期、研究期的打分口径（不滞后）不同。
- 每个配置再记一份"硬线版"（目标波动 xs_hardline.HARD_LINE_TV = 5%，把 10% 回撤当硬线），名字带 _hard。
- 每次运行把各配置最新决策的目标仓位追加写进 decisions.csv（同一配置同一决策点只记第一次看到的，以后不改），
  pit_summary.csv 用这份日志逐期记账：这是"当时真能下的单"的成绩。returns_*.csv 仍是用当前数据整段回放的结果，
  两者的差就是数据晚到、修订造成的。
- 数据目录里 2022-02/04 的 K 线缺口（issue #9）没补时拒绝运行，提示先跑 backfill_gaps.py。
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
import xs_moo_holdout as H
import xs_seq
from ensemble_strategy import Ensemble, metrics
from forward_test import FORWARD_START, LIVE
from xs_hardline import HARD_LINE_TV
from xs_seq_study import zscore_paths

OUT = config.RESULTS_DIR / "xs_moo" / "forward"
DECIDE_AFTER_DAYS = 180
EXTRA_SEEDS = range(10, 20)                                   # 20 种子候选补训的种子（检查点文件名带 _s10-19）
FACTORS = {'mom56': ('r_56d', 1), 'baz': ('baz', 1), 'lowvol': ('vol_28', -1)}
EXTRAS_LAG_DAYS = 2                                           # 每日文件类数据的发布滞后（天）
DECISIONS = OUT / "decisions.csv"                             # 逐日决策日志（只追加）
GAP_WINDOWS = [("2022-02-26", "2022-03-01"), ("2022-04-01", "2022-04-03")]   # issue #9 的数据源缺口


def configs():
    """研究定的杠杆，以及同样信号的硬线版（目标波动 HARD_LINE_TV）"""
    base = _configs()
    hard = {}
    for name, (w, k, *rest) in base.items():
        hard[f"{name}_hard"] = (w, {**k, 'tv': HARD_LINE_TV}, *rest)
    return {**base, **hard}


def _configs():
    rec = json.loads((config.RESULTS_DIR / "xs_moo" / "round2" / "recommended.json").read_text())
    return {
        'candidate_round2_tv11': ({k[2:]: v for k, v in rec.items() if k.startswith('w_') and v},
                                  {k: rec[k] for k in ('frac', 'smooth', 'band', 'max_net', 'tv')}),
        'candidate_fund_tv105': ({**{k[2:]: v for k, v in rec.items() if k.startswith('w_') and v},
                                  'xs_carry': 0.5, 'xs_fsurp': 0.5},
                                 {**{k: rec[k] for k in ('frac', 'smooth', 'band', 'max_net')}, 'tv': 0.105}),
        'default_ew_tv7': ({s: 1.0 for s in H.MODELS}, dict(frac=0.3, smooth=0.5, band=0.005, max_net=0.5, tv=0.07)),
        'candidate_fund_20s_tv09': ({**{k[2:]: v for k, v in rec.items() if k.startswith('w_') and v},
                                     'xs_carry': 0.5, 'xs_fsurp': 0.5},
                                    {**{k: rec[k] for k in ('frac', 'smooth', 'band', 'max_net')}, 'tv': 0.09}, '20'),
    }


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


def prepare(data_dir=LIVE, allow_gaps=False):
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, data_dir=data_dir, extras=True, extras_lag_days=EXTRAS_LAG_DAYS)
    bad = check_gaps(m)
    if bad and not allow_gaps:
        raise SystemExit(f"{data_dir} 里 2022 年的 K 线缺口没补（{len(bad)} 个币，如 {', '.join(bad[:5])}）。先补：\n"
                         f"  python backfill_gaps.py --src {data_dir} --dst {data_dir}_fixed\n"
                         f"  mv {data_dir} {data_dir}_gappy && mv {data_dir}_fixed {data_dir}\n"
                         f"（或加 --allow-gaps 照旧运行）")
    p = build_panel(m)
    Y, _ = xs_seq.path_returns(m, p.bars)
    start = pd.Timestamp(FORWARD_START)
    refits = [r for r in pd.date_range("2026-07-01", p.timestamps[-1], freq="6MS")]
    rows = []
    for i, r in enumerate(refits):
        hi = refits[i + 1] if i + 1 < len(refits) else p.timestamps[-1] + pd.Timedelta('1D')
        rows.append(np.flatnonzero((p.timestamps >= max(r, start)) & (p.timestamps < hi)))
    return m, p, refits, {'F': xs_seq.step_features(p), 'Yz': zscore_paths(Y, p.mask), 'rows': rows}


def _init(p, data, refits):
    H.REFITS = pd.DatetimeIndex(refits)                       # _job 按下标取重训时点（spawn 启动的子进程也要设）
    H._init(p, data)


def train(m, p, refits, data, workers, seeds=H.SEEDS, tag=''):
    OUT.mkdir(parents=True, exist_ok=True)
    last = f"{p.timestamps[-1]:%Y%m%d}"
    lag = f"_lag{EXTRAS_LAG_DAYS}" if EXTRAS_LAG_DAYS else ''
    ck = lambda n, i: OUT / f"ckpt_{n}_{refits[i]:%Y%m%d}_to{last}{lag}{tag}.npy"
    jobs = [(n, i, s) for n in H.MODELS for i in range(len(refits)) if len(data['rows'][i]) and not ck(n, i).exists()
            for s in seeds]
    print(f"{len(jobs)} 次训练（数据到 {p.timestamps[-1]:%Y-%m-%d}）", flush=True)
    part, t0 = {}, time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(p, data, refits)) as ex:
        for k, (n, i, s, sc, sec) in enumerate(ex.map(H._job, jobs, chunksize=1), 1):
            part.setdefault((n, i), []).append(sc)
            if len(part[(n, i)]) == len(seeds):
                np.save(ck(n, i), H.xs_models.ensemble_scores(part[(n, i)]))
            print(f"  {k}/{len(jobs)} {n} 重训 {refits[i]:%Y-%m} 种子 {s}：{sec:.0f}s（已用 {time.time() - t0:.0f}s）",
                  flush=True)
    scores = {}
    for n in H.MODELS:
        sc = np.full(p.mask.shape, np.nan)
        for i in range(len(refits)):
            if len(data['rows'][i]):
                sc[data['rows'][i]] = np.load(ck(n, i))
        scores[n] = sc
    return scores


def evaluate(m, p, scores, scores20=None):
    """scores：种子 0~9 的打分；scores20：20 种子的打分（没有时跳过 20 种子候选）"""
    pos = m.index.get_indexer(p.timestamps)
    rows = []
    for name, (w, k, *nseeds) in configs().items():
        if nseeds:
            if scores20 is None:
                continue
            sc_used = scores20
        else:
            sc_used = scores
        sig = {}
        for s in w:
            arr = np.full((m.T, m.N), np.nan)
            if s in sc_used:
                arr[pos] = sc_used[s]
            elif s in ('xs_carry', 'xs_fsurp'):
                import xs_max
                arr = xs_max.funding_scores(m, s)
            else:
                feat, sign = FACTORS[s]
                arr[pos] = np.where(p.mask, sign * p.feature(feat), np.nan)
            sig[s] = arr
        ens = Ensemble(m, target_vol=k['tv'], smooth=k['smooth'], band=k['band'], max_net=k['max_net'],
                       budget=w, signals=sig)
        for s in w:
            ens.families[s] = [ens.xs_score(sig[s], frac=k['frac'])]
        dec = ens.latest_decision(FORWARD_START)
        log_decision(name, dec, m)
        df = dec['history']
        df.to_csv(OUT / f"returns_{name}.csv", index=False)
        pd.Series(dec['weights'], index=m.symbols).loc[lambda s: s.abs() > 1e-6] \
            .to_csv(OUT / f"latest_weights_{name}.csv", header=['weight'])
        mt = metrics(df) if len(df) > 1 else {}
        rows.append({'config': name, 'days': len(df), 'latest_decision': str(dec['timestamp']),
                     **{k2: mt.get(k1, np.nan) for k1, k2 in (('annual_return', 'annual'), ('sharpe_ratio', 'sharpe'),
                                                              ('max_drawdown', 'mdd'), ('avg_turnover', 'turnover'),
                                                              ('total_return', 'total'))}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "summary.csv", index=False)
    print(res.round(4).to_string(index=False))
    pit = pit_summary(m)
    if len(pit):
        print("按决策日志记账（当时真能下的单）：")
        print(pit.round(4).to_string(index=False))
    n = int(res['days'].min())
    print(f"前向 {n} 天；满 {DECIDE_AFTER_DAYS} 天之前只记录，不做决定" if n < DECIDE_AFTER_DAYS
          else "已满 180 天：按 PROGRESS.md 的规则判断")


def log_decision(name, dec, m):
    """把最新决策追加进 DECISIONS；同一配置同一决策点已记过就不再写（保留第一次看到的）"""
    ts = str(dec['timestamp'])
    if DECISIONS.exists():
        old = pd.read_csv(DECISIONS, usecols=['config', 'decision'])
        if ((old['config'] == name) & (old['decision'] == ts)).any():
            return
    w = {s: round(float(v), 8) for s, v in zip(m.symbols, dec['weights']) if abs(v) > 1e-6}
    row = pd.DataFrame([{'logged_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'), 'config': name,
                         'decision': ts, 'data_end': str(m.index[-1]), 'extras_lag_days': EXTRAS_LAG_DAYS,
                         'weights': json.dumps(w, sort_keys=True)}])
    DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(DECISIONS, mode='a', header=not DECISIONS.exists(), index=False)


def pit_returns(m, log: pd.DataFrame) -> pd.DataFrame:
    """按日志里的仓位逐期记账（与 Ensemble.run 同一套 hold：持有 H 根、分档成本、资金费）。
    日志断档（某天没跑）时，那一期按上一笔仓位继续持有、不调仓；持有期还没结束的最后一笔不计"""
    from accounting import hold
    from ensemble_strategy import H as HB
    ens = Ensemble(m, budget={})
    col = {s: j for j, s in enumerate(m.symbols)}
    plan = {}
    for _, r in log.iterrows():
        t = int(m.index.get_loc(pd.Timestamp(r['decision'])))
        w = np.zeros(m.N)
        for s, v in json.loads(r['weights']).items():
            if s in col:
                w[col[s]] = v
        plan[t] = w
    if not plan:
        return pd.DataFrame(columns=['timestamp', 'net', 'turnover'])
    pos, w, out = np.zeros(m.N), None, []
    for t in range(min(plan), m.T - HB, HB):
        w = plan.get(t, pos if w is not None else np.zeros(m.N))
        ar = np.nan_to_num(ens.settle[t + HB] / ens.close[t] - 1)
        fund = np.nansum(ens.funding[t + 1:t + HB + 1], axis=0)
        net, pos, turn, _ = hold(w, pos, ar, fund, ens.cost_rate(t))
        out.append({'timestamp': m.index[t], 'net': net, 'turnover': turn, 'logged': t in plan})
    return pd.DataFrame(out)


def pit_summary(m) -> pd.DataFrame:
    if not DECISIONS.exists():
        return pd.DataFrame()
    log = pd.read_csv(DECISIONS)
    rows = []
    for name, g in log.groupby('config', sort=False):
        df = pit_returns(m, g)
        df.to_csv(OUT / f"pit_returns_{name}.csv", index=False)
        mt = metrics(df) if len(df) > 1 else {}
        rows.append({'config': name, 'days': len(df), 'logged_days': int(df['logged'].sum()) if len(df) else 0,
                     **{k2: mt.get(k1, np.nan) for k1, k2 in (('annual_return', 'annual'), ('sharpe_ratio', 'sharpe'),
                                                              ('max_drawdown', 'mdd'), ('total_return', 'total'))}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "pit_summary.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--no-20', action='store_true', help='不训练种子 10~19，跳过 20 种子候选（训练量减半）')
    ap.add_argument('--data-dir', default=str(LIVE))
    ap.add_argument('--allow-gaps', action='store_true', help='数据目录里 2022 年缺口没补也照旧运行')
    a = ap.parse_args()
    from pathlib import Path
    m, p, refits, data = prepare(Path(a.data_dir), a.allow_gaps)
    scores = train(m, p, refits, data, a.workers)
    scores20 = None
    if not a.no_20:
        extra = train(m, p, refits, data, a.workers, EXTRA_SEEDS, '_s10-19')
        scores20 = {n: (scores[n] + extra[n]) / 2 for n in scores}     # 两组各 10 个种子 z 分数均值的平均 = 20 种子均值
    evaluate(m, p, scores, scores20)


if __name__ == "__main__":
    main()

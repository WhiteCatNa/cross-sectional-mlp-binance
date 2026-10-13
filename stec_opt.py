"""STEC+TFT 优化实验台：只在训练期样本外（2022-01 ~ 2024-06）上比较配置，验证集与测试集都不载入

    python stec_opt.py baseline                       # 预注册的 stec_tft 原配置
    python stec_opt.py d32 --set d=32                 # 覆盖任意超参数（见 BASE）
    python stec_opt.py ch+amihud --set 'rank_channels=+amihud_28'

行情截断在 TRAIN_END，重训时点只取 TRAIN_END 之前的 5 个（2022-01 起每 6 个月），走步、清除重叠标签与
xs_seq_study 完全相同。每个配置报告：
- 逐日秩相关（对 1 天、7 天收益），以及按 5 个半年区间分别计算的值
- 生产组合机制（目标波动 4.5%、成本、资金费、平滑、不调仓区间、净敞口）下的独立运行与替换横截面动量族后的组合
输出 results/stec_opt/<名字>/，并追加到 results/stec_opt/leaderboard.csv。
选择只看这里的数字；入选的少数候选再一次性在验证期确认（另行运行，不在本脚本里）。
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
from ensemble_strategy import Ensemble, metrics
from universe import DynamicMarket
from xs_features import FEATURES, build_panel
import xs_models
import xs_nn_study
from xs_nn_study import REFITS, split_rows, to_signal
import xs_seq
import xs_seq_models
from xs_seq_study import REPLACE, STUDY_TV, zscore_paths

OUT = config.RESULTS_DIR / "stec_opt"
SEL_REFITS = [r for r in REFITS if r < pd.Timestamp(config.TRAIN_END)]
SEL_SPAN = ("2022-01-01", config.TRAIN_END)
FOLDS = [(str(a.date()), str(b.date())) for a, b in zip(SEL_REFITS, SEL_REFITS[1:] + [pd.Timestamp(config.TRAIN_END)])]

BASE = dict(kind='stec_tft', d=16, heads=4, dropout=0.2, lr=1e-3, batch_days=16, max_epochs=40, patience=5,
            graph_weight=0.5, graph_mid=8, graph_rank=4, cascade_split=2, cascade_lambda=(0.9, 1.0),
            seq_len=xs_seq.SEQ_LEN, data='data_fixed', oi_lag=0, ts_channels=list(xs_seq.TS_CHANNELS), rank_channels=list(xs_seq.RANK_CHANNELS),
            score_weights=None, loss='mse', weight_decay=0.0, seeds=5)
_G: dict = {}
# 依赖每日文件（溢价指数、持仓量、多空比、主动买卖比）的特征，实盘时最新 1~2 天拿不到
DELAYED = {'premium_1d', 'fund_surprise', 'oi_chg_1d', 'oi_chg_7d', 'oi_to_vol', 'ls_account', 'ls_chg_7d', 'taker_ratio'}


def parse_set(items) -> dict:
    cfg = json.loads(json.dumps(BASE))
    for it in items or []:
        k, v = it.split('=', 1)
        if k not in cfg:
            raise SystemExit(f"未知参数 {k}")
        if isinstance(cfg[k], list) and v.startswith(('+', '-')):          # 列表增删：+a,b / -a
            names = v[1:].split(',')
            cfg[k] = cfg[k] + [n for n in names if n not in cfg[k]] if v[0] == '+' else [n for n in cfg[k] if n not in names]
        else:
            cfg[k] = json.loads(v) if v[:1] in '[{0123456789-.tfn' or v in ('true', 'false', 'null') else v
    return cfg


def step_features(p, cfg) -> np.ndarray:
    """同 xs_seq.step_features，但通道可配置：时间序列通道取自固定的候选集，排名通道可取任意 FEATURES"""
    clip = xs_seq.CLIP
    with np.errstate(invalid='ignore', divide='ignore'):
        ts = {k: p.feature(k) for k in ('nr_1d', 'nr_7d', 'nr_28d', 'baz_8_24', 'baz_16_48', 'baz_32_96', 'baz')}
        ts['nr_56d'] = p.feature('r_56d') / (p.feature('vol_28') * np.sqrt(56))
        ts['nr_3d'] = p.feature('r_3d') / (p.feature('vol_28') * np.sqrt(3))
        ts['nr_14d'] = p.feature('r_14d') / (p.feature('vol_28') * np.sqrt(14))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mkt = np.nanmean(np.where(p.mask, np.clip(ts['nr_1d'], -clip, clip), np.nan), axis=1)
    ts['mkt_nr_1d'] = np.broadcast_to(mkt[:, None], p.mask.shape)
    chans = [np.clip(np.nan_to_num(ts[k], nan=0.0, posinf=0.0, neginf=0.0), -clip, clip) for k in cfg['ts_channels']]
    for k in cfg['rank_channels']:
        x = p.X[:, :, FEATURES.index(k)]
        if cfg['oi_lag'] and k in DELAYED:             # 实盘时每日文件次日才发布：用 oi_lag 天前的排名
            x = np.vstack([np.zeros((cfg['oi_lag'], x.shape[1]), x.dtype), x[:-cfg['oi_lag']]])
        chans.append(x)
    return np.stack(chans, axis=2).astype(np.float32)


def apply_cfg(cfg):
    """把配置写进 xs_seq_models 的模块常量（fit/STEC 层在运行时读取它们）"""
    M = xs_seq_models
    M.LR, M.BATCH_DAYS, M.MAX_EPOCHS, M.PATIENCE = cfg['lr'], cfg['batch_days'], cfg['max_epochs'], cfg['patience']
    M.GRAPH_MID, M.GRAPH_RANK, M.GRAPH_WEIGHT = cfg['graph_mid'], cfg['graph_rank'], cfg['graph_weight']
    M.CASCADE_SPLIT, M.CASCADE_LAMBDA = cfg['cascade_split'], tuple(cfg['cascade_lambda'])
    L = cfg['seq_len']
    M.sequences = lambda F, rows, L=L: xs_seq.sequences(F, rows, L)
    orig_build = M.TFT

    def build(kind, n_in, n_nodes):
        if kind in ('tft', 'stec_tft'):
            return orig_build(n_in, d=cfg['d'], heads=cfg['heads'], dropout=cfg['dropout'],
                              stec=kind == 'stec_tft', n_nodes=n_nodes)
        if kind.startswith('v_'):                         # 结构变体：在 stec_variants*.py 里注册（VARIANTS = {名字: 构造函数}）
            return _variant(kind)['build'](n_in, n_nodes, cfg)
        return _orig_build(kind, n_in, n_nodes)
    M.build = build
    if cfg['kind'].startswith('v_') and 'loss' in _variant(cfg['kind']):
        M.loss_fn = _variant(cfg['kind'])['loss']
    if cfg['weight_decay']:
        import torch
        adam = torch.optim.Adam
        M.torch.optim.Adam = lambda params, lr: adam(params, lr=lr, weight_decay=cfg['weight_decay'])
    if cfg['loss'] != 'mse':
        M.loss_fn = make_loss(cfg['loss'], _orig_loss)


_orig_build, _orig_loss = xs_seq_models.build, xs_seq_models.loss_fn


def _variant(kind):
    """在 stec_variants*.py 里查找结构变体：每个模块提供 VARIANTS = {kind: {'build': fn(n_in, n_nodes, cfg), 'loss': 可选 fn(kind, out, y, ok)}}"""
    import glob
    import importlib
    for f in sorted(glob.glob(str(Path(__file__).parent / 'stec_variants*.py'))):
        mod = importlib.import_module(Path(f).stem)
        if kind in getattr(mod, 'VARIANTS', {}):
            return mod.VARIANTS[kind]
    raise ValueError(f"找不到结构变体 {kind}")


def make_loss(name, base):
    """mse 之外的损失：'mse+ic' = mse − 0.5 × 当批每个预测期跨币的皮尔逊相关均值（按决策日分组）"""
    import torch

    def ic_term(pred, y, ok, day):
        tot, n = 0.0, 0
        for d in torch.unique(day):
            sel = day == d
            for h in range(pred.shape[1]):
                o = ok[sel, h]
                if o.sum() < 5:
                    continue
                a, b = pred[sel, h][o], y[sel, h][o]
                a, b = a - a.mean(), b - b.mean()
                tot = tot + (a * b).sum() / (a.norm() * b.norm() + 1e-8)
                n += 1
        return tot / max(n, 1)

    def loss(kind, out, y, ok):
        l = base(kind, out, y, ok)
        if name == 'mse+ic':
            l = l - 0.5 * ic_term(out['pred'], torch.nan_to_num(y), ok, out['_day'])
        return l
    return loss


def _init(data, cfg):
    global _G
    _G = data
    import torch
    torch.set_num_threads(1)
    apply_cfg(cfg)
    if cfg['loss'] != 'mse':                               # 损失需要知道每条序列属于哪个决策日
        fwd = xs_seq_models._forward

        def _forward(model, b):
            out = fwd(model, b)
            out['_day'] = b['day']
            return out
        xs_seq_models._forward = _forward


def _job(args):
    i, seed = args
    tr, va = _G['splits'][i]
    t0 = time.time()
    predict = xs_seq_models.fit(_G['kind'], _G['F'], _G['mask'], _G['Yz'], tr, va, seed=seed,
                                max_epochs=_G['max_epochs'])
    rows = _G['pred_rows'][i]
    scores, path = predict(rows, return_path=True)
    return i, seed, rows, scores, path, predict.epochs, time.time() - t0


_MARKET = {}
FULL_REFITS = lambda p: list(pd.date_range("2022-01-01", p.timestamps[-1], freq="6MS"))


def prepare(cfg, full=False):
    """full=False：选择用，行情截断在 TRAIN_END、只用 TRAIN_END 之前的重训时点。
    full=True：冻结的候选在验证期和留出集上的走步预测，行情到数据末尾，重训时点每 6 个月一次直到末尾
    （每次重训只用当时已知的标签，与实盘重训相同）"""
    from download import SYMBOLS
    key = (cfg['data'], full)
    if _MARKET.get('data') != key:
        _MARKET.clear()
        _MARKET['data'] = key
    if 'm' not in _MARKET:
        from pathlib import Path
        m = DynamicMarket(SYMBOLS, data_dir=Path(__file__).parent / cfg['data'], end=None if full else config.TRAIN_END,
                          extras=True)
        p = build_panel(m)
        Y, _ = xs_seq.path_returns(m, p.bars)
        _MARKET.update(m=m, p=p, Y=Y, Yz=zscore_paths(Y, p.mask))
    m, p = _MARKET['m'], _MARKET['p']
    refits = FULL_REFITS(p) if full else SEL_REFITS
    end = p.timestamps[-1] + pd.Timedelta(days=1) if full else pd.Timestamp(config.TRAIN_END)
    splits = [split_rows(p, r, xs_seq.HORIZON) for r in refits]
    pred_rows = []
    for i, r in enumerate(refits):
        hi = refits[i + 1] if i + 1 < len(refits) else end
        pred_rows.append(np.flatnonzero((p.timestamps >= r) & (p.timestamps < hi)))
    data = {'F': step_features(p, cfg), 'mask': p.mask, 'Yz': _MARKET['Yz'], 'splits': splits,
            'pred_rows': pred_rows, 'kind': cfg['kind'], 'max_epochs': cfg['max_epochs']}
    return m, p, data


def evaluate(m, p, score, path, cfg) -> dict:
    if cfg['score_weights'] is not None:
        w = np.asarray(cfg['score_weights'], dtype=float)
        score = np.where(np.isfinite(score), np.nansum(path * w, axis=2), np.nan)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for name, (lo, hi) in [('all', SEL_SPAN)] + [(f'f{k}', f) for k, f in enumerate(FOLDS)]:
            sel = np.asarray((p.timestamps >= pd.Timestamp(lo)) & (p.timestamps < pd.Timestamp(hi)))
            ic1 = xs_models.daily_rank_ic(score[sel], p.fwd[1][sel], p.mask[sel])
            ic7 = xs_models.daily_rank_ic(score[sel], p.fwd[7][sel], p.mask[sel])
            out[f'{name}_ic1'], out[f'{name}_ic7'] = np.nanmean(ic1), np.nanmean(ic7)
    sig = to_signal(m, p, score)
    for usage, budget in (('solo', {'xs': 1}), ('combo', REPLACE)):
        ens = Ensemble(m, target_vol=STUDY_TV, budget=budget, signals={'xs': sig})
        df = ens.run(SEL_SPAN)
        mt = metrics(df)
        out.update({f'{usage}_sharpe': mt['sharpe_ratio'], f'{usage}_annual': mt['annual_return'],
                    f'{usage}_mdd': mt['max_drawdown'], f'{usage}_turnover': mt['avg_turnover']})
        ts = pd.to_datetime(df['timestamp'])
        for k, (lo, hi) in enumerate(FOLDS):
            r = df['net'].values[(ts >= lo) & (ts < hi)]
            out[f'{usage}_f{k}_sharpe'] = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.0
    return out


def run(name, cfg, workers, full=False):
    t0 = time.time()
    m, p, data = prepare(cfg, full)
    jobs = [(i, s) for i in range(len(data['splits'])) for s in range(cfg['seeds'])]
    jobs.sort(key=lambda j: -j[0])
    B, N = data['mask'].shape
    preds = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data, cfg)) as ex:
        for i, seed, rows, sc, pa, ep, sec in ex.map(_job, jobs, chunksize=1):
            preds.setdefault(i, (rows, [], [], [], []))
            preds[i][1].append(sc), preds[i][2].append(pa), preds[i][3].append(ep), preds[i][4].append(seed)
    score, path = np.full((B, N), np.nan), np.full((B, N, xs_seq.HORIZON), np.nan)
    per_seed = np.full((cfg['seeds'], B, N), np.nan, dtype=np.float32)       # 单种子打分，用来看结果对种子的敏感度
    epochs = []
    for i, (rows, sc, pa, ep, sd) in preds.items():
        score[rows] = xs_models.ensemble_scores(sc)
        for k, s in zip(sd, sc):
            per_seed[k][rows] = s
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            path[rows] = np.nanmean(np.stack(pa), axis=0)
        epochs += ep
    if full:                                               # 只保存打分，评估在 portfolio_opt.py holdout 里做
        d = OUT / 'full' / name
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(score, index=p.timestamps, columns=p.symbols).to_csv(d / "scores.csv.gz")
        np.save(d / "seed_scores.npy", per_seed)
        (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
        return {'name': name, 'minutes': (time.time() - t0) / 60}
    res = {'name': name, **evaluate(m, p, score, path, cfg), 'epochs_mean': float(np.mean(epochs)),
           'minutes': (time.time() - t0) / 60, 'config': json.dumps({k: v for k, v in cfg.items() if v != BASE[k]},
                                                                      ensure_ascii=False)}
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(score, index=p.timestamps, columns=p.symbols).to_csv(d / "scores.csv.gz")
    np.save(d / "path.npy", path.astype(np.float32))
    np.save(d / "seed_scores.npy", per_seed)
    (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
    (d / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    lb = OUT / "leaderboard.csv"
    board = pd.concat([pd.read_csv(lb), pd.DataFrame([res])]) if lb.exists() else pd.DataFrame([res])
    board.drop_duplicates('name', keep='last').to_csv(lb, index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--full', action='store_true', help='冻结候选的全区间走步预测（含验证期与留出集），只存打分')
    ap.add_argument('--config', help='直接读一个 config.json（例如 results/stec_opt/<名字>/config.json）')
    args = ap.parse_args()
    cfg = parse_set(args.set)
    if args.config:
        cfg = {**cfg, **json.loads(Path(args.config).read_text())}
        for it in args.set:
            k, v = it.split('=', 1)
            cfg[k] = parse_set([it])[k]
    res = run(args.name, cfg, args.workers, args.full)
    if args.full:
        print(json.dumps(res, ensure_ascii=False))
        return
    keys = ['all_ic1', 'all_ic7', 'solo_sharpe', 'combo_sharpe', 'combo_mdd', 'solo_turnover', 'epochs_mean', 'minutes']
    print(json.dumps({k: round(float(res[k]), 4) for k in keys}, ensure_ascii=False))
    print('folds solo sharpe:', [round(float(res[f'solo_f{k}_sharpe']), 2) for k in range(len(FOLDS))])
    print('folds ic7:', [round(float(res[f'f{k}_ic7']), 3) for k in range(len(FOLDS))])


if __name__ == "__main__":
    main()

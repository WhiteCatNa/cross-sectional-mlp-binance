"""模型层多目标搜索（Optuna，多目标 TPE）：在训练期样本外上同时最大化 7 天秩相关和组合净夏普

    python model_search.py --trials 30 --workers 6

每个试验调用 stec_opt.run（5 个重训时点 × 3 个种子），结果照常写进 results/stec_opt/ 和排行榜，
试验记录在 results/stec_opt/model_search.db（可以中断后接着跑）。
两个目标：
- ic7：5 个半年区间 7 天秩相关的均值（对种子不敏感，是主要依据）
- combo：生产组合（趋势 + 资金费套利 + 模型，目标波动 4.5%，含成本和资金费）的净夏普
排行榜里已有的同配置实验（ref3、v_xattn、v_corrgraph）作为已完成的试验加进来，不重跑。
组合层的权重、目标波动、调仓等参数由 portfolio_opt.py 另行搜索，这里只挑模型。
"""
import argparse
import json

import numpy as np
import optuna
import pandas as pd

import stec_opt

DB = f"sqlite:///{stec_opt.OUT / 'model_search.db'}"
CHANNELS = {'base': [], 'no_oi': ['rank_channels=-oi_chg_7d'],
            'plus': ['rank_channels=+amihud_28,fund_28d,beta_28,idio_28']}
SPACE = {
    'kind': optuna.distributions.CategoricalDistribution(['stec_tft', 'v_stec_xattn', 'v_stec_corrgraph', 'v_stec_featdrop']),
    'd': optuna.distributions.CategoricalDistribution([16, 32]),
    'dropout': optuna.distributions.FloatDistribution(0.1, 0.3, step=0.05),
    'lr': optuna.distributions.CategoricalDistribution([0.0005, 0.001, 0.002]),
    'patience': optuna.distributions.CategoricalDistribution([5, 8]),
    'weight_decay': optuna.distributions.CategoricalDistribution([0.0, 1e-5, 1e-4]),
    'seq_len': optuna.distributions.CategoricalDistribution([31, 63, 126]),
    'graph_weight': optuna.distributions.CategoricalDistribution([0.25, 0.5, 0.75]),
    'loss': optuna.distributions.CategoricalDistribution(['mse', 'mse+ic']),
    'channels': optuna.distributions.CategoricalDistribution(list(CHANNELS)),
}
DEFAULT = dict(kind='stec_tft', d=16, dropout=0.2, lr=0.001, patience=5, weight_decay=0.0, seq_len=63,
               graph_weight=0.5, loss='mse', channels='base')
KNOWN = {'ref3': {}, 'v_xattn': {'kind': 'v_stec_xattn'}, 'v_corrgraph': {'kind': 'v_stec_corrgraph'}}


def to_cfg(params: dict, seeds: int) -> dict:
    sets = [f'{k}={json.dumps(v)}' if not isinstance(v, str) else f'{k}={v}'
            for k, v in params.items() if k != 'channels']
    return stec_opt.parse_set(sets + CHANNELS[params['channels']] + ['oi_lag=2', f'seeds={seeds}'])


def objectives(res: dict) -> tuple:
    ic7 = float(np.mean([res[f'f{k}_ic7'] for k in range(len(stec_opt.FOLDS))]))
    return ic7, float(res['combo_sharpe'])


def name_of(params: dict) -> str:
    short = {'stec_tft': 'stec', 'v_stec_xattn': 'xattn', 'v_stec_corrgraph': 'corr', 'v_stec_featdrop': 'fdrop'}
    p = params
    return (f"ms_{short[p['kind']]}_d{p['d']}_do{p['dropout']:.2f}_lr{p['lr']}_p{p['patience']}_wd{p['weight_decay']}"
            f"_L{p['seq_len']}_gw{p['graph_weight']}_{p['loss']}_{p['channels']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--max-seq', type=int, default=63)
    args = ap.parse_args()
    sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, n_startup_trials=8)
    study = optuna.create_study(study_name='model', storage=DB, load_if_exists=True, sampler=sampler,
                                directions=['maximize', 'maximize'])
    board = pd.read_csv(stec_opt.OUT / 'leaderboard.csv').set_index('name')
    done = {t.user_attrs.get('run') for t in study.trials}
    for run, over in KNOWN.items():                      # 已有结果直接登记为完成的试验
        if run in board.index and run not in done:
            params = {**DEFAULT, **over}
            study.add_trial(optuna.trial.create_trial(params=params, distributions=SPACE,
                                                      values=objectives(board.loc[run]), user_attrs={'run': run}))
    while sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) < args.trials:
        trial = study.ask(SPACE)
        name = name_of(trial.params)
        if trial.params['seq_len'] > args.max_seq:          # 太慢：seq 126 + d32 一个试验 3 种子超过 1.5 小时
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            continue
        trial.set_user_attr('run', name)
        if name in board.index:                          # 同一配置已经跑过（例如中断后重启）
            study.tell(trial, objectives(board.loc[name]))
            continue
        try:
            res = stec_opt.run(name, to_cfg(trial.params, args.seeds), args.workers)
        except Exception as e:                           # 不让单个试验的失败中断整个搜索
            print(f"{name} 失败: {e!r}", flush=True)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        vals = objectives(res)
        study.tell(trial, vals)
        board = pd.read_csv(stec_opt.OUT / 'leaderboard.csv').set_index('name')
        print(f"[{trial.number}] {name}  ic7={vals[0]:.4f}  combo={vals[1]:.3f}  {res['minutes']:.1f} 分钟", flush=True)
    print("Pareto 前沿:")
    for t in study.best_trials:
        print(f"  {t.user_attrs['run']}  ic7={t.values[0]:.4f}  combo={t.values[1]:.3f}")


if __name__ == "__main__":
    main()

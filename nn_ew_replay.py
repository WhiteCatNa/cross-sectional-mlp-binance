"""回放：如果 N 天前就把成品开上（模拟盘），到今天会是什么样；并和 56 天横截面动量对比

    python nn_ew_replay.py                       # 最近 30 天，用 results/nn_ew/live/models 里已训练好的模型（只预测，不训练）
    python nn_ew_replay.py --days 60
    python nn_ew_replay.py --start 2026-09-29

逐日决策、记账、风控都直接调用 nn_ew_live.decide + PaperAccount（和模拟盘同一段代码），只是把"现在"换成历史上每天的决策点。
动量对照组走的也是同一条路径：打分换成过去 56 天收益，组合方式（前后 20%、1/波动加权、目标波动 5%、平滑、手续费）不变。
结果写在 results/nn_ew/replay/：summary.md、每天净值和持仓 CSV、几张图。不改 results/nn_ew/live/ 的任何东西。
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import nn_ew_live as L
from accounting import BARS_PER_DAY
from ensemble_strategy import Ensemble

OUT = L.config.RESULTS_DIR / "nn_ew" / "replay"
MOM_DAYS = 56


def momentum_scorer(m, days: int = MOM_DAYS):
    ens = Ensemble(m, budget={})
    lag = days * BARS_PER_DAY
    logp = np.log(ens.close)

    def score(_m, t):
        s = logp[t] - logp[t - lag] if t >= lag else np.full(m.N, np.nan)
        return {n: s for n in L.MODELS}                       # 5 个"模型"都给同一个打分 = 单一动量因子
    score.pending_refit = None
    return score


def run(name: str, m, bars, root: Path, scorer, workers: int, models_src=None) -> L.Paths:
    if root.exists():
        shutil.rmtree(root)
    paths = L.Paths(root)
    root.mkdir(parents=True)
    if models_src is not None:
        (root / "models").symlink_to(Path(models_src).resolve())
    state = json.loads(json.dumps(L.DEFAULT_STATE))
    state.update(status="on", mode="paper", config={**L.CONFIG, "preset": "tft2", "weights": L.PRESETS["tft2"]})
    L.save_state(state, paths)
    L.ledger(paths, "on", state)
    for t in bars:
        if state["status"] != "on":
            break
        L.decide(state, m, paths, workers, now=m.index[t] + pd.Timedelta(hours=5),
                 account=L.PaperAccount(state), scorer=scorer, t=t)
    # 最后一次决策之后按最新 K 线盯市
    ens = Ensemble(m, budget={})
    _, eq = L.PaperAccount(state).snapshot(ens, m.T - 1)
    state["equity_mark"], state["mark_time"] = float(eq), str(m.index[-1])
    L.save_state(state, paths)
    print(f"{name}：{len(bars)} 次决策，最终权益 {eq:.4f}（盯市到 {m.index[-1]}）", flush=True)
    return paths


def daily(paths: L.Paths, m) -> pd.DataFrame:
    """按决策日的净值（每个决策点成交后权益）+ 最后盯市一点"""
    lg = pd.read_csv(paths.ledger)
    lg = lg[lg["event"].isin(["decision", "kill_switch"])]
    st = L.load_state(paths)
    eq = pd.Series(lg["equity"].astype(float).values, index=pd.to_datetime(lg["decision"]))
    eq = pd.concat([pd.Series([1.0], index=[eq.index[0] - pd.Timedelta("1D")]), eq,
                    pd.Series([st["equity_mark"]], index=[pd.Timestamp(st["mark_time"])])])
    eq = eq[~eq.index.duplicated(keep="last")]
    return pd.DataFrame({"equity": eq, "drawdown": eq / eq.cummax() - 1})


def positions(paths: L.Paths) -> pd.DataFrame:
    rows = [json.loads(x) for x in (paths.root / "positions.jsonl").read_text().splitlines()]
    df = pd.DataFrame([r["w"] for r in rows], index=pd.to_datetime([r["t"] for r in rows])).fillna(0.0)
    return df.sort_index(axis=1)


def turnover(paths: L.Paths) -> pd.Series:
    out = {}
    for f in sorted(paths.orders.glob("*.csv")):
        o = pd.read_csv(f)
        out[pd.to_datetime(f.stem.split("_")[0], format="%Y%m%d%H")] = float(o["delta_weight"].abs().sum()) if len(o) else 0.0
    return pd.Series(out).sort_index()


def contribution(pos: pd.DataFrame, m) -> pd.DataFrame:
    """每个持有期：权重 × (下一决策点收盘 / 本决策点收盘 - 1) - 权重 × 资金费；最后一段算到最新 K 线"""
    ens = Ensemble(m, budget={})
    idx = {s: j for j, s in enumerate(m.symbols)}
    ts = list(pos.index) + [m.index[-1]]
    rows = []
    for k, t0 in enumerate(pos.index):
        a, b = m.index.get_indexer([t0])[0], m.index.get_indexer([ts[k + 1]])[0]
        if a < 0 or b <= a:
            continue
        for s, w in pos.loc[t0].items():
            if abs(w) < 1e-10 or s not in idx:
                continue
            j = idx[s]
            ret = float(np.nan_to_num(ens.settle[b, j] / ens.close[a, j] - 1))
            fund = float(np.nansum(ens.funding[a + 1:b + 1, j]))
            rows.append({"t": t0, "symbol": s, "weight": w, "price": w * ret, "funding": -w * fund})
    return pd.DataFrame(rows)


def kpi(eq: pd.Series, to: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    days = max(1.0, (eq.index[-1] - eq.index[0]).total_seconds() / 86400)
    return {"区间收益": eq.iloc[-1] / eq.iloc[0] - 1, "年化（按天数折算）": (eq.iloc[-1] / eq.iloc[0]) ** (365 / days) - 1,
            "年化波动": r.std() * np.sqrt(365) if len(r) > 1 else np.nan,
            "夏普": r.mean() / r.std() * np.sqrt(365) if len(r) > 1 and r.std() > 0 else np.nan,
            "最大回撤": float((eq / eq.cummax() - 1).min()), "日均换手": float(to.mean()) if len(to) else np.nan,
            "上涨天数占比": float((r > 0).mean()) if len(r) else np.nan}


def charts(out: Path, res: dict, m, btc: pd.Series) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti TC", "Noto Sans CJK SC",
                                       "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    files = []
    nn, mo = res["nn"], res["mom"]
    col = {"nn": "#2a6fdb", "mom": "#e07b20", "btc": "#9aa0a6"}
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, lab in (("nn", "成品 5 个神经网络（TFT 2 倍）"), ("mom", f"{MOM_DAYS} 天横截面动量")):
        e = res[k]["daily"]["equity"]
        ax[0].plot(e.index, (e - 1) * 100, color=col[k], lw=2, label=f"{lab}  {(e.iloc[-1] - 1) * 100:+.2f}%")
        ax[1].plot(e.index, res[k]["daily"]["drawdown"] * 100, color=col[k], lw=1.5)
    if btc is not None:
        ax0b = ax[0].twinx()
        ax0b.plot(btc.index, (btc / btc.iloc[0] - 1) * 100, color=col["btc"], lw=1, ls="--", label="BTC（右轴）")
        ax0b.set_ylabel("BTC %", color=col["btc"])
        ax0b.legend(loc="lower right", fontsize=9)
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_ylabel("累计收益 %")
    ax[0].legend(loc="upper left", fontsize=9)
    ax[0].set_title("如果一个月前开上：净值（扣手续费和资金费，目标波动 5%）")
    ax[1].set_ylabel("回撤 %")
    fig.tight_layout()
    files.append(out / "1_净值回撤对比.png")
    fig.savefig(files[-1], dpi=130)
    plt.close(fig)

    # 持仓热力图（成品）：按平均绝对权重取前 25 个币
    pos = nn["pos"]
    top = pos.abs().mean().sort_values(ascending=False).index[:25]
    p = pos[top].T * 100
    lim = max(1e-6, float(np.nanmax(np.abs(p.values))))
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(p.values, aspect="auto", cmap="RdYlGn", vmin=-lim, vmax=lim)
    ax.set_yticks(range(len(top)), [s.replace("USDT", "") for s in top], fontsize=8)
    step = max(1, len(p.columns) // 10)
    ax.set_xticks(range(0, len(p.columns), step), [d.strftime("%m-%d") for d in p.columns[::step]], fontsize=8)
    fig.colorbar(im, ax=ax, label="权重 %（绿 = 多，红 = 空）")
    ax.set_title("成品每天的目标持仓（平均仓位最大的 25 个币）")
    fig.tight_layout()
    files.append(out / "2_持仓热力图.png")
    fig.savefig(files[-1], dpi=130)
    plt.close(fig)

    # 按币贡献
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    for ax, k, lab in ((axs[0], "nn", "成品"), (axs[1], "mom", f"{MOM_DAYS} 天动量")):
        c = res[k]["contrib_sym"]["total"].sort_values()
        c = pd.concat([c.head(8), c.tail(8)]).drop_duplicates() * 100
        ax.barh([s.replace("USDT", "") for s in c.index], c.values, color=["#c53030" if v < 0 else "#1f8a4c" for v in c])
        ax.set_title(f"{lab}：按币贡献（%，含资金费）")
        ax.axvline(0, color="k", lw=.6)
    fig.tight_layout()
    files.append(out / "3_按币贡献.png")
    fig.savefig(files[-1], dpi=130)
    plt.close(fig)

    # 仓位结构
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for k, lab in (("nn", "成品"), ("mom", "动量")):
        pz = res[k]["pos"]
        ax[0].plot(pz.index, pz.abs().sum(axis=1), color=col[k], label=f"{lab} 总杠杆")
        ax[0].plot(pz.index, pz.sum(axis=1), color=col[k], ls="--", label=f"{lab} 净敞口")
        ax[1].plot(pz.index, (pz > 1e-6).sum(axis=1), color=col[k], label=f"{lab} 多头个数")
        ax[1].plot(pz.index, (pz < -1e-6).sum(axis=1), color=col[k], ls="--", label=f"{lab} 空头个数")
        to = res[k]["turnover"]
        ax[2].bar(to.index + (pd.Timedelta("4h") if k == "mom" else pd.Timedelta(0)), to * 100, width=.35,
                  color=col[k], label=f"{lab} 换手")
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_ylabel("倍")
    ax[1].set_ylabel("个")
    ax[2].set_ylabel("换手 %")
    for a in ax:
        a.legend(fontsize=8, ncol=4, loc="upper left")
    ax[0].set_title("仓位结构：杠杆、净敞口、多空个数、每天换手")
    fig.tight_layout()
    files.append(out / "4_仓位结构.png")
    fig.savefig(files[-1], dpi=130)
    plt.close(fig)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--start", default=None)
    ap.add_argument("--data-dir", default=str(L.LIVE_DATA_DIR))
    ap.add_argument("--models", default=str(L.OUT / "models"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--allow-gaps", action="store_true")
    ap.add_argument("--fake-scores", action="store_true", help="测试用：随机打分代替神经网络")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = L.build_market(Path(a.data_dir), allow_gaps=a.allow_gaps)
    dec = list(Ensemble(m, budget={}).decision_bars(None, None, include_open=True))
    last = m.index[dec[-1]]
    start = pd.Timestamp(a.start) if a.start else last - pd.Timedelta(days=a.days)
    bars = [t for t in dec if m.index[t] >= start]
    print(f"回放 {m.index[bars[0]]} ~ {last}，{len(bars)} 个决策日；行情到 {m.index[-1]}", flush=True)

    if a.fake_scores:
        rng = np.random.default_rng(0)
        nn_scorer = lambda _m, t: {n: rng.normal(size=m.N) for n in L.MODELS}  # noqa: E731
        nn_scorer.pending_refit = None
        models = None
    else:
        refit = L.refit_for(m.index[bars[0]])
        need = {L.refit_for(m.index[t]) for t in bars}
        for r in need:
            d = Path(a.models) / f"{r:%Y%m%d}"
            have = len(list(d.glob("*.pt"))) if d.exists() else 0
            if have < len(L.MODELS) * L.CONFIG["seeds"]:
                raise SystemExit(f"重训时点 {r:%Y-%m-%d} 的模型只有 {have} 个（要 {len(L.MODELS) * L.CONFIG['seeds']} 个），"
                                 f"等 nn_ew_live.py 训练完再回放")
        nn_scorer = L.model_scorer(L.Paths(out / "nn"), a.workers)
        models = a.models
        del refit

    res = {}
    for k, sc, mdl in (("nn", nn_scorer, models), ("mom", momentum_scorer(m), None)):
        p = run(k, m, bars, out / k, sc, a.workers, mdl)
        pos = positions(p)
        con = contribution(pos, m)
        cs = con.groupby("symbol")[["price", "funding"]].sum() if len(con) else pd.DataFrame(columns=["price", "funding"])
        cs["total"] = cs["price"] + cs["funding"]
        res[k] = {"paths": p, "daily": daily(p, m), "pos": pos, "turnover": turnover(p), "contrib": con,
                  "contrib_sym": cs.sort_values("total")}

    # 重叠度：每天多头集合、空头集合的 Jaccard；权重相关
    a_, b_ = res["nn"]["pos"], res["mom"]["pos"]
    cols = sorted(set(a_.columns) | set(b_.columns))
    a_, b_ = a_.reindex(columns=cols, fill_value=0.0), b_.reindex(index=a_.index, columns=cols, fill_value=0.0)
    jac = lambda x, y: len(x & y) / max(1, len(x | y))  # noqa: E731
    ov = pd.DataFrame({
        "多头重叠": [jac(set(a_.columns[a_.loc[t] > 1e-6]), set(b_.columns[b_.loc[t] > 1e-6])) for t in a_.index],
        "空头重叠": [jac(set(a_.columns[a_.loc[t] < -1e-6]), set(b_.columns[b_.loc[t] < -1e-6])) for t in a_.index],
        "权重相关": [float(np.corrcoef(a_.loc[t], b_.loc[t])[0, 1]) if a_.loc[t].std() > 0 and b_.loc[t].std() > 0
                   else np.nan for t in a_.index]}, index=a_.index)
    ra, rb = res["nn"]["daily"]["equity"].pct_change(), res["mom"]["daily"]["equity"].pct_change()
    ret_corr = float(pd.concat([ra, rb], axis=1).dropna().corr().iloc[0, 1]) if ra.notna().sum() > 2 else np.nan

    btc = None
    if "BTCUSDT" in m.symbols:
        j = list(m.symbols).index("BTCUSDT")
        btc = pd.Series(m.close[:, j], index=m.index).loc[res["nn"]["daily"].index[0]:]

    # 输出
    for k in res:
        res[k]["daily"].to_csv(out / f"{k}_净值.csv")
        (res[k]["pos"] * 1).to_csv(out / f"{k}_每日持仓权重.csv")
        res[k]["contrib_sym"].to_csv(out / f"{k}_按币贡献.csv")
        res[k]["turnover"].rename("turnover").to_csv(out / f"{k}_换手.csv")
    ov.to_csv(out / "持仓重叠度.csv")
    files = charts(out, res, m, btc)
    summ = {k: kpi(res[k]["daily"]["equity"], res[k]["turnover"]) for k in res}
    pos = res["nn"]["pos"]
    w = pos.abs()
    conc = {"平均多头个数": float((pos > 1e-6).sum(axis=1).mean()), "平均空头个数": float((pos < -1e-6).sum(axis=1).mean()),
            "平均总杠杆": float(w.sum(axis=1).mean()), "平均净敞口": float(pos.sum(axis=1).mean()),
            "最大单币权重": float(w.max().max()), "前 5 大仓位占总杠杆": float((w.apply(lambda r: r.nlargest(5).sum(), axis=1)
                                                                    / w.sum(axis=1).replace(0, np.nan)).mean()),
            "持有天数最多的多头": (pos > 1e-6).sum().sort_values(ascending=False).head(5).to_dict(),
            "持有天数最多的空头": (pos < -1e-6).sum().sort_values(ascending=False).head(5).to_dict(),
            "资金费合计": float(res["nn"]["contrib"]["funding"].sum()) if len(res["nn"]["contrib"]) else 0.0,
            "价格贡献合计": float(res["nn"]["contrib"]["price"].sum()) if len(res["nn"]["contrib"]) else 0.0}
    full = {"区间": [str(m.index[bars[0]]), str(m.index[-1])], "决策日": len(bars), "指标": summ, "成品持仓": conc,
            "重叠": {"多头平均重叠": float(ov["多头重叠"].mean()), "空头平均重叠": float(ov["空头重叠"].mean()),
                   "权重平均相关": float(ov["权重相关"].mean()), "日收益相关": ret_corr},
            "成品按币贡献": res["nn"]["contrib_sym"]["total"].to_dict(),
            "动量按币贡献": res["mom"]["contrib_sym"]["total"].to_dict(),
            "BTC 区间涨跌": float(btc.iloc[-1] / btc.iloc[0] - 1) if btc is not None and len(btc) else None,
            "图": [str(f) for f in files], "假打分": bool(a.fake_scores)}
    (out / "summary.json").write_text(json.dumps(full, ensure_ascii=False, indent=2, default=float))
    print(json.dumps(full, ensure_ascii=False, indent=2, default=float))
    return full


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

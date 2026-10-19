"""把 10% 最大回撤当硬线时的目标波动（2026-10-15 项目审查后的定杠杆规则）

    python xs_hardline.py            # 打印规则选出的目标波动和各档的触线概率

旧规则（PR #29~#31）取"历史回撤不超过 8%~9% 的最高目标波动"。历史回撤只是一次抽样，这样选出来的杠杆天然贴着上限：
按测试期实际夏普 0.9，实际波动 9% 时一年内回撤超过 10% 的概率约 19%，两年约 39%。
新规则不看历史回撤，直接控制未来触线的概率：
- 夏普按 0.9 规划（最终配置在测试期 2025-09~2026-08 的实际夏普 0.94；训练期、验证期的 1.4~1.7 是选出来的，偏乐观）；
- 实际波动按目标波动的 1.1 倍算（PR #31 验证期 9.8% / 9%，最终配置测试期 12.2% / 11%）；
- 日收益 t(4) 厚尾、独立同分布（没有波动聚集，是偏乐观的下限）；
- 取两年内回撤超过 10% 的概率不超过 10% 的最高目标波动（0.5% 步长）。
"""
import numpy as np

LINE = 0.10            # 最大回撤硬线
PLAN_SHARPE = 0.9      # 规划用的夏普
VOL_RATIO = 1.1        # 实际波动 / 目标波动
HORIZON_DAYS = 730     # 两年
MAX_PROB = 0.10        # 两年内触线概率上限


def breach_prob(vol, sharpe=PLAN_SHARPE, days=HORIZON_DAYS, line=LINE, paths=20000, df=4, seed=1) -> float:
    """实际年化波动 vol、夏普 sharpe 时，days 天内最大回撤超过 line 的概率（蒙特卡洛）"""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(df, (paths, days)) / np.sqrt(df / (df - 2))
    eq = np.cumprod(1 + sharpe * vol / 365 + vol / np.sqrt(365) * z, axis=1)
    mdd = (1 - eq / np.maximum.accumulate(eq, axis=1)).max(axis=1)
    return float((mdd > line).mean())


def hard_line_tv(step=0.005, lo=0.02, hi=0.15) -> float:
    """触线概率不超过 MAX_PROB 的最高目标波动"""
    best = lo
    for tv in np.round(np.arange(lo, hi + 1e-9, step), 3):
        if breach_prob(tv * VOL_RATIO) > MAX_PROB:
            break
        best = float(tv)
    return best


HARD_LINE_TV = 0.05    # hard_line_tv() 的结果（2026-10-15 运行），前向跟踪直接用这个常数，避免每次都模拟


if __name__ == "__main__":
    for tv in (0.04, 0.045, 0.05, 0.055, 0.06, 0.07, 0.09, 0.105, 0.11):
        print(f"目标波动 {tv:.1%}（实际约 {tv * VOL_RATIO:.1%}）：1 年触线 {breach_prob(tv * VOL_RATIO, days=365):.0%}，"
              f"2 年 {breach_prob(tv * VOL_RATIO):.0%}")
    print("规则选出的目标波动：", hard_line_tv())

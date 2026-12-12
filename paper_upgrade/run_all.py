"""End-to-end orchestrator for the 4 publication-grade upgrades + Markdown report generator."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from paper_upgrade import OUT_DIR
from paper_upgrade.external_validity import run_external_validity_suite
from paper_upgrade.multiple_testing import run_multiple_testing_suite
from paper_upgrade.structural_significance import run_rsi_structural_significance


def render_report(mt_res: dict, st_res: dict, ev_res: dict, out_path: Path) -> None:
    """Render consolidated Markdown summary report with paper-ready tables."""
    lines = [
        '# 论文级四大短板补齐实测报告（Paper Upgrade Verification Report）',
        '',
        f'- **生成时间**: `{datetime.now().astimezone().isoformat()}`',
        '- **原始数据保护**: 全部输出独立写入 `results/paper_upgrade/`，未修改仓库任何原始行情与冻结结果。',
        '- **理论推导文档**: `docs/paper_theory/THEORETICAL_FOUNDATIONS.md`',
        '',
        '---',
        '',
        '## 1. 短板 1：多重检验偏差校正（PSR / DSR / WRC / Hansen SPA / MCS）',
        '',
        '| 模型家族 | 观测天数 $T$ | 模型数 $M$ | 有效独立试验 $N_{\\text{eff}}$ | WRC $p$ (vs 0) | SPA $p_c$ (vs 0) | 基准模型 | WRC $p$ (vs 基准) | SPA $p_c$ (vs 基准) | MCS-90% 保留数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |',
    ]
    for fam, v in mt_res.items():
        w0 = v['wrc_vs_zero']['p_wrc']
        s0 = v['spa_vs_zero']['p_consistent']
        bcol = v['benchmark_col'] or '—'
        wb = f"{v['wrc_vs_benchmark']['p_wrc']:.4f}" if v['wrc_vs_benchmark'] else '—'
        sb = f"{v['spa_vs_benchmark']['p_consistent']:.4f}" if v['spa_vs_benchmark'] else '—'
        mcs_n = len(v['mcs_90_return_models'])
        lines.append(
            f"| `{fam}` | {v['n_obs']} | {v['n_models']} | {v['effective_trials']['n_eff_eig']} | "
            f"{w0:.4f} | {s0:.4f} | `{bcol}` | {wb} | {sb} | {mcs_n}/{v['n_models']} |"
        )

    lines.extend([
        '',
        '### 各家族 Top-3 模型 Deflated Sharpe Ratio（DSR）敏感性',
        '',
        '| 家族 | 模型 | 年化夏普 | 非正态 SE | PSR(vs 0) | DSR($N_{\\text{eff}}$) | DSR($K=50$) | DSR($K=100$) | DSR($K=200$) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for fam, v in mt_res.items():
        for r in v['top3_dsr']:
            lines.append(
                f"| `{fam}` | `{r['model']}` | {r['sr_ann']:.3f} | {r['sr_ann_se']:.3f} | "
                f"{r['psr_vs_0']:.4f} | {r['dsr_N_eff_eig']:.4f} | {r['dsr_K=50']:.4f} | "
                f"{r['dsr_K=100']:.4f} | {r['dsr_K=200']:.4f} |"
            )

    lines.extend([
        '',
        '---',
        '',
        '## 2. 短板 3：多维风险结构配对统计显著性（Ledoit-Wolf HAC + 配对块自助法）',
        '',
        '| 对照组 | $\\Delta$SR(1x) | $p_{\\text{LW}}$(1x) | $\\Delta$SR(2x) | $p_{\\text{LW}}$(2x) | MDD 降幅(%) | $p_{\\text{MDD}}$ | $\\Delta$Calmar | $p_{\\text{Calmar}}$ | 换手降幅(%) | $p_{\\text{TO}}$ | 净敞口(基/新) | $p_{\\text{Net}}$ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |',
    ])
    for r in st_res['payload']['summary_table']:
        lines.append(
            f"| `{r['comparison']}` | {r['dSR_1x']:+.3f} | {r['p_LW_1x_1s']:.4f} | "
            f"{r['dSR_2x']:+.3f} | {r['p_LW_2x_1s']:.4f} | {r['mdd_red_pct']:+.1f}% | {r['p_mdd_1s']:.4f} | "
            f"{r['dCalmar']:+.2f} | {r['p_calmar_1s']:.4f} | {r['to_red_pct']:+.1f}% | {r['p_to_1s']:.4f} | "
            f"{r['base_net']:+.3f} -> {r['cand_net']:+.3f} | {r['p_net_1s']:.4f} |"
        )

    etf = ev_res['track_a_us_etf_10y']
    lines.extend([
        '',
        '---',
        '',
        '## 3. 短板 2：跨市场外部有效性验证',
        '',
        f"### Track A：10 年期美国跨资产 ETF 面板（{etf['start']} ~ {etf['end']}，{etf['n_assets']} 只 ETF，{etf['n_days']} 交易日）",
        '',
        '| 模式 | SR(1x) | SR(2x) | MDD(1x) | Calmar | 日均换手 | 净敞口均值 | 总杠杆均值 | 冲突期总杠杆 | 冲突期放大倍数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for m_name, m in etf['two_sleeve']['metrics'].items():
        lines.append(
            f"| `{m_name}` | {m['sharpe_1x']:.3f} | {m['sharpe_2x']:.3f} | {m['mdd_1x']:.4f} | "
            f"{m['calmar_1x']:.2f} | {m['mean_daily_to']:.4f} | {m['mean_net']:+.4f} | "
            f"{m['mean_gross']:.3f} | {m['mean_gross_conflict_days']:.3f} | {m['mean_infl_conflict_days']:.3f} |"
        )

    lines.extend([
        '',
        '#### ETF 面板配对结构显著性检验（Ledoit-Wolf HAC + 配对块自助法）',
        '',
        '| 对照组 | $\\Delta$SR(1x) | $p_{\\text{LW}}$(1x, 1s) | $\\Delta$SR(2x) | $p_{\\text{LW}}$(2x, 1s) | MDD 降幅(%) | $p_{\\text{MDD}}$ | 换手降幅(%) | $p_{\\text{TO}}$ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for cname, cv in etf['two_sleeve']['comparisons'].items():
        lines.append(
            f"| `{cname}` | {cv['sharpe_1x_lw']['delta_sharpe_ann']:+.3f} | {cv['sharpe_1x_lw']['p_one_sided_lw']:.4f} | "
            f"{cv['sharpe_2x_lw']['delta_sharpe_ann']:+.3f} | {cv['sharpe_2x_lw']['p_one_sided_lw']:.4f} | "
            f"{cv['mdd_reduction']['rel_mdd_reduction_pct']:+.1f}% | {cv['mdd_reduction']['p_one_sided_improved']:.4f} | "
            f"{cv['turnover_reduction']['rel_reduction_pct']:+.1f}% | {cv['turnover_reduction']['p_one_sided_reduced']:.4f} |"
        )

    aa_etf = etf['anti_anchor']
    lines.extend([
        '',
        '#### ETF 面板上的反锚点伪技能（Anti-Anchor）复现',
        f"- OOS 交易日数: `{aa_etf['n_oos_days']}`，基线平均 IC: `{aa_etf['mean_base_ic']}`，基线 L/S 夏普: `{aa_etf['base_oos_ls_sharpe']}`",
        f"- **原始残差修正器** (`y_z - z_b`): 平均斜率 $\\hat{{\\gamma}}$ = `{aa_etf['raw_residual_corrector']['mean_gamma_hat']}`"
        f"（负斜率占比 `{aa_etf['raw_residual_corrector']['share_negative_gamma']:.1%}`），"
        f"伪残差相关 = `{aa_etf['raw_residual_corrector']['spurious_corr_rhat_vs_y_minus_zb']}`，"
        f"修正后 OOS 夏普 = `{aa_etf['raw_residual_corrector']['oos_ls_sharpe']}`",
        f"- **正交补投影修正器** ($P_{{z_b}}^\\perp$): 平均斜率 = `{aa_etf['orthogonalized_corrector']['mean_gamma_hat']}`，"
        f"真实残差相关 = `{aa_etf['orthogonalized_corrector']['true_corr_rhat_vs_y_perp']}`，"
        f"修正后 OOS 夏普 = `{aa_etf['orthogonalized_corrector']['oos_ls_sharpe']}`",
        '',
        '### Track B：Binance 加密流动性分层（Tier-1 16 币 vs Tier-2 44 币）与本地 TradFi 永续合约',
        '',
        '| 市场子集 | 模式 | SR(1x) | SR(2x) | MDD(1x) | 日均换手 | 净敞口均值 | 冲突期放大倍数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for sub_k, sub_v in ev_res['track_b_crypto_tiers_and_tradfi'].items():
        for m_name in ('canonical_unhedged', 'no_reinflate_unhedged', 'canonical_dollar_neutral', 'no_reinflate_dollar_neutral'):
            if m_name in sub_v['two_sleeve']['metrics']:
                m = sub_v['two_sleeve']['metrics'][m_name]
                lines.append(
                    f"| `{sub_k}` | `{m_name}` | {m['sharpe_1x']:.3f} | {m['sharpe_2x']:.3f} | "
                    f"{m['mdd_1x']:.4f} | {m['mean_daily_to']:.4f} | {m['mean_net']:+.4f} | {m['mean_infl_conflict_days']:.3f} |"
                )

    lines.extend([
        '',
        '---',
        '',
        '## 4. 短板 4：数学命题蒙特卡洛精确校验（理论值 vs 实测值）',
        '',
        '### Proposition 1：反信念杠杆放大倍数 $c(\\rho)$ 与估计误差方差放大倍增',
        '',
        '| 相关性 $\\rho$ | 理论 $c(\\rho)$ | 仿真 $c(\\rho)$ | 相对误差(%) | 无再膨胀实现波动 | 理论误差方差膨胀 | 仿真误差方差膨胀 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for r in ev_res['track_c_monte_carlo_theorems']['proposition_1_blowup']:
        lines.append(
            f"| {r['rho']:+.1f} | {r['theo_c_rho']:.4f} | {r['emp_c_rho']:.4f} | {r['rel_err_c_pct']:.3f}% | "
            f"{r['no_reinflate_vol']:.5f} | {r['theo_error_var_inflation']:.4f} | {r['emp_error_var_inflation']:.4f} |"
        )

    lines.extend([
        '',
        '### Proposition 2：零增量信号下的反锚点残差斜率 $\\gamma^*$ 与伪相关 $\\text{Corr}(\\hat{r}, y-z_b)$',
        '',
        '| 基线真实 IC $\\beta_0$ | 理论斜率 $\\gamma^*$ | 仿真 $\\hat{\\gamma}$ | 斜率误差(%) | 理论伪相关 | 仿真伪相关 | 伪相关误差(%) | 正交化后真实相关(均值±SD) |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for r in ev_res['track_c_monte_carlo_theorems']['proposition_2_anti_anchor']:
        lines.append(
            f"| {r['true_base_ic_beta0']:.2f} | {r['theo_gamma_star']:.4f} | {r['emp_gamma_hat']:.4f} | "
            f"{r['rel_err_gamma_pct']:.3f}% | {r['theo_spurious_corr']:.4f} | {r['emp_spurious_corr']:.4f} | "
            f"{r['rel_err_corr_pct']:.3f}% | {r['emp_ortho_corr_mean']:+.4f} ± {r['emp_ortho_corr_sd']:.4f} |"
        )

    out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('[1/3] Running RSI multi-dimensional structural significance (Ledoit-Wolf + paired bootstrap)...')
    st_res = run_rsi_structural_significance(out_dir=OUT_DIR)

    print('[2/3] Running multiple-testing correction suite (PSR/DSR/WRC/SPA/MCS) across all 4 families...')
    extra_fams = {
        'rsi_m_window_1x': (st_res['ret_1x_df'], 'baseline_iter8_multiscale'),
        'rsi_m_window_2x': (st_res['ret_2x_df'], 'baseline_iter8_multiscale'),
    }
    mt_res = run_multiple_testing_suite(extra_families=extra_fams, out_dir=OUT_DIR)

    print('[3/3] Running cross-market external validity (10y US ETF + crypto tiers + TradFi + Monte Carlo)...')
    ev_res = run_external_validity_suite(out_dir=OUT_DIR)

    report_path = OUT_DIR / 'PAPER_UPGRADE_REPORT.md'
    render_report(mt_res, st_res, ev_res, report_path)
    print(f'Done! Consolidated report saved to: {report_path}')


if __name__ == '__main__':
    main()

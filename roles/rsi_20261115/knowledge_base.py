"""Structured RSI knowledge base & closed-loop hypothesis generation."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from roles.rsi_20261115 import RSI_DIR
from roles.rsi_20261115.causal_data import atomic_json_write


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def default_prior_knowledge() -> dict:
    """Seed the RSI knowledge base strictly from verified historical repository facts."""
    return {
        'created_at': _now(),
        'updated_at': _now(),
        'baselines_and_history': [
            {
                'id': 'width16_frozen',
                'tier': 'historical_M_controlled',
                'model': 'TFT(d_model=16, 14ch, rank_cost, exec_mask=None, early_stop=loss)',
                'metrics': {'m_cost1_sharpe': 1.6734, 'm_cost1_ret': 0.2605, 'm_cost1_mdd': -0.0427,
                            'm_cost2_sharpe': 1.500, 'm_2025Sep_2026Aug_cost1': 1.304,
                            'forward_oos_cost1_sharpe': -2.696},
                'diagnosis': 'Solid baseline; single sequential architecture (TFT 14ch), untouched structural/cross-asset interaction.',
            },
            {
                'id': 'width32_v1',
                'tier': 'one_shot_forward',
                'model': 'ContextConditionedTFT/width32 + enhanced_v1',
                'metrics': {'forward_oos_cost1_sharpe': -3.6409, 'forward_oos_cost1_ret': -0.0310},
                'diagnosis': 'Failed forward parity vs width16 (-3.641 vs -2.696). Closed as branch C failed.',
            },
            {
                'id': 'ctx24_causal',
                'tier': 'historical_M_controlled',
                'model': 'ContextConditionedTFT(d=16, d_var=8) + F24_v2 + exec_mask + rank_cost_es + gamma=0.8',
                'metrics': {'m_cost1_sharpe': 1.358, 'm_cost1_ret': 0.2128, 'm_2025Sep_2026Aug_cost1': 0.607,
                            'forward_oos_cost1_sharpe': -2.104, 'pre2024_val_ic16': 0.0240},
                'diagnosis': ('Confounded 5-change bundle. Two concrete failure modes diagnosed: '
                              '(1) noisy rank_cost early stopping + exec_mask stopped at epoch 2-3 on 2024-01-01; '
                              '(2) tail truncation sensitivity on 2025Sep_2026Aug (z-score L/S 1.94 vs top3 1.33).'),
            },
            {
                'id': 'strategy_iter7_vhl15',
                'tier': 'historical_M_controlled',
                'model': 'width16_g080(a=0.42) + struct_v5(0.40) + vhl15 + chl25 + shrink=0.25 + band=0.007',
                'metrics': {'m_cost1_sharpe': 2.504, 'm_cost1_ret': 0.4231, 'm_cost1_mdd': -0.0265,
                            'm_cost2_sharpe': 2.298},
                'diagnosis': 'Best balanced risk-aware institutional execution system (all 3 subwindows >= 2.228).',
            },
            {
                'id': 'strategy_iter8_multiscale',
                'tier': 'historical_M_controlled',
                'model': 'width16_g080 dual-scale EMA(0.45/0.25) + struct_v5(0.40) + chl25 + shrink=0.25',
                'metrics': {'m_cost1_sharpe': 2.547, 'm_cost1_ret': 0.4410, 'm_cost2_sharpe': 2.352,
                            'm_2025Sep_2026Aug_cost1': 2.003},
                'diagnosis': 'Highest peak M Sharpe (2.547) but still relies on one weak single-architecture NN (width16 TFT) and dips in 2025Sep_2026Aug (2.003).',
            },
        ],
        'active_bottlenecks': [
            'B1: Confounded ctx24 failure (rank_cost early stop vs F24_v2 features vs gamma=0.8 tail noise).',
            'B2: Slow ~60min blind TFT loop blocks rapid architecture/alpha search.',
            'B3: Pure neural sleeve is still 100% single-architecture TFT (14ch), leaving cross-coin attention and tabular cross-sectional trees/MLPs untapped.',
            'B4: Static equal weighting fails to adapt to regime skill shifts across 2024 vs 2025Sep_2026Aug; no causal online self-calibration or recursive error correction exists.',
        ],
        'generations': [],
        'champion': {
            'id': 'width16_frozen',
            'm_neural_cost1_sharpe': 1.6734,
            'm_exec_cost1_sharpe': 2.547,
        },
    }


class KnowledgeBase:
    """Persistent JSON + Markdown knowledge base tracking bottlenecks, trials, and champions."""

    def __init__(self, root: Path = RSI_DIR):
        self.root = Path(root)
        self.kb_path = self.root / 'kb.json'
        self.jsonl_path = self.root / 'generations.jsonl'
        self.md_path = self.root / 'RSI_HISTORY.md'
        if self.kb_path.is_file():
            import json
            self.data = json.loads(self.kb_path.read_text(encoding='utf-8'))
        else:
            self.data = default_prior_knowledge()
            self.save()

    def save(self) -> None:
        self.data['updated_at'] = _now()
        atomic_json_write(self.kb_path, self.data)
        self.render_markdown()

    def record_generation(self, entry: dict) -> None:
        """Append one verified generation record and persist KB + Markdown."""
        self.data['generations'] = [g for g in self.data['generations'] if g.get('gen_id') != entry['gen_id']]
        self.data['generations'].append(entry)
        self.data['generations'].sort(key=lambda g: int(g.get('gen_num', 0)))
        if entry.get('decision') == 'PROMOTE_CHAMPION':
            self.data['champion'] = {
                'id': entry['gen_id'],
                'hypothesis': entry['hypothesis'],
                'm_neural_cost1_sharpe': entry.get('summary', {}).get('neural_1x_sharpe'),
                'm_exec_cost1_sharpe': entry.get('summary', {}).get('exec_1x_sharpe'),
                'updated_at': _now(),
            }
        # Rewrite clean JSONL log deterministically to avoid partial duplicate appends.
        lines = []
        import json
        for g in self.data['generations']:
            lines.append(json.dumps(g, ensure_ascii=False, allow_nan=False))
        self.jsonl_path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        self.save()

    def suggest_next_hypotheses(self) -> list[dict]:
        """Derive targeted next hypotheses from recorded generation outcomes."""
        done = {g['gen_id'] for g in self.data['generations']}
        queue = [
            {
                'gen_id': 'gen1_deconfound_and_mlp',
                'target_bottleneck': 'B1+B2+B3',
                'hypothesis': ('Evaluate (a) ctx24_causal with gamma=1.0 vs 0.8 (de-confounding horizon noise) '
                               'and (b) CrossSectionalGatedMLP on 48 causal features (<1 min/18 refits) for orthogonal cross-asset alpha.'),
            },
            {
                'gen_id': 'gen2_causal_dual_scale_itransformer',
                'target_bottleneck': 'B2+B3',
                'hypothesis': ('Train CausalDualScaleITransformer (multi-scale temporal pooling + 60-coin cross-asset attention '
                               '+ ListNet + causal turnover loss) on F24_v2 (<4 min/18 refits) and test standalone + width16 blend.'),
            },
            {
                'gen_id': 'gen3_online_meta_rsi_and_residual',
                'target_bottleneck': 'B4',
                'hypothesis': ('Apply causal online meta-ensembling (settled trailing skill weighting <= label_end) '
                               '+ RecursiveResidualCorrector over diverse architectures to surpass static weights & Iter 7/8.'),
            },
        ]
        return [q for q in queue if q['gen_id'] not in done]

    def render_markdown(self) -> None:
        lines = [
            '# Recursive Self-Improvement (RSI) History',
            '',
            f"- **Updated**: {self.data.get('updated_at')}",
            f"- **Current Champion**: `{self.data['champion']['id']}` "
            f"(Neural M 1x: `{self.data['champion'].get('m_neural_cost1_sharpe')}`, "
            f"Exec M 1x: `{self.data['champion'].get('m_exec_cost1_sharpe')}`)",
            '',
            '## Diagnosed System Bottlenecks',
            *[f'- {b}' for b in self.data.get('active_bottlenecks', [])],
            '',
            '## Generation Ledger',
            '',
            '| Gen | ID | Decision | Neural M 1x Sharpe (vs 1.673) | Neural M 2x | Subwindows (2024 / 25J-A / 25S-26A) | Exec M 1x (vhl15 / ms) | Bootstrap p (vs w16) |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |',
        ]
        for g in self.data.get('generations', []):
            s = g.get('summary', {})
            sub = s.get('neural_1x_subwindows', {})
            sub_str = f"{sub.get('2024', 'n/a')} / {sub.get('2025_JanAug', 'n/a')} / {sub.get('2025Sep_2026Aug', 'n/a')}"
            ex_str = f"{s.get('exec_vhl15_1x_sharpe', 'n/a')} / {s.get('exec_1x_sharpe', 'n/a')}"
            lines.append(
                f"| {g.get('gen_num')} | `{g.get('gen_id')}` | **{g.get('decision')}** | "
                f"{s.get('neural_1x_sharpe', 'n/a')} | {s.get('neural_2x_sharpe', 'n/a')} | "
                f"{sub_str} | {ex_str} | {s.get('bootstrap_p_vs_w16', 'n/a')} |"
            )
        lines.append('')
        for g in self.data.get('generations', []):
            lines.extend([
                f"### Gen {g.get('gen_num')}: `{g.get('gen_id')}` ({g.get('decision')})",
                f"- **Hypothesis**: {g.get('hypothesis')}",
                f"- **Finding / Attribution**: {g.get('finding', '')}",
                '',
            ])
        self.md_path.write_text('\n'.join(lines), encoding='utf-8')

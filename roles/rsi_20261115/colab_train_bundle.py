"""One-command Colab T4 GPU training orchestrator: Crypto Gen 18-19 + Global Futures/Equities/ETFs."""
from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import torch

from roles.rsi_20261115 import ROOT, RSI_DIR
from roles.rsi_20261115.causal_data import build_or_load_cache
from roles.rsi_20261115.evaluators import ExecutionHarness
from roles.rsi_20261115.knowledge_base import KnowledgeBase
from roles.rsi_20261115.multi_asset.cross_asset_engine import run_all_multi_asset
from roles.rsi_20261115.rsi_loop import run_gen18, run_gen19


def main() -> None:
    t_all = time.perf_counter()
    print(f'[Colab Runner] torch={torch.__version__} cuda={torch.cuda.is_available()} '
          f'gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}', flush=True)

    # 1. Crypto Perpetuals: Gen 18 + Gen 19 GPU Training
    print('\n==================== PART 1: CRYPTO PERPETUALS (GEN 18 & GEN 19) ====================', flush=True)
    cache = build_or_load_cache(forward=False)
    harness = ExecutionHarness(cache)
    kb = KnowledgeBase()

    print('\n--- Running Gen 18 (Dual No-Reinflate & 80/20 w16+Ridge+TimeMixer) ---', flush=True)
    g18 = run_gen18(cache, harness, kb)
    print(f'[Gen 18 DONE] decision={g18["decision"]} best={g18["best_variant"]}/{g18["best_du50_key"]}', flush=True)

    print('\n--- Running Gen 19 (GPU CausalCrossTimeMixer + Dual No-Reinflate) ---', flush=True)
    g19 = run_gen19(cache, harness, kb, force=False)
    print(f'[Gen 19 DONE] decision={g19["decision"]} best={g19["best_variant"]}/{g19["best_du50_key"]} '
          f'solo_1x={g19["solo_pn"]["continuous__cost1"]["sharpe"]} train_sec={g19["train_seconds"]}s', flush=True)

    # 2. Multi-Asset Traditional Finance: Global Futures + US Equities + Global ETFs
    print('\n==================== PART 2: MULTI-ASSET FUTURES / EQUITIES / ETFS ====================', flush=True)
    ma = run_all_multi_asset(preferred_device='auto', start_year=2019, max_epochs=28)

    # 3. Package all outputs into a single tar.gz for easy download back to local workspace
    out_tar = Path('/content/colab_rsi_outputs.tar.gz') if Path('/content').is_dir() else (ROOT / 'colab_rsi_outputs.tar.gz')
    collect_paths = [
        'roles/rsi_20261115/kb.json',
        'roles/rsi_20261115/generations.jsonl',
        'roles/rsi_20261115/RSI_HISTORY.md',
        'roles/rsi_20261115/registrations/gen18_dual_no_reinflate_ridge_synergy_rsi',
        'roles/rsi_20261115/registrations/gen19_gpu_cross_timemixer_rsi',
        'roles/rsi_20261115/runs/gen18_dual_no_reinflate_ridge_synergy_rsi.json',
        'roles/rsi_20261115/runs/gen19_gpu_cross_timemixer_rsi.json',
        'roles/rsi_20261115/runs/gen19_cross_timemixer',
        'roles/rsi_20261115/runs/scores/gen14_ridge_g10.npy',
        'roles/rsi_20261115/runs/scores/gen14_ridge_g08.npy',
        'roles/rsi_20261115/runs/scores/gen14_timemixer_g10.npy',
        'roles/rsi_20261115/runs/scores/gen14_timemixer_g08.npy',
        'roles/rsi_20261115/runs/scores/gen19_cross_timemixer_g10.npy',
        'roles/rsi_20261115/runs/scores/gen19_cross_timemixer_g08.npy',
        'roles/rsi_20261115/runs/multi_asset_xs_results.json',
        'roles/rsi_20261115/runs/multi_asset_xs_returns.csv',
        'roles/rsi_20261115/runs/multi_asset_xs_benchmark.png',
    ]
    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in collect_paths:
            p = ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel)

    print(f'\n[ALL DONE] Total elapsed: {time.perf_counter() - t_all:.1f}s -> Archive: {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB)', flush=True)
    # Compact final JSON summary for stdout inspection
    brief = {
        'gen18': {
            'decision': g18['decision'],
            'best_variant': g18['best_variant'],
            'best_du50_key': g18['best_du50_key'],
            'du50': g18['variants'][g18['best_variant']]['dual_universe'][g18['best_du50_key']],
            'du20_dn': g18['variants'][g18['best_variant']]['dual_universe']['du20m_dn_nr'],
            '16c_cont_cg': g18['variants'][g18['best_variant']]['16c_cont_cg'],
        },
        'gen19': {
            'decision': g19['decision'],
            'solo_pn_1x': g19['solo_pn']['continuous__cost1']['sharpe'],
            'solo_pn_2x': g19['solo_pn']['continuous__cost2']['sharpe'],
            'solo_to': g19['solo_pn']['continuous__cost1']['turnover_x'],
            'train_seconds': g19['train_seconds'],
            'best_variant': g19['best_variant'],
            'best_du50_key': g19['best_du50_key'],
            'du50': g19['variants'][g19['best_variant']]['dual_universe'][g19['best_du50_key']],
            'du20_dn': g19['variants'][g19['best_variant']]['dual_universe']['du20m_dn_nr'],
            '16c_cont_cg': g19['variants'][g19['best_variant']]['16c_cont_cg'],
        },
        'multi_asset_meta': ma['tradfi_meta_portfolio'],
    }
    print('=== FINAL_SUMMARY_JSON ===')
    print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

"""RL Crypto V8 Runner: TemporalConvDualStreamOddSym + Hybrid Trajectory-Sharpe + Causal Risk-Parity.

Trains 4 pre-registered V8 families (`SEEDS_V8 = (2727, 2828, 2929, 3030)`, 6 purged REFITS)
informed by V7 diagnostics, with persistent checkpoints under `checkpoints/rl_crypto_next/v8/`
and cross-generation blends (`V7V8_Meta_32S_*`) reading V7 checkpoints read-only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write, protocol_metadata
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    PURGE_BARS,
    CorrSqueezeCryptoEnv,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    RewardConfigV7,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.forensics import apply_causal_risk_parity_blend
from roles.rsi_20261115.rl_crypto_next.models_v8 import (
    CVaRSHACConfigV8,
    build_v8_actor,
    probe_v8_equivariance,
    train_cvar_shac_v8_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import EvenQuantileCritic
from roles.rsi_20261115.rl_crypto_next.train_v7 import (
    DEFAULT_V7_CKPT_DIR,
    V7_FAMILIES,
    _compute_dsr,
    _save_npz_atomic,
    apply_causal_post_refine,
)

DEFAULT_V8_CKPT_DIR = NEXT_CKPT_ROOT / 'v8'
DEFAULT_V8_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v8_results.json'
SEEDS_V8: tuple[int, ...] = (2727, 2828, 2929, 3030)


@dataclass(frozen=True)
class V8FamilySpec:
    name: str
    use_60_transfer: bool
    actor_type: str
    hist_len: int
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_floor_rel: float
    vol_power: float
    w_to: float
    horizon: int
    lambda_cvar: float
    lambda_traj_sharpe: float
    corr_lam: float = 0.45
    squeeze_v6_mult: float = 0.85
    funding_reward_mult: float = 1.0
    carry_dropout_p: float = 0.25
    w_sq_tail: float = 0.15
    w_eff_n: float = 0.015
    primary_tag: str | None = None

    def build_env_cfg(self) -> CryptoEnvConfig:
        return CryptoEnvConfig(
            rebalance_bars=self.rebalance_bars,
            ema_alpha=self.ema_alpha,
            deadband=self.deadband,
            vol_floor_rel=self.vol_floor_rel,
            vol_power=self.vol_power,
            squeeze_v6_mult=self.squeeze_v6_mult,
            corr_lam=self.corr_lam,
        )

    def build_reward_cfg(self) -> RewardConfigV7:
        return RewardConfigV7(
            w_to=self.w_to,
            funding_reward_mult=self.funding_reward_mult,
            w_sq_tail=self.w_sq_tail,
            w_eff_n=self.w_eff_n,
        )

    def build_shac_cfg(self, base: CVaRSHACConfigV8) -> CVaRSHACConfigV8:
        d = base.to_dict()
        eff_horizon = min(self.horizon, int(base.horizon)) if int(base.horizon) < 8 else self.horizon
        d.update(
            actor_type=self.actor_type,
            hist_len=self.hist_len,
            horizon=eff_horizon,
            lambda_cvar=self.lambda_cvar,
            lambda_traj_sharpe=self.lambda_traj_sharpe,
            carry_dropout_p=self.carry_dropout_p,
        )
        return CVaRSHACConfigV8(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'V8FamilySpec':
        return cls(**d)


V8_FAMILIES: tuple[V8FamilySpec, ...] = (
    V8FamilySpec(
        name='V8_Fam1_TempConvDual_TrajSR_24h',
        use_60_transfer=True,
        actor_type='temporal_dual_stream',
        hist_len=6,
        rebalance_bars=6,
        ema_alpha=0.28,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=1.0,
        w_to=2.2,
        horizon=12,
        lambda_cvar=0.25,
        lambda_traj_sharpe=0.35,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.0,
        carry_dropout_p=0.25,
        primary_tag='PRIMARY_1',
    ),
    V8FamilySpec(
        name='V8_Fam2_TempConvDual_TrajSR_12h',
        use_60_transfer=True,
        actor_type='temporal_dual_stream',
        hist_len=6,
        rebalance_bars=3,
        ema_alpha=0.28,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=1.0,
        w_to=2.6,
        horizon=14,
        lambda_cvar=0.25,
        lambda_traj_sharpe=0.35,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.15,
        carry_dropout_p=0.20,
        primary_tag='PRIMARY_2',
    ),
    V8FamilySpec(
        name='V8_Fam3_TempConv_StrongCorr60_LowTO',
        use_60_transfer=True,
        actor_type='temporal_dual_stream',
        hist_len=6,
        rebalance_bars=6,
        ema_alpha=0.24,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=0.75,
        w_to=2.8,
        horizon=12,
        lambda_cvar=0.30,
        lambda_traj_sharpe=0.40,
        corr_lam=0.60,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.0,
        carry_dropout_p=0.25,
    ),
    V8FamilySpec(
        name='V8_Fam4_TempConv_CrowdLed_12h',
        use_60_transfer=True,
        actor_type='temporal_dual_stream',
        hist_len=6,
        rebalance_bars=3,
        ema_alpha=0.28,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=0.75,
        w_to=2.4,
        horizon=14,
        lambda_cvar=0.30,
        lambda_traj_sharpe=0.35,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.50,
        carry_dropout_p=0.45,
    ),
)


_V8_B60: CryptoMarketBundle | None = None
_V8_B16: CryptoMarketBundle | None = None
_V8_ENV_60_CACHE: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}
_V8_ENV_16_CACHE: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}


def _v8_worker_init(b60_path_str: str, b16_path_str: str, threads_per_worker: int = 2) -> None:
    global _V8_B60, _V8_B16, _V8_ENV_60_CACHE, _V8_ENV_16_CACHE
    torch.set_num_threads(max(1, int(threads_per_worker)))
    proto = protocol_metadata()
    _V8_B60 = load_crypto_bundle(symbols=list(proto['training_symbols']), end_exclusive='2026-09-01', cache_path=Path(b60_path_str))
    _V8_B16 = load_crypto_bundle(symbols=list(proto['trading_symbols']), end_exclusive='2026-09-01', cache_path=Path(b16_path_str))
    if _V8_B60.X_odd.shape[1] != 60 or _V8_B16.X_odd.shape[1] != 16:
        raise AssertionError('Worker shape mismatch in V8')
    _V8_ENV_60_CACHE = {}
    _V8_ENV_16_CACHE = {}


def _get_v8_env(is_60: bool, env_cfg: CryptoEnvConfig, reward_cfg: RewardConfigV7) -> CorrSqueezeCryptoEnv:
    cache = _V8_ENV_60_CACHE if is_60 else _V8_ENV_16_CACHE
    bundle = _V8_B60 if is_60 else _V8_B16
    assert bundle is not None
    key = (round(float(env_cfg.corr_lam), 4), int(env_cfg.corr_window))
    if key not in cache:
        cache[key] = CorrSqueezeCryptoEnv(bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu')
    env = cache[key]
    env.env_cfg = env_cfg
    env.reward_cfg = reward_cfg
    return env


def _v8_worker_task(task: tuple):
    si, fi, sd, spec_d, split_d, base_d = task
    spec = V8FamilySpec.from_dict(spec_d)
    split = CryptoFoldSplit(**split_d)
    cfg = spec.build_shac_cfg(CVaRSHACConfigV8(**base_d))
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    train_b = _V8_B60 if spec.use_60_transfer else _V8_B16
    eval_b = _V8_B16
    assert train_b is not None and eval_b is not None
    t_env = _get_v8_env(spec.use_60_transfer, env_cfg, reward_cfg)
    e_env = _get_v8_env(False, env_cfg, reward_cfg)

    t0 = time.perf_counter()
    fold_seed = int(sd * 100 + fi)
    actor, critic, flog = train_cvar_shac_v8_fold_seed(
        train_b, eval_b, split, env_cfg, reward_cfg, cfg, seed=fold_seed, device='cpu',
        train_env_cached=t_env, eval_env_cached=e_env,
    )
    flog['train_sec'] = round(time.perf_counter() - t0, 2)
    flog['outer_seed'] = int(sd)
    eq_probe = (
        probe_v8_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16), lambda_cvar=cfg.lambda_cvar)
        if (si == 0 and fi == 0)
        else None
    )
    return si, fi, flog, eq_probe


def _v8_signature(spec: V8FamilySpec, base_cfg: CVaRSHACConfigV8, splits: list[CryptoFoldSplit], seeds: tuple[int, ...], b60_sha: str, b16_sha: str) -> dict:
    return {
        'version': 'rl_crypto_v8',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def run_v8_family(
    spec: V8FamilySpec,
    *,
    bundle_60: CryptoMarketBundle,
    bundle_16: CryptoMarketBundle,
    b60_cache_path: Path,
    b16_cache_path: Path,
    splits: list[CryptoFoldSplit],
    base_cfg: CVaRSHACConfigV8,
    seeds: tuple[int, ...] = SEEDS_V8,
    ckpt_dir: Path | None = None,
    workers: int = 4,
    threads_per_worker: int = 2,
) -> tuple[dict, np.ndarray]:
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    sig = _v8_signature(spec, base_cfg, splits, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
    ckpt_path = (Path(ckpt_dir) / f'{spec.name}_oos.npz') if ckpt_dir is not None else None
    loaded = None
    if ckpt_path is not None and ckpt_path.is_file():
        with np.load(ckpt_path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            sw = np.asarray(z['seed_weights'], dtype=np.float32)
            if meta.get('signature') == sig and meta.get('data_sha256') == bundle_16.data_sha256 and sw.shape == (len(seeds), T, N):
                loaded = (sw, meta)

    if loaded is not None:
        seed_weights, meta = loaded
        fold_logs, eq_probe, elapsed = meta['fold_logs'], meta['equivariance_probe'], float(meta['elapsed_sec'])
        print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path}', flush=True)
    else:
        t0 = time.perf_counter()
        seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
        fold_logs = []
        eq_probe = None
        shac_cfg = spec.build_shac_cfg(base_cfg)
        p_probe = probe_v8_equivariance(build_v8_actor(shac_cfg), EvenQuantileCritic(), n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar)
        print(
            f'  [{spec.name}] train_N={60 if spec.use_60_transfer else 16}->16 | actor={spec.actor_type} '
            f'| corr_lam={spec.corr_lam} | trajSR={spec.lambda_traj_sharpe} | eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, '
            f'Q5={p_probe["q5_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e}) | seeds={list(seeds)}',
            flush=True,
        )
        tasks = [(si, fi, int(sd), spec.to_dict(), sp.to_dict(), base_cfg.to_dict()) for si, sd in enumerate(seeds) for fi, sp in enumerate(splits)]
        if workers > 1 and len(tasks) > 1:
            ctx = mp.get_context('spawn')
            done = 0
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(int(workers), len(tasks)), mp_context=ctx,
                initializer=_v8_worker_init, initargs=(str(b60_cache_path), str(b16_cache_path), int(threads_per_worker)),
            ) as pool:
                for si, fi, flog, probe in pool.map(_v8_worker_task, tasks):
                    sp = splits[fi]
                    seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                    fold_logs.append(flog)
                    if probe is not None:
                        eq_probe = probe
                    done += 1
                    if done % 6 == 0 or done == len(tasks):
                        print(f'    [{spec.name}] trained {done}/{len(tasks)} fold-seeds (t={time.perf_counter() - t0:.1f}s)', flush=True)
        else:
            _v8_worker_init(str(b60_cache_path), str(b16_cache_path), int(threads_per_worker))
            for item in tasks:
                si, fi, flog, probe = _v8_worker_task(item)
                sp = splits[fi]
                seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                fold_logs.append(flog)
                if probe is not None:
                    eq_probe = probe
        elapsed = round(time.perf_counter() - t0, 2)
        if ckpt_path is not None:
            meta = {'signature': sig, 'data_sha256': bundle_16.data_sha256, 'fold_logs': fold_logs, 'equivariance_probe': eq_probe, 'elapsed_sec': elapsed}
            _save_npz_atomic(ckpt_path, seed_weights=seed_weights, meta=np.array(json.dumps(meta)))

    ens_weights = np.mean(seed_weights, axis=0).astype(np.float32)
    per_seed = []
    for si, sd in enumerate(seeds):
        sm = eval_crypto_weight_matrix(bundle_16, seed_weights[si])
        per_seed.append({
            'seed': int(sd),
            'sharpe_4h_1x': sm['cost1']['sharpe_4h'],
            'sharpe_4h_2x': sm['cost2']['sharpe_4h'],
            'ex_btc_alpha_sr_1x': sm['cost1']['ex_btc_alpha_sharpe_1d'],
            'ex_trx_1x_sr': sm['stress_and_breadth']['ex_trx_1x_sr'],
            'xrp_net_pnl_pct': sm['stress_and_breadth']['xrp_net_pnl_pct'],
            'mdd_pct_1x': sm['cost1']['mdd_pct'],
            'calmar_1x': sm['cost1']['calmar'],
            'ann_turnover_x': sm['cost1']['ann_turnover_x'],
        })
    ens_metrics = eval_crypto_weight_matrix(bundle_16, ens_weights)
    ss_srs = [x['sharpe_4h_1x'] for x in per_seed]
    gates_all = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
    gate_mean = [round(float(x), 4) for x in np.mean(gates_all, axis=0)] if gates_all else None

    return {
        'spec': spec.to_dict(),
        'primary_tag': spec.primary_tag,
        'elapsed_sec': elapsed,
        'equivariance_probe': eq_probe,
        'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
        'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
        'metrics': ens_metrics,
        'per_seed_summary': per_seed,
        'gate_mean_price_carry_crowd': gate_mean,
    }, seed_weights


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V8 Runner')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads-per-worker', type=int, default=2)
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V8_OUT_JSON)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    b60_cache = args.bundle_dir / 'u60_binance_4h_bundle.npz'
    b16_cache = args.bundle_dir / 'u16_binance_4h_bundle.npz'
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV8(num_envs=4, horizon=4, total_iters=2, critic_epochs=1, critic_batch_size=8)
        fams, seeds, splits_use = V8_FAMILIES[:2], SEEDS_V8[:2], splits[:2]
    else:
        base_cfg = CVaRSHACConfigV8()
        fams, seeds, splits_use = V8_FAMILIES, SEEDS_V8, splits

    families_out: dict[str, dict] = {}
    v8_fam_map: dict[str, np.ndarray] = {}
    for spec in fams:
        res, sw = run_v8_family(
            spec, bundle_60=bundle_60, bundle_16=bundle_16, b60_cache_path=b60_cache, b16_cache_path=b16_cache,
            splits=splits_use, base_cfg=base_cfg, seeds=seeds, ckpt_dir=args.ckpt_dir,
            workers=args.workers, threads_per_worker=args.threads_per_worker,
        )
        families_out[spec.name] = res
        v8_fam_map[spec.name] = np.mean(sw, axis=0).astype(np.float32)

    w_v8_raw = np.mean(np.stack(list(v8_fam_map.values()), axis=0), axis=0).astype(np.float32)
    ens_specs: list[tuple[str, np.ndarray]] = [
        ('V8_WtEns_16S_Raw', w_v8_raw),
        ('V8_WtEns_16S_GentleEMA', apply_causal_post_refine(bundle_16, w_v8_raw, ema_alpha=0.60, rebalance_bars=3)),
        ('V8_WtEns_16S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, v8_fam_map, vol_window=84, ema_alpha=0.70, rebalance_bars=3)),
    ]

    # Cross-generation V7+V8 32-seed meta-ensembles (loading frozen V7 .npz read-only)
    v7_fam_map: dict[str, np.ndarray] = {}
    for v7_spec in V7_FAMILIES:
        p7 = Path(args.v7_ckpt_dir) / f'{v7_spec.name}_oos.npz'
        if p7.is_file():
            with np.load(p7, allow_pickle=False) as z:
                meta7 = json.loads(str(z['meta']))
                if meta7.get('data_sha256') == bundle_16.data_sha256:
                    v7_fam_map[v7_spec.name] = np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
    if v7_fam_map:
        combined_map = {**v7_fam_map, **v8_fam_map}
        w_32_raw = np.mean(np.stack(list(combined_map.values()), axis=0), axis=0).astype(np.float32)
        ens_specs.extend([
            ('V7V8_Meta_32S_Raw', w_32_raw),
            ('V7V8_Meta_32S_GentleEMA', apply_causal_post_refine(bundle_16, w_32_raw, ema_alpha=0.60, rebalance_bars=3)),
            ('V7V8_Meta_32S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, combined_map, vol_window=84, ema_alpha=0.70, rebalance_bars=3)),
            ('V7V8_Meta_32S_VolTarget10', apply_causal_post_refine(bundle_16, w_32_raw, ema_alpha=0.60, target_vol_ann=0.10, rebalance_bars=3)),
        ])

    ensembles_out: dict[str, dict] = {}
    for ename, w_mat in ens_specs:
        _save_npz_atomic(args.ckpt_dir / f'{ename}_oos.npz', weights_4h=w_mat, data_sha256=np.array(bundle_16.data_sha256))
        ensembles_out[ename] = {'metrics': eval_crypto_weight_matrix(bundle_16, w_mat)}

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [np.sum(v8_fam_map[fn][prev_ix] * bundle_16.ret1[oix] - v8_fam_map[fn][prev_ix] * bundle_16.funding[oix], axis=1) for fn in fam_names]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    dsr_summary = {k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h']) for k in ensembles_out}

    report = {
        'version': 'rl_crypto_v8',
        'elapsed_sec': round(time.perf_counter() - t_all, 2),
        'data_sha256': bundle_16.data_sha256,
        'train_60_data_sha256': bundle_60.data_sha256,
        'symbols_16': bundle_16.symbols,
        'symbols_60_count': len(bundle_60.symbols),
        'purge_bars': PURGE_BARS,
        'seeds': list(seeds),
        'workers': int(args.workers),
        'base_cvar_shac_cfg': base_cfg.to_dict(),
        'splits': [s.to_dict() for s in splits_use],
        'inter_family_return_corr': {
            'families': fam_names,
            'matrix': [[round(float(x), 4) for x in row] for row in corr_mat.tolist()],
            'mean_offdiag_corr': round(float(np.mean(offdiag)), 4),
        },
        'dsr_sensitivity_v8': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V8 Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        sp = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
        print(
            f'{k:42s} 1x={c1["sharpe_4h"]:+.2f} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} '
            f'MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} TO={c1["ann_turnover_x"]:.1f}x '
            f'exTRX={sb["ex_trx_1x_sr"]:+.2f}/{sb["ex_trx_2x_sr"]:+.2f} '
            f'XRP={sb["xrp_net_pnl_pct"]:+.1f}% Bear={m["bear_sr_1x"]:+.2f} JulAug={sp:+.2f}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()

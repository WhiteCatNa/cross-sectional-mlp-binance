"""RL Crypto V7 Runner: In-Loop CorrSqueeze, Regime-Gated DualStream Actor, SqueezeTail + Breadth Reward.

Trains 4 controlled 60->16 causal transfer families (`SEEDS_V7 = (2323, 2424, 2525, 2626)`, 6 purged REFITS),
with persistent checkpoints under `checkpoints/rl_crypto_next/v7/` and SHA-256 ledger under
`roles/rsi_20261115/runs/rl_crypto_v7_results.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write, protocol_metadata
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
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
from roles.rsi_20261115.rl_crypto_next.models_v7 import (
    CVaRSHACConfigV7,
    probe_v7_equivariance,
    train_cvar_shac_v7_fold_seed,
)

DEFAULT_V7_CKPT_DIR = NEXT_CKPT_ROOT / 'v7'
DEFAULT_V7_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v7_results.json'
SEEDS_V7: tuple[int, ...] = (2323, 2424, 2525, 2626)


@dataclass(frozen=True)
class V7FamilySpec:
    name: str
    use_60_transfer: bool
    actor_type: str
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_floor_rel: float
    vol_power: float
    w_to: float
    horizon: int
    lambda_cvar: float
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

    def build_shac_cfg(self, base: CVaRSHACConfigV7) -> CVaRSHACConfigV7:
        d = base.to_dict()
        eff_horizon = min(self.horizon, int(base.horizon)) if int(base.horizon) < 8 else self.horizon
        d.update(
            actor_type=self.actor_type,
            horizon=eff_horizon,
            lambda_cvar=self.lambda_cvar,
            carry_dropout_p=self.carry_dropout_p,
        )
        return CVaRSHACConfigV7(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'V7FamilySpec':
        return cls(**d)


V7_FAMILIES: tuple[V7FamilySpec, ...] = (
    V7FamilySpec(
        name='V7_Fam1_CorrSG_DualStream_24h',
        use_60_transfer=True,
        actor_type='dual_stream',
        rebalance_bars=6,
        ema_alpha=0.28,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=1.0,
        w_to=2.0,
        horizon=12,
        lambda_cvar=0.25,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.0,
        carry_dropout_p=0.25,
        primary_tag='PRIMARY_1',
    ),
    V7FamilySpec(
        name='V7_Fam2_CorrSG_DualStream_12h_Carry',
        use_60_transfer=True,
        actor_type='dual_stream',
        rebalance_bars=3,
        ema_alpha=0.32,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=1.0,
        w_to=2.0,
        horizon=14,
        lambda_cvar=0.25,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.20,
        carry_dropout_p=0.20,
        primary_tag='PRIMARY_2',
    ),
    V7FamilySpec(
        name='V7_Fam3_CorrSG_MultiRes_DampedVol_24h',
        use_60_transfer=True,
        actor_type='multires',
        rebalance_bars=6,
        ema_alpha=0.25,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=0.5,
        w_to=2.0,
        horizon=12,
        lambda_cvar=0.35,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.0,
        carry_dropout_p=0.0,
    ),
    V7FamilySpec(
        name='V7_Fam4_CrowdLed_SoftCarry_24h',
        use_60_transfer=True,
        actor_type='dual_stream',
        rebalance_bars=6,
        ema_alpha=0.28,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=0.75,
        w_to=2.0,
        horizon=12,
        lambda_cvar=0.30,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.50,
        carry_dropout_p=0.45,
    ),
)


# ---------------------------------------------------------------------------
# Strictly Causal Post-Ensemble Refinement (Preserving SqueezeGuard & C0 Caps)
# ---------------------------------------------------------------------------

def apply_causal_post_refine(
    bundle: CryptoMarketBundle,
    weights_raw: np.ndarray,
    *,
    ema_alpha: float = 0.60,
    deadband: float = 0.0,
    target_vol_ann: float | None = None,
    rebalance_bars: int = 3,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal post-ensemble smoothing + optional target-vol scaling + hard C0 projection."""
    T, N = weights_raw.shape
    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    ann_scale = math.sqrt(float(BARS_PER_YEAR))

    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue
        if (t % max(int(rebalance_bars), 1)) != 0:
            w_prev = w_prev * alive_t
            out[t] = w_prev.astype(np.float32)
            continue

        w_t = np.where(alive_t, np.asarray(weights_raw[t], dtype=np.float64), 0.0)
        if target_vol_ann is not None and float(np.sum(np.abs(w_t))) > 1e-8:
            cov_t = np.asarray(bundle.cov_shrunk[t], dtype=np.float64)
            p_vol = math.sqrt(max(float(w_t @ cov_t @ w_t), 1e-12)) * ann_scale
            if p_vol > 1e-6:
                w_t = w_t * (float(target_vol_ann) / p_vol)

        if float(deadband) > 0.0:
            w_t = np.where(np.abs(w_t - w_prev) < float(deadband), w_prev, w_t)

        w_s = float(ema_alpha) * w_t + (1.0 - float(ema_alpha)) * w_prev
        w_s = np.where(alive_t, w_s, 0.0)
        n_a = max(float(np.sum(alive_t)), 1.0)
        for _ in range(2):
            w_s = np.clip(w_s, -max_coin, max_coin)
            w_s = np.where(alive_t, w_s, 0.0)
            net = float(np.sum(w_s))
            if abs(net) > max_net:
                w_s = w_s - (net - np.clip(net, -max_net, max_net)) / n_a
                w_s = np.where(alive_t, w_s, 0.0)
        w_s = np.clip(w_s, -max_coin, max_coin)
        gross = float(np.sum(np.abs(w_s)))
        if gross > max_gross:
            w_s = w_s * (max_gross / max(gross, 1e-8))
        w_prev = np.where(alive_t, w_s, 0.0)
        out[t] = w_prev.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Worker Pool & Checkpointing
# ---------------------------------------------------------------------------

_V7_B60: CryptoMarketBundle | None = None
_V7_B16: CryptoMarketBundle | None = None
_V7_ENV_60_BY_CFG: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}
_V7_ENV_16_BY_CFG: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}


def _v7_worker_init(b60_path_str: str, b16_path_str: str, threads_per_worker: int = 2) -> None:
    global _V7_B60, _V7_B16, _V7_ENV_60_BY_CFG, _V7_ENV_16_BY_CFG
    torch.set_num_threads(max(1, int(threads_per_worker)))
    proto = protocol_metadata()
    train_syms = list(proto['training_symbols'])
    exec_syms = list(proto['trading_symbols'])
    _V7_B60 = load_crypto_bundle(symbols=train_syms, end_exclusive='2026-09-01', cache_path=Path(b60_path_str))
    _V7_B16 = load_crypto_bundle(symbols=exec_syms, end_exclusive='2026-09-01', cache_path=Path(b16_path_str))
    if _V7_B60.X_odd.shape[1] != 60 or _V7_B16.X_odd.shape[1] != 16:
        raise AssertionError(f'Worker shape error: b60={_V7_B60.X_odd.shape}, b16={_V7_B16.X_odd.shape}')
    _V7_ENV_60_BY_CFG = {}
    _V7_ENV_16_BY_CFG = {}


def _get_worker_env(is_60: bool, env_cfg: CryptoEnvConfig, reward_cfg: RewardConfigV7) -> CorrSqueezeCryptoEnv:
    cache = _V7_ENV_60_BY_CFG if is_60 else _V7_ENV_16_BY_CFG
    bundle = _V7_B60 if is_60 else _V7_B16
    assert bundle is not None
    key = (round(float(env_cfg.corr_lam), 4), int(env_cfg.corr_window))
    if key not in cache:
        cache[key] = CorrSqueezeCryptoEnv(bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu')
    env = cache[key]
    env.env_cfg = env_cfg
    env.reward_cfg = reward_cfg
    return env


def _v7_worker_task(task: tuple):
    si, fi, sd, spec_d, split_d, base_d = task
    spec = V7FamilySpec.from_dict(spec_d)
    split = CryptoFoldSplit(**split_d)
    cfg = spec.build_shac_cfg(CVaRSHACConfigV7(**base_d))
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    train_b = _V7_B60 if spec.use_60_transfer else _V7_B16
    eval_b = _V7_B16
    assert train_b is not None and eval_b is not None

    t_env = _get_worker_env(spec.use_60_transfer, env_cfg, reward_cfg)
    e_env = _get_worker_env(False, env_cfg, reward_cfg)

    t0 = time.perf_counter()
    fold_seed = int(sd * 100 + fi)
    actor, critic, flog = train_cvar_shac_v7_fold_seed(
        train_b,
        eval_b,
        split,
        env_cfg,
        reward_cfg,
        cfg,
        seed=fold_seed,
        device='cpu',
        train_env_cached=t_env,
        eval_env_cached=e_env,
    )
    flog['train_sec'] = round(time.perf_counter() - t0, 2)
    flog['outer_seed'] = int(sd)
    eq_probe = (
        probe_v7_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16), lambda_cvar=cfg.lambda_cvar)
        if (si == 0 and fi == 0)
        else None
    )
    return si, fi, flog, eq_probe


def _v7_signature(
    spec: V7FamilySpec,
    base_cfg: CVaRSHACConfigV7,
    splits: list[CryptoFoldSplit],
    seeds: tuple[int, ...],
    b60_sha: str,
    b16_sha: str,
) -> dict:
    return {
        'version': 'rl_crypto_v7',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        np.savez_compressed(f, **arrays)
        tmp = f.name
    os.replace(tmp, path)


def _load_v7_ckpt(path: Path, expected_sig: dict, expected_data_sha: str, expected_shape: tuple[int, int, int]):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        sw = np.asarray(z['seed_weights'], dtype=np.float32)
    if meta.get('signature') != expected_sig or meta.get('data_sha256') != expected_data_sha or sw.shape != expected_shape:
        return None
    return sw, meta


def _compute_dsr(sr_1x_list: list[float], n_obs: int, target_sr: float, n_eff_grid=(20, 50, 100)) -> dict:
    normal = NormalDist()
    gamma_em = 0.5772156649015329
    ann = math.sqrt(float(BARS_PER_YEAR))
    bar_srs = [x / ann for x in sr_1x_list]
    disp = float(np.std(bar_srs, ddof=1)) if len(bar_srs) >= 2 else 0.0
    sr_bar = float(target_sr) / ann
    se = math.sqrt(max(1.0 + 0.5 * (sr_bar ** 2), 1e-12) / max(n_obs - 1, 1))
    out = {}
    for n_eff in n_eff_grid:
        bench = disp * (
            (1.0 - gamma_em) * normal.inv_cdf(1.0 - 1.0 / n_eff)
            + gamma_em * normal.inv_cdf(1.0 - 1.0 / (math.e * n_eff))
        ) if (disp > 0 and n_eff > 1) else 0.0
        out[str(n_eff)] = round(float(normal.cdf((sr_bar - bench) / max(se, 1e-12))), 4)
    return out


# ---------------------------------------------------------------------------
# Family Execution & Study Orchestrator
# ---------------------------------------------------------------------------

def run_v7_family(
    spec: V7FamilySpec,
    *,
    bundle_60: CryptoMarketBundle,
    bundle_16: CryptoMarketBundle,
    b60_cache_path: Path,
    b16_cache_path: Path,
    splits: list[CryptoFoldSplit],
    base_cfg: CVaRSHACConfigV7,
    seeds: tuple[int, ...] = SEEDS_V7,
    ckpt_dir: Path | None = None,
    workers: int = 4,
    threads_per_worker: int = 2,
) -> tuple[dict, np.ndarray]:
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    sig = _v7_signature(spec, base_cfg, splits, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
    ckpt_path = (Path(ckpt_dir) / f'{spec.name}_oos.npz') if ckpt_dir is not None else None

    loaded = _load_v7_ckpt(ckpt_path, sig, bundle_16.data_sha256, (len(seeds), T, N)) if ckpt_path else None
    if loaded is not None:
        seed_weights, meta = loaded
        fold_logs = meta['fold_logs']
        eq_probe = meta['equivariance_probe']
        elapsed = float(meta['elapsed_sec'])
        print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path}', flush=True)
    else:
        t0 = time.perf_counter()
        seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
        fold_logs: list[dict] = []
        eq_probe = None

        shac_cfg = spec.build_shac_cfg(base_cfg)
        env_cfg = spec.build_env_cfg()
        reward_cfg = spec.build_reward_cfg()
        tmp_actor_p = probe_v7_equivariance(
            __import__('roles.rsi_20261115.rl_crypto_next.models_v7', fromlist=['build_v7_actor']).build_v7_actor(shac_cfg),
            __import__('roles.rsi_20261115.rl_crypto_next.models_v7', fromlist=['EvenQuantileCritic']).EvenQuantileCritic(),
            n_coins_list=(60, 16),
            lambda_cvar=shac_cfg.lambda_cvar,
        )
        print(
            f'  [{spec.name}] train_N={60 if spec.use_60_transfer else 16}->16 | actor={spec.actor_type} '
            f'| corr_lam={spec.corr_lam} | drop={spec.carry_dropout_p} | H={shac_cfg.horizon} '
            f'| sq={spec.squeeze_v6_mult} | eq_err=(mu={tmp_actor_p["mu_sign_odd_max_err"]:.2e}, '
            f'Q5={tmp_actor_p["q5_sign_even_max_err"]:.2e}, perm={tmp_actor_p["perm_max_err"]:.2e}) '
            f'| seeds={list(seeds)} | workers={workers}',
            flush=True,
        )

        tasks = [
            (si, fi, int(sd), spec.to_dict(), split.to_dict(), base_cfg.to_dict())
            for si, sd in enumerate(seeds)
            for fi, split in enumerate(splits)
        ]

        if workers > 1 and len(tasks) > 1:
            ctx = mp.get_context('spawn')
            done_cnt = 0
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(int(workers), len(tasks)),
                mp_context=ctx,
                initializer=_v7_worker_init,
                initargs=(str(b60_cache_path), str(b16_cache_path), int(threads_per_worker)),
            ) as pool:
                for si, fi, flog, probe in pool.map(_v7_worker_task, tasks):
                    sp = splits[fi]
                    seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                    fold_logs.append(flog)
                    if probe is not None:
                        eq_probe = probe
                    done_cnt += 1
                    if done_cnt % 6 == 0 or done_cnt == len(tasks):
                        print(f'    [{spec.name}] trained {done_cnt}/{len(tasks)} fold-seeds (t={time.perf_counter() - t0:.1f}s)', flush=True)
        else:
            _v7_worker_init(str(b60_cache_path), str(b16_cache_path), int(threads_per_worker))
            for t_item in tasks:
                si, fi, flog, probe = _v7_worker_task(t_item)
                sp = splits[fi]
                seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                fold_logs.append(flog)
                if probe is not None:
                    eq_probe = probe

        elapsed = round(time.perf_counter() - t0, 2)
        if ckpt_path is not None:
            meta = {
                'signature': sig,
                'data_sha256': bundle_16.data_sha256,
                'fold_logs': fold_logs,
                'equivariance_probe': eq_probe,
                'elapsed_sec': elapsed,
            }
            _save_npz_atomic(ckpt_path, seed_weights=seed_weights, meta=np.array(json.dumps(meta)))

    ens_weights = np.mean(seed_weights, axis=0).astype(np.float32)
    per_seed_summary = []
    for si, sd in enumerate(seeds):
        sm = eval_crypto_weight_matrix(bundle_16, seed_weights[si])
        per_seed_summary.append({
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
    ss_srs = [x['sharpe_4h_1x'] for x in per_seed_summary]
    telem_keys = list(fold_logs[0]['telem_mean'].keys()) if fold_logs else []
    telem_mean = {k: round(float(np.mean([fl['telem_mean'][k] for fl in fold_logs])), 5) for k in telem_keys}
    var_keys = list(fold_logs[0]['var_shares'].keys()) if fold_logs else []
    var_mean = {k: round(float(np.mean([fl['var_shares'][k] for fl in fold_logs])), 4) for k in var_keys}
    gates_all = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
    gate_mean = [round(float(x), 4) for x in np.mean(gates_all, axis=0)] if gates_all else None

    result = {
        'spec': spec.to_dict(),
        'primary_tag': spec.primary_tag,
        'elapsed_sec': elapsed,
        'equivariance_probe': eq_probe,
        'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
        'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
        'metrics': ens_metrics,
        'per_seed_summary': per_seed_summary,
        'gate_mean_price_carry_crowd': gate_mean,
        'oos_reward_telem_mean': telem_mean,
        'oos_reward_var_shares': var_mean,
    }
    return result, seed_weights


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V7 Runner')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads-per-worker', type=int, default=2)
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V7_OUT_JSON)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    b60_cache = args.bundle_dir / 'u60_binance_4h_bundle.npz'
    b16_cache = args.bundle_dir / 'u16_binance_4h_bundle.npz'
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV7(num_envs=4, horizon=4, total_iters=2, critic_epochs=1, critic_batch_size=8)
        fams = V7_FAMILIES[:2]
        seeds = SEEDS_V7[:2]
        splits_use = splits[:2]
    else:
        base_cfg = CVaRSHACConfigV7()
        fams = V7_FAMILIES
        seeds = SEEDS_V7
        splits_use = splits

    families_out: dict[str, dict] = {}
    family_seed_map: dict[str, np.ndarray] = {}
    for spec in fams:
        res, sw = run_v7_family(
            spec,
            bundle_60=bundle_60,
            bundle_16=bundle_16,
            b60_cache_path=b60_cache,
            b16_cache_path=b16_cache,
            splits=splits_use,
            base_cfg=base_cfg,
            seeds=seeds,
            ckpt_dir=args.ckpt_dir,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
        )
        families_out[spec.name] = res
        family_seed_map[spec.name] = sw

    # Ensemble weight matrix (16S uniform across all 4 V7 families)
    stacked = np.concatenate(list(family_seed_map.values()), axis=0)
    w_raw = np.mean(stacked, axis=0).astype(np.float32)
    w_gentle_ema = apply_causal_post_refine(bundle_16, w_raw, ema_alpha=0.60, deadband=0.0, rebalance_bars=3)
    w_vol10 = apply_causal_post_refine(bundle_16, w_raw, ema_alpha=0.55, deadband=0.0, target_vol_ann=0.10, rebalance_bars=3)

    ens_specs = [
        ('V7_WtEns_16S_Raw', w_raw),
        ('V7_WtEns_16S_GentleEMA', w_gentle_ema),
        ('V7_WtEns_16S_VolTarget10', w_vol10),
    ]
    ensembles_out: dict[str, dict] = {}
    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    r_oos = bundle_16.ret1[oix]
    f_oos = bundle_16.funding[oix]

    for ename, w_mat in ens_specs:
        _save_npz_atomic(args.ckpt_dir / f'{ename}_oos.npz', weights_4h=w_mat, data_sha256=np.array(bundle_16.data_sha256))
        ensembles_out[ename] = {'metrics': eval_crypto_weight_matrix(bundle_16, w_mat)}

    # Inter-family 4h net return correlation matrix
    fam_names = list(families_out.keys())
    fam_rets = []
    for fn in fam_names:
        wm = np.mean(family_seed_map[fn], axis=0)
        we = wm[prev_ix]
        fam_rets.append(np.sum(we * r_oos - we * f_oos, axis=1))
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [
        ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out
    ]
    n_obs = len(oix)
    dsr_summary = {
        k: _compute_dsr(all_srs, n_obs, ensembles_out[k]['metrics']['cost1']['sharpe_4h'])
        for k in ensembles_out
    }

    report = {
        'version': 'rl_crypto_v7',
        'elapsed_sec': round(time.perf_counter() - t_all, 2),
        'data_sha256': bundle_16.data_sha256,
        'train_60_data_sha256': bundle_60.data_sha256,
        'symbols_16': bundle_16.symbols,
        'symbols_60_count': len(bundle_60.symbols),
        'date_range': ['2021-01-01', '2026-09-01'],
        'oos_window': ['2024-01-01', '2026-09-01'],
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
        'dsr_sensitivity_v7': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V7 Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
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

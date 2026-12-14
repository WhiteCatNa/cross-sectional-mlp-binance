"""RL Crypto V11 Multi-GPU Anti-Overfit Bagged Ensemble Runner (48 Disjoint Seeds / 288 Fold-Seeds).

Engineered directly from V10 live GPU forensics (`seed_w_corr` jump `0.28 -> 0.84` and `TO` doubling
`20.4x -> 42.7x` under naive `B=96, d=96, 72it` over-training):
  - Uses parallel Colab GPUs (`--only-family 0..3`) for **massive bagged diversity** instead of over-fitting single seeds:
    * 12 disjoint seeds per family (`4141..5252`) x 4 families = **48 seeds / 288 fold-seeds**
    * Anti-overfit training budget (`B=32, d=64, 40 iters, weight_decay=0.001, action_reg=0.003`)
    * Deterministic per-seed `75%` 45-of-60 coin universe subsampling (`coin_subsample_frac=0.75`)
    * Training-only odd market feature channel dropout (`odd_feat_dropout_p=0.15–0.20`)
    * 9-Quantile `EvenQuantileCritic9` (`CVaR_15%`) + higher `w_to=2.8–3.4` + `w_sq_tail=0.20–0.25`
    * Zero-sync CUDA loop + CPU B=1 OOS rollout (~6–9 min per 72-fold-seed family on Colab GPU!)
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
from roles.rsi_20261115.rl_crypto_next.models_v10_gpu import enforce_exact_fp32_cuda, probe_v10_equivariance
from roles.rsi_20261115.rl_crypto_next.models_v11_gpu import (
    CVaRSHACConfigV11,
    build_v11_actor,
    build_v11_critic,
    train_cvar_shac_v11_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import (
    DEFAULT_V7_CKPT_DIR,
    V7_FAMILIES,
    _compute_dsr,
    _save_npz_atomic,
    apply_causal_post_refine,
)
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR, V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map

DEFAULT_V11_CKPT_DIR = NEXT_CKPT_ROOT / 'v11'
DEFAULT_V11_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v11_results.json'
SEEDS_V11_GPU: tuple[int, ...] = (4141, 4242, 4343, 4444, 4545, 4646, 4747, 4848, 4949, 5050, 5151, 5252)
SEEDS_V11_CPU: tuple[int, ...] = (4141, 4242)


@dataclass(frozen=True)
class V11FamilySpec:
    name: str
    use_60_transfer: bool
    actor_type: str
    d_model: int
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_floor_rel: float
    vol_power: float
    w_to: float
    horizon: int
    lambda_cvar: float
    corr_lam: float
    squeeze_v6_mult: float
    funding_reward_mult: float
    carry_dropout_p: float
    coin_subsample_frac: float = 0.75
    odd_feat_dropout_p: float = 0.15
    w_sq_tail: float = 0.20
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

    def build_shac_cfg(self, base: CVaRSHACConfigV11) -> CVaRSHACConfigV11:
        d = base.to_dict()
        eff_horizon = min(self.horizon, int(base.horizon)) if int(base.horizon) < 8 else self.horizon
        eff_d = min(self.d_model, int(base.d_model))
        d.update(
            actor_type=self.actor_type,
            d_model=eff_d,
            d_critic=eff_d,
            horizon=eff_horizon,
            lambda_cvar=self.lambda_cvar,
            carry_dropout_p=self.carry_dropout_p,
            coin_subsample_frac=self.coin_subsample_frac,
            odd_feat_dropout_p=self.odd_feat_dropout_p,
        )
        return CVaRSHACConfigV11(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'V11FamilySpec':
        return cls(**d)


V11_FAMILIES: tuple[V11FamilySpec, ...] = (
    V11FamilySpec(
        name='V11_Fam1_Bagged_SoftCorr35_LowTO_24h',
        use_60_transfer=True,
        actor_type='dual_stream',
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.28,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=0.80,
        w_to=2.8,
        horizon=12,
        lambda_cvar=0.30,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.15,
        w_sq_tail=0.20,
        primary_tag='PRIMARY_1',
    ),
    V11FamilySpec(
        name='V11_Fam2_Bagged_DualStream_12h_Carry',
        use_60_transfer=True,
        actor_type='dual_stream',
        d_model=64,
        rebalance_bars=3,
        ema_alpha=0.26,
        deadband=0.007,
        vol_floor_rel=0.75,
        vol_power=0.95,
        w_to=3.0,
        horizon=14,
        lambda_cvar=0.28,
        corr_lam=0.45,
        squeeze_v6_mult=0.85,
        funding_reward_mult=1.10,
        carry_dropout_p=0.25,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.15,
        w_sq_tail=0.20,
        primary_tag='PRIMARY_2',
    ),
    V11FamilySpec(
        name='V11_Fam3_Bagged_CrowdLed_SoftCorr30',
        use_60_transfer=True,
        actor_type='dual_stream',
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.26,
        deadband=0.006,
        vol_floor_rel=0.75,
        vol_power=0.75,
        w_to=2.8,
        horizon=12,
        lambda_cvar=0.35,
        corr_lam=0.30,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.50,
        carry_dropout_p=0.45,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.20,
        w_sq_tail=0.25,
    ),
    V11FamilySpec(
        name='V11_Fam4_Bagged_RMS_UltraLowTO_24h',
        use_60_transfer=True,
        actor_type='apex_v11_rms',
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.24,
        deadband=0.008,
        vol_floor_rel=0.75,
        vol_power=0.80,
        w_to=3.4,
        horizon=12,
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.15,
        w_sq_tail=0.25,
    ),
)


def resolve_device(req: str = 'auto') -> torch.device:
    if req == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(req)


def _v11_signature(spec: V11FamilySpec, base_cfg: CVaRSHACConfigV11, splits: list[CryptoFoldSplit], seeds: tuple[int, ...], b60_sha: str, b16_sha: str) -> dict:
    return {
        'version': 'rl_crypto_v11',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V11 Multi-GPU Bagged Ensemble Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V11_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--v8-ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v9-ckpt-dir', type=Path, default=DEFAULT_V9_CKPT_DIR)
    parser.add_argument('--v10-ckpt-dir', type=Path, default=DEFAULT_V10_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V11_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None, help='Train only 0-based family index (for 4-GPU sharding)')
    parser.add_argument('--assemble-from-ckpts', action='store_true', help='Assemble full GPU report locally from downloaded v11 family checkpoints')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda()
    dev = resolve_device(args.device)
    t_all = time.perf_counter()

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV11(d_model=32, d_critic=32, num_envs=4, horizon=4, total_iters=2, critic_epochs=1, critic_batch_size=8)
        fams, seeds, splits_use = V11_FAMILIES[:2], SEEDS_V11_CPU, splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfigV11(d_model=64, d_critic=64, num_envs=32, total_iters=40, critic_epochs=4, critic_batch_size=192)
        fams, seeds, splits_use = V11_FAMILIES, SEEDS_V11_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV11(d_model=64, d_critic=64, num_envs=16, total_iters=36, critic_epochs=4, critic_batch_size=96)
        fams, seeds, splits_use = V11_FAMILIES, SEEDS_V11_CPU, splits

    if args.only_family is not None:
        fams = (fams[int(args.only_family)],)

    tf32_disabled = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    print(
        f'[V11 Bagged Multi-GPU Runner] dev={dev} | tf32_disabled={tf32_disabled} | B={base_cfg.num_envs} '
        f'| d={base_cfg.d_model} | iters={base_cfg.total_iters} | seeds={len(seeds)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    env60_cache: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}
    env16_cpu_cache: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}

    def _get_train_env(is_60: bool, env_cfg: CryptoEnvConfig, reward_cfg: RewardConfigV7) -> CorrSqueezeCryptoEnv:
        b = bundle_60 if is_60 else bundle_16
        k = (round(float(env_cfg.corr_lam), 4), int(env_cfg.corr_window))
        if k not in env60_cache:
            env60_cache[k] = CorrSqueezeCryptoEnv(b, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev)
        e = env60_cache[k]
        e.env_cfg = env_cfg
        e.reward_cfg = reward_cfg
        return e

    def _get_eval_cpu_env(env_cfg: CryptoEnvConfig, reward_cfg: RewardConfigV7) -> CorrSqueezeCryptoEnv:
        k = (round(float(env_cfg.corr_lam), 4), int(env_cfg.corr_window))
        if k not in env16_cpu_cache:
            env16_cpu_cache[k] = CorrSqueezeCryptoEnv(bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu')
        e = env16_cpu_cache[k]
        e.env_cfg = env_cfg
        e.reward_cfg = reward_cfg
        return e

    families_out: dict[str, dict] = {}
    v11_fam_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v11_signature(spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                if meta.get('signature') == sig and meta.get('data_sha256') == bundle_16.data_sha256 and sw.shape == (len(seeds), T, N):
                    loaded = (sw, meta)

        if loaded is not None:
            seed_weights, meta = loaded
            fold_logs, eq_probe, elapsed = meta['fold_logs'], meta['equivariance_probe'], float(meta['elapsed_sec'])
            if meta.get('gpu_name'):
                gpu_names_seen.append(str(meta['gpu_name']))
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path} (gpu={meta.get("gpu_name", "unknown")})', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing V11 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            fold_logs = []
            eq_probe = None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            p_probe = probe_v10_equivariance(
                build_v11_actor(shac_cfg, device=dev),
                build_v11_critic(shac_cfg, device=dev),
                device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar,
            )
            print(
                f'  [{spec.name}] actor={spec.actor_type} | reb={spec.rebalance_bars*4}h | corr_lam={spec.corr_lam} '
                f'| sub={spec.coin_subsample_frac} | fdrop={spec.odd_feat_dropout_p} | w_to={spec.w_to} '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, Q9={p_probe["q9_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e})',
                flush=True,
            )

            env_cfg = spec.build_env_cfg()
            reward_cfg = spec.build_reward_cfg()
            t_env = _get_train_env(spec.use_60_transfer, env_cfg, reward_cfg)
            e_env = _get_eval_cpu_env(env_cfg, reward_cfg)
            total_tasks = len(seeds) * len(splits_use)
            done = 0
            for si, sd in enumerate(seeds):
                for fi, sp in enumerate(splits_use):
                    t_fs = time.perf_counter()
                    actor, critic, flog = train_cvar_shac_v11_fold_seed(
                        bundle_60 if spec.use_60_transfer else bundle_16,
                        bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                        seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cpu_cached=e_env,
                    )
                    flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                    flog['outer_seed'] = int(sd)
                    seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                    fold_logs.append(flog)
                    if si == 0 and fi == 0:
                        eq_probe = probe_v10_equivariance(
                            actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar
                        )
                    done += 1
                    if done % 6 == 0 or done == total_tasks:
                        print(f'    [{spec.name}] trained {done}/{total_tasks} fold-seeds (t={time.perf_counter() - t0:.1f}s)', flush=True)

            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            meta = {
                'signature': sig,
                'data_sha256': bundle_16.data_sha256,
                'gpu_name': gname,
                'fold_logs': fold_logs,
                'equivariance_probe': eq_probe,
                'elapsed_sec': elapsed,
            }
            _save_npz_atomic(ckpt_path, seed_weights=seed_weights, meta=np.array(json.dumps(meta)))

        v11_fam_map[spec.name] = np.mean(seed_weights, axis=0).astype(np.float32)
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
        ss_srs = [x['sharpe_4h_1x'] for x in per_seed]
        g_means = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
        g_stds = [fl['gate_std'] for fl in fold_logs if fl.get('gate_std') is not None]
        families_out[spec.name] = {
            'spec': spec.to_dict(),
            'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'metrics': eval_crypto_weight_matrix(bundle_16, v11_fam_map[spec.name]),
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n11 = len(fams) * len(seeds)
    w_v11_raw = np.mean(np.stack(list(v11_fam_map.values()), axis=0), axis=0).astype(np.float32)
    ens_specs: list[tuple[str, np.ndarray]] = [
        (f'V11_WtEns_{n11}S_Raw', w_v11_raw),
        (f'V11_WtEns_{n11}S_GentleEMA', apply_causal_post_refine(bundle_16, w_v11_raw, ema_alpha=0.60, rebalance_bars=3)),
        (f'V11_WtEns_{n11}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, v11_fam_map, vol_window=84, ema_alpha=0.70, rebalance_bars=3)),
    ]

    pure_map = {k: v for k, v in v11_fam_map.items() if 'RMS' not in k}
    if len(pure_map) >= 2:
        n_pure = len(pure_map) * len(seeds)
        w_pure = np.mean(np.stack(list(pure_map.values()), axis=0), axis=0).astype(np.float32)
        ens_specs.extend([
            (f'V11_CorePure_{n_pure}S_Raw', w_pure),
            (f'V11_CorePure_{n_pure}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, pure_map, vol_window=84, ema_alpha=0.70, rebalance_bars=3)),
        ])

    if args.only_family is None:
        v7_map, n7 = _load_frozen_gen_map(Path(args.v7_ckpt_dir), V7_FAMILIES, bundle_16.data_sha256)
        v9_map, n9 = _load_frozen_gen_map(Path(args.v9_ckpt_dir), V9_FAMILIES, bundle_16.data_sha256)
        v10_map, n10 = _load_frozen_gen_map(Path(args.v10_ckpt_dir), V10_FAMILIES, bundle_16.data_sha256)
        if v7_map or v9_map:
            apex = {**v7_map, **v9_map, **v11_fam_map}
            n_apex = n7 + n9 + n11
            w_apex = np.mean(np.stack(list(apex.values()), axis=0), axis=0).astype(np.float32)
            ens_specs.extend([
                (f'V7V9V11_SuperApex_{n_apex}S_Raw', w_apex),
                (f'V7V9V11_SuperApex_{n_apex}S_GentleEMA', apply_causal_post_refine(bundle_16, w_apex, ema_alpha=0.60, rebalance_bars=3)),
                (f'V7V9V11_SuperApex_{n_apex}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, apex, vol_window=84, ema_alpha=0.70, rebalance_bars=3)),
            ])
        if v10_map:
            all_next = {**v7_map, **v9_map, **v10_map, **v11_fam_map}
            n_all = n7 + n9 + n10 + n11
            ens_specs.append(
                (f'V7V9V10V11_AllNext_{n_all}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, all_next, vol_window=84, ema_alpha=0.70, rebalance_bars=3))
            )

    ensembles_out: dict[str, dict] = {}
    for ename, wm in ens_specs:
        _save_npz_atomic(Path(args.ckpt_dir) / f'{ename}_oos.npz', weights_4h=wm, data_sha256=np.array(bundle_16.data_sha256))
        ensembles_out[ename] = {'metrics': eval_crypto_weight_matrix(bundle_16, wm)}

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [np.sum(v11_fam_map[fn][prev_ix] * bundle_16.ret1[oix] - v11_fam_map[fn][prev_ix] * bundle_16.funding[oix], axis=1) for fn in fam_names]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    dsr_summary = {k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h']) for k in ensembles_out}

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    report = {
        'version': 'rl_crypto_v11',
        'device': 'cuda' if uniq_gpus else str(dev),
        'gpu_name': gpu_label,
        'allow_tf32_disabled': tf32_disabled,
        'elapsed_sec': round(sum(float(families_out[k]['elapsed_sec']) for k in families_out), 2) if args.assemble_from_ckpts else round(time.perf_counter() - t_all, 2),
        'data_sha256': bundle_16.data_sha256,
        'train_60_data_sha256': bundle_60.data_sha256,
        'symbols_16': bundle_16.symbols,
        'symbols_60_count': len(bundle_60.symbols),
        'purge_bars': PURGE_BARS,
        'seeds': list(seeds),
        'base_cvar_shac_cfg': base_cfg.to_dict(),
        'splits': [s.to_dict() for s in splits_use],
        'inter_family_return_corr': {
            'families': fam_names,
            'matrix': [[round(float(x), 4) for x in row] for row in corr_mat.tolist()],
            'mean_offdiag_corr': round(float(np.mean(offdiag)), 4),
        },
        'dsr_sensitivity_v11': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V11 Multi-GPU Bagged Apex Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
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

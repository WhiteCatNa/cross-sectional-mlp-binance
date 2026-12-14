"""Mode B: Pure 1-Hour Independent Odd-Symmetric CVaR-SHAC Multi-GPU Runner (Colab L4/T4 Ready).

6 Disjoint Seeds (20101..20606) x 6 Double-Purged 1h Folds (168h = 7d purge) x 3 Orthogonal Native 1h Families:
  - H1_Fam1_StreamNorm_Micro6h_LowTO:
      Full 3-stream (Price+Taker, Funding+Basis, Crowd), 6h cadence, ema=0.22, db=0.010, w_cost_extra=1.20,
      H=24, iters=28, carry_dropout_p=0.35, beta_neut=0.75.
  - H1_Fam2_BasisPrem_FundingWin_4h:
      Sealed Basis+Price (`hard_mask_crowd=True`, `carry_mode='basis_only'`), 4h cadence, ema=0.25, db=0.010,
      w_cost_extra=1.15, H=24, iters=28, beta_neut=0.88, funding_reward_mult=0.50.
  - H1_Fam3_PurePriceTaker_Slow12h:
      Sealed Pure Price + 1h Taker Order-Flow (`hard_mask_carry=True`, `hard_mask_crowd=True`), 12h cadence,
      ema=0.32, db=0.010, w_cost_extra=1.00, H=36, iters=26, beta_neut=0.80, funding_reward_mult=0.0.

Optional `--mode-a-npz` computes the Ultimate Multi-Timeframe 4h(Mode A) + 1h(Mode B) Causal Blend!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    PURGE_BARS_1H,
    HourlyMarketBundle,
    compute_hourly_fold_splits,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    DEFAULT_FEE_RATE_1H,
    DEFAULT_IMPACT_COEF_1H,
    CVaRSHACConfig1H,
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    _project_c0_1h_np,
    apply_causal_1h_invcorr_dd_blend,
    build_1h_actor,
    build_1h_critic,
    compute_1h_eff_vol_panel,
    compute_causal_1h_market_state_vol_panel,
    compute_causal_ew_mkt_beta_1h_panel,
    compute_causal_row_norm_zca_1h_panel,
    compute_eb_condrg_fold_weights_1h,
    eval_val_r6_metrics_batch_1h,
    probe_1h_equivariance,
    train_cvar_shac_1h_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.train_v7 import _compute_dsr, _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import _atomic_npy_save

DEFAULT_1H_CKPT_DIR = NEXT_CKPT_ROOT / 'hourly_1h'
DEFAULT_1H_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_1h_mode_b_results.json'
SEEDS_1H_GPU: tuple[int, ...] = (20101, 20202, 20303, 20404, 20505, 20606)
SEEDS_1H_CPU: tuple[int, ...] = (20101, 20202)


@dataclass(frozen=True)
class H1FamilySpec:
    name: str
    d_model: int
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_floor_rel: float
    vol_power: float
    horizon: int
    total_iters: int
    lambda_cvar: float
    corr_lam: float
    squeeze_v6_mult: float
    funding_reward_mult: float
    carry_dropout_p: float
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_prem168_mkt_vol: bool = True
    critic_step_stride: int = 1
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    eta_dro: float = 0.15
    w_cost_extra: float = 1.20
    u16_bag_frac: float = 0.80
    primary_tag: str | None = None

    def build_env_cfg(self) -> EnvConfig1H:
        return EnvConfig1H(
            rebalance_bars=self.rebalance_bars,
            ema_alpha=self.ema_alpha,
            deadband=self.deadband,
            vol_floor_rel=self.vol_floor_rel,
            vol_power=self.vol_power,
            squeeze_v6_mult=self.squeeze_v6_mult,
            corr_lam=self.corr_lam,
            corr_window=336,
            beta_window=504,
            dd_throttle_start=0.018,
            dd_throttle_slope=8.0,
        )

    def build_reward_cfg(self) -> RewardConfig1H:
        return RewardConfig1H(
            fee_rate=DEFAULT_FEE_RATE_1H,
            impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            funding_reward_mult=self.funding_reward_mult,
            w_cost_extra=self.w_cost_extra,
        )

    def build_shac_cfg(self, base: CVaRSHACConfig1H) -> CVaRSHACConfig1H:
        d = base.to_dict()
        eff_h = min(self.horizon, int(base.horizon)) if int(base.horizon) < 16 else self.horizon
        eff_it = min(self.total_iters, int(base.total_iters)) if int(base.total_iters) <= 4 else self.total_iters
        eff_d = min(self.d_model, int(base.d_model))
        d.update(
            d_model=eff_d,
            d_critic=eff_d,
            horizon=eff_h,
            total_iters=eff_it,
            lambda_cvar=self.lambda_cvar,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            use_prem168_mkt_vol=self.use_prem168_mkt_vol,
            critic_step_stride=self.critic_step_stride,
            carry_dropout_p=self.carry_dropout_p,
            brake_strength=self.brake_strength,
            ema_cover=self.ema_cover,
            rel_share_cap=self.rel_share_cap,
            beta_neut=self.beta_neut,
            eta_dro=self.eta_dro,
            u16_bag_frac=self.u16_bag_frac,
        )
        return CVaRSHACConfig1H(**d)

    def to_dict(self) -> dict:
        return asdict(self)


H1_FAMILIES: tuple[H1FamilySpec, ...] = (
    H1FamilySpec(
        name='H1_Fam1_StreamNorm_Micro6h_LowTO',
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.22,
        deadband=0.010,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=24,
        total_iters=28,
        lambda_cvar=0.30,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        carry_mode='full',
        hard_mask_price=False,
        hard_mask_carry=False,
        hard_mask_crowd=False,
        use_prem168_mkt_vol=True,
        critic_step_stride=1,
        brake_strength=0.35,
        ema_cover=0.68,
        rel_share_cap=0.105,
        beta_neut=0.75,
        w_cost_extra=1.20,
        primary_tag='MODE_B_1_MICRO6H_FULL',
    ),
    H1FamilySpec(
        name='H1_Fam2_BasisPrem_FundingWin_4h',
        d_model=64,
        rebalance_bars=4,
        ema_alpha=0.25,
        deadband=0.010,
        vol_floor_rel=0.84,
        vol_power=0.78,
        horizon=24,
        total_iters=28,
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.50,
        carry_dropout_p=0.25,
        carry_mode='basis_only',
        hard_mask_price=False,
        hard_mask_carry=False,
        hard_mask_crowd=True,
        use_prem168_mkt_vol=True,
        critic_step_stride=1,
        brake_strength=0.35,
        ema_cover=0.70,
        rel_share_cap=0.105,
        beta_neut=0.88,
        w_cost_extra=1.15,
        primary_tag='MODE_B_2_BASIS_4H',
    ),
    H1FamilySpec(
        name='H1_Fam3_PurePriceTaker_Slow12h',
        d_model=64,
        rebalance_bars=12,
        ema_alpha=0.32,
        deadband=0.010,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=36,
        total_iters=26,
        lambda_cvar=0.28,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.0,
        carry_dropout_p=0.0,
        carry_mode='full',
        hard_mask_price=False,
        hard_mask_carry=True,
        hard_mask_crowd=True,
        use_prem168_mkt_vol=True,
        critic_step_stride=2,
        brake_strength=0.30,
        ema_cover=0.65,
        rel_share_cap=0.110,
        beta_neut=0.80,
        w_cost_extra=1.00,
        primary_tag='MODE_B_3_PRICE_TAKER_12H',
    ),
)


def _h1_signature(
    spec: H1FamilySpec,
    base_cfg: CVaRSHACConfig1H,
    splits: list[CryptoFoldSplit],
    seeds: tuple[int, ...],
    data_sha: str,
) -> dict:
    return {
        'version': 'rl_crypto_1h_mode_b',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'data_sha256': data_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _ensure_1h_shared_panels(
    bundle: HourlyMarketBundle,
    spec: H1FamilySpec,
    env_cfg: EnvConfig1H,
) -> tuple[Path, Path, Path, Path]:
    shm_root = Path('/dev/shm') if Path('/dev/shm').is_dir() else Path(tempfile.gettempdir())
    cdir = shm_root / 'rl_crypto_1h_mode_b_cache'
    cdir.mkdir(parents=True, exist_ok=True)
    key = (
        f'u16_1h_{bundle.data_sha256[:12]}_cw{env_cfg.corr_window}_l{int(round(env_cfg.corr_lam * 1000))}'
        f'_vf{int(round(env_cfg.vol_floor_rel * 1000))}_sq{int(round(env_cfg.squeeze_v6_mult * 1000))}'
    )
    bkey = f'u16_1h_{bundle.data_sha256[:12]}_bw{env_cfg.beta_window}'
    mkey = f'u16_1h_{bundle.data_sha256[:12]}_prem168_r{max(int(env_cfg.rebalance_bars), 6)}_m{int(spec.use_prem168_mkt_vol)}'

    p_veff = cdir / f'{key}_veff.npy'
    p_pcorr = cdir / f'{key}_pcorr_rn.npy'
    p_mbeta = cdir / f'{bkey}_ewbeta.npy'
    p_mmkt = cdir / f'{mkey}_mmkt.npy'

    if not p_veff.is_file():
        _atomic_npy_save(
            p_veff,
            compute_1h_eff_vol_panel(
                bundle.vol_ref,
                bundle.v6,
                bundle.alive,
                squeeze_v6_mult=env_cfg.squeeze_v6_mult,
                vol_floor_rel=env_cfg.vol_floor_rel,
                vol_floor=env_cfg.vol_floor,
            ),
        )
    if not p_pcorr.is_file():
        _atomic_npy_save(
            p_pcorr,
            compute_causal_row_norm_zca_1h_panel(
                bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam
            ),
        )
    if not p_mbeta.is_file():
        _atomic_npy_save(
            p_mbeta,
            compute_causal_ew_mkt_beta_1h_panel(bundle.ret1, bundle.alive, window=env_cfg.beta_window),
        )
    if not p_mmkt.is_file():
        mm = (
            compute_causal_1h_market_state_vol_panel(
                bundle, rebalance_bars=max(int(env_cfg.rebalance_bars), 6)
            )
            if spec.use_prem168_mkt_vol
            else np.ones(bundle.X_odd.shape[0], dtype=np.float32)
        )
        _atomic_npy_save(p_mmkt, mm)
    return p_veff, p_pcorr, p_mbeta, p_mmkt


def _h1_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: H1FamilySpec,
    shac_cfg: CVaRSHACConfig1H,
    splits_use: list[CryptoFoldSplit],
    bundle_path: Path,
    dev_str: str,
    panel_paths: tuple[Path, Path, Path, Path],
):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda_v14()
    tf32_off = (
        (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32))
        if torch.cuda.is_available()
        else True
    )
    assert tf32_off, 'Worker TF32 must be disabled!'
    dev = torch.device(dev_str)

    bundle = load_hourly_bundle(cache_path=bundle_path)
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    env = Fast1HCryptoEnv(
        bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        use_prem168_mkt_vol=spec.use_prem168_mkt_vol,
        precomputed_v_eff=np.load(panel_paths[0]),
        precomputed_p_corr=np.load(panel_paths[1]),
        precomputed_mkt_beta=np.load(panel_paths[2]),
        precomputed_m_mkt=np.load(panel_paths[3]),
    )
    T, N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]
    out = []
    for si, sd in seed_pairs:
        w_seed = np.zeros((T, N), dtype=np.float32)
        w_vals, flogs = [], []
        eq_p = None
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, critic, flog = train_cvar_shac_1h_fold_seed(
                bundle,
                sp,
                env_cfg,
                reward_cfg,
                shac_cfg,
                seed=int(sd * 100 + fi),
                device=dev,
                env_cached=env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start : sp.test_end] = flog.pop('w_test_oos')
            w_vals.append(flog.pop('w_val_oos'))
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_1h_equivariance(actor, critic, device=dev, n_coins_list=(N,), lambda_cvar=shac_cfg.lambda_cvar)
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, w_vals, flogs, eq_p))
    return tf32_off, out


def _compute_val_gated_weights_1h(
    seed_weights: np.ndarray,
    val_weights_per_fold: list[list[np.ndarray | None]],
    bundle: HourlyMarketBundle,
    splits_use: list[CryptoFoldSplit],
    spec: H1FamilySpec,
) -> tuple[np.ndarray, list[list[float]], list[dict]]:
    S, T, N = seed_weights.shape
    w_gated = np.zeros((T, N), dtype=np.float32)
    alphas_all, diags_all = [], []
    rcfg = spec.build_reward_cfg()
    for fi, sp in enumerate(splits_use):
        wv_list = val_weights_per_fold[fi]
        if all(x is not None for x in wv_list) and (sp.val_end - 1 - sp.val_start) >= 24:
            wv_batch = np.stack([x for x in wv_list if x is not None], axis=0)
            vm = eval_val_r6_metrics_batch_1h(
                wv_batch,
                bundle,
                sp.val_start,
                sp.val_end,
                fee_rate=rcfg.fee_rate,
                impact_coef_1h=rcfg.impact_coef_1h,
                funding_reward_mult=rcfg.funding_reward_mult,
                w_cost_extra=rcfg.w_cost_extra,
                target_vol_ann=rcfg.target_vol_ann,
            )
            alpha, diag = compute_eb_condrg_fold_weights_1h(wv_batch, vm, rebalance_bars=spec.rebalance_bars)
            diag['refit'] = sp.refit
        else:
            alpha = np.full(S, 1.0 / float(S), dtype=np.float64)
            diag = {'refit': sp.refit, 'n_eff': float(S), 'lam_eb': 0.0}
        w_gated[sp.test_start : sp.test_end] = np.tensordot(
            alpha.astype(np.float32), seed_weights[:, sp.test_start : sp.test_end, :], axes=([0], [0])
        )
        alphas_all.append([round(float(x), 5) for x in alpha.tolist()])
        diags_all.append(diag)
    return w_gated, alphas_all, diags_all


def _load_mode_a_weights(
    mode_a_npz: Path,
    bundle: HourlyMarketBundle,
    *,
    preferred_key: str | None = None,
) -> tuple[np.ndarray, str]:
    """Load Mode A 1h weight matrix from `.npz` (supports explicit --mode-a-key and avoids pre-scaled downgrade)."""
    T, N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]
    is_prescaled_file = any(tok in mode_a_npz.name for tok in ('PreStagV6', 'Stag12', 'VolCeil'))
    if preferred_key:
        pref_keys: tuple[str, ...] = (str(preferred_key),)
    elif is_prescaled_file:
        pref_keys = ('w_step_1h', 'w_a2_fast_squeezebrake', 'weights_1h', 'val_gated_weights', 'weights')
    else:
        pref_keys = (
            'w_a1_staggered_volceil',
            'w_a2_fast_squeezebrake',
            'w_a3_full_hybrid',
            'weights_1h',
            'val_gated_weights',
            'w_step_1h',
            'weights',
        )
    with np.load(mode_a_npz, allow_pickle=False) as z:
        for sha_k in ('data_sha256_1h', 'data_sha256'):
            if sha_k in z:
                s_val = str(z[sha_k].item() if z[sha_k].ndim == 0 else z[sha_k])
                if s_val and s_val != bundle.data_sha256:
                    raise ValueError(
                        f'Mode A `.npz` 1h SHA mismatch: file={s_val[:16]} vs bundle={bundle.data_sha256[:16]}'
                    )
        chosen_key = None
        for k in pref_keys:
            if k in z and z[k].shape == (T, N):
                chosen_key = k
                break
        if chosen_key is None and preferred_key:
            raise KeyError(
                f'Explicit --mode-a-key {preferred_key!r} not found with shape (T={T}, N={N}) '
                f'inside {mode_a_npz} (available keys={z.files})'
            )
        if chosen_key is None:
            for k in z.files:
                if z[k].shape == (T, N):
                    chosen_key = k
                    break
        if chosen_key is None:
            raise ValueError(f'No (T={T}, N={N}) 1h weight array found inside {mode_a_npz} (keys={z.files})')
        return np.asarray(z[chosen_key], dtype=np.float32), chosen_key


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Mode B: Pure 1h Odd-Symmetric CVaR-SHAC Multi-GPU Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--bundle-path', type=Path, default=DEFAULT_1H_BUNDLE_PATH)
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_1H_CKPT_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_1H_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None)
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--assemble-from-ckpts', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--mode-a-npz', type=Path, default=None)
    parser.add_argument('--mode-a-key', type=str, default=None)
    parser.add_argument('--eval-start', type=str, default='2024-01-01')
    parser.add_argument('--eval-end', type=str, default='2026-09-01')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda_v14()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    t_all = time.perf_counter()

    bundle = load_hourly_bundle(cache_path=args.bundle_path)
    ts = bundle.timestamps
    T, N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]

    # Build canonical 6 double-purged 1h folds (or compact synthetic split if running smoke on tiny synthetic bundle)
    if T >= 10000:
        splits = compute_hourly_fold_splits(ts, REFITS)
    else:
        t_tr_s = min(16, max(1, T // 12))
        t_tr_e = max(t_tr_s + 40, int(T * 0.45))
        t_va_s = min(T - 40, t_tr_e + min(16, max(1, T // 20)))
        t_va_e = max(t_va_s + 26, int(T * 0.72))
        t_te_s = min(T - 12, t_va_e + min(16, max(1, T // 20)))
        splits = [
            CryptoFoldSplit(
                refit=str(ts[t_te_s])[:10],
                train_start=t_tr_s,
                train_end=t_tr_e,
                val_start=t_va_s,
                val_end=t_va_e,
                test_start=t_te_s,
                test_end=T,
                purge_bars=max(0, t_te_s - t_va_e),
            )
        ]

    if args.smoke:
        base_cfg = CVaRSHACConfig1H(d_model=32, d_critic=32, num_envs=4, horizon=12, total_iters=2, critic_epochs=1)
        fams = H1_FAMILIES[:2]
        seeds = SEEDS_1H_CPU
        splits_use = splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfig1H(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=28, critic_epochs=3)
        fams = H1_FAMILIES
        seeds = SEEDS_1H_GPU
        splits_use = splits
    else:
        base_cfg = CVaRSHACConfig1H(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=28, critic_epochs=3)
        fams = H1_FAMILIES
        seeds = SEEDS_1H_CPU
        splits_use = splits

    if args.only_family is not None:
        fams = (H1_FAMILIES[int(args.only_family)],)

    # Resolve evaluation window (canonical 2024-01-01..2026-09-01 on real bundle; auto-fallback on synthetic test grids)
    eval_start, eval_end = str(args.eval_start), str(args.eval_end)
    oix_check = np.flatnonzero((ts >= pd.Timestamp(eval_start)) & (ts < pd.Timestamp(eval_end)))
    if len(oix_check) < 2:
        eval_start = str(ts[splits_use[0].test_start])
        eval_end = str(ts[splits_use[-1].test_end - 1] + pd.Timedelta(hours=1))

    tf32_disabled = (
        (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32))
        if torch.cuda.is_available()
        else True
    )
    print(
        f'[Mode B 1h Independent RL Runner] dev={dev} | tf32_disabled={tf32_disabled} '
        f'| T={T} N={N} | seeds={len(seeds)} | folds={len(splits_use)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    families_out: dict[str, dict] = {}
    h1_eq_map: dict[str, np.ndarray] = {}
    h1_vg_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    ckpt_tf32_flags: list[bool] = []

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _h1_signature(spec, base_cfg, splits_use, seeds, bundle.data_sha256)
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                wg = np.asarray(z['val_gated_weights'], dtype=np.float32) if 'val_gated_weights' in z else np.mean(sw, axis=0).astype(np.float32)
                if meta.get('signature') == sig and meta.get('data_sha256') == bundle.data_sha256 and sw.shape == (len(seeds), T, N):
                    loaded = (sw, wg, meta)

        if loaded is not None:
            seed_weights, w_val_gated, meta = loaded
            fold_logs, eq_probe, elapsed = meta['fold_logs'], meta['equivariance_probe'], float(meta['elapsed_sec'])
            fold_seed_alphas, val_gate_diags = meta.get('fold_seed_alphas'), meta.get('val_gate_diags')
            if meta.get('gpu_name'):
                gpu_names_seen.append(str(meta['gpu_name']))
            ckpt_tf32_flags.append(bool(meta.get('allow_tf32_disabled', False)))
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path} (gpu={meta.get("gpu_name", "unknown")})', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing 1h Mode B family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            val_weights_per_fold: list[list[np.ndarray | None]] = [[None] * len(seeds) for _ in range(len(splits_use))]
            fold_logs: list[dict] = []
            eq_probe = None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            p_probe = probe_1h_equivariance(
                build_1h_actor(shac_cfg, bundle.odd_names, bundle.even_names, device=dev),
                build_1h_critic(shac_cfg, bundle.odd_names, bundle.even_names, device=dev),
                device=dev,
                n_coins_list=(N,),
                lambda_cvar=shac_cfg.lambda_cvar,
            )
            print(
                f'  [{spec.name}] reb={spec.rebalance_bars}h | H={shac_cfg.horizon}h | iters={shac_cfg.total_iters} '
                f'| carry={spec.carry_mode} | mask=(P:{spec.hard_mask_price},C:{spec.hard_mask_carry},K:{spec.hard_mask_crowd}) '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, Q10={p_probe["q10_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e})',
                flush=True,
            )

            n_workers = min(max(int(args.gpu_workers), 1), 4, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1
            if n_workers > 1:
                env_cfg = spec.build_env_cfg()
                panel_paths = _ensure_1h_shared_panels(bundle, spec, env_cfg)
                print(f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds...', flush=True)
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _h1_gpu_worker,
                        [
                            (wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_path), str(dev), panel_paths)
                            for wi, bkt in enumerate(buckets)
                            if bkt
                        ],
                    )
                per_seed_logs: dict[int, list[dict]] = {}
                for w_tf32_off, chunk in worker_results:
                    tf32_disabled = tf32_disabled and bool(w_tf32_off)
                    for si, w_seed, w_vals, flogs, eq_p in chunk:
                        seed_weights[si] = w_seed
                        for fi, wv in enumerate(w_vals):
                            val_weights_per_fold[fi][si] = wv
                        per_seed_logs[si] = flogs
                        if eq_p is not None:
                            eq_probe = eq_p
                for si in range(len(seeds)):
                    fold_logs.extend(per_seed_logs[si])
                print(
                    f'    [{spec.name}] completed all {len(seeds) * len(splits_use)} fold-seeds in {time.perf_counter() - t0:.1f}s ({n_workers}x GPU workers)',
                    flush=True,
                )
            else:
                env_cfg = spec.build_env_cfg()
                reward_cfg = spec.build_reward_cfg()
                env = Fast1HCryptoEnv(
                    bundle,
                    env_cfg=env_cfg,
                    reward_cfg=reward_cfg,
                    device=dev,
                    use_prem168_mkt_vol=spec.use_prem168_mkt_vol,
                )
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_1h_fold_seed(
                            bundle,
                            sp,
                            env_cfg,
                            reward_cfg,
                            shac_cfg,
                            seed=int(sd * 100 + fi),
                            device=dev,
                            env_cached=env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start : sp.test_end] = flog.pop('w_test_oos')
                        val_weights_per_fold[fi][si] = flog.pop('w_val_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_1h_equivariance(
                                actor, critic, device=dev, n_coins_list=(N,), lambda_cvar=shac_cfg.lambda_cvar
                            )

            w_val_gated, fold_seed_alphas, val_gate_diags = _compute_val_gated_weights_1h(
                seed_weights, val_weights_per_fold, bundle, splits_use, spec
            )
            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            ckpt_tf32_flags.append(bool(tf32_disabled))
            meta = {
                'signature': sig,
                'data_sha256': bundle.data_sha256,
                'gpu_name': gname,
                'allow_tf32_disabled': bool(tf32_disabled),
                'torch_version': torch.__version__,
                'cuda_version': torch.version.cuda,
                'fold_logs': fold_logs,
                'fold_seed_alphas': fold_seed_alphas,
                'val_gate_diags': val_gate_diags,
                'equivariance_probe': eq_probe,
                'elapsed_sec': elapsed,
            }
            _save_npz_atomic(
                ckpt_path,
                seed_weights=seed_weights,
                val_gated_weights=w_val_gated,
                weights_1h=w_val_gated,
                data_sha256=np.array(bundle.data_sha256),
                meta=np.array(json.dumps(meta)),
            )

        w_eq = np.mean(seed_weights, axis=0).astype(np.float32)
        h1_eq_map[spec.name] = w_eq
        h1_vg_map[spec.name] = w_val_gated

        per_seed = []
        for si, sd in enumerate(seeds):
            sm = eval_crypto_1h_weight_matrix(
                bundle,
                seed_weights[si],
                start=eval_start,
                end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H,
                impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            )
            per_seed.append({
                'seed': int(sd),
                'sharpe_1h_1x': sm['cost1']['sharpe_1h'],
                'sharpe_1h_2x': sm['cost2']['sharpe_1h'],
                'ex_btc_alpha_sr_1x': sm['cost1']['ex_btc_alpha_sharpe_1d'],
                'ex_trx_1x_sr': sm['stress_and_breadth']['ex_trx_1x_sr'],
                'xrp_net_pnl_pct': sm['stress_and_breadth']['xrp_net_pnl_pct'],
                'mdd_pct_1x': sm['cost1']['mdd_pct'],
                'calmar_1x': sm['cost1']['calmar'],
                'ann_turnover_x': sm['cost1']['ann_turnover_x'],
            })
        ss_srs = [x['sharpe_1h_1x'] for x in per_seed]
        g_means = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
        g_stds = [fl['gate_std'] for fl in fold_logs if fl.get('gate_std') is not None]
        families_out[spec.name] = {
            'spec': spec.to_dict(),
            'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'metrics': eval_crypto_1h_weight_matrix(
                bundle, w_val_gated, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
            'metrics_equal_weight': eval_crypto_1h_weight_matrix(
                bundle, w_eq, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
            'val_gate_diags': val_gate_diags,
            'fold_seed_alphas': fold_seed_alphas,
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n_total_seeds = len(fams) * len(seeds)
    ens_specs: list[tuple[str, np.ndarray]] = []
    mode_a_info: dict | None = None
    if args.only_family is None and len(h1_vg_map) >= 1:
        w_mode_b_raw = np.mean(np.stack(list(h1_vg_map.values()), axis=0), axis=0).astype(np.float32)
        w_mode_b_ic = apply_causal_1h_invcorr_dd_blend(
            bundle,
            h1_vg_map,
            vol_window=336,
            corr_window=672,
            dd_k=30.0,
            fee_rate=DEFAULT_FEE_RATE_1H,
            impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            max_coin=0.18,
            max_net=0.05,
            max_gross=2.0,
            zero_center=True,
            rebalance_bars=4,
        )
        ens_specs.extend([
            (f'ModeB_1h_WtEns_{n_total_seeds}S_ValGated_Raw', w_mode_b_raw),
            (f'ModeB_1h_WtEns_{n_total_seeds}S_CausalInvCorrDD', w_mode_b_ic),
        ])

        if args.mode_a_npz is not None:
            mode_a_path = Path(args.mode_a_npz)
            if not mode_a_path.is_file():
                raise FileNotFoundError(f'Specified --mode-a-npz does not exist: {mode_a_path}')
            w_mode_a, mode_a_key = _load_mode_a_weights(mode_a_path, bundle, preferred_key=args.mode_a_key)
            mode_a_info = {'path': str(mode_a_path), 'array_key': mode_a_key}
            w_mtf_eq = np.zeros((T, N), dtype=np.float32)
            w_mix_raw = 0.5 * w_mode_a + 0.5 * w_mode_b_ic
            for t in range(T):
                if np.any(bundle.alive[t]) and np.max(np.abs(w_mix_raw[t])) > 0.0:
                    w_mtf_eq[t] = _project_c0_1h_np(
                        w_mix_raw[t], bundle.alive[t], max_coin=0.18, max_net=0.05, max_gross=2.0, zero_center=True
                    ).astype(np.float32)
            mtf_2cluster = {'ModeA_4h_Cluster': w_mode_a, 'ModeB_1h_Cluster': w_mode_b_ic}
            w_mtf_ic = apply_causal_1h_invcorr_dd_blend(
                bundle,
                mtf_2cluster,
                vol_window=336,
                corr_window=672,
                dd_k=30.0,
                fee_rate=DEFAULT_FEE_RATE_1H,
                impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
                max_coin=0.18,
                max_net=0.05,
                max_gross=2.0,
                zero_center=True,
                rebalance_bars=4,
            )
            ens_specs.extend([
                ('ModeA_4h_Baseline_1hEval', w_mode_a),
                ('MTF_4hModeA_1hModeB_Eq50_50', w_mtf_eq),
                ('MTF_4hModeA_1hModeB_CausalInvCorrDD', w_mtf_ic),
            ])

    ensembles_out: dict[str, dict] = {}
    for ename, wm in ens_specs:
        _save_npz_atomic(
            Path(args.ckpt_dir) / f'{ename}_oos.npz',
            weights_1h=wm,
            data_sha256=np.array(bundle.data_sha256),
        )
        ensembles_out[ename] = {
            'metrics': eval_crypto_1h_weight_matrix(
                bundle,
                wm,
                start=eval_start,
                end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H,
                impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            )
        }

    oix = np.flatnonzero((ts >= pd.Timestamp(eval_start)) & (ts < pd.Timestamp(eval_end)))
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [
        np.sum(h1_vg_map[fn][prev_ix] * bundle.ret1[oix] - h1_vg_map[fn][prev_ix] * bundle.funding[oix], axis=1)
        for fn in fam_names
    ]
    if len(fam_rets) > 1:
        corr_mat = np.nan_to_num(np.corrcoef(np.stack(fam_rets, axis=0)), nan=0.0)
        offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)]
    else:
        corr_mat = np.ones((1, 1))
        offdiag = np.array([1.0])

    def _compute_dsr_1h(
        all_annual_srs: list[float],
        n_obs: int,
        cand_sr_ann: float,
        *,
        bars_per_year: int = BARS_PER_YEAR_1H,
        n_eff_grid: tuple[int, ...] = (20, 50, 100),
    ) -> dict:
        """Deflated Sharpe Ratio parameterized strictly by 1h bars_per_year=8760 (fixes 2x 4h-ann inflation)."""
        import math as _m
        from statistics import NormalDist as _ND

        ann = _m.sqrt(float(bars_per_year))
        sr_bar = float(cand_sr_ann) / ann
        vals = np.asarray([float(x) / ann for x in all_annual_srs if np.isfinite(x)], dtype=np.float64)
        disp = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.005
        disp = max(disp, 1e-4)
        se = _m.sqrt(1.0 / max(int(n_obs) - 1, 1))
        nd = _ND()
        gamma = 0.5772156649015329
        out = {}
        for ne in n_eff_grid:
            bench = disp * ((1.0 - gamma) * nd.inv_cdf(1.0 - 1.0 / float(ne)) + gamma * nd.inv_cdf(1.0 - 1.0 / (_m.e * float(ne))))
            out[str(ne)] = round(float(nd.cdf((sr_bar - bench) / max(se, 1e-12))), 5)
        return {'per_bar_sr_disp_1h': round(disp, 6), 'bars_per_year': int(bars_per_year), 'dsr_by_n_eff': out}

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_1h'] for k in families_out] + [
        ensembles_out[k]['metrics']['cost1']['sharpe_1h'] for k in ensembles_out
    ]
    dsr_summary = {
        k: _compute_dsr_1h(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_1h'])
        for k in ensembles_out
    }

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    all_tf32_off = bool(all(ckpt_tf32_flags)) if ckpt_tf32_flags else bool(tf32_disabled)
    report = {
        'version': 'rl_crypto_1h_mode_b',
        'device': 'cuda' if uniq_gpus else str(dev),
        'gpu_name': gpu_label,
        'allow_tf32_disabled': all_tf32_off,
        'elapsed_sec': (
            round(sum(float(families_out[k]['elapsed_sec']) for k in families_out), 2)
            if args.assemble_from_ckpts
            else round(time.perf_counter() - t_all, 2)
        ),
        'bars_per_year': BARS_PER_YEAR_1H,
        'purge_bars': PURGE_BARS_1H,
        'fee_rate': DEFAULT_FEE_RATE_1H,
        'impact_coef_1h': DEFAULT_IMPACT_COEF_1H,
        'data_sha256': bundle.data_sha256,
        'symbols': bundle.symbols,
        'odd_dim': int(bundle.X_odd.shape[2]),
        'even_dim': int(bundle.X_even.shape[2]),
        'eval_window': {'start': eval_start, 'end': eval_end, 'bars_1h': int(len(oix))},
        'seeds': list(seeds),
        'base_cvar_shac_cfg': base_cfg.to_dict(),
        'splits': [s.to_dict() for s in splits_use],
        'mode_a_blend_source': mode_a_info,
        'inter_family_return_corr': {
            'families': fam_names,
            'matrix': [[round(float(x), 4) for x in row] for row in corr_mat.tolist()],
            'mean_offdiag_corr': round(float(np.mean(offdiag)), 4),
        },
        'dsr_sensitivity_1h': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print(f'\n=== Mode B Pure 1h RL Scorecard ({eval_start} to {eval_end}, {N} Binance Perps, 8760 bars/yr) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        sp_ja = m['subperiods_6'].get('26JulAug', {}).get('sharpe_1h_1x', 0.0)
        print(
            f'{k:46s} 1x={c1["sharpe_1h"]:+.2f} 2x={c2["sharpe_1h"]:+.2f} 3x={sb["sharpe_1h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x Ret={c1["ann_ret_pct"]:+.1f}% MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} '
            f'TO={c1["ann_turnover_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} exTRX={sb["ex_trx_1x_sr"]:+.2f} '
            f'XRP={sb["xrp_net_pnl_pct"]:+.1f}% pos={sb["pos_coins"]}/{N} Bear={m["bear_sr_1x"]:+.2f} JulAug={sp_ja:+.2f}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()

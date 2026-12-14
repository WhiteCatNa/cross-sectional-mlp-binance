"""Colab CPU Verification & Benchmark Script for Mode B v2.4 (Executed by Opt-16 on Colab — NEVER heavy on Mac!).

Runs three strictly bounded, zero-OOS-tuning audits on frozen `<= 2026-09-01` 1h data:
  1. Pre-2024 `train_2022` init-TO (<20x/yr), off-reb brake (<3%), & exact `0.00e+00` FP32 equivariance audit across
     ALL 5 Mode B v2.4 families (including `H1V24_Fam5_SqueezeDefense_NoCrowd_12h`).
  2. Apples-to-apples native 1h + canonical UTC 4h-compounded Sharpe / HAC lag-6 / exK4h / Top-10-Day / Ex-ETH /
     Ex-TRX / Risk-Share Effective-N / 6-subperiod audit on ALL landed `hourly_1h_v2/` checkpoints (both raw and with
     strictly defensive `max_mult<=1.0` `apply_causal_1h_v24_defensive_overlay`).
  3. Zero-OOS-param strictly convex (`alpha_a + alpha_b <= 1.0`, `max_mult <= 1.0`) MTF 4h+1h defensive blends
     combining landed `ModeB_V2_1h` with `ModeA_4h_Baseline` and any available Opt-02 / Opt-08 strict-C0 1h leaders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    DEFAULT_1H_BUNDLE_PATH,
    HourlyMarketBundle,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    Fast1HCryptoEnv,
    compute_1h_eff_vol_panel,
    compute_causal_1h_market_state_vol_panel,
    compute_causal_ew_mkt_beta_1h_panel,
    compute_causal_row_norm_zca_1h_panel,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.derived_physics_1h import (
    augment_hourly_bundle_with_derived_physics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.eval_1h_v24_metrics import (
    eval_1h_v24_apples_to_apples,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V24_EXTENDED_FAMILIES,
    build_1h_v2_actor,
    build_1h_v2_critic,
    deterministic_rollout_1h_v2_actor,
    probe_1h_v2_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v24_defensive import (
    DefensiveOverlayV24Config,
    MTFDefensiveBlendConfig,
    apply_causal_1h_v24_defensive_overlay,
    blend_mtf_4h_1h_defensive,
)

OPT_DIR = Path(__file__).resolve().parent


def _load_w_from_npz(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for k in ('weights_1h', 'weights', 'val_gated_weights', 'w_a3_full_hybrid'):
            if k in z:
                return np.asarray(z[k], dtype=np.float32)
        raise KeyError(f'No weight array found in {path}: {list(z.keys())}')


def audit_pre2024_init_all5_v24(bundle_full: HourlyMarketBundle) -> dict:
    """Strictly pre-2024 train_2022 init-TO (<20x/yr), off-reb brake (<3%), and 0.00e+00 equivariance across all 5 v2.4 families."""
    ts = bundle_full.timestamps
    tr_idx = np.flatnonzero((ts >= pd.Timestamp('2022-01-01')) & (ts < pd.Timestamp('2022-04-01')))
    t0, t1 = int(tr_idx[0]), int(tr_idx[-1])
    years = float(t1 - t0) / 8760.0
    K = t1 + 2
    b_raw = HourlyMarketBundle(
        timestamps=bundle_full.timestamps[:K],
        symbols=bundle_full.symbols,
        odd_names=bundle_full.odd_names,
        even_names=bundle_full.even_names,
        X_odd=bundle_full.X_odd[:K],
        X_even=bundle_full.X_even[:K],
        ret1=bundle_full.ret1[:K],
        funding=bundle_full.funding[:K],
        vol_ref=bundle_full.vol_ref[:K],
        v6=bundle_full.v6[:K],
        alive=bundle_full.alive[:K],
        cov_shrunk=bundle_full.cov_shrunk[:K],
        btc_idx=bundle_full.btc_idx,
        data_sha256=bundle_full.data_sha256,
    )
    b_aug = augment_hourly_bundle_with_derived_physics(b_raw)
    ec0 = MODE_B_V24_EXTENDED_FAMILIES[0].build_env_cfg()
    p_corr = compute_causal_row_norm_zca_1h_panel(b_raw.ret1, b_raw.alive, window=ec0.corr_window, lam=ec0.corr_lam)
    m_beta = compute_causal_ew_mkt_beta_1h_panel(b_raw.ret1, b_raw.alive, window=ec0.beta_window)
    v_eff_cache: dict[tuple[float, float], np.ndarray] = {}
    m_mkt_cache: dict[int, np.ndarray] = {}

    out = {}
    for fam in MODE_B_V24_EXTENDED_FAMILIES:
        fb = b_aug if fam.use_derived_physics else b_raw
        ec, rc, sc = fam.build_env_cfg(), fam.build_reward_cfg(), fam.build_shac_cfg()
        vk = (float(ec.squeeze_v6_mult), float(ec.vol_floor_rel))
        if vk not in v_eff_cache:
            v_eff_cache[vk] = compute_1h_eff_vol_panel(
                b_raw.vol_ref, b_raw.v6, b_raw.alive,
                squeeze_v6_mult=ec.squeeze_v6_mult, vol_floor_rel=ec.vol_floor_rel, vol_floor=ec.vol_floor,
            )
        mk = max(int(ec.rebalance_bars), 6)
        if mk not in m_mkt_cache:
            m_mkt_cache[mk] = compute_causal_1h_market_state_vol_panel(b_raw, rebalance_bars=mk)
        env = Fast1HCryptoEnv(
            fb, env_cfg=ec, reward_cfg=rc, device='cpu',
            precomputed_v_eff=v_eff_cache[vk], precomputed_p_corr=p_corr,
            precomputed_mkt_beta=m_beta, precomputed_m_mkt=m_mkt_cache[mk],
        )
        torch.manual_seed(2026)
        actor = build_1h_v2_actor(sc, fb.odd_names, fb.even_names, device='cpu')
        critic = build_1h_v2_critic(sc, fb.odd_names, fb.even_names, device='cpu')
        probe = probe_1h_v2_equivariance(actor, critic, device='cpu', n_coins_list=(16,), lambda_cvar=sc.lambda_cvar)
        w_init, info = deterministic_rollout_1h_v2_actor(actor, env, ec, t_start=t0, t_end=t1, cfg=sc)
        dw = np.abs(np.diff(w_init, axis=0, prepend=0.0)).sum(axis=1)
        ann_to = float(dw.sum() / years)
        ac168 = float(np.sum(w_init[:-168] * w_init[168:]) / max(np.sum(w_init[:-168] ** 2), 1e-12))
        gross = float(np.mean(np.sum(np.abs(w_init), axis=1)))
        out[fam.name] = {
            'dim': f'{fb.X_odd.shape[2]}o/{fb.X_even.shape[2]}e',
            'init_to_ann': round(ann_to, 2),
            'init_to_lt_20': bool(ann_to < 20.0),
            'w_ac_168h': round(ac168, 3),
            'init_gross': round(gross, 3),
            'off_reb_brake_frac': round(float(info['off_reb_brake_bar_frac']), 5),
            'exact_fp32_zero': bool(probe['exact_fp32_zero']),
            'perm_max_err': float(probe['perm_max_err']),
        }
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Opt-01 Colab CPU Benchmark: Mode B v2.4 Defensive + UTC 4h Audit')
    parser.add_argument('--bundle-path', type=Path, default=DEFAULT_1H_BUNDLE_PATH)
    parser.add_argument('--ckpt-dir', type=Path, default=NEXT_CKPT_ROOT / 'hourly_1h_v2')
    parser.add_argument('--out-json', type=Path, default=OPT_DIR / 'colab_v24_defensive_audit.json')
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    bundle = load_hourly_bundle(args.bundle_path)
    ov_cfg = DefensiveOverlayV24Config()

    report: dict = {
        'version': 'opt01_colab_v24_defensive_audit_v1',
        'data_sha256': bundle.data_sha256,
        'overlay_cfg': ov_cfg.to_dict(),
        'pre2024_train2022_v24_all5_init_audit': audit_pre2024_init_all5_v24(bundle),
        'landed_v2_checkpoints_raw_vs_v24def': {},
        'mtf_defensive_blends': {},
    }

    cdir = Path(args.ckpt_dir)
    loaded_map: dict[str, np.ndarray] = {}
    if cdir.is_dir():
        for p in sorted(cdir.glob('*_oos.npz')):
            w = _load_w_from_npz(p)
            if w.shape != bundle.ret1.shape:
                continue
            loaded_map[p.stem] = w
            w_def, diag = apply_causal_1h_v24_defensive_overlay(bundle, w, ov_cfg)
            ov_cfg_lock = DefensiveOverlayV24Config(prefund_lock_hr7=True)
            w_def_lock, diag_lock = apply_causal_1h_v24_defensive_overlay(bundle, w, ov_cfg_lock)
            report['landed_v2_checkpoints_raw_vs_v24def'][p.stem] = {
                'raw': eval_1h_v24_apples_to_apples(bundle, w),
                'v24_defensive': eval_1h_v24_apples_to_apples(bundle, w_def),
                'overlay_diag': diag,
                'v24_defensive_prefund_locked': eval_1h_v24_apples_to_apples(bundle, w_def_lock),
                'overlay_diag_prefund_locked': diag_lock,
            }

    # Strictly convex (`max_mult <= 1.0`, zero OOS tuning) MTF 4h+1h defensive blends
    mb_key = 'ModeB_V2_1h_WtEns_24S_CausalInvCorrDD_oos'
    if mb_key in loaded_map:
        w_mb = loaded_map[mb_key]
        sleeves_a: list[tuple[str, Path]] = []
        p_ma = cdir / 'ModeA_4h_Baseline_1hEval_oos.npz'
        if p_ma.is_file():
            sleeves_a.append(('ModeA_4h_Baseline', p_ma))
        p_opt02 = OPT_DIR.parent / 'agent02_mode_a_v2' / 'candidates' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_mode_a_v2_strict_c0_1h_oos.npz'
        if p_opt02.is_file():
            sleeves_a.append(('Opt02_ModeAv2_StrictC0_Bal8p5', p_opt02))
        p_opt08 = OPT_DIR.parent / 'agent08_execution_stress' / 'candidates_r7_final' / 'OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg__Inst_v22_AdapTWAP_POV100.npz'
        if p_opt08.is_file():
            sleeves_a.append(('Opt08_OrthoMeta_Inst_AdapTWAP', p_opt08))

        for sname, spath in sleeves_a:
            w_a = _load_w_from_npz(spath)
            if w_a.shape != bundle.ret1.shape:
                continue
            for b_label, b_cfg in [
                ('RB75_25_DDTilt18', MTFDefensiveBlendConfig(risk_budget_a=0.75, risk_budget_b=0.25, dd_tilt_k=18.0)),
                ('RB80_20_DDTilt18', MTFDefensiveBlendConfig(risk_budget_a=0.80, risk_budget_b=0.20, dd_tilt_k=18.0)),
            ]:
                w_mtf, b_diag = blend_mtf_4h_1h_defensive(bundle, w_a, w_mb, b_cfg, ov_cfg)
                report['mtf_defensive_blends'][f'{sname}__Plus__ModeBV2__{b_label}'] = {
                    'blend_cfg': b_cfg.to_dict(),
                    'blend_diag': b_diag,
                    'metrics': eval_1h_v24_apples_to_apples(bundle, w_mtf),
                }

    report['elapsed_sec'] = round(time.perf_counter() - t0, 2)
    atomic_json_write(args.out_json, report)
    sha = hashlib.sha256(Path(args.out_json).read_bytes()).hexdigest()
    Path(args.out_json).with_suffix('.json.sha256').write_text(f'{sha}  {Path(args.out_json).name}\n', encoding='utf-8')
    print(f'Completed colab_eval_v24_defensive.py in {report["elapsed_sec"]:.1f}s -> {args.out_json}')
    return report


if __name__ == '__main__':
    main()

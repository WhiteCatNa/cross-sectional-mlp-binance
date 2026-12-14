"""Pure Colab CLI GPU Launcher for Zero-Retuning Blind Out-of-Time + Unseen-16 Audit on warm Colab GPUs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, PKG_DIR
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit import (
    U16_FORWARD_BUNDLE_PATH,
    UNSEEN16_BUNDLE_PATH,
)
from roles.rsi_20261115.rl_crypto_next.colab_launcher import (
    ROOT,
    RSI_DIR,
    _download_with_retries,
    _exec_with_retries,
    _file_lock,
    _upload_with_retries,
    build_compact_bundle_npz,
    run_remote_detached_and_poll,
    upload_file_chunked,
)


def pack_blind_upload(
    *,
    include_frozen_bundles: bool = True,
    include_blind_bundles: bool = True,
) -> Path:
    """Process-safe complete dependency + compact bundle tarball for Blind OOS Colab GPU execution."""
    tag = (
        'full' if (include_frozen_bundles and include_blind_bundles)
        else ('blind_only' if include_blind_bundles else 'code_only')
    )
    out_tar = Path(f'/tmp/rl_crypto_blind_oos_{tag}_upload.tar.gz')
    b60 = BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz'
    b16 = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz'
    b_fwd = U16_FORWARD_BUNDLE_PATH
    b_un = UNSEEN16_BUNDLE_PATH

    if include_frozen_bundles:
        for p in (b60, b16):
            if not p.is_file():
                raise FileNotFoundError(f'Missing frozen bundle: {p}')
    if include_blind_bundles:
        for p in (b_fwd, b_un):
            if not p.is_file():
                raise FileNotFoundError(f'Missing blind bundle: {p} (run build_blind_bundles.py first)')

    with _file_lock(Path('/tmp/colab_blind_pack.lock')):
        tmp_tar = out_tar.with_name(f'.{out_tar.name}.tmp.{os.getpid()}')
        try:
            with TemporaryDirectory(prefix='blind_pack_') as td:
                td_p = Path(td)
                with tarfile.open(tmp_tar, 'w:gz') as tf:
                    # Full root + protocol + RSI + multi_asset + rl_crypto_next (incl. blind_oos_audit) closure
                    for py_f in sorted(ROOT.glob('*.py')):
                        tf.add(py_f, arcname=py_f.name)
                    proto_f = ROOT / 'docs' / 'tft_ablation_20261108' / 'protocol.json'
                    if proto_f.is_file():
                        tf.add(proto_f, arcname='docs/tft_ablation_20261108/protocol.json')
                    roles_init = ROOT / 'roles' / '__init__.py'
                    if roles_init.is_file():
                        tf.add(roles_init, arcname='roles/__init__.py')
                    for sub_py in sorted(RSI_DIR.glob('*.py')):
                        tf.add(sub_py, arcname=f'roles/rsi_20261115/{sub_py.name}')
                    ma_dir = RSI_DIR / 'multi_asset'
                    if ma_dir.is_dir():
                        for p in sorted(ma_dir.glob('*.py')):
                            tf.add(p, arcname=f'roles/rsi_20261115/multi_asset/{p.name}')
                    for p in sorted(PKG_DIR.rglob('*.py')):
                        tf.add(p, arcname=str(p.relative_to(ROOT)))

                    if include_frozen_bundles:
                        c60 = td_p / 'u60_binance_4h_bundle.npz'
                        c16 = td_p / 'u16_binance_4h_bundle.npz'
                        build_compact_bundle_npz(b60, c60, drop_cov=True)
                        build_compact_bundle_npz(b16, c16, drop_cov=True)
                        tf.add(c60, arcname='checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle.npz')
                        tf.add(c16, arcname='checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz')

                    if include_blind_bundles:
                        cfwd = td_p / 'u16_4h_blind_forward_202612.npz'
                        cun = td_p / 'unseen16_4h_blind_bundle.npz'
                        build_compact_bundle_npz(b_fwd, cfwd, drop_cov=True)
                        build_compact_bundle_npz(b_un, cun, drop_cov=True)
                        tf.add(cfwd, arcname='checkpoints/rl_crypto_next/blind_oos_audit/u16_4h_blind_forward_202612.npz')
                        tf.add(cun, arcname='checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz')
            os.replace(tmp_tar, out_tar)
        finally:
            tmp_tar.unlink(missing_ok=True)
    print(f'[Colab Blind Pack] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def build_remote_blind_script(
    *,
    up_tar_name: str,
    out_tar_name: str = 'rl_crypto_blind_oos_outputs.tar.gz',
    out_json_rel: str = 'roles/rsi_20261115/runs/rl_crypto_blind_oos_audit_results.json',
    gpu_workers: int = 4,
    skip_wf_unseen: bool = False,
) -> str:
    """Return remote Colab entrypoint Python source (wrapped in `if __name__ == '__main__'` for mp spawn)."""
    extra_flag = "\n        '--skip-wf-unseen'," if skip_wf_unseen else ''
    return f"""import glob, os, shutil, sys, tarfile, time
from pathlib import Path


def _run_main() -> None:
    t0 = time.perf_counter()
    work = Path('/content/rl_work')
    work.mkdir(parents=True, exist_ok=True)
    tar_path = Path('/content/{up_tar_name}')
    parts = sorted(glob.glob(str(tar_path) + '.part_*'))
    if parts:
        with open(tar_path, 'wb') as out_f:
            for part in parts:
                with open(part, 'rb') as pf:
                    out_f.write(pf.read())
                os.remove(part)
    with tarfile.open(tar_path, 'r:gz') as tf:
        tf.extractall(work)

    # Allow reusing existing warm /content/u60 & /content/u16 bundles when --reuse-frozen-bundles is used
    bdir = work / 'checkpoints/rl_crypto_next/bundles'
    bdir.mkdir(parents=True, exist_ok=True)
    for bname in ('u60_binance_4h_bundle.npz', 'u16_binance_4h_bundle.npz'):
        dst = bdir / bname
        if not dst.is_file():
            for cand in (Path('/content') / bname, Path('/content/rl_work/checkpoints/rl_crypto_next/bundles') / bname):
                if cand.is_file():
                    shutil.copy2(cand, dst)
                    break

    os.chdir(work)
    sys.path.insert(0, str(work))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['PYTHONUNBUFFERED'] = '1'

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(
        f'[Remote Colab Blind OOS] extract={{time.perf_counter()-t0:.1f}}s | torch={{torch.__version__}} '
        f'| cuda={{torch.cuda.is_available()}} | gpu={{gpu_name}} | tf32_disabled={{tf32_off}}',
        flush=True,
    )
    assert torch.cuda.is_available() and tf32_off, 'CUDA GPU with allow_tf32=False required!'

    from roles.rsi_20261115.rl_crypto_next.blind_oos_audit.run_blind_oos_gpu import main as blind_main
    blind_main([
        '--device', 'cuda',
        '--gpu-workers', '{int(gpu_workers)}',{extra_flag}
        '--bundle-dir', str(bdir),
        '--u16-fwd-bundle', str(work / 'checkpoints/rl_crypto_next/blind_oos_audit/u16_4h_blind_forward_202612.npz'),
        '--unseen16-bundle', str(work / 'checkpoints/rl_crypto_next/blind_oos_audit/unseen16_4h_blind_bundle.npz'),
        '--ckpt-dir', str(work / 'checkpoints/rl_crypto_next/blind_oos_audit'),
        '--out-json', str(work / '{out_json_rel}'),
    ])

    out_tar = Path('/content/{out_tar_name}')
    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in [
            '{out_json_rel}',
            '{out_json_rel}.sha256',
        ]:
            p = work / rel
            if p.exists():
                tf.add(p, arcname=rel)
        cdir = work / 'checkpoints/rl_crypto_next/blind_oos_audit'
        if cdir.is_dir():
            for npz in sorted(cdir.glob('*_oos.npz')):
                tf.add(npz, arcname=f'checkpoints/rl_crypto_next/blind_oos_audit/{{npz.name}}')
    print(f'[Remote Colab ALL DONE] (Blind OOS) archive={{out_tar}} ({{out_tar.stat().st_size/1e6:.2f}} MB)', flush=True)


if __name__ == '__main__':
    _run_main()
"""


def run_blind_oos_on_colab(
    *,
    session: str = 'rl-gpu-1',
    reuse_frozen_bundles: bool = False,
    reuse_all_bundles: bool = False,
    skip_repack: bool = False,
    skip_wf_unseen: bool = False,
    gpu_workers: int = 4,
    chunk_mb: int = 5,
) -> dict:
    inc_frozen = not (reuse_frozen_bundles or reuse_all_bundles)
    inc_blind = not reuse_all_bundles
    tag = 'full' if (inc_frozen and inc_blind) else ('blind_only' if inc_blind else 'code_only')
    expected_tar = Path(f'/tmp/rl_crypto_blind_oos_{tag}_upload.tar.gz')
    up_tar = (
        expected_tar
        if (skip_repack and expected_tar.is_file())
        else pack_blind_upload(include_frozen_bundles=inc_frozen, include_blind_bundles=inc_blind)
    )
    out_tar_name = 'rl_crypto_blind_oos_outputs.tar.gz'
    out_json_rel = 'roles/rsi_20261115/runs/rl_crypto_blind_oos_audit_results.json'

    remote_py = Path('/tmp/rl_crypto_blind_oos_remote_exec.py')
    remote_py.write_text(
        build_remote_blind_script(
            up_tar_name=up_tar.name,
            out_tar_name=out_tar_name,
            out_json_rel=out_json_rel,
            gpu_workers=gpu_workers,
            skip_wf_unseen=skip_wf_unseen,
        ),
        encoding='utf-8',
    )

    probe_py = Path(f'/tmp/colab_probe_blind_{session}_{os.getpid()}.py')
    probe_py.write_text(
        "import torch; print('COLAB_BLIND_OK', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n",
        encoding='utf-8',
    )
    try:
        _exec_with_retries(session, probe_py, timeout=45, retries=4)
    finally:
        probe_py.unlink(missing_ok=True)

    upload_file_chunked(session, up_tar, f'/content/{up_tar.name}', chunk_mb=chunk_mb)
    _upload_with_retries(session, remote_py, f'/content/{remote_py.name}', retries=7)
    print(f'[Colab:{session}] Launching detached Blind OOS + Unseen-16 GPU audit...', flush=True)
    run_remote_detached_and_poll(session, 102, f'/content/{remote_py.name}', poll_sec=20, log_tag='blind_oos')

    local_out_tar = Path(f'/tmp/{out_tar_name}')
    _download_with_retries(session, f'/content/{out_tar_name}', local_out_tar, retries=7, verify_targz=True)
    with tarfile.open(local_out_tar, 'r:gz') as tf:
        tf.extractall(ROOT)

    res_p = ROOT / out_json_rel
    rep = json.loads(res_p.read_text(encoding='utf-8'))
    sha = hashlib.sha256(res_p.read_bytes()).hexdigest()
    assert rep.get('allow_tf32_disabled') is True, 'TF32 must be disabled in Blind OOS report!'
    assert rep.get('equivariance_probe', {}).get('exact_fp32_zero') is True, 'Exact 0.00e+00 FP32 equivariance failed!'
    print(
        f'[Colab Blind Audit OK] session={session} | gpu={rep.get("gpu_name")} '
        f'| sha256={sha[:16]}... | elapsed={rep.get("elapsed_sec")}s',
        flush=True,
    )
    return {'session': session, 'out_json': str(res_p), 'sha256': sha}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Colab CLI GPU Launcher for Blind OOS + Unseen-16 Audit')
    parser.add_argument('--session', type=str, default='rl-gpu-1')
    parser.add_argument('--reuse-frozen-bundles', action='store_true')
    parser.add_argument('--reuse-all-bundles', action='store_true')
    parser.add_argument('--skip-repack', action='store_true')
    parser.add_argument('--skip-wf-unseen', action='store_true')
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--chunk-mb', type=int, default=5)
    args = parser.parse_args(argv)
    run_blind_oos_on_colab(
        session=args.session,
        reuse_frozen_bundles=args.reuse_frozen_bundles,
        reuse_all_bundles=args.reuse_all_bundles,
        skip_repack=args.skip_repack,
        skip_wf_unseen=args.skip_wf_unseen,
        gpu_workers=args.gpu_workers,
        chunk_mb=args.chunk_mb,
    )


if __name__ == '__main__':
    main()

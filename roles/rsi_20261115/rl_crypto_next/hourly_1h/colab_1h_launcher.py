"""Pure Colab CLI GPU Launcher for 1h Mode-B RL Training on warm Colab GPU sessions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT, PKG_DIR
from roles.rsi_20261115.rl_crypto_next.colab_launcher import (
    COLAB_BIN,
    ROOT,
    RSI_DIR,
    _colab_env,
    _download_with_retries,
    _exec_with_retries,
    _file_lock,
    _upload_with_retries,
    run_remote_detached_and_poll,
    upload_file_chunked,
)


def pack_1h_upload(include_bundle: bool = True) -> Path:
    """Thread/process-safe complete dependency tarball for 1h Mode-B Colab execution."""
    out_tar = Path('/tmp/rl_crypto_1h_upload.tar.gz' if include_bundle else '/tmp/rl_crypto_1h_code_only.tar.gz')
    b1h = NEXT_CKPT_ROOT / 'hourly_1h' / 'u16_binance_1h_bundle.npz'
    if include_bundle and not b1h.is_file():
        raise FileNotFoundError(f'Missing 1h bundle: {b1h}')
    with _file_lock(Path('/tmp/colab_1h_pack.lock')):
        tmp_tar = out_tar.with_name(f'.{out_tar.name}.tmp.{os.getpid()}')
        try:
            with tarfile.open(tmp_tar, 'w:gz') as tf:
                # Full root + protocol + RSI + multi_asset + rl_crypto_next (incl. hourly_1h) closure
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
                if include_bundle:
                    tf.add(b1h, arcname='checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz')
            os.replace(tmp_tar, out_tar)
        finally:
            tmp_tar.unlink(missing_ok=True)
    print(f'[Colab 1H Pack] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def run_1h_on_colab(
    *,
    session: str = 'rl-gpu-1',
    only_family: int | None = None,
    reuse_bundle: bool = False,
    skip_repack: bool = False,
    gpu_workers: int = 4,
    chunk_mb: int = 5,
) -> dict:
    expected_tar = Path('/tmp/rl_crypto_1h_code_only.tar.gz' if reuse_bundle else '/tmp/rl_crypto_1h_upload.tar.gz')
    up_tar = expected_tar if (skip_repack and expected_tar.is_file()) else pack_1h_upload(include_bundle=not reuse_bundle)
    tag = f'f{only_family}' if only_family is not None else 'all'
    out_tar_name = f'rl_crypto_1h_{tag}_outputs.tar.gz'
    out_json_rel = (
        f'roles/rsi_20261115/runs/rl_crypto_1h_mode_b_fam{only_family}_results.json'
        if only_family is not None
        else 'roles/rsi_20261115/runs/rl_crypto_1h_mode_b_results.json'
    )
    fam_args = f"\n        '--only-family', '{only_family}'," if only_family is not None else ''
    remote_py = Path(f'/tmp/rl_crypto_1h_{tag}_remote_exec.py')
    remote_py.write_text(
        f"""import glob, os, sys, tarfile, time
from pathlib import Path


def _run_main() -> None:
    t0 = time.perf_counter()
    work = Path('/content/rl_work')
    work.mkdir(parents=True, exist_ok=True)
    tar_path = Path('/content/{up_tar.name}')
    parts = sorted(glob.glob(str(tar_path) + '.part_*'))
    if parts:
        with open(tar_path, 'wb') as out_f:
            for part in parts:
                with open(part, 'rb') as pf:
                    out_f.write(pf.read())
                os.remove(part)
    with tarfile.open(tar_path, 'r:gz') as tf:
        tf.extractall(work)
    os.chdir(work)
    sys.path.insert(0, str(work))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['PYTHONUNBUFFERED'] = '1'
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'[Remote Colab 1H] extract={{time.perf_counter()-t0:.1f}}s | torch={{torch.__version__}} | cuda={{torch.cuda.is_available()}} | gpu={{gpu_name}} | tf32_disabled={{tf32_off}}', flush=True)
    assert torch.cuda.is_available() and tf32_off
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.train_1h_gpu import main as train_main
    train_main([
        '--device', 'cuda',
        '--gpu-workers', '{int(gpu_workers)}',{fam_args}
        '--bundle-path', str(work / 'checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz'),
        '--ckpt-dir', str(work / 'checkpoints/rl_crypto_next/hourly_1h'),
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
        cdir = work / 'checkpoints/rl_crypto_next/hourly_1h'
        if cdir.is_dir():
            for pat in ('H1_*_oos.npz', 'ModeB_1h_*_oos.npz', 'MTF_*_oos.npz'):
                for npz in sorted(cdir.glob(pat)):
                    tf.add(npz, arcname=f'checkpoints/rl_crypto_next/hourly_1h/{{npz.name}}')
    print(f'[Remote Colab ALL DONE] archive={{out_tar}} ({{out_tar.stat().st_size/1e6:.2f}} MB)', flush=True)


if __name__ == '__main__':
    _run_main()
""",
        encoding='utf-8',
    )

    probe_py = Path(f'/tmp/colab_probe_1h_{session}_{os.getpid()}.py')
    probe_py.write_text("import torch; print('COLAB_1H_OK', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n", encoding='utf-8')
    try:
        _exec_with_retries(session, probe_py, timeout=45, retries=4)
    finally:
        probe_py.unlink(missing_ok=True)

    upload_file_chunked(session, up_tar, f'/content/{up_tar.name}', chunk_mb=chunk_mb)
    _upload_with_retries(session, remote_py, f'/content/{remote_py.name}', retries=7)
    print(f'[Colab:{session}] Launching detached 1H Mode-B ({tag}) GPU training...', flush=True)
    run_remote_detached_and_poll(session, 101, f'/content/{remote_py.name}', poll_sec=20, log_tag=f'1h_{tag}')

    local_out_tar = Path(f'/tmp/{out_tar_name}')
    _download_with_retries(session, f'/content/{out_tar_name}', local_out_tar, retries=7, verify_targz=True)
    with tarfile.open(local_out_tar, 'r:gz') as tf:
        tf.extractall(ROOT)
    res_p = ROOT / out_json_rel
    rep = json.loads(res_p.read_text(encoding='utf-8'))
    sha = hashlib.sha256(res_p.read_bytes()).hexdigest()
    assert rep.get('allow_tf32_disabled') is True, 'TF32 must be disabled in 1H Mode-B report!'
    print(f'[Colab 1H Audit OK] session={session} | gpu={rep.get("gpu_name")} | sha256={sha[:16]}... | fams={len(rep.get("families", {}))}', flush=True)
    return {'session': session, 'tag': tag, 'out_json': str(res_p), 'sha256': sha}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Colab GPU Launcher for 1H Mode-B RL')
    parser.add_argument('--session', type=str, default='rl-gpu-1')
    parser.add_argument('--only-family', type=int, default=None)
    parser.add_argument('--reuse-bundle', action='store_true')
    parser.add_argument('--skip-repack', action='store_true')
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--chunk-mb', type=int, default=5)
    args = parser.parse_args(argv)
    run_1h_on_colab(
        session=args.session,
        only_family=args.only_family,
        reuse_bundle=args.reuse_bundle,
        skip_repack=args.skip_repack,
        gpu_workers=args.gpu_workers,
        chunk_mb=args.chunk_mb,
    )


if __name__ == '__main__':
    main()

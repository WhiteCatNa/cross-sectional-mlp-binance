"""Automated Colab CLI Package, Upload, GPU Training, Download, Audit & Cleanup Helper for V9–V16."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from roles.rsi_20261115 import ROOT, RSI_DIR
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR, PKG_DIR

COLAB_BIN = Path('/Users/jiangzhiwei/.local/bin/colab')
COLAB_PYTHON = Path('/Users/jiangzhiwei/.local/share/uv/tools/google-colab-cli/bin/python')
_SESSION_LINE_RE = re.compile(r'^\[([^\]]+)\]\s+((?:gpu|cpu|tpu)-[A-Za-z0-9_-]+)\s+\|', re.M)
_ENDPOINT_RE = re.compile(r'\]\s+((?:gpu|cpu|tpu)-[A-Za-z0-9_-]+)\s+\|')


@contextlib.contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _jittered_delay(attempt: int, *, base: float = 2.5, cap: float = 45.0) -> float:
    return min(cap, base * (2 ** max(0, attempt - 1))) * random.uniform(0.75, 1.25)


def _is_permanent_colab_error(text: str) -> bool:
    low = (text or '').lower()
    return any(
        tok in low
        for tok in (
            '401 unauthorized',
            '404 not found',
            'not found in local',
            'no active session named',
            'session not found',
            '412 precondition',
        )
    )


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault('COLAB_CLI_REQUEST_TIMEOUT', '90')
    env.setdefault('COLAB_CLI_ASSIGN_RETRIES', '1')
    return env


def build_compact_bundle_npz(src_npz: Path, dst_npz: Path, *, drop_cov: bool = True) -> None:
    """Create a compact compressed bundle omitting `cov_shrunk` (reconstructed on Colab cleanly)."""
    with np.load(src_npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if not (drop_cov and k == 'cov_shrunk')}
    tmp_path = dst_npz.with_name(f'.{dst_npz.name}.tmp.{os.getpid()}')
    try:
        with tmp_path.open('wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp_path, dst_npz)
    finally:
        tmp_path.unlink(missing_ok=True)


DEFAULT_BROWSER_UPLOADS = Path(
    '/Users/jiangzhiwei/.gemini/antigravity/brain/9cff7981-919b-416e-a290-6e395de91f2b/browser_sandbox/uploads'
)


def package_code_only_tar(
    out_tar: Path,
    *,
    gen: int = 10,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    include_prior_ckpts: bool = True,
) -> Path:
    """Bundle code, optional frozen prior checkpoints, and `run_v{gen}_colab.py` (no bulky bundles)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    prior_gens = tuple(f'v{g}' for g in range(7, int(gen))) if include_prior_ckpts else ()
    runner_code = build_colab_split_runner_script(gen)
    with _file_lock(Path('/tmp/colab_pack.lock')):
        tmp_tar = out_tar.with_name(f'.{out_tar.name}.tmp.{os.getpid()}')
        try:
            with TemporaryDirectory() as td:
                runner_p = Path(td) / f'run_v{gen}_colab.py'
                runner_p.write_text(runner_code.strip() + '\n', encoding='utf-8')
                with tarfile.open(tmp_tar, 'w:gz') as tf:
                    tf.add(runner_p, arcname=f'run_v{gen}_colab.py')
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
                    for folder_name in ('multi_asset', 'rl_crypto_next'):
                        fdir = RSI_DIR / folder_name
                        if fdir.is_dir():
                            for p in sorted(fdir.glob('*.py')):
                                tf.add(p, arcname=f'roles/rsi_20261115/{folder_name}/{p.name}')

                    for gen_name in prior_gens:
                        gdir = ckpt_root / gen_name
                        if gdir.is_dir():
                            for npz_p in sorted(gdir.glob('*_oos.npz')):
                                tf.add(npz_p, arcname=f'checkpoints/rl_crypto_next/{gen_name}/{npz_p.name}')
            os.replace(tmp_tar, out_tar)
        finally:
            tmp_tar.unlink(missing_ok=True)
    print(f'[Colab Code Pack V{gen}] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def _extra_ckpt_flags_for_gen(gen: int) -> str:
    return ''.join(
        f"\n    '--v{g}-ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v{g}'),"
        for g in range(9, int(gen))
    )


def build_colab_split_runner_script(gen: int = 10) -> str:
    extra_ckpt_flags = _extra_ckpt_flags_for_gen(gen)
    return f"""import os, sys, tarfile, time
from pathlib import Path

t0 = time.perf_counter()
work = Path('/content/rl_work')
os.chdir(work)
sys.path.insert(0, str(work))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'

import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
print(f'[Remote Colab V{gen}] torch={{torch.__version__}} | cuda={{torch.cuda.is_available()}} | gpu={{gpu_name}} | tf32_disabled={{tf32_off}}', flush=True)
assert torch.cuda.is_available(), 'Colab CUDA GPU required!'
assert tf32_off, 'TF32 must be disabled for exact FP32 equivariance!'

from roles.rsi_20261115.rl_crypto_next.train_v{gen}_gpu import main as train_main
train_main([
    '--device', 'cuda',
    '--ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v{gen}'),
    '--v7-ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v7'),
    '--v8-ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v8'),{extra_ckpt_flags}
    '--bundle-dir', '/content',
    '--out-json', str(work / 'roles/rsi_20261115/runs/rl_crypto_v{gen}_results.json'),
])

out_tar = Path('/content/rl_crypto_v{gen}_outputs.tar.gz')
with tarfile.open(out_tar, 'w:gz') as tf:
    for rel in [
        'roles/rsi_20261115/runs/rl_crypto_v{gen}_results.json',
        'roles/rsi_20261115/runs/rl_crypto_v{gen}_results.json.sha256',
        'checkpoints/rl_crypto_next/v{gen}',
    ]:
        p = work / rel
        if p.exists():
            tf.add(p, arcname=rel)
print(f'[Remote Colab ALL DONE] archive={{out_tar}} ({{out_tar.stat().st_size / 1e6:.2f}} MB)', flush=True)
"""


def prepare_browser_split_uploads(
    *,
    gen: int = 10,
    include_bundles: bool = True,
    upload_dir: Path = DEFAULT_BROWSER_UPLOADS,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
) -> dict[str, Path]:
    """Prepare clean split files under `browser_sandbox/uploads/` for Colab Web UI upload."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    if include_bundles:
        b60_cache = Path('/tmp/u60_compact_binance_4h_bundle.npz')
        b16_cache = Path('/tmp/u16_compact_binance_4h_bundle.npz')
        if not b60_cache.is_file():
            build_compact_bundle_npz(bundle_dir / 'u60_binance_4h_bundle.npz', b60_cache, drop_cov=True)
        if not b16_cache.is_file():
            build_compact_bundle_npz(bundle_dir / 'u16_binance_4h_bundle.npz', b16_cache, drop_cov=True)
        import shutil
        dst60 = upload_dir / 'u60_binance_4h_bundle.npz'
        dst16 = upload_dir / 'u16_binance_4h_bundle.npz'
        shutil.copy2(b60_cache, dst60)
        shutil.copy2(b16_cache, dst16)
        staged['u60'] = dst60
        staged['u16'] = dst16

    code_tar = upload_dir / f'rl_crypto_v{gen}_code.tar.gz'
    package_code_only_tar(code_tar, gen=gen)
    staged['code'] = code_tar
    for k, p in staged.items():
        print(f'[Browser Upload Staged] {k}: {p.name} ({p.stat().st_size / 1e6:.2f} MB)', flush=True)
    return staged


def _list_server_sessions(*, retries: int = 5) -> dict[str, str]:
    """Return `{endpoint: session_name}` from `colab sessions` with retries (raises on persistent failure)."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = subprocess.run(
                [str(COLAB_BIN), 'sessions'],
                capture_output=True,
                text=True,
                check=True,
                timeout=35,
                env=_colab_env(),
            )
            txt = (p.stdout or '') + '\n' + (p.stderr or '')
            return {ep: name.strip() for name, ep in _SESSION_LINE_RE.findall(txt)}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            if attempt < retries:
                time.sleep(_jittered_delay(attempt, base=2.0, cap=20.0))
    assert last_err is not None
    raise last_err


def _list_server_endpoints() -> set[str]:
    return set(_list_server_sessions())


def _unassign_endpoint(endpoint: str) -> None:
    if not COLAB_PYTHON.is_file():
        return
    for attempt in range(1, 4):
        p = subprocess.run(
            [
                str(COLAB_PYTHON),
                '-c',
                f'from colab_cli.common import state; state.client.unassign({endpoint!r})',
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=35,
            env=_colab_env(),
        )
        if p.returncode == 0:
            return
        time.sleep(_jittered_delay(attempt, base=2.0, cap=12.0))


def _ensure_compact_bundles(bundle_dir: Path = BUNDLE_CACHE_DIR) -> tuple[Path, Path]:
    b60_cache = Path('/tmp/u60_compact_binance_4h_bundle.npz')
    b16_cache = Path('/tmp/u16_compact_binance_4h_bundle.npz')
    with _file_lock(Path('/tmp/colab_pack.lock')):
        if not b60_cache.is_file():
            build_compact_bundle_npz(bundle_dir / 'u60_binance_4h_bundle.npz', b60_cache, drop_cov=True)
        if not b16_cache.is_file():
            build_compact_bundle_npz(bundle_dir / 'u16_binance_4h_bundle.npz', b16_cache, drop_cov=True)
    return b60_cache, b16_cache


def package_colab_upload(
    out_tar: Path,
    *,
    gen: int = 10,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> Path:
    """Bundle code, compact 60/16 bundles (drop_cov=True), and frozen prior checkpoints into a tar.gz."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    prior_gens = tuple(f'v{g}' for g in range(7, int(gen)))
    compact_60, compact_16 = _ensure_compact_bundles(bundle_dir)

    with _file_lock(Path('/tmp/colab_pack.lock')):
        tmp_tar = out_tar.with_name(f'.{out_tar.name}.tmp.{os.getpid()}')
        try:
            with tarfile.open(tmp_tar, 'w:gz') as tf:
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
                for folder_name in ('multi_asset', 'rl_crypto_next'):
                    fdir = RSI_DIR / folder_name
                    if fdir.is_dir():
                        for p in sorted(fdir.glob('*.py')):
                            tf.add(p, arcname=f'roles/rsi_20261115/{folder_name}/{p.name}')

                tf.add(compact_60, arcname='checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle.npz')
                tf.add(compact_16, arcname='checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz')

                for gen_name in prior_gens:
                    gdir = ckpt_root / gen_name
                    if gdir.is_dir():
                        for npz_p in sorted(gdir.glob('*_oos.npz')):
                            tf.add(npz_p, arcname=f'checkpoints/rl_crypto_next/{gen_name}/{npz_p.name}')
            os.replace(tmp_tar, out_tar)
        finally:
            tmp_tar.unlink(missing_ok=True)

    print(f'[Colab Pack V{gen}] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def _upload_with_retries(
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    retries: int = 7,
    timeout: float = 180.0,
) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = subprocess.run(
                [str(COLAB_BIN), 'upload', '-s', session, str(local_path), remote_path],
                capture_output=True,
                text=True,
                check=True,
                timeout=timeout,
                env=_colab_env(),
            )
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            err_txt = getattr(e, 'stderr', '') or getattr(e, 'stdout', '') or str(e)
            if _is_permanent_colab_error(str(err_txt)):
                raise
            wait_s = _jittered_delay(attempt, base=3.0, cap=40.0)
            print(
                f'[Colab Upload Retry {attempt}/{retries}] {local_path.name} failed ({type(e).__name__}); '
                f'sleeping {wait_s:.1f}s...',
                flush=True,
            )
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _download_with_retries(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    retries: int = 7,
    timeout: float = 180.0,
    verify_targz: bool = False,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_name(f'.{local_path.name}.tmp.{os.getpid()}')
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            tmp.unlink(missing_ok=True)
            subprocess.run(
                [str(COLAB_BIN), 'download', '-s', session, remote_path, str(tmp)],
                capture_output=True,
                text=True,
                check=True,
                timeout=timeout,
                env=_colab_env(),
            )
            if verify_targz:
                with tarfile.open(tmp, 'r:gz') as tf:
                    tf.getmembers()
            os.replace(tmp, local_path)
            return
        except Exception as e:
            tmp.unlink(missing_ok=True)
            last_err = e
            err_txt = getattr(e, 'stderr', '') or getattr(e, 'stdout', '') or str(e)
            if _is_permanent_colab_error(str(err_txt)):
                raise
            wait_s = _jittered_delay(attempt, base=3.0, cap=45.0)
            print(
                f'[Colab Download Retry {attempt}/{retries}] {remote_path} failed ({type(e).__name__}); '
                f'sleeping {wait_s:.1f}s...',
                flush=True,
            )
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = 5,
    retries: int = 7,
) -> list[str]:
    """Upload large files in small chunks after cleaning stale remote parts so proxy links never corrupt archives."""
    size = local_path.stat().st_size
    chunk_bytes = int(chunk_mb) * 1024 * 1024
    # Clean any stale parts from a prior interrupted upload on this session.
    clean_py = Path(f'/tmp/colab_clean_parts_{session}_{os.getpid()}.py')
    clean_py.write_text(
        f"import glob, os\n"
        f"for p in glob.glob({remote_path!r} + '.part_*'):\n"
        f"    try: os.remove(p)\n"
        f"    except OSError: pass\n",
        encoding='utf-8',
    )
    try:
        _exec_with_retries(session, clean_py, timeout=25, retries=3)
    finally:
        clean_py.unlink(missing_ok=True)

    if size <= chunk_bytes:
        _upload_with_retries(session, local_path, remote_path, retries=retries)
        return [remote_path]

    remote_parts: list[str] = []
    n_parts = (size + chunk_bytes - 1) // chunk_bytes
    print(f'[Colab Chunked Upload] {local_path.name} ({size / 1e6:.2f} MB) -> {n_parts} x {chunk_mb} MB chunks', flush=True)
    with TemporaryDirectory() as td:
        td_p = Path(td)
        with local_path.open('rb') as src:
            for idx in range(n_parts):
                buf = src.read(chunk_bytes)
                part_name = f'{local_path.name}.part_{idx:05d}'
                part_local = td_p / part_name
                part_local.write_bytes(buf)
                part_remote = f'{remote_path}.part_{idx:05d}'
                _upload_with_retries(session, part_local, part_remote, retries=retries)
                remote_parts.append(part_remote)
                if (idx + 1) % 4 == 0 or (idx + 1) == n_parts:
                    print(f'  [Colab Chunked Upload] {idx + 1}/{n_parts} chunks uploaded', flush=True)
    return remote_parts


def build_remote_runner_script(gen: int = 10, *, reuse_bundles: bool = False, only_family: int | None = None) -> str:
    extra_ckpt_flags = _extra_ckpt_flags_for_gen(gen)
    only_fam_flags = f"\n    '--only-family', '{int(only_family)}'," if only_family is not None else ''
    out_json_name = (
        f'rl_crypto_v{gen}_fam{int(only_family)}_results.json'
        if only_family is not None
        else f'rl_crypto_v{gen}_results.json'
    )
    out_tar_name = (
        f'rl_crypto_v{gen}_fam{int(only_family)}_outputs.tar.gz'
        if only_family is not None
        else f'rl_crypto_v{gen}_outputs.tar.gz'
    )
    archive_name = (
        f'rl_crypto_v{gen}_code_only.tar.gz'
        if (reuse_bundles and only_family is not None)
        else (f'rl_crypto_v{gen}_code.tar.gz' if reuse_bundles else f'rl_crypto_v{gen}_upload.tar.gz')
    )
    clean_block = (
        "work.mkdir(parents=True, exist_ok=True)\n"
        if reuse_bundles
        else (
            "work.mkdir(parents=True, exist_ok=True)\n"
            "for _sub in ('roles', 'docs'):\n"
            "    _sp = work / _sub\n"
            "    if _sp.exists():\n"
            "        import shutil\n"
            "        shutil.rmtree(_sp)\n"
        )
    )
    return f"""import os, sys, tarfile, time
from pathlib import Path

work = Path('/content/rl_work')
if str(work) not in sys.path:
    sys.path.insert(0, str(work))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'


def _run_main() -> None:
    t0 = time.perf_counter()
    {clean_block.replace(chr(10), chr(10) + '    ')}
    archive_path = Path('/content/{archive_name}')
    parts = sorted(Path('/content').glob('{archive_name}.part_*'))
    if parts:
        with archive_path.open('wb') as dst:
            for p in parts:
                dst.write(p.read_bytes())
                p.unlink()
        print(f'[Remote Colab V{gen}] reassembled {{len(parts)}} chunks -> {{archive_path.stat().st_size / 1e6:.2f}} MB', flush=True)

    with tarfile.open(archive_path, 'r:gz') as tf:
        tf.extractall(work)

    os.chdir(work)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'[Remote Colab V{gen}] extract={{time.perf_counter()-t0:.1f}}s | torch={{torch.__version__}} | cuda={{torch.cuda.is_available()}} | gpu={{gpu_name}} | tf32_disabled={{tf32_off}}', flush=True)
    assert torch.cuda.is_available(), 'Colab CUDA GPU required!'
    assert tf32_off, 'TF32 must be disabled for exact FP32 equivariance!'

    from roles.rsi_20261115.rl_crypto_next.train_v{gen}_gpu import main as train_main
    train_main([
        '--device', 'cuda',
        '--ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v{gen}'),
        '--v7-ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v7'),
        '--v8-ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v8'),{extra_ckpt_flags.replace(chr(10) + '    ', chr(10) + '        ')}{only_fam_flags.replace(chr(10) + '    ', chr(10) + '        ')}
        '--bundle-dir', str(work / 'checkpoints/rl_crypto_next/bundles'),
        '--out-json', str(work / 'roles/rsi_20261115/runs/{out_json_name}'),
    ])

    out_tar = Path('/content/{out_tar_name}')
    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in [
            'roles/rsi_20261115/runs/{out_json_name}',
            'roles/rsi_20261115/runs/{out_json_name}.sha256',
            'checkpoints/rl_crypto_next/v{gen}',
        ]:
            p = work / rel
            if p.exists():
                tf.add(p, arcname=rel)
    print(f'[Remote Colab ALL DONE] archive={{out_tar}} ({{out_tar.stat().st_size / 1e6:.2f}} MB)', flush=True)


if __name__ == '__main__':
    _run_main()
"""


def prepare_colab_artifacts(gen: int = 10, *, reuse_bundles: bool = False, only_family: int | None = None, tag: str = '') -> tuple[Path, Path]:
    suf = f'_f{int(only_family)}' if only_family is not None else (f'_{tag}' if tag else '')
    remote_py = Path(f'/tmp/rl_crypto_v{gen}{suf}_remote_exec.py')
    if reuse_bundles:
        if only_family is not None:
            upload_tar = Path(f'/tmp/rl_crypto_v{gen}_code_only.tar.gz')
            package_code_only_tar(upload_tar, gen=gen, include_prior_ckpts=False)
        else:
            upload_tar = Path(f'/tmp/rl_crypto_v{gen}_code.tar.gz')
            package_code_only_tar(upload_tar, gen=gen, include_prior_ckpts=True)
    else:
        upload_tar = Path(f'/tmp/rl_crypto_v{gen}_upload.tar.gz')
        package_colab_upload(upload_tar, gen=gen)
    remote_py.write_text(build_remote_runner_script(gen, reuse_bundles=reuse_bundles, only_family=only_family).strip() + '\n', encoding='utf-8')
    print(f'[Colab Prepared V{gen}{suf}] upload={upload_tar} | script={remote_py}', flush=True)
    return upload_tar, remote_py


def verify_downloaded_gen(
    gen: int,
    *,
    runs_dir: Path = NEXT_RUNS_DIR,
    run_forensics_after: bool = True,
    only_family: int | None = None,
) -> dict:
    """Verify downloaded Colab GPU results SHA-256, data_sha256, CUDA TF32=False, and 0.00e+00 equivariance."""
    res_name = f'rl_crypto_v{gen}_fam{int(only_family)}_results.json' if only_family is not None else f'rl_crypto_v{gen}_results.json'
    res_path = runs_dir / res_name
    sha_path = res_path.with_suffix('.json.sha256')
    if not res_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError(f'Missing V{gen} results or sha256 sidecar under {runs_dir} ({res_name})')
    actual_sha = hashlib.sha256(res_path.read_bytes()).hexdigest()
    expected_sha = sha_path.read_text(encoding='utf-8').strip().split()[0]
    if actual_sha != expected_sha:
        raise AssertionError(f'SHA-256 mismatch for {res_path.name}: {actual_sha} != {expected_sha}')

    rep = json.loads(res_path.read_text(encoding='utf-8'))
    if rep.get('device') != 'cuda' or rep.get('gpu_name') in (None, '', 'CPU'):
        raise AssertionError(f'Expected genuine CUDA GPU run, got device={rep.get("device")} gpu={rep.get("gpu_name")}')
    if rep.get('allow_tf32_disabled') is not True:
        raise AssertionError('Expected allow_tf32_disabled == True on CUDA')

    v7_path = runs_dir / 'rl_crypto_v7_results.json'
    if v7_path.is_file():
        v7_sha = json.loads(v7_path.read_text(encoding='utf-8')).get('data_sha256')
        if v7_sha and rep.get('data_sha256') != v7_sha:
            raise AssertionError(f'data_sha256 mismatch vs V7: {rep.get("data_sha256")} != {v7_sha}')

    for fn, fe in rep.get('families', {}).items():
        probe = fe.get('equivariance_probe') or {}
        if not probe.get('exact_fp32_zero'):
            raise AssertionError(f'Equivariance check failed for {fn}: {probe}')

    tag = f'V{gen} fam{int(only_family)}' if only_family is not None else f'V{gen}'
    print(
        f'[Colab Audit {tag} OK] gpu={rep["gpu_name"]} | sha256={actual_sha[:16]}... '
        f'| data_sha256={str(rep.get("data_sha256", ""))[:16]}... | families={len(rep.get("families", {}))} (all 0.00e+00 FP32)',
        flush=True,
    )
    if run_forensics_after and only_family is None:
        from roles.rsi_20261115.rl_crypto_next.forensics import run_forensics
        run_forensics(gen)
        print(f'[Colab Audit V{gen}] Generated forensics: {runs_dir / f"rl_crypto_v{gen}_forensics.json"}', flush=True)
    return rep


def check_colab_cli_health(gen: int = 10) -> dict:
    """Verify colab CLI binary, auth, balance, local V{gen} code/bundles, and proxy compatibility."""
    if not COLAB_BIN.is_file():
        raise FileNotFoundError(f'colab CLI not found at {COLAB_BIN}')
    train_mod = PKG_DIR / f'train_v{gen}_gpu.py'
    b60 = BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz'
    b16 = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz'
    for req in (train_mod, b60, b16):
        if not req.is_file():
            raise FileNotFoundError(f'Missing required local file for V{gen}: {req}')

    ver = subprocess.run([str(COLAB_BIN), 'version'], capture_output=True, text=True, check=True).stdout.strip()
    sess = subprocess.run([str(COLAB_BIN), 'sessions'], capture_output=True, text=True, check=False).stdout.strip()
    usage = subprocess.run([str(COLAB_BIN), 'usage'], capture_output=True, text=True, check=False).stdout.strip()
    https_proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or ''
    ssl_cert = os.environ.get('SSL_CERT_FILE') or ''
    sandbox_ws_blocked = ('127.0.0.1:' in https_proxy) and ('proxy_cert_' in ssl_cert)

    print(f'[Colab CLI Health V{gen}] bin={COLAB_BIN} | {ver}', flush=True)
    print(f'[Colab CLI Sessions]\n{sess}', flush=True)
    print(f'[Colab CLI Usage]\n{usage}', flush=True)
    if sandbox_ws_blocked:
        print(
            '[Colab CLI Warning] Detected sandbox HTTP proxy '
            f'({https_proxy}) with ephemeral CA ({Path(ssl_cert).name}). '
            'Standard HTTPS works, but `colab exec` WebSocket upgrade (`wss://`) will be rejected with HTTP 403. '
            'Run this command from your normal macOS Terminal (or an unsandboxed Turbo session).',
            flush=True,
        )
    else:
        print('[Colab CLI Health] No sandbox WebSocket proxy detected — ready for full `colab exec` run.', flush=True)
    return {
        'colab_bin': str(COLAB_BIN),
        'version': ver,
        'sandbox_ws_blocked': sandbox_ws_blocked,
        'train_module': str(train_mod),
    }


def _exec_with_retries(session: str, script_path: Path, *, timeout: float = 45, retries: int = 5) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [str(COLAB_BIN), 'exec', '-s', session, '--timeout', str(timeout), '-f', str(script_path)],
                check=True,
                timeout=max(int(timeout) + 30, 60) if timeout > 0 else None,
                env=_colab_env(),
            )
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            wait_s = _jittered_delay(attempt, base=3.0, cap=25.0)
            print(
                f'[Colab Exec Retry {attempt}/{retries}] {script_path.name} failed ({type(e).__name__}); '
                f'waiting {wait_s:.1f}s...',
                flush=True,
            )
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def poll_remote_log_until_done(
    session: str,
    gen: int,
    *,
    poll_sec: int = 25,
    keepalive_every_sec: int = 180,
    max_wait_sec: int = 10800,
    log_tag: str = '',
) -> None:
    """Poll `/content/v{gen}{tag}_train.log` via HTTPS `colab download` with periodic kernel keepalive pings."""
    suf = f'_{log_tag}' if log_tag else ''
    log_remote = f'/content/v{gen}{suf}_train.log'
    err_remote = f'/content/v{gen}{suf}_err.flag'
    local_log = Path(f'/tmp/v{gen}{suf}_{session}_remote_train.log')
    local_log_tmp = Path(f'/tmp/.v{gen}{suf}_{session}_remote_train.log.tmp.{os.getpid()}')
    ka_py = Path(f'/tmp/colab_keepalive_{session}.py')
    ka_py.write_text("import time; print('KA', int(time.time()))\n", encoding='utf-8')

    printed_bytes = 0
    t0 = time.monotonic()
    last_ka = t0
    consec_dl_fail = 0
    while True:
        now = time.monotonic()
        if (now - last_ka) >= keepalive_every_sec:
            try:
                subprocess.run(
                    [str(COLAB_BIN), 'exec', '-s', session, '--timeout', '15', '-f', str(ka_py)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=35,
                    env=_colab_env(),
                )
            except Exception:
                pass
            last_ka = time.monotonic()

        try:
            local_log_tmp.unlink(missing_ok=True)
            p_dl = subprocess.run(
                [str(COLAB_BIN), 'download', '-s', session, log_remote, str(local_log_tmp)],
                capture_output=True,
                text=True,
                check=False,
                timeout=45,
                env=_colab_env(),
            )
            dl_ok = (p_dl.returncode == 0) and local_log_tmp.is_file()
            dl_err = (p_dl.stderr or '').strip()
        except subprocess.TimeoutExpired:
            dl_ok = False
            dl_err = 'download poll timed out after 45s'

        if dl_ok:
            os.replace(local_log_tmp, local_log)
            consec_dl_fail = 0
            raw = local_log.read_bytes()
            if len(raw) > printed_bytes:
                chunk = raw[printed_bytes:].decode('utf-8', errors='replace')
                print(chunk, end='', flush=True)
                printed_bytes = len(raw)
            txt = raw.decode('utf-8', errors='replace')
            if '[Remote Colab ALL DONE]' in txt:
                return
            if 'Traceback (most recent call last):' in txt:
                p_err = subprocess.run(
                    [str(COLAB_BIN), 'download', '-s', session, err_remote, f'/tmp/v{gen}{suf}_{session}_err.flag'],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=35,
                    env=_colab_env(),
                )
                if p_err.returncode == 0:
                    raise RuntimeError(f'Remote V{gen}{suf} training failed — see {local_log}')
        else:
            local_log_tmp.unlink(missing_ok=True)
            consec_dl_fail += 1
            if _is_permanent_colab_error(dl_err):
                raise RuntimeError(f'Colab session `{session}` lost permanently: {dl_err}')
            if consec_dl_fail >= 16:
                raise RuntimeError(f'Lost contact with Colab session `{session}` ({consec_dl_fail} failed polls): {dl_err}')

        if (time.monotonic() - t0) > max_wait_sec:
            raise TimeoutError(f'Remote V{gen}{suf} training exceeded {max_wait_sec}s')
        time.sleep(poll_sec * random.uniform(0.85, 1.15))


def run_remote_detached_and_poll(
    session: str,
    gen: int,
    remote_script_path: str,
    *,
    poll_sec: int = 25,
    max_wait_sec: int = 10800,
    log_tag: str = '',
) -> None:
    """Idempotently launch remote training under `setsid`, killing stale prior PIDs, then poll log via HTTPS."""
    suf = f'_{log_tag}' if log_tag else ''
    run_id = uuid.uuid4().hex[:12]
    log_remote = f'/content/v{gen}{suf}_train.log'
    done_remote = f'/content/v{gen}{suf}_done.flag'
    err_remote = f'/content/v{gen}{suf}_err.flag'
    pid_remote = f'/content/v{gen}{suf}_train.pid'
    rid_remote = f'/content/v{gen}{suf}_run.id'
    lock_remote = f'/content/v{gen}{suf}_launch.lock'
    launcher_local = Path(f'/tmp/colab_launch_v{gen}{suf}_{session}_{run_id}_bg.py')
    launcher_local.write_text(
        f"import fcntl, os, signal, subprocess, time\n"
        f"with open({lock_remote!r}, 'a+') as lf:\n"
        f"    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        f"    if os.path.exists({rid_remote!r}) and open({rid_remote!r}).read().strip() == {run_id!r}:\n"
        f"        print('ALREADY_LAUNCHED', {run_id!r}, flush=True)\n"
        f"    else:\n"
        f"        if os.path.exists({pid_remote!r}):\n"
        f"            try:\n"
        f"                old_pid = int(open({pid_remote!r}).read().strip())\n"
        f"                os.killpg(old_pid, signal.SIGTERM)\n"
        f"                time.sleep(1.5)\n"
        f"                os.killpg(old_pid, signal.SIGKILL)\n"
        f"            except Exception:\n"
        f"                pass\n"
        f"        subprocess.run(['pkill', '-9', '-f', 'rl_crypto_v'], check=False)\n"
        f"        time.sleep(0.5)\n"
        f"        for p in ({log_remote!r}, {done_remote!r}, {err_remote!r}, {pid_remote!r}):\n"
        f"            if os.path.exists(p): os.remove(p)\n"
        f"        cmd = 'python3 -u {remote_script_path} > {log_remote} 2>&1 && echo OK > {done_remote} || echo FAIL > {err_remote}'\n"
        f"        p = subprocess.Popen(['bash', '-lc', cmd], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"        open({pid_remote!r}, 'w').write(str(p.pid))\n"
        f"        open({rid_remote!r}, 'w').write({run_id!r})\n"
        f"        print('LAUNCHED_REMOTE_PID', p.pid, {run_id!r}, flush=True)\n",
        encoding='utf-8',
    )
    try:
        _exec_with_retries(session, launcher_local, timeout=30, retries=5)
    finally:
        launcher_local.unlink(missing_ok=True)
    poll_remote_log_until_done(session, gen, poll_sec=poll_sec, max_wait_sec=max_wait_sec, log_tag=log_tag)


def attach_poll_and_download(
    *,
    gen: int = 10,
    session: str = 'rl-crypto-gpu',
    keep_session: bool = False,
    only_family: int | None = None,
    max_wait_sec: int = 10800,
    run_forensics_after: bool = True,
) -> dict:
    """Attach to an already-running detached Colab training job, poll to completion, download & verify."""
    log_tag = f'fam{int(only_family)}' if only_family is not None else ''
    out_tar_name = (
        f'rl_crypto_v{gen}_fam{int(only_family)}_outputs.tar.gz'
        if only_family is not None
        else f'rl_crypto_v{gen}_outputs.tar.gz'
    )
    output_tar = Path(f'/tmp/{out_tar_name}')
    failed = False
    training_done = False
    try:
        print(f'[Colab Attach Poll V{gen} {log_tag}] Polling session `{session}` (max_wait={max_wait_sec}s)...', flush=True)
        poll_remote_log_until_done(session, gen, poll_sec=30, max_wait_sec=max_wait_sec, log_tag=log_tag)
        training_done = True
        print(f'[Colab:{session}] Downloading /content/{out_tar_name}...', flush=True)
        _download_with_retries(session, f'/content/{out_tar_name}', output_tar, retries=7, verify_targz=True)
        with tarfile.open(output_tar, 'r:gz') as tf:
            tf.extractall(ROOT)
        print(f'[Colab:{session}] Extracted V{gen} {log_tag} outputs cleanly into {ROOT}.', flush=True)
        verify_downloaded_gen(gen, run_forensics_after=run_forensics_after, only_family=only_family)
    except Exception:
        failed = True
        raise
    finally:
        if failed and training_done:
            print(
                f'[Colab:{session}] WARNING: Post-training download/verify failed; keeping `{session}` alive '
                f'for recovery via `--attach-poll --session {session}`.',
                flush=True,
            )
        elif failed or not keep_session:
            print(f'[Colab:{session}] Stopping session `{session}`...', flush=True)
            subprocess.run([str(COLAB_BIN), 'stop', '-s', session], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'sessions'], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'usage'], check=False, env=_colab_env())
    return {'gen': gen, 'only_family': only_family, 'output_tar': str(output_tar)}


def run_colab_gen(
    *,
    gen: int = 10,
    session: str = 'rl-crypto-gpu',
    preferred_gpus: tuple[str, ...] = ('A100', 'L4', 'T4'),
    alloc_timeout_sec: int = 60,
    keep_session: bool = False,
    reuse_session: bool = False,
    existing_session: bool = False,
    only_family: int | None = None,
    chunk_mb: int = 5,
    run_forensics_after: bool = True,
    skip_repack: bool = False,
) -> dict:
    health = check_colab_cli_health(gen=gen)
    if health['sandbox_ws_blocked']:
        raise RuntimeError(
            'Current shell is inside a WebSocket-blocking sandbox proxy (403 Forbidden on wss://). '
            'Run `bash roles/rsi_20261115/rl_crypto_next/run_colab_cli.sh '
            f'{gen}` from your normal macOS Terminal instead.'
        )

    log_tag = f'fam{int(only_family)}' if only_family is not None else ''
    if skip_repack:
        if reuse_session and only_family is not None:
            upload_tar = Path(f'/tmp/rl_crypto_v{gen}_code_only.tar.gz')
        elif reuse_session:
            upload_tar = Path(f'/tmp/rl_crypto_v{gen}_code.tar.gz')
        else:
            upload_tar = Path(f'/tmp/rl_crypto_v{gen}_upload.tar.gz')
        if not upload_tar.is_file():
            upload_tar, remote_py = prepare_colab_artifacts(gen=gen, reuse_bundles=reuse_session, only_family=only_family)
        else:
            suf = f'_f{int(only_family)}' if only_family is not None else ''
            remote_py = Path(f'/tmp/rl_crypto_v{gen}{suf}_remote_exec.py')
            remote_py.write_text(
                build_remote_runner_script(gen, reuse_bundles=reuse_session, only_family=only_family).strip() + '\n',
                encoding='utf-8',
            )
    else:
        upload_tar, remote_py = prepare_colab_artifacts(gen=gen, reuse_bundles=reuse_session, only_family=only_family)

    out_tar_name = f'rl_crypto_v{gen}_fam{int(only_family)}_outputs.tar.gz' if only_family is not None else f'rl_crypto_v{gen}_outputs.tar.gz'
    output_tar = Path(f'/tmp/{out_tar_name}')
    probe_py = Path(f'/tmp/colab_exec_probe_{session}_{os.getpid()}.py')
    probe_py.write_text("import torch; print('COLAB_EXEC_OK', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n", encoding='utf-8')

    chosen_gpu = 'REUSED' if (reuse_session or existing_session) else None
    failed = False
    training_done = False
    try:
        if not (reuse_session or existing_session):
            with _file_lock(Path('/tmp/colab_gpu_alloc.lock')):
                subprocess.run([str(COLAB_BIN), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
                before_eps = set(_list_server_sessions())
                for gpu in preferred_gpus:
                    for alloc_try in (1, 2):
                        print(
                            f'[Colab:{session}] Attempting `colab new --gpu {gpu} -s {session}` '
                            f'(try {alloc_try}/2, timeout {alloc_timeout_sec}s)...',
                            flush=True,
                        )
                        try:
                            p = subprocess.run(
                                [str(COLAB_BIN), 'new', '--gpu', gpu, '-s', session],
                                text=True,
                                timeout=alloc_timeout_sec,
                                env=_colab_env(),
                            )
                            if p.returncode == 0:
                                chosen_gpu = gpu
                                break
                        except subprocess.TimeoutExpired:
                            print(f'[Colab:{session}] Timed out waiting for {gpu} after {alloc_timeout_sec}s; cleaning up...', flush=True)
                        subprocess.run([str(COLAB_BIN), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
                        try:
                            after_map = _list_server_sessions()
                            for orphan, label in sorted(after_map.items()):
                                if label == '?' and orphan not in before_eps:
                                    print(f'[Colab:{session}] Unassigning unnamed `[?]` orphan endpoint `{orphan}`...', flush=True)
                                    _unassign_endpoint(orphan)
                        except Exception as e:
                            print(f'[Colab:{session}] Orphan check warning: {e}', flush=True)
                        if chosen_gpu is None and alloc_try == 1:
                            time.sleep(3.0)
                    if chosen_gpu is not None:
                        break
                if chosen_gpu is None:
                    raise RuntimeError(f'Failed to allocate any Colab GPU from {preferred_gpus}')

        subprocess.run([str(COLAB_BIN), 'sessions'], check=False, env=_colab_env())
        print(f'[Colab:{session}] Verifying `colab exec` WebSocket channel before upload...', flush=True)
        try:
            _exec_with_retries(session, probe_py, timeout=30, retries=5)
        finally:
            probe_py.unlink(missing_ok=True)

        upload_file_chunked(session, upload_tar, f'/content/{upload_tar.name}', chunk_mb=chunk_mb, retries=7)
        _upload_with_retries(session, remote_py, f'/content/{remote_py.name}', retries=7)

        print(f'[Colab:{session}] Launching detached remote V{gen} {log_tag} GPU training and polling log via HTTPS...', flush=True)
        run_remote_detached_and_poll(session, gen, f'/content/{remote_py.name}', poll_sec=25, log_tag=log_tag)
        training_done = True

        print(f'[Colab:{session}] Downloading /content/{out_tar_name}...', flush=True)
        _download_with_retries(session, f'/content/{out_tar_name}', output_tar, retries=7, verify_targz=True)

        with tarfile.open(output_tar, 'r:gz') as tf:
            tf.extractall(ROOT)
        print(f'[Colab:{session}] Extracted V{gen} {log_tag} outputs cleanly into {ROOT}.', flush=True)
        verify_downloaded_gen(gen, run_forensics_after=(run_forensics_after and only_family is None), only_family=only_family)
    except Exception:
        failed = True
        raise
    finally:
        probe_py.unlink(missing_ok=True)
        if failed and training_done:
            print(
                f'[Colab:{session}] WARNING: Post-training download/verify failed; keeping `{session}` alive '
                f'so checkpoints are preserved! Recover with `--attach-poll --session {session}`.',
                flush=True,
            )
        elif failed or not keep_session:
            print(f'[Colab:{session}] Stopping session `{session}`...', flush=True)
            subprocess.run([str(COLAB_BIN), 'stop', '-s', session], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'sessions'], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'usage'], check=False, env=_colab_env())

    return {'gen': gen, 'gpu': chosen_gpu, 'session': session, 'only_family': only_family, 'output_tar': str(output_tar)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='RL Crypto Colab GPU Packager & Orchestrator')
    parser.add_argument('--gen', type=int, default=10)
    parser.add_argument('--gpu', type=str, default='A100,L4,T4', help='Comma-separated GPU fallback order (e.g. A100,L4,T4 or L4)')
    parser.add_argument('--alloc-timeout', type=int, default=60, help='Per-GPU allocation timeout in seconds')
    parser.add_argument('--chunk-mb', type=int, default=5, help='Chunk size in MB for resilient uploads')
    parser.add_argument('--only-family', type=int, default=None, help='0-based family index for multi-GPU parallel sharding')
    parser.add_argument('--skip-repack', action='store_true', help='Reuse already-packed upload tar in /tmp (safe for concurrent launchers)')
    parser.add_argument('--check', action='store_true', help='Verify colab CLI auth, balance, and V{gen} readiness without renting a GPU')
    parser.add_argument('--pack-only', action='store_true')
    parser.add_argument('--pack-split', action='store_true')
    parser.add_argument('--no-bundles', action='store_true')
    parser.add_argument('--keep-session', action='store_true')
    parser.add_argument('--reuse-session', action='store_true', help='Reuse existing live Colab GPU session & /content/rl_work bundles')
    parser.add_argument('--existing-session', action='store_true', help='Use already-allocated live Colab GPU session (full upload)')
    parser.add_argument('--attach-poll', action='store_true', help='Attach to already-running remote training job, poll, download & verify')
    parser.add_argument('--session', type=str, default='rl-crypto-gpu')
    args = parser.parse_args(argv)
    gpus = tuple(g.strip().upper() for g in args.gpu.split(',') if g.strip())
    if args.check:
        check_colab_cli_health(gen=args.gen)
    elif args.attach_poll:
        attach_poll_and_download(gen=args.gen, session=args.session, keep_session=args.keep_session, only_family=args.only_family)
    elif args.pack_split:
        prepare_browser_split_uploads(gen=args.gen, include_bundles=not args.no_bundles)
    elif args.pack_only:
        prepare_colab_artifacts(gen=args.gen, reuse_bundles=args.reuse_session, only_family=args.only_family)
    else:
        run_colab_gen(
            gen=args.gen,
            session=args.session,
            preferred_gpus=gpus,
            alloc_timeout_sec=args.alloc_timeout,
            keep_session=args.keep_session,
            reuse_session=args.reuse_session,
            existing_session=args.existing_session,
            only_family=args.only_family,
            chunk_mb=args.chunk_mb,
            skip_repack=args.skip_repack,
        )


if __name__ == '__main__':
    main()

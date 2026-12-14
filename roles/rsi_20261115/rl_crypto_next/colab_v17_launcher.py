"""Bulletproof Colab L4/T4 GPU Packager, Uploader, Detached Runner & Chunked SHA-256 Downloader for V17.

Key V17 Hardening Features:
  - Strict allowlist tarball packaging: includes ONLY root `*.py`, `protocol.json`, `roles/rsi_20261115/*.py`,
    `multi_asset/*.py`, `rl_crypto_next/*.py`, `hourly_1h/*.py`, and `opt_lab/agent{03..09}_*/*.py`
    (with auto-generated `opt_lab/__init__.py` & per-agent `__init__.py`, ZERO `.npz` inside `opt_lab/`!).
  - Supports `--session`, `--gpu`, `--only-family`, `--gpu-workers` (with host-RAM guard
    `max_w_ram = 4 if ram_gb >= 24 else 2`), `--reuse-bundles`, `--skip-repack`, `--pack-only`,
    `--check`, `--existing-session`, `--attach-poll`, `--keep-session`.
  - Resilient 5MB chunked upload with stale-part cleanup & jittered retries.
  - Detached remote execution under `setsid` printing exact `[Remote Colab ALL DONE]` sentinel.
  - 1.5MB chunked output download with per-part & full-archive SHA-256 verification and automatic
    resume so large checkpoint downloads NEVER time out!
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import re
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from roles.rsi_20261115 import ROOT, RSI_DIR
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR, PKG_DIR

COLAB_BIN = Path('/Users/jiangzhiwei/.local/bin/colab')
COLAB_PYTHON = Path('/Users/jiangzhiwei/.local/share/uv/tools/google-colab-cli/bin/python')
_SESSION_LINE_RE = re.compile(r'^\[([^\]]+)\]\s+((?:gpu|cpu|tpu)-[A-Za-z0-9_-]+)\s+\|', re.M)

V17_OPT_LAB_DIRS: tuple[str, ...] = (
    'agent03_v17_features',
    'agent04_generalization',
    'agent05_reward_cvar',
    'agent06_architecture',
    'agent07_ensemble_risk',
    'agent08_execution_stress',
    'agent09_interpretability',
)

PRIOR_GENS_V17: tuple[str, ...] = tuple(f'v{g}' for g in range(7, 17))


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_compact_bundle_npz(src_npz: Path, dst_npz: Path, *, drop_cov: bool = True) -> None:
    """Create compact compressed bundle omitting `cov_shrunk` (reconstructed causally on Colab)."""
    with np.load(src_npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if not (drop_cov and k == 'cov_shrunk')}
    tmp_path = dst_npz.with_name(f'.{dst_npz.name}.tmp.{os.getpid()}')
    try:
        with tmp_path.open('wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp_path, dst_npz)
    finally:
        tmp_path.unlink(missing_ok=True)


def _ensure_compact_bundles(bundle_dir: Path = BUNDLE_CACHE_DIR) -> tuple[Path, Path]:
    b60_cache = Path('/tmp/u60_compact_binance_4h_bundle.npz')
    b16_cache = Path('/tmp/u16_compact_binance_4h_bundle.npz')
    with _file_lock(Path('/tmp/colab_v17_pack.lock')):
        if not b60_cache.is_file():
            build_compact_bundle_npz(bundle_dir / 'u60_binance_4h_bundle.npz', b60_cache, drop_cov=True)
        if not b16_cache.is_file():
            build_compact_bundle_npz(bundle_dir / 'u16_binance_4h_bundle.npz', b16_cache, drop_cov=True)
    return b60_cache, b16_cache


def _add_v17_code_to_tar(tf: tarfile.TarFile, *, empty_init_file: Path) -> None:
    """Add strictly allowlisted V17 Python sources (including `hourly_1h` & `opt_lab/agent03..09`)."""
    for py_f in sorted(ROOT.glob('*.py')):
        tf.add(py_f, arcname=py_f.name)

    proto_f = ROOT / 'docs' / 'tft_ablation_20261108' / 'protocol.json'
    if proto_f.is_file():
        tf.add(proto_f, arcname='docs/tft_ablation_20261108/protocol.json')

    roles_init = ROOT / 'roles' / '__init__.py'
    if roles_init.is_file():
        tf.add(roles_init, arcname='roles/__init__.py')
    else:
        tf.add(empty_init_file, arcname='roles/__init__.py')

    for sub_py in sorted(RSI_DIR.glob('*.py')):
        tf.add(sub_py, arcname=f'roles/rsi_20261115/{sub_py.name}')

    for folder_name in ('multi_asset', 'rl_crypto_next'):
        fdir = RSI_DIR / folder_name
        if fdir.is_dir():
            for p in sorted(fdir.glob('*.py')):
                tf.add(p, arcname=f'roles/rsi_20261115/{folder_name}/{p.name}')

    # `opt_lab/agent08_execution_stress/execution_opt.py` imports `hourly_1h` utilities
    h1_dir = PKG_DIR / 'hourly_1h'
    if h1_dir.is_dir():
        for p in sorted(h1_dir.glob('*.py')):
            tf.add(p, arcname=f'roles/rsi_20261115/rl_crypto_next/hourly_1h/{p.name}')

    # `opt_lab/__init__.py` + allowlisted `agent{03..09}_*/*.py` ONLY (ZERO `.npz`, ZERO extra dirs!)
    opt_root = PKG_DIR / 'opt_lab'
    opt_init = opt_root / '__init__.py'
    tf.add(opt_init if opt_init.is_file() else empty_init_file, arcname='roles/rsi_20261115/rl_crypto_next/opt_lab/__init__.py')
    for agent_dir_name in V17_OPT_LAB_DIRS:
        adir = opt_root / agent_dir_name
        if not adir.is_dir():
            raise FileNotFoundError(f'Required V17 opt_lab directory missing: {adir}')
        ainit = adir / '__init__.py'
        tf.add(
            ainit if ainit.is_file() else empty_init_file,
            arcname=f'roles/rsi_20261115/rl_crypto_next/opt_lab/{agent_dir_name}/__init__.py',
        )
        for p in sorted(adir.glob('*.py')):
            if p.name == '__init__.py':
                continue
            tf.add(p, arcname=f'roles/rsi_20261115/rl_crypto_next/opt_lab/{agent_dir_name}/{p.name}')


def package_v17_upload(
    out_tar: Path,
    *,
    include_bundles: bool = True,
    include_prior_ckpts: bool = True,
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> Path:
    """Package V17 code, optional compact frozen bundles (`<= 2026-09-01`), and optional V7..V16 checkpoints."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    compact_60: Path | None = None
    compact_16: Path | None = None
    if include_bundles:
        compact_60, compact_16 = _ensure_compact_bundles(bundle_dir)

    with _file_lock(Path('/tmp/colab_v17_pack.lock')):
        tmp_tar = out_tar.with_name(f'.{out_tar.name}.tmp.{os.getpid()}')
        try:
            with TemporaryDirectory() as td:
                empty_init = Path(td) / '__init__.py'
                empty_init.write_text('# Auto-generated package marker for Colab V17 execution.\n', encoding='utf-8')
                with tarfile.open(tmp_tar, 'w:gz') as tf:
                    _add_v17_code_to_tar(tf, empty_init_file=empty_init)
                    if include_bundles and compact_60 is not None and compact_16 is not None:
                        tf.add(compact_60, arcname='checkpoints/rl_crypto_next/bundles/u60_binance_4h_bundle.npz')
                        tf.add(compact_16, arcname='checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz')
                    if include_prior_ckpts:
                        for gen_name in PRIOR_GENS_V17:
                            gdir = ckpt_root / gen_name
                            if gdir.is_dir():
                                for npz_p in sorted(gdir.glob('*_oos.npz')):
                                    tf.add(npz_p, arcname=f'checkpoints/rl_crypto_next/{gen_name}/{npz_p.name}')
            os.replace(tmp_tar, out_tar)
        finally:
            tmp_tar.unlink(missing_ok=True)

    print(f'[Colab Pack V17] {out_tar} = {out_tar.stat().st_size / 1e6:.2f} MB', flush=True)
    return out_tar


def build_remote_v17_runner_script(
    *,
    archive_name: str,
    out_tar_name: str,
    out_json_name: str,
    reuse_bundles: bool = False,
    only_family: int | None = None,
    gpu_workers: int = 4,
    dl_chunk_mb: float = 1.5,
) -> str:
    """Build self-contained Colab remote runner script with RAM guard, opt_lab __init__, and 1.5MB chunked output."""
    prior_flags = ''.join(
        f"\n        '--v{g}-ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v{g}'),"
        for g in range(7, 17)
    )
    only_fam_flags = f"\n        '--only-family', '{int(only_family)}'," if only_family is not None else ''
    dl_chunk_bytes = max(int(round(float(dl_chunk_mb) * 1024 * 1024)), 262144)

    clean_block = (
        "    work.mkdir(parents=True, exist_ok=True)\n"
        if reuse_bundles
        else (
            "    work.mkdir(parents=True, exist_ok=True)\n"
            "    for _sub in ('roles', 'docs'):\n"
            "        _sp = work / _sub\n"
            "        if _sp.exists():\n"
            "            shutil.rmtree(_sp)\n"
        )
    )
    opt_dirs_repr = repr(list(V17_OPT_LAB_DIRS))

    return f"""import glob, hashlib, json, os, shutil, sys, tarfile, time
from pathlib import Path

work = Path('/content/rl_work')
if str(work) not in sys.path:
    sys.path.insert(0, str(work))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'


def _run_main() -> None:
    t0 = time.perf_counter()
{clean_block}
    archive_path = Path('/content/{archive_name}')
    parts = sorted(Path('/content').glob('{archive_name}.part_*'))
    if parts:
        with archive_path.open('wb') as dst:
            for p in parts:
                dst.write(p.read_bytes())
                p.unlink()
        print(f'[Remote Colab V17] reassembled {{len(parts)}} upload chunks -> {{archive_path.stat().st_size / 1e6:.2f}} MB', flush=True)

    with tarfile.open(archive_path, 'r:gz') as tf:
        tf.extractall(work)

    # Belt-and-suspenders remote opt_lab package markers
    opt_root = work / 'roles/rsi_20261115/rl_crypto_next/opt_lab'
    opt_root.mkdir(parents=True, exist_ok=True)
    for rel_init in [opt_root / '__init__.py'] + [opt_root / d / '__init__.py' for d in {opt_dirs_repr}]:
        rel_init.parent.mkdir(parents=True, exist_ok=True)
        if not rel_init.exists():
            rel_init.write_text('# Auto-created on Colab.\\n', encoding='utf-8')

    os.chdir(work)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
    max_w_ram = 4 if ram_gb >= 24.0 else 2
    eff_workers = min(max({int(gpu_workers)}, 1), max_w_ram)
    print(
        f'[Remote Colab V17] extract={{time.perf_counter()-t0:.1f}}s | torch={{torch.__version__}} '
        f'| cuda={{torch.cuda.is_available()}} | gpu={{gpu_name}} | ram={{ram_gb:.1f}}GB '
        f'| workers={{eff_workers}} (cap={{max_w_ram}}) | tf32_disabled={{tf32_off}}',
        flush=True,
    )
    assert torch.cuda.is_available(), 'Colab CUDA GPU required!'
    assert tf32_off, 'TF32 must be disabled for exact FP32 equivariance!'

    from roles.rsi_20261115.rl_crypto_next.train_v17_gpu import main as train_main
    train_main([
        '--device', 'cuda',
        '--gpu-workers', str(eff_workers),
        '--ckpt-dir', str(work / 'checkpoints/rl_crypto_next/v17'),{prior_flags}{only_fam_flags}
        '--bundle-dir', str(work / 'checkpoints/rl_crypto_next/bundles'),
        '--out-json', str(work / 'roles/rsi_20261115/runs/{out_json_name}'),
    ])

    out_tar = Path('/content/{out_tar_name}')
    for stale in glob.glob(str(out_tar) + '.dlpart_*'):
        try:
            os.remove(stale)
        except OSError:
            pass
    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in [
            'roles/rsi_20261115/runs/{out_json_name}',
            'roles/rsi_20261115/runs/{out_json_name}.sha256',
            'checkpoints/rl_crypto_next/v17',
        ]:
            p = work / rel
            if p.exists():
                tf.add(p, arcname=rel)

    # Split output tarball into {dl_chunk_mb:.2f}MB chunks with per-part & full SHA-256 manifest
    chunk_bytes = {dl_chunk_bytes}
    full_h = hashlib.sha256()
    parts_meta = []
    total_bytes = 0
    with out_tar.open('rb') as src:
        idx = 0
        while True:
            buf = src.read(chunk_bytes)
            if not buf:
                break
            full_h.update(buf)
            part_name = f'{{out_tar.name}}.dlpart_{{idx:05d}}'
            part_path = out_tar.parent / part_name
            part_path.write_bytes(buf)
            parts_meta.append({{
                'name': part_name,
                'bytes': len(buf),
                'sha256': hashlib.sha256(buf).hexdigest(),
            }})
            total_bytes += len(buf)
            idx += 1

    full_sha = full_h.hexdigest()
    manifest = {{
        'archive': out_tar.name,
        'total_bytes': total_bytes,
        'sha256': full_sha,
        'chunk_bytes': chunk_bytes,
        'parts': parts_meta,
    }}
    manifest_path = Path(str(out_tar) + '.manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(
        f'[Remote Colab ALL DONE] archive={{out_tar}} ({{total_bytes / 1e6:.2f}} MB) '
        f'parts={{len(parts_meta)}} sha256={{full_sha[:16]}}',
        flush=True,
    )


if __name__ == '__main__':
    _run_main()
"""


def prepare_v17_colab_artifacts(
    *,
    reuse_bundles: bool = False,
    only_family: int | None = None,
    gpu_workers: int = 4,
    dl_chunk_mb: float = 1.5,
    include_prior_ckpts: bool | None = None,
    out_dir: Path = Path('/tmp'),
    bundle_dir: Path = BUNDLE_CACHE_DIR,
    ckpt_root: Path = NEXT_CKPT_ROOT,
) -> tuple[Path, Path]:
    """Prepare upload tarball & remote Python runner script locally (safe to call in tests without `colab`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = f'_f{int(only_family)}' if only_family is not None else ''
    inc_prior = (only_family is None) if include_prior_ckpts is None else bool(include_prior_ckpts)

    if reuse_bundles:
        archive_name = 'rl_crypto_v17_code_only.tar.gz' if not inc_prior else 'rl_crypto_v17_code.tar.gz'
    else:
        archive_name = 'rl_crypto_v17_upload_noprior.tar.gz' if not inc_prior else 'rl_crypto_v17_upload.tar.gz'

    out_json_name = (
        f'rl_crypto_v17_fam{int(only_family)}_results.json'
        if only_family is not None
        else 'rl_crypto_v17_results.json'
    )
    out_tar_name = (
        f'rl_crypto_v17_fam{int(only_family)}_outputs.tar.gz'
        if only_family is not None
        else 'rl_crypto_v17_outputs.tar.gz'
    )

    upload_tar = out_dir / archive_name
    package_v17_upload(
        upload_tar,
        include_bundles=not reuse_bundles,
        include_prior_ckpts=inc_prior,
        bundle_dir=bundle_dir,
        ckpt_root=ckpt_root,
    )
    remote_py = out_dir / f'rl_crypto_v17{suf}_remote_exec.py'
    remote_py.write_text(
        build_remote_v17_runner_script(
            archive_name=archive_name,
            out_tar_name=out_tar_name,
            out_json_name=out_json_name,
            reuse_bundles=reuse_bundles,
            only_family=only_family,
            gpu_workers=gpu_workers,
            dl_chunk_mb=dl_chunk_mb,
        ).strip() + '\n',
        encoding='utf-8',
    )
    print(f'[Colab Prepared V17{suf}] upload={upload_tar} | script={remote_py}', flush=True)
    return upload_tar, remote_py


# ==============================================================================
# Colab CLI Transport Helpers (Chunked Upload, Detached Poll, Chunked SHA-256 Download)
# ==============================================================================
def _list_server_sessions(*, retries: int = 5) -> dict[str, str]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            p = subprocess.run(
                [str(COLAB_BIN), 'sessions'],
                capture_output=True, text=True, check=True, timeout=35, env=_colab_env(),
            )
            txt = (p.stdout or '') + '\n' + (p.stderr or '')
            return {ep: name.strip() for name, ep in _SESSION_LINE_RE.findall(txt)}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            if attempt < retries:
                time.sleep(_jittered_delay(attempt, base=2.0, cap=20.0))
    assert last_err is not None
    raise last_err


def _unassign_endpoint(endpoint: str) -> None:
    if not COLAB_PYTHON.is_file():
        return
    for attempt in range(1, 4):
        p = subprocess.run(
            [str(COLAB_PYTHON), '-c', f'from colab_cli.common import state; state.client.unassign({endpoint!r})'],
            capture_output=True, text=True, check=False, timeout=35, env=_colab_env(),
        )
        if p.returncode == 0:
            return
        time.sleep(_jittered_delay(attempt, base=2.0, cap=12.0))


def _exec_with_retries(session: str, script_path: Path, *, timeout: float = 45, retries: int = 5) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [str(COLAB_BIN), 'exec', '-s', session, '--timeout', str(timeout), '-f', str(script_path)],
                check=True, timeout=max(int(timeout) + 30, 60) if timeout > 0 else None, env=_colab_env(),
            )
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            wait_s = _jittered_delay(attempt, base=3.0, cap=25.0)
            print(f'[Colab Exec Retry {attempt}/{retries}] {script_path.name} failed; sleeping {wait_s:.1f}s...', flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _upload_with_retries(session: str, local_path: Path, remote_path: str, *, retries: int = 7, timeout: float = 180.0) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [str(COLAB_BIN), 'upload', '-s', session, str(local_path), remote_path],
                capture_output=True, text=True, check=True, timeout=timeout, env=_colab_env(),
            )
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            last_err = e
            err_txt = getattr(e, 'stderr', '') or getattr(e, 'stdout', '') or str(e)
            if _is_permanent_colab_error(str(err_txt)):
                raise
            wait_s = _jittered_delay(attempt, base=3.0, cap=40.0)
            print(f'[Colab Upload Retry {attempt}/{retries}] {local_path.name} failed; sleeping {wait_s:.1f}s...', flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _download_with_retries(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    retries: int = 7,
    timeout: float = 120.0,
    expected_sha256: str | None = None,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_name(f'.{local_path.name}.tmp.{os.getpid()}')
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            tmp.unlink(missing_ok=True)
            subprocess.run(
                [str(COLAB_BIN), 'download', '-s', session, remote_path, str(tmp)],
                capture_output=True, text=True, check=True, timeout=timeout, env=_colab_env(),
            )
            if expected_sha256 is not None:
                got = _sha256_file(tmp)
                if got != expected_sha256:
                    raise ValueError(f'Chunk SHA-256 mismatch for {remote_path}: {got} != {expected_sha256}')
            os.replace(tmp, local_path)
            return
        except Exception as e:
            tmp.unlink(missing_ok=True)
            last_err = e
            err_txt = getattr(e, 'stderr', '') or getattr(e, 'stdout', '') or str(e)
            if _is_permanent_colab_error(str(err_txt)):
                raise
            wait_s = _jittered_delay(attempt, base=3.0, cap=45.0)
            print(f'[Colab Download Retry {attempt}/{retries}] {remote_path} failed ({type(e).__name__}); sleeping {wait_s:.1f}s...', flush=True)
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
    """Upload archive in 5MB chunks with retries after cleaning stale remote parts."""
    size = local_path.stat().st_size
    chunk_bytes = max(int(chunk_mb), 1) * 1024 * 1024
    clean_py = Path(f'/tmp/colab_v17_clean_parts_{session}_{os.getpid()}.py')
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
    print(f'[Colab V17 Chunked Upload] {local_path.name} ({size / 1e6:.2f} MB) -> {n_parts} x {chunk_mb} MB chunks', flush=True)
    with TemporaryDirectory() as td:
        td_p = Path(td)
        with local_path.open('rb') as src:
            for idx in range(n_parts):
                buf = src.read(chunk_bytes)
                part_local = td_p / f'{local_path.name}.part_{idx:05d}'
                part_local.write_bytes(buf)
                part_remote = f'{remote_path}.part_{idx:05d}'
                _upload_with_retries(session, part_local, part_remote, retries=retries)
                remote_parts.append(part_remote)
                if (idx + 1) % 4 == 0 or (idx + 1) == n_parts:
                    print(f'  [Colab V17 Chunked Upload] {idx + 1}/{n_parts} chunks uploaded', flush=True)
    return remote_parts


def download_file_chunked_verified(
    session: str,
    remote_tar_path: str,
    local_tar_path: Path,
    *,
    retries: int = 7,
) -> str:
    """Download remote archive in 1.5MB resumable SHA-256 verified chunks and verify full tar.gz integrity."""
    local_tar_path.parent.mkdir(parents=True, exist_ok=True)
    part_dir = local_tar_path.parent / f'.{local_tar_path.name}_dlparts'
    part_dir.mkdir(parents=True, exist_ok=True)

    manifest_remote = f'{remote_tar_path}.manifest.json'
    manifest_local = part_dir / 'manifest.json'
    _download_with_retries(session, manifest_remote, manifest_local, retries=retries, timeout=60.0)
    manifest = json.loads(manifest_local.read_text(encoding='utf-8'))
    parts = manifest['parts']
    expected_full_sha = str(manifest['sha256'])
    total_mb = float(manifest['total_bytes']) / 1e6
    print(
        f'[Colab V17 Chunked Download] {manifest["archive"]} ({total_mb:.2f} MB) -> {len(parts)} chunks (SHA-256 verified)',
        flush=True,
    )

    remote_dir = str(Path(remote_tar_path).parent)
    local_parts: list[Path] = []
    for idx, pmeta in enumerate(parts):
        pname = str(pmeta['name'])
        psha = str(pmeta['sha256'])
        plocal = part_dir / pname
        if plocal.is_file() and _sha256_file(plocal) == psha:
            local_parts.append(plocal)
            continue
        _download_with_retries(
            session, f'{remote_dir}/{pname}', plocal, retries=retries, timeout=120.0, expected_sha256=psha
        )
        local_parts.append(plocal)
        if (idx + 1) % 5 == 0 or (idx + 1) == len(parts):
            print(f'  [Colab V17 Chunked Download] {idx + 1}/{len(parts)} verified chunks downloaded', flush=True)

    tmp_tar = local_tar_path.with_name(f'.{local_tar_path.name}.tmp.{os.getpid()}')
    try:
        full_h = hashlib.sha256()
        with tmp_tar.open('wb') as dst:
            for pl in local_parts:
                data = pl.read_bytes()
                full_h.update(data)
                dst.write(data)
        actual_sha = full_h.hexdigest()
        if actual_sha != expected_full_sha:
            raise AssertionError(f'Reassembled archive SHA-256 mismatch: {actual_sha} != {expected_full_sha}')
        with tarfile.open(tmp_tar, 'r:gz') as tf:
            tf.getmembers()
        os.replace(tmp_tar, local_tar_path)
    finally:
        tmp_tar.unlink(missing_ok=True)

    # Clean up temporary verified parts after atomic install
    for pl in local_parts:
        pl.unlink(missing_ok=True)
    manifest_local.unlink(missing_ok=True)
    try:
        part_dir.rmdir()
    except OSError:
        pass
    print(f'[Colab V17 Chunked Download OK] {local_tar_path} sha256={expected_full_sha[:16]}...', flush=True)
    return expected_full_sha


def poll_remote_v17_log(
    session: str,
    *,
    poll_sec: int = 25,
    keepalive_every_sec: int = 180,
    max_wait_sec: int = 10800,
    log_tag: str = '',
) -> None:
    suf = f'_{log_tag}' if log_tag else ''
    log_remote = f'/content/v17{suf}_train.log'
    err_remote = f'/content/v17{suf}_err.flag'
    local_log = Path(f'/tmp/v17{suf}_{session}_remote_train.log')
    local_log_tmp = Path(f'/tmp/.v17{suf}_{session}_remote_train.log.tmp.{os.getpid()}')
    ka_py = Path(f'/tmp/colab_v17_keepalive_{session}.py')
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
                    capture_output=True, text=True, check=False, timeout=35, env=_colab_env(),
                )
            except Exception:
                pass
            last_ka = time.monotonic()

        try:
            local_log_tmp.unlink(missing_ok=True)
            p_dl = subprocess.run(
                [str(COLAB_BIN), 'download', '-s', session, log_remote, str(local_log_tmp)],
                capture_output=True, text=True, check=False, timeout=45, env=_colab_env(),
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
                print(raw[printed_bytes:].decode('utf-8', errors='replace'), end='', flush=True)
                printed_bytes = len(raw)
            txt = raw.decode('utf-8', errors='replace')
            if '[Remote Colab ALL DONE]' in txt:
                return
            if 'Traceback (most recent call last):' in txt:
                p_err = subprocess.run(
                    [str(COLAB_BIN), 'download', '-s', session, err_remote, f'/tmp/v17{suf}_{session}_err.flag'],
                    capture_output=True, text=True, check=False, timeout=35, env=_colab_env(),
                )
                if p_err.returncode == 0:
                    raise RuntimeError(f'Remote V17{suf} training failed — see {local_log}')
        else:
            local_log_tmp.unlink(missing_ok=True)
            consec_dl_fail += 1
            if _is_permanent_colab_error(dl_err):
                raise RuntimeError(f'Colab session `{session}` lost permanently: {dl_err}')
            if consec_dl_fail >= 16:
                raise RuntimeError(f'Lost contact with Colab session `{session}` ({consec_dl_fail} failed polls): {dl_err}')

        if (time.monotonic() - t0) > max_wait_sec:
            raise TimeoutError(f'Remote V17{suf} training exceeded {max_wait_sec}s')
        time.sleep(poll_sec * random.uniform(0.85, 1.15))


def run_remote_v17_detached_and_poll(
    session: str,
    remote_script_path: str,
    *,
    poll_sec: int = 25,
    max_wait_sec: int = 10800,
    log_tag: str = '',
) -> None:
    """Idempotently launch detached V17 remote training under `setsid` and poll log via HTTPS."""
    suf = f'_{log_tag}' if log_tag else ''
    run_id = uuid.uuid4().hex[:12]
    log_remote = f'/content/v17{suf}_train.log'
    done_remote = f'/content/v17{suf}_done.flag'
    err_remote = f'/content/v17{suf}_err.flag'
    pid_remote = f'/content/v17{suf}_train.pid'
    rid_remote = f'/content/v17{suf}_run.id'
    lock_remote = f'/content/v17{suf}_launch.lock'
    launcher_local = Path(f'/tmp/colab_launch_v17{suf}_{session}_{run_id}_bg.py')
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
        f"        subprocess.run(['pkill', '-9', '-f', 'rl_crypto_v17'], check=False)\n"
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
    poll_remote_v17_log(session, poll_sec=poll_sec, max_wait_sec=max_wait_sec, log_tag=log_tag)


def verify_downloaded_v17(
    *,
    runs_dir: Path = NEXT_RUNS_DIR,
    only_family: int | None = None,
) -> dict[str, Any]:
    """Verify downloaded V17 Colab GPU results SHA-256, data_sha256, TF32=False, and 0.00e+00 equivariance."""
    res_name = f'rl_crypto_v17_fam{int(only_family)}_results.json' if only_family is not None else 'rl_crypto_v17_results.json'
    res_path = runs_dir / res_name
    sha_path = res_path.with_suffix('.json.sha256')
    if not res_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError(f'Missing V17 results or sha256 sidecar under {runs_dir} ({res_name})')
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

    tag = f'V17 fam{int(only_family)}' if only_family is not None else 'V17'
    print(
        f'[Colab Audit {tag} OK] gpu={rep["gpu_name"]} | dims=({rep.get("odd_dim")}o/{rep.get("even_dim")}e) '
        f'| sha256={actual_sha[:16]}... | families={len(rep.get("families", {}))} (all 0.00e+00 FP32)',
        flush=True,
    )
    return rep


def check_v17_colab_health() -> dict[str, Any]:
    """Verify colab CLI binary, auth, balance, and local V17 code/bundles without renting a GPU."""
    if not COLAB_BIN.is_file():
        raise FileNotFoundError(f'colab CLI not found at {COLAB_BIN}')
    req_files = [
        PKG_DIR / 'models_v17_gpu.py',
        PKG_DIR / 'train_v17_gpu.py',
        BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz',
        BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz',
    ]
    for req in req_files:
        if not req.is_file():
            raise FileNotFoundError(f'Missing required local V17 file: {req}')

    ver = subprocess.run([str(COLAB_BIN), 'version'], capture_output=True, text=True, check=True).stdout.strip()
    sess = subprocess.run([str(COLAB_BIN), 'sessions'], capture_output=True, text=True, check=False).stdout.strip()
    usage = subprocess.run([str(COLAB_BIN), 'usage'], capture_output=True, text=True, check=False).stdout.strip()
    https_proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or ''
    ssl_cert = os.environ.get('SSL_CERT_FILE') or ''
    sandbox_ws_blocked = ('127.0.0.1:' in https_proxy) and ('proxy_cert_' in ssl_cert)

    print(f'[Colab V17 Health] bin={COLAB_BIN} | {ver}', flush=True)
    print(f'[Colab Sessions]\n{sess}', flush=True)
    print(f'[Colab Usage]\n{usage}', flush=True)
    return {'colab_bin': str(COLAB_BIN), 'version': ver, 'sandbox_ws_blocked': sandbox_ws_blocked}


def attach_poll_and_download_v17(
    *,
    session: str = 'rl-crypto-v17-gpu',
    keep_session: bool = False,
    only_family: int | None = None,
    max_wait_sec: int = 10800,
) -> dict[str, Any]:
    log_tag = f'fam{int(only_family)}' if only_family is not None else ''
    out_tar_name = f'rl_crypto_v17_fam{int(only_family)}_outputs.tar.gz' if only_family is not None else 'rl_crypto_v17_outputs.tar.gz'
    output_tar = Path(f'/tmp/{out_tar_name}')
    failed = False
    training_done = False
    try:
        poll_remote_v17_log(session, poll_sec=30, max_wait_sec=max_wait_sec, log_tag=log_tag)
        training_done = True
        download_file_chunked_verified(session, f'/content/{out_tar_name}', output_tar, retries=7)
        with tarfile.open(output_tar, 'r:gz') as tf:
            tf.extractall(ROOT)
        print(f'[Colab:{session}] Extracted V17 {log_tag} outputs cleanly into {ROOT}.', flush=True)
        verify_downloaded_v17(only_family=only_family)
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
            subprocess.run([str(COLAB_BIN), 'stop', '-s', session], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'sessions'], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'usage'], check=False, env=_colab_env())
    return {'only_family': only_family, 'output_tar': str(output_tar)}


def run_colab_v17(
    *,
    session: str = 'rl-crypto-v17-gpu',
    preferred_gpus: tuple[str, ...] = ('L4', 'A100', 'T4'),
    alloc_timeout_sec: int = 60,
    keep_session: bool = False,
    reuse_bundles: bool = False,
    existing_session: bool = False,
    only_family: int | None = None,
    gpu_workers: int = 4,
    chunk_mb: int = 5,
    dl_chunk_mb: float = 1.5,
    skip_repack: bool = False,
    include_prior_ckpts: bool | None = None,
) -> dict[str, Any]:
    health = check_v17_colab_health()
    if health['sandbox_ws_blocked']:
        raise RuntimeError('Detected WebSocket-blocking sandbox proxy; run from standard macOS Terminal.')

    log_tag = f'fam{int(only_family)}' if only_family is not None else ''
    inc_prior = (only_family is None) if include_prior_ckpts is None else bool(include_prior_ckpts)
    if reuse_bundles:
        archive_name = 'rl_crypto_v17_code_only.tar.gz' if not inc_prior else 'rl_crypto_v17_code.tar.gz'
    else:
        archive_name = 'rl_crypto_v17_upload_noprior.tar.gz' if not inc_prior else 'rl_crypto_v17_upload.tar.gz'
    out_json_name = f'rl_crypto_v17_fam{int(only_family)}_results.json' if only_family is not None else 'rl_crypto_v17_results.json'
    out_tar_name = f'rl_crypto_v17_fam{int(only_family)}_outputs.tar.gz' if only_family is not None else 'rl_crypto_v17_outputs.tar.gz'

    if skip_repack and Path(f'/tmp/{archive_name}').is_file():
        upload_tar = Path(f'/tmp/{archive_name}')
        suf = f'_f{int(only_family)}' if only_family is not None else ''
        remote_py = Path(f'/tmp/rl_crypto_v17{suf}_remote_exec.py')
        remote_py.write_text(
            build_remote_v17_runner_script(
                archive_name=archive_name,
                out_tar_name=out_tar_name,
                out_json_name=out_json_name,
                reuse_bundles=reuse_bundles,
                only_family=only_family,
                gpu_workers=gpu_workers,
                dl_chunk_mb=dl_chunk_mb,
            ).strip() + '\n',
            encoding='utf-8',
        )
    else:
        upload_tar, remote_py = prepare_v17_colab_artifacts(
            reuse_bundles=reuse_bundles,
            only_family=only_family,
            gpu_workers=gpu_workers,
            dl_chunk_mb=dl_chunk_mb,
            include_prior_ckpts=inc_prior,
        )

    output_tar = Path(f'/tmp/{out_tar_name}')
    probe_py = Path(f'/tmp/colab_v17_probe_{session}_{os.getpid()}.py')
    probe_py.write_text(
        "import torch; print('COLAB_V17_EXEC_OK', torch.cuda.is_available(), "
        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n",
        encoding='utf-8',
    )

    chosen_gpu = 'REUSED' if (reuse_bundles or existing_session) else None
    failed = False
    training_done = False
    try:
        if not (reuse_bundles or existing_session):
            with _file_lock(Path('/tmp/colab_gpu_alloc.lock')):
                subprocess.run([str(COLAB_BIN), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
                before_eps = set(_list_server_sessions())
                for gpu in preferred_gpus:
                    for alloc_try in (1, 2):
                        print(f'[Colab:{session}] Attempting `colab new --gpu {gpu} -s {session}` (try {alloc_try}/2)...', flush=True)
                        try:
                            p = subprocess.run(
                                [str(COLAB_BIN), 'new', '--gpu', gpu, '-s', session],
                                text=True, timeout=alloc_timeout_sec, env=_colab_env(),
                            )
                            if p.returncode == 0:
                                chosen_gpu = gpu
                                break
                        except subprocess.TimeoutExpired:
                            print(f'[Colab:{session}] Timed out waiting for {gpu}; cleaning up...', flush=True)
                        subprocess.run([str(COLAB_BIN), 'stop', '-s', session], capture_output=True, text=True, check=False, env=_colab_env())
                        try:
                            after_map = _list_server_sessions()
                            for orphan, label in sorted(after_map.items()):
                                if label == '?' and orphan not in before_eps:
                                    _unassign_endpoint(orphan)
                        except Exception:
                            pass
                        if chosen_gpu is None and alloc_try == 1:
                            time.sleep(3.0)
                    if chosen_gpu is not None:
                        break
                if chosen_gpu is None:
                    raise RuntimeError(f'Failed to allocate any Colab GPU from {preferred_gpus}')

        subprocess.run([str(COLAB_BIN), 'sessions'], check=False, env=_colab_env())
        try:
            _exec_with_retries(session, probe_py, timeout=30, retries=5)
        finally:
            probe_py.unlink(missing_ok=True)

        upload_file_chunked(session, upload_tar, f'/content/{upload_tar.name}', chunk_mb=chunk_mb, retries=7)
        _upload_with_retries(session, remote_py, f'/content/{remote_py.name}', retries=7)

        print(f'[Colab:{session}] Launching detached remote V17 {log_tag} GPU training & polling HTTPS log...', flush=True)
        run_remote_v17_detached_and_poll(session, f'/content/{remote_py.name}', poll_sec=25, log_tag=log_tag)
        training_done = True

        download_file_chunked_verified(session, f'/content/{out_tar_name}', output_tar, retries=7)
        with tarfile.open(output_tar, 'r:gz') as tf:
            tf.extractall(ROOT)
        print(f'[Colab:{session}] Extracted V17 {log_tag} outputs cleanly into {ROOT}.', flush=True)
        verify_downloaded_v17(only_family=only_family)
    except Exception:
        failed = True
        raise
    finally:
        probe_py.unlink(missing_ok=True)
        if failed and training_done:
            print(
                f'[Colab:{session}] WARNING: Post-training download/verify failed; keeping `{session}` alive '
                f'for recovery via `--attach-poll --session {session}`.',
                flush=True,
            )
        elif failed or not keep_session:
            subprocess.run([str(COLAB_BIN), 'stop', '-s', session], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'sessions'], check=False, env=_colab_env())
            subprocess.run([str(COLAB_BIN), 'usage'], check=False, env=_colab_env())

    return {'gpu': chosen_gpu, 'session': session, 'only_family': only_family, 'output_tar': str(output_tar)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='RL Crypto V17 Grand Synthesis Colab GPU Launcher')
    parser.add_argument('--session', type=str, default='rl-crypto-v17-gpu')
    parser.add_argument('--gpu', type=str, default='L4,A100,T4', help='Comma-separated GPU fallback order')
    parser.add_argument('--only-family', type=int, default=None, help='0-based V17 family index (0..3)')
    parser.add_argument('--gpu-workers', type=int, default=4, help='Max GPU workers (guarded by host RAM >=24GB?4:2)')
    parser.add_argument('--reuse-bundles', '--reuse-session', dest='reuse_bundles', action='store_true',
                        help='Reuse existing Colab session & /content/rl_work bundles (upload code only)')
    parser.add_argument('--existing-session', action='store_true', help='Use existing live session with full upload')
    parser.add_argument('--skip-repack', action='store_true', help='Reuse already-packed upload tar in /tmp')
    parser.add_argument('--no-prior-ckpts', action='store_true', help='Exclude frozen V7..V16 checkpoints from upload tar')
    parser.add_argument('--chunk-mb', type=int, default=5, help='Upload chunk size in MB')
    parser.add_argument('--dl-chunk-mb', type=float, default=1.5, help='Output download chunk size in MB (SHA-256 verified)')
    parser.add_argument('--alloc-timeout', type=int, default=60)
    parser.add_argument('--keep-session', action='store_true')
    parser.add_argument('--check', action='store_true', help='Verify local V17 readiness & Colab CLI health')
    parser.add_argument('--pack-only', action='store_true', help='Build upload tarball & remote runner script without launching')
    parser.add_argument('--attach-poll', action='store_true', help='Attach to running remote V17 job, poll, download & verify')
    args = parser.parse_args(argv)

    gpus = tuple(g.strip().upper() for g in args.gpu.split(',') if g.strip())
    inc_prior = False if args.no_prior_ckpts else None
    if args.check:
        check_v17_colab_health()
    elif args.attach_poll:
        attach_poll_and_download_v17(session=args.session, keep_session=args.keep_session, only_family=args.only_family)
    elif args.pack_only:
        prepare_v17_colab_artifacts(
            reuse_bundles=args.reuse_bundles,
            only_family=args.only_family,
            gpu_workers=args.gpu_workers,
            dl_chunk_mb=args.dl_chunk_mb,
            include_prior_ckpts=inc_prior,
        )
    else:
        run_colab_v17(
            session=args.session,
            preferred_gpus=gpus,
            alloc_timeout_sec=args.alloc_timeout,
            keep_session=args.keep_session,
            reuse_bundles=args.reuse_bundles,
            existing_session=args.existing_session,
            only_family=args.only_family,
            gpu_workers=args.gpu_workers,
            chunk_mb=args.chunk_mb,
            dl_chunk_mb=args.dl_chunk_mb,
            skip_repack=args.skip_repack,
            include_prior_ckpts=inc_prior,
        )


if __name__ == '__main__':
    main()

"""Hardened Google Colab L4/A100 Launcher for Agent 19 (`1+2+3 -> 4` Data Expansion & V18 4-Arm A/B).

Zero large Mac-to-Colab uploads (< 2 MB pure code tar!):
  - Colab fetches 220+ Binance USDT-M perps, Spot klines, OKX Funding, Deribit BTC/ETH DVOL,
    and DefiLlama Stablecoins directly from public endpoints inside the cloud VM.
  - Runs Zero-Param Signal & IC Verification BEFORE RL.
  - Runs Controlled 4-Arm L4 GPU V18 Training (`Arm0..Arm3`, `tf32_disabled=True`) across `u16`, `u44`, `holdout32`.
  - Downloads compact SHA-256 verified JSON reports + OOS weights (`~4 MB` total) to
    `opt_lab/agent19_data_expansion/colab_outputs/`.
  - Guarantees `colab stop -s <session>` cleanup in `finally` (NEVER touches external `[?]` sessions!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time

REPO_ROOT = Path(__file__).resolve().parents[5]
AGENT19_DIR = Path(__file__).resolve().parent
COLAB_BIN = Path(os.environ.get('COLAB_BIN', '/Users/jiangzhiwei/.local/bin/colab'))

# Minimal pure-code closure needed on Colab (ZERO .git, ZERO data/, ZERO blind/overfit audits!)
ROOT_CLOSURE_FILES: tuple[str, ...] = (
    'accounting.py',
    'config.py',
    'config_rl.py',
    'data_loader.py',
    'features.py',
    'nn_core.py',
    'tft_ablation_data.py',
    'universe.py',
    'xs_features.py',
    'xs_seq.py',
    'docs/tft_ablation_20261108/protocol.json',
)

CODE_DIRS_PURE_PY: tuple[str, ...] = (
    'roles',
    'roles/rsi_20261115',
    'roles/rsi_20261115/multi_asset',
    'roles/rsi_20261115/rl_crypto_next',
    'roles/rsi_20261115/rl_crypto_next/opt_lab',
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent03_v17_features',
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent06_architecture',
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent07_ensemble_risk',
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent15_static_bias_decomposer',
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent18_tail_risk_drawdown_control',
    'roles/rsi_20261115/rl_crypto_next/opt_lab/agent19_data_expansion',
)


def pack_pure_code_tar(out_tar: Path) -> tuple[Path, int]:
    """Pack strict minimal pure-Python closure (< 2 MB, zero data/credentials/audits)."""
    members: list[Path] = []
    for rel in ROOT_CLOSURE_FILES:
        p = REPO_ROOT / rel
        if p.is_file():
            members.append(p)
    for d_rel in CODE_DIRS_PURE_PY:
        d = REPO_ROOT / d_rel
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix == '.py':
                members.append(f)

    # Deduplicate & assert zero forbidden paths
    uniq = sorted(set(members))
    for p in uniq:
        s = str(p.relative_to(REPO_ROOT))
        for bad in ('.git', '.env', 'blind_oos_audit', 'overfit_audit', 'data/', 'checkpoints/'):
            if bad in s:
                raise RuntimeError(f'Forbidden path in code tar: {s}')

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, 'w:gz') as tf:
        for p in uniq:
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
    return out_tar, len(uniq)


def verify_clean_import_closure(tar_path: Path) -> None:
    """Extract code tar into clean /tmp dir and verify all agent19 modules import cleanly with ZERO repo leakage."""
    with tempfile.TemporaryDirectory(prefix='agent19_closure_') as td:
        with tarfile.open(tar_path, 'r:gz') as tf:
            tf.extractall(td)
        cmd = [
            sys.executable,
            '-c',
            (
                'import sys; sys.path.insert(0, "."); '
                'import roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.expanded_data_builder as b; '
                'import roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.train_v18_expanded_gpu as t; '
                'assert len(b.RESERVED_EXCLUDED_SYMBOLS) == 16; '
                'assert len(t.DEFAULT_4_ARMS) == 4; '
                'print("CLEAN_IMPORT_CLOSURE_OK")'
            ),
        ]
        env = dict(os.environ)
        env['PYTHONPATH'] = td
        res = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=30)
        if res.returncode != 0 or 'CLEAN_IMPORT_CLOSURE_OK' not in res.stdout:
            raise RuntimeError(f'Clean import closure failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}')


def build_remote_runner_source(
    *,
    code_tar_name: str,
    target_coins: int,
    holdout_n: int,
    okx_top_n: int,
    fetch_workers: int,
    gpu_workers: int,
    n_seeds: int,
    iters: int,
    out_tar_name: str,
    stage: str = 'all',
) -> str:
    """Generate clean, dedented, compile()-verified remote runner script for Colab GPU/CPU."""
    run_train_block = ''
    if stage == 'all':
        run_train_block = textwrap.dedent(f"""
        # Stage 2: Controlled 4-Arm GPU V18 Training & 3-Universe Evaluation
        cmd_train = [
            sys.executable, '-m',
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.train_v18_expanded_gpu',
            '--data-dir', str(data_dir),
            '--out-dir', str(out_dir),
            '--gpu-workers', '{int(gpu_workers)}',
            '--n-seeds', '{int(n_seeds)}',
            '--iters', '{int(iters)}',
        ]
        rc2 = subprocess.run(cmd_train, cwd=str(work), env=env).returncode
        if rc2 != 0:
            raise SystemExit(f'Agent19 GPU training failed rc={{rc2}}')
        """).strip()
    else:
        run_train_block = "print('[Remote Agent19] stage=data_only: skipping GPU RL training.', flush=True)"

    src = textwrap.dedent(f"""
        import hashlib
        import json
        import os
        import subprocess
        import sys
        import tarfile
        import time
        from pathlib import Path

        t0 = time.time()
        work = Path('/content/agent19_work')
        work.mkdir(parents=True, exist_ok=True)
        data_dir = Path('/content/v18_expanded_data')
        out_dir = Path('/content/v18_expanded_out')
        data_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        with tarfile.open('/content/{code_tar_name}', 'r:gz') as tf:
            try:
                tf.extractall(work, filter='data')
            except TypeError:
                tf.extractall(work)

        import torch
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / float(1024 ** 3)
        print(
            f'[Remote Agent19] extract={{time.time()-t0:.1f}}s | torch={{torch.__version__}} | '
            f'cuda={{torch.cuda.is_available()}} | gpu={{gpu_name}} | ram={{ram_gb:.1f}}GB | '
            f'tf32_disabled={{(not torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else True}}',
            flush=True,
        )

        env = dict(os.environ)
        env['PYTHONPATH'] = str(work)
        env['PYTHONUNBUFFERED'] = '1'
        _exit_code = 0
        try:
            # Stage 1: Fetch 220+ Perps + Spot + Hyperliquid Funding + Deribit DVOL + DefiLlama + Zero-Param IC Audit
            cmd_data = [
                sys.executable, '-m',
                'roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.expanded_data_builder',
                '--out-dir', str(data_dir),
                '--target-coins', '{int(target_coins)}',
                '--holdout-n', '{int(holdout_n)}',
                '--okx-top-n', '{int(okx_top_n)}',
                '--workers', '{int(fetch_workers)}',
            ]
            rc1 = subprocess.run(cmd_data, cwd=str(work), env=env).returncode
            if rc1 != 0:
                _exit_code = rc1
                raise SystemExit(f'Agent19 data fetch failed rc={{rc1}}')

    """).lstrip() + textwrap.indent(run_train_block, '    ') + "\n\n" + textwrap.dedent(f"""
            # Stage 3: Pack compact verified outputs (JSON reports + OOS weights only, ~4-6 MB!)
            out_tar = Path('/content/{out_tar_name}')
            with tarfile.open(out_tar, 'w:gz') as tf:
                for p in sorted(out_dir.iterdir()):
                    if p.is_file():
                        tf.add(p, arcname=p.name)
                dr = data_dir / 'expanded_data_report.json'
                if dr.is_file():
                    tf.add(dr, arcname=dr.name)

            sha = hashlib.sha256(out_tar.read_bytes()).hexdigest()
            Path('/content/{out_tar_name}.sha256').write_text(f'{{sha}}  {out_tar_name}\\n', encoding='utf-8')
            print(f'[Remote Agent19 ALL DONE] archive={{out_tar}} size={{out_tar.stat().st_size/1e6:.2f}}MB sha256={{sha[:16]}}', flush=True)
        except BaseException:
            if _exit_code == 0:
                _exit_code = 1
            raise
        finally:
            Path('/content/agent19_run.done').write_text(str(_exit_code), encoding='utf-8')
    """).lstrip()
    compile(src, '<remote_agent19_runner>', 'exec')
    return src


def _run_colab(args: list[str], *, check: bool = True, timeout: float = 120.0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.setdefault('HTTPS_PROXY', 'http://127.0.0.1:7890')
    return subprocess.run(
        [str(COLAB_BIN), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def _session_exists(session: str) -> bool:
    """Check if our exact named session exists without touching any external `[?]` sessions."""
    try:
        res = _run_colab(['sessions'], check=False, timeout=30.0)
        return res.returncode == 0 and f'[{session}]' in res.stdout
    except Exception:
        return False


def launch_on_colab(args: argparse.Namespace) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix='agent19_colab_'))
    code_tar = tmp_dir / 'agent19_code.tar.gz'
    remote_script = tmp_dir / 'agent19_remote_exec.py'
    launcher_script = tmp_dir / 'agent19_detached_launch.py'
    out_tar_name = 'agent19_expanded_outputs.tar.gz'
    session = args.session
    allocated = False

    try:
        _, n_files = pack_pure_code_tar(code_tar)
        verify_clean_import_closure(code_tar)
        print(f'[Agent19 Preflight] CLEAN_IMPORT_CLOSURE_OK | tar={code_tar.stat().st_size/1e6:.2f} MB ({n_files} files)', flush=True)

        remote_src = build_remote_runner_source(
            code_tar_name=code_tar.name,
            target_coins=args.target_coins,
            holdout_n=args.holdout_n,
            okx_top_n=args.okx_top_n,
            fetch_workers=args.fetch_workers,
            gpu_workers=args.gpu_workers,
            n_seeds=args.n_seeds,
            iters=args.iters,
            stage=args.stage,
            out_tar_name=out_tar_name,
        )
        remote_script.write_text(remote_src, encoding='utf-8')

        if args.preflight_only:
            print('[Agent19 Preflight] --preflight-only PASSED cleanly.', flush=True)
            return

        if args.existing_session:
            if not _session_exists(session):
                raise RuntimeError(f'--existing-session requested, but [{session}] not found in `colab sessions`.')
            allocated = True
            print(f'[Agent19:{session}] Reusing existing Colab session [{session}].', flush=True)
        elif args.runtime == 'cpu':
            print(f'[Agent19:{session}] Attempting `colab new -s {session}` (CPU runtime)...', flush=True)
            for attempt in range(1, args.alloc_retries + 1):
                try:
                    res = _run_colab(['new', '-s', session], check=False, timeout=90.0)
                    if res.returncode == 0:
                        allocated = True
                        print(res.stdout.strip(), flush=True)
                        break
                    print(f'  CPU attempt {attempt} unavailable: {(res.stderr or res.stdout).strip()[:200]}', flush=True)
                except subprocess.TimeoutExpired:
                    print(f'  CPU attempt {attempt} timed out (checking `colab sessions`)...', flush=True)
                    if _session_exists(session):
                        allocated = True
                        print(f'  Session [{session}] appeared after timeout; reusing.', flush=True)
                        break
                if attempt < args.alloc_retries:
                    time.sleep(args.alloc_retry_sec)
            if not allocated:
                raise RuntimeError('Failed to allocate Colab CPU session.')
        else:
            # Allocate GPU session with ordered fallback list (L4, T4, A100) + --high-mem + staggered retry backoff
            gpus = [g.strip() for g in args.gpu.split(',') if g.strip()]
            for attempt in range(1, args.alloc_retries + 1):
                for g in gpus:
                    cmd_new = ['new', '--gpu', g, '-s', session]
                    if args.high_mem:
                        cmd_new.append('--high-mem')
                    print(f'[Agent19:{session}] Attempt {attempt}/{args.alloc_retries}: `colab {" ".join(cmd_new)}`...', flush=True)
                    try:
                        res = _run_colab(cmd_new, check=False, timeout=90.0)
                        if res.returncode == 0:
                            allocated = True
                            print(res.stdout.strip(), flush=True)
                            break
                        print(f'  GPU {g} unavailable: {(res.stderr or res.stdout).strip()[:200]}', flush=True)
                    except subprocess.TimeoutExpired:
                        print(f'  GPU {g} timed out at 90s (checking `colab sessions`)...', flush=True)
                        if _session_exists(session):
                            allocated = True
                            print(f'  Session [{session}] appeared after timeout; reusing.', flush=True)
                            break
                    time.sleep(5)
                if allocated:
                    break
                if attempt < args.alloc_retries:
                    print(f'  All GPUs busy; backing off {args.alloc_retry_sec}s before retry {attempt + 1}...', flush=True)
                    time.sleep(args.alloc_retry_sec)
            if not allocated:
                raise RuntimeError(f'Failed to allocate Colab GPU from {gpus} after {args.alloc_retries} attempts.')

        # Upload tiny code tar (< 2 MB) & remote script
        _run_colab(['upload', '-s', session, str(code_tar), f'/content/{code_tar.name}'], timeout=120.0)
        _run_colab(['upload', '-s', session, str(remote_script), '/content/agent19_remote_exec.py'], timeout=60.0)

        # Detached launch via `-f <script>` (survives transient HTTPS glitches)
        det_src = textwrap.dedent("""
            import os, subprocess, sys
            for f in ('/content/agent19_run.done', '/content/agent19_run.pid'):
                if os.path.exists(f):
                    os.remove(f)
            log = open('/content/agent19_run.log', 'w')
            p = subprocess.Popen(
                [sys.executable, '-u', '/content/agent19_remote_exec.py'],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            with open('/content/agent19_run.pid', 'w') as pf:
                pf.write(str(p.pid))
            print(f'LAUNCHED_AGENT19_PID {p.pid}', flush=True)
        """).lstrip()
        compile(det_src, '<detached_launch>', 'exec')
        launcher_script.write_text(det_src, encoding='utf-8')
        lres = _run_colab(['exec', '-s', session, '-f', str(launcher_script)], timeout=60.0)
        print(lres.stdout.strip(), flush=True)

        # Poll remote log cleanly until `[Remote Agent19 ALL DONE]` or process exit (zombie-safe!)
        poll_script = tmp_dir / 'agent19_poll.py'
        last_len = 0
        done_ok = False
        t_start = time.time()
        while time.time() - t_start < args.max_wait_sec:
            time.sleep(20)
            psrc = textwrap.dedent(f"""
                import os
                p = '/content/agent19_run.log'
                txt = open(p, errors='replace').read() if os.path.exists(p) else ''
                done_flag = os.path.exists('/content/agent19_run.done')
                pid_s = open('/content/agent19_run.pid').read().strip() if os.path.exists('/content/agent19_run.pid') else ''
                alive = False
                if not done_flag and pid_s.isdigit():
                    try:
                        os.kill(int(pid_s), 0)
                        st_path = f'/proc/{{pid_s}}/stat'
                        if os.path.exists(st_path):
                            st_txt = open(st_path).read()
                            rp = st_txt.rfind(')')
                            state = st_txt[rp + 2:rp + 3] if rp >= 0 else ''
                            alive = (state != 'Z')
                        else:
                            alive = True
                    except OSError:
                        alive = False
                print(f'__META__ len={{len(txt)}} alive={{alive}} done_flag={{done_flag}}')
                print(txt[{last_len}:], end='')
            """).lstrip()
            poll_script.write_text(psrc, encoding='utf-8')
            try:
                pr = _run_colab(['exec', '-s', session, '-f', str(poll_script)], check=False, timeout=60.0)
            except subprocess.TimeoutExpired:
                print('  [Poll retry] colab exec timed out; retrying...', flush=True)
                continue
            if pr.returncode != 0:
                print(f'  [Poll retry] rc={pr.returncode}', flush=True)
                continue
            out = pr.stdout
            nl = out.find('\n')
            meta_line = out[:nl] if nl >= 0 else out
            delta = out[nl + 1:] if nl >= 0 else ''
            if delta:
                print(delta, end='', flush=True)
            if 'len=' in meta_line:
                try:
                    last_len = int(meta_line.split('len=')[1].split()[0])
                except Exception:
                    pass
            if '[Remote Agent19 ALL DONE]' in delta:
                done_ok = True
                break
            if 'alive=False' in meta_line:
                if '[Remote Agent19 ALL DONE]' in out:
                    done_ok = True
                break

        if not done_ok:
            raise RuntimeError('Remote Agent 19 job ended without [Remote Agent19 ALL DONE] sentinel.')

        # Download & SHA-256 verify compact output archive
        dl_tar = tmp_dir / out_tar_name
        dl_sha = tmp_dir / f'{out_tar_name}.sha256'
        _run_colab(['download', '-s', session, f'/content/{out_tar_name}', str(dl_tar)], timeout=180.0)
        _run_colab(['download', '-s', session, f'/content/{out_tar_name}.sha256', str(dl_sha)], timeout=60.0)
        want_sha = dl_sha.read_text(encoding='utf-8').strip().split()[0]
        got_sha = hashlib.sha256(dl_tar.read_bytes()).hexdigest()
        if want_sha != got_sha:
            raise RuntimeError(f'SHA-256 mismatch on download: want={want_sha} got={got_sha}')

        dest = AGENT19_DIR / 'colab_outputs'
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dl_tar, 'r:gz') as tf:
            tf.extractall(dest)
        print(f'[Agent19 Download OK] sha256={got_sha[:16]}... -> {dest}', flush=True)
    finally:
        if allocated and not args.keep_session:
            print(f'[Agent19] Releasing Colab session {session}...', flush=True)
            try:
                sres = _run_colab(['stop', '-s', session], check=False, timeout=60.0)
                print((sres.stdout or sres.stderr).strip(), flush=True)
            except Exception as exc:
                print(f'  Warning releasing session {session}: {exc}', flush=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Agent 19 Colab GPU/CPU Launcher')
    ap.add_argument('--session', type=str, default='quant-v18-expand-gpu')
    ap.add_argument('--runtime', choices=('gpu', 'cpu'), default='gpu')
    ap.add_argument('--stage', choices=('all', 'data_only'), default='all')
    ap.add_argument('--gpu', type=str, default='L4,T4,A100')
    ap.add_argument('--high-mem', action='store_true', default=True)
    ap.add_argument('--no-high-mem', dest='high_mem', action='store_false')
    ap.add_argument('--alloc-retries', type=int, default=3)
    ap.add_argument('--alloc-retry-sec', type=int, default=35)
    ap.add_argument('--existing-session', action='store_true')
    ap.add_argument('--target-coins', type=int, default=220)
    ap.add_argument('--holdout-n', type=int, default=32)
    ap.add_argument('--okx-top-n', type=int, default=48)
    ap.add_argument('--fetch-workers', type=int, default=40)
    ap.add_argument('--gpu-workers', type=int, default=3)
    ap.add_argument('--n-seeds', type=int, default=6)
    ap.add_argument('--iters', type=int, default=28)
    ap.add_argument('--max-wait-sec', type=int, default=3600)
    ap.add_argument('--keep-session', action='store_true')
    ap.add_argument('--preflight-only', action='store_true')
    launch_on_colab(ap.parse_args())

"""Pre-registration gate: freeze protocol & code digests before any formal RSI evaluation."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from roles.rsi_20261115 import RSI_DIR
from roles.rsi_20261115.causal_data import atomic_json_write, sha256_file

CODE_FILES = (
    '__init__.py',
    'causal_data.py',
    'diagnostics.py',
    'knowledge_base.py',
    'registry.py',
    'evaluators.py',
    'models_rsi.py',
    'rsi_loop.py',
    'test_rsi.py',
)


def code_digests(root: Path = RSI_DIR) -> dict[str, str]:
    """Compute SHA256 hashes of all existing RSI engine source files."""
    root = Path(root)
    return {name: sha256_file(root / name) for name in CODE_FILES if (root / name).is_file()}


def stable_json_sha256(obj: dict) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def register_generation(gen_id: str, gen_num: int, hypothesis: str, spec: dict,
                        cache_identity: str, root: Path = RSI_DIR) -> dict:
    """Seal an immutable pre-registration protocol file before running training/replay."""
    reg_dir = Path(root) / 'registrations' / gen_id
    reg_dir.mkdir(parents=True, exist_ok=True)
    proto_path = reg_dir / 'protocol.json'
    reg_path = reg_dir / 'registration.json'

    protocol = {
        'gen_id': gen_id,
        'gen_num': int(gen_num),
        'hypothesis': hypothesis,
        'spec': spec,
        'cache_identity': cache_identity,
        'forward_oos_tuned': False,
    }
    if reg_path.is_file():
        existing = json.loads(reg_path.read_text(encoding='utf-8'))
        existing_proto = json.loads(proto_path.read_text(encoding='utf-8'))
        if existing_proto != protocol:
            raise ValueError(
                f'Protocol mismatch for already-registered {gen_id}; create a new gen_id instead of mutating a sealed registration.'
            )
        return existing

    atomic_json_write(proto_path, protocol)
    record = {
        'registered_at': datetime.now().astimezone().isoformat(),
        'gen_id': gen_id,
        'protocol_sha256': sha256_file(proto_path),
        'code_sha256': code_digests(root),
        'cache_identity': cache_identity,
    }
    atomic_json_write(reg_path, record)
    return record


def verify_generation_seal(gen_id: str, root: Path = RSI_DIR) -> dict:
    """Verify protocol & RSI source code match the pre-registered seal before logging results."""
    reg_dir = Path(root) / 'registrations' / gen_id
    proto_path = reg_dir / 'protocol.json'
    reg_path = reg_dir / 'registration.json'
    if not reg_path.is_file() or not proto_path.is_file():
        raise RuntimeError(f'Missing pre-registration seal for {gen_id}')
    record = json.loads(reg_path.read_text(encoding='utf-8'))
    if sha256_file(proto_path) != record['protocol_sha256']:
        raise RuntimeError(f'Protocol mutated after registration for {gen_id}')
    for fname, digest in record['code_sha256'].items():
        if sha256_file(Path(root) / fname) != digest:
            raise RuntimeError(f'Code file {fname} modified after registering {gen_id}')
    return record

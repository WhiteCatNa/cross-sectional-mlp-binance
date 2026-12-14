#!/usr/bin/env bash
set -euo pipefail

GEN="${1:-10}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

if [ -n "${PY_BIN:-}" ]; then
    if [ -x "$PY_BIN" ]; then
        RESOLVED_PY="$PY_BIN"
    elif command -v "$PY_BIN" >/dev/null 2>&1; then
        RESOLVED_PY="$(command -v "$PY_BIN")"
    else
        echo "ERROR: 指定的 PY_BIN 不可执行或不存在: $PY_BIN" >&2
        exit 1
    fi
elif [ -x "$REPO_ROOT/.venv/bin/python3" ]; then
    RESOLVED_PY="$REPO_ROOT/.venv/bin/python3"
elif [ -x "${HOME}/.venvs/rl-crypto/bin/python3" ]; then
    RESOLVED_PY="${HOME}/.venvs/rl-crypto/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    RESOLVED_PY="$(command -v python3)"
else
    echo "ERROR: 未找到可用的 Python 3 解释器。请创建 ${REPO_ROOT}/.venv（Python 3.11+，含 torch/pandas/numpy/pytest）或通过 PY_BIN=/path/to/python3 指定。" >&2
    exit 1
fi

if [ ! -x "$RESOLVED_PY" ]; then
    echo "ERROR: 解析到的 Python 解释器不可执行: ${RESOLVED_PY}" >&2
    exit 1
fi

if ! "$RESOLVED_PY" -c "import numpy" >/dev/null 2>&1; then
    echo "ERROR: Python 解释器缺少依赖 numpy: ${RESOLVED_PY}（请使用含 numpy/torch/pandas/pytest 的虚拟环境或设置 PY_BIN）" >&2
    exit 1
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$RESOLVED_PY" -m roles.rsi_20261115.rl_crypto_next.colab_launcher --gen "$GEN" "$@"

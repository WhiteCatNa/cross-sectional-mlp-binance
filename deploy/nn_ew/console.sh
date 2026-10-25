#!/bin/bash
# 打开网页操作界面：http://127.0.0.1:8765（只在本机能打开）
#   bash deploy/nn_ew/console.sh               # 实盘按钮要用的密钥从 ~/.nn_ew_env 加载（chmod 600），只进进程环境变量
#   bash deploy/nn_ew/console.sh --port 9000
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO" || exit 1
ENVF="$HOME/.nn_ew_env"
if [ -f "$ENVF" ]; then
  PERM="$(stat -f %Lp "$ENVF" 2>/dev/null || stat -c %a "$ENVF")"
  if [ "$PERM" != "600" ] && [ "$PERM" != "400" ]; then
    echo "$ENVF 的权限是 $PERM，别人也能读；先 chmod 600 $ENVF"
    exit 1
  fi
  source "$ENVF"
fi
PY="${NN_EW_PYTHON:-python3}"
exec "$PY" nn_ew_console.py "$@"

#!/bin/bash
# launchd 每小时调用一次：没有新决策时几秒就退出；有新决策时刷新数据、预测、调仓。
# 实盘密钥放在 ~/.nn_ew_env（chmod 600），内容如：export BINANCE_API_KEY=... BINANCE_API_SECRET=...
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO" || exit 1
[ -f "$HOME/.nn_ew_env" ] && source "$HOME/.nn_ew_env"
PY="${NN_EW_PYTHON:-python3}"
mkdir -p results/nn_ew/live
"$PY" nn_ew_live.py run >> results/nn_ew/live/launchd.log 2>&1

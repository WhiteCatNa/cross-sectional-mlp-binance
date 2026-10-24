#!/bin/bash
# launchd 每小时调用一次：没有新决策时几秒就退出（实盘模式还会查一次策略权益，盘中破熔断线就清仓）；
# 有新决策时刷新数据、预测、调仓。
# 实盘密钥放在 ~/.nn_ew_env（chmod 600，不要放进仓库），内容如：
#   export BINANCE_API_KEY=... BINANCE_API_SECRET=...
#   export NN_EW_ALERT_WEBHOOK=...        # 可选：告警同时发到机器人
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO" || exit 1
ENVF="$HOME/.nn_ew_env"
mkdir -p results/nn_ew/live
LOG=results/nn_ew/live/launchd.log
if [ -f "$ENVF" ]; then
  PERM="$(stat -f %Lp "$ENVF" 2>/dev/null || stat -c %a "$ENVF")"
  if [ "$PERM" != "600" ] && [ "$PERM" != "400" ]; then
    echo "$(date -u '+%F %T')Z  $ENVF 的权限是 $PERM，别人也能读；先 chmod 600 $ENVF" >> "$LOG"
    exit 1
  fi
  source "$ENVF"
fi
PY="${NN_EW_PYTHON:-python3}"
"$PY" nn_ew_live.py run >> "$LOG" 2>&1
RC=$?
if [ $RC -ne 0 ]; then                    # 程序本身出错（不是"不交易"）：记下来并弹通知
  echo "$(date -u '+%F %T')Z  nn_ew_live.py run 异常退出（$RC），见上面的报错" >> "$LOG"
  echo "$(date -u '+%F %T')Z  nn_ew_live.py run 异常退出（$RC），见 launchd.log" >> results/nn_ew/live/alerts.log
  command -v osascript >/dev/null && osascript -e "display notification \"run 异常退出（$RC），见 launchd.log\" with title \"nn_ew 实盘告警\"" >/dev/null 2>&1
fi
exit $RC

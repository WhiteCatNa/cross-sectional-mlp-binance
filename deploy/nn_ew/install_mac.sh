#!/bin/bash
# 在 Mac 上装定时任务：每小时跑一次 deploy/nn_ew/run.sh（策略本身的上线 / 下线用 nn_ew_live.py on / off）
#   bash deploy/nn_ew/install_mac.sh            # 用当前的 python3
#   NN_EW_PYTHON=/path/to/python bash deploy/nn_ew/install_mac.sh
set -eu
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${NN_EW_PYTHON:-$(command -v python3)}"
LABEL=com.nnew.live
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
"$PY" -c "import torch, pandas, numpy, requests" || { echo "这个 python 缺依赖：$PY -m pip install -r $REPO/requirements.txt"; exit 1; }
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$REPO/deploy/nn_ew/run.sh</string></array>
  <key>EnvironmentVariables</key><dict><key>NN_EW_PYTHON</key><string>$PY</string></dict>
  <key>WorkingDirectory</key><string>$REPO</string>
  <key>StartInterval</key><integer>3600</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$REPO/results/nn_ew/live/launchd.out</string>
  <key>StandardErrorPath</key><string>$REPO/results/nn_ew/live/launchd.out</string>
</dict>
</plist>
PL
mkdir -p "$REPO/results/nn_ew/live"
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "已安装：$PLIST（每小时一次，python = $PY）"
echo "注意：Mac 睡眠时不会运行，系统设置里把“防止自动睡眠”打开"

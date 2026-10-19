#!/bin/bash
# 卸掉定时任务（不改策略状态、不平仓；要平仓用 python nn_ew_live.py off）
PLIST="$HOME/Library/LaunchAgents/com.nnew.live.plist"
launchctl unload "$PLIST" 2>/dev/null
rm -f "$PLIST"
echo "已卸载定时任务"

# RSI Quant Live Trading System — 上线部署指南

本系统将经过 Gen 10–12 严格因果验证的 3 套主力策略（`gen10_cont_conv` / `gen12_mamba_dn` / `gen10_dualma_noreinf`）接入了加固版币安 USD-M 永续实盘执行引擎与现代化 Web 控制台。

## 1. 快速启动 Web 控制台（推荐先跑 Paper 模拟盘）

```bash
cd /Users/jiangzhiwei/Projects/cross-sectional-mlp-binance-risk-fixes-20261114
python3 -m roles.rsi_20261115.live_system.live_runner serve --host 127.0.0.1 --port 8765
```
浏览器打开 `http://127.0.0.1:8765`，即可查看实时净值、历史 2.87 年收益/回撤交互曲线、BTC 因果市场状态、目标多空权重、先平后开订单队列与上线前风控自检。

## 2. 三阶段安全上线流程（强烈建议严格按顺序执行）

### 阶段 A：Paper 模拟盘（本地零风险）
```bash
python3 -m roles.rsi_20261115.live_system.live_runner on --preset gen10_cont_conv --mode paper --capital 20000 --target-vol 0.05
python3 -m roles.rsi_20261115.live_system.live_runner run
```

### 阶段 B：Binance Testnet 测试网演练（7–14 天）
```bash
export BINANCE_API_KEY="你的测试网Key"
export BINANCE_API_SECRET="你的测试网Secret"
export RSI_LIVE_WEBHOOK="你的飞书或Telegram告警Webhook"
python3 -m roles.rsi_20261115.live_system.live_runner on --preset gen10_cont_conv --mode testnet --capital 20000 --leverage 3
python3 -m roles.rsi_20261115.live_system.live_runner run
```

### 阶段 C：Mainnet 主网真钱实盘（建议独立子账户 + 东京/新加坡云 VPS）
1. 在币安创建独立合约子账户，**关闭提币权限**，仅开启「合约交易」并绑定 VPS 固定 IP。
2. 确认子账户为「单向持仓模式」（系统上线时会自动强检单向持仓、切换全仓 `CROSSED` 并设置统一 `3x` 杠杆）。
3. 最小资金门槛（5% 波动档）：`gen10_cont_conv` 最低 `$5,000`（建议 `>= $15,000`）；`gen12_mamba_dn` 最低 `$10,000`（建议 `>= $25,000`）。
4. 显式口令激活：
```bash
export BINANCE_API_KEY="主网子账户Key"
export BINANCE_API_SECRET="主网子账户Secret"
python3 -m roles.rsi_20261115.live_system.live_runner on \
  --preset gen10_cont_conv --mode live --capital 20000 --target-vol 0.05 --leverage 3 --kill-dd 0.08 \
  --confirm CONFIRM_LIVE
```

## 3. 7×24 云服务器定时调度（Linux Crontab）

```cron
# 每天 04:02 UTC (北京时间 12:02) 执行日度先平后开调仓
2 4 * * * cd /path/to/repo && /path/to/python3 -m roles.rsi_20261115.live_system.live_runner run >> /var/log/rsi_live.log 2>&1
# 每小时 15 分执行一次盘中 8% 回撤熔断巡检
15 * * * * cd /path/to/repo && /path/to/python3 -m roles.rsi_20261115.live_system.live_runner risk-check >> /var/log/rsi_risk.log 2>&1
```

# StockPulse

台股（`XTAI`）確定性當沖盤中分析、即時 Orderflow 監控、風控與零前視偏差回測系統。架構建立於 **Auction Market Theory**（前日 Volume Profile + 即時 Orderflow，透過 Fugle MarketData Free API）與客觀統計門檻（無落後技術指標、無主觀常數、無機器學習或 LLM 管線）。

- 架構設計：[docs/design/architecture.md](docs/design/architecture.md)
- 領域術語：[GLOSSARY.md](GLOSSARY.md)
- 架構決策紀錄：[docs/adr/](docs/adr/)

## 環境變數設定（`.env`）

所有設定皆透過環境變數（前綴 `STOCKPULSE_`）與 CLI 參數傳入，執行期狀態儲存於本地 SQLite（`.data/journal.db`），不使用 `.yaml` 設定檔。

```bash
STOCKPULSE_FUGLE_API_KEY=<your-fugle-api-key>
STOCKPULSE_DISCORD_WEBHOOK_URL=<optional-discord-webhook-url>
STOCKPULSE_DATA_DIR=.data
STOCKPULSE_SYMBOLS=2303,2609,2337,2618,2356
STOCKPULSE_CANDIDATE_SYMBOLS=0050,2303,2609,2337,2618,2356,3481,2353,1605,2324,2409,2610,2884,2891,2887
STOCKPULSE_AUTO_SELECT_SYMBOLS=true
STOCKPULSE_ACCOUNT_EQUITY=100000
STOCKPULSE_BROKER_FEE_DISCOUNT=0.28
STOCKPULSE_ALLOW_SHORT=true
STOCKPULSE_INTRADAY_RISK_PCT=0.01
STOCKPULSE_INTRADAY_DAILY_MAX_LOSS_PCT=0.02
STOCKPULSE_ENFORCE_CASH_CAP=true
STOCKPULSE_FUGLE_REST_RPM=50
STOCKPULSE_FUGLE_WS_MAX_SYMBOLS=5
STOCKPULSE_PRE_MARKET_LEAD_MINUTES=10
STOCKPULSE_POST_CLOSE_GRACE_MINUTES=1
```

## Fugle Free API 限制

- **REST Token Bucket**：預設 `50 req/min`（上限 `60`），遇 `429`/`5xx` 執行指數退避並輸出 `status=DEGRADED` 警告日誌，搭配本地 JSON 快取。
- **WebSocket 單一連線**：僅訂閱 `trades` 頻道，硬性上限 **5 檔標的**；本地 `LocalBarAggregator` 由非試撮成交明細聚合 `1m` / `5m` OHLCV K 線。
- **回測模式標示**：歷史 `/historical/candles` 無逐筆買賣價，回測明確標示為 `OrderflowMode.BAR_PROXY`（即時串流為 `TICK_AGGRESSOR`）。

## Quick Start

```bash
uv sync

# 檢視台股交易日曆、盤中時段與下次自動啟動時間 (Asia/Taipei)
uv run stockcli market status

# 每日盤前動態篩選（可當沖、10 萬資金可買整張、依前日成交金額排序前 5 檔）
uv run stockcli select

# 常駐交易日自動排程與完整生命週期通知（每日盤前自動動態選股，08:50 就緒 -> 13:15 強平 -> 13:31 盤後摘要）
uv run stockcli serve
# 單一交易日執行模式（休市日或收盤後立即安全退出，適合外部 timer）
uv run stockcli serve --once --dry-run

# 透過節流 REST 掃描自選股狀態（可搭配 --notify / --dry-run）
uv run stockcli scan 2303 2609 2337 --dry-run --notify

# 即時 WebSocket trades 監控（單次直連，硬上限 <= 5 檔，支援 --auto-select / --dry-run / --aggressive-profit-roll）
uv run stockcli watch --dry-run

# 零前視偏差歷史回測（單檔或 --dynamic 每日動態選股組合回測，明確標示 Orderflow Mode: BAR_PROXY）
uv run stockcli backtest --dynamic --start 2026-07-15 --end 2026-12-30 --record
uv run stockcli backtest 2303 --start 2026-07-15 --end 2026-12-30 --record

# 檢視 SQLite 當沖日誌統計與近期交易紀錄
uv run stockcli journal --days 30 --mode LIVE
uv run stockcli journal --mode BACKTEST
```

## 部署與驗證

- **Docker Compose（推薦 24/7 常駐）**：複製 `.env.example` 為 `.env` 並填入 API Key 與 Discord Webhook URL 後，執行 `docker compose up -d --build`（容器預設啟動 `stockcli serve` 並掛載 `.data` SQLite 卷）。
- **systemd 服務**：參考 [deploy/systemd/stockpulse-tw-watch.service](deploy/systemd/stockpulse-tw-watch.service)，將 `.env` 與 `.venv` 置於 `/opt/stockpulse` 後以 systemd 啟動 `stockcli serve`。
- **靜態檢查與測試**：

```bash
uv run ruff format --check src tests && uv run ruff check src tests && uv run ty check src tests && uv run pytest
```

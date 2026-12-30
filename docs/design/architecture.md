# StockPulse 架構設計（TW-Only Auction Market & Orderflow）

本文件說明 `StockPulse` 的模組邊界、客觀統計與台股微結構規則、Fugle Free API 節流限制，以及即時監控與零前視偏差回測資料流。所有決策對應 [`docs/adr/0001..0003`](../adr/) 與 [`GLOSSARY.md`](../../GLOSSARY.md)。

---

## 1. 整體架構圖

```mermaid
flowchart TD
    FUGLE_REST["Fugle REST API\n(Token Bucket <= 50 rpm)"] --> RUNNER["Orchestrator\n(run_scan / run_watch)"]
    FUGLE_WS["Fugle WebSocket\n(trades only, <= 5 symbols)"] --> AGG["LocalBarAggregator\n(1m / 5m OHLCV)"]
    FUGLE_WS --> RUNNER
    AGG --> ENGINE["SymbolAuctionEngine\nDirection -> Location -> Trigger"]
    RUNNER --> ENGINE
    ENGINE --> RISK["IntradayRiskEngine\n(Decimal, 0.25% risk, 2.0% halt)"]
    RISK --> JOURNAL["IntradayJournal\n(SQLite .data/journal.db)"]
    ENGINE --> NOTIFY["DiscordNotifier\n(Redacted Rich Embeds)"]
    RISK --> NOTIFY
    FUGLE_REST --> BT["BacktestRunner\n(BAR_PROXY, zero look-ahead)"]
    BT --> ENGINE
    BT --> RISK
    BT --> JOURNAL
    CLI["stockcli (Typer + Rich)"] --> RUNNER
    CLI --> BT
    CLI --> JOURNAL
```

---

## 2. 模組責任邊界

| 模組 | 主要類別 / 函式 | 責任 |
| --- | --- | --- |
| `stockpulse.config` | `AppSettings`, `normalize_tw_symbol` | 僅讀取環境變數（`STOCKPULSE_` 前綴，無 `.yaml`）與驗證台股代碼 |
| `stockpulse.market` | `TWSessionCalendar`, `tick_size_for`, `round_to_tick`, `step_ticks`, `daily_price_limits`, `FugleRestClient`, `FugleStreamClient`, `LocalBarAggregator` | `XTAI` 日曆與 `09:00`–`13:30 Asia/Taipei` 時段、官方升降單位與 ±10% 漲跌停、過濾 `isTrial=true` 與收盤標記 `serial=99999999`、REST 節流快取與單一 `trades` WS 聚合 |
| `stockpulse.engine` | `VolumeProfile`, `find_impulse_lvns`, `OrderflowTracker`, `BarOrderflowProxy`, `SymbolAuctionEngine` | 前日 70% Value Area、Q1 脈衝 LVN、統計異常大單（`P99` + log-MAD `>= 3.5`）、吸收與實體確認 K、`Direction -> Location -> Trigger` 狀態機 |
| `stockpulse.risk` | `IntradayRiskEngine`, `calculate_trade_pnl`, `compute_cost_adjusted_be` | 全程 `Decimal` 精確計算：台股法定手續費（低消 20 TWD）與 `0.15%` 當沖證交稅、單筆 `0.25%` 風險、當日 `2.0%` 硬性停機（`DAILY_LOSS_HALT`）、每日歸零與利潤滾動、含成本保本價 |
| `stockpulse.journal` | `IntradayJournal`, `JournalTradeRecord`, `JournalSummary` | 本地 SQLite 帳本：每日風控快照、訊號事件、`LIVE` / `BACKTEST` 交易紀錄與 `Decimal` 績效彙總 |
| `stockpulse.notify` | `DiscordNotifier`, `redact_webhook_url` | 繁體中文 Rich Embed 格式化（涵蓋所有 `SignalEventType`、`DAILY_LOSS_HALT`、掃描摘要、盤前就緒、盤後結算與系統異常告警）、Token 遮罩與網路降級保護（`status=DEGRADED`） |
| `stockpulse.backtest` | `BacktestRunner`, `BacktestReport` | 嚴格逐日零前視偏差回測，強制標示 `OrderflowMode.BAR_PROXY`、每日風控重置、含成本保本移動與 `13:15` 強制平倉 |
| `stockpulse.runner` | `SymbolScanRow`, `WatchBootstrapResult`, `bootstrap_watch_session`, `run_scan`, `run_watch` | 單股錯誤隔離掃描、盤前 bootstrap 與即時 `<= 5` 檔串流協調與風控/日誌/Discord 串接 |
| `stockpulse.scheduler` | `SessionSummary`, `run_trading_session`, `run_serve` | `XTAI` 交易日自動排程監督器：休市日休眠、盤前自動喚醒、時鐘級 `13:15` 強平護欄、收盤後自動停止與盤後摘要、斷線退避重連 |
| `stockpulse.cli` | `stockcli` | 提供 `market status`、`serve`、`scan`、`watch`、`backtest`、`journal` 六組指令 |

---

## 3. 核心不變量

1. **全程 `Decimal` 精確算術**：價格、Tick 進位、張數/股數、手續費、`0.15%` 當沖稅、含成本保本價、損益與風控限額皆嚴禁使用 `float`。
2. **純客觀統計與法規門檻**：
   - Value Area：由 `POC` 向外擴張涵蓋 **70%** 成交量。
   - Outlier Big Trade：僅依據過去已觀測樣本（`>= 30` 筆）同時滿足 `size >= P99` 與 log-MAD modified Z-score `>= 3.5`。
   - LVN：脈衝區間內嚴格局部低點且成交量 `<= Q1`。
   - Full-Body Confirmation：`|close - open| > (high - low) - |close - open|` 且收盤位於 LVN 順勢側。
   - Trend Extension Day：前方無未碰觸之前日 `POC`，或當日高低振幅 `> 2 × (prior_VAH - prior_VAL)`。
3. **零前視偏差與禁留倉**：
   - 前日 `POC`/`VAH`/`VAL` 僅使用前一個完整交易日之 `5m` K 線；回測僅依完成時間嚴格排序。
   - 過濾 `isTrial=true` 與 `serial=99999999` 試撮資料。
   - `13:15 Asia/Taipei` 進入 `EOD_FLATTEN_WINDOW` 強制平倉；次一交易日執行每日歸零重置。
4. **Fugle Free Tier 邊界**：
   - REST 預設 `50 req/min`（硬上限 `60`），`429`/`5xx` 退避並記錄 `status=DEGRADED`。
   - WebSocket 連線前即驗證 `1 <= len(symbols) <= 5`，避免無效連線。
5. **機密安全**：
   - `STOCKPULSE_FUGLE_API_KEY` 與 `STOCKPULSE_DISCORD_WEBHOOK_URL` 僅存於 `.env`（gitignored）。
   - `redact_webhook_url` 於所有日誌與降級警告中遮罩 Discord Webhook token。

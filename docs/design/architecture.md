# StockPulse 架構設計（XTAI Board-Lot Intraday AMT）

本文件說明 `StockPulse` 的模組邊界、客觀統計與台股微結構規則、Fugle Free API 節流限制，以及台股整張現股當沖的即時監控與零前視偏差回測資料流。所有決策對應 [`docs/adr/0001..0007`](../adr/) 與 [`GLOSSARY.md`](../../GLOSSARY.md)。

---

## 1. 整體架構圖

```mermaid
flowchart TD
    FUGLE_REST["Fugle REST API\n(Token Bucket <= 50 rpm)"] --> SCREENER["Daily Screener\n(select_daily_symbols)"]
    FUGLE_REST --> RUNNER["Orchestrator\n(run_scan / run_watch)"]
    SCREENER --> SCHED["Trading-Day Supervisor\n(run_serve / run_trading_session)"]
    FUGLE_WS["Fugle WebSocket\n(trades only, <= 5 symbols)"] --> AGG["LocalBarAggregator\n(1m / 5m)"]
    FUGLE_WS --> RUNNER
    AGG --> ENGINE["AMT State Machine\nSymbolAuctionEngine"]
    RUNNER --> ENGINE
    ENGINE --> RISK["IntradayRiskEngine\n(Board Lot + 0.15% Tax + Cash Cap)"]
    RISK --> JOURNAL["IntradayJournal\n(SQLite .data/journal.db)"]
    ENGINE --> NOTIFY["DiscordNotifier\n(Redacted Rich Embeds)"]
    RISK --> NOTIFY
    FUGLE_REST --> BT["BacktestRunner\n(BAR_PROXY, zero look-ahead)"]
    BT --> ENGINE
    BT --> RISK
    BT --> JOURNAL
    CLI["stockcli (Typer + Rich)\nmarket|select|scan|watch|serve|backtest|journal"] --> SCREENER
    CLI --> SCHED
    CLI --> RUNNER
    CLI --> BT
    CLI --> JOURNAL
```

---

## 2. 模組責任邊界

| 模組 | 主要類別 / 函式 | 責任 |
| --- | --- | --- |
| `stockpulse.config` | `AppSettings`, `normalize_tw_symbol`, `dedupe_tw_symbols` | 僅讀取環境變數（`STOCKPULSE_` 前綴，無 `.yaml`），驗證台股代號與 `Decimal` 風控參數 |
| `stockpulse.market` | `TWSessionCalendar`, `tick_size_for`, `round_to_tick`, `step_ticks`, `daily_price_limits`, `FugleRestClient`, `FugleStreamClient`, `LocalBarAggregator` | `XTAI` 日曆、`09:00`–`13:30 Asia/Taipei` 時段、官方升降單位與 ±10% 漲跌停、過濾 `isTrial=true` 與收盤標記 `serial=99999999`、REST 節流快取、`1m/5m` 聚合 |
| `stockpulse.screener` | `select_daily_symbols`, `evaluate_candidate`, `rank_daily_candidates` | 零前視偏差每日盤前動態篩選：法定當沖資格、整張成本可負擔性、有效前日 Volume Profile、依前日成交金額排序取前 `<= 5` 檔 |
| `stockpulse.engine` | `VolumeProfile`, `find_impulse_lvns`, `OrderflowTracker`, `BarOrderflowProxy`, `SymbolAuctionEngine`, `apply_intraday_position_event` | 70% Value Area、Q1 脈衝 LVN、統計異常大單（`P99` + log-MAD `>= 3.5`）、吸收與實體確認 K、`Direction -> Location -> Trigger` 狀態機與統一部位生命週期轉換 |
| `stockpulse.risk` | `IntradayRiskEngine`, `DailySessionRiskState`, `SizingDecision`, `calculate_leg_commission`, `calculate_day_trade_tax`, `calculate_trade_pnl`, `compute_cost_adjusted_be` | 全程 `Decimal` 精確計算：整張手續費（低消 `NT$ 20`）與 `0.15%` 當沖證交稅、單筆風險與現金買力上限、利潤滾動與 `2.0%` 單日最大虧損停機 |
| `stockpulse.journal` | `IntradayJournal`, `JournalTradeRecord`, `JournalSummary` | 本地 SQLite 帳本：`daily_sessions`、`signal_events`、`trades`（`LIVE` / `BACKTEST`） |
| `stockpulse.notify` | `DiscordNotifier`, `redact_webhook_url` | 繁體中文 Rich Embed 格式化（涵蓋所有 `SignalEventType`、`DAILY_LOSS_HALT`、盤前就緒與盤後結算）、Token 遮罩與降級保護（`status=DEGRADED`） |
| `stockpulse.backtest` | `BacktestRunner`, `BacktestReport`, `DynamicBacktestReport` | 零前視偏差單檔與每日動態選股歷史回測（`BAR_PROXY`） |
| `stockpulse.runner` | `SymbolScanRow`, `WatchBootstrapResult`, `bootstrap_watch_session`, `run_scan`, `run_watch` | 單股錯誤隔離掃描、盤前 bootstrap、即時 `<= 5` 檔串流協調與 SQLite/Discord 串接 |
| `stockpulse.scheduler` | `SessionSummary`, `run_trading_session`, `run_serve` | `XTAI` 交易日自動排程監督器：休市日休眠、盤前自動動態選股與喚醒、斷線退避重連、`13:15` 強制平倉與每日歸零 |
| `stockpulse.cli` | `stockcli` | 提供 `market status`、`select`、`serve`、`scan`、`watch`、`backtest` 與 `journal` |

---

## 3. 核心不變量

1. **全程 `Decimal` 精確算術**：價格、Tick 進位、整張股數（`1,000` 股倍數）、手續費（低消 `NT$ 20`）、`0.15%` 當沖證交稅、含成本保本價、損益、現金買力與風控限額皆嚴禁使用 `float`。
2. **純客觀統計與法規門檻**：
   - Value Area：由 `POC` 向外擴張涵蓋 **70%** 成交量。
   - Outlier Big Trade：僅依據過去已觀測樣本（`>= 30` 筆）同時滿足 `size >= P99` 與 log-MAD modified Z-score `>= 3.5`。
   - LVN：脈衝區間內嚴格局部低點且成交量 `<= Q1`。
   - Full-Body Confirmation：`|close - open| > (high - low) - |close - open|` 且收盤位於 LVN 順勢側。
   - Trend Extension：前方無未碰觸之平衡區 `POC`，或振幅 `> 2 × VA_width`。
3. **零前視偏差與交易時段護欄**：
   - 前日 `POC`/`VAH`/`VAL` 僅使用前一個完整交易日 `5m` K 線。
   - 過濾 `isTrial=true` 與 `serial=99999999` 試撮資料。
   - 每日 `13:15 Asia/Taipei` 強制平倉（`EOD_FLATTEN`）並於次交易日歸零，絕不留倉過夜。
4. **Fugle Free Tier 邊界**：
   - REST 預設 `50 req/min`（硬上限 `60`），`429`/`5xx` 退避並記錄 `status=DEGRADED`。
   - WebSocket 連線前即驗證 `1 <= len(symbols) <= 5`。
5. **機密安全**：
   - `STOCKPULSE_FUGLE_API_KEY` 與 `STOCKPULSE_DISCORD_WEBHOOK_URL` 僅存於 `.env`（gitignored）。
   - `redact_webhook_url` 於所有日誌與降級警告中遮罩 Discord Webhook token。

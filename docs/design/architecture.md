# StockPulse 架構設計（Dual-Mode Cash Swing & Intraday AMT）

本文件說明 `StockPulse` 的模組邊界、客觀統計與台股微結構規則、Fugle Free API 節流限制，以及雙模式（`swing` 預設現金波段 / `intraday` 當沖）的即時監控與零前視偏差回測資料流。所有決策對應 [`docs/adr/0001..0005`](../adr/) 與 [`GLOSSARY.md`](../../GLOSSARY.md)。

---

## 1. 整體架構圖

```mermaid
flowchart TD
    FUGLE_REST["Fugle REST API\n(Token Bucket <= 50 rpm)"] --> RUNNER["Orchestrator\n(run_scan / run_watch)"]
    FUGLE_WS["Fugle WebSocket\n(trades only, <= 5 symbols)"] --> AGG["LocalBarAggregator\n(swing: 15m/60m | intraday: 1m/5m)"]
    FUGLE_WS --> RUNNER
    AGG --> ENGINE["AMT State Machines\nSwingAuctionEngine | SymbolAuctionEngine"]
    RUNNER --> ENGINE
    ENGINE --> RISK["Dual-Mode Risk Engines\nSwingRiskEngine | IntradayRiskEngine"]
    RISK --> JOURNAL["IntradayJournal\n(SQLite .data/journal.db)"]
    ENGINE --> NOTIFY["DiscordNotifier\n(Redacted Dual-Mode Embeds)"]
    RISK --> NOTIFY
    FUGLE_REST --> BT["BacktestRunner\n(BAR_PROXY, zero look-ahead)"]
    BT --> ENGINE
    BT --> RISK
    BT --> JOURNAL
    CLI["stockcli (Typer + Rich)\n--mode swing|intraday + position"] --> RUNNER
    CLI --> BT
    CLI --> JOURNAL
```

---

## 2. 雙模式策略對照（`ADR-0005`）

| 面向 | `swing`（預設：小資現金波段） | `intraday`（選用：當沖） |
| --- | --- | --- |
| 資金與部位 | 預設 `NT$ 100,000`、僅做多（`allow_short=False`）、允許零股（`1` 股起）、最多 `3` 檔併行、單檔上限 `equity / max_positions`、100% 現金買力 | 僅日內、支援多空（受 `can_day_trade` 限制）、整張/可選零股 |
| 價值區與週期 | 嚴格前 `5` 個交易日 Rolling Weekly Volume Profile、`60m` 方向與移動停損、`15m` 脈衝 LVN 與確認 K | 前 `1` 個交易日 Volume Profile、`5m` 方向、`1m` 脈衝 LVN 與確認 K |
| 交易稅費 | 非當沖法定證交稅：股票 `0.30%` / `00` 字頭 ETF `0.10%`；零股低消 `NT$ 1` / 整張低消 `NT$ 20`（`ROUND_CEILING`） | 當沖證交稅 `0.15%`；法定手續費低消 `NT$ 20` |
| 交割與出場 | 嚴格 **T+1 可賣限制**（當日觸損標記 `STOP_BREACHED_T0_LOCKED`，次日開盤出場）；**停用 `13:15` 強制平倉**與每日損益歸零；跨日保留 `open_positions` | `13:15 Asia/Taipei` 強制 `EOD_FLATTEN`；次交易日損益歸零 |
| 停機熔斷 | 高水位回撤 `>= 6.0%` 觸發 `PORTFOLIO_DRAWDOWN_HALT`（阻止新倉、保留既有出場保護，可由 `stockcli position reset-halt` 重置） | 當日虧損 `>= 2.0%` 觸發 `DAILY_LOSS_HALT` |
| SQLite 模式標記 | `SWING_LIVE` / `SWING_BACKTEST` + `open_positions` + `portfolio_state` | `LIVE` / `BACKTEST` + `daily_sessions` |

---

## 3. 模組責任邊界

| 模組 | 主要類別 / 函式 | 責任 |
| --- | --- | --- |
| `stockpulse.config` | `StrategyMode`, `AppSettings`, `normalize_tw_symbol` | 僅讀取環境變數（`STOCKPULSE_` 前綴，無 `.yaml`），支援 `strategy_mode` 與現金波段參數 |
| `stockpulse.market` | `TWSessionCalendar`, `tick_size_for`, `round_to_tick`, `step_ticks`, `daily_price_limits`, `FugleRestClient`, `FugleStreamClient`, `LocalBarAggregator` | `XTAI` 日曆（含 `previous_n_trading_days`）、`09:00`–`13:30 Asia/Taipei` 時段、官方升降單位與 ±10% 漲跌停、過濾 `isTrial=true` 與收盤標記 `serial=99999999`、REST 節流快取、`1m/5m` 與 `15m/60m` 聚合 |
| `stockpulse.engine` | `VolumeProfile`, `find_impulse_lvns`, `OrderflowTracker`, `BarOrderflowProxy`, `SymbolAuctionEngine`, `SwingAuctionEngine` | 70% Value Area、Q1 脈衝 LVN、統計異常大單（`P99` + log-MAD `>= 3.5`）、吸收與實體確認 K、`Direction -> Location -> Trigger` 雙模式狀態機（波段含 `T+0` 鎖倉與重回 Balance 出場） |
| `stockpulse.risk` | `IntradayRiskEngine`, `SwingRiskEngine`, `PortfolioRiskState`, `OpenSwingPosition`, `calculate_trade_pnl`, `compute_cost_adjusted_be` | 全程 `Decimal` 精確計算：雙模式手續費與法定稅率、單筆風險與現金買力上限、T+1 可賣檢查、利潤滾動與高水位回撤熔斷 |
| `stockpulse.journal` | `IntradayJournal`, `JournalTradeRecord`, `JournalSummary` | 本地 SQLite 帳本：`daily_sessions`、`signal_events`、`trades`（`LIVE` / `BACKTEST` / `SWING_LIVE` / `SWING_BACKTEST`）、`open_positions` 與 `portfolio_state` |
| `stockpulse.notify` | `DiscordNotifier`, `redact_webhook_url` | 繁體中文 Rich Embed 格式化（支援雙模式所有 `SignalEventType`、`DAILY_LOSS_HALT` / `PORTFOLIO_DRAWDOWN_HALT`、現金買力/持倉/回撤摘要、盤前就緒與盤後結算）、Token 遮罩與降級保護（`status=DEGRADED`） |
| `stockpulse.backtest` | `BacktestRunner`, `BacktestReport` | 依 `strategy_mode` 分派零前視偏差回測（`BAR_PROXY`）：波段支援 `5` 日暖機滾動週 Profile、跨日持倉、T+1 開盤出場與期末未實現損益彙報 |
| `stockpulse.runner` | `SymbolScanRow`, `WatchBootstrapResult`, `load_swing_risk_engine`, `bootstrap_watch_session`, `run_scan`, `run_watch` | 雙模式單股錯誤隔離掃描、盤前 bootstrap（含波段持倉還原）、即時 `<= 5` 檔串流協調與 SQLite/Discord 串接 |
| `stockpulse.scheduler` | `SessionSummary`, `run_trading_session`, `run_serve` | `XTAI` 交易日自動排程監督器：休市日休眠、盤前喚醒、斷線退避重連；當沖執行 `13:15` 強平與每日歸零，波段跨日保留部位與權益狀態 |
| `stockpulse.cli` | `stockcli` | 提供 `market status`、`position (list|open|close|reset-halt)`、`serve`、`scan`、`watch`、`backtest`（皆支援 `--mode`）與 `journal` |

---

## 4. 核心不變量

1. **全程 `Decimal` 精確算術**：價格、Tick 進位、張數/股數、手續費、法定證交稅（當沖 `0.15%`；波段股票 `0.30%` / ETF `0.10%`）、含成本保本價、損益、現金買力與風控限額皆嚴禁使用 `float`。
2. **純客觀統計與法規門檻**：
   - Value Area：由 `POC` 向外擴張涵蓋 **70%** 成交量。
   - Outlier Big Trade：僅依據過去已觀測樣本（`>= 30` 筆）同時滿足 `size >= P99` 與 log-MAD modified Z-score `>= 3.5`。
   - LVN：脈衝區間內嚴格局部低點且成交量 `<= Q1`。
   - Full-Body Confirmation：`|close - open| > (high - low) - |close - open|` 且收盤位於 LVN 順勢側。
   - Trend Extension：前方無未碰觸之平衡區 `POC`/`VAH`，或振幅 `> 2 × VA_width`。
3. **零前視偏差與交易時段護欄**：
   - 當沖前日 `POC`/`VAH`/`VAL` 僅使用前一個完整交易日 `5m` K 線；波段 Rolling Weekly Volume Profile 僅使用嚴格完成之前 `5` 個交易日 `15m` K 線。
   - 過濾 `isTrial=true` 與 `serial=99999999` 試撮資料。
   - `intraday` 於 `13:15 Asia/Taipei` 強制平倉並於次日歸零；`swing` 停用 `13:15` 強平並嚴守 `T+1` 可賣限制。
4. **Fugle Free Tier 邊界**：
   - REST 預設 `50 req/min`（硬上限 `60`），`429`/`5xx` 退避並記錄 `status=DEGRADED`。
   - WebSocket 連線前即驗證 `1 <= len(symbols) <= 5`。
5. **機密安全**：
   - `STOCKPULSE_FUGLE_API_KEY` 與 `STOCKPULSE_DISCORD_WEBHOOK_URL` 僅存於 `.env`（gitignored）。
   - `redact_webhook_url` 於所有日誌與降級警告中遮罩 Discord Webhook token。

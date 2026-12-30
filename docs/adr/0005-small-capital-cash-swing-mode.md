---
status: accepted (default mode superseded by ADR-0006; swing remains opt-in)
---

# Dual-Mode Small-Capital Cash Swing Strategy Extending Intraday AMT

Taiwan retail accounts with small capital (e.g., NT$ 30k–300k) frequently lack現股當沖 (day-trade) qualification, cannot afford single 1,000-share Board Lots of liquid blue-chips, and are statutorily barred from day-trading Odd Lots (`零股`). We decided to introduce a dual-mode `STOCKPULSE_STRATEGY_MODE` (`swing` as the new default, preserving `intraday` as an opt-in mode) that adapts StockPulse's Auction Market Theory (`Direction -> Location -> Trigger`) to a **long-only, cash-secured multi-day Cash Swing** model while strictly preserving `ADR-0002` (objective statistical/structural criteria, zero lagging indicators) and `ADR-0003` (Fugle Free Tier single `trades` stream and throttled REST).

## Considered Options

- Replace `intraday` completely and delete the 13:15 flatten and day-trade risk engine.
- Keep day trading exclusively and restrict watchlists to sub-NT$ 50 board-lot stocks.
- Add an overnight 1-day-only hold strategy without multi-day structural exits.
- Introduce traditional lagging swing indicators (EMA/RSI/ATR) or fixed R-multiple targets.

## Key Design Decisions

- **Dual Mode (`swing` default, `intraday` preserved)**: Extends `ADR-0001`, `ADR-0002`, and `ADR-0004` rather than discarding the intraday engine. In `swing` mode, the `13:15` mandatory `EOD_FLATTEN` and daily PnL reset are disabled in favor of cross-day persistent positions and portfolio-level risk controls.
- **Objective Swing Timeframes**: Uses a strictly completed prior **5-trading-day (1 trading week) Rolling Weekly Volume Profile** for `POC`/`VAH`/`VAL`, `60m` candles for `Out of Balance` Direction and structural trailing stops, and `15m` candles for Impulse `LVN` retests and Full-Body Confirmation Triggers—all available from Fugle `/historical/candles` and local `trades` aggregation.
- **Taiwan Small-Capital Microstructure & Tax Rules**:
  - Long-only (`allow_short=False` enforced in `swing`), Odd Lots enabled (`1` share minimum), default `NT$ 100,000` equity, `1.0%` per-trade risk, max `3` concurrent positions (`<= 33%` cash cap per position, `<= 3.0%` total open risk, `100%` cash buying power cap).
  - Conservative whole-TWD (`ROUND_CEILING`, exact `Decimal`) brokerage commission with `NT$ 1` odd-lot minimum (`< 1,000` shares, configurable via `STOCKPULSE_ODD_LOT_MIN_COMMISSION`) and `NT$ 20` board-lot minimum (`>= 1,000` shares).
  - Non-day-trade statutory sell tax: `0.30%` for regular stocks and `0.10%` for `00`-prefixed Taiwan ETFs.
  - **T+1 Sellability**: Positions opened on `entry_date` cannot be sold on the same trading date; same-day stop breaches transition to `STOP_BREACHED_T0_LOCKED` and exit at the next trading session's open. Overnight gap-through stops settle at the actual opening price in both live tracking and backtests.
- **Portfolio Drawdown Halt & Persistent Positions**: Tracks portfolio equity and realized High-Water Mark across sessions in SQLite (`journal.db`), halting new entries at `>= 6.0%` drawdown (`PORTFOLIO_DRAWDOWN_HALT`), and exposes manual position sync CLI commands (`stockcli position ...`) so simulated tracking stays aligned with actual broker fills.

## Consequences

- `IntradayRiskEngine`, `SymbolAuctionEngine`, and `BacktestRunner` continue to pass all existing intraday tests untouched when `strategy_mode="intraday"`.
- Swing mode requires persistent open-position and portfolio-risk tables in SQLite (`IntradayJournal` schema migration via `CREATE TABLE IF NOT EXISTS` / additive columns) and `60m`/`15m` candle support in `LocalBarAggregator` and `FugleRestClient`.
- Existing `.env` files remain valid; users wishing to stay on day-trading set `STOCKPULSE_STRATEGY_MODE=intraday`.

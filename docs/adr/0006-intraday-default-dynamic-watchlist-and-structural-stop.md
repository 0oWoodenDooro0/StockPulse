---
status: accepted
---

# Restore Intraday Board-Lot Default, Dynamic Pre-Market Screener, and Structural Stop Anchor

While `ADR-0005` introduced an opt-in multi-day Cash Swing mode, small-capital Taiwan retail accounts (`NT$ 100,000`) trading sub-`NT$ 100` liquid stocks can execute standard 1,000-share Board Lots (`整張`) with statutory `0.15%` day-trade tax (`現股當沖`). Empirical six-month historical replay (`2026-07-15`–`2026-12-30` on Fugle `1m`/`5m` data) also exposed three structural issues in the prior intraday implementation:

1. `SymbolAuctionEngine` anchored entry stops strictly at `big_trade.price ± 1 tick`, which in `BAR_PROXY` (where `BigTradeEvent.price == bar.close`) collapsed stops to `1 tick` behind entry — tighter than statutory round-trip transaction costs (`~1.4–2.3 ticks`) and inside the LVN retest zone.
2. `IntradayRiskEngine` hardcoded a `0.25%` per-trade risk budget (`NT$ 250` on `NT$ 100,000`) without a cash buying-power ceiling, rejecting valid board-lot structural stops while permitting >100% notional sizing on tight stops.
3. Static watchlists (`STOCKPULSE_SYMBOLS`) could become unaffordable as share prices cross `NT$ 100` or lose day-trade eligibility without daily re-evaluation.

## Considered Options

- Keep `swing` as the default mode and require manual per-symbol overrides for day trading.
- Keep a static 5-symbol watchlist and lower the fixed `0.25%` risk threshold only.
- Restore `intraday` as the default mode (preserving `swing` as an opt-in mode), fix the structural stop anchor, add configurable intraday risk & Cash Buying Power enforcement, and introduce an objective zero-lookahead daily pre-market screener.

## Key Design Decisions

- **Intraday Default (Preserving Opt-In Cash Swing)**: `STOCKPULSE_STRATEGY_MODE` defaults back to `intraday`, with `STOCKPULSE_ACCOUNT_EQUITY=100000`, `STOCKPULSE_ALLOW_ODD_LOT=false`, and `STOCKPULSE_ALLOW_SHORT=true`. `ADR-0005`'s `swing` mode remains intact via `--mode swing` or `STOCKPULSE_STRATEGY_MODE=swing`.
- **Structural Stop Anchor (`SymbolAuctionEngine`)**: Entry stops anchor objectively outside the full absorption structure rather than a single print price: `min(big_trade.price, active_lvn, retest_extreme) - 1 tick` for `LONG` and `max(big_trade.price, active_lvn, retest_extreme) + 1 tick` for `SHORT`, rounded outward to a valid Taiwan Tick Size.
- **Intraday Cash Cap & Configurable Risk Budget**: `AppSettings` exposes `STOCKPULSE_INTRADAY_RISK_PCT` (default `0.01`, `1.0%` per trade), `STOCKPULSE_INTRADAY_DAILY_MAX_LOSS_PCT` (default `0.02`, preserving the `2.0%` `DAILY_LOSS_HALT`), and `STOCKPULSE_ENFORCE_CASH_CAP=true`. `IntradayRiskEngine` tracks `open_notional_by_symbol` and enforces `entry_price * shares + buy_commission <= available_cash` so concurrent intraday positions never exceed 100% cash equity.
- **Daily Dynamic Pre-Market Screener (`stockcli select` & `run_serve`)**: Because Fugle Free Tier restricts `/snapshot/*` endpoints (HTTP 403), `select_daily_symbols` screens `STOCKPULSE_CANDIDATE_SYMBOLS` each trading morning using strictly prior completed session `5m` candles and `/intraday/ticker/{symbol}` metadata (fast-rejecting unaffordable or non-day-trade symbols before fetching candles to conserve the `50 req/min` REST budget):
  1. Statutory day-trade eligibility (`can_day_trade` when `allow_short=true`, else `can_day_trade or can_buy_day_trade`).
  2. Exact `Decimal` board-lot affordability (`reference_price * board_lot + buy_commission <= available_equity` when `allow_odd_lot=false`).
  3. Valid strictly prior-session `VolumeProfile` (anti-leakage).
  4. Objective ranking by prior completed session TWD turnover (`Σ close × volume`) descending, selecting top `<= 5` (`fugle_ws_max_symbols`).
- **Zero-Lookahead Dynamic Historical Replay**: `BacktestRunner.run_dynamic` (`stockcli backtest --dynamic`) re-runs the exact daily screener on every historical trading day using strictly prior-day closing prices and `5m` volume profiles against a shared intraday risk/cash ledger.

## Consequences

- `stockcli serve` automatically adapts its 5-symbol WebSocket watchlist every trading morning as stock prices and daily turnover shift, falling back to `STOCKPULSE_SYMBOLS` with `status=DEGRADED` if screening yields no eligible symbols.
- `ADR-0005` was later superseded in full by `ADR-0007`, which removed opt-in `swing` mode and odd-lot support so this intraday board-lot model is the sole strategy mode.

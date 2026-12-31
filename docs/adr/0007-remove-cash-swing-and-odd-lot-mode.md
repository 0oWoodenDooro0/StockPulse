---
status: accepted
---

# Remove Cash Swing Mode and Odd-Lot Support

`ADR-0005` introduced a dual-mode Cash Swing (`swing`) strategy supporting multi-day holds and odd-lot (`1`–`999` share) execution alongside intraday trading, and `ADR-0006` later restored board-lot `intraday` day trading with a daily dynamic pre-market screener as the default mode while keeping `swing` opt-in. Because Taiwan statutory rules prohibit day-trading odd lots and the project focuses exclusively on deterministic board-lot intraday Auction Market Theory, maintaining a second multi-day odd-lot state machine, portfolio risk engine, non-day-trade tax matrix, and manual position CLI added substantial complexity without product value. We decided to remove `swing` mode and all odd-lot / non-day-trade fee paths entirely, simplifying StockPulse back to a single-mode `XTAI` board-lot intraday system.

## Considered Options

- Keep `swing` opt-in and refactor its duplicated helpers (`#32`, `#41`, `#44`).
- Retain `swing` for multi-day board-lot trading while removing odd-lot support only.
- Remove `swing` mode, odd-lot sizing, and non-day-trade sell tax completely so the entire codebase serves one board-lot intraday domain.

## Consequences

- `ADR-0005` is superseded in full; `ADR-0006`'s intraday board-lot default, structural stop anchor, Cash Buying Power cap, and daily dynamic screener become the sole supported strategy mode.
- `SwingAuctionEngine`, `SwingRiskEngine`, `StrategyMode`, `--mode`, `stockcli position`, `STOCKPULSE_SWING_*`, `STOCKPULSE_ALLOW_ODD_LOT`, `STOCKPULSE_ODD_LOT_MIN_COMMISSION`, and non-day-trade sell tax helpers (`0.30%` / `0.10%`) are removed.
- Existing `.data/journal.db` files created under earlier versions remain readable without destructive migration; newly initialized databases only create `daily_sessions`, `signal_events`, and `trades`.

# Domain Glossary — StockPulse

| Term | Definition |
| --- | --- |
| **Market** | Exchange jurisdiction: `TW` (Taiwan TWSE/TPEx, `Asia/Taipei`, `XTAI`, currency `TWD`) or `US` (NYSE/NASDAQ, `America/New_York`, `XNYS`, currency `USD`). |
| **Post-Open Window** | Exactly 1 hour after regular market open: `10:00 Asia/Taipei` for `TW` and `10:30 America/New_York` for `US` (automatically adjusted for US Daylight Saving Time). |
| **Watchlist** | User-configured set of TW and US symbols (~10–30 tickers) monitored daily during the Post-Open Window. |
| **Holding Position** | An active long equity position in a single `(market, symbol)` tracked in exact shares (`股`), moving weighted average cost (`avg_cost`), cumulative cost basis (`total_cost`), optional `peak_price` for trailing stop tracking, and `currency`. |
| **Moving Weighted Average Cost** | Cost basis rule: `BUY` adds `shares * price + fee` to `total_cost` and divides by new `shares`; `SELL` removes `(total_cost * sell_shares) / shares` proportionally, and full exit removes the holding from `PortfolioConfig.holdings` (resetting `total_cost = 0` and `avg_cost = 0`). |
| **Intraday Snapshot** | Standardized 1-hour post-open market observation containing `prev_close`, `open_price`, `price_1h`, `high_1h`, `low_1h`, `volume_1h` (strictly in shares / `股` across all sources), `gap_from_prev_close_pct`, `change_from_open_pct`, and `as_of` timestamp. |
| **Risk Guardrail** | Deterministic rule evaluated before Gemini synthesis (`STOP_LOSS_BREACHED`, `TRAILING_STOP_HIT`, `OVERWEIGHT`). When `STOP_LOSS_BREACHED` or `OVERWEIGHT` is active, `forbid_add` is `True` and any LLM `ADD` action is rejected/overridden. |
| **Storage Backend** | Swappable persistence boundary (`LocalStorage` or `GcsStorage`) used for configs, cached data, model artifacts, and prediction journal syncing. |
| **Walk-Forward Validation** | Expanding or rolling chronological train/validation split where all preprocessing fits strictly on past folds to prevent look-ahead bias. |
| **Prediction Journal** | SQLite ledger recording daily post-open predictions and recommendations, auto-backfilling 1-day and 5-day actual returns to detect model drift. |

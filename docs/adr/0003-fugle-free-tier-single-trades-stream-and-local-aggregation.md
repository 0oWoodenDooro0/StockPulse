---
status: accepted
---

# Fugle Free-Tier Single `trades` WebSocket Stream with Local Bar Aggregation

Fugle MarketData's Free API tier enforces `60 req/min` on REST endpoints and `1` WebSocket connection with at most `5` simultaneous channel subscriptions. Subscribing to both `trades` and `candles` per symbol would cut live coverage to 2 stocks. We decided to subscribe exclusively to the `trades` channel (`1` subscription per symbol, supporting up to `5` concurrent live stocks), aggregate `1m` and `5m` OHLCV bars locally from non-trial prints, and bootstrap prior-session `5m` candles plus intra-session history once at startup via a token-bucket throttled REST client (`<= 50 req/min` with `429` exponential backoff and local caching).

## Consequences

- `stockcli watch` enforces a hard maximum of `5` symbols per session on Free Tier and fails fast with a clear error if exceeded.
- Historical backtests use Fugle `/historical/candles` (`1m`/`5m`, available back to `2023-05-23`), which lack per-tick `bid`/`ask`; the backtest engine explicitly labels its orderflow mode as `BAR_PROXY` rather than live `TICK_AGGRESSOR`.

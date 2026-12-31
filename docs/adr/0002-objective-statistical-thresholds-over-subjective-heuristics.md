---
status: accepted
---

# Objective Statistical & Statutory Criteria Over Subjective Heuristics

Arbitrary human-picked constants (such as "NT$ 1.5M equals a big trade", "5% move equals a trend day", or "65% body ratio equals a strong candle") fail to generalize across Taiwan stocks with vastly different share prices, tick bands, and daily liquidity. We decided that every microstructure signal and exit threshold in StockPulse must be derived objectively from either (1) the symbol's own empirical distribution, (2) standard Auction Market Theory definitions, or (3) statutory TWSE/TPEx exchange and tax regulations.

## Key Criteria

- **Value Area**: Standard 70% (`~1σ`) volume expansion outward from POC.
- **Outlier Big Trade**: Non-trial print exceeding both the symbol's 99th percentile (`P99`) and a robust log-MAD modified Z-score (`>= 3.5`) computed strictly on past/observed prints (no look-ahead).
- **Low Volume Node (LVN) & Retest Confirmation**: Strict local volume minimum inside an Impulse Volume Profile at or below the lower quartile (`Q1`) of active non-zero bins. Retest alerts (`LVN_ALERT`) default to exact tick touch/cross (`lvn_proximity_ticks=0`, no arbitrary proximity buffer) and require prior strict pro-trend clearance beyond the LVN band before a subsequent counter-trend pullback can trigger an alert.
- **Absorption**: Effort-vs-result divergence at LVN where net counter-trend aggressive volume fails to close price past the LVN boundary, followed by a pro-trend Outlier Big Trade.
- **Full-Body Confirmation**: Strict structural majority `|close - open| > (high - low) - |close - open|` closing on the pro-trend side of the LVN.
- **Prior Untouched POC Lookback (`PRIOR_POC_LOOKBACK_DAYS = 5`)**: Unfilled prior-balance POC targets are tracked uniformly across `scan`, `watch`/`serve`, and `backtest` over the strictly completed trailing `5` `XTAI` trading sessions (one standard trading week, aligned with the weekly auction cycle in `ADR-0005`), dropping any earlier POC whose price was traded through (`day_low <= poc <= day_high`) in a subsequent completed session. Using one calendar trading week avoids arbitrary day-count heuristics while bounding target memory to active short-term institutional inventory and guaranteeing exact target parity between live monitoring and historical replay.
- **Trend Extension Day**: Either zero untouched prior-balance POC exists ahead of entry within the trailing `5`-session lookback in the trade direction, or session range exceeds `2 × prior_VA_width`.
- **Exchange & Cost Rules**: Official TWSE/TPEx Tick Size table, 1,000-share Board Lot, `09:00`–`13:30 Asia/Taipei` session excluding `isTrial`, statutory commission (`0.1425% × discount`), and statutory `0.15%` day-trade tax.

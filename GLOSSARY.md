# StockPulse

Taiwan equity (`XTAI`) intraday and multi-day Cash Swing analysis and risk management system built on Auction Market Theory, Volume Profile, and real-time Orderflow leading information.

## Auction Market & Volume Profile

**Balance**:
A market state in which buyers and sellers agree on fair value and price rotates inside the prior session's Value Area; no trades are initiated in this state.
_Avoid_: Consolidation, sideways noise

**Out of Balance**:
A market state in which a completed 5-minute bar closes decisively outside the prior session's Value Area with aligned Cumulative Volume Delta, establishing directional bias.
_Avoid_: Imbalance breakout, trend mode

**Volume Profile**:
A histogram mapping traded volume across discrete Taiwan Tick Size price levels over a fixed time range.
_Avoid_: Price histogram, volume by time

**Point of Control (POC)**:
The single price level with the highest traded volume inside a Volume Profile, serving as the primary take-profit target when an untouched prior-balance POC lies ahead of entry.
_Avoid_: Volume peak, fair price

**Value Area (VA)**:
The contiguous price range (`VAL` to `VAH`) around the POC that encompasses 70% (one standard deviation) of a Volume Profile's total volume.
_Avoid_: Value zone, trading range

**Impulse**:
The directional price move launching out of Balance from its origin bar at the Value Area boundary to its current swing extreme.
_Avoid_: Breakout leg, rally wave

**Low Volume Node (LVN)**:
An objective local volume trough strictly inside an Impulse Volume Profile whose bin volume lies at or below the lower quartile (`Q1`) of active bins, marking the expected Break-and-Retest reaction location (defaulting to exact tick touch/cross after strict pro-trend clearance beyond the LVN band).
_Avoid_: Volume gap, support/resistance zone

## Orderflow & Leading Information

**Leading Information**:
Real-time volume distribution, aggressor-side orderflow, and live candle structure that reveal institutional participation before lagging oscillators react.
_Avoid_: Technical indicators, RSI, MACD, moving averages

**Aggressor Side**:
The market-order side initiating a trade, classified from live bid/ask quotes (`price >= ask` as buy aggressor, `price <= bid` as sell aggressor, with tick-rule fallback when quotes are absent).
_Avoid_: Trade color, buyer/seller guess

**Cumulative Volume Delta (CVD)**:
The running session sum of buy-aggressor volume minus sell-aggressor volume, measuring net directional control.
_Avoid_: Net volume, OBV

**Outlier Big Trade**:
A single non-trial print whose volume is a statistical outlier relative to the symbol's own observed print-size distribution (meeting both the 99th percentile and robust log-MAD modified Z-score criteria).
_Avoid_: Whale order, fixed-lot block, subjective NTD threshold

**Absorption**:
An effort-versus-result divergence at an LVN retest in which net counter-trend aggressive flow fails to close price beyond the LVN, immediately followed by a pro-trend Outlier Big Trade.
_Avoid_: Bounce, support hold

**Full-Body Confirmation Candle**:
A completed 1-minute candle whose real body strictly exceeds its combined upper and lower wicks (`|close - open| > (high - low) - |close - open|`) and closes on the pro-trend side of the LVN.
_Avoid_: Strong candle, marubozu guess

## Execution & Taiwan Microstructure

**Direction → Location → Trigger Model**:
The deterministic three-stage intraday workflow: 5-minute Out of Balance (`Direction`), Impulse LVN alert (`Location`), and 1-minute Break-and-Retest Absorption plus Outlier Big Trade plus Full-Body Confirmation (`Trigger`).
_Avoid_: Strategy, signal indicator

**Taiwan Tick Size**:
The statutory TWSE/TPEx tiered minimum price increment (`0.01`, `0.05`, `0.1`, `0.5`, `1.0`, `5.0` TWD by price band) to which all profile bins, stops, break-even prices, and targets align.
_Avoid_: Price step, pip

**Board Lot**:
The standard Taiwan regular-session equity trading unit of `1,000` shares (`張`).
_Avoid_: Contract, share lot

**Intraday Session**:
Regular Taiwan equity trading hours (`09:00`–`13:30 Asia/Taipei` on `XTAI` trading days), excluding `isTrial` opening/closing auction prints and enforcing a mandatory pre-close flatten window (`13:15`) with zero overnight positions.
_Avoid_: Market hours, daily window

**Daily Reset & Profit Rolling**:
An intraday capital-protection model that resets realized PnL to zero every trading day, caps per-trade risk (`STOCKPULSE_INTRADAY_RISK_PCT`, default `1.0%` for small-capital board lots, configurable down to `0.25%`), halts all entries at a `2.0%` daily max loss (`DAILY_LOSS_HALT`), optionally enforces 100% intraday Cash Buying Power (`STOCKPULSE_ENFORCE_CASH_CAP`), and restricts post-profit aggressive risk to realized intraday profit so worst-case daily outcome remains break-even.
_Avoid_: Position sizing, daily budget

**Daily Dynamic Watchlist**:
The zero-lookahead pre-market selection of up to `5` `XTAI` symbols from `STOCKPULSE_CANDIDATE_SYMBOLS` each trading day, filtering strictly by statutory day-trade eligibility, exact `Decimal` board-lot affordability (`reference_price * board_lot + buy_commission <= equity`), and valid prior-session `Volume Profile`, ranked objectively by prior completed session TWD turnover.
_Avoid_: Hot-stock picker, momentum screener, static universe

**Cost-Adjusted Break-Even**:
The protective stop level moved to immediately after price breaks the retest swing extreme, offset outward by statutory Taiwan brokerage commission and `0.15%` day-trade securities transaction tax and rounded to the next protective Taiwan Tick Size.
_Avoid_: Entry price stop, zero-cost BE

**Trend Extension Day**:
An intraday regime with either no untouched prior-balance POC ahead of entry or a session price range exceeding twice the prior session's Value Area width (`2 × (VAH - VAL)`), switching exit management from POC take-profit to a structural trailing stop.
_Avoid_: Big trend day, 5% move day

**Intraday Trade Journal**:
The local SQLite ledger recording daily session resets, state-machine events, simulated or executed trades, realized PnL, and backtest performance metrics.
_Avoid_: Portfolio file, prediction log

**Trading-Day Supervisor**:
The calendar-aware session lifecycle coordinator that activates before `XTAI` regular market open, enforces the `13:15` flatten window (in `intraday` mode) and post-close cutoff, emits lifecycle notifications, and idles across non-trading days.
_Avoid_: Cron job, polling daemon

## Cash Swing & Small-Capital Portfolio

**Cash Swing**:
A long-only, cash-secured multi-day Taiwan equity strategy (`swing` mode) supporting odd-lot execution and overnight holds without margin or day-trade qualification.
_Avoid_: Buy and hold, margin swing, day-trade override

**Odd Lot**:
Any Taiwan equity order quantity strictly below one `Board Lot` (`1` to `999` shares, `零股`), subject to a separate odd-lot minimum brokerage commission and ineligible for same-day day trading.
_Avoid_: Fractional share, mini lot

**Rolling Weekly Volume Profile**:
A `Volume Profile` aggregated across the strictly completed prior five `XTAI` trading sessions (one trading week) to establish swing `POC`, `VAH`, and `VAL` without look-ahead bias.
_Avoid_: Moving average band, arbitrary lookback window

**T+1 Sellability**:
The Taiwan non-day-trade settlement constraint prohibiting same-day sale of newly bought shares (`trade_date > entry_date`), queuing any `T+0` stop breach (`STOP_BREACHED_T0_LOCKED`) for exit at the next trading session's open.
_Avoid_: Same-day stop, T+0 sell

**Cash Buying Power**:
The unencumbered TWD cash available for new `Cash Swing` entries (`equity - open_cost_basis`), capped per position at `equity / max_concurrent_positions` so total deployed capital never exceeds `100%` cash.
_Avoid_: Margin power, credit limit

**Portfolio Drawdown Halt**:
A `Cash Swing` risk circuit breaker (`PORTFOLIO_DRAWDOWN_HALT`) triggered when portfolio equity drops at least `6.0%` from its High-Water Mark, blocking all new entries while keeping exits active for open positions.
_Avoid_: Daily halt, soft warning

**Statutory Sell Tax**:
Taiwan's non-day-trade securities transaction tax applied on sell legs in `Cash Swing` mode (`0.30%` for regular stocks and `0.10%` for `00`-prefixed Taiwan ETFs), replacing the `0.15%` day-trade tax rate.
_Avoid_: Flat tax, day-trade rate

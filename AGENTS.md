# Agent Instructions — StockPulse

## Overview

`StockPulse` is a standalone Python 3.12 application for Taiwan equity (`XTAI`) short-term intraday analysis, real-time orderflow monitoring, risk management, and zero-lookahead backtesting built on **Auction Market Theory** (Volume Profile + real-time Orderflow via Fugle MarketData Free API) and **Leading Information** (volume distribution, aggressor-side CVD, statistically derived outlier big trades, and structural candle confirmation).

Read [`GLOSSARY.md`](GLOSSARY.md) and [`docs/adr/`](docs/adr/) before modifying domain terminology, microstructure rules, or module seams.

## Non-Negotiable Invariants

1. **Exact Decimal Arithmetic**: All prices, Taiwan Tick Size rounding, position sizing (Board Lots / shares), commission, `0.15%` day-trade tax, Cost-Adjusted Break-Even, realized/unrealized PnL, configurable per-trade intraday risk (`STOCKPULSE_INTRADAY_RISK_PCT`, default `1.0%`), intraday Cash Buying Power cap (`STOCKPULSE_ENFORCE_CASH_CAP`), and `2.0%` daily max loss limits MUST use `decimal.Decimal` — never IEEE-754 `float` for ledger, pricing, or risk calculations.
2. **Objective Criteria Only (No Lagging Indicators, No Subjective Magic Thresholds)**: Never introduce lagging oscillators (`RSI`, `MACD`, `SMA`) or arbitrary stock-specific dollar/percentage constants into core signals. All thresholds MUST come from statistical distributions (`P99` + log-MAD modified Z-score, `Q1` trough, `70%` Value Area), structural inequalities (`body > combined_wicks`, absent ahead POC, `range > 2 × prior_VA_width`), or statutory TWSE/TPEx rules.
3. **Zero Look-Ahead Bias (Anti-Leakage)**: Prior-session Volume Profile (`POC`, `VAH`, `VAL`) MUST use strictly completed prior-day bars; Impulse LVN, Outlier Big Trade statistics, and 1m/5m state transitions MUST only consume prints/bars up to the current timestamp. Filter out `isTrial=true` auction prints.
4. **Deterministic Dual-Mode Risk Enforcement (`intraday` default & `swing` opt-in)**: Stops MUST align to valid Taiwan Tick Sizes and anchor structurally outside the LVN / retest extreme (`min/max(big_trade, active_lvn, retest_extreme) ± 1 tick`). In `intraday` mode (default), `DAILY_LOSS_HALT` (`>= 2.0%` daily loss) MUST deterministically block all new entries for the rest of the session, Cash Buying Power cap (`STOCKPULSE_ENFORCE_CASH_CAP`) prevents concurrent board-lot notional + commission from exceeding available cash, Profit Rolling MUST cap post-profit aggressive risk so worst-case daily PnL stays `>= 0`, and mandatory `EOD_FLATTEN` triggers at `13:15 Asia/Taipei` with daily reset to `0` on the next trading day. In `swing` (Cash Swing, opt-in) mode, entries are long-only and cash-secured (`<= 100%` Cash Buying Power including buy-leg commission), `T+1` Sellability blocks same-day sales (`exit_date <= entry_date`), and `PORTFOLIO_DRAWDOWN_HALT` (`>= 6.0%` drawdown from High-Water Mark) deterministically blocks all new entries while keeping exits active.
5. **No YAML Configs & No Secrets Committed**: Configuration lives strictly in environment variables (`.env`, gitignored) and CLI flags, with runtime state in local SQLite (`.data/journal.db`, gitignored; `/app/.data/journal.db` inside the `stockpulse` Docker container via `stockpulse_data` volume). Never commit `.env` or API keys, and do not re-introduce `.yaml` config files.

## Commands

- Install / sync dev environment: `uv sync`
- Targeted tests: `uv run pytest tests/test_risk_and_journal.py`
- Full verification: `uv run ruff check src tests && uv run ty check src tests && uv run pytest`
- CLI entrypoint: `uv run stockcli --help`

## Agent skills

### Issue tracker

GitHub issues via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) mapped to GitHub issue labels. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

---
status: accepted
---

# Pivot StockPulse to a Deterministic Taiwan-Only Auction Market & Orderflow System

StockPulse previously operated as a TW/US 1–5 day swing ensemble combining lagging daily indicators (RSI, MACD, SMA), GBDT + PyTorch ONNX models trained on Colab, a two-stage Gemini LLM pipeline, yfinance/TWSE/FinMind feeds, GCS sync, and YAML portfolio/watchlist/risk configs. We decided to replace that entire architecture with a pure deterministic, Taiwan-only (`XTAI`) intraday system built on Auction Market Theory (Volume Profile + real-time Orderflow via Fugle MarketData Free API), configured solely through environment variables (`.env`), CLI flags, and a local SQLite journal with zero `.yaml` files, zero ML models, and zero LLM calls.

## Considered Options

- Keep the EOD ML ensemble and Gemini pipeline alongside a new intraday module.
- Keep Gemini as a pre-market news filter while removing ML.
- Remove ML, LLM, US market, legacy feeds, GCS, and YAML configs entirely in favor of a pure deterministic TW orderflow engine.

## Consequences

- Zero inference latency, zero LLM/Colab API cost, 100% reproducible backtests, and drastically smaller dependency footprint (`httpx`, `websockets`, `pandas`, `numpy`, `pydantic`, `pydantic-settings`, `exchange-calendars`, `typer`, `rich`).
- Legacy modules (`training`, `inference`, `llm`, `storage`, `features`, US market providers, YAML config files, and GCP/US deploy scripts) are removed rather than carried forward as dead paths.

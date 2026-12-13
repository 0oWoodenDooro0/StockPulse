# Agent Instructions — StockPulse

## Overview

`StockPulse` is a standalone Python 3.12 application for TW (`XTAI`) and US (`XNYS`) short-swing (1–5 trading days) stock prediction and post-open (+1h) advisory scheduling using self-trained ensemble models (LightGBM/CatBoost + PyTorch sequence model exported to ONNX via `google-colab-cli`) and a two-stage Gemini API pipeline.

Read [`GLOSSARY.md`](GLOSSARY.md) and [`docs/design/architecture.md`](docs/design/architecture.md) before modifying domain terminology or module seams.

## Non-Negotiable Invariants

1. **Exact Decimal Arithmetic**: Portfolio shares, moving weighted average cost, fees, realized/unrealized PnL, and risk thresholds MUST use `decimal.Decimal` — never IEEE-754 `float` for ledger/risk calculations.
2. **Long-Only Portfolio Guard**: Overselling (`sell_shares > holding.shares`) or non-positive quantities/prices MUST raise `ValueError` and leave state unchanged; full exit removes the holding from `PortfolioConfig.holdings` (resetting cost basis to `0`).
3. **Zero Look-Ahead Bias (Anti-Leakage)**: All scalers and cross-sectional statistics must fit strictly inside each Walk-forward training fold. Daily training features use `t-1` EOD + `t` open only; 1h post-open intraday features (with `IntradaySnapshot.volume_1h` strictly in shares / `股`) are separated to prevent train-serve skew.
4. **Deterministic Risk Before LLM**: Hard risk flags (`STOP_LOSS_BREACHED`, `TRAILING_STOP_HIT`, `OVERWEIGHT`) are computed deterministically in `stockpulse.risk` and enforced via post-validation on Gemini Structured Outputs (`STOP_LOSS_BREACHED` and `OVERWEIGHT` both set `forbid_add = True` and forbid `ADD`).
5. **No Secrets Committed**: Personal `config/portfolio.yaml`, `config/watchlist.yaml`, `config/risk.yaml`, and `.env` are gitignored.

## Commands

- Install / sync dev environment: `uv sync`
- Targeted tests: `uv run pytest tests/test_risk.py`
- Full verification: `uv run ruff check src tests && uv run pytest`
- CLI entrypoint: `uv run stockcli --help`

## Agent skills

### Issue tracker

GitHub issues via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) mapped to GitHub issue labels. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from stockpulse.config import Market, normalize_symbol
from stockpulse.features import resolve_us_sector_etf
from stockpulse.market.providers import TWMarketProvider, USMarketProvider
from stockpulse.storage.backend import LocalStorage
from stockpulse.training.pipeline import EnsembleTrainer, TrainingConfig
from stockpulse.training.universe import build_training_universe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Colab training entrypoint for StockPulse ensembles."
    )
    parser.add_argument("--market", required=True, choices=["tw", "us", "TW", "US"])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--version", default=None, help="Explicit artifact version tag.")
    parser.add_argument("--lookback-days", type=int, default=730)
    parser.add_argument(
        "--symbols",
        default="",
        help="Optional comma-separated symbol list overriding the core universe.",
    )
    parser.add_argument("--finmind-token", default=None)
    parser.add_argument(
        "--target-mode",
        default="alpha",
        choices=["alpha", "absolute"],
        help="Training target mode: benchmark-relative alpha or absolute up-move.",
    )
    parser.add_argument(
        "--val-dates",
        type=int,
        default=20,
        help="Number of trading dates per walk-forward validation fold (must be >= 5).",
    )
    args = parser.parse_args(argv)
    if args.val_dates < 5:
        parser.error("--val-dates must be >= 5")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    market = Market(args.market.upper())
    version = args.version or datetime.now(UTC).strftime("v%Y%m%d%H%M%S")
    finmind_token = (
        args.finmind_token
        or os.getenv("FINMIND_TOKEN")
        or os.getenv("STOCKPULSE_FINMIND_TOKEN", "")
        or None
    )

    end_date = date.today()
    start_date = end_date - timedelta(days=max(120, args.lookback_days))

    if args.symbols.strip():
        symbols = [normalize_symbol(s) for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = build_training_universe(market)

    provider = (
        TWMarketProvider(finmind_token=finmind_token)
        if market is Market.TW
        else USMarketProvider()
    )
    benchmark_symbol = "^TWII" if market is Market.TW else "^GSPC"
    benchmark_bars = provider.fetch_daily_history(
        benchmark_symbol, start_date, end_date, exchange=""
    )

    # US macro regime (^VIX / ^TNX) & sector ETF bars; fall back gracefully when unavailable
    vix_bars: pd.DataFrame | None = None
    tnx_bars: pd.DataFrame | None = None
    sector_bars_by_etf: dict[str, pd.DataFrame] = {}
    if market is Market.US:
        try:
            vix_bars = provider.fetch_daily_history("^VIX", start_date, end_date)
        except Exception as exc:
            print(f"[warn] skipping ^VIX daily history: {exc}")
            vix_bars = None
        try:
            tnx_bars = provider.fetch_daily_history("^TNX", start_date, end_date)
        except Exception as exc:
            print(f"[warn] skipping ^TNX daily history: {exc}")
            tnx_bars = None
        required_etfs = sorted(
            {etf for sym in symbols if (etf := resolve_us_sector_etf(sym)) is not None}
        )
        for etf in required_etfs:
            try:
                etf_df = provider.fetch_daily_history(etf, start_date, end_date)
                if not etf_df.empty:
                    sector_bars_by_etf[etf] = etf_df
            except Exception as exc:
                print(f"[warn] skipping sector ETF {etf} daily history: {exc}")

    panel_by_symbol: dict[str, pd.DataFrame] = {}
    chips_by_symbol: dict[str, pd.DataFrame] = {}
    margin_by_symbol: dict[str, pd.DataFrame] = {}

    for sym in symbols:
        try:
            bars = provider.fetch_daily_history(sym, start_date, end_date)
        except Exception as exc:
            print(f"[warn] skipping {sym} daily history: {exc}")
            continue
        if bars.empty:
            continue
        panel_by_symbol[sym] = bars
        if isinstance(provider, TWMarketProvider) and finmind_token:
            try:
                chips_by_symbol[sym] = provider.fetch_institutional_chips(
                    sym, start_date, end_date
                )
            except Exception as exc:
                print(f"[warn] skipping {sym} chips: {exc}")
            try:
                margin_by_symbol[sym] = provider.fetch_margin_balance(
                    sym, start_date, end_date
                )
            except Exception as exc:
                print(f"[warn] skipping {sym} margin: {exc}")

    trainer = EnsembleTrainer(
        storage=LocalStorage(args.output_dir),
        config=TrainingConfig(target_mode=args.target_mode, val_dates=args.val_dates),
    )
    result = trainer.train_from_panel(
        market=market,
        panel_by_symbol=panel_by_symbol,
        benchmark_bars=benchmark_bars,
        chips_by_symbol=chips_by_symbol or None,
        margin_by_symbol=margin_by_symbol or None,
        vix_bars=vix_bars,
        tnx_bars=tnx_bars,
        sector_bars_by_etf=sector_bars_by_etf or None,
        version=version,
    )
    summary = {
        "market": result.market.value,
        "version": result.version,
        "promoted": result.promoted,
        "oos_ic_5d": result.report.oos_ic_5d,
        "oos_brier_5d": result.report.oos_brier_5d,
        "oos_accuracy_5d": result.report.oos_accuracy_5d,
        "rejection_reasons": result.rejection_reasons,
        "artifact_prefix": result.artifact_prefix,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

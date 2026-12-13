from __future__ import annotations

import logging
import os
import tempfile
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from stockpulse.config import (
    AppSettings,
    HoldingPosition,
    Market,
    PortfolioConfig,
    load_portfolio,
    load_risk_config,
    load_watchlist,
    normalize_symbol,
    save_portfolio,
)
from stockpulse.features import (
    add_cross_sectional_ranks,
    build_eod_features,
    build_intraday_confirmation,
    build_sequence_tensors,
    resolve_us_sector_etf,
)
from stockpulse.inference import EnsemblePredictor, PredictionOutput
from stockpulse.journal import (
    JOURNAL_STORAGE_KEY,
    BackfillSummary,
    DriftReport,
    PredictionJournal,
    PredictionRecord,
    is_friday_report_day,
)
from stockpulse.llm import (
    AdvisoryReport,
    GeminiAdvisoryClient,
    HoldingAction,
    HoldingRecommendation,
    MarketNewsSummary,
    ShapDriver,
    SymbolAdvisoryContext,
    SymbolNewsDigest,
    WatchlistAction,
    WatchlistRecommendation,
    enforce_advisory_guardrails,
)
from stockpulse.market import (
    CachedMarketDataProvider,
    IntradaySnapshot,
    MarketDataProvider,
    TradingCalendar,
    TWMarketProvider,
    USMarketProvider,
)
from stockpulse.notify import DiscordNotifier
from stockpulse.risk import (
    PositionRiskAssessment,
    RiskFlag,
    evaluate_position_risk,
)
from stockpulse.storage import LocalStorage, StorageBackend

logger = logging.getLogger(__name__)

_RANK_FEATURE_CANDIDATES = ("ret_5d", "ret_20d", "vol_ratio_20d", "rsi_14")


class DailyRunResult(BaseModel):
    """Structured output returned by a daily post-open advisory run."""

    market: Market
    trade_date: date
    skipped: bool = False
    skip_reason: str | None = None
    dry_run: bool = False
    model_version: str | None = None
    backfill_summary: BackfillSummary | None = None
    drift_report: DriftReport | None = None
    report: AdvisoryReport | None = None
    contexts: list[SymbolAdvisoryContext] = Field(default_factory=list)
    discord_payloads: list[dict[str, Any]] = Field(default_factory=list)
    updated_peak_prices: dict[str, Decimal] = Field(default_factory=dict)
    journal_records_written: int = 0


def build_market_provider(
    market: Market,
    settings: AppSettings,
    storage: StorageBackend,
) -> MarketDataProvider:
    """Create the default cached market data provider for TW or US."""
    base: MarketDataProvider
    if market is Market.TW:
        base = TWMarketProvider(finmind_token=settings.finmind_token)
    else:
        base = USMarketProvider()
    return CachedMarketDataProvider(base, storage=storage, market=market)


def _append_open_only_row(
    bars: pd.DataFrame, trade_date: date, open_price: Decimal
) -> pd.DataFrame:
    """Ensure ``trade_date`` exists with only ``open`` populated (strictly zero close leakage)."""
    df = bars.copy()
    if not df.empty and trade_date in set(df["date"]):
        mask = df["date"] == trade_date
        df.loc[mask, "open"] = float(open_price)
        return df.sort_values("date").reset_index(drop=True)

    open_val = float(open_price)
    new_row = pd.DataFrame(
        [
            {
                "date": trade_date,
                "open": open_val,
                "high": float("nan"),
                "low": float("nan"),
                "close": float("nan"),
                "volume": float("nan"),
            }
        ]
    )
    combined = pd.concat([df, new_row], ignore_index=True)
    return combined.sort_values("date").reset_index(drop=True)


def _build_deterministic_fallback_report(
    market: Market,
    trade_date: date,
    model_version: str,
    contexts: list[SymbolAdvisoryContext],
) -> AdvisoryReport:
    """Build a deterministic advisory report when ``--no-llm`` is requested."""
    risk_warnings: list[str] = []
    holding_recs: list[HoldingRecommendation] = []
    watchlist_recs: list[WatchlistRecommendation] = []
    risk_by_symbol: dict[str, PositionRiskAssessment] = {}

    for ctx in contexts:
        if ctx.risk_assessment is not None:
            risk = ctx.risk_assessment
            risk_by_symbol[ctx.symbol] = risk
            if risk.flags:
                risk_warnings.append(
                    f"{ctx.symbol}: {', '.join(f.value for f in risk.flags)}"
                )
            if RiskFlag.STOP_LOSS_BREACHED in risk.flags:
                action = HoldingAction.STOP_LOSS
                rationale = "Deterministic stop-loss threshold breached."
            elif RiskFlag.TRAILING_STOP_HIT in risk.flags:
                action = HoldingAction.TRIM
                rationale = "Deterministic trailing-stop drawdown hit."
            elif ctx.p_up_5d >= 0.60 and not risk.forbid_add:
                action = HoldingAction.ADD
                rationale = f"Ensemble 5d p_up={ctx.p_up_5d:.1%} above 60% with no risk flags."
            elif ctx.p_up_5d <= 0.40:
                action = HoldingAction.TRIM
                rationale = f"Weak 5d ensemble probability ({ctx.p_up_5d:.1%})."
            else:
                action = HoldingAction.HOLD
                rationale = f"Neutral ensemble outlook (5d p_up={ctx.p_up_5d:.1%})."

            holding_recs.append(
                HoldingRecommendation(
                    symbol=ctx.symbol,
                    action=action,
                    confidence=round(abs(ctx.p_up_5d - 0.5) * 2.0, 4),
                    rationale=rationale,
                    key_levels=[
                        f"1h={ctx.intraday_snapshot.price_1h}",
                        f"avg_cost={risk.avg_cost}",
                    ],
                    model_news_divergence=False,
                )
            )
        else:
            if ctx.p_up_5d >= 0.60:
                wl_action = WatchlistAction.BUY_WATCH
                trigger = f"Confirm hold above {ctx.intraday_snapshot.open_price}"
            elif ctx.p_up_5d <= 0.40:
                wl_action = WatchlistAction.AVOID
                trigger = "Wait for trend reversal"
            else:
                wl_action = WatchlistAction.WAIT
                trigger = "Await clearer 5d conviction"

            watchlist_recs.append(
                WatchlistRecommendation(
                    symbol=ctx.symbol,
                    action=wl_action,
                    confidence=round(abs(ctx.p_up_5d - 0.5) * 2.0, 4),
                    rationale=(
                        f"Ensemble 1d={ctx.p_up_1d:.1%}, 5d={ctx.p_up_5d:.1%}, "
                        f"exp_ret_5d={ctx.expected_return_5d:+.2%} (LLM disabled)."
                    ),
                    trigger_condition=trigger,
                    model_news_divergence=False,
                )
            )

    report = AdvisoryReport(
        market=market,
        trade_date=trade_date,
        model_version=model_version,
        market_overview=f"{market.value} deterministic post-open summary (LLM disabled).",
        risk_warnings=risk_warnings,
        holding_recommendations=holding_recs,
        watchlist_recommendations=watchlist_recs,
        news_degraded=True,
    )
    return enforce_advisory_guardrails(report, risk_by_symbol)


def _resolve_journal(
    settings: AppSettings,
    storage: StorageBackend,
    journal: PredictionJournal | None,
    *,
    dry_run: bool,
) -> tuple[PredictionJournal, tempfile.TemporaryDirectory[str] | None, bool]:
    """Return ``(journal, tmp_dir, needs_remote_sync)`` without side effects on dry-run."""
    if journal is not None:
        return journal, None, False
    if dry_run or not isinstance(storage, LocalStorage):
        tmp_dir = tempfile.TemporaryDirectory(prefix="stockpulse_journal_")
        j = PredictionJournal(Path(tmp_dir.name) / "journal.db")
        if storage.exists(JOURNAL_STORAGE_KEY):
            j.pull_from_storage(storage, JOURNAL_STORAGE_KEY)
        return j, tmp_dir, (not dry_run and not isinstance(storage, LocalStorage))
    return PredictionJournal(storage.root / JOURNAL_STORAGE_KEY), None, False


def _extract_action_map(report: AdvisoryReport) -> dict[str, str]:
    actions: dict[str, str] = {}
    for rec in report.watchlist_recommendations:
        actions[normalize_symbol(rec.symbol)] = rec.action.value
    for rec in report.holding_recommendations:
        actions[normalize_symbol(rec.symbol)] = rec.action.value
    return actions


def run_daily_advisory(
    market: Market,
    *,
    settings: AppSettings | None = None,
    storage: StorageBackend | None = None,
    provider: MarketDataProvider | None = None,
    calendar: TradingCalendar | None = None,
    predictor: EnsemblePredictor | None = None,
    llm_client: GeminiAdvisoryClient | None = None,
    notifier: DiscordNotifier | None = None,
    journal: PredictionJournal | None = None,
    trade_date: date | None = None,
    dry_run: bool = False,
    force: bool = False,
    use_llm: bool = True,
    lookback_days: int = 180,
) -> DailyRunResult:
    """Execute the complete daily +1h post-open prediction and advisory pipeline."""
    cfg = settings or AppSettings()
    store = storage or cfg.build_storage()
    cal = calendar or TradingCalendar()
    target_date = trade_date or datetime.now(ZoneInfo(market.timezone_name)).date()

    if not force and not cal.is_trading_day(market, target_date):
        return DailyRunResult(
            market=market,
            trade_date=target_date,
            skipped=True,
            skip_reason=f"{market.value} market is closed on {target_date.isoformat()}",
            dry_run=dry_run,
        )

    mkt_provider = provider or build_market_provider(market, cfg, store)
    watchlist = load_watchlist(store)
    portfolio = load_portfolio(store)
    risk_config = load_risk_config(store)

    mkt_wl = watchlist.for_market(market)
    market_holdings = [h for h in portfolio.holdings if h.market is market]

    symbol_order: list[str] = []
    name_map: dict[str, str] = {}
    exchange_map: dict[str, str] = {}
    for item in mkt_wl.symbols:
        symbol_order.append(item.symbol)
        name_map[item.symbol] = item.name
        exchange_map[item.symbol] = item.exchange or ("TWSE" if market is Market.TW else "")
    for holding in market_holdings:
        if holding.symbol not in name_map:
            symbol_order.append(holding.symbol)
            name_map[holding.symbol] = holding.name
            exchange_map[holding.symbol] = "TWSE" if market is Market.TW else ""
        elif holding.name and not name_map[holding.symbol]:
            name_map[holding.symbol] = holding.name

    if not symbol_order:
        return DailyRunResult(
            market=market,
            trade_date=target_date,
            skipped=True,
            skip_reason=f"No watchlist symbols or holdings configured for {market.value}",
            dry_run=dry_run,
        )

    active_journal, tmp_journal_dir, needs_remote_sync = _resolve_journal(
        cfg, store, journal, dry_run=dry_run
    )
    try:
        backfill_summary = active_journal.backfill_outcomes(
            market=market,
            provider=mkt_provider,
            calendar=cal,
            as_of_date=target_date,
            exchanges=exchange_map,
        )
        drift_report: DriftReport | None = (
            active_journal.compute_drift_report(
                market=market, as_of_date=target_date, calendar=cal
            )
            if is_friday_report_day(target_date)
            else None
        )

        # Fetch benchmark history + per-symbol daily bars and +1h intraday snapshots
        hist_start = target_date - timedelta(days=lookback_days)
        benchmark_bars = mkt_provider.fetch_daily_history(
            mkt_wl.benchmark, hist_start, target_date
        )

        # US macro regime (^VIX / ^TNX) & sector ETF bars; fall back gracefully when unavailable
        vix_bars: pd.DataFrame | None = None
        tnx_bars: pd.DataFrame | None = None
        sector_bars_by_etf: dict[str, pd.DataFrame] = {}
        if market is Market.US:
            try:
                vix_bars = mkt_provider.fetch_daily_history("^VIX", hist_start, target_date)
            except Exception as exc:
                logger.warning("Failed fetching ^VIX daily history: %s", exc)
            try:
                tnx_bars = mkt_provider.fetch_daily_history("^TNX", hist_start, target_date)
            except Exception as exc:
                logger.warning("Failed fetching ^TNX daily history: %s", exc)
            required_etfs = sorted(
                {etf for sym in symbol_order if (etf := resolve_us_sector_etf(sym)) is not None}
            )
            for etf in required_etfs:
                try:
                    etf_df = mkt_provider.fetch_daily_history(etf, hist_start, target_date)
                    if not etf_df.empty:
                        sector_bars_by_etf[etf] = etf_df
                except Exception as exc:
                    logger.warning("Failed fetching US sector ETF %s daily history: %s", etf, exc)

        snapshots: dict[str, IntradaySnapshot] = {}
        bars_by_symbol: dict[str, pd.DataFrame] = {}
        chips_by_symbol: dict[str, pd.DataFrame | None] = {}
        margin_by_symbol: dict[str, pd.DataFrame | None] = {}

        base_provider = getattr(mkt_provider, "_provider", mkt_provider)
        for sym in symbol_order:
            ex = exchange_map.get(sym, "")
            snap = mkt_provider.fetch_intraday_snapshot(
                sym, exchange=ex, expected_date=target_date
            )
            snapshots[sym] = snap
            raw_bars = mkt_provider.fetch_daily_history(sym, hist_start, target_date, exchange=ex)
            bars_by_symbol[sym] = _append_open_only_row(raw_bars, target_date, snap.open_price)

            if market is Market.TW and hasattr(base_provider, "fetch_institutional_chips"):
                try:
                    chips_by_symbol[sym] = base_provider.fetch_institutional_chips(
                        sym, hist_start, target_date
                    )
                except Exception as exc:
                    logger.warning("Failed fetching TW chips for %s: %s", sym, exc)
                    chips_by_symbol[sym] = None
            else:
                chips_by_symbol[sym] = None

            if market is Market.TW and hasattr(base_provider, "fetch_margin_balance"):
                try:
                    margin_by_symbol[sym] = base_provider.fetch_margin_balance(
                        sym, hist_start, target_date
                    )
                except Exception as exc:
                    logger.warning("Failed fetching TW margin for %s: %s", sym, exc)
                    margin_by_symbol[sym] = None
            else:
                margin_by_symbol[sym] = None

        # Per-market native-currency denominator for deterministic OVERWEIGHT evaluation
        total_market_value = sum(
            (h.shares * snapshots[h.symbol].price_1h for h in market_holdings),
            Decimal("0"),
        )
        risk_by_symbol: dict[str, PositionRiskAssessment] = {}
        updated_peak_prices: dict[str, Decimal] = {}
        updated_holdings: list[HoldingPosition] = []

        for h in portfolio.holdings:
            if h.market is not market:
                updated_holdings.append(h)
                continue
            snap = snapshots[h.symbol]
            assessment = evaluate_position_risk(
                holding=h,
                current_price=snap.price_1h,
                total_market_value=total_market_value,
                risk_config=risk_config,
            )
            risk_by_symbol[h.symbol] = assessment
            if h.peak_price is None or snap.price_1h > h.peak_price:
                updated_peak_prices[h.symbol] = snap.price_1h
                updated_holdings.append(h.model_copy(update={"peak_price": snap.price_1h}))
            else:
                updated_holdings.append(h)

        if updated_peak_prices and not dry_run:
            save_portfolio(store, PortfolioConfig(holdings=updated_holdings))

        # Load active ensemble predictor and assemble strictly leak-free features
        active_predictor = predictor or EnsemblePredictor.load(store, market=market)

        eod_frames: list[pd.DataFrame] = []
        seq_by_symbol: dict[str, np.ndarray] = {}
        for sym in symbol_order:
            bars = bars_by_symbol[sym]
            sector_etf = resolve_us_sector_etf(sym) if market is Market.US else None
            sector_bars = (
                sector_bars_by_etf.get(sector_etf) if sector_etf is not None else None
            )
            eod = build_eod_features(
                bars=bars,
                benchmark_bars=benchmark_bars,
                chips=chips_by_symbol[sym],
                margin=margin_by_symbol[sym],
                market=market,
                vix_bars=vix_bars,
                tnx_bars=tnx_bars,
                sector_bars=sector_bars,
            )
            eod["symbol"] = sym
            eod_frames.append(eod)

            seq_dates, x_seq = build_sequence_tensors(
                bars=bars,
                seq_len=active_predictor.schema.seq_len,
                benchmark_bars=benchmark_bars,
            )
            if len(seq_dates) == 0:
                raise ValueError(
                    f"Insufficient history for {sym} to construct seq_len="
                    f"{active_predictor.schema.seq_len} sequence tensor"
                )
            date_to_idx = {d: i for i, d in enumerate(seq_dates)}
            if target_date not in date_to_idx:
                raise ValueError(f"Sequence tensor missing target_date={target_date} for {sym}")
            seq_by_symbol[sym] = x_seq[date_to_idx[target_date]]

        panel = pd.concat(eod_frames, ignore_index=True)
        rank_targets = [c for c in _RANK_FEATURE_CANDIDATES if c in panel.columns]
        panel = add_cross_sectional_ranks(panel, feature_cols=rank_targets, date_col="date")

        target_rows = panel[panel["date"] == target_date].set_index("symbol").loc[symbol_order]
        target_rows = target_rows.reset_index()
        x_seq_batch = np.stack([seq_by_symbol[sym] for sym in symbol_order], axis=0)

        predictions = active_predictor.predict_batch(
            symbols=symbol_order,
            eod_features=target_rows,
            x_seq=x_seq_batch,
            top_k_shap=5,
        )
        pred_by_symbol: dict[str, PredictionOutput] = {p.symbol: p for p in predictions}

        # Stage 1 & Stage 2 Gemini synthesis (or deterministic offline fallback)
        news_by_symbol: dict[str, SymbolNewsDigest] = {}
        news_summary: MarketNewsSummary | None = None

        if use_llm:
            api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
            active_llm = llm_client or GeminiAdvisoryClient(
                news_model=cfg.gemini_news_model,
                synthesis_model=cfg.gemini_synthesis_model,
                api_key=api_key,
            )
            news_summary = active_llm.fetch_news_digest(market, target_date, symbol_order)
            news_by_symbol = {
                normalize_symbol(d.symbol): d for d in news_summary.symbol_digests
            }

        contexts: list[SymbolAdvisoryContext] = []
        for sym in symbol_order:
            pred = pred_by_symbol[sym]
            contexts.append(
                SymbolAdvisoryContext(
                    market=market,
                    symbol=sym,
                    name=name_map.get(sym, ""),
                    intraday_snapshot=snapshots[sym],
                    intraday_confirmation=build_intraday_confirmation(snapshots[sym]),
                    p_up_1d=pred.p_up_1d,
                    p_up_5d=pred.p_up_5d,
                    expected_return_5d=pred.expected_return_5d,
                    uncertainty=pred.uncertainty,
                    shap_top5=[
                        ShapDriver(
                            feature=attr.feature,
                            value=attr.value,
                            shap_value=attr.shap_value,
                            direction=attr.direction,
                        )
                        for attr in pred.shap_top5
                    ],
                    risk_assessment=risk_by_symbol.get(sym),
                    news_digest=news_by_symbol.get(sym),
                )
            )

        if use_llm:
            assert news_summary is not None
            report = active_llm.synthesize_advisory(
                market=market,
                trade_date=target_date,
                model_version=active_predictor.version,
                contexts=contexts,
                news_summary=news_summary,
            )
        else:
            report = _build_deterministic_fallback_report(
                market=market,
                trade_date=target_date,
                model_version=active_predictor.version,
                contexts=contexts,
            )

        # Persist prediction journal records (skipped on dry_run)
        journal_written = 0
        if not dry_run:
            action_map = _extract_action_map(report)
            run_id = f"{market.value.lower()}-{target_date.isoformat()}-{uuid.uuid4().hex[:8]}"
            now_utc = datetime.now(UTC)
            records = [
                PredictionRecord(
                    run_id=run_id,
                    timestamp=now_utc,
                    trade_date=target_date,
                    market=market,
                    symbol=ctx.symbol,
                    price_1h=float(ctx.intraday_snapshot.price_1h),
                    model_version=active_predictor.version,
                    p_up_1d=ctx.p_up_1d,
                    p_up_5d=ctx.p_up_5d,
                    expected_return_5d=ctx.expected_return_5d,
                    recommended_action=action_map.get(ctx.symbol, "WAIT"),
                    news_sentiment=(
                        ctx.news_digest.sentiment_score if ctx.news_digest is not None else None
                    ),
                )
                for ctx in contexts
            ]
            journal_written = active_journal.record_predictions(records)
            if needs_remote_sync:
                active_journal.push_to_storage(store, JOURNAL_STORAGE_KEY)

        active_notifier = notifier or DiscordNotifier(webhook_url=cfg.discord_webhook_url)
        discord_payloads = active_notifier.send_advisory(
            report,
            contexts=contexts,
            drift_report=drift_report,
            dry_run=dry_run,
        )

        return DailyRunResult(
            market=market,
            trade_date=target_date,
            skipped=False,
            dry_run=dry_run,
            model_version=active_predictor.version,
            backfill_summary=backfill_summary,
            drift_report=drift_report,
            report=report,
            contexts=contexts,
            discord_payloads=discord_payloads,
            updated_peak_prices=updated_peak_prices,
            journal_records_written=journal_written,
        )
    finally:
        if tmp_journal_dir is not None:
            tmp_journal_dir.cleanup()

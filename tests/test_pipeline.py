from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from stockpulse.config import (
    AppSettings,
    HoldingPosition,
    Market,
    PortfolioConfig,
    RiskConfig,
    WatchlistConfig,
    load_portfolio,
    save_portfolio,
    save_risk_config,
    save_watchlist,
)
from stockpulse.journal import JOURNAL_STORAGE_KEY, PredictionJournal
from stockpulse.llm import (
    AdvisoryReport,
    GeminiAdvisoryClient,
    HoldingAction,
    HoldingRecommendation,
    MarketNewsSummary,
    NewsItem,
    SymbolNewsDigest,
    WatchlistAction,
    WatchlistRecommendation,
)
from stockpulse.market import IntradaySnapshot, TradingCalendar
from stockpulse.notify import DiscordNotifier
from stockpulse.pipeline import run_daily_advisory
from stockpulse.storage import LocalStorage
from stockpulse.training import (
    EnsembleTrainer,
    PromotionThresholds,
    TrainingConfig,
)


def _synthetic_history(
    end_date: date,
    n_days: int = 120,
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    seed: int = 19,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [end_date - timedelta(days=n_days - i) for i in range(n_days)]
    bench_ret = rng.normal(0.0005, 0.008, size=n_days)
    bench_close = 100.0 * np.cumprod(1.0 + bench_ret)
    benchmark_bars = pd.DataFrame(
        {
            "date": dates,
            "open": bench_close * 0.999,
            "high": bench_close * 1.005,
            "low": bench_close * 0.995,
            "close": bench_close,
            "volume": rng.integers(5_000_000, 12_000_000, size=n_days),
        }
    )

    symbol_bars: dict[str, pd.DataFrame] = {}
    for idx, sym in enumerate(symbols):
        ret = bench_ret + (0.001 if idx == 0 else -0.0002) + rng.normal(0.0, 0.012, size=n_days)
        close = (100.0 + idx * 20.0) * np.cumprod(1.0 + ret)
        open_p = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        open_p[0] = close[0]
        symbol_bars[sym] = pd.DataFrame(
            {
                "date": dates,
                "open": open_p,
                "high": np.maximum(open_p, close) * 1.01,
                "low": np.minimum(open_p, close) * 0.99,
                "close": close,
                "volume": rng.integers(500_000, 2_000_000, size=n_days),
            }
        )
    return symbol_bars, benchmark_bars


class _FakeProvider:
    def __init__(
        self,
        symbol_bars: dict[str, pd.DataFrame],
        benchmark_bars: pd.DataFrame,
        snapshots: dict[str, IntradaySnapshot],
    ) -> None:
        self._symbol_bars = symbol_bars
        self._benchmark_bars = benchmark_bars
        self._snapshots = snapshots

    def fetch_daily_history(
        self, symbol: str, start: date, end: date, exchange: str = ""
    ) -> pd.DataFrame:
        df = (
            self._benchmark_bars
            if symbol.startswith("^")
            else self._symbol_bars[symbol]
        )
        mask = (df["date"] >= start) & (df["date"] <= end)
        return df.loc[mask].reset_index(drop=True)

    def fetch_intraday_snapshot(
        self, symbol: str, exchange: str = "", expected_date: date | None = None
    ) -> IntradaySnapshot:
        return self._snapshots[symbol]


class _FakeGeminiModels:
    def __init__(self, news_summary: MarketNewsSummary, raw_report: AdvisoryReport) -> None:
        self._news_summary = news_summary
        self._raw_report = raw_report
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if len(self.calls) == 1:
            return type("Resp", (), {"text": self._news_summary.model_dump_json()})()
        return type("Resp", (), {"text": self._raw_report.model_dump_json()})()


class _FakeGenAIClient:
    def __init__(self, news_summary: MarketNewsSummary, raw_report: AdvisoryReport) -> None:
        self.models = _FakeGeminiModels(news_summary, raw_report)


def _setup_workspace(
    tmp_path: Path,
    trade_date: date,
    price_overrides: dict[str, Decimal] | None = None,
) -> tuple[LocalStorage, _FakeProvider, str]:
    storage = LocalStorage(tmp_path)
    save_watchlist(storage, WatchlistConfig.from_symbols(us=["AAA", "BBB", "CCC"]))
    save_risk_config(storage, RiskConfig())

    symbol_bars, benchmark_bars = _synthetic_history(end_date=trade_date - timedelta(days=1))
    trainer = EnsembleTrainer(
        storage=storage,
        config=TrainingConfig(
            n_splits=2,
            min_train_dates=30,
            val_dates=10,
            purge_gap=5,
            seq_len=10,
            lgbm_n_estimators=12,
            catboost_iterations=12,
            seq_epochs=2,
            use_torch=False,
            random_state=7,
        ),
        thresholds=PromotionThresholds(
            min_oos_ic_5d=-1.0, max_oos_brier_5d=1.0, min_oos_accuracy_5d=0.0
        ),
    )
    train_res = trainer.train_from_panel(
        market=Market.US,
        panel_by_symbol=symbol_bars,
        benchmark_bars=benchmark_bars,
        version="v20260710",
    )
    assert train_res.promoted is True

    tz = ZoneInfo("America/New_York")
    as_of = datetime(trade_date.year, trade_date.month, trade_date.day, 10, 30, tzinfo=tz)
    snapshots: dict[str, IntradaySnapshot] = {}
    for sym, bars in symbol_bars.items():
        prev_close = Decimal(str(round(float(bars.iloc[-1]["close"]), 2)))
        price_1h = (
            price_overrides[sym]
            if price_overrides and sym in price_overrides
            else prev_close * Decimal("1.02")
        )
        open_p = prev_close * Decimal("1.01")
        snapshots[sym] = IntradaySnapshot(
            market=Market.US,
            symbol=sym,
            as_of=as_of,
            prev_close=prev_close,
            open_price=open_p,
            price_1h=price_1h,
            high_1h=max(open_p, price_1h) * Decimal("1.005"),
            low_1h=min(open_p, price_1h) * Decimal("0.995"),
            volume_1h=1_000_000,
            gap_from_prev_close_pct=(open_p - prev_close) / prev_close,
            change_from_open_pct=(price_1h - open_p) / open_p,
            source="yfinance",
        )

    return storage, _FakeProvider(symbol_bars, benchmark_bars, snapshots), train_res.version


def test_run_daily_advisory_skips_holiday_unless_forced(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    save_watchlist(storage, WatchlistConfig.from_symbols(us=["AAA"]))
    result = run_daily_advisory(
        market=Market.US,
        settings=AppSettings(workspace_root=tmp_path, _env_file=None),
        storage=storage,
        calendar=TradingCalendar(),
        trade_date=date(2026, 1, 1),  # US New Year's Day holiday
        dry_run=True,
    )
    assert result.skipped is True
    assert result.skip_reason is not None
    assert "closed" in result.skip_reason.lower()


def test_run_daily_advisory_end_to_end_guardrail_override_peak_price_and_friday_drift(
    tmp_path: Path,
) -> None:
    # 2026-07-10 is a Friday (US trading day)
    trade_date = date(2026, 7, 10)
    storage, provider, version = _setup_workspace(
        tmp_path,
        trade_date=trade_date,
        price_overrides={
            "AAA": Decimal("85.00"),  # -15% vs avg_cost 100 -> STOP_LOSS_BREACHED!
            "BBB": Decimal("150.00"),  # Above old peak 130 -> peak_price should update!
            "CCC": Decimal("145.00"),
        },
    )

    save_portfolio(
        storage,
        PortfolioConfig(
            holdings=[
                HoldingPosition(
                    market=Market.US,
                    symbol="AAA",
                    name="Alpha",
                    shares=Decimal("10"),
                    avg_cost=Decimal("100"),
                    total_cost=Decimal("1000"),
                    peak_price=Decimal("105"),
                    currency="USD",
                ),
                HoldingPosition(
                    market=Market.US,
                    symbol="BBB",
                    name="Beta",
                    shares=Decimal("10"),
                    avg_cost=Decimal("120"),
                    total_cost=Decimal("1200"),
                    peak_price=Decimal("130"),
                    currency="USD",
                ),
            ]
        ),
    )

    news_summary = MarketNewsSummary(
        market=Market.US,
        as_of_date=trade_date,
        macro_headlines=["US CPI cooled slightly"],
        overall_sentiment=0.5,
        symbol_digests=[
            SymbolNewsDigest(
                symbol="AAA",
                sentiment_score=-1.2,
                catalysts=["Guidance cut"],
                items=[
                    NewsItem(
                        title="AAA lowers outlook",
                        summary="Lower Q3 margin guidance",
                        url="https://example.com/aaa",
                        sentiment_score=-1.2,
                    )
                ],
            )
        ],
    )
    # Intentionally make Gemini propose ADD on STOP_LOSS_BREACHED AAA to prove post-validation!
    raw_report = AdvisoryReport(
        market=Market.US,
        trade_date=trade_date,
        model_version=version,
        market_overview="Mixed US open",
        risk_warnings=["AAA breached stop loss"],
        holding_recommendations=[
            HoldingRecommendation(
                symbol="AAA",
                action=HoldingAction.ADD,
                confidence=0.6,
                rationale="Dip buy attempt",
                key_levels=["Support 80"],
                model_news_divergence=True,
                divergence_note="Model mildly positive while news negative",
            ),
            HoldingRecommendation(
                symbol="BBB",
                action=HoldingAction.HOLD,
                confidence=0.75,
                rationale="Trend intact",
                key_levels=["Trail 141"],
                model_news_divergence=False,
            ),
        ],
        watchlist_recommendations=[
            WatchlistRecommendation(
                symbol="CCC",
                action=WatchlistAction.BUY_WATCH,
                confidence=0.7,
                rationale="Strong relative momentum",
                trigger_condition="Break above 146",
                model_news_divergence=False,
            )
        ],
    )
    llm_client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=_FakeGenAIClient(news_summary, raw_report),
    )

    posted_payloads: list[dict[str, Any]] = []

    def _discord_handler(request: httpx.Request) -> httpx.Response:
        posted_payloads.append(dict(request.read() and httpx.Response(200).status_code and {}))
        return httpx.Response(204)

    notifier = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        http_client=httpx.Client(transport=httpx.MockTransport(_discord_handler)),
        max_retries=1,
        backoff_seconds=0.0,
    )

    # First run with --dry-run: MUST NOT mutate portfolio peak_price, journal, or send Discord HTTP
    dry_res = run_daily_advisory(
        market=Market.US,
        settings=AppSettings(workspace_root=tmp_path, _env_file=None),
        storage=storage,
        provider=provider,
        calendar=TradingCalendar(),
        llm_client=llm_client,
        notifier=notifier,
        trade_date=trade_date,
        dry_run=True,
    )
    assert dry_res.skipped is False
    assert dry_res.dry_run is True
    assert dry_res.report is not None
    aaa_rec = next(r for r in dry_res.report.holding_recommendations if r.symbol == "AAA")
    assert aaa_rec.action is HoldingAction.STOP_LOSS
    assert len(dry_res.report.guardrail_overrides) >= 1
    assert dry_res.drift_report is not None  # Friday attaches drift report
    assert len(posted_payloads) == 0
    assert load_portfolio(storage).find(Market.US, "BBB").peak_price == Decimal("130")
    assert not storage.exists(JOURNAL_STORAGE_KEY)

    # Every SymbolAdvisoryContext must have intraday_confirmation & Stage 2 prompt valid JSON
    assert len(dry_res.contexts) == 3
    for ctx in dry_res.contexts:
        assert ctx.intraday_confirmation is not None
        assert 0.0 <= ctx.intraday_confirmation.intraday_range_position <= 1.0

    stage2_prompt = llm_client._client.models.calls[1]["contents"]  # type: ignore[attr-defined]
    stage2_json = stage2_prompt.split("\n\n", 1)[1]
    assert "NaN" not in stage2_json
    import json

    parsed_prompt = json.loads(
        stage2_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))
    )
    assert all(c["intraday_confirmation"] is not None for c in parsed_prompt["contexts"])

    # Now run LIVE (dry_run=False) with fresh fake Gemini client
    llm_client_live = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=_FakeGenAIClient(news_summary, raw_report),
    )
    live_res = run_daily_advisory(
        market=Market.US,
        settings=AppSettings(workspace_root=tmp_path, _env_file=None),
        storage=storage,
        provider=provider,
        calendar=TradingCalendar(),
        llm_client=llm_client_live,
        notifier=notifier,
        trade_date=trade_date,
        dry_run=False,
    )
    assert live_res.skipped is False
    assert live_res.journal_records_written == 3
    assert live_res.updated_peak_prices["BBB"] == Decimal("150.00")
    assert load_portfolio(storage).find(Market.US, "BBB").peak_price == Decimal("150.00")
    assert storage.exists(JOURNAL_STORAGE_KEY)
    assert len(posted_payloads) >= 1

    # Verify journal persisted all 3 symbols with post-validated action STOP_LOSS for AAA
    journal = PredictionJournal(tmp_path / "journal/journal.db")
    recs = {r.symbol: r for r in journal.list_predictions(market=Market.US)}
    assert set(recs.keys()) == {"AAA", "BBB", "CCC"}
    assert recs["AAA"].recommended_action == "STOP_LOSS"
    assert recs["BBB"].recommended_action == "HOLD"
    assert recs["CCC"].recommended_action == "BUY_WATCH"


def test_run_daily_advisory_no_llm_mode_works_offline(tmp_path: Path) -> None:
    trade_date = date(2026, 7, 8)
    storage, provider, _ = _setup_workspace(tmp_path, trade_date=trade_date)
    res = run_daily_advisory(
        market=Market.US,
        settings=AppSettings(workspace_root=tmp_path, _env_file=None),
        storage=storage,
        provider=provider,
        calendar=TradingCalendar(),
        trade_date=trade_date,
        dry_run=True,
        use_llm=False,
    )
    assert res.skipped is False
    assert res.report is not None
    assert len(res.report.watchlist_recommendations) == 3
    assert len(res.discord_payloads) >= 1


def test_run_daily_advisory_us_fetches_sector_etfs_for_train_serve_parity(
    tmp_path: Path,
) -> None:
    trade_date = date(2026, 7, 8)
    storage = LocalStorage(tmp_path)
    symbols = ("NVDA", "GOOGL", "JPM")
    save_watchlist(storage, WatchlistConfig.from_symbols(us=list(symbols)))
    save_risk_config(storage, RiskConfig())

    symbol_bars, benchmark_bars = _synthetic_history(
        end_date=trade_date - timedelta(days=1), symbols=symbols, seed=41
    )
    sector_bars, _ = _synthetic_history(
        end_date=trade_date - timedelta(days=1), symbols=("XLK", "XLC", "XLF"), seed=53
    )

    trainer = EnsembleTrainer(
        storage=storage,
        config=TrainingConfig(
            n_splits=2,
            min_train_dates=30,
            val_dates=10,
            purge_gap=5,
            seq_len=10,
            lgbm_n_estimators=12,
            catboost_iterations=12,
            seq_epochs=2,
            use_torch=False,
            random_state=7,
        ),
        thresholds=PromotionThresholds(
            min_oos_ic_5d=-1.0, max_oos_brier_5d=1.0, min_oos_accuracy_5d=0.0
        ),
    )
    train_res = trainer.train_from_panel(
        market=Market.US,
        panel_by_symbol=symbol_bars,
        benchmark_bars=benchmark_bars,
        sector_bars_by_etf=sector_bars,
        version="v_us_sector_serve",
    )
    assert train_res.promoted is True

    tz = ZoneInfo("America/New_York")
    as_of = datetime(trade_date.year, trade_date.month, trade_date.day, 10, 30, tzinfo=tz)
    snapshots: dict[str, IntradaySnapshot] = {}
    for sym, bars in symbol_bars.items():
        prev_close = Decimal(str(round(float(bars.iloc[-1]["close"]), 2)))
        open_p = prev_close * Decimal("1.01")
        price_1h = prev_close * Decimal("1.02")
        snapshots[sym] = IntradaySnapshot(
            market=Market.US,
            symbol=sym,
            as_of=as_of,
            prev_close=prev_close,
            open_price=open_p,
            price_1h=price_1h,
            high_1h=price_1h * Decimal("1.005"),
            low_1h=open_p * Decimal("0.995"),
            volume_1h=1_000_000,
            gap_from_prev_close_pct=(open_p - prev_close) / prev_close,
            change_from_open_pct=(price_1h - open_p) / open_p,
            source="yfinance",
        )

    all_bars = {**symbol_bars, **sector_bars}
    fetched_symbols: list[str] = []

    class _TrackingProvider(_FakeProvider):
        def fetch_daily_history(
            self, symbol: str, start: date, end: date, exchange: str = ""
        ) -> pd.DataFrame:
            fetched_symbols.append(symbol)
            return super().fetch_daily_history(symbol, start, end, exchange=exchange)

    provider = _TrackingProvider(all_bars, benchmark_bars, snapshots)
    res = run_daily_advisory(
        market=Market.US,
        settings=AppSettings(workspace_root=tmp_path, _env_file=None),
        storage=storage,
        provider=provider,
        calendar=TradingCalendar(),
        trade_date=trade_date,
        dry_run=True,
        use_llm=False,
    )
    assert res.skipped is False
    assert {"XLK", "XLC", "XLF"}.issubset(set(fetched_symbols))
    assert len(res.contexts) == 3

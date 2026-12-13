from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from stockpulse.config import Market
from stockpulse.journal import (
    JOURNAL_STORAGE_KEY,
    DriftThresholds,
    PredictionJournal,
    PredictionRecord,
    is_friday_report_day,
)
from stockpulse.market.calendar import TradingCalendar
from stockpulse.storage import LocalStorage


def _make_record(
    *,
    trade_date: date = date(2026, 1, 5),
    market: Market = Market.TW,
    symbol: str = "2330",
    price_1h: float = 100.0,
    p_up_1d: float = 0.6,
    p_up_5d: float = 0.65,
    expected_return_5d: float = 0.03,
    recommended_action: str = "HOLD",
) -> PredictionRecord:
    return PredictionRecord(
        run_id="run-001",
        timestamp=datetime(2026, 1, 5, 2, 0, 0, tzinfo=UTC),
        trade_date=trade_date,
        market=market,
        symbol=symbol,
        price_1h=price_1h,
        model_version="v1.0.0",
        p_up_1d=p_up_1d,
        p_up_5d=p_up_5d,
        expected_return_5d=expected_return_5d,
        recommended_action=recommended_action,
        news_sentiment=0.5,
    )


def test_is_friday_report_day() -> None:
    assert is_friday_report_day(date(2026, 1, 9)) is True  # Friday
    assert is_friday_report_day(date(2026, 1, 8)) is False  # Thursday
    assert is_friday_report_day(date(2026, 1, 10)) is False  # Saturday


def test_journal_record_and_idempotent_upsert(tmp_path: Path) -> None:
    assert JOURNAL_STORAGE_KEY == "journal/journal.db"
    db_path = tmp_path / "journal" / "journal.db"
    journal = PredictionJournal(db_path)

    rec1 = _make_record(symbol="2330", p_up_5d=0.65, recommended_action="HOLD")
    rec2 = _make_record(symbol="2317", p_up_5d=0.40, recommended_action="WATCH")
    count = journal.record_predictions([rec1, rec2])
    assert count == 2

    # Idempotent upsert for same (trade_date, market, symbol) updates prediction fields
    updated_rec1 = _make_record(symbol="2330", p_up_5d=0.72, recommended_action="ADD")
    assert journal.record_predictions([updated_rec1]) == 1

    rows = journal.list_predictions(market=Market.TW)
    assert len(rows) == 2
    by_symbol = {r.symbol: r for r in rows}
    assert by_symbol["2330"].p_up_5d == 0.72
    assert by_symbol["2330"].recommended_action == "ADD"
    assert by_symbol["2317"].p_up_5d == 0.40

    # Limit and market filter
    us_rec = _make_record(market=Market.US, symbol="aapl")
    journal.record_predictions([us_rec])
    assert len(journal.list_predictions(market=Market.US)) == 1
    assert journal.list_predictions(market=Market.US)[0].symbol == "AAPL"
    assert len(journal.list_predictions(limit=2)) == 2


class _FakeProvider:
    def __init__(self, bars_by_symbol: dict[str, dict[date, float]]) -> None:
        self.bars_by_symbol = bars_by_symbol
        self.calls: list[tuple[str, date, date, str]] = []

    def fetch_daily_history(
        self, symbol: str, start: date, end: date, exchange: str = ""
    ) -> pd.DataFrame:
        self.calls.append((symbol, start, end, exchange))
        symbol_bars = self.bars_by_symbol.get(symbol, {})
        rows = [
            {
                "date": d,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1000.0,
            }
            for d, close in sorted(symbol_bars.items())
            if start <= d <= end
        ]
        return pd.DataFrame(rows)

    def fetch_intraday_snapshot(
        self, symbol: str, exchange: str = "", expected_date: date | None = None
    ) -> object:
        raise NotImplementedError


def test_backfill_outcomes_respects_holidays_weekends_and_zero_return(
    tmp_path: Path, caplog
) -> None:
    journal = PredictionJournal(tmp_path / "journal.db")
    calendar = TradingCalendar()

    # US 2026-01-16 (Fri): 2026-01-19 (Mon) is MLK Day holiday.
    # +1 trading day = 2026-01-20 (Tue)
    # +5 trading days = 2026-01-26 (Mon)
    rec_aapl = _make_record(
        trade_date=date(2026, 1, 16),
        market=Market.US,
        symbol="AAPL",
        price_1h=100.0,
        p_up_1d=0.60,
        p_up_5d=0.40,
    )
    # Exact zero return test on 1d, missing 5d price for MSFT
    rec_msft = _make_record(
        trade_date=date(2026, 1, 16),
        market=Market.US,
        symbol="MSFT",
        price_1h=200.0,
        p_up_1d=0.55,
        p_up_5d=0.70,
    )
    journal.record_predictions([rec_aapl, rec_msft])

    provider = _FakeProvider(
        bars_by_symbol={
            "AAPL": {
                date(2026, 1, 20): 105.0,  # +5% -> p_up_1d=0.60 -> hit=True
                date(2026, 1, 26): 95.0,   # -5% -> p_up_5d=0.40 -> hit=True
            },
            "MSFT": {
                date(2026, 1, 20): 200.0,  # 0% -> p_up_1d=0.55 -> hit=False
                # 2026-01-26 missing!
            },
        }
    )

    with caplog.at_level(logging.WARNING):
        summary = journal.backfill_outcomes(
            market=Market.US,
            provider=provider,
            calendar=calendar,
            as_of_date=date(2026, 1, 26),
            exchanges={"AAPL": "NASDAQ"},
        )

    assert summary.market is Market.US
    assert summary.as_of_date == date(2026, 1, 26)
    assert summary.settled_1d_count == 2
    assert summary.settled_5d_count == 1
    assert summary.skipped_missing_price_count == 1
    assert any("MSFT" in rec.message for rec in caplog.records)

    rows = {r.symbol: r for r in journal.list_predictions(market=Market.US)}
    assert abs((rows["AAPL"].actual_ret_1d or 0.0) - 0.05) < 1e-9
    assert rows["AAPL"].hit_1d is True
    assert rows["AAPL"].settled_1d_at is not None
    assert abs((rows["AAPL"].actual_ret_5d or 0.0) - (-0.05)) < 1e-9
    assert rows["AAPL"].hit_5d is True
    assert rows["AAPL"].settled_5d_at is not None

    assert rows["MSFT"].actual_ret_1d == 0.0
    assert rows["MSFT"].hit_1d is False
    assert rows["MSFT"].actual_ret_5d is None
    assert rows["MSFT"].hit_5d is None

    # Verify exchange passed through
    assert ("AAPL", date(2026, 1, 20), date(2026, 1, 26), "NASDAQ") in provider.calls

    # Re-running backfill does not re-settle already settled horizons
    summary2 = journal.backfill_outcomes(
        market=Market.US,
        provider=provider,
        calendar=calendar,
        as_of_date=date(2026, 1, 26),
    )
    assert summary2.settled_1d_count == 0
    assert summary2.settled_5d_count == 0
    assert summary2.skipped_missing_price_count == 1


def _make_settled_5d(
    *,
    trade_date: date,
    symbol: str,
    p_up_5d: float,
    expected_return_5d: float,
    actual_ret_5d: float,
    p_up_1d: float = 0.6,
    actual_ret_1d: float | None = 0.01,
) -> PredictionRecord:
    hit_5d = (p_up_5d >= 0.5) == (actual_ret_5d > 0.0)
    hit_1d = ((p_up_1d >= 0.5) == (actual_ret_1d > 0.0)) if actual_ret_1d is not None else None
    now = datetime(2026, 1, 30, 8, 0, 0, tzinfo=UTC)
    return PredictionRecord(
        run_id="run-drift",
        timestamp=now,
        trade_date=trade_date,
        market=Market.US,
        symbol=symbol,
        price_1h=100.0,
        model_version="v1.0.0",
        p_up_1d=p_up_1d,
        p_up_5d=p_up_5d,
        expected_return_5d=expected_return_5d,
        recommended_action="HOLD",
        actual_ret_1d=actual_ret_1d,
        actual_ret_5d=actual_ret_5d,
        hit_1d=hit_1d,
        hit_5d=hit_5d,
        settled_1d_at=now if actual_ret_1d is not None else None,
        settled_5d_at=now,
    )


def test_compute_drift_report_hand_worked_metrics_and_thresholds(tmp_path: Path) -> None:
    journal = PredictionJournal(tmp_path / "journal.db")
    # 4 settled records inside window, plus 1 old record outside 20-trading-day window
    records = [
        _make_settled_5d(
            trade_date=date(2026, 1, 26),
            symbol="AAPL",
            p_up_5d=0.8,
            expected_return_5d=0.04,
            actual_ret_5d=0.05,
        ),
        _make_settled_5d(
            trade_date=date(2026, 1, 27),
            symbol="MSFT",
            p_up_5d=0.6,
            expected_return_5d=0.02,
            actual_ret_5d=0.01,
        ),
        _make_settled_5d(
            trade_date=date(2026, 1, 28),
            symbol="NVDA",
            p_up_5d=0.3,
            expected_return_5d=-0.01,
            actual_ret_5d=-0.02,
        ),
        _make_settled_5d(
            trade_date=date(2026, 1, 29),
            symbol="AMZN",
            p_up_5d=0.7,
            expected_return_5d=0.03,
            actual_ret_5d=-0.01,
        ),
        # Outside 20-trading-day window ending 2026-01-30 (must be excluded)
        _make_settled_5d(
            trade_date=date(2025, 12, 1),
            symbol="OLD",
            p_up_5d=0.9,
            expected_return_5d=0.10,
            actual_ret_5d=-0.20,
        ),
    ]
    journal.record_predictions(records)

    # Insufficient samples guard when min_samples=10
    guard_report = journal.compute_drift_report(
        market=Market.US,
        as_of_date=date(2026, 1, 30),
        window_trading_days=20,
        thresholds=DriftThresholds(min_samples=10),
    )
    assert guard_report.sample_count_5d == 4
    assert guard_report.insufficient_data is True
    assert guard_report.drift_detected is False
    assert guard_report.breach_reasons == []
    assert guard_report.recommendation_banner is None

    # Exact hand-worked metrics with min_samples=4
    ok_report = journal.compute_drift_report(
        market=Market.US,
        as_of_date=date(2026, 1, 30),
        window_trading_days=20,
        thresholds=DriftThresholds(
            min_samples=4,
            min_hit_rate_5d=0.60,
            max_brier_5d=0.20,
            min_ic_5d=0.10,
        ),
    )
    assert ok_report.insufficient_data is False
    assert ok_report.drift_detected is False
    assert abs((ok_report.hit_rate_5d or 0.0) - 0.75) < 1e-9
    assert abs((ok_report.brier_score_5d or 0.0) - 0.195) < 1e-9
    assert abs((ok_report.ic_5d or 0.0) - 0.8) < 1e-9

    # Tighter thresholds trigger drift detection + banner
    drift_report = journal.compute_drift_report(
        market=Market.US,
        as_of_date=date(2026, 1, 30),
        window_trading_days=20,
        thresholds=DriftThresholds(
            min_samples=4,
            min_hit_rate_5d=0.80,
            max_brier_5d=0.15,
            min_ic_5d=0.90,
        ),
    )
    assert drift_report.insufficient_data is False
    assert drift_report.drift_detected is True
    assert len(drift_report.breach_reasons) == 3
    assert drift_report.recommendation_banner == (
        "⚠️ 模型準確率出現漂移，建議執行 stockcli train 透過 Colab 重訓"
    )


def test_compute_drift_report_handles_constant_arrays_without_nan(tmp_path: Path) -> None:
    journal = PredictionJournal(tmp_path / "journal.db")
    records = [
        _make_settled_5d(
            trade_date=date(2026, 1, 26 + i),
            symbol=f"SYM{i}",
            p_up_5d=0.6,
            expected_return_5d=0.01,  # constant!
            actual_ret_5d=-0.02,       # constant and wrong!
        )
        for i in range(4)
    ]
    journal.record_predictions(records)

    report = journal.compute_drift_report(
        market=Market.US,
        as_of_date=date(2026, 1, 30),
        window_trading_days=20,
        thresholds=DriftThresholds(min_samples=4),
    )
    assert report.ic_5d == 0.0
    assert report.drift_detected is True


def test_journal_storage_sync_roundtrip(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path / "remote_storage")
    src_journal = PredictionJournal(tmp_path / "local1" / "journal.db")
    dst_journal = PredictionJournal(tmp_path / "local2" / "journal.db")

    # Pulling when remote key does not exist returns False
    assert dst_journal.pull_from_storage(storage) is False

    # Write multiple records in WAL mode and push to storage
    rec1 = _make_record(trade_date=date(2026, 1, 5), market=Market.TW, symbol="2330")
    rec2 = _make_record(trade_date=date(2026, 1, 6), market=Market.US, symbol="AAPL")
    src_journal.record_predictions([rec1, rec2])
    src_journal.push_to_storage(storage)

    assert storage.exists(JOURNAL_STORAGE_KEY)
    assert dst_journal.pull_from_storage(storage) is True

    pulled = dst_journal.list_predictions()
    assert len(pulled) == 2
    assert {(r.market, r.symbol) for r in pulled} == {
        (Market.TW, "2330"),
        (Market.US, "AAPL"),
    }

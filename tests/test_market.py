from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from stockpulse.config import Market
from stockpulse.market import (
    MARGIN_COLUMNS,
    CachedMarketDataProvider,
    TradingCalendar,
    TWMarketProvider,
    USMarketProvider,
    to_yfinance_ticker,
)
from stockpulse.storage import LocalStorage


def test_trading_calendar_handles_tw_and_us_dst_and_holidays() -> None:
    cal = TradingCalendar()

    # TW regular weekday (2026-07-08 Wednesday): open 09:00 -> post-open 10:00 Asia/Taipei
    tw_info = cal.session_info(Market.TW, date(2026, 7, 8))
    assert tw_info.is_trading_day is True
    assert tw_info.post_open_run_local is not None
    assert tw_info.post_open_run_local.hour == 10
    assert tw_info.post_open_run_local.minute == 0
    assert tw_info.post_open_run_taipei is not None
    assert tw_info.post_open_run_taipei.hour == 10

    # US Summer (EDT, UTC-4): 2026-07-08 10:30 EDT == 22:30 Asia/Taipei
    us_summer = cal.session_info(Market.US, date(2026, 7, 8))
    assert us_summer.is_trading_day is True
    assert us_summer.post_open_run_local is not None
    assert (us_summer.post_open_run_local.hour, us_summer.post_open_run_local.minute) == (10, 30)
    assert us_summer.post_open_run_taipei is not None
    assert (us_summer.post_open_run_taipei.hour, us_summer.post_open_run_taipei.minute) == (22, 30)

    # US Winter (EST, UTC-5): 2026-01-14 10:30 EST == 23:30 Asia/Taipei
    us_winter = cal.session_info(Market.US, date(2026, 1, 14))
    assert us_winter.is_trading_day is True
    assert us_winter.post_open_run_taipei is not None
    assert (us_winter.post_open_run_taipei.hour, us_winter.post_open_run_taipei.minute) == (23, 30)

    # US New Year's Day holiday (2026-01-01) and weekend (2026-07-11 Saturday)
    assert cal.is_trading_day(Market.US, date(2026, 1, 1)) is False
    assert cal.is_trading_day(Market.TW, date(2026, 7, 11)) is False


def test_to_yfinance_ticker_formats_tw_tpex_us_and_indices() -> None:
    assert to_yfinance_ticker(Market.TW, "2330", exchange="TWSE") == "2330.TW"
    assert to_yfinance_ticker(Market.TW, "8069", exchange="TPEX") == "8069.TWO"
    assert to_yfinance_ticker(Market.TW, "^TWII") == "^TWII"
    assert to_yfinance_ticker(Market.US, "nvda") == "NVDA"


class _FakeTicker:
    def __init__(self, fail_once: bool = False) -> None:
        self.calls = 0
        self.fail_once = fail_once

    def history(self, **kwargs: Any) -> pd.DataFrame:
        self.calls += 1
        if self.fail_once and self.calls == 1:
            raise RuntimeError("transient rate limit")
        interval = kwargs.get("interval", "1d")
        if interval == "5m":
            idx = pd.DatetimeIndex(
                [
                    datetime(2026, 7, 8, 9, 30, tzinfo=ZoneInfo("America/New_York")),
                    datetime(2026, 7, 8, 10, 25, tzinfo=ZoneInfo("America/New_York")),
                ]
            )
            return pd.DataFrame(
                {
                    "Open": [102.0, 103.5],
                    "High": [104.0, 105.0],
                    "Low": [101.0, 103.0],
                    "Close": [103.5, 104.04],
                    "Volume": [500_000, 300_000],
                },
                index=idx,
            )
        idx = pd.DatetimeIndex([date(2026, 7, 6), date(2026, 7, 7)])
        return pd.DataFrame(
            {
                "Open": [98.0, 99.0],
                "High": [100.0, 101.0],
                "Low": [97.0, 98.5],
                "Close": [99.0, 100.0],
                "Volume": [1_000_000, 1_200_000],
            },
            index=idx,
        )


class _FakeYFinance:
    def __init__(self, fail_once: bool = False) -> None:
        self.ticker = _FakeTicker(fail_once=fail_once)

    def Ticker(self, symbol: str) -> _FakeTicker:  # noqa: N802
        return self.ticker


def test_us_market_provider_retries_and_builds_intraday_snapshot() -> None:
    fake_yf = _FakeYFinance(fail_once=True)
    provider = USMarketProvider(yf_module=fake_yf, max_retries=2, backoff_seconds=0.0)

    df = provider.fetch_daily_history("NVDA", date(2026, 7, 1), date(2026, 7, 8))
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert float(df.iloc[-1]["close"]) == pytest.approx(100.0)

    snap = provider.fetch_intraday_snapshot("NVDA")
    assert snap.market is Market.US
    assert snap.symbol == "NVDA"
    assert snap.prev_close == Decimal("100.0")
    assert snap.open_price == Decimal("102.0")
    assert snap.price_1h == Decimal("104.04")
    assert snap.high_1h == Decimal("105.0")
    assert snap.low_1h == Decimal("101.0")
    assert snap.volume_1h == 800_000
    assert snap.gap_from_prev_close_pct == Decimal("0.02")
    assert snap.change_from_open_pct == Decimal("0.02")


def test_tw_market_provider_fetches_twse_quote_and_finmind_chips() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "mis.twse.com.tw" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "msgArray": [
                        {
                            "c": "2330",
                            "y": "1000.00",
                            "o": "1010.00",
                            "z": "1020.10",
                            "h": "1025.00",
                            "l": "1005.00",
                            "v": "15200",
                            "d": "20260708",
                            "t": "10:00:05",
                        }
                    ]
                },
            )
        if "api.finmindtrade.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "status": 200,
                    "data": [
                        {
                            "date": "2026-07-07",
                            "name": "Foreign_Investor",
                            "buy": 20000,
                            "sell": 5000,
                        },
                        {
                            "date": "2026-07-07",
                            "name": "Investment_Trust",
                            "buy": 3000,
                            "sell": 1000,
                        },
                        {
                            "date": "2026-07-07",
                            "name": "Dealer_self",
                            "buy": 1000,
                            "sell": 2000,
                        },
                    ],
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TWMarketProvider(
        yf_module=_FakeYFinance(),
        http_client=client,
        max_retries=1,
        backoff_seconds=0.0,
    )

    snap = provider.fetch_intraday_snapshot(
        "2330", exchange="TWSE", expected_date=date(2026, 7, 8)
    )
    assert snap.market is Market.TW
    assert snap.prev_close == Decimal("1000.00")
    assert snap.open_price == Decimal("1010.00")
    assert snap.price_1h == Decimal("1020.10")
    assert snap.volume_1h == 15_200_000
    assert snap.gap_from_prev_close_pct == Decimal("0.01")
    assert snap.change_from_open_pct == Decimal("0.01")
    assert snap.source == "twse_mis"

    chips = provider.fetch_institutional_chips("2330", date(2026, 7, 1), date(2026, 7, 8))
    assert list(chips.columns) == ["date", "foreign_net", "trust_net", "dealer_net"]
    assert int(chips.iloc[0]["foreign_net"]) == 15000
    assert int(chips.iloc[0]["trust_net"]) == 2000
    assert int(chips.iloc[0]["dealer_net"]) == -1000


def test_tw_market_provider_fetches_margin_balance_with_and_without_yesterday() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "TaiwanStockMarginPurchaseShortSale" in str(request.url.params.get("dataset", "")):
            return httpx.Response(
                200,
                json={
                    "status": 200,
                    "data": [
                        {
                            "date": "2026-07-07",
                            "MarginPurchaseTodayBalance": 12000,
                            "MarginPurchaseYesterdayBalance": 11500,
                            "ShortSaleTodayBalance": 800,
                            "ShortSaleYesterdayBalance": 850,
                        },
                        {
                            "date": "2026-07-08",
                            "MarginPurchaseTodayBalance": 12300,
                            "ShortSaleTodayBalance": 760,
                        },
                    ],
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TWMarketProvider(
        yf_module=_FakeYFinance(),
        http_client=client,
        max_retries=1,
        backoff_seconds=0.0,
    )

    margin = provider.fetch_margin_balance("2330", date(2026, 7, 1), date(2026, 7, 8))
    assert list(margin.columns) == MARGIN_COLUMNS
    assert len(margin) == 2
    assert int(margin.iloc[0]["margin_balance"]) == 12000
    assert int(margin.iloc[0]["margin_balance_change"]) == 500
    assert int(margin.iloc[0]["short_balance"]) == 800
    assert int(margin.iloc[0]["short_balance_change"]) == -50
    # Second row omits yesterday balance -> falls back to diff()
    assert int(margin.iloc[1]["margin_balance_change"]) == 300
    assert int(margin.iloc[1]["short_balance_change"]) == -40


def test_yfinance_intraday_snapshot_excludes_bars_after_1h_window() -> None:
    class _LateBarsTicker:
        def history(self, **kwargs: Any) -> pd.DataFrame:
            if kwargs.get("interval") == "5m":
                idx = pd.DatetimeIndex(
                    [
                        datetime(2026, 7, 8, 9, 30, tzinfo=ZoneInfo("America/New_York")),
                        datetime(2026, 7, 8, 10, 25, tzinfo=ZoneInfo("America/New_York")),
                        datetime(2026, 7, 8, 11, 0, tzinfo=ZoneInfo("America/New_York")),
                        datetime(2026, 7, 8, 14, 0, tzinfo=ZoneInfo("America/New_York")),
                    ]
                )
                return pd.DataFrame(
                    {
                        "Open": [100.0, 101.0, 110.0, 120.0],
                        "High": [102.0, 103.0, 115.0, 125.0],
                        "Low": [99.5, 100.5, 95.0, 90.0],
                        "Close": [101.0, 102.5, 114.0, 122.0],
                        "Volume": [400_000, 250_000, 900_000, 1_500_000],
                    },
                    index=idx,
                )
            return _FakeTicker().history(**kwargs)

    class _LateBarsYF:
        def Ticker(self, symbol: str) -> _LateBarsTicker:  # noqa: N802
            return _LateBarsTicker()

    provider = USMarketProvider(yf_module=_LateBarsYF(), max_retries=1, backoff_seconds=0.0)
    snap = provider.fetch_intraday_snapshot("NVDA")
    assert snap.open_price == Decimal("100.0")
    assert snap.price_1h == Decimal("102.5")
    assert snap.high_1h == Decimal("103.0")
    assert snap.low_1h == Decimal("99.5")
    assert snap.volume_1h == 650_000
    assert snap.as_of.hour == 10
    assert snap.as_of.minute == 25


def test_tw_market_provider_rejects_stale_mis_date_and_falls_back_to_yfinance() -> None:
    def stale_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "msgArray": [
                    {
                        "c": "2330",
                        "y": "1000.00",
                        "o": "1010.00",
                        "z": "1020.00",
                        "h": "1025.00",
                        "l": "1005.00",
                        "v": "15200",
                        "d": "20260707",  # Stale yesterday quote
                        "t": "13:30:00",
                    }
                ]
            },
        )

    class _TwFallbackTicker:
        def history(self, **kwargs: Any) -> pd.DataFrame:
            if kwargs.get("interval") == "5m":
                idx = pd.DatetimeIndex(
                    [
                        datetime(2026, 7, 8, 9, 0, tzinfo=ZoneInfo("Asia/Taipei")),
                        datetime(2026, 7, 8, 9, 55, tzinfo=ZoneInfo("Asia/Taipei")),
                    ]
                )
                return pd.DataFrame(
                    {
                        "Open": [1010.0, 1015.0],
                        "High": [1018.0, 1022.0],
                        "Low": [1008.0, 1012.0],
                        "Close": [1015.0, 1020.0],
                        "Volume": [1_000_000, 500_000],
                    },
                    index=idx,
                )
            return _FakeTicker().history(**kwargs)

    class _TwFallbackYF:
        def Ticker(self, symbol: str) -> _TwFallbackTicker:  # noqa: N802
            return _TwFallbackTicker()

    client = httpx.Client(transport=httpx.MockTransport(stale_handler))
    provider = TWMarketProvider(
        yf_module=_TwFallbackYF(),
        http_client=client,
        max_retries=1,
        backoff_seconds=0.0,
    )

    snap = provider.fetch_intraday_snapshot(
        "2330", exchange="TWSE", expected_date=date(2026, 7, 8)
    )
    assert snap.source == "yfinance"
    assert snap.volume_1h == 1_500_000
    assert snap.price_1h == Decimal("1020.0")


def test_tw_market_provider_preserves_nan_for_missing_margin_balance_and_first_row() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "TaiwanStockMarginPurchaseShortSale" in str(request.url.params.get("dataset", "")):
            return httpx.Response(
                200,
                json={
                    "status": 200,
                    "data": [
                        {
                            "date": "2026-07-07",
                            "MarginPurchaseTodayBalance": 12000,
                            "ShortSaleTodayBalance": None,
                        },
                        {
                            "date": "2026-07-08",
                            "MarginPurchaseTodayBalance": 12300,
                            "ShortSaleTodayBalance": 760,
                        },
                    ],
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = TWMarketProvider(
        yf_module=_FakeYFinance(),
        http_client=client,
        max_retries=1,
        backoff_seconds=0.0,
    )

    margin = provider.fetch_margin_balance("2330", date(2026, 7, 1), date(2026, 7, 8))
    assert pd.isna(margin.iloc[0]["margin_balance_change"])
    assert pd.isna(margin.iloc[0]["short_balance"])
    assert pd.isna(margin.iloc[0]["short_balance_change"])
    assert float(margin.iloc[1]["margin_balance_change"]) == pytest.approx(300.0)


def test_yfinance_intraday_snapshot_rejects_stale_expected_date() -> None:
    provider = USMarketProvider(yf_module=_FakeYFinance(), max_retries=1, backoff_seconds=0.0)
    with pytest.raises(ValueError, match="Stale intraday snapshot"):
        provider.fetch_intraday_snapshot("NVDA", expected_date=date(2026, 7, 9))


def test_cached_provider_hits_storage_on_second_fetch(tmp_path: Path) -> None:
    fake_yf = _FakeYFinance()
    base = USMarketProvider(yf_module=fake_yf, max_retries=1, backoff_seconds=0.0)
    cached = CachedMarketDataProvider(base, LocalStorage(tmp_path), Market.US)

    df1 = cached.fetch_daily_history("AAPL", date(2026, 7, 1), date(2026, 7, 8))
    df2 = cached.fetch_daily_history("AAPL", date(2026, 7, 1), date(2026, 7, 8))
    assert fake_yf.ticker.calls == 1
    assert len(df1) == len(df2) == 2


def _make_single_bar_frame(close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [date(2026, 7, 8)],
            "open": [close],
            "high": [close + 1.0],
            "low": [close - 1.0],
            "close": [close],
            "volume": [1000.0],
        }
    )


def test_fetch_us_auxiliary_bars_deduplicates_sorted_etfs_and_skips_empty() -> None:
    from stockpulse.market import DAILY_BAR_COLUMNS, fetch_us_auxiliary_bars

    calls: list[tuple[str, date, date]] = []

    class _StubProvider:
        def fetch_daily_history(
            self, symbol: str, start: date, end: date, exchange: str = ""
        ) -> pd.DataFrame:
            calls.append((symbol, start, end))
            if symbol == "^VIX":
                return _make_single_bar_frame(18.5)
            if symbol == "^TNX":
                return _make_single_bar_frame(4.2)
            if symbol == "XLK":
                return _make_single_bar_frame(210.0)
            if symbol == "XLC":
                return pd.DataFrame(columns=DAILY_BAR_COLUMNS)
            raise AssertionError(f"unexpected symbol: {symbol}")

        def fetch_intraday_snapshot(
            self, symbol: str, exchange: str = "", expected_date: date | None = None
        ) -> Any:
            raise NotImplementedError

    start_d = date(2026, 6, 1)
    end_d = date(2026, 7, 8)
    vix_bars, tnx_bars, sector_bars = fetch_us_auxiliary_bars(
        _StubProvider(),
        ["NVDA", "AAPL", "GOOGL", "UNMAPPED_TICKER"],
        start_d,
        end_d,
    )

    assert [sym for sym, _, _ in calls] == ["^VIX", "^TNX", "XLC", "XLK"]
    assert all(s == start_d and e == end_d for _, s, e in calls)
    assert vix_bars is not None and float(vix_bars.iloc[0]["close"]) == pytest.approx(18.5)
    assert tnx_bars is not None and float(tnx_bars.iloc[0]["close"]) == pytest.approx(4.2)
    assert set(sector_bars.keys()) == {"XLK"}
    assert float(sector_bars["XLK"].iloc[0]["close"]) == pytest.approx(210.0)


def test_fetch_us_auxiliary_bars_degrades_gracefully_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from stockpulse.market import DAILY_BAR_COLUMNS, fetch_us_auxiliary_bars

    class _FlakyProvider:
        def fetch_daily_history(
            self, symbol: str, start: date, end: date, exchange: str = ""
        ) -> pd.DataFrame:
            if symbol == "^VIX":
                raise RuntimeError("vix timeout")
            if symbol == "^TNX":
                return pd.DataFrame(columns=DAILY_BAR_COLUMNS)
            if symbol == "XLC":
                raise RuntimeError("xlc unavailable")
            if symbol == "XLK":
                return _make_single_bar_frame(215.0)
            raise AssertionError(f"unexpected symbol: {symbol}")

        def fetch_intraday_snapshot(
            self, symbol: str, exchange: str = "", expected_date: date | None = None
        ) -> Any:
            raise NotImplementedError

    warnings_seen: list[str] = []
    vix_bars, tnx_bars, sector_bars = fetch_us_auxiliary_bars(
        _FlakyProvider(),
        ["NVDA", "GOOGL"],
        date(2026, 6, 1),
        date(2026, 7, 8),
        warn_fn=warnings_seen.append,
    )

    assert vix_bars is None
    assert tnx_bars is None
    assert set(sector_bars.keys()) == {"XLK"}
    assert float(sector_bars["XLK"].iloc[0]["close"]) == pytest.approx(215.0)
    assert len(warnings_seen) == 2
    assert any("^VIX" in msg and "vix timeout" in msg for msg in warnings_seen)
    assert any("XLC" in msg and "xlc unavailable" in msg for msg in warnings_seen)

    with caplog.at_level(logging.WARNING, logger="stockpulse.market.providers"):
        fetch_us_auxiliary_bars(
            _FlakyProvider(),
            ["NVDA", "GOOGL"],
            date(2026, 6, 1),
            date(2026, 7, 8),
        )
    assert any("^VIX" in rec.message for rec in caplog.records)
    assert any("XLC" in rec.message for rec in caplog.records)

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timedelta
from decimal import Decimal

import httpx
import pytest

from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.fugle import FugleAPIError, FugleRestClient, TokenBucketRateLimiter
from stockpulse.market.models import CandleBar, TickerMeta, TradePrint
from stockpulse.market.ticks import daily_price_limits


class FakeClock:
    """Manually advanced monotonic clock for deterministic rate-limiter tests."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class TestFugleAPIError:
    def test_carries_status_and_message(self) -> None:
        err = FugleAPIError("rate limited", status_code=429)
        assert isinstance(err, RuntimeError)
        assert err.status_code == 429
        assert err.message == "rate limited"
        assert str(err) == "rate limited"

    def test_status_code_defaults_to_none(self) -> None:
        err = FugleAPIError("boom")
        assert err.status_code is None


class TestTokenBucketRateLimiter:
    @pytest.mark.parametrize("rpm", [0, -1, 61, 1000])
    def test_rejects_out_of_free_tier_rpm(self, rpm: int) -> None:
        with pytest.raises(ValueError):
            TokenBucketRateLimiter(rpm)

    def test_allows_full_free_tier_range(self) -> None:
        TokenBucketRateLimiter(1)
        TokenBucketRateLimiter(50)
        TokenBucketRateLimiter(60)

    def test_burst_then_blocks_for_refill(self) -> None:
        clock = FakeClock()
        limiter = TokenBucketRateLimiter(60, clock=clock, sleep_fn=clock.sleep)
        for _ in range(60):
            limiter.acquire()
        assert clock.slept == []

        limiter.acquire()
        assert clock.slept == [pytest.approx(1.0)]

    def test_partial_refill_waits_only_missing_fraction(self) -> None:
        clock = FakeClock()
        limiter = TokenBucketRateLimiter(60, clock=clock, sleep_fn=clock.sleep)
        for _ in range(60):
            limiter.acquire()
        clock.now += 0.5  # half a token refilled
        limiter.acquire()
        assert clock.slept == [pytest.approx(0.5)]

    async def test_aacquire_mirrors_sync_burst(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = FakeClock()
        limiter = TokenBucketRateLimiter(60, clock=clock)

        async def fake_sleep(seconds: float) -> None:
            clock.sleep(seconds)

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)

        for _ in range(60):
            await limiter.aacquire()
        assert clock.slept == []

        await limiter.aacquire()
        assert clock.slept == [pytest.approx(1.0)]

# ---------------------------------------------------------------------------
# FugleRestClient
# ---------------------------------------------------------------------------


def _rest_client(handler, **kwargs) -> FugleRestClient:
    return FugleRestClient(
        "test-key",
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
        **kwargs,
    )


def _json_response(payload, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=payload)


class TestFugleRestClient:
    def test_fetch_ticker_meta_maps_fields(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/marketdata/v1.0/stock/intraday/ticker/2330"
            assert request.headers["X-API-KEY"] == "test-key"
            return _json_response(
                {
                    "status": 200,
                    "data": {
                        "name": "台積電",
                        "referencePrice": 505,
                        "limitUpPrice": 556,
                        "limitDownPrice": 455,
                        "boardLot": 1000,
                        "canDayTrade": True,
                        "canBuyDayTrade": True,
                    },
                }
            )

        meta = _rest_client(handler).fetch_ticker_meta("2330")
        assert isinstance(meta, TickerMeta)
        assert meta.symbol == "2330"
        assert meta.name == "台積電"
        assert meta.reference_price == Decimal("505")
        assert meta.limit_up_price == Decimal("556")
        assert meta.limit_down_price == Decimal("455")
        assert meta.board_lot == 1000
        assert meta.can_day_trade is True
        assert meta.can_buy_day_trade is True

    def test_fetch_ticker_meta_falls_back_to_statutory_limits(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _json_response(
                {"data": {"name": "2330", "referencePrice": "505.0", "canDayTrade": True}}
            )

        meta = _rest_client(handler).fetch_ticker_meta("2330")
        expected_up, expected_down = daily_price_limits(Decimal("505.0"))
        assert meta.limit_up_price == expected_up
        assert meta.limit_down_price == expected_down
        assert meta.board_lot == 1000  # default when absent

    def test_retries_429_then_succeeds_with_degraded_log(self, caplog) -> None:
        calls = {"n": 0}
        slept: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return _json_response({"error": "rate limited"}, status_code=429)
            return _json_response({"data": {"referencePrice": 505, "name": "x"}})

        client = FugleRestClient(
            "test-key",
            transport=httpx.MockTransport(handler),
            sleep_fn=slept.append,
            backoff_seconds=0.5,
        )
        with caplog.at_level(logging.WARNING, logger="stockpulse.market.fugle"):
            meta = client.fetch_ticker_meta("2330")
        assert meta.reference_price == Decimal("505")
        assert calls["n"] == 2
        assert slept == [0.5]
        assert any(
            "status=DEGRADED" in rec.message and "429" in rec.message for rec in caplog.records
        )

    def test_retries_5xx_and_raises_after_exhaustion(self) -> None:
        calls = {"n": 0}
        slept: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _json_response({"error": "boom"}, status_code=503)

        client = FugleRestClient(
            "test-key",
            transport=httpx.MockTransport(handler),
            sleep_fn=slept.append,
            max_retries=2,
            backoff_seconds=1.0,
        )
        with pytest.raises(FugleAPIError) as exc_info:
            client.fetch_ticker_meta("2330")
        assert exc_info.value.status_code == 503
        assert calls["n"] == 3  # initial + 2 retries
        assert slept == [1.0, 2.0]  # exponential backoff

    def test_404_raises_immediately_without_retry(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _json_response({"error": "not found"}, status_code=404)

        client = _rest_client(handler)
        with pytest.raises(FugleAPIError) as exc_info:
            client.fetch_ticker_meta("9999")
        assert exc_info.value.status_code == 404
        assert calls["n"] == 1

    def test_fetch_historical_candles_chunks_ranges_under_one_year(self) -> None:
        seen_ranges: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["timeframe"] == "5"
            assert request.url.params["sort"] == "asc"
            seen_ranges.append((request.url.params["from"], request.url.params["to"]))
            return _json_response(
                {
                    "data": [
                        {
                            "date": "2024-01-02T09:00:00+08:00",
                            "open": 500,
                            "high": 510,
                            "low": 495,
                            "close": 505,
                            "volume": 1234,
                        }
                    ]
                }
            )

        client = _rest_client(handler)
        bars = client.fetch_historical_candles(
            "2330", date(2023, 6, 1), date(2024, 8, 15), timeframe=5
        )
        # 2023-06-01..2024-08-15 spans > 365 days -> must be split into < 365-day chunks
        assert len(seen_ranges) == 2
        for start_str, end_str in seen_ranges:
            span = date.fromisoformat(end_str) - date.fromisoformat(start_str)
            assert span < timedelta(days=365)
        assert len(bars) == 2
        bar = bars[0]
        assert isinstance(bar, CandleBar)
        assert bar.timeframe_minutes == 5
        assert bar.open == Decimal("500")
        assert bar.high == Decimal("510")
        assert bar.volume == 1234
        assert bar.timestamp == datetime(2024, 1, 2, 9, 0, tzinfo=TAIPEI_TZ)

    def test_fetch_historical_candles_caches_locally(self, tmp_path) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _json_response(
                {
                    "data": [
                        {
                            "timestamp": 1704157200000,  # ms epoch -> 2024-01-02 09:00 TAIPEI
                            "open": 500,
                            "high": 510,
                            "low": 495,
                            "close": 505,
                            "volume": 10,
                        }
                    ]
                }
            )

        client = FugleRestClient(
            "test-key",
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _s: None,
            cache_dir=tmp_path,
        )
        first = client.fetch_historical_candles("2330", date(2024, 1, 1), date(2024, 1, 31))
        second = client.fetch_historical_candles("2330", date(2024, 1, 1), date(2024, 1, 31))
        assert calls["n"] == 1
        assert first == second
        assert any(tmp_path.glob("*.json"))
        assert first[0].timestamp == datetime(2024, 1, 2, 9, 0, tzinfo=TAIPEI_TZ)

    def test_fetch_intraday_candles(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/marketdata/v1.0/stock/intraday/candles/2330"
            assert request.url.params["timeframe"] == "5"
            assert request.url.params["sort"] == "asc"
            return _json_response(
                {
                    "data": [
                        {
                            "timestamp": "2024-01-02T09:05:00+08:00",
                            "open": 500,
                            "high": 505,
                            "low": 499,
                            "close": 503,
                            "volume": 55,
                        }
                    ]
                }
            )

        bars = _rest_client(handler).fetch_intraday_candles("2330")
        assert len(bars) == 1
        assert bars[0].close == Decimal("503")

    def test_fetch_intraday_trades_paginates_and_filters(self) -> None:
        offsets: list[int] = []

        def trade_item(serial: int, **overrides) -> dict:
            item = {
                "symbol": "2330",
                "price": 505,
                "size": 3,
                "volume": 3,
                "timestamp": "2024-01-02T09:30:00+08:00",
                "serial": serial,
            }
            item.update(overrides)
            return item

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["sort"] == "asc"
            assert request.url.params["limit"] == "3"
            offset = int(request.url.params["offset"])
            offsets.append(offset)
            if offset >= 6:
                return _json_response({"data": []})
            if offset == 0:
                return _json_response(
                    {
                        "data": [
                            trade_item(1),
                            trade_item(2, isTrial=True),  # auction print -> filtered
                            trade_item(99999999),  # session marker -> filtered
                        ]
                    }
                )
            return _json_response(
                {
                    "data": [
                        trade_item(3, timestamp=1704159000000000),  # microseconds
                        trade_item(4, price=0),  # non-positive price -> filtered
                        trade_item(5, size=0),  # non-positive size -> filtered
                    ]
                }
            )

        client = _rest_client(handler)
        trades = client.fetch_intraday_trades("2330", limit=3)
        assert offsets == [0, 3, 6]
        assert [t.serial for t in trades] == [1, 3]
        assert all(isinstance(t, TradePrint) for t in trades)
        assert trades[0].price == Decimal("505")
        # microsecond epoch 1704159000000000 == 2024-01-02T01:30:00Z == 09:30 TAIPEI
        assert trades[1].timestamp == datetime(2024, 1, 2, 9, 30, tzinfo=TAIPEI_TZ)

    def test_fetch_intraday_trades_stops_at_limit(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _json_response(
                {
                    "data": [
                        {
                            "symbol": "2330",
                            "price": 500 + i,
                            "size": 1,
                            "timestamp": "2024-01-02T09:30:00+08:00",
                            "serial": i,
                        }
                        for i in range(2)
                    ]
                }
            )

        trades = _rest_client(handler).fetch_intraday_trades("2330", limit=2)
        assert len(trades) == 2
        assert calls["n"] == 1  # full page collected, no second request


# ---------------------------------------------------------------------------
# FugleStreamClient
# ---------------------------------------------------------------------------


class FakeWebSocket:
    """Minimal async-iterable WebSocket double for deterministic stream tests."""

    def __init__(self, messages: list, fail_after: int | None = None) -> None:
        self._messages = list(messages)
        self._fail_after = fail_after
        self._index = 0
        self.sent: list[dict] = []
        self.entered = False

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def __aenter__(self) -> FakeWebSocket:
        self.entered = True
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._fail_after is not None and self._index >= self._fail_after:
            raise ConnectionError("stream dropped")
        if self._index >= len(self._messages):
            raise StopAsyncIteration
        message = self._messages[self._index]
        self._index += 1
        return json.dumps(message)


def _trade_message(serial: int, price: int = 505, size: int = 2) -> dict:
    return {
        "event": "trades",
        "data": [
            {
                "symbol": "2330",
                "price": price,
                "size": size,
                "volume": size,
                "timestamp": "2024-01-02T09:30:00+08:00",
                "serial": serial,
            }
        ],
    }


class TestFugleStreamClient:
    def test_validate_symbols_normalizes_and_dedupes(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        client = FugleStreamClient("key")
        assert client.validate_symbols([" 2330 ", "2330", "2317"]) == ["2330", "2317"]

    def test_validate_symbols_rejects_empty(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        with pytest.raises(ValueError):
            FugleStreamClient("key").validate_symbols([])

    def test_validate_symbols_enforces_free_tier_cap(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        symbols = [str(1000 + i) for i in range(6)]
        with pytest.raises(ValueError):
            FugleStreamClient("key").validate_symbols(symbols)
        # exactly 5 is allowed
        assert len(FugleStreamClient("key").validate_symbols(symbols[:5])) == 5

    async def test_stream_trades_authenticates_subscribes_and_yields(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        ws = FakeWebSocket(
            [
                {"event": "authenticated"},
                _trade_message(1),
                {"event": "heartbeat"},
                {"event": "subscribed"},
                _trade_message(2, price=506),
            ]
        )
        client = FugleStreamClient("secret-key", connect_fn=lambda _url: ws)

        trades = [t async for t in client.stream_trades(["2330"])]

        assert [t.serial for t in trades] == [1, 2]
        assert trades[0].price == Decimal("505")
        assert ws.entered
        assert ws.sent[0] == {"event": "auth", "data": {"apikey": "secret-key"}}
        assert ws.sent[1] == {"event": "subscribe", "data": {"channel": "trades", "symbol": "2330"}}

    async def test_stream_trades_filters_trial_and_marker_prints(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        trial = _trade_message(9)
        trial["data"][0]["isTrial"] = True
        marker = _trade_message(99999999)
        ws = FakeWebSocket([trial, marker, _trade_message(3)])
        client = FugleStreamClient("key", connect_fn=lambda _url: ws)

        trades = [t async for t in client.stream_trades(["2330"])]
        assert [t.serial for t in trades] == [3]

    async def test_stream_trades_reconnects_on_drop(self, caplog) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        ws1 = FakeWebSocket([_trade_message(1)], fail_after=1)
        ws2 = FakeWebSocket([_trade_message(2), _trade_message(3)])
        sockets = [ws1, ws2]
        client = FugleStreamClient("key", connect_fn=lambda _url: sockets.pop(0))

        with caplog.at_level(logging.WARNING, logger="stockpulse.market.fugle"):
            trades = [t async for t in client.stream_trades(["2330"], max_reconnects=1)]

        assert [t.serial for t in trades] == [1, 2, 3]
        assert any("status=DEGRADED" in rec.message for rec in caplog.records)

    async def test_stream_trades_gives_up_after_max_reconnects(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        sockets = [FakeWebSocket([], fail_after=0) for _ in range(3)]
        client = FugleStreamClient("key", connect_fn=lambda _url: sockets.pop(0))

        with pytest.raises(ConnectionError):
            async for _ in client.stream_trades(["2330"], max_reconnects=2):
                pass

    async def test_stream_trades_validates_before_connecting(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        def boom(_url):  # pragma: no cover - must not be reached
            raise AssertionError("connect_fn must not be called for invalid symbols")

        client = FugleStreamClient("key", connect_fn=boom)
        with pytest.raises(ValueError):
            async for _ in client.stream_trades([]):
                pass

    def test_parse_trade_message_is_pure_helper(self) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        client = FugleStreamClient("key")
        trade = client.parse_trade_message(_trade_message(7))
        assert trade is not None and trade.serial == 7
        assert client.parse_trade_message({"event": "heartbeat"}) is None
        assert client.parse_trade_message({"event": "authenticated"}) is None
        assert client.parse_trade_message({"event": "subscribed"}) is None
        bad = _trade_message(8)
        bad["data"][0]["size"] = 0
        assert client.parse_trade_message(bad) is None

    def test_parse_trade_message_accepts_bytes_frame(self) -> None:
        import json

        from stockpulse.market.fugle import FugleStreamClient

        client = FugleStreamClient("key")
        raw_bytes = json.dumps(_trade_message(9)).encode("utf-8")
        trade = client.parse_trade_message(raw_bytes)
        assert trade is not None and trade.serial == 9

    @pytest.mark.parametrize("bad_price", ["NaN", "Infinity", "-Infinity", "not-a-number"])
    def test_parse_trade_message_rejects_non_finite_or_invalid_price(
        self, bad_price: str
    ) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        client = FugleStreamClient("key")
        msg = _trade_message(10)
        msg["data"][0]["price"] = bad_price
        assert client.parse_trade_message(msg) is None

    def test_parse_trade_message_drops_missing_timestamp_with_degraded_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from stockpulse.market.fugle import FugleStreamClient

        client = FugleStreamClient("key")
        msg = _trade_message(11)
        del msg["data"][0]["timestamp"]
        with caplog.at_level(logging.WARNING, logger="stockpulse.market.fugle"):
            assert client.parse_trade_message(msg) is None
        assert any(
            "status=DEGRADED" in rec.message and "missing_timestamp" in rec.message
            for rec in caplog.records
        )


# ---------------------------------------------------------------------------
# LocalBarAggregator
# ---------------------------------------------------------------------------


def _trade(ts: datetime, price: int, size: int = 1, serial: int = 1, **kwargs) -> TradePrint:
    return TradePrint(
        symbol="2330",
        timestamp=ts,
        price=Decimal(price),
        size=size,
        volume=size,
        serial=serial,
        **kwargs,
    )


class TestLocalBarAggregator:
    def test_emits_completed_bar_only_on_bucket_rollover(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(1,))
        base = datetime(2024, 1, 2, 9, 30, tzinfo=TAIPEI_TZ)

        assert agg.ingest(_trade(base + timedelta(seconds=1), 500)) == []
        assert agg.ingest(_trade(base + timedelta(seconds=30), 510, size=2)) == []
        assert agg.ingest(_trade(base + timedelta(seconds=59), 495)) == []

        emitted = agg.ingest(_trade(base + timedelta(seconds=61), 505))
        assert len(emitted) == 1
        bar = emitted[0]
        assert bar.timeframe_minutes == 1
        assert bar.timestamp == base
        assert (bar.open, bar.high, bar.low, bar.close) == (
            Decimal("500"),
            Decimal("510"),
            Decimal("495"),
            Decimal("495"),
        )
        assert bar.volume == 4

    def test_respects_five_minute_boundaries(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(1, 5))
        base = datetime(2024, 1, 2, 9, 30, tzinfo=TAIPEI_TZ)

        assert agg.ingest(_trade(base + timedelta(minutes=4, seconds=59), 500)) == []
        emitted = agg.ingest(_trade(base + timedelta(minutes=5), 505))
        starts = {bar.timeframe_minutes: bar.timestamp for bar in emitted}
        assert starts == {1: base + timedelta(minutes=4), 5: base}

    def test_ignores_trial_and_session_marker_prints(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(1,))
        base = datetime(2024, 1, 2, 9, 30, tzinfo=TAIPEI_TZ)

        assert agg.ingest(_trade(base, 500, is_trial=True)) == []
        assert agg.ingest(_trade(base, 500, serial=99999999)) == []
        assert agg.flush() == []

    def test_rejects_stale_out_of_order_prints(self, caplog) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(1,))
        base = datetime(2024, 1, 2, 9, 31, tzinfo=TAIPEI_TZ)  # 09:31 bucket active

        assert agg.ingest(_trade(base, 500)) == []
        with caplog.at_level(logging.WARNING, logger="stockpulse.market.fugle"):
            stale = agg.ingest(_trade(base - timedelta(minutes=1, seconds=30), 999))
        assert stale == []
        assert any("status=DEGRADED" in rec.message for rec in caplog.records)
        # stale print must not corrupt the active bucket
        bars = agg.flush()
        assert bars[0].open == Decimal("500")

    def test_flush_emits_and_clears_open_buckets(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(1, 5))
        base = datetime(2024, 1, 2, 9, 30, tzinfo=TAIPEI_TZ)
        agg.ingest(_trade(base + timedelta(seconds=10), 500, size=2))
        agg.ingest(_trade(base + timedelta(seconds=20), 504))

        bars = agg.flush()
        assert {bar.timeframe_minutes for bar in bars} == {1, 5}
        assert all(bar.volume == 3 for bar in bars)
        assert agg.flush() == []

    def test_flush_scopes_to_single_symbol(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(1,))
        base = datetime(2024, 1, 2, 9, 30, tzinfo=TAIPEI_TZ)
        agg.ingest(_trade(base, 500))
        other = _trade(base, 600).model_copy(update={"symbol": "2317"})
        agg.ingest(other)

        bars = agg.flush("2330")
        assert [bar.symbol for bar in bars] == ["2330"]
        remaining = agg.flush()
        assert [bar.symbol for bar in remaining] == ["2317"]

    def test_default_timeframes_are_one_and_five(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator()
        base = datetime(2024, 1, 2, 9, 34, tzinfo=TAIPEI_TZ)
        emitted = agg.ingest(_trade(base, 500, size=1))
        # 09:34 -> no 5m rollover yet, but 1m bucket only closes on 09:35 print
        assert emitted == []

    def test_15m_and_60m_align_to_tw_session_open_and_roll_across_days(self) -> None:
        from stockpulse.market.fugle import LocalBarAggregator

        agg = LocalBarAggregator(timeframes=(15, 60))
        day1 = date(2025, 1, 6)
        day2 = date(2025, 1, 7)

        emitted: list[CandleBar] = []
        # Feed representative prints across the entire 09:00-13:29 TW session.
        for h, m in [
            (9, 0),
            (9, 14),
            (9, 15),
            (9, 30),
            (9, 45),
            (10, 0),
            (11, 0),
            (12, 0),
            (13, 0),
            (13, 15),
            (13, 29),
        ]:
            ts = datetime(day1.year, day1.month, day1.day, h, m, tzinfo=TAIPEI_TZ)
            emitted.extend(agg.ingest(_trade(ts, 500 + m, size=2)))

        # Next trading day 09:00 print closes day 1's final 15m (13:15) and 60m (13:00) buckets.
        next_open = datetime(day2.year, day2.month, day2.day, 9, 0, tzinfo=TAIPEI_TZ)
        emitted.extend(agg.ingest(_trade(next_open, 510)))

        bars_60 = [b for b in emitted if b.timeframe_minutes == 60]
        bars_15 = [b for b in emitted if b.timeframe_minutes == 15]
        assert [b.timestamp for b in bars_60] == [
            datetime(2025, 1, 6, h, 0, tzinfo=TAIPEI_TZ) for h in (9, 10, 11, 12, 13)
        ]
        assert [b.timestamp for b in bars_15] == [
            datetime(2025, 1, 6, 9, 0, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 9, 15, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 9, 30, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 9, 45, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 10, 0, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 11, 0, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 12, 0, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 13, 0, tzinfo=TAIPEI_TZ),
            datetime(2025, 1, 6, 13, 15, tzinfo=TAIPEI_TZ),
        ]
        assert bars_60[0].volume == 10  # five prints in 09:00..09:45, size=2 each
        assert bars_15[-1].volume == 4  # 13:15 and 13:29 prints, size=2 each

    @pytest.mark.parametrize("timeframe", [15, 60])
    def test_rest_client_fetches_15m_and_60m_candles(self, timeframe: int) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["timeframe"] == str(timeframe)
            return _json_response(
                {
                    "data": [
                        {
                            "date": "2025-01-06T09:00:00+08:00",
                            "open": 100,
                            "high": 102,
                            "low": 99,
                            "close": 101,
                            "volume": 500,
                        }
                    ]
                }
            )

        client = _rest_client(handler)
        hist = client.fetch_historical_candles(
            "2330", date(2025, 1, 6), date(2025, 1, 6), timeframe=timeframe
        )
        intra = client.fetch_intraday_candles("2330", timeframe=timeframe)
        assert len(hist) == 1 and hist[0].timeframe_minutes == timeframe
        assert len(intra) == 1 and intra[0].timeframe_minutes == timeframe


class TestTWSessionCalendarPreviousN:
    def test_returns_strictly_prior_trading_days_ascending(self) -> None:
        from stockpulse.market.calendar import TWSessionCalendar

        cal = TWSessionCalendar()
        # 2025-01-06 is Monday; prior 5 XTAI trading days skip weekend (2025-01-04/05)
        # and New Year's Day (2025-01-01).
        result = cal.previous_n_trading_days(date(2025, 1, 6), 5)
        assert result == [
            date(2024, 12, 27),
            date(2024, 12, 30),
            date(2024, 12, 31),
            date(2025, 1, 2),
            date(2025, 1, 3),
        ]
        assert all(d < date(2025, 1, 6) for d in result)

    def test_works_when_ref_date_is_weekend(self) -> None:
        from stockpulse.market.calendar import TWSessionCalendar

        cal = TWSessionCalendar()
        # 2025-01-05 is Sunday -> strictly prior 3 trading days end on Friday 2025-01-03
        result = cal.previous_n_trading_days(date(2025, 1, 5), 3)
        assert result == [
            date(2024, 12, 31),
            date(2025, 1, 2),
            date(2025, 1, 3),
        ]

    @pytest.mark.parametrize("bad_n", [0, -1, -5])
    def test_rejects_non_positive_n(self, bad_n: int) -> None:
        from stockpulse.market.calendar import TWSessionCalendar

        cal = TWSessionCalendar()
        with pytest.raises(ValueError):
            cal.previous_n_trading_days(date(2025, 1, 6), bad_n)

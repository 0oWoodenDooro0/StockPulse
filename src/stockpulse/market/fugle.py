"""Fugle MarketData Free API REST + WebSocket clients and local bar aggregation.

Implements ADR-0003: token-bucket-throttled REST (<= 60 req/min hard Free Tier cap,
default 50), single-connection ``trades``-only WebSocket stream (<= 5 symbols),
and deterministic local 1m/5m OHLCV aggregation from non-trial prints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx

from stockpulse.config import dedupe_tw_symbols, normalize_tw_symbol
from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import (
    SESSION_MARKER_SERIAL,
    CandleBar,
    TickerMeta,
    TradePrint,
)
from stockpulse.market.ticks import daily_price_limits

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.fugle.tw/marketdata/v1.0/stock"
# Fugle rejects historical-candle ranges of >= 1 year; chunk well below the cap.
_MAX_HISTORICAL_CHUNK_DAYS = 300
_MAX_TRADE_PAGE_SIZE = 500


class FugleAPIError(RuntimeError):
    """Fugle API failure carrying the originating HTTP status (``None`` for stream errors)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class TokenBucketRateLimiter:
    """Token-bucket limiter enforcing the Fugle Free Tier REST request rate."""

    def __init__(
        self,
        rpm: int = 50,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm < 1 or rpm > 60:
            raise ValueError(f"rpm must be within the Free Tier range 1..60, got {rpm}")
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep_fn
        self._tokens = float(rpm)
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(float(self.rpm), self._tokens + elapsed * self.rpm / 60.0)
        self._last_refill = now

    def _wait_seconds(self) -> float:
        return (1.0 - self._tokens) * 60.0 / self.rpm

    def acquire(self) -> None:
        """Block until one request token is available."""
        while True:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return
            self._sleep(self._wait_seconds())

    async def aacquire(self) -> None:
        """Await until one request token is available."""
        while True:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return
            await asyncio.sleep(self._wait_seconds())


def _parse_timestamp(value: str | int | float) -> datetime:
    """Parse a Fugle timestamp (ISO string, epoch seconds/ms/us) into ``TAIPEI_TZ``."""
    if isinstance(value, (int, float)):
        seconds = float(value)
        if seconds >= 1e14:  # microseconds
            seconds /= 1_000_000.0
        elif seconds >= 1e11:  # milliseconds
            seconds /= 1_000.0
        return datetime.fromtimestamp(seconds, tz=UTC).astimezone(TAIPEI_TZ)
    text = str(value).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=TAIPEI_TZ)
    return parsed.astimezone(TAIPEI_TZ)


def _extract_data(payload: Any) -> Any:
    """Unwrap Fugle's ``{"status": ..., "data": ...}`` envelope when present."""
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return payload


def _decimal_or_none(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _is_valid_trade_item(item: dict[str, Any]) -> bool:
    """Reject auction prints, session markers, and non-positive/non-finite price/size."""
    if bool(item.get("isTrial", False)):
        return False
    if item.get("serial") == SESSION_MARKER_SERIAL:
        return False
    price = _decimal_or_none(item.get("price"))
    if price is None or not price.is_finite() or price <= Decimal("0"):
        return False
    size = item.get("size", item.get("volume"))
    if size is None:
        return False
    return int(size) > 0


def _parse_trade_item(
    item: dict[str, Any], *, default_symbol: str | None = None
) -> TradePrint | None:
    if not _is_valid_trade_item(item):
        return None
    raw_size = item.get("size")
    size = int(raw_size if raw_size is not None else item["volume"])
    ts_raw = next(
        (item[k] for k in ("time", "timestamp", "ts") if item.get(k) is not None),
        None,
    )
    sym = item.get("symbol") or default_symbol
    if ts_raw is None:
        logger.warning(
            "status=DEGRADED parse_trade symbol=%s cause=missing_timestamp",
            sym or "unknown",
        )
        return None
    if not sym:
        return None
    timestamp = _parse_timestamp(ts_raw)
    return TradePrint(
        symbol=str(sym),
        timestamp=timestamp,
        price=Decimal(str(item["price"])),
        size=size,
        volume=int(item.get("volume", size)),
        bid=_decimal_or_none(item.get("bid")),
        ask=_decimal_or_none(item.get("ask")),
        serial=item.get("serial"),
        is_trial=False,
    )


def _parse_candle_item(item: dict[str, Any], symbol: str, timeframe: int) -> CandleBar:
    ts_raw = next(
        (item[k] for k in ("date", "timestamp", "time", "ts") if item.get(k) is not None),
        None,
    )
    if ts_raw is None:
        raise ValueError(f"Candle item missing date/timestamp field: {item!r}")
    return CandleBar(
        symbol=str(item.get("symbol", symbol)) or symbol,
        timestamp=_parse_timestamp(ts_raw),
        timeframe_minutes=timeframe,
        open=Decimal(str(item["open"])),
        high=Decimal(str(item["high"])),
        low=Decimal(str(item["low"])),
        close=Decimal(str(item["close"])),
        volume=int(item.get("volume", 0)),
    )


class FugleRestClient:
    """Token-bucket-throttled Fugle MarketData REST client with optional local caching."""

    def __init__(
        self,
        api_key: str,
        *,
        rpm: int = 50,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._limiter = TokenBucketRateLimiter(rpm, clock=time.monotonic, sleep_fn=sleep_fn)
        self._sleep = sleep_fn
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._cache_dir = cache_dir
        self._client = httpx.Client(
            base_url=_BASE_URL,
            headers={"X-API-KEY": api_key},
            transport=transport,
            timeout=30.0,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> FugleRestClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, str | int]) -> Any:
        """GET with rate limiting and exponential backoff on 429/5xx (DEGRADED logs)."""
        attempt = 0
        while True:
            self._limiter.acquire()
            response = self._client.get(path, params=params)
            if response.status_code >= 500 or response.status_code == 429:
                if attempt >= self._max_retries:
                    logger.warning(
                        "status=DEGRADED path=%s cause=http_%s retries_exhausted",
                        path,
                        response.status_code,
                    )
                    raise FugleAPIError(
                        f"Fugle API {path} failed with HTTP {response.status_code}",
                        status_code=response.status_code,
                    )
                delay = self._backoff * (2**attempt)
                logger.warning(
                    "status=DEGRADED path=%s cause=http_%s retry_in=%.3fs attempt=%d",
                    path,
                    response.status_code,
                    delay,
                    attempt + 1,
                )
                self._sleep(delay)
                attempt += 1
                continue
            if response.status_code >= 400:
                raise FugleAPIError(
                    f"Fugle API {path} failed with HTTP {response.status_code}",
                    status_code=response.status_code,
                )
            return _extract_data(response.json())

    def fetch_ticker_meta(self, symbol: str) -> TickerMeta:
        """Fetch static session metadata; fall back to statutory ±10% limits when absent."""
        data = _extract_data(self._get(f"/intraday/ticker/{symbol}", {}))
        if not isinstance(data, dict):
            raise FugleAPIError(f"Unexpected ticker payload for {symbol}")
        reference = Decimal(str(data["referencePrice"]))
        limit_up = _decimal_or_none(data.get("limitUpPrice"))
        limit_down = _decimal_or_none(data.get("limitDownPrice"))
        if limit_up is None or limit_down is None:
            limit_up, limit_down = daily_price_limits(reference)
        return TickerMeta(
            symbol=symbol,
            name=str(data.get("name", "")),
            reference_price=reference,
            limit_up_price=limit_up,
            limit_down_price=limit_down,
            board_lot=int(data.get("boardLot", 1000)),
            can_day_trade=bool(data.get("canDayTrade", False)),
            can_buy_day_trade=bool(data.get("canBuyDayTrade", False)),
        )

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]:
        """Fetch historical candles, auto-chunking ranges to stay under Fugle's 1-year cap."""
        if end < start:
            raise ValueError(f"end date {end} must not precede start date {start}")
        bars: list[CandleBar] = []
        cursor = start
        while cursor <= end:
            chunk_end = min(end, cursor + timedelta(days=_MAX_HISTORICAL_CHUNK_DAYS - 1))
            bars.extend(self._fetch_candle_chunk(symbol, cursor, chunk_end, timeframe))
            cursor = chunk_end + timedelta(days=1)
        return bars

    def _fetch_candle_chunk(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int,
    ) -> list[CandleBar]:
        cache_path = self._cache_file(symbol, timeframe, start, end)
        if cache_path is not None and cache_path.exists():
            items = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            items = self._get(
                f"/historical/candles/{symbol}",
                {
                    "timeframe": str(timeframe),
                    "sort": "asc",
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                },
            )
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(items), encoding="utf-8")
        if not isinstance(items, list):
            return []
        bars = []
        for item in items:
            bars.append(_parse_candle_item(item, symbol, timeframe))
        return bars

    def _cache_file(
        self,
        symbol: str,
        timeframe: int,
        start: date,
        end: date,
    ) -> Path | None:
        if self._cache_dir is None:
            return None
        return (
            self._cache_dir
            / f"{symbol}_{timeframe}_{start.isoformat()}_{end.isoformat()}.json"
        )

    def fetch_intraday_candles(self, symbol: str, timeframe: int = 5) -> list[CandleBar]:
        """Fetch the current session's intraday candles (oldest first)."""
        items = self._get(
            f"/intraday/candles/{symbol}",
            {"timeframe": str(timeframe), "sort": "asc"},
        )
        if not isinstance(items, list):
            return []
        return [
            _parse_candle_item(item, symbol, timeframe) for item in items
        ]

    def fetch_intraday_trades(self, symbol: str, *, limit: int = 500) -> list[TradePrint]:
        """Fetch intra-session trade prints (paginated), filtering auction/markers/junk."""
        page_size = min(limit, _MAX_TRADE_PAGE_SIZE)
        trades: list[TradePrint] = []
        offset = 0
        while len(trades) < limit:
            items = self._get(
                f"/intraday/trades/{symbol}",
                {"sort": "asc", "limit": page_size, "offset": offset},
            )
            if not isinstance(items, list) or not items:
                break
            for item in items:
                if not isinstance(item, dict) or not _is_valid_trade_item(item):
                    continue
                trade = _parse_trade_item(item, default_symbol=symbol)
                if trade is not None:
                    trades.append(trade)
            if len(items) < page_size:
                break
            offset += len(items)
        return trades[:limit]


class FugleStreamClient:
    """Single-connection Fugle WebSocket client streaming the ``trades`` channel only.

    Free Tier posture (ADR-0003): one connection, ``trades`` channel per symbol,
    hard cap of 5 symbols; 1m/5m bars are aggregated locally (see
    :class:`LocalBarAggregator`).
    """

    _DEFAULT_WS_URL = "wss://api.fugle.tw/marketdata/v1.0/stock/streaming"
    _IGNORED_EVENTS = frozenset({"heartbeat", "authenticated", "subscribed"})

    def __init__(
        self,
        api_key: str,
        *,
        max_symbols: int = 5,
        ws_url: str | None = None,
        connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        if not 1 <= max_symbols <= 5:
            raise ValueError(f"max_symbols must respect the Free Tier cap 1..5, got {max_symbols}")
        self._api_key = api_key
        self._max_symbols = max_symbols
        self._ws_url = ws_url or self._DEFAULT_WS_URL
        self._connect_fn = connect_fn

    def validate_symbols(self, symbols: Sequence[str]) -> list[str]:
        """Normalize + dedupe symbols; reject empty or > Free Tier cap lists."""
        normalized = dedupe_tw_symbols(symbols)
        if not normalized:
            raise ValueError("stream_trades requires at least one symbol")
        if len(normalized) > self._max_symbols:
            raise ValueError(
                f"Fugle Free Tier allows at most {self._max_symbols} streamed symbols, "
                f"got {len(normalized)}"
            )
        return normalized

    def parse_trade_message(self, message: dict[str, Any] | str | bytes) -> TradePrint | None:
        """Parse one WebSocket frame into a valid :class:`TradePrint` (or ``None``)."""
        trades = self._iter_trades(message)
        return trades[0] if trades else None

    def _iter_trades(self, message: dict[str, Any] | str | bytes) -> list[TradePrint]:
        """Parse one frame into every valid trade it carries (skips control events)."""
        if isinstance(message, (str, bytes)):
            message = json.loads(message)
        if not isinstance(message, dict):
            return []
        if message.get("event") in self._IGNORED_EVENTS:
            return []
        data = message.get("data", message)
        items = data if isinstance(data, list) else [data]
        trades: list[TradePrint] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            trade = _parse_trade_item(item)
            if trade is not None:
                trades.append(trade)
        return trades

    async def stream_trades(
        self,
        symbols: Sequence[str],
        *,
        max_reconnects: int = 3,
    ) -> AsyncIterator[TradePrint]:
        """Stream non-trial trade prints, auto-reconnecting up to ``max_reconnects`` times."""
        validated = self.validate_symbols(symbols)
        connect_fn = self._connect_fn
        if connect_fn is None:
            import websockets

            connect_fn = websockets.connect
        attempt = 0
        while True:
            try:
                async with connect_fn(self._ws_url) as ws:
                    await ws.send(
                        json.dumps({"event": "auth", "data": {"apikey": self._api_key}})
                    )
                    for symbol in validated:
                        await ws.send(
                            json.dumps(
                                {
                                    "event": "subscribe",
                                    "data": {"channel": "trades", "symbol": symbol},
                                }
                            )
                        )
                    async for raw in ws:
                        for trade in self._iter_trades(raw):
                            yield trade
                return  # clean end-of-stream
            except Exception as exc:
                if attempt >= max_reconnects:
                    logger.warning(
                        "status=DEGRADED stream=given_up cause=%s reconnects=%d",
                        exc,
                        attempt,
                    )
                    raise
                attempt += 1
                logger.warning(
                    "status=DEGRADED stream=disconnect cause=%s reconnect_attempt=%d",
                    exc,
                    attempt,
                )


class _BucketState:
    """Mutable OHLCV accumulator for one ``(symbol, timeframe)`` bucket."""

    __slots__ = ("start", "open", "high", "low", "close", "volume")

    def __init__(self, start: datetime, price: Decimal, size: int) -> None:
        self.start = start
        self.open = price
        self.high = price
        self.low = price
        self.close = price
        self.volume = size

    def absorb(self, price: Decimal, size: int) -> None:
        self.high = max(self.high, price)
        self.low = min(self.low, price)
        self.close = price
        self.volume += size

    def to_bar(self, symbol: str, timeframe: int) -> CandleBar:
        return CandleBar(
            symbol=symbol,
            timestamp=self.start,
            timeframe_minutes=timeframe,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
        )


def _bucket_start(ts: datetime, timeframe: int) -> datetime:
    """Floor a timestamp to its ``timeframe``-minute bucket start in ``TAIPEI_TZ``."""
    local = ts.astimezone(TAIPEI_TZ)
    minute_of_day = local.hour * 60 + local.minute
    floored_minute = minute_of_day - (minute_of_day % timeframe)
    return local.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
        minutes=floored_minute
    )


class LocalBarAggregator:
    """Aggregates live trade prints into completed 1m/5m OHLCV bars (ADR-0003).

    Bars close strictly when a newer print arrives (no wall-clock dependency, so
    zero look-ahead is preserved in replay/backtest). Trial prints and the
    session marker serial are ignored; stale out-of-order prints are rejected
    with a ``status=DEGRADED`` warning rather than corrupting open buckets.
    """

    def __init__(self, timeframes: tuple[int, ...] = (1, 5)) -> None:
        if not timeframes or any(tf < 1 for tf in timeframes):
            raise ValueError(f"timeframes must be positive minute counts, got {timeframes}")
        self._timeframes = tuple(timeframes)
        self._buckets: dict[tuple[str, int], _BucketState] = {}

    def ingest(self, trade: TradePrint) -> list[CandleBar]:
        """Absorb one print; return any bars completed by its bucket rollover."""
        if trade.is_trial or trade.serial == SESSION_MARKER_SERIAL:
            return []
        emitted: list[CandleBar] = []
        local = trade.timestamp.astimezone(TAIPEI_TZ)
        for timeframe in self._timeframes:
            key = (trade.symbol, timeframe)
            start = _bucket_start(local, timeframe)
            bucket = self._buckets.get(key)
            if bucket is None:
                self._buckets[key] = _BucketState(start, trade.price, trade.size)
                continue
            if local < bucket.start:
                logger.warning(
                    "status=DEGRADED aggregator=stale_print symbol=%s timeframe=%d "
                    "print_ts=%s bucket_start=%s",
                    trade.symbol,
                    timeframe,
                    local.isoformat(),
                    bucket.start.isoformat(),
                )
                continue
            if start == bucket.start:
                bucket.absorb(trade.price, trade.size)
                continue
            emitted.append(bucket.to_bar(trade.symbol, timeframe))
            self._buckets[key] = _BucketState(start, trade.price, trade.size)
        return emitted

    def flush(self, symbol: str | None = None) -> list[CandleBar]:
        """Emit and clear open buckets (all symbols, or one when ``symbol`` given)."""
        target = normalize_tw_symbol(symbol) if symbol is not None else None
        emitted: list[CandleBar] = []
        for key in list(self._buckets):
            if target is not None and key[0] != target:
                continue
            sym, timeframe = key
            emitted.append(self._buckets.pop(key).to_bar(sym, timeframe))
        return emitted

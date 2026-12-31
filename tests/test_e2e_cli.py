from __future__ import annotations

import asyncio
import logging
import threading
from datetime import date, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from stockpulse.engine.state_machine import EngineState, SignalEvent, SignalEventType
from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import OrderflowMode, TradeSide
from stockpulse.notify import DiscordNotifier, redact_webhook_url
from stockpulse.risk.engine import DailySessionRiskState, SizingDecision
from stockpulse.runner import SymbolScanRow


def _sample_event(
    event_type: SignalEventType, side: TradeSide | None = TradeSide.LONG
) -> SignalEvent:
    return SignalEvent(
        timestamp=datetime(2026, 1, 5, 9, 30, tzinfo=TAIPEI_TZ),
        symbol="2330",
        event_type=event_type,
        side=side,
        price=Decimal("1005"),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        stop_price=Decimal("998"),
        target_poc=Decimal("1020"),
        retest_extreme=Decimal("1010"),
        lvn_price=Decimal("1000"),
        is_trend_extension=False,
        cvd=450,
        reason=f"test_{event_type.value.lower()}",
    )


def _sample_risk_state(*, halted: bool = False) -> DailySessionRiskState:
    return DailySessionRiskState(
        trade_date=date(2026, 1, 5),
        starting_equity=Decimal("1000000"),
        realized_pnl=Decimal("-20500") if halted else Decimal("3200"),
        trades_closed=3 if halted else 1,
        halted=halted,
        halt_reason="DAILY_LOSS_HALT" if halted else None,
    )


def test_redact_webhook_url_masks_secret_token() -> None:
    raw = "https://discord.com/api/webhooks/123456789012345/SuperSecretTokenXYZ?wait=true"
    redacted = redact_webhook_url(raw)
    assert "SuperSecretTokenXYZ" not in redacted
    assert "123456789012345" in redacted
    assert "***" in redacted
    assert redact_webhook_url("") == ""
    assert redact_webhook_url("https://example.com/hook?token=abc") == "https://example.com/hook"


@pytest.mark.parametrize("event_type", list(SignalEventType))
def test_discord_notifier_formats_all_signal_event_types(event_type: SignalEventType) -> None:
    notifier = DiscordNotifier()
    sizing = SizingDecision(
        approved=True,
        shares=1000,
        lots=1,
        risk_budget=Decimal("2500"),
        estimated_max_loss=Decimal("2100"),
        cost_adjusted_be=Decimal("1005"),
        profit_rolling_active=False,
    )
    payload = notifier.format_signal_embed(
        _sample_event(event_type),
        sizing=sizing if event_type == SignalEventType.ENTRY_TRIGGER else None,
        risk_state=_sample_risk_state(),
    )
    assert "embeds" in payload and len(payload["embeds"]) == 1
    embed = payload["embeds"][0]
    assert "2330" in embed["title"]
    assert embed["description"]
    assert embed["fields"]
    field_text = " ".join(f["name"] + " " + f["value"] for f in embed["fields"])
    assert "TICK_AGGRESSOR" in field_text
    if event_type == SignalEventType.ENTRY_TRIGGER:
        assert "1000" in field_text
        assert "1005" in field_text


def test_discord_notifier_halt_and_scan_embeds() -> None:
    notifier = DiscordNotifier()
    halt_payload = notifier.format_halt_embed(_sample_risk_state(halted=True))
    halt_embed = halt_payload["embeds"][0]
    assert "DAILY_LOSS_HALT" in halt_embed["title"] or "停" in halt_embed["title"]
    assert "-20500" in str(halt_embed["fields"])

    row = SymbolScanRow(
        symbol="2330",
        name="台積電",
        can_day_trade=True,
        prior_val=Decimal("990"),
        prior_poc=Decimal("1000"),
        prior_vah=Decimal("1010"),
        last_price=Decimal("1015"),
        state=EngineState.IMBALANCE_LONG.value,
        active_lvns=[Decimal("1005")],
        cvd=300,
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        degraded_reason=None,
    )
    scan_payload = notifier.format_scan_embed([row])
    assert "2330" in str(scan_payload["embeds"][0])


def test_discord_notifier_dry_run_and_empty_url_skip_http() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(204)

    transport = httpx.MockTransport(handler)
    notifier = DiscordNotifier(
        "https://discord.com/api/webhooks/111/SECRET",
        transport=transport,
    )
    payload = notifier.format_signal_embed(_sample_event(SignalEventType.LVN_ALERT))
    assert notifier.send_payload(payload, dry_run=True) is False
    assert called is False

    empty_notifier = DiscordNotifier("", transport=transport)
    assert empty_notifier.send_payload(payload, dry_run=False) is False
    assert called is False

    assert notifier.send_payload(payload, dry_run=False) is True
    assert called is True


async def test_send_payload_async_offloads_blocking_transport_off_event_loop() -> None:
    """A slow synchronous webhook POST must not block the event loop."""
    handler_started = threading.Event()
    release_handler = threading.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        handler_started.set()
        release_handler.wait(timeout=5.0)
        return httpx.Response(204)

    notifier = DiscordNotifier(
        "https://discord.com/api/webhooks/111/SECRET",
        transport=httpx.MockTransport(slow_handler),
    )
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while not release_handler.is_set():
            await asyncio.sleep(0.01)
            ticks += 1

    send_task = asyncio.create_task(notifier.send_payload_async({"embeds": []}))
    ticker_task = asyncio.create_task(ticker())
    assert await asyncio.to_thread(handler_started.wait, 5.0) is True
    await asyncio.sleep(0.05)
    try:
        assert ticks > 0, "event loop was blocked by the webhook POST"
    finally:
        release_handler.set()
        assert await send_task is True
        await ticker_task


async def test_send_payload_async_respects_dry_run_and_empty_webhook() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(204)

    transport = httpx.MockTransport(handler)
    notifier = DiscordNotifier(
        "https://discord.com/api/webhooks/111/SECRET",
        transport=transport,
    )
    payload = {"embeds": []}
    assert await notifier.send_payload_async(payload, dry_run=True) is False
    assert called is False

    empty_notifier = DiscordNotifier("", transport=transport)
    assert await empty_notifier.send_payload_async(payload, dry_run=False) is False
    assert called is False

    assert await notifier.send_payload_async(payload, dry_run=False) is True
    assert called is True


async def test_send_payload_async_delegates_to_subclass_send_payload_override() -> None:
    recorded: list[tuple[dict, bool]] = []

    class _SpyNotifier(DiscordNotifier):
        def send_payload(self, payload: dict, *, dry_run: bool = False) -> bool:
            recorded.append((payload, dry_run))
            return True

    spy = _SpyNotifier("https://discord.com/api/webhooks/111/SECRET")
    assert await spy.send_payload_async({"embeds": []}, dry_run=False) is True
    assert await spy.send_payload_async({"embeds": [1]}, dry_run=True) is True
    assert recorded == [({"embeds": []}, False), ({"embeds": [1]}, True)]


def test_discord_notifier_degraded_network_error_does_not_raise_or_leak_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "TopSecretWebhookToken999"
    url = f"https://discord.com/api/webhooks/987654/{secret}"

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed connecting to {url}", request=request)

    notifier = DiscordNotifier(url, transport=httpx.MockTransport(failing_handler))
    payload = notifier.format_signal_embed(_sample_event(SignalEventType.STOP_LOSS))

    with caplog.at_level(logging.WARNING):
        ok = notifier.send_payload(payload)

    assert ok is False
    assert any("status=DEGRADED" in rec.message for rec in caplog.records)
    assert all(secret not in rec.message for rec in caplog.records)


def _bar(
    symbol: str,
    ts: datetime,
    tf: int,
    open_: str,
    high: str,
    low: str,
    close: str,
    volume: int,
):
    from stockpulse.market.models import CandleBar

    return CandleBar(
        symbol=symbol,
        timestamp=ts,
        timeframe_minutes=tf,
        open=Decimal(open_),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(close),
        volume=volume,
    )


def _build_prior_5m_profile_bars(symbol: str, day: date, center: str = "100") -> list:
    c = Decimal(center)
    bars = []
    start = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ)
    for i in range(6):
        ts = start + timedelta(minutes=5 * i)
        bars.append(
            _bar(symbol, ts, 5, str(c), str(c + Decimal("1")), str(c - Decimal("1")), str(c), 100)
        )
    return bars


def _build_impulse_and_trigger_1m_bars(symbol: str, day: date, *, exit_mode: str) -> list:
    """Create deterministic 1m bars producing OUT_OF_BALANCE -> LVN_ALERT -> ENTRY_TRIGGER.

    Uses a 100..110 impulse with a clear Q1 LVN trough around 103, 20 baseline bars
    for ``BarOrderflowProxy`` (``min_samples=20``), a counter-trend red bar at LVN,
    and a pro-trend outlier full-body confirmation bar.
    """
    bars = []
    t0 = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ)

    # First 5m bar (09:00..09:05) will complete at 09:05 with CVD > 0 and close > VAH (101).
    # Build 20 low-volume baseline 1m bars:
    # 09:00..09:04 establish bullish impulse 101 -> 108 with thin volume at 103 (LVN).
    bars.append(_bar(symbol, t0 + timedelta(minutes=0), 1, "101", "102.5", "101", "102", 50))
    bars.append(_bar(symbol, t0 + timedelta(minutes=1), 1, "102", "102.5", "101.5", "102", 50))
    # Thin trough spanning 102.5..104 (LVN around 103..103.5)
    bars.append(_bar(symbol, t0 + timedelta(minutes=2), 1, "102", "105", "102", "104.5", 5))
    bars.append(_bar(symbol, t0 + timedelta(minutes=3), 1, "104.5", "107", "104.5", "106.5", 60))
    bars.append(_bar(symbol, t0 + timedelta(minutes=4), 1, "106.5", "108", "106", "107.5", 60))

    # 15 more quiet baseline bars oscillating at 107..107.5 (keeps impulse high at 108,
    # strictly above active LVN 105.5 + 2 ticks = 106.5, building >= 20 samples).
    for i in range(5, 20):
        ts = t0 + timedelta(minutes=i)
        if i % 2 == 0:
            bars.append(_bar(symbol, ts, 1, "107", "107.5", "107", "107.5", 20))
        else:
            bars.append(_bar(symbol, ts, 1, "107.5", "107.5", "107", "107", 20))

    # 09:20: pull back into LVN 105.5 (close == 105.5 >= LVN) with negative delta.
    bars.append(_bar(symbol, t0 + timedelta(minutes=20), 1, "107", "107", "105.5", "105.5", 25))
    # 09:21: full-body bullish confirmation bar with huge outlier volume closing above LVN 105.5.
    bars.append(_bar(symbol, t0 + timedelta(minutes=21), 1, "105.5", "107", "105.5", "107", 5000))

    if exit_mode == "be_then_poc":
        # 09:22: breaks retest_extreme (108) -> triggers MOVE_TO_BE
        bars.append(_bar(symbol, t0 + timedelta(minutes=22), 1, "107", "109", "107", "108.5", 30))
        # 09:23: rallies to untouched Day 0 POC (112) -> triggers TAKE_PROFIT_POC
        bars.append(
            _bar(symbol, t0 + timedelta(minutes=23), 1, "108.5", "112.5", "108.5", "112", 40)
        )
    elif exit_mode == "eod_flatten":
        # Hold quietly above stop (106.5) and below retest_extreme (108) -> forced EOD flatten.
        bars.append(_bar(symbol, t0 + timedelta(minutes=22), 1, "107", "107.5", "107", "107", 20))
    elif exit_mode == "stop_loss":
        # Immediate stop hit below structural stop (105.0, 1 tick behind LVN 105.5).
        bars.append(_bar(symbol, t0 + timedelta(minutes=22), 1, "107", "107", "104.5", "104.5", 30))
    return bars


class _FakeRestClient:
    def __init__(self, meta, bars_5m, bars_1m=None, trades=None, errors=None) -> None:
        self._meta = meta
        self._bars_5m = bars_5m
        self._bars_1m = bars_1m or {}
        self._trades = trades or {}
        self._errors = errors or {}

    def fetch_ticker_meta(self, symbol: str):
        if symbol in self._errors:
            raise self._errors[symbol]
        return self._meta[symbol]

    def fetch_historical_candles(self, symbol: str, start: date, end: date, timeframe: int = 5):
        if symbol in self._errors:
            raise self._errors[symbol]
        source = self._bars_5m.get(symbol, []) if timeframe == 5 else self._bars_1m.get(symbol, [])
        return [
            b for b in source if start <= b.timestamp.astimezone(TAIPEI_TZ).date() <= end
        ]

    def fetch_intraday_candles(self, symbol: str, timeframe: int = 5):
        if symbol in self._errors:
            raise self._errors[symbol]
        source = self._bars_5m.get(symbol, []) if timeframe == 5 else self._bars_1m.get(symbol, [])
        return list(source)

    def fetch_intraday_trades(self, symbol: str, *, limit: int = 500):
        if symbol in self._errors:
            raise self._errors[symbol]
        return list(self._trades.get(symbol, []))


def test_backtest_runner_zero_lookahead_bar_proxy_eod_and_journal(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.backtest import BacktestRunner
    from stockpulse.config import AppSettings
    from stockpulse.journal import IntradayJournal
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta

    symbol = "2330"
    # XTAI trading days in early Jan 2026: 2026-01-02 (Fri), 2026-01-05 (Mon),
    # 2026-01-06 (Tue), 2026-01-07 (Wed)
    day_prior = date(2026, 1, 2)
    day_missing_prior = date(2026, 1, 6)  # no 2026-01-05 5m bars -> skip degraded
    day_eod = date(2026, 1, 5)
    day_poc = date(2026, 1, 7)

    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m = {
        symbol: (
            _build_prior_5m_profile_bars(symbol, day_prior, center="100")
            # day_eod has a 5m breakout bar stamped 09:00 closing at 107.5 (> VAH 101)
            + [
                _bar(
                    symbol,
                    datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ),
                    5,
                    "101",
                    "108",
                    "101",
                    "107.5",
                    225,
                )
            ]
            # Note: deliberately omit 5m bars on day_eod's afternoon? Wait: day_missing_prior
            # needs prior day bars missing; instead put a higher untouched prior POC on
            # 2026-01-06 (112) and test skipping on a separate run below!
            + _build_prior_5m_profile_bars(symbol, day_missing_prior, center="100")
            + [
                _bar(
                    symbol,
                    datetime(2026, 1, 7, 9, 0, tzinfo=TAIPEI_TZ),
                    5,
                    "101",
                    "108",
                    "101",
                    "107.5",
                    225,
                )
            ]
        )
    }
    # Add an extra higher POC bar cluster on 2026-01-06 so day_poc has an untouched POC?
    # Better: put 2026-01-05 breakout (EOD flatten), 2026-01-06 profile at 100 (flat day),
    # 2026-01-07 breakout (stop_loss), then verify BE + EOD + daily reset + BAR_PROXY!
    bars_1m = {
        symbol: (
            _build_impulse_and_trigger_1m_bars(symbol, day_eod, exit_mode="eod_flatten")
            + _build_impulse_and_trigger_1m_bars(symbol, day_poc, exit_mode="stop_loss")
        )
    }

    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    journal = IntradayJournal(tmp_path / "journal.db")
    runner = BacktestRunner(
        _FakeRestClient(meta, bars_5m, bars_1m),
        TWSessionCalendar(),
        settings,
        journal,
    )

    with caplog.at_level(logging.WARNING):
        report = runner.run(symbol, day_eod, day_poc, record_to_journal=True)

    assert report.orderflow_mode == OrderflowMode.BAR_PROXY
    assert report.symbol == symbol
    assert report.trading_days_evaluated >= 2
    assert len(report.trades) >= 2
    exit_reasons = [t.exit_reason for t in report.trades]
    assert "EOD_FLATTEN" in exit_reasons
    assert "STOP_LOSS" in exit_reasons
    assert report.ending_equity == report.starting_equity + report.summary.net_pnl
    assert all(t.mode == "BACKTEST" for t in report.trades)
    assert len(journal.list_trades(mode="BACKTEST")) == len(report.trades)
    journal.close()


def test_backtest_runner_skips_day_without_prior_bars_and_counts_daily_halt(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.backtest import BacktestRunner
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta

    symbol = "2330"
    day_no_prior = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    runner = BacktestRunner(
        _FakeRestClient(meta, {symbol: []}, {symbol: []}),
        TWSessionCalendar(),
        settings,
    )

    with caplog.at_level(logging.WARNING):
        report = runner.run(symbol, day_no_prior, day_no_prior)

    assert report.orderflow_mode == OrderflowMode.BAR_PROXY
    assert report.trading_days_evaluated == 0
    assert report.trades == []
    assert any("status=DEGRADED" in rec.message for rec in caplog.records)


def test_backtest_runner_enforces_daily_loss_halt_and_moves_cost_adjusted_be(
    tmp_path: Path,
) -> None:
    from stockpulse.backtest import BacktestRunner
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta
    from stockpulse.risk.engine import compute_cost_adjusted_be

    symbol = "2330"
    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m = {
        symbol: (
            _build_prior_5m_profile_bars(symbol, day_prior, center="100")
            + [
                _bar(
                    symbol,
                    datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ),
                    5,
                    "101",
                    "108",
                    "101",
                    "107.5",
                    225,
                )
            ]
        )
    }
    # Build BE-then-drop-to-BE sequence so trade exits at Cost-Adjusted BE (net >= 0).
    t0 = datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ)
    bars_1m_list = _build_impulse_and_trigger_1m_bars(symbol, day_trade, exit_mode="be_only")
    # Breaks retest extreme (108) -> MOVE_TO_BE updates stop to cost_adjusted_be (>= 107.5)
    bars_1m_list.append(
        _bar(symbol, t0 + timedelta(minutes=22), 1, "107", "109", "107", "108.5", 30)
    )
    # Pulls back to exact Cost-Adjusted BE stop for 3 lots (budget 2500 covers 3 lots @ 0.5 stop)
    expected_be = compute_cost_adjusted_be(TradeSide.LONG, Decimal("107"), 3000, Decimal("0.28"))
    bars_1m_list.append(
        _bar(
            symbol,
            t0 + timedelta(minutes=23),
            1,
            "108.5",
            "108.5",
            str(expected_be),
            str(expected_be),
            30,
        )
    )

    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    runner = BacktestRunner(
        _FakeRestClient(meta, bars_5m, {symbol: bars_1m_list}),
        TWSessionCalendar(),
        settings,
    )
    report = runner.run(symbol, day_trade, day_trade)
    assert len(report.trades) == 1
    assert report.trades[0].exit_price == expected_be
    assert report.trades[0].net_pnl >= Decimal("0")
    assert report.trades[0].exit_reason == "STOP_LOSS"


def test_backtest_runner_daily_loss_halt_blocks_subsequent_entries(tmp_path: Path) -> None:
    from stockpulse.backtest import BacktestRunner
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta

    symbol = "2330"
    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    # Build 12 repeated trigger->stop-loss cycles; after 9 stops (-2,237 TWD each on 3 lots
    # with 107 entry / 106.5 stop), daily loss <= -20,000 (2% of 1M) -> DAILY_LOSS_HALT!
    t0 = datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ)
    bars_5m_list = _build_prior_5m_profile_bars(symbol, day_prior, center="100")
    bars_1m_list = [
        _bar(symbol, t0 + timedelta(minutes=0), 1, "101", "102.5", "101", "102", 50),
        _bar(symbol, t0 + timedelta(minutes=1), 1, "102", "102.5", "101.5", "102", 50),
        _bar(symbol, t0 + timedelta(minutes=2), 1, "102", "105", "102", "104.5", 5),
        _bar(symbol, t0 + timedelta(minutes=3), 1, "104.5", "107", "104.5", "106.5", 60),
        _bar(symbol, t0 + timedelta(minutes=4), 1, "106.5", "108", "106", "107.5", 60),
    ]
    bars_5m_list.append(_bar(symbol, t0, 5, "101", "108", "101", "107.5", 225))
    minute = 5
    for i in range(15):
        vol_base = 20 if i % 2 == 0 else 25
        bars_1m_list.append(
            _bar(
                symbol,
                t0 + timedelta(minutes=minute),
                1,
                "107",
                "107.5",
                "107",
                "107.5",
                vol_base,
            )
        )
        minute += 1

    # First cycle uses the 09:00 5m breakout already in IMBALANCE_LONG.
    # Subsequent cycles emit a fresh 5-bar impulse + 5m breakout to form a fresh LVN 105.5.
    for cycle in range(12):
        if cycle > 0:
            c0 = t0 + timedelta(minutes=minute)
            bars_1m_list.extend(
                [
                    _bar(symbol, c0 + timedelta(minutes=0), 1, "101", "102.5", "101", "102", 50),
                    _bar(symbol, c0 + timedelta(minutes=1), 1, "102", "102.5", "101.5", "102", 50),
                    _bar(symbol, c0 + timedelta(minutes=2), 1, "102", "105", "102", "104.5", 5),
                    _bar(
                        symbol, c0 + timedelta(minutes=3), 1, "104.5", "107", "104.5", "106.5", 60
                    ),
                    _bar(
                        symbol, c0 + timedelta(minutes=4), 1, "106.5", "108", "106", "107.5", 60
                    ),
                ]
            )
            bars_5m_list.append(_bar(symbol, c0, 5, "101", "108", "101", "107.5", 225))
            minute += 5

        # 1m pullback to exact LVN 105.0 -> outlier full-body long -> immediate stop at 104.5.
        # Use negative delta strong enough to outweigh any prior retest accumulation.
        bars_1m_list.append(
            _bar(symbol, t0 + timedelta(minutes=minute), 1, "107", "107", "105.0", "105.0", 200)
        )
        minute += 1
        vol = 5000 * (3**cycle)
        bars_1m_list.append(
            _bar(symbol, t0 + timedelta(minutes=minute), 1, "105.0", "107", "105.0", "107", vol)
        )
        minute += 1
        bars_1m_list.append(
            _bar(symbol, t0 + timedelta(minutes=minute), 1, "107", "107", "104.0", "104.0", 20)
        )
        minute += 1

    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        intraday_risk_pct=Decimal("0.01"),
        intraday_daily_max_loss_pct=Decimal("0.02"),
        data_dir=tmp_path,
    )
    runner = BacktestRunner(
        _FakeRestClient(meta, {symbol: bars_5m_list}, {symbol: bars_1m_list}),
        TWSessionCalendar(),
        settings,
    )
    report = runner.run(symbol, day_trade, day_trade)
    # 1.0% risk (10,000 TWD) on structural stop 107 -> 104.5 (~2,742/lot) takes 3 lots/trade;
    # after 2 full stops + 1 shrunk trade, remaining daily allowance < 1 lot -> blocked!
    assert len(report.trades) == 3
    assert report.trades[-1].shares < report.trades[0].shares
    assert Decimal("-20000") <= report.summary.net_pnl < Decimal("-18000")


def test_backtest_runner_eod_gap_triggers_daily_loss_halt(tmp_path: Path) -> None:
    from stockpulse.backtest import BacktestRunner
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta

    symbol = "2330"
    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m_list = _build_prior_5m_profile_bars(symbol, day_prior, center="100") + [
        _bar(
            symbol,
            datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ),
            5,
            "101",
            "108",
            "101",
            "107.5",
            225,
        )
    ]
    bars_1m_list = _build_impulse_and_trigger_1m_bars(symbol, day_trade, exit_mode="hold")
    # Jump straight to 13:15 EOD_FLATTEN window at a gap-down price (98 -> -27,000+ on 3 lots).
    bars_1m_list.append(
        _bar(symbol, datetime(2026, 1, 5, 13, 15, tzinfo=TAIPEI_TZ), 1, "98", "98", "98", "98", 50)
    )
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    runner = BacktestRunner(
        _FakeRestClient(meta, {symbol: bars_5m_list}, {symbol: bars_1m_list}),
        TWSessionCalendar(),
        settings,
    )
    report = runner.run(symbol, day_trade, day_trade)
    assert report.daily_halts == 1
    assert len(report.trades) == 1
    assert report.trades[0].exit_reason == "EOD_FLATTEN"
    assert report.summary.net_pnl <= Decimal("-20000")


def _trade_print(
    symbol: str,
    ts: datetime,
    price: str,
    size: int,
    *,
    bid: str | None = None,
    ask: str | None = None,
    volume: int = 0,
):
    from stockpulse.market.models import TradePrint

    return TradePrint(
        symbol=symbol,
        timestamp=ts,
        price=Decimal(price),
        size=size,
        volume=volume or size,
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
    )


class _FakeStreamClient:
    def __init__(self, prints: list, max_symbols: int = 5) -> None:
        self._prints = prints
        self._max_symbols = max_symbols
        self.connected = False

    def validate_symbols(self, symbols):
        from stockpulse.config import normalize_tw_symbol

        seen = []
        for raw in symbols:
            sym = normalize_tw_symbol(raw)
            if sym not in seen:
                seen.append(sym)
        if not seen:
            raise ValueError("stream_trades requires at least one symbol")
        if len(seen) > self._max_symbols:
            raise ValueError(
                f"Fugle Free Tier allows at most {self._max_symbols} streamed symbols, "
                f"got {len(seen)}"
            )
        return seen

    async def stream_trades(self, symbols, *, max_reconnects: int = 3):
        self.validate_symbols(symbols)
        self.connected = True
        for print_ in self._prints:
            yield print_


def test_run_scan_happy_path_and_degraded_isolation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.fugle import FugleAPIError
    from stockpulse.market.models import TickerMeta
    from stockpulse.runner import run_scan

    day_prior = date(2026, 1, 2)
    day_scan = date(2026, 1, 5)
    meta = {
        "2330": TickerMeta(
            symbol="2330",
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        ),
    }
    bars_5m = {
        "2330": (
            _build_prior_5m_profile_bars("2330", day_prior, center="100")
            + [
                _bar(
                    "2330",
                    datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ),
                    5,
                    "101",
                    "108",
                    "101",
                    "107.5",
                    200,
                )
            ]
        )
    }
    bars_1m = {"2330": _build_impulse_and_trigger_1m_bars("2330", day_scan, exit_mode="hold")[:5]}
    trades = {
        "2330": [
            _trade_print(
                "2330",
                datetime(2026, 1, 5, 9, 0, 10, tzinfo=TAIPEI_TZ),
                "102",
                10,
                bid="101.5",
                ask="102",
            ),
            _trade_print(
                "2330",
                datetime(2026, 1, 5, 9, 4, 50, tzinfo=TAIPEI_TZ),
                "107.5",
                15,
                bid="107",
                ask="107.5",
            ),
        ]
    }
    rest = _FakeRestClient(
        meta,
        bars_5m,
        bars_1m,
        trades,
        errors={"2317": FugleAPIError("rate limited", status_code=429)},
    )
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    notifier = DiscordNotifier()

    with caplog.at_level(logging.WARNING):
        rows = run_scan(
            ["2330", "2317"],
            settings=settings,
            rest_client=rest,
            calendar=TWSessionCalendar(),
            notifier=notifier,
            dry_run=True,
            as_of_date=day_scan,
        )

    assert len(rows) == 2
    tsmc = rows[0]
    assert tsmc.symbol == "2330"
    assert tsmc.degraded_reason is None
    assert tsmc.orderflow_mode == OrderflowMode.TICK_AGGRESSOR
    assert tsmc.state == EngineState.IMBALANCE_LONG.value
    assert tsmc.prior_poc == Decimal("100")
    assert tsmc.last_price == Decimal("107.5")
    assert tsmc.cvd == 25

    hon_hai = rows[1]
    assert hon_hai.symbol == "2317"
    assert hon_hai.degraded_reason == "FugleAPIError"
    assert any("status=DEGRADED" in rec.message for rec in caplog.records)


async def test_run_watch_rejects_over_five_symbols_before_connecting(tmp_path: Path) -> None:
    from stockpulse.config import AppSettings
    from stockpulse.journal import IntradayJournal
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.risk.engine import IntradayRiskEngine
    from stockpulse.runner import run_watch

    stream = _FakeStreamClient([])
    rest = _FakeRestClient({}, {})
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    risk = IntradayRiskEngine(settings.account_equity, date(2026, 1, 5))
    journal = IntradayJournal(tmp_path / "journal.db")
    notifier = DiscordNotifier()

    with pytest.raises(ValueError, match="at most 5"):
        await run_watch(
            ["2330", "2317", "2454", "2308", "2382", "2881"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            risk_engine=risk,
            journal=journal,
            notifier=notifier,
            dry_run=True,
        )
    assert stream.connected is False
    journal.close()


async def test_run_watch_full_flow_direction_lvn_trigger_be_poc_tp(tmp_path: Path) -> None:
    from stockpulse.config import AppSettings
    from stockpulse.journal import IntradayJournal
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta
    from stockpulse.risk.engine import IntradayRiskEngine, compute_cost_adjusted_be
    from stockpulse.runner import run_watch

    symbol = "2330"
    day_earlier = date(2025, 12, 31)  # untouched higher POC at 112
    day_live = date(2026, 1, 5)

    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    # Give day_prior a wider VAL (93..101, POC=100, VAH=101, VA width >= 6) so the
    # intraday move to untouched 112 POC stays within 2 * VA_width (non-extension POC TP).
    day_prior_bars = [
        _bar(
            symbol,
            datetime(2026, 1, 2, 9, 0 + 5 * i, tzinfo=TAIPEI_TZ),
            5,
            "93",
            "101",
            "93",
            "100",
            100,
        )
        for i in range(6)
    ] + [
        _bar(
            symbol,
            datetime(2026, 1, 2, 9, 30, tzinfo=TAIPEI_TZ),
            5,
            "99.5",
            "100.5",
            "99.5",
            "100",
            50,
        )
    ]
    bars_5m = {
        symbol: _build_prior_5m_profile_bars(symbol, day_earlier, center="112") + day_prior_bars
    }
    t0 = datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ)

    # Stream synthetic live ticks:
    # 1) 09:00..09:04 impulse 101 -> 108 with thin volume at 103..105.5, buy aggressor
    # 2) 09:05 rolls over -> emits 1m bar (09:04) & 5m bar (09:00) -> OUT_OF_BALANCE
    # 3) >= 30 baseline buy/sell prints at 107..107.5 for OrderflowTracker (min_samples=30)
    # 4) 09:06 pullback to LVN 105.5 with sell aggressor -> LVN_ALERT & negative retest delta
    # 5) 09:07 outlier buy print at 107 (full-body 105.5 -> 107 on 1m bar)
    # 6) 09:08 rollover emits 09:07 1m bar -> ENTRY_TRIGGER (approved, opens LONG @ 107)
    # 7) 09:08:10 breaks retest_extreme (108 -> 109) -> MOVE_TO_BE (updates Cost-Adjusted BE)
    # 8) 09:08:20 reaches untouched 2025-12-31 POC (112) -> TAKE_PROFIT_POC
    prints = [
        # 09:00..09:04 impulse with LVN trough at 103..105.5
        _trade_print(
            symbol, t0 + timedelta(seconds=10), "101", 20, bid="100.5", ask="101"
        ),
        _trade_print(
            symbol, t0 + timedelta(seconds=20), "102", 20, bid="101.5", ask="102"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=1, seconds=10), "102", 20, bid="101.5", ask="102"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=2, seconds=10), "102", 2, bid="101.5", ask="102"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=2, seconds=20), "104.5", 2, bid="104", ask="104.5"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=3, seconds=10), "106", 25, bid="105.5", ask="106"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=4, seconds=20), "108", 25, bid="107.5", ask="108"
        ),
    ]
    # 09:05 rolls over the 09:00 5m bar -> OUT_OF_BALANCE. Quiet prints at impulse high 108
    # avoid prematurely touching inner LVNs while building >= 30 OrderflowTracker samples.
    for i in range(25):
        prints.append(
            _trade_print(
                symbol,
                t0 + timedelta(minutes=5, seconds=i + 1),
                "108",
                10 if i % 2 == 0 else 12,
                bid="107.5",
                ask="108",
            )
        )
    # 09:06 pullback to LVN 105.5 (sell aggressor) -> LVN_ALERT + negative retest delta.
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=6, seconds=5), "105.5", 15, bid="105.5", ask="106"
        )
    )
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=6, seconds=15), "105.5", 15, bid="105.5", ask="106"
        )
    )
    # 09:07 outlier buy print at 107 (opens at 105.5, closes at 107 -> full-body confirmation!).
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=7, seconds=5), "105.5", 10, bid="105.5", ask="106"
        )
    )
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=7, seconds=20), "107", 5000, bid="106.5", ask="107"
        )
    )
    # 09:08 rollover emits 09:07 1m bar -> ENTRY_TRIGGER @ 107 (approved, opens position).
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=8, seconds=1), "107.5", 10, bid="107", ask="107.5"
        )
    )
    # 09:08:10 breaks retest extreme (108) -> MOVE_TO_BE
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=8, seconds=10), "109", 10, bid="108.5", ask="109"
        )
    )
    # 09:08:20 hits untouched prior POC (112) -> TAKE_PROFIT_POC
    prints.append(
        _trade_print(
            symbol, t0 + timedelta(minutes=8, seconds=20), "112", 10, bid="111.5", ask="112"
        )
    )

    stream = _FakeStreamClient(prints)
    rest = _FakeRestClient(meta, bars_5m)
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    risk = IntradayRiskEngine(
        settings.account_equity,
        day_live,
        base_risk_pct=settings.intraday_risk_pct,
        daily_max_loss_pct=settings.intraday_daily_max_loss_pct,
        enforce_cash_cap=settings.enforce_cash_cap,
    )
    journal = IntradayJournal(tmp_path / "journal.db")
    sent_payloads: list[dict] = []

    class _CapturingNotifier(DiscordNotifier):
        def send_payload(self, payload, *, dry_run: bool = False) -> bool:
            sent_payloads.append(payload)
            return False

    events = await run_watch(
        [symbol],
        settings=settings,
        rest_client=rest,
        stream_client=stream,
        calendar=TWSessionCalendar(),
        risk_engine=risk,
        journal=journal,
        notifier=_CapturingNotifier(),
        dry_run=True,
    )
    event_types = [e.event_type for e in events]
    assert event_types == [
        SignalEventType.OUT_OF_BALANCE,
        SignalEventType.LVN_ALERT,
        SignalEventType.ENTRY_TRIGGER,
        SignalEventType.MOVE_TO_BE,
        SignalEventType.TAKE_PROFIT_POC,
    ]
    live_trades = journal.list_trades(mode="LIVE")
    assert len(live_trades) == 1
    assert live_trades[0].exit_reason == "TAKE_PROFIT_POC"
    assert live_trades[0].entry_price == Decimal("107")
    assert live_trades[0].exit_price == Decimal("112")
    assert live_trades[0].net_pnl > Decimal("0")
    assert len(sent_payloads) == len(events)
    assert risk.state.realized_pnl == live_trades[0].net_pnl
    expected_be = compute_cost_adjusted_be(TradeSide.LONG, Decimal("107"), 3000, Decimal("0.28"))
    assert expected_be >= Decimal("107.5")
    move_to_be_event = next(e for e in events if e.event_type == SignalEventType.MOVE_TO_BE)
    assert move_to_be_event.stop_price == expected_be
    move_to_be_payload = sent_payloads[events.index(move_to_be_event)]
    assert str(expected_be) in str(move_to_be_payload)
    journal_be = [
        e for e in journal.list_signal_events(symbol=symbol) if e["event_type"] == "MOVE_TO_BE"
    ]
    assert len(journal_be) == 1
    assert journal_be[0]["details"]["stop_price"] == str(expected_be)
    journal.close()


async def test_run_watch_rollover_tick_does_not_leak_into_prior_minute_bar(
    tmp_path: Path,
) -> None:
    from stockpulse.config import AppSettings
    from stockpulse.journal import IntradayJournal
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta
    from stockpulse.risk.engine import IntradayRiskEngine
    from stockpulse.runner import run_watch

    symbol = "2330"
    day_prior = date(2026, 1, 2)
    day_live = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m = {symbol: _build_prior_5m_profile_bars(symbol, day_prior, center="100")}
    t0 = datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ)

    # 09:00..09:04 closes at 102.5 (> VAH 101.0) with NEGATIVE CVD (-5).
    # The 09:05:00 rollover tick is a huge BUY (+500). It MUST NOT leak into
    # the 09:00 5m bar's OUT_OF_BALANCE evaluation!
    prints = [
        _trade_print(symbol, t0 + timedelta(seconds=10), "102.0", 10, bid="102.0", ask="102.5"),
        _trade_print(
            symbol, t0 + timedelta(minutes=4, seconds=50), "102.5", 5, bid="102.0", ask="102.5"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=5, seconds=0), "103.0", 500, bid="102.5", ask="103.0"
        ),
    ]
    stream = _FakeStreamClient(prints)
    rest = _FakeRestClient(meta, bars_5m)
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    risk = IntradayRiskEngine(
        settings.account_equity,
        day_live,
        base_risk_pct=settings.intraday_risk_pct,
        daily_max_loss_pct=settings.intraday_daily_max_loss_pct,
        enforce_cash_cap=settings.enforce_cash_cap,
    )
    journal = IntradayJournal(tmp_path / "journal.db")
    events = await run_watch(
        [symbol],
        settings=settings,
        rest_client=rest,
        stream_client=stream,
        calendar=TWSessionCalendar(),
        risk_engine=risk,
        journal=journal,
        notifier=DiscordNotifier(),
        dry_run=True,
    )
    assert events == []
    journal.close()


async def test_run_watch_daily_loss_halt_blocks_entries_and_persists(tmp_path: Path) -> None:
    from stockpulse.config import AppSettings
    from stockpulse.journal import IntradayJournal
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta
    from stockpulse.risk.engine import IntradayRiskEngine
    from stockpulse.runner import run_watch

    symbol = "2330"
    day_prior = date(2026, 1, 2)
    day_live = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m = {symbol: _build_prior_5m_profile_bars(symbol, day_prior, center="100")}
    t0 = datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ)
    prints = [
        _trade_print(symbol, t0 + timedelta(seconds=10), "101", 20, bid="100.5", ask="101"),
        _trade_print(
            symbol, t0 + timedelta(minutes=2, seconds=10), "102", 2, bid="101.5", ask="102"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=2, seconds=20), "104.5", 2, bid="104", ask="104.5"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=3, seconds=10), "106", 25, bid="105.5", ask="106"
        ),
        _trade_print(
            symbol, t0 + timedelta(minutes=4, seconds=20), "108", 25, bid="107.5", ask="108"
        ),
    ]
    for i in range(26):
        prints.append(
            _trade_print(
                symbol,
                t0 + timedelta(minutes=5, seconds=i + 1),
                "108",
                10,
                bid="107.5",
                ask="108",
            )
        )
    prints.extend(
        [
            _trade_print(
                symbol, t0 + timedelta(minutes=6, seconds=5), "105.5", 20, bid="105.5", ask="106"
            ),
            _trade_print(
                symbol, t0 + timedelta(minutes=7, seconds=5), "105.5", 10, bid="105.5", ask="106"
            ),
            _trade_print(
                symbol, t0 + timedelta(minutes=7, seconds=20), "107", 5000, bid="106.5", ask="107"
            ),
            _trade_print(
                symbol, t0 + timedelta(minutes=8, seconds=1), "107", 10, bid="106.5", ask="107"
            ),
        ]
    )

    stream = _FakeStreamClient(prints)
    rest = _FakeRestClient(meta, bars_5m)
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        data_dir=tmp_path,
    )
    risk = IntradayRiskEngine(
        settings.account_equity,
        day_live,
        base_risk_pct=settings.intraday_risk_pct,
        daily_max_loss_pct=settings.intraday_daily_max_loss_pct,
        enforce_cash_cap=settings.enforce_cash_cap,
    )
    # Pre-load a >= 2% daily loss halt!
    risk.record_closed_trade(symbol, Decimal("-20000"))
    assert risk.state.halted is True

    journal = IntradayJournal(tmp_path / "journal.db")
    events = await run_watch(
        [symbol],
        settings=settings,
        rest_client=rest,
        stream_client=stream,
        calendar=TWSessionCalendar(),
        risk_engine=risk,
        journal=journal,
        notifier=DiscordNotifier(),
        dry_run=True,
    )
    assert SignalEventType.ENTRY_TRIGGER in [e.event_type for e in events]
    assert journal.list_trades(mode="LIVE") == []
    assert risk.open_risk_total == Decimal("0")
    journal.close()


@pytest.mark.parametrize(
    (
        "frozen_now",
        "expected_date",
        "expected_is_trading",
        "expected_phase",
        "expected_prev_day",
        "expected_next_start",
    ),
    [
        pytest.param(
            datetime(2026, 1, 5, 10, 0, tzinfo=TAIPEI_TZ),
            "2026-01-05",
            "YES",
            "REGULAR",
            "2026-01-02",
            "2026-01-05 08:50:00",
            id="regular-trading-day",
        ),
        pytest.param(
            datetime(2026, 1, 3, 10, 0, tzinfo=TAIPEI_TZ),
            "2026-01-03",
            "NO",
            "CLOSED",
            "2026-01-02",
            "2026-01-05 08:50:00",
            id="weekend",
        ),
        pytest.param(
            datetime(2026, 1, 1, 10, 0, tzinfo=TAIPEI_TZ),
            "2026-01-01",
            "NO",
            "CLOSED",
            "2025-12-31",
            "2026-01-02 08:50:00",
            id="holiday",
        ),
    ],
)
def test_cli_market_status(
    monkeypatch: pytest.MonkeyPatch,
    frozen_now: datetime,
    expected_date: str,
    expected_is_trading: str,
    expected_phase: str,
    expected_prev_day: str,
    expected_next_start: str,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.cli import app

    class _FrozenDatetime:
        @staticmethod
        def now(tz: tzinfo | None = None) -> datetime:
            return frozen_now if tz is None else frozen_now.astimezone(tz)

    monkeypatch.setattr("stockpulse.cli.datetime", _FrozenDatetime)
    monkeypatch.setenv("STOCKPULSE_PRE_MARKET_LEAD_MINUTES", "10")
    monkeypatch.setenv("STOCKPULSE_POST_CLOSE_GRACE_MINUTES", "1")

    result = CliRunner().invoke(app, ["market", "status"])
    assert result.exit_code == 0, result.output

    expected_rows = {
        "XTAI Date": expected_date,
        "Is Trading Day": expected_is_trading,
        "Session Phase": expected_phase,
        "Previous Trading Day": expected_prev_day,
        "Next Session Start": expected_next_start,
    }
    for field, expected_value in expected_rows.items():
        matching_lines = [line for line in result.output.splitlines() if field in line]
        assert matching_lines, f"Missing row {field!r} in output:\n{result.output}"
        assert any(expected_value in line for line in matching_lines), (
            f"Expected {expected_value!r} in row {field!r}, got: {matching_lines}"
        )


def test_cli_watch_rejects_over_five_symbols_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.cli import app

    runner = CliRunner()
    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "")
    over_limit = runner.invoke(app, ["watch", "2330", "2317", "2454", "2308", "2382", "2881"])
    assert over_limit.exit_code != 0
    assert "at most 5" in over_limit.output

    missing_key = runner.invoke(app, ["watch", "2330"])
    assert missing_key.exit_code != 0
    assert "STOCKPULSE_FUGLE_API_KEY" in missing_key.output


def test_cli_scan_backtest_and_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.cli import app
    from stockpulse.market.models import TickerMeta

    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "test-key")
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STOCKPULSE_ACCOUNT_EQUITY", "1000000")

    symbol = "2330"
    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    meta = {
        symbol: TickerMeta(
            symbol=symbol,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m = {
        symbol: _build_prior_5m_profile_bars(symbol, day_prior, center="100")
        + [
            _bar(
                symbol,
                datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ),
                5,
                "101",
                "108",
                "101",
                "107.5",
                225,
            )
        ]
    }
    bars_1m = {symbol: _build_impulse_and_trigger_1m_bars(symbol, day_trade, exit_mode="stop_loss")}

    class _CtxFakeRest(_FakeRestClient):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(meta, bars_5m, bars_1m)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr("stockpulse.cli.FugleRestClient", _CtxFakeRest)

    runner = CliRunner()
    scan_res = runner.invoke(app, ["scan", "2330", "--dry-run"])
    assert scan_res.exit_code == 0, scan_res.output
    assert "2330" in scan_res.output

    bt_res = runner.invoke(
        app,
        [
            "backtest",
            "2330",
            "--start",
            "2026-01-05",
            "--end",
            "2026-01-05",
            "--record",
        ],
    )
    assert bt_res.exit_code == 0, bt_res.output
    assert "BAR_PROXY" in bt_res.output
    assert "Backtest Report: 2330" in bt_res.output
    assert "Expectancy" in bt_res.output
    # Shared summary table renders all standard rows for single-symbol mode too...
    for row in (
        "Orderflow Mode",
        "Trading Days Evaluated",
        "Win / Loss",
        "Win Rate",
        "Gross PnL",
        "Net PnL",
        "Profit Factor",
        "Max Drawdown",
        "Daily Halts",
    ):
        assert row in bt_res.output
    # ...and the dynamic-mode historical ticker-metadata caveat is dynamic-only.
    assert "historical ticker-metadata endpoint" not in bt_res.output

    journal_res = runner.invoke(app, ["journal", "--mode", "BACKTEST"])
    assert journal_res.exit_code == 0, journal_res.output
    assert "Intraday Journal Summary" in journal_res.output
    assert "BACKTEST" in journal_res.output
    assert "2330" in journal_res.output

    bad_mode = runner.invoke(app, ["journal", "--mode", "INVALID"])
    assert bad_mode.exit_code != 0
    assert "LIVE" in bad_mode.output
    assert "BACKTEST" in bad_mode.output
    assert "ALL" in bad_mode.output


def test_cli_has_no_legacy_references() -> None:
    import re

    cli_source = Path("src/stockpulse/cli.py").read_text(encoding="utf-8")
    assert ".yaml" not in cli_source.lower()
    for banned in ("portfolio", "train", "sync", "gemini", "yfinance"):
        assert re.search(rf"\b{banned}\b", cli_source, flags=re.IGNORECASE) is None, (
            f"Found legacy token {banned!r} in cli.py"
        )
    assert re.search(r"\bUS\b", cli_source) is None


def test_configure_logging_silences_httpx_webhook_secret_info_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.cli import _configure_logging

    secret = "SuperSecretHttpxLeakToken999"
    url = f"https://discord.com/api/webhooks/123456/{secret}"
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    prev_httpx_level = httpx_logger.level
    prev_httpcore_level = httpcore_logger.level
    try:
        httpx_logger.setLevel(logging.NOTSET)
        httpcore_logger.setLevel(logging.NOTSET)
        _configure_logging()

        assert httpx_logger.level >= logging.WARNING
        assert httpcore_logger.level >= logging.WARNING

        notifier = DiscordNotifier(
            url,
            transport=httpx.MockTransport(lambda _req: httpx.Response(204)),
        )
        with caplog.at_level(logging.INFO):
            assert notifier.send_payload({"embeds": []}) is True

        assert all(secret not in rec.getMessage() for rec in caplog.records)
    finally:
        httpx_logger.setLevel(prev_httpx_level)
        httpcore_logger.setLevel(prev_httpcore_level)


def test_backtest_runner_dynamic_daily_selection_and_cli_select(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.backtest import BacktestRunner
    from stockpulse.cli import app
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta

    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    meta = {
        "2330": TickerMeta(
            symbol="2330",
            name="台積電",
            reference_price=Decimal("1000"),
            limit_up_price=Decimal("1100"),
            limit_down_price=Decimal("900"),
            board_lot=1000,
            can_day_trade=True,
        ),
        "2303": TickerMeta(
            symbol="2303",
            name="聯電",
            reference_price=Decimal("50"),
            limit_up_price=Decimal("55"),
            limit_down_price=Decimal("45"),
            board_lot=1000,
            can_day_trade=True,
        ),
        "2618": TickerMeta(
            symbol="2618",
            name="長榮航",
            reference_price=Decimal("40"),
            limit_up_price=Decimal("44"),
            limit_down_price=Decimal("36"),
            board_lot=1000,
            can_day_trade=True,
        ),
    }
    bars_5m = {
        "2330": _build_prior_5m_profile_bars("2330", day_prior, center="1000"),
        "2303": _build_prior_5m_profile_bars("2303", day_prior, center="50"),
        "2618": _build_prior_5m_profile_bars("2618", day_prior, center="40"),
    }
    bars_1m: dict[str, list] = {"2330": [], "2303": [], "2618": []}
    fake_rest = _FakeRestClient(meta, bars_5m, bars_1m)

    settings = AppSettings(
        account_equity=Decimal("100000"),
        allow_short=True,
        enforce_cash_cap=True,
        data_dir=tmp_path,
    )
    report = BacktestRunner(fake_rest, TWSessionCalendar(), settings).run_dynamic(
        ["2330", "2303", "2618"], day_trade, day_trade, max_symbols=2
    )
    assert report.trading_days_evaluated == 1
    # 2330 (1,000,000 TWD/lot) is excluded; 2303 (higher turnover than 2618) ranks first.
    assert report.daily_selections[day_trade] == ["2303", "2618"]

    # CLI `stockcli select` and `stockcli backtest --dynamic` work cleanly end-to-end.
    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "test-key")
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STOCKPULSE_CANDIDATE_SYMBOLS", "2330,2303,2618")

    class _PatchedRest:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return fake_rest

        def __exit__(self, *_exc) -> None:
            return None

    monkeypatch.setattr("stockpulse.cli.FugleRestClient", _PatchedRest)
    cli_runner = CliRunner()
    sel_res = cli_runner.invoke(app, ["select", "--date", "2026-01-05", "--max-symbols", "2"])
    assert sel_res.exit_code == 0, sel_res.output
    assert "Selected (2): 2303,2618" in sel_res.output

    dyn_res = cli_runner.invoke(
        app, ["backtest", "--dynamic", "--start", "2026-01-05", "--end", "2026-01-05"]
    )
    assert dyn_res.exit_code == 0, dyn_res.output
    assert "Dynamic Intraday Backtest" in dyn_res.output


def test_cli_dynamic_backtest_shared_summary_table_and_metadata_caveat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.cli import app
    from stockpulse.market.models import TickerMeta

    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    meta = {
        "2330": TickerMeta(
            symbol="2330",
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        )
    }
    bars_5m = {"2330": _build_prior_5m_profile_bars("2330", day_prior, center="100")}
    bars_1m = {
        "2330": _build_impulse_and_trigger_1m_bars(
            "2330", day_trade, exit_mode="stop_loss"
        )
    }
    fake_rest = _FakeRestClient(meta, bars_5m, bars_1m)

    class _CtxFakeRest:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return fake_rest

        def __exit__(self, *exc) -> None:
            return None

    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "test-key")
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STOCKPULSE_CANDIDATE_SYMBOLS", "2330")
    monkeypatch.setattr("stockpulse.cli.FugleRestClient", _CtxFakeRest)

    result = CliRunner().invoke(
        app, ["backtest", "--dynamic", "--start", "2026-01-05", "--end", "2026-01-05"]
    )
    assert result.exit_code == 0, result.output
    # Shared 14-row summary table renders for dynamic mode (incl. Profit Factor /
    # Expectancy rows the old dynamic-only table used to omit).
    for row in (
        "Orderflow Mode",
        "Trading Days Evaluated",
        "Starting Equity",
        "Ending Equity",
        "Total Trades",
        "Win / Loss",
        "Win Rate",
        "Gross PnL",
        "Fees & Tax",
        "Net PnL",
        "Profit Factor",
        "Expectancy",
        "Max Drawdown",
        "Daily Halts",
    ):
        assert row in result.output, f"missing shared row {row!r}"
    # Explicit historical ticker-metadata caveat note is printed after the table.
    flattened = " ".join(result.output.split())
    assert "current ticker metadata" in flattened
    assert "can_day_trade/board_lot" in flattened
    assert "historical ticker-metadata endpoint" in flattened


def test_run_dynamic_isolates_meta_failure_and_preserves_zero_lookahead(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.backtest import BacktestRunner
    from stockpulse.config import AppSettings
    from stockpulse.market.calendar import TWSessionCalendar
    from stockpulse.market.models import TickerMeta

    day_prior = date(2026, 1, 2)
    day_trade = date(2026, 1, 5)
    good, broken, same_day_only = "2330", "9107", "6488"
    meta = {
        good: TickerMeta(
            symbol=good,
            name="台積電",
            reference_price=Decimal("100"),
            limit_up_price=Decimal("110"),
            limit_down_price=Decimal("90"),
            board_lot=1000,
            can_day_trade=True,
        ),
        same_day_only: TickerMeta(
            symbol=same_day_only,
            name="聯發科",
            reference_price=Decimal("40"),
            limit_up_price=Decimal("44"),
            limit_down_price=Decimal("36"),
            board_lot=1000,
            can_day_trade=True,
        ),
    }
    bars_5m = {
        good: _build_prior_5m_profile_bars(good, day_prior, center="100")
        + [
            _bar(
                good,
                datetime(2026, 1, 5, 9, 0, tzinfo=TAIPEI_TZ),
                5,
                "101",
                "108",
                "101",
                "107.5",
                225,
            )
        ],
        # same_day_only has NO prior-session 5m bars: zero look-ahead must skip it.
        same_day_only: [],
    }
    bars_1m = {
        good: _build_impulse_and_trigger_1m_bars(good, day_trade, exit_mode="stop_loss"),
        same_day_only: _build_impulse_and_trigger_1m_bars(
            same_day_only, day_trade, exit_mode="stop_loss"
        ),
    }
    rest = _FakeRestClient(
        meta,
        bars_5m,
        bars_1m,
        errors={broken: RuntimeError("ticker meta unavailable")},
    )
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        allow_short=True,
        enforce_cash_cap=True,
        data_dir=tmp_path,
    )

    with caplog.at_level(logging.WARNING, logger="stockpulse.backtest.runner"):
        report = BacktestRunner(rest, TWSessionCalendar(), settings).run_dynamic(
            [good, broken, same_day_only], day_trade, day_trade
        )

    # Per-symbol failure is isolated: degraded log, no crash, candidate still listed.
    assert any(
        "status=DEGRADED dynamic_backtest" in rec.getMessage()
        and broken in rec.getMessage()
        for rec in caplog.records
    ), "expected DEGRADED isolation log for broken symbol"
    assert report.candidate_symbols == [good, broken, same_day_only]
    # Zero look-ahead: screening consumes only prior-session (2026-01-02) data, so
    # the same-day-only candidate can never be selected and the broken symbol is skipped.
    assert report.daily_selections[day_trade] == [good]
    assert report.per_symbol_trades.get(good, 0) >= 1
    assert same_day_only not in report.per_symbol_trades
    assert broken not in report.per_symbol_trades




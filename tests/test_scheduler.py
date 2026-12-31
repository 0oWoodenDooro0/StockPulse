from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st

from stockpulse.config import AppSettings
from stockpulse.engine.state_machine import (
    EngineState,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.journal import IntradayJournal
from stockpulse.journal.store import JournalTradeRecord
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import LocalBarAggregator
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradePrint, TradeSide
from stockpulse.notify import DiscordNotifier
from stockpulse.risk.engine import DailySessionRiskState, IntradayRiskEngine
from stockpulse.runner import SymbolScanRow, _LiveSessionContext


def test_discord_lifecycle_embeds_session_start_eod_summary_and_system_alert() -> None:
    notifier = DiscordNotifier()
    risk_state = DailySessionRiskState(
        trade_date=date(2026, 1, 5),
        starting_equity=Decimal("1000000"),
        realized_pnl=Decimal("4250"),
        trades_closed=2,
        halted=False,
        halt_reason=None,
    )
    rows = [
        SymbolScanRow(
            symbol="2330",
            name="台積電",
            can_day_trade=True,
            prior_val=Decimal("990"),
            prior_poc=Decimal("1000"),
            prior_vah=Decimal("1010"),
            last_price=None,
            state=EngineState.BALANCED.value,
            active_lvns=[],
            cvd=0,
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            degraded_reason=None,
        ),
        SymbolScanRow(
            symbol="2317",
            name="鴻海",
            can_day_trade=True,
            prior_val=None,
            prior_poc=None,
            prior_vah=None,
            last_price=None,
            state=EngineState.BALANCED.value,
            active_lvns=[],
            cvd=0,
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            degraded_reason="missing_prior_volume_profile",
        ),
    ]

    start_payload = notifier.format_session_start_embed(
        date(2026, 1, 5),
        rows,
        risk_state=risk_state,
        resumed=False,
    )
    start_embed = start_payload["embeds"][0]
    assert "2026-01-05" in start_embed["title"]
    assert "盤前" in start_embed["title"]
    start_text = str(start_embed["fields"])
    assert "2330" in start_text
    assert "990" in start_text and "1000" in start_text and "1010" in start_text
    assert "DEGRADED" in start_text

    resumed_payload = notifier.format_session_start_embed(
        date(2026, 1, 5),
        rows[:1],
        risk_state=risk_state,
        resumed=True,
    )
    resumed_title = resumed_payload["embeds"][0]["title"]
    assert "恢復" in resumed_title or "盤中" in resumed_title

    trade = JournalTradeRecord(
        trade_date=date(2026, 1, 5),
        symbol="2330",
        side=TradeSide.LONG,
        mode="LIVE",
        entry_time=datetime(2026, 1, 5, 9, 25, tzinfo=TAIPEI_TZ),
        exit_time=datetime(2026, 1, 5, 10, 5, tzinfo=TAIPEI_TZ),
        entry_price=Decimal("1005"),
        exit_price=Decimal("1015"),
        stop_price=Decimal("998"),
        shares=1000,
        gross_pnl=Decimal("10000"),
        fees_and_tax=Decimal("2326"),
        net_pnl=Decimal("7674"),
        r_multiple=Decimal("3.07"),
        exit_reason="TAKE_PROFIT_POC",
    )
    eod_payload = notifier.format_eod_summary_embed(
        date(2026, 1, 5),
        risk_state=risk_state,
        signal_counts={
            SignalEventType.OUT_OF_BALANCE.value: 2,
            SignalEventType.ENTRY_TRIGGER.value: 1,
        },
        trades=[trade],
    )
    eod_embed = eod_payload["embeds"][0]
    assert "2026-01-05" in eod_embed["title"]
    eod_text = str(eod_embed["fields"])
    assert "7674" in eod_text
    assert "4250" in eod_text
    assert "OUT_OF_BALANCE" in eod_text

    alert_payload = notifier.format_system_alert_embed(
        "WebSocket 串流中斷",
        "重連耗盡，將於退避後重試。",
        level="ERROR",
        fields=[("交易日期", "2026-01-05"), ("原因", "ConnectionClosed")],
    )
    alert_embed = alert_payload["embeds"][0]
    assert "WebSocket 串流中斷" in alert_embed["title"]
    assert "ConnectionClosed" in str(alert_embed["fields"])


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start
        self.sleep_calls: list[float] = []

    def __call__(self) -> datetime:
        return self.now

    async def sleep(self, seconds: float) -> None:
        # Yield before advancing fake time so ready tasks win and cancelled timers never jump time.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.sleep_calls.append(seconds)
        if seconds > 0:
            self.now = self.now + timedelta(seconds=seconds)


class _RecordingNotifier(DiscordNotifier):
    def __init__(self) -> None:
        super().__init__("https://discord.com/api/webhooks/111/SECRET")
        self.sent: list[dict[str, Any]] = []

    def send_payload(self, payload: dict[str, Any], *, dry_run: bool = False) -> bool:
        if dry_run:
            return False
        self.sent.append(payload)
        return True


def _prior_5m_bars(symbol: str, day: date, center: str = "100") -> list[CandleBar]:
    c = Decimal(center)
    start = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ)
    return [
        CandleBar(
            symbol=symbol,
            timestamp=start + timedelta(minutes=5 * i),
            timeframe_minutes=5,
            open=c,
            high=c + Decimal("1"),
            low=c - Decimal("1"),
            close=c,
            volume=100,
        )
        for i in range(6)
    ]


class _FakeRest:
    def __init__(
        self,
        meta: dict[str, TickerMeta],
        bars_5m: dict[str, list[CandleBar]],
        *,
        fail_first_n: int = 0,
    ) -> None:
        self._meta = meta
        self._bars_5m = bars_5m
        self._remaining_failures = fail_first_n
        self.meta_calls = 0

    def fetch_ticker_meta(self, symbol: str) -> TickerMeta:
        self.meta_calls += 1
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise RuntimeError("transient rest error")
        return self._meta[symbol]

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]:
        return [
            b
            for b in self._bars_5m.get(symbol, [])
            if start <= b.timestamp.astimezone(TAIPEI_TZ).date() <= end
        ]

    def fetch_intraday_candles(self, symbol: str, timeframe: int = 5) -> list[CandleBar]:
        return []

    def fetch_intraday_trades(self, symbol: str, *, limit: int = 500) -> list[TradePrint]:
        return []


class _FakeStream:
    def __init__(
        self,
        *,
        prints_by_call: list[list[TradePrint] | Exception],
        clock: _FakeClock | None = None,
        hold_open_after_prints: bool = False,
        max_symbols: int = 5,
    ) -> None:
        self._prints_by_call = list(prints_by_call)
        self._clock = clock
        self._hold_open = hold_open_after_prints
        self._max_symbols = max_symbols
        self.connect_calls = 0

    def validate_symbols(self, symbols: Sequence[str]) -> list[str]:
        from stockpulse.config import dedupe_tw_symbols

        deduped = dedupe_tw_symbols(symbols)
        if not deduped:
            raise ValueError("at least one symbol required")
        if len(deduped) > self._max_symbols:
            raise ValueError(f"max {self._max_symbols} symbols allowed")
        return deduped

    async def stream_trades(
        self,
        symbols: Sequence[str],
        *,
        max_reconnects: int = 3,
    ) -> AsyncIterator[TradePrint]:
        self.validate_symbols(symbols)
        idx = self.connect_calls
        self.connect_calls += 1
        item = self._prints_by_call[idx] if idx < len(self._prints_by_call) else []
        if isinstance(item, Exception):
            raise item
        for trade in item:
            if self._clock is not None and trade.timestamp > self._clock.now:
                self._clock.now = trade.timestamp
            yield trade
        if self._hold_open:
            await asyncio.Future()


def _meta_2330() -> dict[str, TickerMeta]:
    return {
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


def _trigger_prints_for_day(day: date) -> list[TradePrint]:
    """Produce live tick sequence that opens a LONG position on 2330 and stays open."""
    t0 = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ)
    prints: list[TradePrint] = []

    def add(minute: int, sec: int, price: str, size: int, *, buy: bool = True) -> None:
        p = Decimal(price)
        prints.append(
            TradePrint(
                symbol="2330",
                timestamp=t0 + timedelta(minutes=minute, seconds=sec),
                price=p,
                size=size,
                volume=size,
                bid=p - Decimal("0.5") if buy else p,
                ask=p if buy else p + Decimal("0.5"),
            )
        )

    # 09:00..09:04 impulse up from 101 to 108 with thin volume around 103..105.5
    add(0, 10, "101", 20)
    add(0, 20, "102", 20)
    add(1, 10, "102", 20)
    add(2, 10, "102", 2)
    add(2, 20, "104.5", 2)
    add(3, 10, "106", 25)
    add(4, 20, "108", 25)

    # 09:05 rolls over 09:00 5m bar -> OUT_OF_BALANCE. Quiet prints build >= 30 samples
    # with non-zero MAD so log-MAD modified Z-score activates cleanly.
    for i in range(25):
        add(5, i + 1, "108", 10 if i % 2 == 0 else 12, buy=True)

    # 09:06 pullback into LVN 105.5 with sell aggressor -> LVN_ALERT + negative retest delta
    add(6, 5, "105.5", 15, buy=False)
    add(6, 15, "105.5", 15, buy=False)

    # 09:07 pro-trend outlier big trade + full-body bullish confirmation bar (105.5 -> 107)
    add(7, 5, "105.5", 10, buy=False)
    add(7, 20, "107", 5000, buy=True)

    # 09:08 rollover print emits 09:07 1m bar -> ENTRY_TRIGGER @ 107 (opens LONG, stays open)
    add(8, 1, "107.5", 10, buy=True)
    return prints


async def test_run_serve_once_full_day_wall_clock_eod_flatten_and_summary(
    tmp_path: Path,
) -> None:
    from stockpulse.scheduler import run_serve

    day = date(2026, 1, 5)  # Monday trading day
    clock = _FakeClock(datetime(2026, 1, 5, 8, 40, tzinfo=TAIPEI_TZ))
    rest = _FakeRest(_meta_2330(), {"2330": _prior_5m_bars("2330", date(2026, 1, 2))})
    stream = _FakeStream(
        prints_by_call=[_trigger_prints_for_day(day)],
        clock=clock,
        hold_open_after_prints=True,
    )
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        summaries = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=clock,
            sleep=clock.sleep,
        )
        trades = journal.list_trades(mode="LIVE")

    assert len(summaries) == 1
    assert summaries[0].trade_date == day
    assert summaries[0].completed_session is True
    # Wall-clock 13:15 timer MUST flatten the open position even with zero ticks after 09:22!
    assert len(trades) == 1
    assert trades[0].exit_reason == "EOD_FLATTEN"
    assert trades[0].exit_time >= datetime(2026, 1, 5, 13, 15, tzinfo=TAIPEI_TZ)

    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert any("盤前就緒" in t for t in titles)
    assert any("EOD_FLATTEN" in t for t in titles)
    assert any("盤後摘要" in t for t in titles)
    assert clock.now >= datetime(2026, 1, 5, 13, 31, tzinfo=TAIPEI_TZ)


async def test_run_serve_eod_summary_filters_journal_rows_to_trade_date(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stockpulse.scheduler import run_serve

    day = date(2026, 1, 5)  # Monday trading day
    prev = date(2026, 1, 2)  # prior trading day rows must not leak into the summary
    clock = _FakeClock(datetime(2026, 1, 5, 8, 40, tzinfo=TAIPEI_TZ))
    rest = _FakeRest(_meta_2330(), {"2330": _prior_5m_bars("2330", date(2026, 1, 2))})
    stream = _FakeStream(
        prints_by_call=[_trigger_prints_for_day(day)],
        clock=clock,
        hold_open_after_prints=True,
    )
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.record_trade(
            JournalTradeRecord(
                trade_date=prev,
                symbol="2317",
                side=TradeSide.LONG,
                mode="LIVE",
                entry_time=datetime(prev.year, prev.month, prev.day, 9, 10, tzinfo=TAIPEI_TZ),
                exit_time=datetime(prev.year, prev.month, prev.day, 9, 30, tzinfo=TAIPEI_TZ),
                entry_price=Decimal("100"),
                exit_price=Decimal("102"),
                stop_price=Decimal("99"),
                shares=1000,
                gross_pnl=Decimal("2000"),
                fees_and_tax=Decimal("200"),
                net_pnl=Decimal("77777"),
            )
        )
        journal.record_signal_event(
            timestamp=datetime(prev.year, prev.month, prev.day, 9, 31, tzinfo=TAIPEI_TZ),
            symbol="2317",
            event_type="PREV_DAY_MARKER",
        )
        trade_query_dates: list[date | None] = []
        event_query_dates: list[date | None] = []
        orig_list_trades = journal.list_trades
        orig_list_events = journal.list_signal_events

        def spy_list_trades(
            days: int | None = None,
            mode: str | None = None,
            trade_date: date | None = None,
        ) -> list[JournalTradeRecord]:
            trade_query_dates.append(trade_date)
            return orig_list_trades(days=days, mode=mode, trade_date=trade_date)

        def spy_list_events(
            symbol: str | None = None,
            event_type: str | None = None,
            trade_date: date | None = None,
        ) -> list[dict[str, Any]]:
            event_query_dates.append(trade_date)
            return orig_list_events(symbol=symbol, event_type=event_type, trade_date=trade_date)

        monkeypatch.setattr(journal, "list_trades", spy_list_trades)
        monkeypatch.setattr(journal, "list_signal_events", spy_list_events)

        summaries = await run_serve(
            ["2330"],
            settings=AppSettings(
                account_equity=Decimal("1000000"),
                data_dir=tmp_path,
            ),
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(summaries) == 1
    assert trade_query_dates == [day]
    assert event_query_dates == [day]
    eod_payloads = [p for p in notifier.sent if "平倉筆數" in str(p)]
    assert len(eod_payloads) == 1
    eod_text = str(eod_payloads[0])
    assert "77777" not in eod_text
    assert "PREV_DAY_MARKER" not in eod_text
    # Only the single 2026-01-05 EOD_FLATTEN trade counts toward the day summary
    assert "1 筆" in eod_text


async def test_run_serve_once_skips_non_trading_day_and_after_close(tmp_path: Path) -> None:
    from stockpulse.scheduler import run_serve

    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    rest = _FakeRest(_meta_2330(), {})
    stream = _FakeStream(prints_by_call=[])
    notifier = _RecordingNotifier()

    # Sunday
    sunday_clock = _FakeClock(datetime(2026, 1, 4, 9, 30, tzinfo=TAIPEI_TZ))
    with IntradayJournal(tmp_path / "journal.db") as journal:
        res_sun = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=sunday_clock,
            sleep=sunday_clock.sleep,
        )
    assert res_sun == []
    assert rest.meta_calls == 0
    assert stream.connect_calls == 0
    assert notifier.sent == []

    # After close on trading day
    after_clock = _FakeClock(datetime(2026, 1, 5, 14, 0, tzinfo=TAIPEI_TZ))
    with IntradayJournal(tmp_path / "journal.db") as journal:
        res_after = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=after_clock,
            sleep=after_clock.sleep,
        )
    assert res_after == []
    assert stream.connect_calls == 0
    assert notifier.sent == []


async def test_run_serve_continuous_skips_weekend_and_runs_two_trading_days(
    tmp_path: Path,
) -> None:
    from stockpulse.scheduler import run_serve

    clock = _FakeClock(datetime(2026, 1, 2, 14, 0, tzinfo=TAIPEI_TZ))  # Friday after close
    rest = _FakeRest(
        _meta_2330(),
        {
            "2330": (
                _prior_5m_bars("2330", date(2026, 1, 2))
                + _prior_5m_bars("2330", date(2026, 1, 5))
            )
        },
    )
    stream = _FakeStream(
        prints_by_call=[[], []],
        clock=clock,
        hold_open_after_prints=True,
    )
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        summaries = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=False,
            max_sessions=2,
            clock=clock,
            sleep=clock.sleep,
        )

    assert [s.trade_date for s in summaries] == [date(2026, 1, 5), date(2026, 1, 6)]
    assert all(s.completed_session for s in summaries)
    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert sum("盤前就緒" in t for t in titles) == 2
    assert sum("盤後摘要" in t for t in titles) == 2


async def test_run_serve_mid_session_resume_restores_journal_and_marks_resumed(
    tmp_path: Path,
) -> None:
    from stockpulse.scheduler import run_serve

    day = date(2026, 1, 5)
    clock = _FakeClock(datetime(2026, 1, 5, 10, 15, tzinfo=TAIPEI_TZ))
    rest = _FakeRest(_meta_2330(), {"2330": _prior_5m_bars("2330", date(2026, 1, 2))})
    stream = _FakeStream(prints_by_call=[[]], clock=clock, hold_open_after_prints=True)
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_daily_session(
            DailySessionRiskState(
                trade_date=day,
                starting_equity=Decimal("1000000"),
                realized_pnl=Decimal("-5000"),
                trades_closed=1,
            )
        )
        summaries = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(summaries) == 1
    assert summaries[0].net_pnl == Decimal("-5000")
    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert any("盤中恢復監控" in t for t in titles)


async def test_run_serve_recovers_from_stream_error_and_bootstrap_failure_with_alerts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.scheduler import run_serve

    clock = _FakeClock(datetime(2026, 1, 5, 8, 50, tzinfo=TAIPEI_TZ))
    rest = _FakeRest(
        _meta_2330(),
        {"2330": _prior_5m_bars("2330", date(2026, 1, 2))},
        fail_first_n=1,
    )
    secret_token = "SuperSecretApiKey12345"
    stream = _FakeStream(
        prints_by_call=[ConnectionError(f"ws dropped token={secret_token}"), []],
        clock=clock,
        hold_open_after_prints=True,
    )
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with (
        caplog.at_level(logging.WARNING),
        IntradayJournal(tmp_path / "journal.db") as journal,
    ):
        summaries = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(summaries) == 1
    assert summaries[0].completed_session is True
    assert stream.connect_calls == 2
    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert any("系統告警" in t and "初始化" in t for t in titles)
    assert any("系統告警" in t and "串流" in t for t in titles)
    assert any("盤前就緒" in t for t in titles)
    assert any("盤後摘要" in t for t in titles)
    assert all(secret_token not in str(p) for p in notifier.sent)
    assert any("status=DEGRADED" in rec.message for rec in caplog.records)


async def test_run_serve_alerts_and_reconnects_on_premature_clean_stream_close(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from stockpulse.scheduler import run_serve

    clock = _FakeClock(datetime(2026, 1, 5, 9, 10, tzinfo=TAIPEI_TZ))
    rest = _FakeRest(_meta_2330(), {"2330": _prior_5m_bars("2330", date(2026, 1, 2))})

    class _PrematureThenHoldStream(_FakeStream):
        async def stream_trades(self, symbols, *, max_reconnects: int = 3):
            self.validate_symbols(symbols)
            idx = self.connect_calls
            self.connect_calls += 1
            if idx == 0:
                return
                yield  # pragma: no cover
            await asyncio.Future()

    stream = _PrematureThenHoldStream(prints_by_call=[], clock=clock)
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with (
        caplog.at_level(logging.WARNING),
        IntradayJournal(tmp_path / "journal.db") as journal,
    ):
        summaries = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(summaries) == 1
    assert summaries[0].completed_session is True
    assert stream.connect_calls == 2
    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert any("系統告警" in t and "提前結束" in t for t in titles)
    assert any("premature_stream_eof" in rec.message for rec in caplog.records)


async def test_run_serve_graceful_stop_does_not_emit_fake_eod_summary(tmp_path: Path) -> None:
    from stockpulse.scheduler import run_serve

    clock = _FakeClock(datetime(2026, 1, 5, 9, 5, tzinfo=TAIPEI_TZ))
    rest = _FakeRest(_meta_2330(), {"2330": _prior_5m_bars("2330", date(2026, 1, 2))})
    stream = _FakeStream(prints_by_call=[[]], clock=clock, hold_open_after_prints=True)
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()
    stop_event = asyncio.Event()

    async def stop_during_sleep(seconds: float) -> None:
        stop_event.set()
        await asyncio.sleep(0)

    with IntradayJournal(tmp_path / "journal.db") as journal:
        summaries = await run_serve(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            stop_event=stop_event,
            clock=clock,
            sleep=stop_during_sleep,
        )

    assert len(summaries) == 1
    assert summaries[0].completed_session is False
    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert not any("盤後摘要" in t for t in titles)


async def test_run_serve_rejects_over_five_symbols_before_sleeping(tmp_path: Path) -> None:
    from stockpulse.scheduler import run_serve

    clock = _FakeClock(datetime(2026, 1, 4, 10, 0, tzinfo=TAIPEI_TZ))
    rest = _FakeRest({}, {})
    stream = _FakeStream(prints_by_call=[])
    settings = AppSettings(
        account_equity=Decimal("1000000"),
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with (
        IntradayJournal(tmp_path / "journal.db") as journal,
        pytest.raises(ValueError, match="at most 5|max 5"),
    ):
        await run_serve(
            ["2330", "2317", "2454", "2308", "2382", "2881"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            clock=clock,
            sleep=clock.sleep,
        )
    assert clock.sleep_calls == []


def test_cli_serve_validation_and_once_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.cli import app
    from stockpulse.scheduler import SessionSummary

    runner = CliRunner()
    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "")
    over = runner.invoke(app, ["serve", "2330", "2317", "2454", "2308", "2382", "2881"])
    assert over.exit_code != 0
    assert "at most 5" in over.output

    missing_key = runner.invoke(app, ["serve", "2330"])
    assert missing_key.exit_code != 0
    assert "STOCKPULSE_FUGLE_API_KEY" in missing_key.output

    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "test-key")
    monkeypatch.setenv("STOCKPULSE_DISCORD_WEBHOOK_URL", "")
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))

    captured: dict[str, Any] = {}

    async def _fake_run_serve(symbols, **kwargs):
        captured["symbols"] = list(symbols)
        captured["once"] = kwargs["once"]
        captured["dry_run"] = kwargs["dry_run"]
        captured["aggressive_profit_roll"] = kwargs["aggressive_profit_roll"]
        return [
            SessionSummary(
                trade_date=date(2026, 1, 5),
                bootstrapped_symbols=["2330"],
                degraded_symbols=[],
                trades_closed=0,
                net_pnl=Decimal("0"),
                halted=False,
                completed_session=True,
            )
        ]

    monkeypatch.setattr("stockpulse.cli.run_serve", _fake_run_serve)
    res = runner.invoke(app, ["serve", "2330", "--once", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert captured == {
        "symbols": ["2330"],
        "once": True,
        "dry_run": True,
        "aggressive_profit_roll": False,
    }
    assert "Serve finished" in res.output


_SHARED_CALENDAR = TWSessionCalendar()


@given(
    day_offset=st.integers(min_value=0, max_value=729),
    minute_of_day=st.integers(min_value=0, max_value=1439),
    lead=st.integers(min_value=0, max_value=120),
    grace=st.integers(min_value=0, max_value=30),
    use_utc=st.booleans(),
)
@h_settings(max_examples=250)
def test_property_next_session_window_invariants(
    day_offset: int,
    minute_of_day: int,
    lead: int,
    grace: int,
    use_utc: bool,
) -> None:
    base_day = date(2025, 1, 1) + timedelta(days=day_offset)
    local_ts = datetime.combine(base_day, time(0, 0), tzinfo=TAIPEI_TZ) + timedelta(
        minutes=minute_of_day
    )
    query_ts = local_ts.astimezone(UTC) if use_utc else local_ts

    win = _SHARED_CALENDAR.next_session_window(
        query_ts,
        pre_market_lead_minutes=lead,
        post_close_grace_minutes=grace,
    )

    # 1. Always schedules on a valid XTAI trading day.
    assert _SHARED_CALENDAR.is_trading_day(win.trade_date)
    # 2. Strict lifecycle timestamp ordering & exact configured offsets.
    assert (
        win.pre_market_start
        <= win.market_open
        < win.eod_flatten_at
        < win.market_close
        <= win.session_end
    )
    assert win.market_open - win.pre_market_start == timedelta(minutes=lead)
    assert win.session_end - win.market_close == timedelta(minutes=grace)
    assert win.eod_flatten_at.time() == time(13, 15)
    # 3. Never returns an already-expired session window.
    assert local_ts < win.session_end
    # 4. Minimality: no valid trading session skipped before win.trade_date.
    if _SHARED_CALENDAR.is_trading_day(local_ts.date()):
        today_win = _SHARED_CALENDAR.session_window(
            local_ts.date(),
            pre_market_lead_minutes=lead,
            post_close_grace_minutes=grace,
        )
        if local_ts < today_win.session_end:
            assert win == today_win
        else:
            assert win.trade_date == _SHARED_CALENDAR.next_trading_day(local_ts.date())
    else:
        assert win.trade_date == _SHARED_CALENDAR.next_trading_day(local_ts.date())
    # 5. Idempotence at start & rollover at exact session_end.
    assert (
        _SHARED_CALENDAR.next_session_window(
            win.pre_market_start,
            pre_market_lead_minutes=lead,
            post_close_grace_minutes=grace,
        )
        == win
    )
    after_end = _SHARED_CALENDAR.next_session_window(
        win.session_end,
        pre_market_lead_minutes=lead,
        post_close_grace_minutes=grace,
    )
    assert after_end.trade_date == _SHARED_CALENDAR.next_trading_day(win.trade_date)


async def test_run_serve_auto_select_symbols_screens_daily_and_excludes_unaffordable(
    tmp_path: Path,
) -> None:
    from stockpulse.scheduler import run_serve

    day_prior = date(2026, 1, 2)
    day_live = date(2026, 1, 5)
    clock = _FakeClock(datetime(2026, 1, 5, 8, 50, tzinfo=TAIPEI_TZ))

    metas = {
        "2330": TickerMeta(
            symbol="2330",
            name="台積電",
            reference_price=Decimal("1050"),
            limit_up_price=Decimal("1155"),
            limit_down_price=Decimal("945"),
            board_lot=1000,
            can_day_trade=True,
        ),
        "2303": TickerMeta(
            symbol="2303",
            name="聯電",
            reference_price=Decimal("60"),
            limit_up_price=Decimal("66"),
            limit_down_price=Decimal("54"),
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
        "2330": _prior_5m_bars("2330", day_prior, center="1050"),
        "2303": _prior_5m_bars("2303", day_prior, center="60"),
        "2618": _prior_5m_bars("2618", day_prior, center="40"),
    }
    rest = _FakeRest(metas, bars_5m)
    stream = _FakeStream(
        prints_by_call=[[]],
        clock=clock,
        hold_open_after_prints=True,
    )
    settings = AppSettings(
        account_equity=Decimal("100000"),
        allow_short=True,
        enforce_cash_cap=True,
        auto_select_symbols=True,
        fugle_ws_max_symbols=2,
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        summaries = await run_serve(
            ["2303"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            auto_select_symbols=True,
            candidate_symbols=["2330", "2303", "2618"],
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(summaries) == 1
    assert summaries[0].trade_date == day_live
    assert summaries[0].bootstrapped_symbols == ["2303", "2618"]
    assert "2330" not in summaries[0].bootstrapped_symbols


async def test_run_serve_auto_select_uses_restarted_journal_equity(
    tmp_path: Path,
) -> None:
    from stockpulse.risk.engine import DailySessionRiskState
    from stockpulse.scheduler import run_serve

    day_prior = date(2026, 1, 2)
    day_live = date(2026, 1, 5)
    clock = _FakeClock(datetime(2026, 1, 5, 8, 50, tzinfo=TAIPEI_TZ))

    metas = {
        "2303": TickerMeta(
            symbol="2303",
            name="聯電",
            reference_price=Decimal("85"),
            limit_up_price=Decimal("93.5"),
            limit_down_price=Decimal("76.5"),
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
        "2303": _prior_5m_bars("2303", day_prior, center="85"),
        "2618": _prior_5m_bars("2618", day_prior, center="40"),
    }
    rest = _FakeRest(metas, bars_5m)
    stream = _FakeStream(prints_by_call=[[]], clock=clock, hold_open_after_prints=True)
    settings = AppSettings(
        account_equity=Decimal("100000"),
        allow_short=True,
        enforce_cash_cap=True,
        auto_select_symbols=True,
        fugle_ws_max_symbols=2,
        data_dir=tmp_path,
    )
    notifier = _RecordingNotifier()

    # Seed same-day session with starting_equity=60,000 so 2303 (85k) is unaffordable.
    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_daily_session(
            DailySessionRiskState(
                trade_date=day_live,
                starting_equity=Decimal("60000"),
                realized_pnl=Decimal("0"),
            )
        )
        summaries = await run_serve(
            ["2303"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            journal=journal,
            notifier=notifier,
            once=True,
            auto_select_symbols=True,
            candidate_symbols=["2303", "2618"],
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(summaries) == 1
    assert summaries[0].bootstrapped_symbols == ["2618"]






class _FakeJournal:
    def __init__(self) -> None:
        self.session_upserts = 0
        self.trades_recorded = 0
        self.signal_events = 0

    def upsert_daily_session(self, state) -> None:
        self.session_upserts += 1

    def record_trade(self, trade) -> None:
        self.trades_recorded += 1

    def record_signal_event(self, **kwargs) -> None:
        self.signal_events += 1


class _FakeRiskEngine:
    def __init__(self, state) -> None:
        self.state = state


class _FakeEngine:
    def __init__(self, trade_events: list) -> None:
        self._trade_events = list(trade_events)
        self.seen_bars: list = []

    def on_trade(self, trade) -> list:
        return list(self._trade_events)

    def on_1m_bar(self, bar) -> list:
        self.seen_bars.append(bar)
        return []

    def on_5m_bar(self, bar) -> list:
        self.seen_bars.append(bar)
        return []


class _EmptyAggregator:
    def ingest(self, trade) -> list:
        return []


def _sample_trade_event(symbol: str = "2330") -> SignalEvent:
    return SignalEvent(
        timestamp=datetime(2026, 1, 5, 9, 30, tzinfo=TAIPEI_TZ),
        symbol=symbol,
        event_type=SignalEventType.STOP_LOSS,
        side=TradeSide.LONG,
        price=Decimal("990"),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        reason="test_stop",
    )


def _make_live_ctx(
    tmp_path: Path,
    *,
    risk_state,
    journal,
    notifier,
    engines: dict | None = None,
) -> _LiveSessionContext:
    meta = TickerMeta(
        symbol="2330",
        reference_price=Decimal("1000"),
        limit_up_price=Decimal("1100"),
        limit_down_price=Decimal("900"),
    )
    return _LiveSessionContext(
        meta_by_symbol={"2330": meta},
        engines=cast(
            "dict[str, SymbolAuctionEngine]",
            engines if engines is not None else {"2330": _FakeEngine([])},
        ),
        open_trades={},
        emitted_events=[],
        risk_engine=cast("IntradayRiskEngine", _FakeRiskEngine(risk_state)),
        journal=journal,
        notifier=notifier,
        settings=AppSettings(account_equity=Decimal("1000000"), data_dir=tmp_path),
    )


async def test_process_live_events_dispatches_via_ctx_and_flags_halt(
    monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace

    from stockpulse import runner as runner_mod
    from stockpulse.runner import _process_live_events

    def fake_apply(event, **kwargs):
        return SimpleNamespace(
            opened=False,
            open_trade=None,
            closed_trade=SimpleNamespace(net_pnl=Decimal("-20500")),
            sizing=None,
        )

    monkeypatch.setattr(runner_mod, "apply_intraday_position_event", fake_apply)

    risk_state = DailySessionRiskState(
        trade_date=date(2026, 1, 5),
        starting_equity=Decimal("1000000"),
        realized_pnl=Decimal("-20500"),
        halted=True,
        halt_reason="DAILY_LOSS_HALT",
    )
    journal = _FakeJournal()
    notifier = _RecordingNotifier()
    ctx = _make_live_ctx(tmp_path, risk_state=risk_state, journal=journal, notifier=notifier)

    event = _sample_trade_event()
    await _process_live_events([event], ctx)

    assert ctx.emitted_events == [event]
    assert ctx.halted_notified is True
    assert journal.trades_recorded == 1
    assert journal.session_upserts == 1
    assert journal.signal_events == 1
    assert len(notifier.sent) == 2  # halt embed + signal embed

    # A second halted close must not re-notify the halt.
    await _process_live_events([_sample_trade_event()], ctx)
    assert len(ctx.emitted_events) == 2
    assert ctx.halted_notified is True
    assert len(notifier.sent) == 3  # only the signal embed


async def test_process_live_trade_step_routes_events_through_ctx(
    monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace

    from stockpulse import runner as runner_mod
    from stockpulse.runner import _process_live_trade_step

    applied: list[SignalEvent] = []

    def fake_apply(event, **kwargs):
        applied.append(event)
        return SimpleNamespace(
            opened=True,
            open_trade=None,
            closed_trade=None,
            sizing=None,
        )

    monkeypatch.setattr(runner_mod, "apply_intraday_position_event", fake_apply)

    risk_state = DailySessionRiskState(
        trade_date=date(2026, 1, 5),
        starting_equity=Decimal("1000000"),
        realized_pnl=Decimal("0"),
        halted=False,
    )
    journal = _FakeJournal()
    notifier = _RecordingNotifier()
    event = _sample_trade_event()
    engine = _FakeEngine([event])
    ctx = _make_live_ctx(
        tmp_path,
        risk_state=risk_state,
        journal=journal,
        notifier=notifier,
        engines={"2330": engine},
    )

    trade = TradePrint(
        symbol="2330",
        timestamp=datetime(2026, 1, 5, 9, 31, tzinfo=TAIPEI_TZ),
        price=Decimal("1005"),
        size=5,
        volume=5,
    )
    aggregator = cast("LocalBarAggregator", _EmptyAggregator())
    await _process_live_trade_step(trade, aggregator=aggregator, ctx=ctx)

    assert ctx.emitted_events == [event]
    assert applied == [event]
    assert ctx.halted_notified is False
    assert journal.session_upserts == 1
    assert len(notifier.sent) == 1

    # Unknown symbols are a no-op and leave the context untouched.
    ctx.engines = {}
    aggregator = cast("LocalBarAggregator", _EmptyAggregator())
    await _process_live_trade_step(trade, aggregator=aggregator, ctx=ctx)
    assert ctx.emitted_events == [event]
    assert len(applied) == 1

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from stockpulse.backtest import BacktestRunner
from stockpulse.config import AppSettings, StrategyMode
from stockpulse.engine.volume_profile import (
    PRIOR_POC_LOOKBACK_DAYS,
    compute_untouched_prior_pocs,
)
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, TickerMeta
from stockpulse.runner import bootstrap_watch_session, run_scan


def _bar(
    symbol: str,
    ts: datetime,
    tf: int,
    open_: str,
    high: str,
    low: str,
    close: str,
    volume: int,
) -> CandleBar:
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


def _make_day_5m_bars(
    symbol: str,
    day: date,
    *,
    poc_price: str,
    low_price: str,
    high_price: str,
) -> list[CandleBar]:
    """Build 5m bars for one session with a clear Volume Profile POC and session range."""
    t0 = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ)
    return [
        _bar(symbol, t0, 5, low_price, high_price, low_price, poc_price, 100),
        _bar(
            symbol,
            t0 + timedelta(minutes=5),
            5,
            poc_price,
            poc_price,
            poc_price,
            poc_price,
            500,
        ),
    ]


class _RecordingRestClient:
    """Fake REST client recording historical candle queries by (symbol, start, end, tf)."""

    def __init__(
        self,
        meta: dict[str, TickerMeta],
        bars_5m: dict[str, list[CandleBar]],
        bars_1m: dict[str, list[CandleBar]] | None = None,
    ) -> None:
        self._meta = meta
        self._bars_5m = bars_5m
        self._bars_1m = bars_1m or {}
        self.historical_calls: list[tuple[str, date, date, int]] = []

    def fetch_ticker_meta(self, symbol: str) -> TickerMeta:
        return self._meta[symbol]

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]:
        self.historical_calls.append((symbol, start, end, timeframe))
        source = self._bars_5m.get(symbol, []) if timeframe == 5 else self._bars_1m.get(symbol, [])
        return [b for b in source if start <= b.timestamp.astimezone(TAIPEI_TZ).date() <= end]

    def fetch_intraday_candles(self, symbol: str, timeframe: int = 5) -> list[CandleBar]:
        return []

    def fetch_intraday_trades(self, symbol: str, *, limit: int = 500) -> list:
        return []


def _meta(symbol: str, ref: str = "100") -> TickerMeta:
    r = Decimal(ref)
    return TickerMeta(
        symbol=symbol,
        name=f"TEST-{symbol}",
        reference_price=r,
        limit_up_price=r * Decimal("1.1"),
        limit_down_price=r * Decimal("0.9"),
        board_lot=1000,
        can_day_trade=True,
    )


def test_compute_untouched_prior_pocs_respects_window_and_drops_touched() -> None:
    """Untouched POCs strictly track the ordered prior window and drop touched earlier POCs."""
    assert PRIOR_POC_LOOKBACK_DAYS == 5

    cal = TWSessionCalendar()
    session_day = date(2026, 1, 12)
    prior_days = cal.previous_n_trading_days(session_day, PRIOR_POC_LOOKBACK_DAYS)
    older_day = cal.previous_trading_day(prior_days[0])

    bars_by_day = {
        # Older than 5-trading-day lookback: must NOT leak into prior_pocs.
        older_day: _make_day_5m_bars(
            "2330", older_day, poc_price="140", low_price="139", high_price="141"
        ),
        # Day -5: POC 120, untouched by subsequent days.
        prior_days[0]: _make_day_5m_bars(
            "2330", prior_days[0], poc_price="120", low_price="119", high_price="121"
        ),
        # Day -4: POC 110, will be touched by Day -3 (108..112).
        prior_days[1]: _make_day_5m_bars(
            "2330", prior_days[1], poc_price="110", low_price="109", high_price="111"
        ),
        # Day -3: POC 109, touches Day -4's POC 110.
        prior_days[2]: _make_day_5m_bars(
            "2330", prior_days[2], poc_price="109", low_price="108", high_price="112"
        ),
        # Day -2: POC 105, untouched.
        prior_days[3]: _make_day_5m_bars(
            "2330", prior_days[3], poc_price="105", low_price="104", high_price="106"
        ),
        # Day -1: POC 100, always included as the latest prior session's POC.
        prior_days[4]: _make_day_5m_bars(
            "2330", prior_days[4], poc_price="100", low_price="99", high_price="101"
        ),
    }

    pocs = compute_untouched_prior_pocs(bars_by_day, prior_days)
    assert pocs == [Decimal("100"), Decimal("105"), Decimal("109"), Decimal("120")]


def test_scan_watch_and_backtest_use_unified_5_day_prior_poc_lookback(tmp_path: Path) -> None:
    """scan, watch bootstrap, and intraday backtest all query the exact 5-day prior POC window."""
    cal = TWSessionCalendar()
    session_day = date(2026, 1, 12)
    prior_days = cal.previous_n_trading_days(session_day, PRIOR_POC_LOOKBACK_DAYS)
    expected_start = prior_days[0]
    expected_prev = prior_days[-1]

    bars_5m = {
        "2330": (
            _make_day_5m_bars(
                "2330", prior_days[0], poc_price="118", low_price="117", high_price="119"
            )
            + _make_day_5m_bars(
                "2330", prior_days[-1], poc_price="100", low_price="99", high_price="101"
            )
        )
    }
    settings = AppSettings(
        strategy_mode=StrategyMode.INTRADAY,
        account_equity=Decimal("1000000"),
        allow_short=True,
        allow_odd_lot=False,
        data_dir=tmp_path,
    )

    # 1) run_scan must fetch the 5-trading-day lookback window (not 1 day).
    scan_rest = _RecordingRestClient({"2330": _meta("2330")}, bars_5m)
    rows = run_scan(
        ["2330"],
        settings=settings,
        rest_client=scan_rest,
        calendar=cal,
        as_of_date=session_day,
    )
    assert len(rows) == 1
    assert rows[0].degraded_reason is None
    assert scan_rest.historical_calls == [("2330", expected_start, expected_prev, 5)]

    # 2) bootstrap_watch_session uses the identical 5-trading-day window & untouched POCs.
    watch_rest = _RecordingRestClient({"2330": _meta("2330")}, bars_5m)
    boot = bootstrap_watch_session(
        ["2330"],
        session_date=session_day,
        settings=settings,
        rest_client=watch_rest,
        calendar=cal,
    )
    assert watch_rest.historical_calls == [("2330", expected_start, expected_prev, 5)]
    assert boot.engines["2330"].prior_pocs == [Decimal("100"), Decimal("118")]

    # 3) BacktestRunner.run fetches 5m warmup from the exact same 5-trading-day start.
    bt_rest = _RecordingRestClient({"2330": _meta("2330")}, bars_5m)
    BacktestRunner(bt_rest, cal, settings).run("2330", session_day, session_day)
    bt_5m_calls = [c for c in bt_rest.historical_calls if c[3] == 5]
    assert bt_5m_calls == [("2330", expected_start, session_day, 5)]

    # 4) BacktestRunner.run_dynamic fetches 5m warmup from the exact same 5-trading-day start.
    dyn_rest = _RecordingRestClient({"2330": _meta("2330")}, bars_5m)
    BacktestRunner(dyn_rest, cal, settings).run_dynamic(
        ["2330"], session_day, session_day, max_symbols=1
    )
    dyn_5m_calls = [c for c in dyn_rest.historical_calls if c[3] == 5]
    assert dyn_5m_calls == [("2330", expected_start, session_day, 5)]


def test_shared_intraday_lifecycle_entry_be_and_exit() -> None:
    """Shared intraday lifecycle helper transitions ENTRY_TRIGGER -> MOVE_TO_BE -> EXIT."""
    from stockpulse.engine.lifecycle import (
        INTRADAY_EXIT_EVENTS,
        OpenIntradayTrade,
        apply_intraday_position_event,
    )
    from stockpulse.engine.state_machine import (
        EngineState,
        SignalEvent,
        SignalEventType,
        SymbolAuctionEngine,
    )
    from stockpulse.engine.volume_profile import VolumeProfile
    from stockpulse.market.models import OrderflowMode, TradeSide
    from stockpulse.risk.engine import IntradayRiskEngine

    assert SignalEventType.STOP_LOSS in INTRADAY_EXIT_EVENTS
    assert SignalEventType.EOD_FLATTEN in INTRADAY_EXIT_EVENTS

    day = date(2026, 1, 12)
    t_entry = datetime(2026, 1, 12, 9, 30, tzinfo=TAIPEI_TZ)
    t_be = datetime(2026, 1, 12, 9, 45, tzinfo=TAIPEI_TZ)
    t_exit = datetime(2026, 1, 12, 10, 15, tzinfo=TAIPEI_TZ)

    prior = VolumeProfile(
        poc=Decimal("100"),
        vah=Decimal("102"),
        val=Decimal("98"),
        total_volume=1000,
        bins={Decimal("98"): 200, Decimal("100"): 600, Decimal("102"): 200},
    )
    engine = SymbolAuctionEngine(
        "2303", prior, prior_pocs=[Decimal("100"), Decimal("112")]
    )
    risk = IntradayRiskEngine(Decimal("1000000"), day)
    settings = AppSettings(
        strategy_mode=StrategyMode.INTRADAY,
        account_equity=Decimal("1000000"),
        allow_odd_lot=False,
    )

    entry_ev = SignalEvent(
        timestamp=t_entry,
        symbol="2303",
        event_type=SignalEventType.ENTRY_TRIGGER,
        side=TradeSide.LONG,
        price=Decimal("106"),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        stop_price=Decimal("104"),
        target_poc=Decimal("112"),
        retest_extreme=Decimal("108"),
    )
    step1 = apply_intraday_position_event(
        entry_ev,
        open_trade=None,
        engine=engine,
        risk_engine=risk,
        board_lot=1000,
        settings=settings,
        mode="LIVE",
    )
    assert step1.opened is True
    assert isinstance(step1.open_trade, OpenIntradayTrade)
    assert step1.sizing is not None and step1.sizing.approved is True
    assert engine.state == EngineState.IN_POSITION_LONG
    assert risk.open_risk_total == step1.open_trade.max_loss

    be_ev = SignalEvent(
        timestamp=t_be,
        symbol="2303",
        event_type=SignalEventType.MOVE_TO_BE,
        side=TradeSide.LONG,
        price=Decimal("109"),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        stop_price=step1.open_trade.cost_adjusted_be,
    )
    step2 = apply_intraday_position_event(
        be_ev,
        open_trade=step1.open_trade,
        engine=engine,
        risk_engine=risk,
        board_lot=1000,
        settings=settings,
        mode="LIVE",
    )
    assert step2.open_trade is step1.open_trade
    assert engine.position is not None
    assert engine.position.moved_to_be is True
    assert engine.position.stop_price == step1.open_trade.cost_adjusted_be

    exit_ev = SignalEvent(
        timestamp=t_exit,
        symbol="2303",
        event_type=SignalEventType.TAKE_PROFIT_POC,
        side=TradeSide.LONG,
        price=Decimal("112"),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        stop_price=step1.open_trade.cost_adjusted_be,
        target_poc=Decimal("112"),
    )
    step3 = apply_intraday_position_event(
        exit_ev,
        open_trade=step2.open_trade,
        engine=engine,
        risk_engine=risk,
        board_lot=1000,
        settings=settings,
        mode="LIVE",
    )
    assert step3.open_trade is None
    assert step3.closed_trade is not None
    assert step3.closed_trade.mode == "LIVE"
    assert step3.closed_trade.exit_reason == "TAKE_PROFIT_POC"
    assert step3.closed_trade.net_pnl > Decimal("0")
    assert engine.state == EngineState.BALANCED
    assert risk.open_risk_total == Decimal("0")
    assert risk.state.realized_pnl == step3.closed_trade.net_pnl


async def test_run_watch_mid_process_day_rollover_rebuilds_session_closed_engines(
    tmp_path: Path,
) -> None:
    """Long-lived intraday run_watch rebuilds SESSION_CLOSED engines on trading-date rollover."""
    from stockpulse.engine.state_machine import SignalEventType
    from stockpulse.journal.store import IntradayJournal
    from stockpulse.market.models import TradePrint
    from stockpulse.notify.discord import DiscordNotifier
    from stockpulse.risk.engine import IntradayRiskEngine
    from stockpulse.runner import run_watch

    cal = TWSessionCalendar()
    day0 = date(2026, 1, 2)
    day1 = date(2026, 1, 5)
    day2 = date(2026, 1, 6)

    # Day 0 prior profile: VAL~99, POC=100, VAH~101.
    # Day 1 prior profile (used on Day 2): VAL~104, POC=105, VAH~106.
    bars_5m = {
        "2330": (
            _make_day_5m_bars("2330", day0, poc_price="100", low_price="99", high_price="101")
            + _make_day_5m_bars("2330", day1, poc_price="105", low_price="104", high_price="106")
        )
    }
    rest = _RecordingRestClient({"2330": _meta("2330")}, bars_5m)

    def _tick(day: date, hour: int, minute: int, price: str, size: int, serial: int) -> TradePrint:
        p = Decimal(price)
        return TradePrint(
            symbol="2330",
            timestamp=datetime(day.year, day.month, day.day, hour, minute, tzinfo=TAIPEI_TZ),
            price=p,
            size=size,
            volume=size,
            bid=p - Decimal("0.5"),
            ask=p,
            serial=serial,
        )

    stream_ticks = [
        # Day 1: breakout above Day 0 VAH (101) with positive CVD -> OUT_OF_BALANCE on 09:05.
        _tick(day1, 9, 0, "103", 50, 1),
        _tick(day1, 9, 5, "103.5", 20, 2),
        # Day 1: >= 13:15 tick transitions Day 1 engine into SESSION_CLOSED.
        _tick(day1, 13, 15, "105", 10, 3),
        # Day 1 after 13:15: ignored while SESSION_CLOSED.
        _tick(day1, 13, 20, "106", 10, 4),
        # Day 2: rollover! Engine must be rebuilt fresh (BALANCED) with Day 1's profile (VAH=106).
        # 09:00..09:05 breakout above Day 1 VAH (106) -> fresh Day 2 OUT_OF_BALANCE.
        _tick(day2, 9, 0, "108", 60, 5),
        # Stale out-of-order Day 1 tick arriving after rollover must be ignored, not reset back.
        _tick(day1, 13, 25, "104", 10, 6),
        _tick(day2, 9, 5, "108.5", 20, 7),
    ]

    class _FakeStreamClient:
        def validate_symbols(self, symbols):
            return list(symbols)

        async def stream_trades(self, symbols, *, max_reconnects: int = 3):
            for t in stream_ticks:
                yield t

    settings = AppSettings(
        strategy_mode=StrategyMode.INTRADAY,
        account_equity=Decimal("1000000"),
        allow_short=True,
        allow_odd_lot=False,
        data_dir=tmp_path,
    )
    risk = IntradayRiskEngine(Decimal("1000000"), day1)
    notifier = DiscordNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        events = await run_watch(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=_FakeStreamClient(),
            calendar=cal,
            risk_engine=risk,
            journal=journal,
            notifier=notifier,
            dry_run=True,
            session_date=day1,
        )
        day2_session = journal.get_daily_session(day2)

    oob_events = [e for e in events if e.event_type == SignalEventType.OUT_OF_BALANCE]
    assert len(oob_events) == 2
    assert oob_events[0].timestamp.astimezone(TAIPEI_TZ).date() == day1
    assert oob_events[1].timestamp.astimezone(TAIPEI_TZ).date() == day2
    assert risk.state.trade_date == day2
    assert day2_session is not None
    assert day2_session.trade_date == day2


async def test_run_watch_rollover_flattens_lingering_open_trade_and_carries_equity(
    tmp_path: Path,
) -> None:
    """If Day 1 has an open trade and rolls to Day 2 without a >= 13:15 tick, settle EOD first."""
    from stockpulse.engine.state_machine import SignalEventType
    from stockpulse.journal.store import IntradayJournal
    from stockpulse.market.models import TradePrint
    from stockpulse.notify.discord import DiscordNotifier
    from stockpulse.risk.engine import IntradayRiskEngine
    from stockpulse.runner import run_watch

    cal = TWSessionCalendar()
    day0 = date(2026, 1, 2)
    day1 = date(2026, 1, 5)
    day2 = date(2026, 1, 6)

    bars_5m = {
        "2330": (
            _make_day_5m_bars("2330", day0, poc_price="100", low_price="99", high_price="101")
            + _make_day_5m_bars("2330", day1, poc_price="105", low_price="104", high_price="106")
        )
    }
    rest = _RecordingRestClient({"2330": _meta("2330")}, bars_5m)

    def _tick(
        day: date,
        hour: int,
        minute: int,
        second: int,
        price: str,
        size: int,
        serial: int,
        *,
        buy: bool,
    ) -> TradePrint:
        p = Decimal(price)
        return TradePrint(
            symbol="2330",
            timestamp=datetime(
                day.year, day.month, day.day, hour, minute, second, tzinfo=TAIPEI_TZ
            ),
            price=p,
            size=size,
            volume=size,
            bid=p if not buy else p - Decimal("0.5"),
            ask=p if buy else p + Decimal("0.5"),
            serial=serial,
        )

    # Day 1 sequence opens a LONG @ 107.0 (with LVN @ 105.5), then goes silent before 13:15.
    stream_ticks: list[TradePrint] = []
    serial = 1
    # 09:00..09:04 builds 5m breakout above VAH (101) with LVN @ 105.5 (104.5..107.5).
    for m, sec, px, sz in (
        (0, 5, "104.5", 40),
        (0, 20, "105.0", 40),
        (1, 5, "105.5", 2),  # LVN trough
        (2, 5, "106.0", 45),
        (3, 5, "106.5", 45),
        (4, 5, "107.0", 45),
    ):
        stream_ticks.append(_tick(day1, 9, m, sec, px, sz, serial, buy=True))
        serial += 1
    # Small baseline ticks so P99/MAD outlier stats are primed.
    for sec in range(10, 40):
        stream_ticks.append(_tick(day1, 9, 4, sec, "107.0", 2, serial, buy=True))
        serial += 1
    # 09:05 rollover emits 09:00 5m bar -> OUT_OF_BALANCE (LONG) with LVN 105.5 armed.
    stream_ticks.append(_tick(day1, 9, 5, 1, "107.5", 3, serial, buy=True))
    serial += 1
    # Pullback touches 105.5 -> LVN_ALERT, counter-trend selling, then outlier BUY @ 106.0.
    stream_ticks.append(_tick(day1, 9, 6, 1, "105.5", 10, serial, buy=False))
    serial += 1
    stream_ticks.append(_tick(day1, 9, 6, 10, "105.5", 10, serial, buy=False))
    serial += 1
    stream_ticks.append(_tick(day1, 9, 6, 30, "106.0", 500, serial, buy=True))
    serial += 1
    # 09:07 full-body confirmation candle (open=106.0, low=106.0, high=107.0, close=107.0).
    stream_ticks.append(_tick(day1, 9, 7, 1, "106.0", 5, serial, buy=True))
    serial += 1
    stream_ticks.append(_tick(day1, 9, 7, 50, "107.0", 5, serial, buy=True))
    serial += 1
    # 09:08 rollover closes 09:07 1m bar -> ENTRY_TRIGGER @ 107.0 (position opens).
    stream_ticks.append(_tick(day1, 9, 8, 1, "108.0", 5, serial, buy=True))
    serial += 1
    # Stream jumps straight to Day 2 09:00 with NO Day 1 >= 13:15 tick!
    stream_ticks.append(_tick(day2, 9, 0, 1, "108.0", 50, serial, buy=True))
    serial += 1
    stream_ticks.append(_tick(day2, 9, 5, 1, "108.5", 20, serial, buy=True))

    class _FakeStreamClient:
        def validate_symbols(self, symbols):
            return list(symbols)

        async def stream_trades(self, symbols, *, max_reconnects: int = 3):
            for t in stream_ticks:
                yield t

    settings = AppSettings(
        strategy_mode=StrategyMode.INTRADAY,
        account_equity=Decimal("1000000"),
        allow_short=True,
        allow_odd_lot=False,
        data_dir=tmp_path,
    )
    risk = IntradayRiskEngine(Decimal("1000000"), day1)
    notifier = DiscordNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        events = await run_watch(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=_FakeStreamClient(),
            calendar=cal,
            risk_engine=risk,
            journal=journal,
            notifier=notifier,
            dry_run=True,
            session_date=day1,
        )
        trades = journal.list_trades(mode="LIVE")
        day2_state = journal.get_daily_session(day2)

    assert any(e.event_type == SignalEventType.EOD_FLATTEN for e in events)
    assert len(trades) == 1
    assert trades[0].trade_date == day1
    assert trades[0].exit_reason == "EOD_FLATTEN"
    assert day2_state is not None
    assert day2_state.starting_equity == Decimal("1000000") + trades[0].net_pnl
    day2_oob = [
        e
        for e in events
        if e.event_type == SignalEventType.OUT_OF_BALANCE
        and e.timestamp.astimezone(TAIPEI_TZ).date() == day2
    ]
    assert len(day2_oob) == 1




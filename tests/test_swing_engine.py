from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from stockpulse.engine import (
    EngineState,
    SignalEventType,
    SwingAuctionEngine,
    VolumeProfile,
)
from stockpulse.market import (
    SESSION_MARKER_SERIAL,
    TAIPEI_TZ,
    CandleBar,
    OrderflowMode,
    TradePrint,
    TradeSide,
    is_valid_tick,
)


def _ts(day: int, hour: int, minute: int, second: int = 0) -> datetime:
    """Create a valid XTAI trading day timestamp (2025-01-06..10 is Mon..Fri)."""
    return datetime(2025, 1, day, hour, minute, second, tzinfo=TAIPEI_TZ)


def _bar(
    day: int,
    hour: int,
    minute: int,
    open_: str,
    high: str,
    low: str,
    close: str,
    volume: int,
    *,
    timeframe: int = 15,
    symbol: str = "2330",
) -> CandleBar:
    return CandleBar(
        symbol=symbol,
        timestamp=_ts(day, hour, minute),
        timeframe_minutes=timeframe,
        open=Decimal(open_),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(close),
        volume=volume,
    )


def _trade(
    day: int,
    hour: int,
    minute: int,
    price: str,
    size: int,
    *,
    second: int = 0,
    bid: str | None = None,
    ask: str | None = None,
    is_trial: bool = False,
    serial: int | None = None,
    symbol: str = "2330",
) -> TradePrint:
    return TradePrint(
        symbol=symbol,
        timestamp=_ts(day, hour, minute, second),
        price=Decimal(price),
        size=size,
        volume=size,
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        is_trial=is_trial,
        serial=serial,
    )


def _weekly_profile(
    val: str = "100",
    poc: str = "103",
    vah: str = "106",
) -> VolumeProfile:
    return VolumeProfile(
        val=Decimal(val),
        poc=Decimal(poc),
        vah=Decimal(vah),
        total_volume=10000,
        bins={
            Decimal(val): 2000,
            Decimal(poc): 5000,
            Decimal(vah): 3000,
        },
    )


class TestSwingDirectionAndEnums:
    def test_additive_signal_event_types_exist(self) -> None:
        assert SignalEventType.STOP_BREACHED_T0_LOCKED == "STOP_BREACHED_T0_LOCKED"
        assert SignalEventType.BALANCE_RETURN_EXIT == "BALANCE_RETURN_EXIT"
        assert SignalEventType.PORTFOLIO_DRAWDOWN_HALT == "PORTFOLIO_DRAWDOWN_HALT"

    def test_initial_state_and_symbol_normalization(self) -> None:
        engine = SwingAuctionEngine(" 2330 ", _weekly_profile())
        assert engine.symbol == "2330"
        assert engine.state is EngineState.BALANCED
        assert engine.active_position is None
        assert engine.current_cvd == 0

    def test_60m_breakout_above_vah_with_positive_delta_emits_out_of_balance(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        bar = _bar(6, 9, 0, "105", "109", "104.5", "108.5", 2000, timeframe=60)
        events = engine.on_60m_bar(bar)
        assert len(events) == 1
        ev = events[0]
        assert ev.event_type is SignalEventType.OUT_OF_BALANCE
        assert ev.side is TradeSide.LONG
        assert ev.price == Decimal("108.5")
        assert ev.orderflow_mode is OrderflowMode.BAR_PROXY
        assert engine.state is EngineState.IMBALANCE_LONG

    def test_60m_close_above_vah_with_negative_delta_stays_balanced(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        # High=112, Low=106.5, Close=107 -> negative bar delta
        bar = _bar(6, 9, 0, "111", "112", "106.5", "107", 2000, timeframe=60)
        assert engine.on_60m_bar(bar) == []
        assert engine.state is EngineState.BALANCED

    def test_60m_breakdown_below_val_never_triggers_short(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        bar = _bar(6, 9, 0, "100", "100.5", "95", "95.5", 3000, timeframe=60)
        assert engine.on_60m_bar(bar) == []
        assert engine.state is EngineState.BALANCED

    def test_on_trade_ignores_trial_and_session_marker_prints(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(),
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        )
        assert engine.on_trade(_trade(6, 9, 0, "107", 500, ask="107", is_trial=True)) == []
        assert (
            engine.on_trade(_trade(6, 9, 0, "107", 500, ask="107", serial=SESSION_MARKER_SERIAL))
            == []
        )
        assert engine.current_cvd == 0
        # Valid buy aggressor drives positive CVD -> enables 60m breakout in TICK_AGGRESSOR mode
        assert engine.on_trade(_trade(6, 9, 1, "107", 10, ask="107")) == []
        assert engine.current_cvd == 10
        ev = engine.on_60m_bar(_bar(6, 9, 0, "105", "109", "105", "108", 1000, timeframe=60))
        assert [e.event_type for e in ev] == [SignalEventType.OUT_OF_BALANCE]
        assert engine.state is EngineState.IMBALANCE_LONG

    def test_tick_aggressor_blocks_60m_breakout_when_cvd_non_positive(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(),
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        )
        engine.on_trade(_trade(6, 9, 1, "105", 10, bid="105"))
        assert engine.current_cvd == -10
        assert (
            engine.on_60m_bar(_bar(6, 9, 0, "105", "109", "105", "108", 1000, timeframe=60)) == []
        )
        assert engine.state is EngineState.BALANCED


def _seed_bar_proxy_history(engine: SwingAuctionEngine, *, count: int = 20) -> None:
    """Seed >= 20 baseline 15m bars inside balance so BarOrderflowProxy can detect outliers."""
    for i in range(count):
        day = 6 if i < 16 else 7
        idx = i if i < 16 else i - 16
        hour = 9 + (idx * 15) // 60
        minute = (idx * 15) % 60
        # Modest alternating baseline volumes around 100..115 so MAD > 0 and P99 ~ 115.
        vol = 100 + (i % 5) * 4
        engine.on_15m_bar(_bar(day, hour, minute, "103", "104", "102", "103", vol))


def _build_impulse_with_lvn(
    engine: SwingAuctionEngine,
    *,
    day: int = 7,
) -> Decimal:
    """Push 60m breakout above 106 and 15m impulse 106 -> 112 with clear Q1 LVN at 108.5."""
    # Heavy volume near 106.5-107.5, tiny trough at 108.5, heavy volume near 109.5-111.5
    engine.on_15m_bar(_bar(day, 10, 0, "106", "107.5", "106", "107.5", 140))
    engine.on_15m_bar(_bar(day, 10, 15, "107.5", "108", "107", "108", 140))
    # Tiny thin bar spanning the trough region
    engine.on_15m_bar(_bar(day, 10, 30, "108", "109", "108", "109", 10))
    engine.on_15m_bar(_bar(day, 10, 45, "109", "112", "109", "111.5", 150))

    out = engine.on_60m_bar(
        _bar(day, 10, 0, "106", "112", "106", "111.5", 440, timeframe=60)
    )
    assert [e.event_type for e in out] == [SignalEventType.OUT_OF_BALANCE]
    assert engine.active_lvns, "expected at least one objective Q1 LVN in impulse"
    return engine.active_lvns[0]


class TestSwingLVNAndEntryTrigger:
    def test_bar_proxy_full_pipeline_to_entry_with_ahead_poc(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            prior_pocs=[Decimal("125"), Decimal("135")],
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        _seed_bar_proxy_history(engine)
        lvn = _build_impulse_with_lvn(engine)

        # Pullback into LVN with counter-trend selling delta -> LVN_ALERT
        retest_events = engine.on_15m_bar(
            _bar(7, 11, 0, "111", "111", str(lvn), str(lvn + Decimal("0.5")), 120)
        )
        assert [e.event_type for e in retest_events] == [SignalEventType.LVN_ALERT]
        assert retest_events[0].lvn_price == lvn
        assert engine.state is EngineState.LVN_ALERT_LONG

        # Absorption: pro-trend outlier BUY volume + full-body confirmation closing > LVN
        confirm_bar = _bar(
            7, 11, 15, str(lvn), str(lvn + Decimal("2")), str(lvn), str(lvn + Decimal("2")), 5000
        )
        trigger_events = engine.on_15m_bar(confirm_bar)
        assert len(trigger_events) == 1
        trig = trigger_events[0]
        assert trig.event_type is SignalEventType.ENTRY_TRIGGER
        assert trig.side is TradeSide.LONG
        assert trig.price == confirm_bar.close
        assert trig.stop_price is not None
        assert is_valid_tick(trig.stop_price)
        assert trig.stop_price < lvn
        assert trig.stop_price < trig.price
        assert trig.is_trend_extension is False
        assert trig.target_poc == Decimal("125")

        # Consumed big trade must not double-fire on next confirmation bar
        next_bar = _bar(
            7,
            11,
            30,
            str(lvn + Decimal("2.0")),
            str(lvn + Decimal("3.5")),
            str(lvn + Decimal("2.0")),
            str(lvn + Decimal("3.5")),
            120,
        )
        assert engine.on_15m_bar(next_bar) == []

    def test_trend_extension_when_no_ahead_poc(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        _seed_bar_proxy_history(engine)
        lvn = _build_impulse_with_lvn(engine)
        engine.on_15m_bar(_bar(7, 11, 0, "111", "111", str(lvn), str(lvn + Decimal("0.5")), 120))
        confirm_bar = _bar(
            7, 11, 15, str(lvn), str(lvn + Decimal("2")), str(lvn), str(lvn + Decimal("2")), 5000
        )
        trig = engine.on_15m_bar(confirm_bar)[0]
        assert trig.event_type is SignalEventType.ENTRY_TRIGGER
        assert trig.is_trend_extension is True
        assert trig.target_poc is None

    def test_trend_extension_when_swing_range_exceeds_twice_va_width(self) -> None:
        # va_width = 106 - 100 = 6 -> 2 * va_width = 12
        # swing from 100 to 113 has range 13 > 12 -> Trend Extension even with ahead POC=130
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            prior_pocs=[Decimal("130")],
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        _seed_bar_proxy_history(engine)
        # Push a low of 100 and impulse high of 113
        engine.on_15m_bar(_bar(7, 10, 0, "100", "107.5", "100", "107.5", 140))
        engine.on_15m_bar(_bar(7, 10, 15, "107.5", "108", "107", "108", 140))
        engine.on_15m_bar(_bar(7, 10, 30, "108", "109", "108", "109", 10))
        engine.on_15m_bar(_bar(7, 10, 45, "109", "113", "109", "112", 150))
        out = engine.on_60m_bar(_bar(7, 10, 0, "106", "113", "100", "112", 440, timeframe=60))
        assert out[0].is_trend_extension is True
        assert out[0].target_poc is None

        lvn = engine.active_lvns[0]
        engine.on_15m_bar(_bar(7, 11, 0, "111", "111", str(lvn), str(lvn + Decimal("0.5")), 120))
        confirm_bar = _bar(
            7, 11, 15, str(lvn), str(lvn + Decimal("2")), str(lvn), str(lvn + Decimal("2")), 5000
        )
        trig = engine.on_15m_bar(confirm_bar)[0]
        assert trig.is_trend_extension is True
        assert trig.target_poc is None

    def test_failed_retest_close_below_lvn_resets_absorption(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        _seed_bar_proxy_history(engine)
        lvn = _build_impulse_with_lvn(engine)
        engine.on_15m_bar(_bar(7, 11, 0, "111", "111", str(lvn), str(lvn + Decimal("0.5")), 120))
        # Outlier buy candle with huge upper wick (NOT full-body) stores absorption evidence
        wicky = _bar(
            7,
            11,
            15,
            str(lvn),
            str(lvn + Decimal("3.0")),
            str(lvn),
            str(lvn + Decimal("1.0")),
            5000,
        )
        assert engine.on_15m_bar(wicky) == []
        # Next bar closes strictly below LVN -> invalidates stored absorption
        below = _bar(
            7,
            11,
            30,
            str(lvn + Decimal("0.5")),
            str(lvn + Decimal("0.5")),
            str(lvn - Decimal("1.0")),
            str(lvn - Decimal("0.5")),
            120,
        )
        assert engine.on_15m_bar(below) == []
        # Subsequent full-body bar cannot fire using the cleared absorption evidence
        late_full = _bar(
            7,
            11,
            45,
            str(lvn),
            str(lvn + Decimal("2.0")),
            str(lvn),
            str(lvn + Decimal("2.0")),
            120,
        )
        assert engine.on_15m_bar(late_full) == []

    def test_tick_aggressor_lvn_absorption_and_entry_trigger(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            prior_pocs=[Decimal("120")],
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            lvn_proximity_ticks=1,
        )
        # Seed >= 30 baseline trades with positive net CVD
        for i in range(32):
            price = "107"
            size = 10 + (i % 4)
            engine.on_trade(_trade(7, 9, i % 30, price, size, second=i, ask=price))

        # Build 15m impulse with Q1 LVN
        engine.on_15m_bar(_bar(7, 10, 0, "106", "107.5", "106", "107.5", 140))
        engine.on_15m_bar(_bar(7, 10, 15, "107.5", "108", "107", "108", 140))
        engine.on_15m_bar(_bar(7, 10, 30, "108", "109", "108", "109", 10))
        engine.on_15m_bar(_bar(7, 10, 45, "109", "112", "109", "111.5", 150))
        assert [
            e.event_type
            for e in engine.on_60m_bar(
                _bar(7, 10, 0, "106", "112", "106", "111.5", 440, timeframe=60)
            )
        ] == [SignalEventType.OUT_OF_BALANCE]
        lvn = engine.active_lvns[0]

        # Touch LVN -> LVN_ALERT
        alert_events = engine.on_trade(_trade(7, 11, 0, str(lvn), 12, bid=str(lvn)))
        assert [e.event_type for e in alert_events] == [SignalEventType.LVN_ALERT]
        # Counter-trend sell prints at LVN
        engine.on_trade(_trade(7, 11, 1, str(lvn), 20, bid=str(lvn)))
        # Pro-trend outlier buy print absorbs counter-trend flow
        engine.on_trade(
            _trade(7, 11, 2, str(lvn + Decimal("0.5")), 500, ask=str(lvn + Decimal("0.5")))
        )

        confirm_bar = _bar(
            7, 11, 15, str(lvn), str(lvn + Decimal("2")), str(lvn), str(lvn + Decimal("2")), 600
        )
        trig_events = engine.on_15m_bar(confirm_bar)
        assert len(trig_events) == 1
        trig = trig_events[0]
        assert trig.event_type is SignalEventType.ENTRY_TRIGGER
        assert trig.stop_price is not None and trig.stop_price < lvn
        assert trig.target_poc == Decimal("120")

    def test_60m_close_below_val_resets_unentered_imbalance(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        _seed_bar_proxy_history(engine)
        _build_impulse_with_lvn(engine)
        assert engine.state is EngineState.IMBALANCE_LONG
        assert (
            engine.on_60m_bar(_bar(7, 11, 0, "105", "105.5", "98", "99", 500, timeframe=60)) == []
        )
        assert engine.state is EngineState.BALANCED
        assert engine.active_lvns == []


class TestSwingTPlusOneAndExits:
    def _open_engine(
        self,
        *,
        entry_date: date = date(2025, 1, 6),
        entry_price: str = "110",
        stop_price: str = "107",
        cost_adjusted_be: str = "111",
        target_price: str | None = "120",
        is_trend_extension: bool = False,
        retest_swing_high: str | None = "114",
    ) -> SwingAuctionEngine:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        engine.confirm_position_opened(
            entry_price=Decimal(entry_price),
            stop_price=Decimal(stop_price),
            entry_date=entry_date,
            cost_adjusted_be=Decimal(cost_adjusted_be),
            target_price=Decimal(target_price) if target_price is not None else None,
            is_trend_extension=is_trend_extension,
            retest_swing_high=Decimal(retest_swing_high) if retest_swing_high is not None else None,
        )
        return engine

    def test_t0_stop_breach_locks_once_and_blocks_all_same_day_exits(self) -> None:
        engine = self._open_engine(
            entry_date=date(2025, 1, 6), stop_price="104", target_price="120"
        )
        assert engine.state is EngineState.IN_POSITION_LONG

        # T+0 hit target -> forbidden to exit on entry_date
        assert engine.on_15m_bar(_bar(6, 10, 0, "115", "122", "114", "121", 500)) == []
        # T+0 60m close below VAH (106) without hitting stop (104) -> forbidden to exit
        assert (
            engine.on_60m_bar(_bar(6, 10, 0, "110", "111", "105", "105.5", 500, timeframe=60)) == []
        )
        assert engine.state is EngineState.IN_POSITION_LONG

        # T+0 stop breach -> emits STOP_BREACHED_T0_LOCKED exactly once
        first = engine.on_15m_bar(_bar(6, 11, 0, "105", "105.5", "103.5", "104", 500))
        assert [e.event_type for e in first] == [SignalEventType.STOP_BREACHED_T0_LOCKED]
        assert engine.active_position is not None
        assert engine.active_position.t0_stop_breached is True
        assert engine.state is EngineState.IN_POSITION_LONG

        # Second T+0 breach bar -> no duplicate event
        assert engine.on_15m_bar(_bar(6, 11, 15, "104", "104.5", "102", "102.5", 500)) == []
        assert engine.on_trade(_trade(6, 11, 20, "101", 10, bid="101")) == []

        # T+1 first bar exits immediately at bar.open EVEN if price recovered above stop_price
        exit_events = engine.on_15m_bar(_bar(7, 9, 0, "109", "112", "108.5", "111", 500))
        assert len(exit_events) == 1
        assert exit_events[0].event_type is SignalEventType.STOP_LOSS
        assert exit_events[0].price == Decimal("109")
        assert engine.active_position is None
        assert engine.state is EngineState.BALANCED

    def test_t0_trade_stop_breach_locks_once(self) -> None:
        engine = self._open_engine(entry_date=date(2025, 1, 6), stop_price="107")
        ev1 = engine.on_trade(_trade(6, 11, 0, "106.5", 5, bid="106.5"))
        assert [e.event_type for e in ev1] == [SignalEventType.STOP_BREACHED_T0_LOCKED]
        assert engine.on_trade(_trade(6, 11, 1, "106", 5, bid="106")) == []

    def test_t1_overnight_gap_down_exits_at_actual_open(self) -> None:
        engine = self._open_engine(entry_date=date(2025, 1, 6), stop_price="107")
        ev = engine.on_15m_bar(_bar(7, 9, 0, "103.5", "106", "102", "105", 800))
        assert len(ev) == 1
        assert ev[0].event_type is SignalEventType.STOP_LOSS
        assert ev[0].price == Decimal("103.5")
        assert engine.state is EngineState.BALANCED

    def test_t1_intrabar_stop_exits_at_stop_price(self) -> None:
        engine = self._open_engine(entry_date=date(2025, 1, 6), stop_price="107")
        ev = engine.on_15m_bar(_bar(7, 9, 15, "109", "109.5", "106", "108", 400))
        assert len(ev) == 1
        assert ev[0].event_type is SignalEventType.STOP_LOSS
        assert ev[0].price == Decimal("107")
        assert engine.state is EngineState.BALANCED

    def test_t1_take_profit_intrabar_and_gap_up(self) -> None:
        engine_intra = self._open_engine(
            entry_date=date(2025, 1, 6), stop_price="107", target_price="120"
        )
        ev_intra = engine_intra.on_15m_bar(_bar(7, 9, 15, "118", "121", "117.5", "119.5", 400))
        assert len(ev_intra) == 1
        assert ev_intra[0].event_type is SignalEventType.TAKE_PROFIT_POC
        assert ev_intra[0].price == Decimal("120")

        engine_gap = self._open_engine(
            entry_date=date(2025, 1, 6), stop_price="107", target_price="120"
        )
        # Gaps up past 120 at open, even with a wide bar dipping low later -> fills at open 123
        ev_gap = engine_gap.on_15m_bar(_bar(7, 9, 0, "123", "125", "106", "118", 800))
        assert len(ev_gap) == 1
        assert ev_gap[0].event_type is SignalEventType.TAKE_PROFIT_POC
        assert ev_gap[0].price == Decimal("123")

    def test_mark_position_closed_resets_state(self) -> None:
        engine = self._open_engine()
        engine.mark_position_closed()
        assert engine.active_position is None
        assert engine.state is EngineState.BALANCED


class TestSwingManagementAndProfileRoll:
    def _open_engine(
        self,
        *,
        entry_date: date = date(2025, 1, 6),
        entry_price: str = "110",
        stop_price: str = "107",
        cost_adjusted_be: str = "111",
        target_price: str | None = "125",
        is_trend_extension: bool = False,
        retest_swing_high: str | None = "114",
        vah: str = "106",
    ) -> SwingAuctionEngine:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah=vah),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        engine.confirm_position_opened(
            entry_price=Decimal(entry_price),
            stop_price=Decimal(stop_price),
            entry_date=entry_date,
            cost_adjusted_be=Decimal(cost_adjusted_be),
            target_price=Decimal(target_price) if target_price is not None else None,
            is_trend_extension=is_trend_extension,
            retest_swing_high=Decimal(retest_swing_high) if retest_swing_high is not None else None,
        )
        return engine

    def test_break_above_retest_swing_high_promotes_stop_monotonically_to_be(self) -> None:
        engine = self._open_engine(
            stop_price="107", cost_adjusted_be="111", retest_swing_high="114"
        )
        # Below retest_swing_high -> no BE move
        assert engine.on_15m_bar(_bar(7, 9, 0, "112", "114", "111", "113", 300)) == []
        assert engine.active_position is not None and not engine.active_position.moved_to_be

        # Strictly breaks above retest_swing_high -> emits MOVE_TO_BE once
        ev = engine.on_15m_bar(_bar(7, 9, 15, "113", "115", "112.5", "114.5", 300))
        assert [e.event_type for e in ev] == [SignalEventType.MOVE_TO_BE]
        assert ev[0].stop_price == Decimal("111")
        assert engine.active_position.stop_price == Decimal("111")
        assert engine.active_position.moved_to_be is True

        # Subsequent higher bar does NOT re-emit
        assert engine.on_15m_bar(_bar(7, 9, 30, "114.5", "117", "114", "116", 300)) == []

    def test_be_promotion_never_lowers_higher_stop(self) -> None:
        engine = self._open_engine(
            stop_price="107", cost_adjusted_be="111", retest_swing_high="114"
        )
        engine.update_stop_price(Decimal("113"))
        assert engine.active_position is not None
        assert engine.active_position.stop_price == Decimal("113")
        # Break above retest_swing_high when stop (113) > cost_adjusted_be (111) -> no downward move
        assert engine.on_15m_bar(_bar(7, 9, 0, "113.5", "116", "113.5", "115", 300)) == []
        assert engine.active_position.stop_price == Decimal("113")
        assert engine.active_position.moved_to_be is True

    def test_trend_extension_60m_trailing_stop_moves_monotonically_and_exits(self) -> None:
        engine = self._open_engine(
            entry_price="110",
            stop_price="107",
            cost_adjusted_be="111",
            target_price=None,
            is_trend_extension=True,
            retest_swing_high="120",
        )
        # Advance to new high 118
        assert (
            engine.on_60m_bar(_bar(7, 9, 0, "112", "118", "111.5", "117", 400, timeframe=60)) == []
        )
        # Pullback with swing low 114.5
        assert (
            engine.on_60m_bar(_bar(7, 10, 0, "117", "117.5", "114.5", "116", 300, timeframe=60))
            == []
        )
        # New high 121 -> confirms swing low 114.5, trails stop to 114.0 (1 tick below 114.5)
        ev_high = engine.on_60m_bar(
            _bar(7, 11, 0, "116", "121", "115.5", "120.5", 500, timeframe=60)
        )
        assert [e.event_type for e in ev_high] == [SignalEventType.MOVE_TO_BE]
        assert engine.active_position is not None
        assert engine.active_position.stop_price == Decimal("114")
        assert engine.active_position.trailing_stop_price == Decimal("114")

        # Deeper pullback followed by lower high does NOT lower stop
        engine.on_60m_bar(_bar(7, 12, 0, "120", "120.5", "115", "116", 300, timeframe=60))
        assert engine.active_position.stop_price == Decimal("114")

        # Hit trailing stop on T+1+ -> emits TRAILING_STOP at 114
        exit_ev = engine.on_15m_bar(_bar(8, 9, 15, "115", "115.5", "113.5", "114", 400))
        assert len(exit_ev) == 1
        assert exit_ev[0].event_type is SignalEventType.TRAILING_STOP
        assert exit_ev[0].price == Decimal("114")
        assert engine.state is EngineState.BALANCED

    def test_60m_close_below_weekly_vah_emits_balance_return_exit(self) -> None:
        engine = self._open_engine(stop_price="100", target_price="125", vah="106")
        # T+1 60m close at 105.5 (< vah=106) without hitting stop=100
        ev = engine.on_60m_bar(_bar(7, 9, 0, "108", "109", "104.5", "105.5", 400, timeframe=60))
        assert len(ev) == 1
        assert ev[0].event_type is SignalEventType.BALANCE_RETURN_EXIT
        assert ev[0].price == Decimal("105.5")
        assert engine.active_position is None
        assert engine.state is EngineState.BALANCED

    def test_update_weekly_profile_preserves_active_position_and_updates_vah(self) -> None:
        engine = self._open_engine(stop_price="100", target_price="130", vah="106")
        new_profile = _weekly_profile(val="104", poc="107", vah="110")
        engine.update_weekly_profile(new_profile, prior_pocs=[Decimal("135")])

        assert engine.state is EngineState.IN_POSITION_LONG
        assert engine.active_position is not None
        assert engine.active_position.stop_price == Decimal("100")
        assert engine.weekly_profile.vah == Decimal("110")
        assert engine.prior_pocs == [Decimal("135")]

        # 60m close at 108 is now below new vah=110 -> emits BALANCE_RETURN_EXIT
        ev = engine.on_60m_bar(_bar(7, 10, 0, "111", "111.5", "107.5", "108", 400, timeframe=60))
        assert [e.event_type for e in ev] == [SignalEventType.BALANCE_RETURN_EXIT]
        assert ev[0].price == Decimal("108")

    def test_update_weekly_profile_resets_unentered_setup_to_balanced(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        _seed_bar_proxy_history(engine)
        _build_impulse_with_lvn(engine)
        assert engine.state is EngineState.IMBALANCE_LONG

        engine.update_weekly_profile(_weekly_profile(val="105", poc="108", vah="112"))
        assert engine.state is EngineState.BALANCED
        assert engine.active_lvns == []

    def test_restore_open_position_preserves_t0_breach_and_exits_at_t1_open(self) -> None:
        engine = SwingAuctionEngine(
            "2330",
            _weekly_profile(val="100", poc="103", vah="106"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        engine.restore_open_position(
            entry_price=Decimal("110"),
            stop_price=Decimal("107"),
            entry_date=date(2025, 1, 6),
            cost_adjusted_be=Decimal("111"),
            target_price=Decimal("120"),
            is_trend_extension=False,
            retest_swing_high=Decimal("114"),
            moved_to_be=False,
            t0_stop_breached=True,
        )
        assert engine.state is EngineState.IN_POSITION_LONG
        assert engine.active_position is not None
        assert engine.active_position.t0_stop_breached is True

        ev = engine.on_15m_bar(_bar(7, 9, 0, "108.5", "110", "108", "109.5", 400))
        assert [e.event_type for e in ev] == [SignalEventType.STOP_LOSS]
        assert ev[0].price == Decimal("108.5")

    def test_update_stop_price_is_noop_when_flat(self) -> None:
        engine = SwingAuctionEngine("2330", _weekly_profile())
        engine.update_stop_price(Decimal("105"))
        assert engine.active_position is None

    def test_move_to_be_waits_until_price_strictly_clears_cost_adjusted_be(self) -> None:
        engine = self._open_engine(
            entry_price="57.7",
            stop_price="57.1",
            cost_adjusted_be="58.0",
            target_price="62.0",
            retest_swing_high="57.7",
        )
        # 57.8 and 58.0 break retest_swing_high (57.7) but have not strictly cleared BE (58.0)
        assert engine.on_15m_bar(_bar(7, 9, 0, "57.7", "57.8", "57.6", "57.8", 200)) == []
        assert engine.on_15m_bar(_bar(7, 9, 15, "57.8", "58.0", "57.7", "57.9", 200)) == []
        assert engine.active_position is not None
        assert engine.active_position.stop_price == Decimal("57.1")
        assert engine.active_position.moved_to_be is False

        # Rebound/pullback to 57.9 before clearing 58.0 must stay open (no premature stop-out)
        assert engine.on_15m_bar(_bar(7, 9, 30, "57.9", "58.0", "57.8", "57.9", 200)) == []
        assert engine.active_position is not None

        # High 58.1 strictly clears cost_adjusted_be (58.0) -> arms protective BE stop at 58.0
        ev = engine.on_15m_bar(_bar(7, 9, 45, "57.9", "58.1", "57.9", "58.1", 200))
        assert [e.event_type for e in ev] == [SignalEventType.MOVE_TO_BE]
        assert ev[0].stop_price == Decimal("58.0")
        assert engine.active_position.stop_price == Decimal("58.0")
        assert engine.active_position.moved_to_be is True

    def test_lvn_retest_default_exact_touch_rejects_narrow_range_non_touch(self) -> None:
        """Default SwingAuctionEngine uses exact LVN touch (lvn_proximity_ticks=0)."""
        engine = SwingAuctionEngine(
            "2891",
            _weekly_profile(val="57.0", poc="57.5", vah="58.0"),
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        assert engine.lvn_proximity_ticks == 0
        _seed_bar_proxy_history(engine)

        # Build narrow-range 6-tick impulse 58.0 -> 58.6 with sharp LVN at 58.3
        engine.on_15m_bar(_bar(7, 10, 0, "58.0", "58.2", "58.0", "58.2", 300))
        engine.on_15m_bar(_bar(7, 10, 15, "58.3", "58.3", "58.3", "58.3", 5))
        engine.on_15m_bar(_bar(7, 10, 30, "58.4", "58.6", "58.4", "58.5", 300))
        out = engine.on_60m_bar(_bar(7, 10, 0, "58.0", "58.6", "58.0", "58.5", 605, timeframe=60))
        assert [e.event_type for e in out] == [SignalEventType.OUT_OF_BALANCE]
        assert Decimal("58.3") in engine.active_lvns

        # 15m bars hovering 1-2 ticks above LVN (58.4, 58.5) must NOT trigger LVN_ALERT
        assert engine.on_15m_bar(_bar(7, 11, 0, "58.5", "58.6", "58.4", "58.5", 100)) == []
        assert engine.state is EngineState.IMBALANCE_LONG

        # Exact touch to 58.3 triggers LVN_ALERT
        ev = engine.on_15m_bar(_bar(7, 11, 15, "58.5", "58.5", "58.3", "58.4", 100))
        assert [e.event_type for e in ev] == [SignalEventType.LVN_ALERT]
        assert ev[0].lvn_price == Decimal("58.3")
        assert engine.state is EngineState.LVN_ALERT_LONG

    def test_lvn_retest_requires_clearance_on_close_overlap_and_midbar_trade_arming(self) -> None:
        """Swing LVN must clear strictly above band before retest; mid-bar arming stays isolated."""
        # 1) Explicit proximity=2 where 60m breakout closes inside [lvn-2t, lvn+2t]
        eng_p2 = SwingAuctionEngine(
            "2891",
            _weekly_profile(val="57.0", poc="57.5", vah="58.0"),
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            lvn_proximity_ticks=2,
        )
        for sec in range(32):
            eng_p2.on_trade(_trade(7, 9, sec % 30, "58.1", 10 + (sec % 3), second=sec, ask="58.1"))
        eng_p2.on_15m_bar(_bar(7, 10, 0, "58.0", "58.2", "58.0", "58.2", 300))
        eng_p2.on_15m_bar(_bar(7, 10, 15, "58.3", "58.3", "58.3", "58.3", 5))
        eng_p2.on_15m_bar(_bar(7, 10, 30, "58.4", "58.6", "58.4", "58.5", 300))
        # Breakout closes at 58.5 == upper(58.3, prox=2) -> NOT strictly > 58.5 -> not armed
        out = eng_p2.on_60m_bar(_bar(7, 10, 0, "58.0", "58.6", "58.0", "58.5", 605, timeframe=60))
        assert [e.event_type for e in out] == [SignalEventType.OUT_OF_BALANCE]
        assert Decimal("58.3") in eng_p2.active_lvns

        # Same-price print 58.5 and 58.4 cannot immediately trigger LVN_ALERT
        assert eng_p2.on_trade(_trade(7, 11, 0, "58.5", 10, second=0, ask="58.5")) == []
        assert eng_p2.on_trade(_trade(7, 11, 0, "58.4", 10, second=5, bid="58.4")) == []
        # Strictly clear above upper=58.5 (at 58.6) arms 58.3 without alerting
        assert eng_p2.on_trade(_trade(7, 11, 0, "58.6", 10, second=10, ask="58.6")) == []
        assert eng_p2.state is EngineState.IMBALANCE_LONG
        # Subsequent pullback to 58.5 triggers LVN_ALERT
        ev_p2 = eng_p2.on_trade(_trade(7, 11, 0, "58.5", 10, second=20, bid="58.5"))
        assert [e.event_type for e in ev_p2] == [SignalEventType.LVN_ALERT]
        assert ev_p2[0].lvn_price == Decimal("58.3")

        # 2) Default prox=0: breakout closes directly ON LVN=58.3; mid-bar trade arms at 11:05,
        #    so completed 11:00 15m bar (with earlier low=58.3 at 11:01) must NOT falsely alert.
        eng_mid = SwingAuctionEngine(
            "2891",
            _weekly_profile(val="57.0", poc="57.5", vah="58.0"),
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        )
        for sec in range(32):
            eng_mid.on_trade(_trade(7, 9, sec % 30, "58.1", 10 + (sec % 3), second=sec, ask="58.1"))
        eng_mid.on_15m_bar(_bar(7, 10, 0, "58.0", "58.2", "58.0", "58.2", 300))
        eng_mid.on_15m_bar(_bar(7, 10, 15, "58.3", "58.3", "58.3", "58.3", 5))
        eng_mid.on_15m_bar(_bar(7, 10, 30, "58.4", "58.6", "58.4", "58.5", 300))
        out_m = eng_mid.on_60m_bar(
            _bar(7, 10, 0, "58.0", "58.6", "58.0", "58.3", 605, timeframe=60)
        )
        assert [e.event_type for e in out_m] == [SignalEventType.OUT_OF_BALANCE]
        assert Decimal("58.3") in eng_mid.active_lvns

        assert eng_mid.on_trade(_trade(7, 11, 1, "58.3", 10, second=0, bid="58.3")) == []
        assert eng_mid.on_trade(_trade(7, 11, 5, "58.5", 10, second=0, ask="58.5")) == []
        assert eng_mid.on_trade(_trade(7, 11, 14, "58.5", 10, second=0, ask="58.5")) == []
        # 11:00 15m bar spans 11:00..11:15; low=58.3 happened before 11:05 arming -> NO alert
        assert eng_mid.on_15m_bar(_bar(7, 11, 0, "58.3", "58.5", "58.3", "58.5", 30)) == []
        assert eng_mid.state is EngineState.IMBALANCE_LONG
        # Live tick-sweep gap from 58.5 -> 58.2 crosses armed LVN=58.3 -> LVN_ALERT
        gap_ev = eng_mid.on_trade(_trade(7, 11, 16, "58.2", 10, second=0, bid="58.2"))
        assert [e.event_type for e in gap_ev] == [SignalEventType.LVN_ALERT]
        assert gap_ev[0].lvn_price == Decimal("58.3")

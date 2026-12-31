from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from stockpulse.engine.lifecycle import (
    apply_intraday_position_event,
)
from stockpulse.engine.state_machine import (
    ActivePositionPlan,
    EngineState,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.engine.volume_profile import (
    PRIOR_POC_LOOKBACK_DAYS,
    VolumeProfile,
    build_volume_profile_from_bars,
    compute_untouched_prior_pocs,
)
from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import CandleBar, OrderflowMode, TradePrint, TradeSide
from stockpulse.market.ticks import is_valid_tick, round_to_tick, step_ticks
from stockpulse.risk.engine import (
    BOARD_LOT_SHARES,
    IntradayRiskEngine,
    calculate_leg_commission,
    calculate_trade_pnl,
    compute_cost_adjusted_be,
)
from stockpulse.screener import evaluate_candidate, rank_daily_candidates


class _IntradayCashCapStateMachine(RuleBasedStateMachine):
    """Stateful property model for IntradayRiskEngine cash cap, daily halt, and profit rolling."""

    def __init__(self) -> None:
        super().__init__()
        self.day = date(2026, 12, 30)
        self.equity = Decimal("100000")
        self.engine = IntradayRiskEngine(
            self.equity,
            self.day,
            base_risk_pct=Decimal("0.01"),
            daily_max_loss_pct=Decimal("0.02"),
            enforce_cash_cap=True,
        )
        self.open_symbols: list[str] = []
        self.halted_today = False

    @rule(
        symbol=st.sampled_from(["2303", "2609", "2337", "2618", "2356"]),
        side=st.sampled_from([TradeSide.LONG, TradeSide.SHORT]),
        raw_entry=st.integers(min_value=15, max_value=120),
        stop_ticks=st.integers(min_value=1, max_value=15),
        profit_roll=st.booleans(),
    )
    def try_open(
        self,
        symbol: str,
        side: TradeSide,
        raw_entry: int,
        stop_ticks: int,
        profit_roll: bool,
    ) -> None:
        if symbol in self.open_symbols:
            return
        entry = round_to_tick(Decimal(raw_entry), "nearest")
        stop = step_ticks(entry, -stop_ticks if side is TradeSide.LONG else stop_ticks)
        if stop <= Decimal("0"):
            return

        avail_before = self.engine.available_cash
        realized_before = self.engine.state.realized_pnl
        open_risk_before = self.engine.open_risk_total

        decision = self.engine.evaluate_entry(
            symbol,
            side,
            entry,
            stop,
            allow_odd_lot=False,
            aggressive_profit_roll=profit_roll,
        )
        if self.halted_today:
            assert decision.approved is False
            assert decision.reject_reason == "DAILY_LOSS_HALT"
            return

        min_lot_notional = entry * Decimal(BOARD_LOT_SHARES)
        min_lot_cash = min_lot_notional + calculate_leg_commission(min_lot_notional)
        if min_lot_cash > avail_before:
            assert decision.approved is False
            assert decision.reject_reason in (
                "INSUFFICIENT_CASH_FOR_MIN_UNIT",
                "PROFIT_ROLL_EXHAUSTED",
                "DAILY_LOSS_LIMIT_EXHAUSTED",
            )
            return

        if decision.approved:
            assert decision.shares > 0
            assert decision.shares % BOARD_LOT_SHARES == 0
            assert decision.required_cash <= avail_before
            assert decision.estimated_max_loss <= decision.risk_budget
            assert decision.cost_adjusted_be is not None
            assert is_valid_tick(decision.cost_adjusted_be)
            _, _, net_be = calculate_trade_pnl(
                side, entry, decision.cost_adjusted_be, decision.shares
            )
            assert net_be >= Decimal("0")
            if profit_roll and realized_before > Decimal("0"):
                assert realized_before - open_risk_before - decision.estimated_max_loss >= Decimal(
                    "0"
                )
            self.engine.register_open_risk(
                symbol,
                decision.estimated_max_loss,
                notional=decision.required_cash,
            )
            self.open_symbols.append(symbol)

    @rule(
        idx=st.integers(min_value=0, max_value=4),
        pnl_twd=st.integers(min_value=-2500, max_value=2500),
    )
    def close_position(self, idx: int, pnl_twd: int) -> None:
        if not self.open_symbols:
            return
        sym = self.open_symbols.pop(idx % len(self.open_symbols))
        state = self.engine.record_closed_trade(sym, Decimal(pnl_twd))
        if state.realized_pnl <= -(state.starting_equity * state.daily_max_loss_pct):
            assert state.halted is True
            assert state.halt_reason == "DAILY_LOSS_HALT"
        if state.halted:
            self.halted_today = True

    @rule()
    def next_day(self) -> None:
        self.day = self.day + timedelta(days=1)
        new_eq = max(
            Decimal("10000"),
            self.engine.state.starting_equity + self.engine.state.realized_pnl,
        )
        self.engine.reset_for_day(self.day, new_eq)
        self.open_symbols.clear()
        self.halted_today = False
        assert self.engine.state.halted is False
        assert self.engine.state.realized_pnl == Decimal("0")
        assert self.engine.open_risk_total == Decimal("0")
        assert self.engine.open_notional_total == Decimal("0")

    @invariant()
    def halt_monotone_and_non_negative_cash(self) -> None:
        if self.halted_today:
            assert self.engine.state.halted is True
            assert self.engine.active_trade_risk_budget() == Decimal("0")
        assert self.engine.available_cash >= Decimal("0")
        assert self.engine.open_risk_total >= Decimal("0")
        assert self.engine.open_notional_total >= Decimal("0")


TestIntradayCashCapStateMachine = _IntradayCashCapStateMachine.TestCase
TestIntradayCashCapStateMachine.settings = settings(
    max_examples=60, stateful_step_count=20, deadline=None
)


@settings(max_examples=120, deadline=None)
@given(
    equity=st.integers(min_value=20000, max_value=300000),
    prices=st.lists(st.integers(min_value=15, max_value=150), min_size=1, max_size=8),
    volumes=st.lists(st.integers(min_value=10, max_value=50000), min_size=1, max_size=8),
    dt_flags=st.lists(st.booleans(), min_size=1, max_size=8),
    max_syms=st.integers(min_value=1, max_value=5),
    allow_short=st.booleans(),
)
def test_prop_daily_screener_affordability_ranking_and_zero_lookahead(
    equity: int,
    prices: list[int],
    volumes: list[int],
    dt_flags: list[bool],
    max_syms: int,
    allow_short: bool,
) -> None:
    """Screener rejects unaffordable/non-DT stocks, ranks by turnover, ignores future bars."""
    n = min(len(prices), len(volumes), len(dt_flags))
    prior_day = date(2026, 12, 29)
    trade_day = date(2026, 12, 30)
    equity_dec = Decimal(equity)

    evals_clean = []
    evals_with_future = []
    for i in range(n):
        sym = f"{2300 + i}"
        p = Decimal(prices[i])
        prior_bar = CandleBar(
            symbol=sym,
            timestamp=datetime(2026, 12, 29, 9, 0, tzinfo=TAIPEI_TZ),
            timeframe_minutes=5,
            open=p,
            high=p + Decimal("0.2"),
            low=p - Decimal("0.2"),
            close=p,
            volume=volumes[i],
        )
        future_bar = CandleBar(
            symbol=sym,
            timestamp=datetime(2026, 12, 30, 9, 0, tzinfo=TAIPEI_TZ),
            timeframe_minutes=5,
            open=p,
            high=p + Decimal("1"),
            low=p - Decimal("1"),
            close=p + Decimal("1"),
            volume=9999999,
        )
        kw = {
            "symbol": sym,
            "name": sym,
            "reference_price": p,
            "board_lot": BOARD_LOT_SHARES,
            "can_day_trade": dt_flags[i],
            "can_buy_day_trade": dt_flags[i],
            "prior_trade_date": prior_day,
            "equity_budget": equity_dec,
            "allow_short": allow_short,
            "allow_odd_lot": False,
            "fee_discount": Decimal("0.28"),
        }
        evals_clean.append(evaluate_candidate(prior_bars=[prior_bar], **kw))
        evals_with_future.append(evaluate_candidate(prior_bars=[prior_bar, future_bar], **kw))

    res_clean = rank_daily_candidates(
        evals_clean,
        trade_date=trade_day,
        prior_trade_date=prior_day,
        equity_budget=equity_dec,
        max_symbols=max_syms,
    )
    res_future = rank_daily_candidates(
        evals_with_future,
        trade_date=trade_day,
        prior_trade_date=prior_day,
        equity_budget=equity_dec,
        max_symbols=max_syms,
    )

    # Zero look-ahead: future bars have zero effect on evaluations or selection
    assert res_clean == res_future
    assert len(res_clean.selected_symbols) <= max_syms

    by_sym = {ev.symbol: ev for ev in res_clean.evaluations}
    turnovers = []
    for sym in res_clean.selected_symbols:
        ev = by_sym[sym]
        assert ev.eligible is True
        assert ev.selected is True
        assert ev.can_day_trade is True
        assert ev.board_lot_cost is not None
        assert ev.board_lot_cost <= equity_dec
        turnovers.append(ev.prior_turnover)
    # Strictly non-increasing turnover order
    assert turnovers == sorted(turnovers, reverse=True)


@settings(max_examples=150, deadline=None)
@given(
    side=st.sampled_from([TradeSide.LONG, TradeSide.SHORT]),
    raw_entry=st.integers(min_value=20, max_value=120),
    stop_ticks=st.integers(min_value=2, max_value=12),
    retest_offset_ticks=st.integers(min_value=-2, max_value=6),
    step_deltas=st.lists(
        st.tuples(
            st.integers(min_value=-12, max_value=12),
            st.integers(min_value=0, max_value=6),
            st.integers(min_value=0, max_value=6),
            st.booleans(),
        ),
        min_size=1,
        max_size=12,
    ),
)
def test_prop_intraday_move_to_be_protective_and_adverse_stop_fills(
    side: TradeSide,
    raw_entry: int,
    stop_ticks: int,
    retest_offset_ticks: int,
    step_deltas: list[tuple[int, int, int, bool]],
) -> None:
    """MOVE_TO_BE never arms a breached stop; STOP_LOSS never records a phantom favorable fill."""
    entry = round_to_tick(Decimal(raw_entry), "nearest")
    stop = step_ticks(entry, -stop_ticks if side is TradeSide.LONG else stop_ticks)
    if stop <= Decimal("0"):
        return
    be_price = compute_cost_adjusted_be(side, entry, BOARD_LOT_SHARES)
    retest_extreme = step_ticks(
        entry, retest_offset_ticks if side is TradeSide.LONG else -retest_offset_ticks
    )
    if retest_extreme <= Decimal("0"):
        return

    prior_profile = VolumeProfile(
        bins={entry: 1000},
        poc=entry,
        vah=step_ticks(entry, 2),
        val=max(Decimal("0.01"), step_ticks(entry, -2)),
        total_volume=1000,
    )
    engine = SymbolAuctionEngine(
        "2891",
        prior_profile=prior_profile,
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
    )
    engine.confirm_position_opened(
        ActivePositionPlan(
            side=side,
            entry_price=entry,
            stop_price=stop,
            initial_stop_price=stop,
            retest_extreme=retest_extreme,
            target_poc=None,
            is_trend_extension=True,
            cost_adjusted_be=be_price,
        )
    )

    base_ts = datetime(2026, 12, 31, 9, 15, tzinfo=TAIPEI_TZ)
    for idx, (open_off, up_off, down_off, as_trade) in enumerate(step_deltas):
        if engine.position is None:
            break
        prior_stop = engine.position.stop_price
        was_moved_to_be = engine.position.moved_to_be
        try:
            open_px = step_ticks(entry, open_off)
            high_px = open_px if as_trade else step_ticks(open_px, up_off)
            low_px = open_px if as_trade else step_ticks(open_px, -down_off)
        except ValueError:
            continue
        if low_px <= Decimal("0") or open_px <= Decimal("0"):
            continue

        ts = base_ts + timedelta(minutes=idx)
        if as_trade:
            events = engine.on_trade(
                TradePrint(symbol="2891", timestamp=ts, price=open_px, size=1, volume=1)
            )
        else:
            events = engine.on_1m_bar(
                CandleBar(
                    symbol="2891",
                    timestamp=ts,
                    timeframe_minutes=1,
                    open=open_px,
                    high=high_px,
                    low=low_px,
                    close=open_px,
                    volume=10,
                )
            )

        for ev in events:
            if ev.event_type is SignalEventType.MOVE_TO_BE:
                assert not was_moved_to_be
                assert engine.position is not None
                assert engine.position.moved_to_be is True
                assert ev.stop_price == be_price
                if side is TradeSide.LONG:
                    assert engine.position.stop_price > prior_stop
                    assert engine.position.stop_price < high_px
                else:
                    assert engine.position.stop_price < prior_stop
                    assert engine.position.stop_price > low_px
                # Repeating the exact triggering trade price immediately after BE must not stop out
                if as_trade:
                    follow_ts = ts + timedelta(seconds=1)
                    follow_events = engine.on_trade(
                        TradePrint(
                            symbol="2891",
                            timestamp=follow_ts,
                            price=open_px,
                            size=1,
                            volume=1,
                        )
                    )
                    assert all(
                        fe.event_type
                        not in (SignalEventType.STOP_LOSS, SignalEventType.TRAILING_STOP)
                        for fe in follow_events
                    )
            elif ev.event_type in (SignalEventType.STOP_LOSS, SignalEventType.TRAILING_STOP):
                assert engine.position is None
                if side is TradeSide.LONG:
                    assert ev.price <= prior_stop
                    if open_px <= prior_stop:
                        assert ev.price == open_px
                else:
                    assert ev.price >= prior_stop
                    if open_px >= prior_stop:
                        assert ev.price == open_px


@settings(max_examples=150, deadline=None)
@given(
    side=st.sampled_from([TradeSide.LONG, TradeSide.SHORT]),
    base_price_int=st.sampled_from([30, 58, 105, 520]),
    prox_ticks=st.sampled_from([0, 1, 2]),
    close_offset_ticks=st.integers(min_value=-3, max_value=3),
    steps=st.lists(
        st.tuples(
            st.booleans(),  # True = on_trade, False = on_1m_bar
            st.integers(min_value=-4, max_value=4),  # center offset from lvn in ticks
            st.integers(min_value=0, max_value=2),  # half-spread for 1m bars
        ),
        min_size=1,
        max_size=15,
    ),
)
def test_prop_intraday_lvn_clearance_before_retest_and_exact_touch_liveness(
    side: TradeSide,
    base_price_int: int,
    prox_ticks: int,
    close_offset_ticks: int,
    steps: list[tuple[bool, int, int]],
) -> None:
    """LVN_ALERT never fires without prior strict pro-trend clearance, and fires on valid retest."""
    center = round_to_tick(Decimal(base_price_int), "nearest")
    va_lo = step_ticks(center, -3)
    va_hi = step_ticks(center, 3)
    prior = VolumeProfile(
        bins={va_lo: 100, center: 500, va_hi: 100},
        poc=center,
        vah=va_hi,
        val=va_lo,
        total_volume=700,
    )
    engine = SymbolAuctionEngine(
        "2891",
        prior_profile=prior,
        allow_short=True,
        can_day_trade=True,
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        lvn_proximity_ticks=prox_ticks,
    )
    assert SymbolAuctionEngine("2891", prior_profile=prior).lvn_proximity_ticks == 0

    # Seed CVD in the breakout direction so 5m breakout enters IMBALANCE_*
    base_ts = datetime(2026, 12, 31, 9, 0, tzinfo=TAIPEI_TZ)
    for sec in range(32):
        ask = center if side is TradeSide.LONG else step_ticks(center, 1)
        bid = step_ticks(center, -1) if side is TradeSide.LONG else center
        engine.on_trade(
            TradePrint(
                symbol="2891",
                timestamp=base_ts + timedelta(seconds=sec),
                price=center,
                size=10,
                volume=10,
                bid=bid,
                ask=ask,
            )
        )

    # Construct 6-tick impulse outside VA with a single clear Q1 LVN strictly inside the impulse.
    if side is TradeSide.LONG:
        p0 = va_hi
        p_mid = step_ticks(p0, 3)  # expected Q1 LVN
        p_ext = step_ticks(p0, 6)
        b1_lo, b1_hi = p0, step_ticks(p0, 2)
        b3_lo, b3_hi = step_ticks(p0, 4), p_ext
        raw_close = step_ticks(p_mid, close_offset_ticks)
        breakout_close = max(step_ticks(va_hi, 1), min(p_ext, raw_close))
        oob_bar = CandleBar(
            symbol="2891",
            timestamp=base_ts,
            timeframe_minutes=5,
            open=p0,
            high=p_ext,
            low=p0,
            close=breakout_close,
            volume=605,
        )
    else:
        p0 = va_lo
        p_mid = step_ticks(p0, -3)  # expected Q1 LVN
        p_ext = step_ticks(p0, -6)
        b1_lo, b1_hi = step_ticks(p0, -2), p0
        b3_lo, b3_hi = p_ext, step_ticks(p0, -4)
        raw_close = step_ticks(p_mid, close_offset_ticks)
        breakout_close = min(step_ticks(va_lo, -1), max(p_ext, raw_close))
        oob_bar = CandleBar(
            symbol="2891",
            timestamp=base_ts,
            timeframe_minutes=5,
            open=p0,
            high=p0,
            low=p_ext,
            close=breakout_close,
            volume=605,
        )

    engine.on_1m_bar(
        CandleBar(
            symbol="2891",
            timestamp=base_ts,
            timeframe_minutes=1,
            open=b1_lo,
            high=b1_hi,
            low=b1_lo,
            close=b1_hi,
            volume=300,
        )
    )
    engine.on_1m_bar(
        CandleBar(
            symbol="2891",
            timestamp=base_ts + timedelta(minutes=1),
            timeframe_minutes=1,
            open=p_mid,
            high=p_mid,
            low=p_mid,
            close=p_mid,
            volume=5,
        )
    )
    engine.on_1m_bar(
        CandleBar(
            symbol="2891",
            timestamp=base_ts + timedelta(minutes=2),
            timeframe_minutes=1,
            open=b3_lo,
            high=b3_hi,
            low=b3_lo,
            close=b3_hi,
            volume=300,
        )
    )

    ev_oob = engine.on_5m_bar(oob_bar)
    assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]
    assert engine.active_lvns == [p_mid]

    # Independent reference tracker for clearance and tick sweep
    band_lo = step_ticks(p_mid, -prox_ticks)
    band_hi = step_ticks(p_mid, prox_ticks)
    armed = (breakout_close > band_hi) if side is TradeSide.LONG else (breakout_close < band_lo)
    armed_by_trade_at: datetime | None = None
    last_px = breakout_close

    minute = 5
    for idx, (is_trade, offset, spread) in enumerate(steps):
        if engine.state not in (EngineState.IMBALANCE_LONG, EngineState.IMBALANCE_SHORT):
            break
        px = step_ticks(p_mid, offset)
        if is_trade:
            ts = base_ts + timedelta(minutes=minute, seconds=(idx % 50) + 1)
            events = engine.on_trade(
                TradePrint(symbol="2891", timestamp=ts, price=px, size=5, volume=5)
            )
            sweep_lo, sweep_hi = min(last_px, px), max(last_px, px)
            touched = sweep_lo <= band_hi and sweep_hi >= band_lo
            if armed and touched:
                assert [e.event_type for e in events] == [SignalEventType.LVN_ALERT]
                assert events[0].lvn_price == p_mid
                assert engine.active_lvn == p_mid
                if prox_ticks == 0:
                    assert sweep_lo <= p_mid <= sweep_hi
            else:
                assert events == []
                cleared_now = (px > band_hi) if side is TradeSide.LONG else (px < band_lo)
                if not armed and cleared_now:
                    armed = True
                    armed_by_trade_at = ts
                last_px = px
        else:
            bar_ts = base_ts + timedelta(minutes=minute)
            bar_lo = step_ticks(px, -spread)
            bar_hi = step_ticks(px, spread)
            events = engine.on_1m_bar(
                CandleBar(
                    symbol="2891",
                    timestamp=bar_ts,
                    timeframe_minutes=1,
                    open=px,
                    high=bar_hi,
                    low=bar_lo,
                    close=px,
                    volume=20,
                )
            )
            bar_eligible = armed and (armed_by_trade_at is None or bar_ts >= armed_by_trade_at)
            touched = bar_lo <= band_hi and bar_hi >= band_lo
            if bar_eligible and touched:
                assert [e.event_type for e in events] == [SignalEventType.LVN_ALERT]
                assert events[0].lvn_price == p_mid
                assert engine.active_lvn == p_mid
                if prox_ticks == 0:
                    assert bar_lo <= p_mid <= bar_hi
            else:
                assert events == []
                cleared_now = (bar_hi > band_hi) if side is TradeSide.LONG else (bar_lo < band_lo)
                if not armed and cleared_now:
                    armed = True
                    armed_by_trade_at = None
                last_px = px
            minute += 1

    # Liveness: if still in IMBALANCE_*, strict clearance followed by exact touch MUST alert
    if engine.state in (EngineState.IMBALANCE_LONG, EngineState.IMBALANCE_SHORT):
        if not armed:
            clear_px = step_ticks(band_hi, 1) if side is TradeSide.LONG else step_ticks(band_lo, -1)
            assert (
                engine.on_trade(
                    TradePrint(
                        symbol="2891",
                        timestamp=base_ts + timedelta(minutes=minute + 1),
                        price=clear_px,
                        size=5,
                        volume=5,
                    )
                )
                == []
            )
        retest_ev = engine.on_trade(
            TradePrint(
                symbol="2891",
                timestamp=base_ts + timedelta(minutes=minute + 2),
                price=p_mid,
                size=5,
                volume=5,
            )
        )
        assert [e.event_type for e in retest_ev] == [SignalEventType.LVN_ALERT]
        assert retest_ev[0].lvn_price == p_mid


@settings(max_examples=120, deadline=None)
@given(
    day_specs=st.lists(
        st.tuples(
            st.integers(min_value=50, max_value=90),
            st.integers(min_value=0, max_value=4),
            st.integers(min_value=0, max_value=4),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_prop_untouched_prior_pocs_zero_lookahead_and_touch_elimination(
    day_specs: list[tuple[int, int, int]],
) -> None:
    """compute_untouched_prior_pocs is window-bounded, zero-lookahead, and drops touched POCs."""
    base_day = date(2026, 1, 2)
    all_days = [base_day + timedelta(days=i) for i in range(len(day_specs))]
    bars_by_day: dict[date, list[CandleBar]] = {}
    day_ranges: dict[date, tuple[Decimal, Decimal]] = {}
    day_pocs: dict[date, Decimal] = {}

    for d, (center, lo_off, hi_off) in zip(all_days, day_specs, strict=True):
        c = Decimal(center)
        lo = Decimal(center - lo_off)
        hi = Decimal(center + hi_off)
        ts0 = datetime(d.year, d.month, d.day, 9, 0, tzinfo=TAIPEI_TZ)
        bars = [
            CandleBar(
                symbol="2303",
                timestamp=ts0,
                timeframe_minutes=5,
                open=lo,
                high=hi,
                low=lo,
                close=c,
                volume=100,
            ),
            CandleBar(
                symbol="2303",
                timestamp=ts0 + timedelta(minutes=5),
                timeframe_minutes=5,
                open=c,
                high=c,
                low=c,
                close=c,
                volume=500,
            ),
        ]
        bars_by_day[d] = bars
        day_ranges[d] = (lo, hi)
        vp = build_volume_profile_from_bars(bars)
        assert vp is not None
        day_pocs[d] = vp.poc

    window = all_days[-PRIOR_POC_LOOKBACK_DAYS:]
    result = compute_untouched_prior_pocs(bars_by_day, window)

    # Zero look-ahead: adding a future day outside `window` changes nothing.
    future_day = all_days[-1] + timedelta(days=1)
    extended = {
        **bars_by_day,
        future_day: [
            CandleBar(
                symbol="2303",
                timestamp=datetime(
                    future_day.year, future_day.month, future_day.day, 9, 0, tzinfo=TAIPEI_TZ
                ),
                timeframe_minutes=5,
                open=Decimal("10"),
                high=Decimal("200"),
                low=Decimal("10"),
                close=Decimal("100"),
                volume=99999,
            )
        ],
    }
    assert compute_untouched_prior_pocs(extended, window) == result

    # Sorted, deduplicated, final day's POC always included.
    assert result == sorted(set(result))
    assert day_pocs[window[-1]] in result

    # Every returned POC must match some day in `window` and remain untouched by all later days.
    for poc in result:
        matching_indices = [i for i, d in enumerate(window) if day_pocs[d] == poc]
        assert matching_indices
        latest_idx = matching_indices[-1]
        for later_day in window[latest_idx + 1 :]:
            lo, hi = day_ranges[later_day]
            assert not (lo <= poc <= hi)


@settings(max_examples=120, deadline=None)
@given(
    stop_ticks=st.integers(min_value=2, max_value=8),
    target_ticks=st.integers(min_value=3, max_value=12),
    retest_ticks=st.integers(min_value=1, max_value=6),
    step_deltas=st.lists(
        st.tuples(
            st.integers(min_value=-10, max_value=14),
            st.integers(min_value=0, max_value=5),
            st.integers(min_value=0, max_value=5),
        ),
        min_size=1,
        max_size=10,
    ),
    is_extension=st.booleans(),
)
def test_prop_symbol_auction_engine_long_short_mirror_symmetry(
    stop_ticks: int,
    target_ticks: int,
    retest_ticks: int,
    step_deltas: list[tuple[int, int, int]],
    is_extension: bool,
) -> None:
    """Consolidated LONG/SHORT paths produce exact mirrored events in a uniform tick band."""
    # Pivot 75.0 stays strictly inside the [50, 100) constant 0.1 tick band for all offsets.
    pivot = Decimal("75.0")
    tick = Decimal("0.1")

    def mirror(price: Decimal) -> Decimal:
        return (Decimal("2") * pivot - price).quantize(tick)

    long_entry = pivot + Decimal("2.0")
    short_entry = mirror(long_entry)
    long_stop = long_entry - tick * stop_ticks
    short_stop = mirror(long_stop)
    long_target = None if is_extension else (long_entry + tick * target_ticks)
    short_target = None if long_target is None else mirror(long_target)
    long_retest = long_entry + tick * retest_ticks
    short_retest = mirror(long_retest)
    long_be = long_entry + tick * 2
    short_be = mirror(long_be)

    long_prior = VolumeProfile(
        poc=pivot,
        vah=pivot + tick * 5,
        val=pivot - tick * 5,
        total_volume=1000,
        bins={pivot - tick * 5: 250, pivot: 500, pivot + tick * 5: 250},
    )
    short_prior = VolumeProfile(
        poc=mirror(long_prior.poc),
        vah=mirror(long_prior.val),
        val=mirror(long_prior.vah),
        total_volume=1000,
        bins={mirror(k): v for k, v in long_prior.bins.items()},
    )

    eng_long = SymbolAuctionEngine(
        "2303",
        long_prior,
        prior_pocs=[pivot] if long_target is None else [pivot, long_target],
        orderflow_mode=OrderflowMode.BAR_PROXY,
    )
    eng_short = SymbolAuctionEngine(
        "2303",
        short_prior,
        prior_pocs=[pivot] if short_target is None else [short_target, pivot],
        orderflow_mode=OrderflowMode.BAR_PROXY,
    )
    eng_long.confirm_position_opened(
        ActivePositionPlan(
            side=TradeSide.LONG,
            entry_price=long_entry,
            stop_price=long_stop,
            initial_stop_price=long_stop,
            retest_extreme=long_retest,
            target_poc=long_target,
            is_trend_extension=is_extension,
            cost_adjusted_be=long_be,
        )
    )
    eng_short.confirm_position_opened(
        ActivePositionPlan(
            side=TradeSide.SHORT,
            entry_price=short_entry,
            stop_price=short_stop,
            initial_stop_price=short_stop,
            retest_extreme=short_retest,
            target_poc=short_target,
            is_trend_extension=is_extension,
            cost_adjusted_be=short_be,
        )
    )

    base_ts = datetime(2026, 12, 31, 9, 20, tzinfo=TAIPEI_TZ)
    for idx, (open_off, fav_off, adv_off) in enumerate(step_deltas):
        ts = base_ts + timedelta(minutes=idx)
        l_open = long_entry + tick * open_off
        l_high = l_open + tick * fav_off
        l_low = l_open - tick * adv_off
        l_bar = CandleBar(
            symbol="2303",
            timestamp=ts,
            timeframe_minutes=1,
            open=l_open,
            high=l_high,
            low=l_low,
            close=l_open,
            volume=100,
        )
        s_bar = CandleBar(
            symbol="2303",
            timestamp=ts,
            timeframe_minutes=1,
            open=mirror(l_open),
            high=mirror(l_low),
            low=mirror(l_high),
            close=mirror(l_open),
            volume=100,
        )
        l_events = eng_long.on_1m_bar(l_bar)
        s_events = eng_short.on_1m_bar(s_bar)
        assert [e.event_type for e in l_events] == [e.event_type for e in s_events]
        for le, se in zip(l_events, s_events, strict=True):
            assert se.price == mirror(le.price)
            if le.stop_price is not None:
                assert se.stop_price == mirror(le.stop_price)
        if eng_long.position is None:
            assert eng_short.position is None
            break
        assert eng_short.position is not None
        assert eng_short.position.stop_price == mirror(eng_long.position.stop_price)
        assert eng_short.position.moved_to_be == eng_long.position.moved_to_be


@settings(max_examples=100, deadline=None)
@given(
    side=st.sampled_from([TradeSide.LONG, TradeSide.SHORT]),
    raw_entry=st.integers(min_value=20, max_value=80),
    stop_ticks=st.integers(min_value=1, max_value=10),
    exit_offset_ticks=st.integers(min_value=-10, max_value=15),
    exit_type=st.sampled_from(
        [
            SignalEventType.STOP_LOSS,
            SignalEventType.TAKE_PROFIT_POC,
            SignalEventType.TRAILING_STOP,
            SignalEventType.EOD_FLATTEN,
        ]
    ),
)
def test_prop_shared_intraday_lifecycle_live_and_backtest_parity(
    side: TradeSide,
    raw_entry: int,
    stop_ticks: int,
    exit_offset_ticks: int,
    exit_type: SignalEventType,
) -> None:
    """apply_intraday_position_event produces identical PnL and risk state for LIVE & BACKTEST."""
    from stockpulse.config import AppSettings, StrategyMode

    entry = round_to_tick(Decimal(raw_entry), "nearest")
    stop = step_ticks(entry, -stop_ticks if side is TradeSide.LONG else stop_ticks)
    exit_px = step_ticks(entry, exit_offset_ticks)
    if stop <= Decimal("0") or exit_px <= Decimal("0"):
        return

    day = date(2026, 12, 30)
    t0 = datetime(2026, 12, 30, 9, 30, tzinfo=TAIPEI_TZ)
    t1 = datetime(2026, 12, 30, 10, 0, tzinfo=TAIPEI_TZ)
    prior = VolumeProfile(
        poc=entry,
        vah=step_ticks(entry, 2),
        val=max(Decimal("0.01"), step_ticks(entry, -2)),
        total_volume=1000,
        bins={entry: 1000},
    )
    app_settings = AppSettings(
        strategy_mode=StrategyMode.INTRADAY,
        account_equity=Decimal("1000000"),
        allow_odd_lot=False,
    )

    results = {}
    for mode in ("LIVE", "BACKTEST"):
        eng = SymbolAuctionEngine("2303", prior)
        risk = IntradayRiskEngine(Decimal("1000000"), day)
        entry_ev = SignalEvent(
            timestamp=t0,
            symbol="2303",
            event_type=SignalEventType.ENTRY_TRIGGER,
            side=side,
            price=entry,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            stop_price=stop,
        )
        s1 = apply_intraday_position_event(
            entry_ev,
            open_trade=None,
            engine=eng,
            risk_engine=risk,
            board_lot=BOARD_LOT_SHARES,
            settings=app_settings,
            mode=mode,
            trade_date=day,
        )
        if not s1.opened:
            assert s1.open_trade is None
            assert eng.position is None
            assert risk.open_risk_total == Decimal("0")
            results[mode] = (None, risk.state.realized_pnl)
            continue

        assert s1.open_trade is not None
        assert eng.position is not None
        assert risk.open_risk_total == s1.open_trade.max_loss

        exit_ev = SignalEvent(
            timestamp=t1,
            symbol="2303",
            event_type=exit_type,
            side=side,
            price=exit_px,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            stop_price=stop,
        )
        s2 = apply_intraday_position_event(
            exit_ev,
            open_trade=s1.open_trade,
            engine=eng,
            risk_engine=risk,
            board_lot=BOARD_LOT_SHARES,
            settings=app_settings,
            mode=mode,
            trade_date=day,
        )
        assert s2.open_trade is None
        assert s2.closed_trade is not None
        assert s2.closed_trade.mode == mode
        assert eng.position is None
        assert risk.open_risk_total == Decimal("0")
        assert risk.open_notional_total == Decimal("0")
        assert risk.state.realized_pnl == s2.closed_trade.net_pnl
        results[mode] = (s2.closed_trade.net_pnl, risk.state.realized_pnl)

    assert results["LIVE"] == results["BACKTEST"]

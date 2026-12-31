from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from stockpulse.engine.state_machine import SignalEventType
from stockpulse.engine.swing_machine import SwingAuctionEngine
from stockpulse.engine.volume_profile import VolumeProfile
from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import CandleBar, OrderflowMode, TradePrint, TradeSide
from stockpulse.market.ticks import is_valid_tick, round_to_tick, step_ticks
from stockpulse.risk.engine import (
    DEFAULT_FEE_DISCOUNT,
    DEFAULT_ODD_LOT_MIN_COMMISSION,
    calculate_leg_commission,
    calculate_sell_tax,
    calculate_trade_pnl,
    compute_cost_adjusted_be,
)
from stockpulse.risk.swing import OpenSwingPosition, SwingRiskEngine

_EXIT_EVENTS = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.BALANCE_RETURN_EXIT,
    }
)


def _sample_weekly_profile(vah: Decimal = Decimal("100")) -> VolumeProfile:
    val = vah - Decimal("4")
    poc = vah - Decimal("2")
    return VolumeProfile(
        bins={val: 100, poc: 500, vah: 100},
        poc=poc,
        vah=vah,
        val=val,
        total_volume=700,
    )


def _bar(
    symbol: str,
    trade_date: date,
    hour: int,
    minute: int,
    o: Decimal,
    h: Decimal,
    low: Decimal,
    c: Decimal,
    tf: int = 15,
    vol: int = 100,
) -> CandleBar:
    return CandleBar(
        symbol=symbol,
        timestamp=datetime(
            trade_date.year, trade_date.month, trade_date.day, hour, minute, tzinfo=TAIPEI_TZ
        ),
        timeframe_minutes=tf,
        open=o,
        high=h,
        low=low,
        close=c,
        volume=vol,
    )


@settings(max_examples=150, deadline=None)
@given(
    symbol=st.sampled_from(["2330", "0050", "2317", "00878", "2454"]),
    raw_entry=st.integers(min_value=15, max_value=1200),
    shares=st.one_of(
        st.integers(min_value=1, max_value=999),
        st.sampled_from([999, 1000, 1001, 2000]),
    ),
    fee_discount_bps=st.integers(min_value=10, max_value=100),
    odd_min_fee=st.sampled_from([Decimal("0"), Decimal("1"), Decimal("20")]),
)
def test_prop_cost_adjusted_be_tightest_tick_and_etf_tax_dominance(
    symbol: str,
    raw_entry: int,
    shares: int,
    fee_discount_bps: int,
    odd_min_fee: Decimal,
) -> None:
    """Cost-Adjusted BE is the tightest valid TW tick with net PnL >= 0; ETF tax <= equity tax."""
    entry = round_to_tick(Decimal(raw_entry), "nearest")
    discount = Decimal(fee_discount_bps) / Decimal("100")

    be = compute_cost_adjusted_be(
        TradeSide.LONG,
        entry,
        shares,
        discount,
        symbol=symbol,
        day_trade=False,
        odd_lot_min_commission=odd_min_fee,
    )
    assert is_valid_tick(be)
    assert be >= entry

    _, _, net_at_be = calculate_trade_pnl(
        TradeSide.LONG,
        entry,
        be,
        shares,
        discount,
        symbol=symbol,
        day_trade=False,
        odd_lot_min_commission=odd_min_fee,
    )
    assert net_at_be >= Decimal("0")

    one_tick_below = step_ticks(be, -1)
    if one_tick_below >= entry:
        _, _, net_below = calculate_trade_pnl(
            TradeSide.LONG,
            entry,
            one_tick_below,
            shares,
            discount,
            symbol=symbol,
            day_trade=False,
            odd_lot_min_commission=odd_min_fee,
        )
        assert net_below < Decimal("0")

    sell_notional = entry * Decimal(shares)
    etf_tax = calculate_sell_tax(sell_notional, symbol="0050", day_trade=False)
    equity_tax = calculate_sell_tax(sell_notional, symbol="2330", day_trade=False)
    assert etf_tax <= equity_tax


@settings(max_examples=120, deadline=None)
@given(
    t0_lows=st.lists(st.integers(min_value=80, max_value=115), min_size=1, max_size=5),
    t1_open_raw=st.integers(min_value=80, max_value=125),
    t1_high_delta=st.integers(min_value=0, max_value=15),
    t1_low_delta=st.integers(min_value=0, max_value=15),
)
def test_prop_swing_engine_t0_lock_t1_gap_and_monotonic_stop(
    t0_lows: list[int],
    t1_open_raw: int,
    t1_high_delta: int,
    t1_low_delta: int,
) -> None:
    """Never exit on T+0; exit T+1 at exact open on gap/lock; never lower stops."""
    entry_date = date(2026, 3, 2)
    next_date = date(2026, 3, 3)
    entry_price = Decimal("105")
    stop_price = Decimal("100")
    be_price = Decimal("106")
    target_price = Decimal("120")

    engine = SwingAuctionEngine(
        "2330",
        _sample_weekly_profile(Decimal("100")),
        orderflow_mode=OrderflowMode.BAR_PROXY,
    )
    engine.confirm_position_opened(
        entry_price=entry_price,
        stop_price=stop_price,
        entry_date=entry_date,
        cost_adjusted_be=be_price,
        target_price=target_price,
        is_trend_extension=False,
        retest_swing_high=Decimal("108"),
    )

    prev_stop = stop_price
    t0_lock_count = 0
    for idx, raw_low in enumerate(t0_lows):
        low = round_to_tick(Decimal(raw_low), "down")
        high = max(low, Decimal("110"))
        o = min(high, max(low, Decimal("105")))
        c = min(high, max(low, Decimal("104")))
        events = engine.on_15m_bar(_bar("2330", entry_date, 10, idx * 15 % 60, o, high, low, c))
        for ev in events:
            assert ev.event_type not in _EXIT_EVENTS
            if ev.event_type is SignalEventType.STOP_BREACHED_T0_LOCKED:
                t0_lock_count += 1
        assert engine.active_position is not None
        assert engine.active_position.stop_price >= prev_stop
        prev_stop = engine.active_position.stop_price

    assert t0_lock_count <= 1
    expected_locked = any(round_to_tick(Decimal(x), "down") <= stop_price for x in t0_lows)
    assert engine.active_position is not None
    assert engine.active_position.t0_stop_breached is expected_locked

    # Advance to T+1 open bar
    t1_open = round_to_tick(Decimal(t1_open_raw), "nearest")
    t1_high = round_to_tick(t1_open + Decimal(t1_high_delta), "up")
    t1_low = max(Decimal("1"), round_to_tick(t1_open - Decimal(t1_low_delta), "down"))
    t1_close = min(t1_high, max(t1_low, t1_open))
    stop_before_t1 = engine.active_position.stop_price
    t1_events = engine.on_15m_bar(_bar("2330", next_date, 9, 0, t1_open, t1_high, t1_low, t1_close))

    if expected_locked or t1_open <= stop_before_t1:
        assert len(t1_events) == 1
        assert t1_events[0].event_type is SignalEventType.STOP_LOSS
        assert t1_events[0].price == t1_open
    else:
        for ev in t1_events:
            if ev.event_type is SignalEventType.MOVE_TO_BE:
                assert engine.active_position is not None
                assert engine.active_position.stop_price >= stop_before_t1
                assert engine.active_position.stop_price < t1_high


@settings(max_examples=120, deadline=None)
@given(
    raw_entry=st.integers(min_value=20, max_value=120),
    stop_ticks=st.integers(min_value=2, max_value=10),
    retest_offset_ticks=st.integers(min_value=-1, max_value=5),
    price_offsets=st.lists(st.integers(min_value=-8, max_value=10), min_size=1, max_size=10),
)
def test_prop_swing_move_to_be_strictly_protective_below_trigger_high(
    raw_entry: int,
    stop_ticks: int,
    retest_offset_ticks: int,
    price_offsets: list[int],
) -> None:
    """Swing MOVE_TO_BE never places cost_adjusted_be at or above the triggering market price."""
    entry = round_to_tick(Decimal(raw_entry), "nearest")
    stop = step_ticks(entry, -stop_ticks)
    if stop <= Decimal("0"):
        return
    be_price = compute_cost_adjusted_be(
        TradeSide.LONG,
        entry,
        1000,
        DEFAULT_FEE_DISCOUNT,
        day_trade=False,
        symbol="2891",
    )
    retest_high = step_ticks(entry, retest_offset_ticks)
    if retest_high <= Decimal("0"):
        return

    entry_date = date(2026, 3, 2)
    t1_date = date(2026, 3, 3)
    engine = SwingAuctionEngine(
        "2891",
        _sample_weekly_profile(entry),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
    )
    engine.confirm_position_opened(
        entry_price=entry,
        stop_price=stop,
        entry_date=entry_date,
        cost_adjusted_be=be_price,
        target_price=None,
        is_trend_extension=True,
        retest_swing_high=retest_high,
    )

    for idx, off in enumerate(price_offsets):
        if engine.active_position is None:
            break
        prior_stop = engine.active_position.stop_price
        try:
            px = step_ticks(entry, off)
        except ValueError:
            continue
        if px <= Decimal("0"):
            continue
        ts = datetime(t1_date.year, t1_date.month, t1_date.day, 9, idx, tzinfo=TAIPEI_TZ)
        events = engine.on_trade(
            TradePrint(symbol="2891", timestamp=ts, price=px, size=1, volume=1)
        )
        for ev in events:
            if ev.event_type is SignalEventType.MOVE_TO_BE:
                assert engine.active_position is not None
                assert engine.active_position.stop_price == be_price
                assert engine.active_position.stop_price > prior_stop
                assert engine.active_position.stop_price < px
                # Repeating the exact triggering print must not immediately stop out
                follow = engine.on_trade(
                    TradePrint(
                        symbol="2891",
                        timestamp=ts + timedelta(seconds=1),
                        price=px,
                        size=1,
                        volume=1,
                    )
                )
                assert all(ev2.event_type is not SignalEventType.STOP_LOSS for ev2 in follow)
            elif ev.event_type in (SignalEventType.STOP_LOSS, SignalEventType.TRAILING_STOP):
                assert engine.active_position is None
                assert ev.price <= prior_stop
                assert ev.price == px


class CashSwingSystemStateMachine(RuleBasedStateMachine):
    """Cross-seam stateful model checking SwingRiskEngine + SwingAuctionEngine invariants."""

    def __init__(self) -> None:
        super().__init__()
        self.starting_equity = Decimal("100000")
        self.risk = SwingRiskEngine(self.starting_equity)
        self.current_date = date(2026, 3, 2)
        self.engines: dict[str, SwingAuctionEngine] = {
            sym: SwingAuctionEngine(
                sym,
                _sample_weekly_profile(Decimal("100")),
                orderflow_mode=OrderflowMode.BAR_PROXY,
            )
            for sym in ("0050", "2330", "2317", "2308")
        }

    @rule(
        symbol=st.sampled_from(["0050", "2330", "2317", "2308"]),
        entry_raw=st.integers(min_value=40, max_value=300),
        stop_ticks=st.integers(min_value=1, max_value=15),
    )
    def try_open(self, symbol: str, entry_raw: int, stop_ticks: int) -> None:
        entry = round_to_tick(Decimal(entry_raw), "nearest")
        stop = entry
        for _ in range(stop_ticks):
            try:
                stop = step_ticks(stop, -1)
            except ValueError:
                return
        if stop <= Decimal("0") or stop >= entry:
            return

        cash_cap_before = self.risk.effective_cash_cap
        risk_budget_before = self.risk.active_trade_risk_budget()
        decision = self.risk.evaluate_entry(
            symbol,
            TradeSide.LONG,
            entry,
            stop,
            allow_odd_lot=True,
            fee_discount=DEFAULT_FEE_DISCOUNT,
            odd_lot_min_commission=DEFAULT_ODD_LOT_MIN_COMMISSION,
        )

        if self.risk.state.halted:
            assert not decision.approved
            assert decision.reject_reason == "PORTFOLIO_DRAWDOWN_HALT"
            return

        if symbol in self.risk.state.open_positions:
            assert not decision.approved
            assert decision.reject_reason == "DUPLICATE_SYMBOL_POSITION"
            return

        if len(self.risk.state.open_positions) >= self.risk.state.max_positions:
            assert not decision.approved
            assert decision.reject_reason == "MAX_POSITIONS_REACHED"
            return

        if not decision.approved:
            return

        assert decision.shares >= 1
        assert decision.cost_basis <= cash_cap_before
        assert decision.estimated_max_loss <= risk_budget_before
        assert decision.cost_adjusted_be is not None

        buy_fee = calculate_leg_commission(
            entry * Decimal(decision.shares),
            DEFAULT_FEE_DISCOUNT,
            is_odd_lot=decision.shares < 1000,
            odd_lot_min_commission=DEFAULT_ODD_LOT_MIN_COMMISSION,
        )
        assert decision.cost_basis == entry * Decimal(decision.shares) + buy_fee

        pos = OpenSwingPosition(
            symbol=symbol,
            shares=decision.shares,
            entry_price=entry,
            stop_price=stop,
            entry_date=self.current_date,
            cost_basis=decision.cost_basis,
            risk_amount=decision.estimated_max_loss,
            cost_adjusted_be=decision.cost_adjusted_be,
        )
        self.risk.register_open_position(pos)
        self.engines[symbol].confirm_position_opened(
            entry_price=entry,
            stop_price=stop,
            entry_date=self.current_date,
            cost_adjusted_be=decision.cost_adjusted_be,
            retest_swing_high=step_ticks(entry, 2),
        )

    @rule(symbol=st.sampled_from(["0050", "2330", "2317", "2308"]))
    def refuse_same_day_close(self, symbol: str) -> None:
        pos = self.risk.state.open_positions.get(symbol)
        if pos is None or self.current_date > pos.entry_date:
            return
        snapshot = self.risk.state.model_copy(deep=True)
        with pytest.raises(ValueError, match="T0_SELL_FORBIDDEN"):
            self.risk.record_closed_trade(symbol, self.current_date, Decimal("-100"))
        assert self.risk.state == snapshot

    @rule()
    def advance_trading_day(self) -> None:
        self.current_date += timedelta(days=1)

    @rule(
        symbol=st.sampled_from(["0050", "2330", "2317", "2308"]),
        pnl_pct_bps=st.integers(min_value=-4000, max_value=1500),
    )
    def close_eligible_position(self, symbol: str, pnl_pct_bps: int) -> None:
        pos = self.risk.state.open_positions.get(symbol)
        if pos is None or self.current_date <= pos.entry_date:
            return
        factor = Decimal("1") + (Decimal(pnl_pct_bps) / Decimal("10000"))
        exit_price = max(Decimal("1"), round_to_tick(pos.entry_price * factor, "nearest"))
        _, _, net_pnl = calculate_trade_pnl(
            TradeSide.LONG,
            pos.entry_price,
            exit_price,
            pos.shares,
            DEFAULT_FEE_DISCOUNT,
            symbol=symbol,
            day_trade=False,
            odd_lot_min_commission=DEFAULT_ODD_LOT_MIN_COMMISSION,
        )
        trades_before = self.risk.state.trades_closed
        self.risk.record_closed_trade(symbol, self.current_date, net_pnl)
        self.engines[symbol].mark_position_closed()
        assert symbol not in self.risk.state.open_positions
        assert self.risk.state.trades_closed == trades_before + 1

    @rule()
    def reset_halt_when_halted(self) -> None:
        if not self.risk.state.halted:
            return
        self.risk.reset_drawdown_halt()
        assert not self.risk.state.halted
        assert self.risk.state.high_water_mark == self.risk.state.equity

    @invariant()
    def check_global_invariants(self) -> None:
        state = self.risk.state
        assert state.equity == state.starting_equity + state.realized_pnl
        assert self.risk.open_cost_basis <= state.equity
        assert self.risk.available_cash >= Decimal("0")
        assert len(state.open_positions) <= state.max_positions
        assert state.high_water_mark >= state.equity
        if state.high_water_mark > Decimal("0") and (
            state.high_water_mark - state.equity
        ) >= (state.high_water_mark * state.max_drawdown_pct):
            assert state.halted
            assert state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"
        for sym, engine in self.engines.items():
            in_risk = sym in state.open_positions
            assert (engine.active_position is not None) is in_risk


@settings(max_examples=100, deadline=None)
@given(
    starting_equity=st.integers(min_value=30000, max_value=500000),
    pnls=st.lists(st.integers(min_value=-15000, max_value=10000), min_size=1, max_size=12),
)
def test_prop_drawdown_halt_monotone_and_rebase(
    starting_equity: int,
    pnls: list[int],
) -> None:
    """Drawdown halt triggers iff realized drawdown >= max_drawdown_pct and stays monotone."""
    engine = SwingRiskEngine(Decimal(starting_equity))
    day = date(2026, 3, 2)
    ever_halted = False
    for raw_pnl in pnls:
        day += timedelta(days=1)
        engine.record_closed_trade("2330", day, Decimal(raw_pnl))
        state = engine.state
        if state.high_water_mark > Decimal("0") and (
            state.high_water_mark - state.equity
        ) >= (state.high_water_mark * state.max_drawdown_pct):
            assert state.halted
            assert state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"
            ever_halted = True
        if ever_halted:
            assert state.halted
            decision = engine.evaluate_entry(
                "0050", TradeSide.LONG, Decimal("100"), Decimal("98")
            )
            assert not decision.approved
            assert decision.reject_reason == "PORTFOLIO_DRAWDOWN_HALT"


TestCashSwingSystemModel = CashSwingSystemStateMachine.TestCase
TestCashSwingSystemModel.settings = settings(
    max_examples=80,
    stateful_step_count=25,
    deadline=None,
)

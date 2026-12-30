from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stockpulse.market.models import TradeSide
from stockpulse.market.ticks import is_valid_tick, round_to_tick, step_ticks
from stockpulse.risk import (
    BOARD_LOT_SHARES,
    DEFAULT_ODD_LOT_MIN_COMMISSION,
    DEFAULT_SWING_MAX_DRAWDOWN_PCT,
    DEFAULT_SWING_MAX_POSITIONS,
    DEFAULT_SWING_RISK_PCT,
    EQUITY_SELL_TAX_RATE,
    ETF_SELL_TAX_RATE,
    OpenSwingPosition,
    PortfolioRiskState,
    SwingRiskEngine,
    SwingSizingDecision,
    calculate_leg_commission,
    calculate_sell_tax,
    calculate_trade_pnl,
    compute_cost_adjusted_be,
    is_tw_etf_symbol,
)


def test_swing_exports_and_exact_decimal_defaults() -> None:
    assert isinstance(DEFAULT_SWING_RISK_PCT, Decimal)
    assert str(DEFAULT_SWING_RISK_PCT) == "0.01"
    assert isinstance(DEFAULT_SWING_MAX_DRAWDOWN_PCT, Decimal)
    assert str(DEFAULT_SWING_MAX_DRAWDOWN_PCT) == "0.06"
    assert DEFAULT_SWING_MAX_POSITIONS == 3
    assert str(DEFAULT_ODD_LOT_MIN_COMMISSION) == "1"
    assert str(EQUITY_SELL_TAX_RATE) == "0.003"
    assert str(ETF_SELL_TAX_RATE) == "0.001"
    assert is_tw_etf_symbol("0050") is True
    assert calculate_sell_tax(Decimal("10000"), day_trade=False, symbol="0050") == Decimal("10")


def test_sizing_cash_capped_includes_buy_commission() -> None:
    # Equity = 100,000; max_positions = 3 -> cash_cap = 33,333.333...
    # Risk budget = 1,000. Tight stop (100 -> 99.5) allows ~1000 shares by risk,
    # so Cash Buying Power caps the position strictly <= 33,333.333... including buy fee.
    engine = SwingRiskEngine(Decimal("100000"))
    decision = engine.evaluate_entry(
        "2330",
        TradeSide.LONG,
        Decimal("100"),
        Decimal("99.5"),
        fee_discount=Decimal("0.28"),
    )
    assert isinstance(decision, SwingSizingDecision)
    assert decision.approved is True
    assert decision.is_odd_lot is True
    assert decision.lots == 0
    assert decision.cash_cap == Decimal("100000") / Decimal("3")
    expected_buy_comm = calculate_leg_commission(
        Decimal("100") * Decimal(decision.shares),
        Decimal("0.28"),
        is_odd_lot=True,
    )
    assert decision.buy_commission == expected_buy_comm
    assert decision.cost_basis == Decimal("100") * Decimal(decision.shares) + expected_buy_comm
    assert decision.cost_basis <= decision.cash_cap
    assert decision.estimated_max_loss <= decision.risk_budget

    # 333 * 100 + ceil(33300 * 0.001425 * 0.28) = 33300 + 14 = 33314 <= 33333.33...
    # 334 * 100 + 14 = 33414 > 33333.33...
    assert decision.shares == 333
    assert decision.cost_basis == Decimal("33314")
    assert decision.cost_adjusted_be == compute_cost_adjusted_be(
        TradeSide.LONG,
        Decimal("100"),
        333,
        Decimal("0.28"),
        day_trade=False,
        symbol="2330",
    )


def test_sizing_risk_capped_differs_between_etf_and_regular_stock() -> None:
    # Equity = 100,000; risk_budget = 1,000; cash_cap = 33,333.33...
    # Wide stop: entry = 100, stop = 80 (price risk = 20/share)
    # 49 shares * 20 = 980 price risk + fees/tax:
    #   2330 (0.30% sell tax): buy_comm=ceil(4900*0.000399)=2, sell_comm=ceil(3920*0.000399)=2,
    #     tax=ceil(3920*0.003)=12 -> total_loss=996 <= 1000
    #   50 shares -> 1000 + fees > 1000
    engine = SwingRiskEngine(Decimal("100000"))
    stock_dec = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("100"), Decimal("80"))
    etf_dec = engine.evaluate_entry("0050", TradeSide.LONG, Decimal("100"), Decimal("80"))
    assert stock_dec.approved is True
    assert etf_dec.approved is True
    assert stock_dec.shares == 49
    assert etf_dec.shares == 49
    assert stock_dec.estimated_max_loss == Decimal("996")
    # 0050 (0.10% sell tax): tax=ceil(3920*0.001)=4 -> total_loss=988
    assert etf_dec.estimated_max_loss == Decimal("988")
    assert etf_dec.estimated_max_loss < stock_dec.estimated_max_loss


def test_sizing_board_lot_only_and_available_cash_cap() -> None:
    engine = SwingRiskEngine(Decimal("100000"))
    # With allow_odd_lot=False, 1000 @ 100 costs 100,040 > cash_cap 33,333.33
    rejected = engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("99"), allow_odd_lot=False
    )
    assert rejected.approved is False
    assert rejected.reject_reason == "INSUFFICIENT_CASH_FOR_MIN_UNIT"

    # Low-priced stock 1000 @ 20 costs 20,020 <= 33,333.33 and stop 19.5 loss ~580 <= 1000
    approved = engine.evaluate_entry(
        "2317", TradeSide.LONG, Decimal("20"), Decimal("19.5"), allow_odd_lot=False
    )
    assert approved.approved is True
    assert approved.shares == 1000
    assert approved.lots == 1
    assert approved.is_odd_lot is False
    assert approved.buy_commission == Decimal("20")
    assert approved.cost_basis == Decimal("20020")

    # Total cash cap across 3 positions never exceeds 100% equity
    engine.register_open_position(
        OpenSwingPosition(
            symbol="2330",
            entry_date=date(2026, 1, 5),
            entry_price=Decimal("100"),
            stop_price=Decimal("97"),
            shares=333,
            cost_basis=Decimal("33314"),
            risk_amount=Decimal("1000"),
        )
    )
    engine.register_open_position(
        OpenSwingPosition(
            symbol="2317",
            entry_date=date(2026, 1, 5),
            entry_price=Decimal("100"),
            stop_price=Decimal("97"),
            shares=333,
            cost_basis=Decimal("33314"),
            risk_amount=Decimal("1000"),
        )
    )
    assert engine.available_cash == Decimal("100000") - Decimal("66628")
    third = engine.evaluate_entry("0050", TradeSide.LONG, Decimal("100"), Decimal("99.5"))
    assert third.approved is True
    assert third.cost_basis <= engine.available_cash
    assert engine.open_cost_basis + third.cost_basis <= engine.state.equity


def test_sizing_all_negative_rejections() -> None:
    engine = SwingRiskEngine(Decimal("100000"))

    short_dec = engine.evaluate_entry("2330", TradeSide.SHORT, Decimal("100"), Decimal("101"))
    assert short_dec.approved is False
    assert short_dec.reject_reason == "SHORT_FORBIDDEN_IN_SWING"

    zero_price = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("0"), Decimal("99"))
    assert zero_price.approved is False
    assert zero_price.reject_reason == "NON_POSITIVE_PRICE"

    neg_stop = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("100"), Decimal("-5"))
    assert neg_stop.approved is False
    assert neg_stop.reject_reason == "NON_POSITIVE_PRICE"

    nan_price = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("NaN"), Decimal("99"))
    assert nan_price.approved is False
    assert nan_price.reject_reason == "NON_POSITIVE_PRICE"

    eq_stop = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("100"), Decimal("100"))
    assert eq_stop.approved is False
    assert eq_stop.reject_reason == "INVALID_STOP_SIDE"

    above_stop = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("100"), Decimal("105"))
    assert above_stop.approved is False
    assert above_stop.reject_reason == "INVALID_STOP_SIDE"

    # Single share costs 40,000 > cash_cap 33,333.33
    no_cash = engine.evaluate_entry("2454", TradeSide.LONG, Decimal("40000"), Decimal("39900"))
    assert no_cash.approved is False
    assert no_cash.reject_reason == "INSUFFICIENT_CASH_FOR_MIN_UNIT"

    # Single share @ 2,000 fits cash_cap, but stop @ 500 loses > 1,000 risk_budget
    no_risk = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("2000"), Decimal("500"))
    assert no_risk.approved is False
    assert no_risk.reject_reason == "INSUFFICIENT_RISK_BUDGET_FOR_MIN_UNIT"

    # Duplicate symbol & max positions
    for idx, sym in enumerate(("2330", "2317", "0050")):
        engine.register_open_position(
            OpenSwingPosition(
                symbol=sym,
                entry_date=date(2026, 1, 5),
                entry_price=Decimal("100"),
                stop_price=Decimal("95"),
                shares=100,
                cost_basis=Decimal("10004"),
                risk_amount=Decimal("500"),
            )
        )
        if idx == 0:
            dup = engine.evaluate_entry("2330", TradeSide.LONG, Decimal("100"), Decimal("95"))
            assert dup.approved is False
            assert dup.reject_reason == "DUPLICATE_SYMBOL_POSITION"

    max_pos = engine.evaluate_entry("2308", TradeSide.LONG, Decimal("100"), Decimal("95"))
    assert max_pos.approved is False
    assert max_pos.reject_reason == "MAX_POSITIONS_REACHED"


def test_total_open_risk_cap_and_register_validation() -> None:
    engine = SwingRiskEngine(Decimal("100000"))
    engine.register_open_position(
        OpenSwingPosition(
            symbol="2330",
            entry_date=date(2026, 1, 5),
            entry_price=Decimal("100"),
            stop_price=Decimal("90"),
            shares=200,
            cost_basis=Decimal("20008"),
            risk_amount=Decimal("2500"),
        )
    )
    # Max total open risk = 100,000 * 0.01 * 3 = 3,000; remaining = 500
    assert engine.active_trade_risk_budget() == Decimal("500")
    dec = engine.evaluate_entry("0050", TradeSide.LONG, Decimal("100"), Decimal("95"))
    assert dec.approved is True
    assert dec.risk_budget == Decimal("500")
    assert dec.estimated_max_loss <= Decimal("500")

    with pytest.raises(ValueError, match="DUPLICATE_SYMBOL_POSITION"):
        engine.register_open_position(
            OpenSwingPosition(
                symbol="2330",
                entry_date=date(2026, 1, 6),
                entry_price=Decimal("100"),
                stop_price=Decimal("95"),
                shares=10,
                cost_basis=Decimal("1001"),
                risk_amount=Decimal("50"),
            )
        )

    with pytest.raises(ValueError, match="INVALID_STOP_SIDE"):
        engine.register_open_position(
            OpenSwingPosition(
                symbol="2317",
                entry_date=date(2026, 1, 6),
                entry_price=Decimal("100"),
                stop_price=Decimal("100"),
                shares=10,
                cost_basis=Decimal("1001"),
                risk_amount=Decimal("0"),
            )
        )

    with pytest.raises(ValueError, match="INSUFFICIENT_CASH_FOR_POSITION"):
        engine.register_open_position(
            OpenSwingPosition(
                symbol="2317",
                entry_date=date(2026, 1, 6),
                entry_price=Decimal("900"),
                stop_price=Decimal("890"),
                shares=100,
                cost_basis=Decimal("90036"),
                risk_amount=Decimal("1000"),
            )
        )


def test_t1_sellability_enforced_without_mutating_state() -> None:
    engine = SwingRiskEngine(Decimal("100000"))
    engine.register_open_position(
        OpenSwingPosition(
            symbol="2330",
            entry_date=date(2026, 1, 5),
            entry_price=Decimal("100"),
            stop_price=Decimal("95"),
            shares=100,
            cost_basis=Decimal("10004"),
            risk_amount=Decimal("550"),
        )
    )

    with pytest.raises(ValueError, match="T0_SELL_FORBIDDEN"):
        engine.record_closed_trade("2330", date(2026, 1, 5), Decimal("-500"))
    with pytest.raises(ValueError, match="T0_SELL_FORBIDDEN"):
        engine.record_closed_trade("2330", date(2026, 1, 4), Decimal("-500"))

    # State untouched after rejected T+0 closes
    assert "2330" in engine.state.open_positions
    assert engine.state.equity == Decimal("100000")
    assert engine.state.trades_closed == 0

    # Valid T+1 close clears position and updates equity/HWM
    state = engine.record_closed_trade("2330", date(2026, 1, 6), Decimal("1500"))
    assert "2330" not in state.open_positions
    assert state.equity == Decimal("101500")
    assert state.high_water_mark == Decimal("101500")
    assert state.realized_pnl == Decimal("1500")
    assert state.trades_closed == 1


def test_portfolio_drawdown_halt_monotone_and_manual_reset() -> None:
    engine = SwingRiskEngine(Decimal("100000"))
    # Profit raises HWM to 120,000 -> 6.0% drawdown halt triggers at loss >= 7,200 (equity 112,800)
    engine.record_closed_trade("0050", date(2026, 1, 6), Decimal("20000"))
    assert engine.state.high_water_mark == Decimal("120000")
    assert engine.state.halted is False

    # Drawdown 7,199 (5.999%) does NOT halt
    engine.record_closed_trade("2330", date(2026, 1, 7), Decimal("-7199"))
    assert engine.state.halted is False
    assert engine.current_drawdown_pct == Decimal("7199") / Decimal("120000")

    # One more TWD loss hits exact 6.0% drawdown -> PORTFOLIO_DRAWDOWN_HALT
    state = engine.record_closed_trade("2317", date(2026, 1, 8), Decimal("-1"))
    assert state.halted is True
    assert state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"
    assert state.equity == Decimal("112800")

    # Blocked entry and open registration
    blocked = engine.evaluate_entry("2308", TradeSide.LONG, Decimal("100"), Decimal("95"))
    assert blocked.approved is False
    assert blocked.reject_reason == "PORTFOLIO_DRAWDOWN_HALT"
    assert engine.active_trade_risk_budget() == Decimal("0")

    with pytest.raises(ValueError, match="PORTFOLIO_DRAWDOWN_HALT"):
        engine.register_open_position(
            OpenSwingPosition(
                symbol="2308",
                entry_date=date(2026, 1, 9),
                entry_price=Decimal("100"),
                stop_price=Decimal("95"),
                shares=100,
                cost_basis=Decimal("10004"),
                risk_amount=Decimal("500"),
            )
        )

    # Monotone: closing a winner does NOT unhalt
    state = engine.record_closed_trade("2454", date(2026, 1, 9), Decimal("5000"))
    assert state.halted is True
    assert state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"
    assert state.equity == Decimal("117800")

    # Explicit reset clears halt and rebases HWM to current equity
    reset = engine.reset_drawdown_halt()
    assert reset.halted is False
    assert reset.halt_reason is None
    assert reset.high_water_mark == Decimal("117800")
    assert engine.current_drawdown_pct == Decimal("0")
    reopened = engine.evaluate_entry("2308", TradeSide.LONG, Decimal("100"), Decimal("95"))
    assert reopened.approved is True

    # New 6.0% drawdown from rebased HWM (117,800 * 0.06 = 7,068) halts again
    engine.record_closed_trade("2308", date(2026, 1, 10), Decimal("-7068"))
    assert engine.state.halted is True
    assert engine.state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"


def test_from_state_roundtrip_and_update_open_stop() -> None:
    pos = OpenSwingPosition(
        symbol="0050",
        entry_date=date(2026, 1, 5),
        entry_price=Decimal("180"),
        stop_price=Decimal("175"),
        shares=100,
        cost_basis=Decimal("18008"),
        risk_amount=Decimal("550"),
        target_price=Decimal("195"),
    )
    state = PortfolioRiskState(
        starting_equity=Decimal("100000"),
        equity=Decimal("100000"),
        high_water_mark=Decimal("100000"),
        open_positions={"0050": pos},
    )
    engine = SwingRiskEngine.from_state(state)
    # Deep copy prevents mutating original state object
    updated = engine.update_open_stop("0050", Decimal("181"), new_risk_amount=Decimal("0"))
    assert updated.stop_price == Decimal("181")
    assert updated.risk_amount == Decimal("0")
    assert state.open_positions["0050"].stop_price == Decimal("175")


@settings(max_examples=200, deadline=None)
@given(
    equity=st.integers(min_value=30_000, max_value=2_000_000).map(Decimal),
    symbol=st.sampled_from(["0050", "2330", "2317", "2308", "2454"]),
    entry_price=st.decimals(
        min_value=Decimal("10"),
        max_value=Decimal("1500"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ).map(lambda p: round_to_tick(p, "nearest")),
    stop_ticks=st.integers(min_value=1, max_value=20),
    allow_odd_lot=st.booleans(),
    fee_discount=st.decimals(
        min_value=Decimal("0.10"),
        max_value=Decimal("1.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_prop_swing_sizing_cash_and_risk_invariants(
    equity: Decimal,
    symbol: str,
    entry_price: Decimal,
    stop_ticks: int,
    allow_odd_lot: bool,
    fee_discount: Decimal,
) -> None:
    try:
        stop_price = step_ticks(entry_price, -stop_ticks)
    except ValueError:
        return

    engine = SwingRiskEngine(equity)
    decision = engine.evaluate_entry(
        symbol,
        TradeSide.LONG,
        entry_price,
        stop_price,
        allow_odd_lot=allow_odd_lot,
        fee_discount=fee_discount,
    )
    if not decision.approved:
        assert decision.shares == 0
        assert decision.lots == 0
        assert decision.cost_basis == Decimal("0")
        return

    assert decision.cost_basis <= decision.cash_cap <= engine.available_cash
    assert decision.estimated_max_loss <= decision.risk_budget
    assert decision.is_odd_lot == (decision.shares < BOARD_LOT_SHARES)
    assert decision.cost_adjusted_be is not None
    assert is_valid_tick(decision.cost_adjusted_be)
    assert (
        calculate_trade_pnl(
            TradeSide.LONG,
            entry_price,
            decision.cost_adjusted_be,
            decision.shares,
            fee_discount,
            day_trade=False,
            symbol=symbol,
        )[2]
        >= Decimal("0")
    )

    if not allow_odd_lot:
        assert decision.shares % BOARD_LOT_SHARES == 0

    # Optimality: one extra unit violates either cash_cap or risk_budget
    extra_qty = decision.shares + (1 if allow_odd_lot else BOARD_LOT_SHARES)
    extra_is_odd = extra_qty < BOARD_LOT_SHARES
    extra_comm = calculate_leg_commission(
        entry_price * Decimal(extra_qty), fee_discount, is_odd_lot=extra_is_odd
    )
    extra_cost = entry_price * Decimal(extra_qty) + extra_comm
    extra_loss = -calculate_trade_pnl(
        TradeSide.LONG,
        entry_price,
        stop_price,
        extra_qty,
        fee_discount,
        day_trade=False,
        symbol=symbol,
    )[2]
    assert extra_cost > decision.cash_cap or extra_loss > decision.risk_budget

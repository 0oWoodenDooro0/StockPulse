from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from stockpulse.journal.store import IntradayJournal, JournalSummary, JournalTradeRecord
from stockpulse.market.models import TradeSide
from stockpulse.market.ticks import is_valid_tick, round_to_tick, step_ticks
from stockpulse.risk.engine import (
    BOARD_LOT_SHARES,
    COMMISSION_RATE,
    DAY_TRADE_TAX_RATE,
    DEFAULT_BASE_RISK_PCT,
    DEFAULT_DAILY_MAX_LOSS_PCT,
    DEFAULT_ODD_LOT_MIN_COMMISSION,
    EQUITY_SELL_TAX_RATE,
    ETF_SELL_TAX_RATE,
    MIN_COMMISSION,
    DailySessionRiskState,
    IntradayRiskEngine,
    SizingDecision,
    calculate_day_trade_tax,
    calculate_leg_commission,
    calculate_roundtrip_cost,
    calculate_sell_tax,
    calculate_trade_pnl,
    compute_cost_adjusted_be,
    is_tw_etf_symbol,
)


def test_statutory_constants_are_exact_decimals() -> None:
    assert isinstance(COMMISSION_RATE, Decimal)
    assert str(COMMISSION_RATE) == "0.001425"
    assert isinstance(MIN_COMMISSION, Decimal)
    assert str(MIN_COMMISSION) == "20"
    assert isinstance(DAY_TRADE_TAX_RATE, Decimal)
    assert str(DAY_TRADE_TAX_RATE) == "0.0015"
    assert isinstance(DEFAULT_BASE_RISK_PCT, Decimal)
    assert str(DEFAULT_BASE_RISK_PCT) == "0.0025"
    assert isinstance(DEFAULT_DAILY_MAX_LOSS_PCT, Decimal)
    assert str(DEFAULT_DAILY_MAX_LOSS_PCT) == "0.02"
    assert isinstance(DEFAULT_ODD_LOT_MIN_COMMISSION, Decimal)
    assert str(DEFAULT_ODD_LOT_MIN_COMMISSION) == "1"
    assert isinstance(EQUITY_SELL_TAX_RATE, Decimal)
    assert str(EQUITY_SELL_TAX_RATE) == "0.003"
    assert isinstance(ETF_SELL_TAX_RATE, Decimal)
    assert str(ETF_SELL_TAX_RATE) == "0.001"
    assert isinstance(BOARD_LOT_SHARES, int)
    assert BOARD_LOT_SHARES == 1000


def test_is_tw_etf_symbol_and_non_day_trade_tax_and_odd_lot_fees() -> None:
    assert is_tw_etf_symbol("0050") is True
    assert is_tw_etf_symbol(" 00631l ") is True
    assert is_tw_etf_symbol("00878") is True
    assert is_tw_etf_symbol("2330") is False
    assert is_tw_etf_symbol("2317") is False
    with pytest.raises(ValueError):
        is_tw_etf_symbol("2330!")

    # Odd-lot commission uses NT$ 1 floor vs board-lot NT$ 20 floor
    # 1,000 * 0.001425 * 0.28 = 0.399 -> ceil = 1
    assert calculate_leg_commission(Decimal("1000"), Decimal("0.28"), is_odd_lot=True) == Decimal(
        "1"
    )
    assert calculate_leg_commission(Decimal("1000"), Decimal("0.28"), is_odd_lot=False) == Decimal(
        "20"
    )
    # 18,000 * 0.001425 * 0.28 = 7.182 -> ceil = 8 (odd lot) vs 20 (board lot)
    assert calculate_leg_commission(Decimal("18000"), Decimal("0.28"), is_odd_lot=True) == Decimal(
        "8"
    )
    assert calculate_leg_commission(
        Decimal("1000"), Decimal("0.28"), is_odd_lot=True, odd_lot_min_commission=Decimal("5")
    ) == Decimal("5")
    assert calculate_leg_commission(
        Decimal("0"), Decimal("0.28"), is_odd_lot=True
    ) == Decimal("0")

    # Statutory sell tax with ROUND_CEILING
    assert calculate_sell_tax(Decimal("100000"), day_trade=True) == Decimal("150")
    assert calculate_sell_tax(Decimal("100000"), day_trade=False, symbol="2330") == Decimal("300")
    assert calculate_sell_tax(Decimal("100001"), day_trade=False, symbol="2330") == Decimal("301")
    assert calculate_sell_tax(Decimal("100000"), day_trade=False, symbol="0050") == Decimal("100")
    assert calculate_sell_tax(Decimal("100001"), day_trade=False, symbol="0050") == Decimal("101")
    assert calculate_sell_tax(Decimal("100000"), day_trade=False) == Decimal("300")
    assert calculate_sell_tax(Decimal("0"), day_trade=False, symbol="0050") == Decimal("0")

    # Round-trip odd-lot ETF vs regular stock (day_trade=False)
    # 100 shares @ 180 -> buy/sell notional = 18,000, comm = 8 each
    # ETF 0050 tax = ceil(18000 * 0.001) = 18 -> total = 34
    # Stock 2330 tax = ceil(18000 * 0.003) = 54 -> total = 70
    assert (
        calculate_roundtrip_cost(
            Decimal("180"),
            Decimal("180"),
            100,
            TradeSide.LONG,
            Decimal("0.28"),
            day_trade=False,
            symbol="0050",
        )
        == Decimal("34")
    )
    assert (
        calculate_roundtrip_cost(
            Decimal("180"),
            Decimal("180"),
            100,
            TradeSide.LONG,
            Decimal("0.28"),
            day_trade=False,
            symbol="2330",
        )
        == Decimal("70")
    )

    # Boundary: 999 shares uses odd-lot floor (8); 1000 shares uses board-lot floor (20)
    # 999 @ 20 = 19,980 -> comm ceil(7.97202)=8; tax (0050) ceil(19.98)=20 -> 8+8+20=36
    # 1000 @ 20 = 20,000 -> comm max(20, 8)=20; tax (0050) ceil(20.0)=20 -> 20+20+20=60
    assert calculate_roundtrip_cost(
        Decimal("20"),
        Decimal("20"),
        999,
        TradeSide.LONG,
        Decimal("0.28"),
        day_trade=False,
        symbol="0050",
    ) == Decimal("36")
    assert calculate_roundtrip_cost(
        Decimal("20"),
        Decimal("20"),
        1000,
        TradeSide.LONG,
        Decimal("0.28"),
        day_trade=False,
        symbol="0050",
    ) == Decimal("60")

    # Cost-adjusted BE in non-day-trade mode
    # 2330 100 shares @ 100 (0.28): comm=4+4, tax=30 -> cost=38 -> 100.5 gross=50, fees=4+5+31=40
    # net = 10 >= 0; 100.0 net = -38 < 0
    be_stock = compute_cost_adjusted_be(
        TradeSide.LONG,
        Decimal("100"),
        100,
        Decimal("0.28"),
        day_trade=False,
        symbol="2330",
    )
    assert be_stock == Decimal("100.5")
    assert (
        calculate_trade_pnl(
            TradeSide.LONG,
            Decimal("100"),
            be_stock,
            100,
            Decimal("0.28"),
            day_trade=False,
            symbol="2330",
        )[2]
        == Decimal("10")
    )
    # 0050 100 shares @ 100 (0.28): comm=4+4, tax=10 -> cost=18 -> 100.5 net = 50 - (4+5+11) = 30
    be_etf = compute_cost_adjusted_be(
        TradeSide.LONG,
        Decimal("100"),
        100,
        Decimal("0.28"),
        day_trade=False,
        symbol="0050",
    )
    assert be_etf == Decimal("100.5")
    assert (
        calculate_trade_pnl(
            TradeSide.LONG,
            Decimal("100"),
            be_etf,
            100,
            Decimal("0.28"),
            day_trade=False,
            symbol="0050",
        )[2]
        == Decimal("30")
    )

    with pytest.raises(ValueError):
        calculate_leg_commission(
            Decimal("1000"), Decimal("0.28"), is_odd_lot=True, odd_lot_min_commission=Decimal("-1")
        )
    with pytest.raises(ValueError):
        calculate_sell_tax(Decimal("1000"), day_trade=False, symbol="BAD!")
    with pytest.raises(ValueError):
        calculate_roundtrip_cost(
            Decimal("100"), Decimal("100"), 100, TradeSide.LONG, board_lot=0
        )


def test_commission_and_tax_conservative_ceiling_and_minimum() -> None:
    # Small notional hits 20 TWD minimum per leg
    assert calculate_leg_commission(Decimal("10000"), Decimal("0.28")) == Decimal("20")
    # 1,000,000 * 0.001425 * 0.28 = 399.00 exact
    assert calculate_leg_commission(Decimal("1000000"), Decimal("0.28")) == Decimal("399")
    # 500,000 * 0.001425 * 0.28 = 199.5 -> conservatively rounds up to 200
    assert calculate_leg_commission(Decimal("500000"), Decimal("0.28")) == Decimal("200")
    assert calculate_leg_commission(Decimal("0"), Decimal("0.28")) == Decimal("0")

    # 100,000 * 0.0015 = 150 exact
    assert calculate_day_trade_tax(Decimal("100000")) == Decimal("150")
    # 100,001 * 0.0015 = 150.0015 -> conservatively rounds up to 151
    assert calculate_day_trade_tax(Decimal("100001")) == Decimal("151")
    assert calculate_day_trade_tax(Decimal("0")) == Decimal("0")


def test_trade_pnl_long_and_short_worked_examples() -> None:
    # LONG: buy 1000 @ 100 (100,000), sell 1000 @ 105 (105,000)
    # buy_comm = max(20, ceil(100000 * 0.001425 * 0.28)) = max(20, ceil(39.9)) = 40
    # sell_comm = max(20, ceil(105000 * 0.001425 * 0.28)) = max(20, ceil(41.895)) = 42
    # tax = ceil(105000 * 0.0015) = ceil(157.5) = 158
    # total_cost = 40 + 42 + 158 = 240; gross = 5000; net = 4760
    cost_long = calculate_roundtrip_cost(
        Decimal("100"), Decimal("105"), 1000, TradeSide.LONG, Decimal("0.28")
    )
    assert cost_long == Decimal("240")
    gross, fees, net = calculate_trade_pnl(
        TradeSide.LONG, Decimal("100"), Decimal("105"), 1000, Decimal("0.28")
    )
    assert (gross, fees, net) == (Decimal("5000"), Decimal("240"), Decimal("4760"))

    # SHORT: sell 1000 @ 100 (100,000), buy 1000 @ 95 (95,000)
    # sell_comm = 40, buy_comm = ceil(95000 * 0.001425 * 0.28) = ceil(37.905) = 38
    # tax (on sell leg 100,000) = 150
    # total_cost = 40 + 38 + 150 = 228; gross = 5000; net = 4772
    gross_s, fees_s, net_s = calculate_trade_pnl(
        TradeSide.SHORT, Decimal("100"), Decimal("95"), 1000, Decimal("0.28")
    )
    assert (gross_s, fees_s, net_s) == (Decimal("5000"), Decimal("228"), Decimal("4772"))


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda: calculate_leg_commission(Decimal("-1"), Decimal("0.28")),
        lambda: calculate_leg_commission(Decimal("1000"), Decimal("0")),
        lambda: calculate_leg_commission(Decimal("1000"), Decimal("1.5")),
        lambda: calculate_day_trade_tax(Decimal("-10")),
        lambda: calculate_trade_pnl(TradeSide.LONG, Decimal("0"), Decimal("10"), 1000),
        lambda: calculate_trade_pnl(TradeSide.LONG, Decimal("10"), Decimal("-1"), 1000),
        lambda: calculate_trade_pnl(TradeSide.LONG, Decimal("10"), Decimal("11"), 0),
        lambda: calculate_trade_pnl(TradeSide.LONG, Decimal("NaN"), Decimal("11"), 1000),
    ],
)
def test_fee_and_pnl_reject_invalid_inputs(bad_call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        bad_call()


@pytest.mark.parametrize(
    ("side", "entry", "shares"),
    [
        (TradeSide.LONG, Decimal("9.98"), 1000),
        (TradeSide.SHORT, Decimal("10.05"), 1000),
        (TradeSide.LONG, Decimal("49.95"), 1000),
        (TradeSide.SHORT, Decimal("50.1"), 1000),
        (TradeSide.LONG, Decimal("99.9"), 1000),
        (TradeSide.SHORT, Decimal("100.5"), 1000),
        (TradeSide.LONG, Decimal("499.5"), 1000),
        (TradeSide.SHORT, Decimal("501"), 1000),
        (TradeSide.LONG, Decimal("999"), 1000),
        (TradeSide.SHORT, Decimal("1005"), 1000),
    ],
)
def test_compute_cost_adjusted_be_is_tightest_valid_tick(
    side: TradeSide, entry: Decimal, shares: int
) -> None:
    be = compute_cost_adjusted_be(side, entry, shares, Decimal("0.28"))
    assert is_valid_tick(be)
    _, _, net_at_be = calculate_trade_pnl(side, entry, be, shares, Decimal("0.28"))
    assert net_at_be >= Decimal("0")

    if side is TradeSide.LONG:
        assert be >= entry
        tighter = step_ticks(be, -1)
        if tighter >= entry:
            assert calculate_trade_pnl(side, entry, tighter, shares, Decimal("0.28"))[2] < 0
    else:
        assert be <= entry
        tighter = step_ticks(be, 1)
        if tighter <= entry:
            assert calculate_trade_pnl(side, entry, tighter, shares, Decimal("0.28"))[2] < 0


def test_compute_cost_adjusted_be_worked_examples() -> None:
    # LONG 1000 shares @ 100 (fee_discount=0.28):
    # At 100.0 -> loss = 40 + 40 + 150 = 230
    # At 100.5 -> gross = 500, buy_comm = 40, sell_comm = ceil(100500*0.001425*0.28)=41,
    #             tax = ceil(100500*0.0015)=151 -> cost=232, net=268 >= 0.
    # Tightest tick above 100.0 is 100.5!
    assert compute_cost_adjusted_be(TradeSide.LONG, Decimal("100"), 1000, Decimal("0.28")) == (
        Decimal("100.5")
    )

    # SHORT 1000 @ 100 (0.28): 99.9 -> net=-130, 99.8 -> net=-30, 99.7 -> net=70 >= 0
    assert compute_cost_adjusted_be(TradeSide.SHORT, Decimal("100"), 1000, Decimal("0.28")) == (
        Decimal("99.7")
    )


def test_compute_cost_adjusted_be_rejects_invalid_and_unreachable() -> None:
    with pytest.raises(ValueError):
        compute_cost_adjusted_be(TradeSide.LONG, Decimal("0"), 1000)
    with pytest.raises(ValueError):
        compute_cost_adjusted_be(TradeSide.LONG, Decimal("100"), 0)
    with pytest.raises(ValueError):
        compute_cost_adjusted_be(TradeSide.LONG, Decimal("100"), 1000, Decimal("0"))
    # 1 share SHORT @ 10 TWD has min commissions (20+20=40) > total notional (10), unreachable
    with pytest.raises(ValueError, match="unreachable"):
        compute_cost_adjusted_be(TradeSide.SHORT, Decimal("10"), 1, Decimal("0.28"))


def test_risk_engine_base_sizing_includes_fees_and_tax() -> None:
    engine = IntradayRiskEngine(Decimal("1000000"), date(2026, 12, 30))
    # Base risk budget = 1,000,000 * 0.0025 = 2,500 TWD
    assert engine.active_trade_risk_budget() == Decimal("2500")

    # LONG entry=100, stop=99 -> price risk = 1000/lot, plus fees+tax ~ 228/lot
    # 2 lots loss ~ 2456 <= 2500; 3 lots loss > 3000 > 2500
    decision = engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("99"), fee_discount=Decimal("0.28")
    )
    assert isinstance(decision, SizingDecision)
    assert decision.approved is True
    assert decision.shares == 2000
    assert decision.lots == 2
    assert decision.risk_budget == Decimal("2500")
    assert decision.estimated_max_loss <= decision.risk_budget
    assert decision.profit_rolling_active is False
    assert decision.cost_adjusted_be == compute_cost_adjusted_be(
        TradeSide.LONG, Decimal("100"), 2000, Decimal("0.28")
    )

    # Verify adding one more lot would strictly exceed budget
    loss_3_lots = -calculate_trade_pnl(
        TradeSide.LONG, Decimal("100"), Decimal("99"), 3000, Decimal("0.28")
    )[2]
    assert loss_3_lots > Decimal("2500")


def test_risk_engine_odd_lot_sizing_and_rejections() -> None:
    engine = IntradayRiskEngine(Decimal("500000"), date(2026, 12, 30))
    # Base budget = 1,250 TWD; 1 lot @ 100 -> stop 98 has price loss 2000 > 1250
    rejected_lot = engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("98"), allow_odd_lot=False
    )
    assert rejected_lot.approved is False
    assert rejected_lot.shares == 0
    assert rejected_lot.lots == 0
    assert rejected_lot.cost_adjusted_be is None
    assert rejected_lot.reject_reason is not None

    approved_odd = engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("98"), allow_odd_lot=True
    )
    assert approved_odd.approved is True
    assert 0 < approved_odd.shares < 1000
    assert approved_odd.lots == 0
    assert approved_odd.estimated_max_loss <= approved_odd.risk_budget

    # Invalid stop sides & non-positive prices
    assert not engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("100")
    ).approved
    assert not engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("101")
    ).approved
    assert not engine.evaluate_entry(
        "2330", TradeSide.SHORT, Decimal("100"), Decimal("100")
    ).approved
    assert not engine.evaluate_entry(
        "2330", TradeSide.SHORT, Decimal("100"), Decimal("99")
    ).approved
    assert not engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("0"), Decimal("99")
    ).approved
    assert not engine.evaluate_entry(
        "2330", TradeSide.LONG, Decimal("100"), Decimal("-5")
    ).approved


def test_daily_loss_halt_is_monotone_and_resets_next_day() -> None:
    engine = IntradayRiskEngine(Decimal("1000000"), date(2026, 12, 30))
    # 2% daily loss limit = -20,000 TWD
    engine.register_open_risk("2330", Decimal("2400"))
    state = engine.record_closed_trade("2330", Decimal("-15000"))
    assert state.halted is False
    assert state.open_risk_by_symbol == {}
    assert state.trades_closed == 1

    # Remaining daily allowance = 20,000 - 15,000 = 5,000 >= base 2,500
    assert engine.active_trade_risk_budget() == Decimal("2500")

    # Crossing -20,000 triggers deterministic DAILY_LOSS_HALT
    state = engine.record_closed_trade("2317", Decimal("-5000"))
    assert state.halted is True
    assert state.halt_reason == "DAILY_LOSS_HALT"
    assert state.realized_pnl == Decimal("-20000")
    assert engine.active_trade_risk_budget() == Decimal("0")

    halted_decision = engine.evaluate_entry("2454", TradeSide.LONG, Decimal("100"), Decimal("99"))
    assert halted_decision.approved is False
    assert halted_decision.reject_reason == "DAILY_LOSS_HALT"

    # Monotone: late profitable close does NOT unhalt the same session
    state = engine.record_closed_trade("2308", Decimal("5000"))
    assert state.halted is True
    assert state.halt_reason == "DAILY_LOSS_HALT"
    assert engine.active_trade_risk_budget() == Decimal("0")
    with pytest.raises(ValueError, match="DAILY_LOSS_HALT"):
        engine.register_open_risk("2454", Decimal("1000"))

    # Next trading day resets completely
    reset_state = engine.reset_for_day(date(2026, 12, 31))
    assert isinstance(reset_state, DailySessionRiskState)
    assert reset_state.trade_date == date(2026, 12, 31)
    assert reset_state.realized_pnl == Decimal("0")
    assert reset_state.open_risk_by_symbol == {}
    assert reset_state.trades_closed == 0
    assert reset_state.halted is False
    assert reset_state.halt_reason is None
    assert engine.active_trade_risk_budget() == Decimal("2500")


def test_profit_rolling_caps_risk_to_house_money() -> None:
    engine = IntradayRiskEngine(Decimal("1000000"), date(2026, 12, 30))
    # Realize +1,200 TWD (< base budget 2,500)
    engine.record_closed_trade("2330", Decimal("1200"))
    assert engine.active_trade_risk_budget(aggressive_profit_roll=False) == Decimal("2500")
    assert engine.active_trade_risk_budget(aggressive_profit_roll=True) == Decimal("1200")

    # Open 700 TWD risk -> only 500 house money remains
    engine.register_open_risk("2317", Decimal("700"))
    assert engine.active_trade_risk_budget(aggressive_profit_roll=True) == Decimal("500")

    # Evaluation with profit rolling marks profit_rolling_active=True and respects cap
    decision = engine.evaluate_entry(
        "2454",
        TradeSide.LONG,
        Decimal("100"),
        Decimal("99.5"),
        allow_odd_lot=True,
        aggressive_profit_roll=True,
    )
    assert decision.approved is True
    assert decision.profit_rolling_active is True
    assert decision.risk_budget == Decimal("500")
    assert decision.estimated_max_loss <= Decimal("500")
    assert engine.state.realized_pnl - Decimal("700") - decision.estimated_max_loss >= Decimal("0")

    # If open risk exceeds realized profit, house-money budget is 0
    engine.register_open_risk("2308", Decimal("800"))
    assert engine.active_trade_risk_budget(aggressive_profit_roll=True) == Decimal("0")

    # Large realized profit still caps at base risk budget
    engine.record_closed_trade("2317", Decimal("0"))
    engine.record_closed_trade("2308", Decimal("10000"))
    assert engine.active_trade_risk_budget(aggressive_profit_roll=True) == Decimal("2500")


def test_intraday_cash_cap_enforces_board_lot_affordability_and_open_notional() -> None:
    engine = IntradayRiskEngine(
        Decimal("100000"),
        date(2026, 12, 30),
        base_risk_pct=Decimal("0.01"),
        daily_max_loss_pct=Decimal("0.02"),
        enforce_cash_cap=True,
    )
    assert engine.available_cash == Decimal("100000")

    # 100 TWD x 1000 = 100,000 + 40 buy commission = 100,040 > 100,000 -> rejected
    too_expensive = engine.evaluate_entry(
        "2303", TradeSide.LONG, Decimal("100"), Decimal("99.5"), allow_odd_lot=False
    )
    assert too_expensive.approved is False
    assert too_expensive.reject_reason == "INSUFFICIENT_CASH_FOR_MIN_UNIT"
    assert too_expensive.shares == 0

    # 20 TWD with tight 0.05 stop and 1,000 TWD budget: risk alone would allow >5 lots,
    # but cash cap (100,000 TWD incl. commission) caps at 4 lots (80,000 + 32 = 80,032).
    capped = engine.evaluate_entry(
        "2610", TradeSide.LONG, Decimal("20"), Decimal("19.95"), allow_odd_lot=False
    )
    assert capped.approved is True
    assert capped.lots == 4
    assert capped.shares == 4000
    assert capped.notional == Decimal("80000")
    assert capped.required_cash == Decimal("80032")
    assert capped.required_cash <= engine.available_cash

    # Reserve open notional on 2356 (60,000 + 24 comm = 60,024); remaining cash = 39,976
    engine.register_open_risk("2356", Decimal("500"), notional=Decimal("60024"))
    assert engine.available_cash == Decimal("39976")

    # A 45 TWD stock (45,020 required) cannot fit in remaining 39,976 cash
    blocked = engine.evaluate_entry(
        "2618", TradeSide.LONG, Decimal("45"), Decimal("44.8"), allow_odd_lot=False
    )
    assert blocked.approved is False
    assert blocked.reject_reason == "INSUFFICIENT_CASH_FOR_MIN_UNIT"

    # A 30 TWD stock (30,020 required) fits in 1 board lot
    second = engine.evaluate_entry(
        "2353", TradeSide.LONG, Decimal("30"), Decimal("29.7"), allow_odd_lot=False
    )
    assert second.approved is True
    assert second.lots == 1
    assert second.required_cash <= engine.available_cash

    # Closing 2356 releases its open notional and updates available cash by net PnL
    engine.record_closed_trade("2356", Decimal("-400"))
    assert engine.open_notional_total == Decimal("0")
    assert engine.available_cash == Decimal("99600")


def test_journal_persists_open_notional_and_migrates_legacy_daily_sessions(tmp_path: Path) -> None:
    db_path = tmp_path / "journal.db"
    day = date(2026, 12, 30)

    # 1. Create a legacy daily_sessions table without open_notional_json and verify auto-migration.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE daily_sessions (
                trade_date TEXT PRIMARY KEY,
                starting_equity TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                open_risk_json TEXT NOT NULL,
                trades_closed INTEGER NOT NULL,
                halted INTEGER NOT NULL,
                halt_reason TEXT,
                base_risk_pct TEXT NOT NULL,
                daily_max_loss_pct TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO daily_sessions VALUES (
                '2026-12-29', '100000', '0', '{}', 0, 0, NULL,
                '0.01', '0.02', '2026-12-29T09:00:00+08:00'
            )
            """
        )
        conn.commit()

    with IntradayJournal(db_path) as journal:
        legacy = journal.get_daily_session(date(2026, 12, 29))
        assert legacy is not None
        assert legacy.open_notional_by_symbol == {}

        engine = IntradayRiskEngine(
            Decimal("100000"),
            day,
            base_risk_pct=Decimal("0.01"),
            enforce_cash_cap=True,
        )
        engine.register_open_risk("2303", Decimal("500"), notional=Decimal("84834"))
        journal.upsert_daily_session(engine.state)

    # 2. Reopen journal (simulating mid-session restart) and confirm cash reservation survives.
    with IntradayJournal(db_path) as reopened:
        loaded = reopened.get_daily_session(day)
        assert loaded is not None
        assert loaded.open_notional_by_symbol == {"2303": Decimal("84834")}
        restored = IntradayRiskEngine(
            loaded.starting_equity, day, enforce_cash_cap=True
        )
        restored.state = loaded
        assert restored.available_cash == Decimal("15166")
        blocked = restored.evaluate_entry(
            "2618", TradeSide.LONG, Decimal("46"), Decimal("45.8"), allow_odd_lot=False
        )
        assert blocked.approved is False
        assert blocked.reject_reason == "INSUFFICIENT_CASH_FOR_MIN_UNIT"


def test_journal_roundtrips_every_field_of_risk_state_models(tmp_path: Path) -> None:
    """Guardrail: every Pydantic field on persisted risk state models must survive SQLite reload."""
    from stockpulse.risk.swing import OpenSwingPosition, PortfolioRiskState

    db_path = tmp_path / "parity.db"
    day = date(2026, 12, 30)

    # Construct non-default values for EVERY field on DailySessionRiskState.
    daily_values: dict[str, object] = {
        "trade_date": day,
        "starting_equity": Decimal("123456"),
        "realized_pnl": Decimal("-789"),
        "open_risk_by_symbol": {"2303": Decimal("512")},
        "open_notional_by_symbol": {"2303": Decimal("84834")},
        "trades_closed": 3,
        "halted": True,
        "halt_reason": "DAILY_LOSS_HALT",
        "base_risk_pct": Decimal("0.015"),
        "daily_max_loss_pct": Decimal("0.025"),
    }
    assert set(daily_values) == set(DailySessionRiskState.model_fields), (
        "New field added to DailySessionRiskState — add SQLite persistence and update this test!"
    )
    daily_state = DailySessionRiskState(**daily_values)

    # Construct non-default values for EVERY field on PortfolioRiskState.
    swing_pos = OpenSwingPosition(
        symbol="2303",
        entry_date=date(2026, 12, 29),
        entry_price=Decimal("84.8"),
        stop_price=Decimal("83.0"),
        shares=500,
        cost_basis=Decimal("42417"),
        risk_amount=Decimal("980"),
        t0_stop_breached=True,
        target_price=Decimal("88.0"),
    )
    portfolio_values: dict[str, object] = {
        "starting_equity": Decimal("150000"),
        "equity": Decimal("141000"),
        "high_water_mark": Decimal("155000"),
        "realized_pnl": Decimal("-9000"),
        "open_positions": {"2303": swing_pos},
        "trades_closed": 4,
        "halted": True,
        "halt_reason": "PORTFOLIO_DRAWDOWN_HALT",
        "risk_pct": Decimal("0.012"),
        "max_positions": 2,
        "max_drawdown_pct": Decimal("0.05"),
    }
    assert set(portfolio_values) == set(PortfolioRiskState.model_fields), (
        "New field added to PortfolioRiskState — add SQLite persistence and update this test!"
    )
    portfolio_state = PortfolioRiskState(**portfolio_values)

    with IntradayJournal(db_path) as journal:
        journal.upsert_daily_session(daily_state)
        journal.upsert_open_position(swing_pos, source="MANUAL")
        journal.upsert_portfolio_state(portfolio_state, mode="swing")

    with IntradayJournal(db_path) as reopened:
        loaded_daily = reopened.get_daily_session(day)
        assert loaded_daily == daily_state
        loaded_portfolio = reopened.get_portfolio_state(mode="swing")
        assert loaded_portfolio == portfolio_state


def test_journal_session_and_signal_events_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "journal.db"
    tz = ZoneInfo("Asia/Taipei")
    with IntradayJournal(db_path) as journal:
        state = DailySessionRiskState(
            trade_date=date(2026, 12, 30),
            starting_equity=Decimal("1000000.50"),
            realized_pnl=Decimal("-1234.56"),
            open_risk_by_symbol={"2330": Decimal("2400.25")},
            trades_closed=2,
            halted=False,
        )
        journal.upsert_daily_session(state)
        loaded = journal.get_daily_session(date(2026, 12, 30))
        assert loaded == state

        # Upsert updates existing date row cleanly
        state.halted = True
        state.halt_reason = "DAILY_LOSS_HALT"
        state.realized_pnl = Decimal("-20000.00")
        journal.upsert_daily_session(state)
        reloaded = journal.get_daily_session(date(2026, 12, 30))
        assert reloaded is not None
        assert reloaded.halted is True
        assert reloaded.halt_reason == "DAILY_LOSS_HALT"
        assert reloaded.realized_pnl == Decimal("-20000.00")
        assert journal.get_daily_session(date(2026, 12, 31)) is None

        event_id = journal.record_signal_event(
            timestamp=datetime(2026, 12, 30, 9, 15, tzinfo=tz),
            symbol="2330",
            event_type="OUTLIER_BIG_TRADE",
            side=TradeSide.LONG,
            price=Decimal("1005"),
            details={"lots": 120, "z_score": "4.12"},
        )
        assert event_id > 0
        events = journal.list_signal_events(symbol="2330")
        assert len(events) == 1
        assert events[0]["event_type"] == "OUTLIER_BIG_TRADE"
        assert events[0]["side"] == TradeSide.LONG
        assert events[0]["price"] == Decimal("1005")
        assert events[0]["details"] == {"lots": 120, "z_score": "4.12"}


def test_journal_trades_filtering_and_summary_metrics(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Taipei")
    today = datetime.now(tz).date()
    old_day = today - timedelta(days=10)

    with IntradayJournal(tmp_path / "journal.db") as journal:
        # Empty summary edge case
        empty = journal.summarize()
        assert isinstance(empty, JournalSummary)
        assert empty.total_trades == 0
        assert empty.win_rate == Decimal("0")
        assert empty.profit_factor is None
        assert empty.avg_r_multiple is None
        assert empty.max_drawdown == Decimal("0")

        records = [
            # Old trade excluded by days=7
            JournalTradeRecord(
                trade_date=old_day,
                symbol="2330",
                side=TradeSide.LONG,
                mode="paper",
                entry_time=datetime(old_day.year, old_day.month, old_day.day, 9, 10, tzinfo=tz),
                exit_time=datetime(old_day.year, old_day.month, old_day.day, 9, 30, tzinfo=tz),
                entry_price=Decimal("100"),
                exit_price=Decimal("102"),
                stop_price=Decimal("99"),
                shares=1000,
                gross_pnl=Decimal("2000"),
                fees_and_tax=Decimal("200"),
                net_pnl=Decimal("1800"),
                r_multiple=Decimal("1.5"),
                exit_reason="POC_TARGET",
            ),
            # Recent paper win (+3000 net, equity curve: 3000, peak 3000)
            JournalTradeRecord(
                trade_date=today,
                symbol="2330",
                side=TradeSide.LONG,
                mode="paper",
                entry_time=datetime(today.year, today.month, today.day, 9, 10, tzinfo=tz),
                exit_time=datetime(today.year, today.month, today.day, 9, 25, tzinfo=tz),
                entry_price=Decimal("100"),
                exit_price=Decimal("103.5"),
                stop_price=Decimal("99"),
                shares=1000,
                gross_pnl=Decimal("3500"),
                fees_and_tax=Decimal("500"),
                net_pnl=Decimal("3000"),
                r_multiple=Decimal("2.0"),
                exit_reason="POC_TARGET",
            ),
            # Recent paper loss (-1500 net, equity curve: 1500, dd 1500)
            JournalTradeRecord(
                trade_date=today,
                symbol="2317",
                side=TradeSide.SHORT,
                mode="paper",
                entry_time=datetime(today.year, today.month, today.day, 9, 40, tzinfo=tz),
                exit_time=datetime(today.year, today.month, today.day, 9, 50, tzinfo=tz),
                entry_price=Decimal("200"),
                exit_price=Decimal("201"),
                stop_price=Decimal("201"),
                shares=1000,
                gross_pnl=Decimal("-1000"),
                fees_and_tax=Decimal("500"),
                net_pnl=Decimal("-1500"),
                r_multiple=Decimal("-1.0"),
                exit_reason="STOP_LOSS",
            ),
            # Recent paper loss (-500 net, equity curve: 1000, dd 2000)
            JournalTradeRecord(
                trade_date=today,
                symbol="2454",
                side=TradeSide.LONG,
                mode="paper",
                entry_time=datetime(today.year, today.month, today.day, 10, 0, tzinfo=tz),
                exit_time=datetime(today.year, today.month, today.day, 10, 20, tzinfo=tz),
                entry_price=Decimal("500"),
                exit_price=Decimal("499.9"),
                stop_price=Decimal("498"),
                shares=1000,
                gross_pnl=Decimal("-100"),
                fees_and_tax=Decimal("400"),
                net_pnl=Decimal("-500"),
                r_multiple=Decimal("-0.5"),
                exit_reason="EOD_FLATTEN",
            ),
            # Different mode (backtest) excluded when mode="paper"
            JournalTradeRecord(
                trade_date=today,
                symbol="2308",
                side=TradeSide.LONG,
                mode="backtest",
                entry_time=datetime(today.year, today.month, today.day, 11, 0, tzinfo=tz),
                exit_time=datetime(today.year, today.month, today.day, 11, 30, tzinfo=tz),
                entry_price=Decimal("300"),
                exit_price=Decimal("305"),
                stop_price=Decimal("299"),
                shares=1000,
                gross_pnl=Decimal("5000"),
                fees_and_tax=Decimal("400"),
                net_pnl=Decimal("4600"),
                r_multiple=Decimal("3.0"),
                exit_reason="POC_TARGET",
            ),
        ]
        for rec in records:
            journal.record_trade(rec)

        filtered = journal.list_trades(days=7, mode="paper")
        assert len(filtered) == 3

        summary = journal.summarize(days=7, mode="paper")
        assert summary.total_trades == 3
        assert summary.winning_trades == 1
        assert summary.losing_trades == 2
        assert summary.win_rate == Decimal("1") / Decimal("3")
        assert summary.gross_pnl == Decimal("2400")
        assert summary.total_fees_and_tax == Decimal("1400")
        assert summary.net_pnl == Decimal("1000")
        assert summary.profit_factor == Decimal("1.5")
        assert summary.expectancy == Decimal("1000") / Decimal("3")
        assert summary.max_drawdown == Decimal("2000")
        assert summary.avg_r_multiple == Decimal("0.5") / Decimal("3")

        # All-winners mode yields profit_factor=None (no fake infinity)
        bt_summary = journal.summarize(mode="backtest")
        assert bt_summary.total_trades == 1
        assert bt_summary.profit_factor is None

        with pytest.raises(ValueError):
            journal.list_trades(days=0)


def test_journal_list_trades_by_exact_trade_date(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Taipei")
    day_a = date(2026, 12, 29)
    day_b = date(2026, 12, 30)

    def make(symbol: str, trade_day: date, mode: str) -> JournalTradeRecord:
        return JournalTradeRecord(
            trade_date=trade_day,
            symbol=symbol,
            side=TradeSide.LONG,
            mode=mode,
            entry_time=datetime(trade_day.year, trade_day.month, trade_day.day, 9, 10, tzinfo=tz),
            exit_time=datetime(trade_day.year, trade_day.month, trade_day.day, 9, 30, tzinfo=tz),
            entry_price=Decimal("100"),
            exit_price=Decimal("102"),
            stop_price=Decimal("99"),
            shares=1000,
            gross_pnl=Decimal("2000"),
            fees_and_tax=Decimal("200"),
            net_pnl=Decimal("1800"),
        )

    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.record_trade(make("2330", day_a, "LIVE"))
        journal.record_trade(make("2330", day_b, "LIVE"))
        journal.record_trade(make("2317", day_b, "SWING_LIVE"))

        by_date = journal.list_trades(trade_date=day_b)
        assert [t.symbol for t in by_date] == ["2330", "2317"]
        assert all(t.trade_date == day_b for t in by_date)

        by_date_mode = journal.list_trades(mode="SWING_LIVE", trade_date=day_b)
        assert [t.symbol for t in by_date_mode] == ["2317"]

        # days and trade_date are mutually exclusive filters
        with pytest.raises(ValueError):
            journal.list_trades(days=7, trade_date=day_b)
        # datetime is not a valid trade_date even though it subclasses date
        with pytest.raises(ValueError):
            journal.list_trades(trade_date=datetime(2026, 12, 30, 9, 0, tzinfo=tz))


def test_journal_list_signal_events_by_trade_date_normalizes_taipei_time(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Taipei")
    with IntradayJournal(tmp_path / "journal.db") as journal:
        # 2026-12-29T16:30:00+00:00 == 2026-12-30T00:30:00+08:00 -> belongs to 2026-12-30
        utc_instant = datetime(2026, 12, 29, 16, 30, tzinfo=UTC)
        journal.record_signal_event(
            timestamp=utc_instant,
            symbol="2330",
            event_type="OUT_OF_BALANCE",
        )
        journal.record_signal_event(
            timestamp=datetime(2026, 12, 29, 10, 0, tzinfo=tz),
            symbol="2317",
            event_type="ENTRY_TRIGGER",
        )
        naive = datetime(2026, 12, 28, 9, 30)
        journal.record_signal_event(timestamp=naive, symbol="2454", event_type="LVN_ALERT")

        day30 = journal.list_signal_events(trade_date=date(2026, 12, 30))
        assert [ev["symbol"] for ev in day30] == ["2330"]
        # instant equality: normalized +08:00 storage roundtrips to the same instant
        assert day30[0]["timestamp"] == utc_instant

        day29 = journal.list_signal_events(trade_date=date(2026, 12, 29))
        assert [ev["symbol"] for ev in day29] == ["2317"]

        # naive datetimes roundtrip unchanged
        day28 = journal.list_signal_events(trade_date=date(2026, 12, 28))
        assert [ev["symbol"] for ev in day28] == ["2454"]
        assert day28[0]["timestamp"] == naive

        # trade_date composes with symbol / event_type filters
        combined = journal.list_signal_events(
            symbol="2330", event_type="OUT_OF_BALANCE", trade_date=date(2026, 12, 30)
        )
        assert [ev["symbol"] for ev in combined] == ["2330"]
        assert journal.list_signal_events(symbol="2330", trade_date=date(2026, 12, 29)) == []

        with pytest.raises(ValueError):
            journal.list_signal_events(trade_date=datetime(2026, 12, 30, tzinfo=tz))


def test_journal_trade_date_filters_use_indexed_sql(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Taipei")
    with IntradayJournal(tmp_path / "journal.db") as journal:
        for i in range(5):
            day = date(2026, 12, 20) + timedelta(days=i)
            journal.record_trade(
                JournalTradeRecord(
                    trade_date=day,
                    symbol="2330",
                    side=TradeSide.LONG,
                    mode="LIVE",
                    entry_time=datetime(day.year, day.month, day.day, 9, 10, tzinfo=tz),
                    exit_time=datetime(day.year, day.month, day.day, 9, 30, tzinfo=tz),
                    entry_price=Decimal("100"),
                    exit_price=Decimal("102"),
                    stop_price=Decimal("99"),
                    shares=1000,
                    gross_pnl=Decimal("2000"),
                    fees_and_tax=Decimal("200"),
                    net_pnl=Decimal("1800"),
                )
            )
            journal.record_signal_event(
                timestamp=datetime(day.year, day.month, day.day, 9, 31, tzinfo=tz),
                symbol="2330",
                event_type="OUT_OF_BALANCE",
            )

        plan_rows = journal._conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT id, trade_date, symbol, side, mode, entry_time, exit_time, "
            "entry_price, exit_price, stop_price, shares, gross_pnl, fees_and_tax, "
            "net_pnl, r_multiple, exit_reason, notes "
            "FROM trades WHERE trade_date = ? AND mode = ? "
            "ORDER BY trade_date ASC, exit_time ASC, id ASC",
            ("2026-12-22", "LIVE"),
        ).fetchall()
        plan_text = " ".join(str(dict(row)) for row in plan_rows)
        assert "idx_trades_date_mode" in plan_text
        assert "SCAN" not in plan_text

        plan_rows = journal._conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT id, timestamp, symbol, event_type, side, price, details_json "
            "FROM signal_events WHERE timestamp >= ? AND timestamp < ? "
            "ORDER BY timestamp ASC, id ASC",
            ("2026-12-22", "2026-12-23"),
        ).fetchall()
        plan_text = " ".join(str(dict(row)) for row in plan_rows)
        assert "idx_signal_events_timestamp" in plan_text
        assert "SCAN" not in plan_text


def test_journal_preserves_exact_decimal_precision(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Taipei")
    today = datetime.now(tz).date()
    with IntradayJournal(tmp_path / "dec.db") as journal:
        journal.record_trade(
            JournalTradeRecord(
                trade_date=today,
                symbol="2330",
                side=TradeSide.LONG,
                mode="paper",
                entry_time=datetime(today.year, today.month, today.day, 9, 1, tzinfo=tz),
                exit_time=datetime(today.year, today.month, today.day, 9, 2, tzinfo=tz),
                entry_price=Decimal("100.1"),
                exit_price=Decimal("100.2"),
                stop_price=Decimal("99.9"),
                shares=1,
                gross_pnl=Decimal("0.1"),
                fees_and_tax=Decimal("0"),
                net_pnl=Decimal("0.1"),
            )
        )
        journal.record_trade(
            JournalTradeRecord(
                trade_date=today,
                symbol="2330",
                side=TradeSide.LONG,
                mode="paper",
                entry_time=datetime(today.year, today.month, today.day, 9, 3, tzinfo=tz),
                exit_time=datetime(today.year, today.month, today.day, 9, 4, tzinfo=tz),
                entry_price=Decimal("100.1"),
                exit_price=Decimal("100.3"),
                stop_price=Decimal("99.9"),
                shares=1,
                gross_pnl=Decimal("0.2"),
                fees_and_tax=Decimal("0"),
                net_pnl=Decimal("0.2"),
            )
        )
        summary = journal.summarize()
        assert summary.net_pnl == Decimal("0.3")
        assert summary.gross_pnl == Decimal("0.3")


# ---------------------------------------------------------------------------
# Hypothesis Property Tests (sampled domain verification)
# ---------------------------------------------------------------------------

_TW_BAND_BASES = st.sampled_from(
    [
        Decimal("1"),
        Decimal("9.95"),
        Decimal("10"),
        Decimal("49.9"),
        Decimal("50"),
        Decimal("99.8"),
        Decimal("100"),
        Decimal("499"),
        Decimal("500"),
        Decimal("998"),
        Decimal("1000"),
        Decimal("1500"),
    ]
)

_TICK_PRICES = st.one_of(
    _TW_BAND_BASES,
    st.decimals(
        min_value=Decimal("5"),
        max_value=Decimal("2500"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ).map(lambda p: round_to_tick(p, "nearest")),
)

_FEE_DISCOUNTS = st.decimals(
    min_value=Decimal("0.10"),
    max_value=Decimal("1.00"),
    places=2,
    allow_nan=False,
    allow_infinity=False,
)


@settings(max_examples=250, deadline=None)
@given(
    side=st.sampled_from([TradeSide.LONG, TradeSide.SHORT]),
    entry_price=_TICK_PRICES,
    lots=st.integers(min_value=1, max_value=50),
    fee_discount=_FEE_DISCOUNTS,
)
def test_prop_cost_adjusted_be_valid_tick_and_tightest(
    side: TradeSide,
    entry_price: Decimal,
    lots: int,
    fee_discount: Decimal,
) -> None:
    shares = lots * BOARD_LOT_SHARES
    be = compute_cost_adjusted_be(side, entry_price, shares, fee_discount)
    assert is_valid_tick(be)

    _, _, net_pnl = calculate_trade_pnl(side, entry_price, be, shares, fee_discount)
    assert net_pnl >= Decimal("0")

    if side is TradeSide.LONG:
        assert be >= entry_price
        tighter = step_ticks(be, -1)
        if tighter >= entry_price:
            assert calculate_trade_pnl(side, entry_price, tighter, shares, fee_discount)[2] < 0
    else:
        assert be <= entry_price
        tighter = step_ticks(be, 1)
        if tighter <= entry_price:
            assert calculate_trade_pnl(side, entry_price, tighter, shares, fee_discount)[2] < 0


@settings(max_examples=250, deadline=None)
@given(
    equity=st.integers(min_value=100_000, max_value=50_000_000).map(Decimal),
    side=st.sampled_from([TradeSide.LONG, TradeSide.SHORT]),
    entry_price=_TICK_PRICES,
    stop_ticks=st.integers(min_value=1, max_value=15),
    allow_odd_lot=st.booleans(),
    fee_discount=_FEE_DISCOUNTS,
    realized_pnl=st.integers(min_value=-200_000, max_value=200_000).map(Decimal),
    aggressive_roll=st.booleans(),
)
def test_prop_evaluate_entry_respects_budget_and_lot_multiples(
    equity: Decimal,
    side: TradeSide,
    entry_price: Decimal,
    stop_ticks: int,
    allow_odd_lot: bool,
    fee_discount: Decimal,
    realized_pnl: Decimal,
    aggressive_roll: bool,
) -> None:
    try:
        stop_price = step_ticks(entry_price, -stop_ticks if side is TradeSide.LONG else stop_ticks)
    except ValueError:
        return

    engine = IntradayRiskEngine(equity, date(2026, 12, 30))
    if realized_pnl != Decimal("0"):
        engine.record_closed_trade("2330", realized_pnl)

    decision = engine.evaluate_entry(
        "2317",
        side,
        entry_price,
        stop_price,
        allow_odd_lot=allow_odd_lot,
        fee_discount=fee_discount,
        aggressive_profit_roll=aggressive_roll,
    )

    if not decision.approved:
        assert decision.shares == 0
        assert decision.lots == 0
        return

    assert decision.estimated_max_loss <= decision.risk_budget
    assert decision.cost_adjusted_be is not None
    assert is_valid_tick(decision.cost_adjusted_be)
    assert (
        calculate_trade_pnl(
            side, entry_price, decision.cost_adjusted_be, decision.shares, fee_discount
        )[2]
        >= Decimal("0")
    )

    if not allow_odd_lot:
        assert decision.shares % BOARD_LOT_SHARES == 0
        assert decision.lots == decision.shares // BOARD_LOT_SHARES

    # Optimality: one extra unit strictly exceeds risk_budget
    extra_shares = decision.shares + (1 if allow_odd_lot else BOARD_LOT_SHARES)
    extra_loss = -calculate_trade_pnl(side, entry_price, stop_price, extra_shares, fee_discount)[2]
    assert extra_loss > decision.risk_budget

    # Profit rolling invariant: worst-case daily PnL stays >= 0
    if aggressive_roll and engine.state.realized_pnl > Decimal("0"):
        assert decision.profit_rolling_active is True
        assert (
            engine.state.realized_pnl - engine.open_risk_total - decision.estimated_max_loss
            >= Decimal("0")
        )


@settings(max_examples=200, deadline=None)
@given(
    equity=st.integers(min_value=100_000, max_value=10_000_000).map(Decimal),
    prior_profit=st.integers(min_value=1, max_value=100_000).map(Decimal),
    open_risk=st.integers(min_value=0, max_value=120_000).map(Decimal),
    entry_price=_TICK_PRICES,
    stop_ticks=st.integers(min_value=1, max_value=10),
    fee_discount=_FEE_DISCOUNTS,
)
def test_prop_profit_rolling_guarantees_non_negative_worst_case_day(
    equity: Decimal,
    prior_profit: Decimal,
    open_risk: Decimal,
    entry_price: Decimal,
    stop_ticks: int,
    fee_discount: Decimal,
) -> None:
    try:
        stop_price = step_ticks(entry_price, -stop_ticks)
    except ValueError:
        return

    engine = IntradayRiskEngine(equity, date(2026, 12, 30))
    engine.record_closed_trade("2330", prior_profit)
    if open_risk > Decimal("0"):
        engine.register_open_risk("2317", open_risk)

    decision = engine.evaluate_entry(
        "2454",
        TradeSide.LONG,
        entry_price,
        stop_price,
        allow_odd_lot=True,
        fee_discount=fee_discount,
        aggressive_profit_roll=True,
    )
    if open_risk >= prior_profit:
        assert decision.approved is False
        assert decision.risk_budget == Decimal("0")
    elif decision.approved:
        assert prior_profit - open_risk - decision.estimated_max_loss >= Decimal("0")


class _RiskEngineStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.engine = IntradayRiskEngine(Decimal("1000000"), date(2026, 12, 30))
        self.was_halted_this_day = False
        self.day_offset = 0

    @rule(symbol=st.sampled_from(["2330", "2317", "2454", "2308", "2382"]))
    def open_position(self, symbol: str) -> None:
        decision = self.engine.evaluate_entry(
            symbol, TradeSide.LONG, Decimal("100"), Decimal("99"), allow_odd_lot=True
        )
        if self.was_halted_this_day:
            assert decision.approved is False
            assert decision.reject_reason == "DAILY_LOSS_HALT"
            return
        if decision.approved:
            self.engine.register_open_risk(symbol, decision.estimated_max_loss)

    @rule(
        symbol=st.sampled_from(["2330", "2317", "2454", "2308", "2382"]),
        net_pnl=st.integers(min_value=-25_000, max_value=25_000).map(Decimal),
    )
    def close_position(self, symbol: str, net_pnl: Decimal) -> None:
        state = self.engine.record_closed_trade(symbol, net_pnl)
        daily_limit = state.starting_equity * state.daily_max_loss_pct
        if state.realized_pnl <= -daily_limit:
            assert state.halted is True
            assert state.halt_reason == "DAILY_LOSS_HALT"
        if state.halted:
            self.was_halted_this_day = True

    @rule()
    def next_trading_day(self) -> None:
        self.day_offset += 1
        state = self.engine.reset_for_day(date(2026, 12, 30) + timedelta(days=self.day_offset))
        self.was_halted_this_day = False
        assert state.realized_pnl == Decimal("0")
        assert state.open_risk_by_symbol == {}
        assert state.trades_closed == 0
        assert state.halted is False
        assert state.halt_reason is None

    @invariant()
    def halt_is_monotone_and_blocks_entries(self) -> None:
        if self.was_halted_this_day:
            assert self.engine.state.halted is True
            assert self.engine.active_trade_risk_budget(aggressive_profit_roll=False) == Decimal(
                "0"
            )
            assert self.engine.active_trade_risk_budget(aggressive_profit_roll=True) == Decimal("0")
            blocked = self.engine.evaluate_entry(
                "2330", TradeSide.SHORT, Decimal("100"), Decimal("101")
            )
            assert blocked.approved is False
            assert blocked.reject_reason == "DAILY_LOSS_HALT"


TestRiskEngineStateMachine = _RiskEngineStateMachine.TestCase

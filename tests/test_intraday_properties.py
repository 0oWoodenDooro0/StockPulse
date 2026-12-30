from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import CandleBar, TradeSide
from stockpulse.market.ticks import is_valid_tick, round_to_tick, step_ticks
from stockpulse.risk.engine import (
    BOARD_LOT_SHARES,
    IntradayRiskEngine,
    calculate_leg_commission,
    calculate_trade_pnl,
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

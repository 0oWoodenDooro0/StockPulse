from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from stockpulse.config import AppSettings
from stockpulse.engine.state_machine import (
    ActivePositionPlan,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.journal.store import JournalTradeRecord
from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import TradeSide
from stockpulse.risk.engine import (
    IntradayRiskEngine,
    SizingDecision,
    calculate_trade_pnl,
)

INTRADAY_EXIT_EVENTS: frozenset[SignalEventType] = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.EOD_FLATTEN,
    }
)


@dataclass
class OpenIntradayTrade:
    """In-memory ledger tracking an approved open intraday position."""

    side: TradeSide
    entry_time: datetime
    entry_price: Decimal
    initial_stop: Decimal
    shares: int
    max_loss: Decimal
    cost_adjusted_be: Decimal | None


@dataclass(frozen=True)
class IntradayLifecycleResult:
    """Outcome of applying one ``SignalEvent`` to an intraday position lifecycle."""

    open_trade: OpenIntradayTrade | None
    sizing: SizingDecision | None = None
    closed_trade: JournalTradeRecord | None = None
    opened: bool = False


def apply_intraday_position_event(
    event: SignalEvent,
    *,
    open_trade: OpenIntradayTrade | None,
    engine: SymbolAuctionEngine,
    risk_engine: IntradayRiskEngine,
    board_lot: int,
    settings: AppSettings,
    mode: str,
    trade_date: date | None = None,
    aggressive_profit_roll: bool = False,
) -> IntradayLifecycleResult:
    """Apply ENTRY_TRIGGER, MOVE_TO_BE, or exit event uniformly for live and backtest runners."""
    if event.event_type == SignalEventType.ENTRY_TRIGGER:
        if open_trade is not None or event.side is None or event.stop_price is None:
            return IntradayLifecycleResult(open_trade=open_trade)
        sizing = risk_engine.evaluate_entry(
            event.symbol,
            event.side,
            event.price,
            event.stop_price,
            board_lot=board_lot,
            fee_discount=settings.broker_fee_discount,
            aggressive_profit_roll=aggressive_profit_roll,
            enforce_cash_cap=settings.enforce_cash_cap,
        )
        if not sizing.approved:
            return IntradayLifecycleResult(open_trade=None, sizing=sizing, opened=False)
        engine.confirm_position_opened(
            ActivePositionPlan(
                side=event.side,
                entry_price=event.price,
                stop_price=event.stop_price,
                initial_stop_price=event.stop_price,
                retest_extreme=event.retest_extreme or event.price,
                target_poc=event.target_poc,
                is_trend_extension=event.is_trend_extension,
                cost_adjusted_be=sizing.cost_adjusted_be,
            )
        )
        risk_engine.register_open_risk(
            event.symbol,
            sizing.estimated_max_loss,
            notional=sizing.required_cash,
        )
        opened_trade = OpenIntradayTrade(
            side=event.side,
            entry_time=event.timestamp,
            entry_price=event.price,
            initial_stop=event.stop_price,
            shares=sizing.shares,
            max_loss=sizing.estimated_max_loss,
            cost_adjusted_be=sizing.cost_adjusted_be,
        )
        return IntradayLifecycleResult(open_trade=opened_trade, sizing=sizing, opened=True)

    if event.event_type == SignalEventType.MOVE_TO_BE:
        if open_trade is not None and open_trade.cost_adjusted_be is not None:
            engine.update_stop_price(open_trade.cost_adjusted_be, moved_to_be=True)
        return IntradayLifecycleResult(open_trade=open_trade)

    if event.event_type in INTRADAY_EXIT_EVENTS and open_trade is not None:
        gross, fees, net = calculate_trade_pnl(
            open_trade.side,
            open_trade.entry_price,
            event.price,
            open_trade.shares,
            settings.broker_fee_discount,
        )
        r_mult = net / open_trade.max_loss if open_trade.max_loss > Decimal("0") else None
        risk_engine.record_closed_trade(event.symbol, net)
        engine.mark_position_closed()
        record_day = (
            trade_date if trade_date is not None else event.timestamp.astimezone(TAIPEI_TZ).date()
        )
        record = JournalTradeRecord(
            trade_date=record_day,
            symbol=event.symbol,
            side=open_trade.side,
            mode=mode,
            entry_time=open_trade.entry_time,
            exit_time=event.timestamp,
            entry_price=open_trade.entry_price,
            exit_price=event.price,
            stop_price=open_trade.initial_stop,
            shares=open_trade.shares,
            gross_pnl=gross,
            fees_and_tax=fees,
            net_pnl=net,
            r_multiple=r_mult,
            exit_reason=event.event_type.value,
            notes=f"orderflow_mode={event.orderflow_mode.value}",
        )
        return IntradayLifecycleResult(open_trade=None, closed_trade=record)

    return IntradayLifecycleResult(open_trade=open_trade)

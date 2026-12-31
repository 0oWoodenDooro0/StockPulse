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
from stockpulse.engine.swing_machine import SwingAuctionEngine
from stockpulse.journal.store import JournalTradeRecord
from stockpulse.market.calendar import TAIPEI_TZ
from stockpulse.market.models import TradeSide
from stockpulse.risk.engine import (
    IntradayRiskEngine,
    SizingDecision,
    calculate_trade_pnl,
)
from stockpulse.risk.swing import (
    OpenSwingPosition,
    SwingRiskEngine,
    SwingSizingDecision,
)

INTRADAY_EXIT_EVENTS: frozenset[SignalEventType] = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.EOD_FLATTEN,
    }
)

SWING_EXIT_EVENTS: frozenset[SignalEventType] = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.BALANCE_RETURN_EXIT,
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
            allow_odd_lot=settings.allow_odd_lot,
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


def open_swing_position(
    event: SignalEvent,
    *,
    entry_date: date,
    engine: SwingAuctionEngine,
    risk_engine: SwingRiskEngine,
    board_lot: int,
    settings: AppSettings,
) -> tuple[OpenSwingPosition | None, SwingSizingDecision | None]:
    """Evaluate and open a Cash Swing position across risk and auction engines."""
    if event.symbol in risk_engine.state.open_positions or event.stop_price is None:
        return None, None
    sizing = risk_engine.evaluate_entry(
        event.symbol,
        TradeSide.LONG,
        event.price,
        event.stop_price,
        allow_odd_lot=settings.allow_odd_lot,
        board_lot=board_lot,
        fee_discount=settings.broker_fee_discount,
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )
    if not sizing.approved or sizing.cost_adjusted_be is None:
        return None, sizing
    pos = OpenSwingPosition(
        symbol=event.symbol,
        entry_date=entry_date,
        entry_price=event.price,
        stop_price=event.stop_price,
        shares=sizing.shares,
        cost_basis=sizing.cost_basis,
        risk_amount=sizing.estimated_max_loss,
        target_price=event.target_poc,
    )
    risk_engine.register_open_position(pos)
    engine.confirm_position_opened(
        entry_price=event.price,
        stop_price=event.stop_price,
        entry_date=entry_date,
        cost_adjusted_be=sizing.cost_adjusted_be,
        target_price=event.target_poc,
        is_trend_extension=event.is_trend_extension,
        retest_swing_high=event.retest_extreme,
    )
    return pos, sizing


def promote_swing_stop_to_be(
    symbol: str,
    new_stop: Decimal,
    *,
    engine: SwingAuctionEngine,
    risk_engine: SwingRiskEngine,
) -> OpenSwingPosition | None:
    """Monotonically promote an open Cash Swing position's stop to Cost-Adjusted Break-Even."""
    pos = risk_engine.state.open_positions.get(symbol)
    if pos is None or new_stop <= pos.stop_price:
        return None
    updated = risk_engine.update_open_stop(
        symbol,
        new_stop,
        new_risk_amount=Decimal("0"),
    )
    engine.update_stop_price(new_stop, moved_to_be=True)
    return updated


def close_swing_position(
    event: SignalEvent,
    *,
    pos: OpenSwingPosition,
    entry_time: datetime,
    exit_date: date,
    engine: SwingAuctionEngine,
    risk_engine: SwingRiskEngine,
    board_lot: int,
    settings: AppSettings,
    mode: str,
    stop_price_for_record: Decimal | None = None,
    risk_amount_for_r: Decimal | None = None,
) -> JournalTradeRecord:
    """Close a Cash Swing position across risk and auction engines and build its trade record.

    Raises ``ValueError`` from ``SwingRiskEngine.record_closed_trade`` if T+1 sellability is
    violated, leaving ``engine`` untouched so the caller can restore state.
    """
    gross, fees, net = calculate_trade_pnl(
        TradeSide.LONG,
        pos.entry_price,
        event.price,
        pos.shares,
        settings.broker_fee_discount,
        day_trade=False,
        symbol=event.symbol,
        board_lot=board_lot,
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )
    risk_engine.record_closed_trade(event.symbol, exit_date, net)
    engine.mark_position_closed()
    risk_denom = pos.risk_amount if risk_amount_for_r is None else risk_amount_for_r
    r_mult = net / risk_denom if risk_denom > Decimal("0") else None
    notes = f"orderflow_mode={event.orderflow_mode.value}"
    if event.reason:
        notes = f"{notes};reason={event.reason}"
    return JournalTradeRecord(
        trade_date=exit_date,
        symbol=event.symbol,
        side=TradeSide.LONG,
        mode=mode,
        entry_time=entry_time,
        exit_time=event.timestamp,
        entry_price=pos.entry_price,
        exit_price=event.price,
        stop_price=pos.stop_price if stop_price_for_record is None else stop_price_for_record,
        shares=pos.shares,
        gross_pnl=gross,
        fees_and_tax=fees,
        net_pnl=net,
        r_multiple=r_mult,
        exit_reason=event.event_type.value,
        notes=notes,
    )

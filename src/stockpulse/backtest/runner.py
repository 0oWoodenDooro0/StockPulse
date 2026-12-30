from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from stockpulse.config import AppSettings, normalize_tw_symbol
from stockpulse.engine.state_machine import (
    ActivePositionPlan,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.engine.volume_profile import build_volume_profile_from_bars
from stockpulse.journal.store import IntradayJournal, JournalSummary, JournalTradeRecord
from stockpulse.market.calendar import EOD_FLATTEN_TIME, TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradeSide
from stockpulse.risk.engine import IntradayRiskEngine, calculate_trade_pnl

logger = logging.getLogger(__name__)

_EXIT_EVENTS = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.EOD_FLATTEN,
    }
)


class _HistoricalRestClient(Protocol):
    def fetch_ticker_meta(self, symbol: str) -> TickerMeta: ...

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]: ...


class BacktestReport(BaseModel):
    """Summary report for a zero-lookahead historical replay (``BAR_PROXY`` mode)."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    start_date: date
    end_date: date
    orderflow_mode: OrderflowMode
    trading_days_evaluated: int
    starting_equity: Decimal
    ending_equity: Decimal
    summary: JournalSummary
    trades: list[JournalTradeRecord]
    daily_halts: int


@dataclass
class _OpenBacktestTrade:
    side: TradeSide
    entry_time: datetime
    entry_price: Decimal
    initial_stop: Decimal
    shares: int
    max_loss: Decimal
    cost_adjusted_be: Decimal | None


def _group_bars_by_day(bars: list[CandleBar]) -> dict[date, list[CandleBar]]:
    grouped: dict[date, list[CandleBar]] = defaultdict(list)
    for bar in bars:
        day = bar.timestamp.astimezone(TAIPEI_TZ).date()
        grouped[day].append(bar)
    return grouped


def _bar_completion_key(bar: CandleBar) -> tuple[datetime, int]:
    """Order completed bars chronologically by close time (1m before 5m on ties)."""
    local_ts = bar.timestamp.astimezone(TAIPEI_TZ)
    return (local_ts + timedelta(minutes=bar.timeframe_minutes), bar.timeframe_minutes)


def _summarize_records(trades: list[JournalTradeRecord]) -> JournalSummary:
    with IntradayJournal(Path(":memory:")) as temp_journal:
        for record in trades:
            temp_journal.record_trade(record)
        return temp_journal.summarize(mode="BACKTEST")


class BacktestRunner:
    """Zero-lookahead chronological backtest runner using ``OrderflowMode.BAR_PROXY``."""

    def __init__(
        self,
        rest_client: _HistoricalRestClient,
        calendar: TWSessionCalendar,
        settings: AppSettings,
        journal: IntradayJournal | None = None,
    ) -> None:
        self._rest_client = rest_client
        self._calendar = calendar
        self._settings = settings
        self._journal = journal

    def run(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        *,
        record_to_journal: bool = False,
        aggressive_profit_roll: bool = False,
    ) -> BacktestReport:
        """Replay historical 1m/5m bars strictly day-by-day with zero look-ahead."""
        norm_symbol = normalize_tw_symbol(symbol)
        if start_date > end_date:
            raise ValueError(f"start_date {start_date} must not follow end_date {end_date}")

        starting_equity = self._settings.account_equity
        trading_days = self._calendar.trading_days_between(start_date, end_date)
        if not trading_days:
            return BacktestReport(
                symbol=norm_symbol,
                start_date=start_date,
                end_date=end_date,
                orderflow_mode=OrderflowMode.BAR_PROXY,
                trading_days_evaluated=0,
                starting_equity=starting_equity,
                ending_equity=starting_equity,
                summary=_summarize_records([]),
                trades=[],
                daily_halts=0,
            )

        ticker_meta = self._rest_client.fetch_ticker_meta(norm_symbol)
        first_prior_day = self._calendar.previous_trading_day(trading_days[0])
        bars_5m = self._rest_client.fetch_historical_candles(
            norm_symbol, first_prior_day, end_date, timeframe=5
        )
        bars_1m = self._rest_client.fetch_historical_candles(
            norm_symbol, trading_days[0], end_date, timeframe=1
        )
        bars_5m_by_day = _group_bars_by_day(bars_5m)
        bars_1m_by_day = _group_bars_by_day(bars_1m)

        risk_engine = IntradayRiskEngine(starting_equity, trading_days[0])
        current_equity = starting_equity
        trades: list[JournalTradeRecord] = []
        trading_days_evaluated = 0
        daily_halts = 0
        untouched_prior_pocs: set[Decimal] = set()

        for day in trading_days:
            prev_day = self._calendar.previous_trading_day(day)
            prior_bars = sorted(bars_5m_by_day.get(prev_day, []), key=_bar_completion_key)
            prior_profile = build_volume_profile_from_bars(prior_bars)
            if prior_profile is None:
                logger.warning(
                    "status=DEGRADED backtest symbol=%s day=%s prior_day=%s "
                    "cause=missing_prior_volume_profile",
                    norm_symbol,
                    day.isoformat(),
                    prev_day.isoformat(),
                )
                continue

            untouched_prior_pocs.add(prior_profile.poc)
            risk_engine.reset_for_day(day, current_equity)
            trading_days_evaluated += 1

            engine = SymbolAuctionEngine(
                norm_symbol,
                prior_profile,
                prior_pocs=sorted(untouched_prior_pocs),
                allow_short=self._settings.allow_short,
                can_day_trade=ticker_meta.can_day_trade,
                orderflow_mode=OrderflowMode.BAR_PROXY,
            )

            day_bars = sorted(
                bars_1m_by_day.get(day, []) + bars_5m_by_day.get(day, []),
                key=_bar_completion_key,
            )
            open_trade: _OpenBacktestTrade | None = None
            last_close: Decimal | None = None
            last_ts: datetime | None = None

            for bar in day_bars:
                last_close = bar.close
                last_ts = bar.timestamp.astimezone(TAIPEI_TZ)
                events = (
                    engine.on_1m_bar(bar) if bar.timeframe_minutes == 1 else engine.on_5m_bar(bar)
                )
                open_trade = self._process_events(
                    events=events,
                    day=day,
                    symbol=norm_symbol,
                    board_lot=ticker_meta.board_lot,
                    engine=engine,
                    risk_engine=risk_engine,
                    open_trade=open_trade,
                    trades=trades,
                    record_to_journal=record_to_journal,
                    aggressive_profit_roll=aggressive_profit_roll,
                )

            # Guarantee zero overnight exposure even if the session lacks a >= 13:15 bar.
            if open_trade is not None and last_close is not None:
                eod_ts = datetime.combine(day, EOD_FLATTEN_TIME, tzinfo=TAIPEI_TZ)
                flatten_ts = max(eod_ts, last_ts) if last_ts is not None else eod_ts
                eod_event = engine.check_eod_flatten(flatten_ts, last_close)
                if eod_event is not None:
                    open_trade = self._process_events(
                        events=[eod_event],
                        day=day,
                        symbol=norm_symbol,
                        board_lot=ticker_meta.board_lot,
                        engine=engine,
                        risk_engine=risk_engine,
                        open_trade=open_trade,
                        trades=trades,
                        record_to_journal=record_to_journal,
                        aggressive_profit_roll=aggressive_profit_roll,
                    )

            # Drop prior POCs that were touched during this completed session.
            if engine.session_low is not None and engine.session_high is not None:
                untouched_prior_pocs = {
                    poc
                    for poc in untouched_prior_pocs
                    if not (engine.session_low <= poc <= engine.session_high)
                }

            if risk_engine.state.halted:
                daily_halts += 1
            current_equity += risk_engine.state.realized_pnl

            if record_to_journal and self._journal is not None:
                self._journal.upsert_daily_session(risk_engine.state)

        summary = _summarize_records(trades)
        ending_equity = starting_equity + summary.net_pnl
        return BacktestReport(
            symbol=norm_symbol,
            start_date=start_date,
            end_date=end_date,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            trading_days_evaluated=trading_days_evaluated,
            starting_equity=starting_equity,
            ending_equity=ending_equity,
            summary=summary,
            trades=trades,
            daily_halts=daily_halts,
        )

    def _process_events(
        self,
        *,
        events: list[SignalEvent],
        day: date,
        symbol: str,
        board_lot: int,
        engine: SymbolAuctionEngine,
        risk_engine: IntradayRiskEngine,
        open_trade: _OpenBacktestTrade | None,
        trades: list[JournalTradeRecord],
        record_to_journal: bool,
        aggressive_profit_roll: bool,
    ) -> _OpenBacktestTrade | None:
        for event in events:
            if event.event_type == SignalEventType.ENTRY_TRIGGER:
                if open_trade is not None or event.side is None or event.stop_price is None:
                    continue
                sizing = risk_engine.evaluate_entry(
                    symbol,
                    event.side,
                    event.price,
                    event.stop_price,
                    board_lot=board_lot,
                    allow_odd_lot=self._settings.allow_odd_lot,
                    fee_discount=self._settings.broker_fee_discount,
                    aggressive_profit_roll=aggressive_profit_roll,
                )
                if not sizing.approved:
                    continue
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
                risk_engine.register_open_risk(symbol, sizing.estimated_max_loss)
                open_trade = _OpenBacktestTrade(
                    side=event.side,
                    entry_time=event.timestamp,
                    entry_price=event.price,
                    initial_stop=event.stop_price,
                    shares=sizing.shares,
                    max_loss=sizing.estimated_max_loss,
                    cost_adjusted_be=sizing.cost_adjusted_be,
                )
            elif event.event_type == SignalEventType.MOVE_TO_BE:
                if open_trade is not None and open_trade.cost_adjusted_be is not None:
                    engine.update_stop_price(open_trade.cost_adjusted_be, moved_to_be=True)
            elif event.event_type in _EXIT_EVENTS and open_trade is not None:
                gross, fees, net = calculate_trade_pnl(
                    open_trade.side,
                    open_trade.entry_price,
                    event.price,
                    open_trade.shares,
                    self._settings.broker_fee_discount,
                )
                r_mult = net / open_trade.max_loss if open_trade.max_loss > Decimal("0") else None
                risk_engine.record_closed_trade(symbol, net)
                engine.mark_position_closed()
                record = JournalTradeRecord(
                    trade_date=day,
                    symbol=symbol,
                    side=open_trade.side,
                    mode="BACKTEST",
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
                    notes=f"orderflow_mode={OrderflowMode.BAR_PROXY.value}",
                )
                trades.append(record)
                if record_to_journal and self._journal is not None:
                    self._journal.record_trade(record)
                open_trade = None
        return open_trade

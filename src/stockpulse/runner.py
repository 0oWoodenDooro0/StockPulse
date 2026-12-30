from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from stockpulse.config import AppSettings, dedupe_tw_symbols
from stockpulse.engine.state_machine import (
    ActivePositionPlan,
    EngineState,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.engine.volume_profile import VolumeProfile, build_volume_profile_from_bars
from stockpulse.journal.store import IntradayJournal, JournalTradeRecord
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import LocalBarAggregator
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradePrint, TradeSide
from stockpulse.notify.discord import DiscordNotifier
from stockpulse.risk.engine import IntradayRiskEngine, SizingDecision, calculate_trade_pnl

logger = logging.getLogger(__name__)

_EXIT_EVENTS = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.EOD_FLATTEN,
    }
)
_PRIOR_POC_LOOKBACK_DAYS = 5


class _RestClientProtocol(Protocol):
    def fetch_ticker_meta(self, symbol: str) -> TickerMeta: ...

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]: ...

    def fetch_intraday_candles(self, symbol: str, timeframe: int = 5) -> list[CandleBar]: ...

    def fetch_intraday_trades(self, symbol: str, *, limit: int = 500) -> list[TradePrint]: ...


class _StreamClientProtocol(Protocol):
    def validate_symbols(self, symbols: Sequence[str]) -> list[str]: ...

    def stream_trades(
        self,
        symbols: Sequence[str],
        *,
        max_reconnects: int = 3,
    ) -> AsyncIterator[TradePrint]: ...


class SymbolScanRow(BaseModel):
    """Snapshot row produced by ``run_scan`` for one Taiwan equity symbol."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    name: str = ""
    can_day_trade: bool = False
    prior_val: Decimal | None = None
    prior_poc: Decimal | None = None
    prior_vah: Decimal | None = None
    last_price: Decimal | None = None
    state: str = EngineState.BALANCED.value
    active_lvns: list[Decimal] = Field(default_factory=list)
    cvd: int = 0
    orderflow_mode: OrderflowMode = OrderflowMode.TICK_AGGRESSOR
    degraded_reason: str | None = None


@dataclass
class _OpenLiveTrade:
    side: TradeSide
    entry_time: datetime
    entry_price: Decimal
    initial_stop: Decimal
    shares: int
    max_loss: Decimal
    cost_adjusted_be: Decimal | None


@dataclass
class WatchBootstrapResult:
    """Per-session bootstrap output shared by ``run_watch`` and ``TradingDaySupervisor``."""

    engines: dict[str, SymbolAuctionEngine]
    meta_by_symbol: dict[str, TickerMeta]
    last_prices: dict[str, Decimal]
    rows: list[SymbolScanRow]


def bootstrap_watch_session(
    validated_symbols: Sequence[str],
    *,
    session_date: date,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
) -> WatchBootstrapResult:
    """Bootstrap prior volume profiles and intraday history for live watching."""
    prev_day = calendar.previous_trading_day(session_date)
    engines: dict[str, SymbolAuctionEngine] = {}
    meta_by_symbol: dict[str, TickerMeta] = {}
    last_prices: dict[str, Decimal] = {}
    rows: list[SymbolScanRow] = []

    for sym in validated_symbols:
        try:
            meta = rest_client.fetch_ticker_meta(sym)
            prior_profile, prior_pocs = _load_prior_profile_and_pocs(
                rest_client,
                calendar,
                sym,
                prev_day,
                include_lookback_pocs=True,
            )
            if prior_profile is None:
                logger.warning(
                    "status=DEGRADED watch_bootstrap symbol=%s cause=missing_prior_volume_profile",
                    sym,
                )
                rows.append(
                    SymbolScanRow(
                        symbol=sym,
                        name=meta.name,
                        can_day_trade=meta.can_day_trade,
                        degraded_reason="missing_prior_volume_profile",
                    )
                )
                continue
            bars_5m = rest_client.fetch_intraday_candles(sym, timeframe=5)
            bars_1m = rest_client.fetch_intraday_candles(sym, timeframe=1)
            trades = rest_client.fetch_intraday_trades(sym)
            engine = SymbolAuctionEngine(
                sym,
                prior_profile,
                prior_pocs=prior_pocs,
                allow_short=settings.allow_short,
                can_day_trade=meta.can_day_trade,
                orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            )
            last_price = _replay_chronologically(engine, bars_5m, bars_1m, trades, session_date)
            meta_by_symbol[sym] = meta
            engines[sym] = engine
            if last_price is not None:
                last_prices[sym] = last_price
            rows.append(
                SymbolScanRow(
                    symbol=sym,
                    name=meta.name,
                    can_day_trade=meta.can_day_trade,
                    prior_val=prior_profile.val,
                    prior_poc=prior_profile.poc,
                    prior_vah=prior_profile.vah,
                    last_price=last_price,
                    state=engine.state.value,
                    active_lvns=list(engine.active_lvns),
                    cvd=engine.current_cvd,
                    orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
                )
            )
        except Exception as exc:
            logger.warning(
                "status=DEGRADED watch_bootstrap symbol=%s cause=%s",
                sym,
                type(exc).__name__,
            )
            rows.append(SymbolScanRow(symbol=sym, degraded_reason=type(exc).__name__))

    return WatchBootstrapResult(
        engines=engines,
        meta_by_symbol=meta_by_symbol,
        last_prices=last_prices,
        rows=rows,
    )


def _lookback_start(calendar: TWSessionCalendar, prev_day: date) -> date:
    cursor = prev_day
    for _ in range(_PRIOR_POC_LOOKBACK_DAYS - 1):
        cursor = calendar.previous_trading_day(cursor)
    return cursor


def _load_prior_profile_and_pocs(
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
    symbol: str,
    prev_day: date,
    *,
    include_lookback_pocs: bool = False,
) -> tuple[VolumeProfile | None, list[Decimal]]:
    start_day = _lookback_start(calendar, prev_day) if include_lookback_pocs else prev_day
    raw_bars = rest_client.fetch_historical_candles(symbol, start_day, prev_day, timeframe=5)
    by_day: dict[date, list[CandleBar]] = defaultdict(list)
    for bar in raw_bars:
        bar_day = bar.timestamp.astimezone(TAIPEI_TZ).date()
        if bar_day <= prev_day:
            by_day[bar_day].append(bar)

    prev_bars = by_day.get(prev_day, [])
    prior_profile = build_volume_profile_from_bars(prev_bars)
    if prior_profile is None:
        return None, []

    if not include_lookback_pocs:
        return prior_profile, [prior_profile.poc]

    untouched_pocs: set[Decimal] = set()
    for d in sorted(by_day):
        day_bars = by_day[d]
        day_vp = build_volume_profile_from_bars(day_bars)
        if day_vp is None:
            continue
        day_low = min(b.low for b in day_bars)
        day_high = max(b.high for b in day_bars)
        untouched_pocs = {p for p in untouched_pocs if not (day_low <= p <= day_high)}
        untouched_pocs.add(day_vp.poc)
    untouched_pocs.add(prior_profile.poc)
    return prior_profile, sorted(untouched_pocs)


def _replay_chronologically(
    engine: SymbolAuctionEngine,
    bars_5m: list[CandleBar],
    bars_1m: list[CandleBar],
    trades: list[TradePrint],
    session_date: date,
) -> Decimal | None:
    """Replay trades and completed bars strictly by completion timestamp for one session."""
    timeline: list[tuple[datetime, int, str, TradePrint | CandleBar]] = []
    for trade in trades:
        local_ts = trade.timestamp.astimezone(TAIPEI_TZ)
        if local_ts.date() == session_date:
            timeline.append((local_ts, 0, "trade", trade))
    for bar in bars_1m:
        local_ts = bar.timestamp.astimezone(TAIPEI_TZ)
        if local_ts.date() == session_date:
            timeline.append((local_ts + timedelta(minutes=1), 1, "1m", bar))
    for bar in bars_5m:
        local_ts = bar.timestamp.astimezone(TAIPEI_TZ)
        if local_ts.date() == session_date:
            timeline.append((local_ts + timedelta(minutes=5), 2, "5m", bar))

    timeline.sort(key=lambda item: (item[0], item[1]))
    last_price: Decimal | None = None
    for _, _, kind, obj in timeline:
        if kind == "trade":
            assert isinstance(obj, TradePrint)
            engine.on_trade(obj)
            last_price = obj.price
        elif kind == "1m":
            assert isinstance(obj, CandleBar)
            engine.on_1m_bar(obj)
            last_price = obj.close
        else:
            assert isinstance(obj, CandleBar)
            engine.on_5m_bar(obj)
            last_price = obj.close
    return last_price


def run_scan(
    symbols: Sequence[str],
    *,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
    notifier: DiscordNotifier | None = None,
    dry_run: bool = False,
    as_of_date: date | None = None,
) -> list[SymbolScanRow]:
    """Scan symbols using throttled REST snapshots, isolating per-symbol failures."""
    scan_date = as_of_date or datetime.now(TAIPEI_TZ).date()
    prev_day = calendar.previous_trading_day(scan_date)
    rows: list[SymbolScanRow] = []

    for sym in dedupe_tw_symbols(symbols):
        try:
            meta = rest_client.fetch_ticker_meta(sym)
            prior_profile, prior_pocs = _load_prior_profile_and_pocs(
                rest_client, calendar, sym, prev_day
            )
            if prior_profile is None:
                logger.warning(
                    "status=DEGRADED scan symbol=%s cause=missing_prior_volume_profile",
                    sym,
                )
                rows.append(
                    SymbolScanRow(
                        symbol=sym,
                        name=meta.name,
                        can_day_trade=meta.can_day_trade,
                        degraded_reason="missing_prior_volume_profile",
                    )
                )
                continue

            bars_5m = rest_client.fetch_intraday_candles(sym, timeframe=5)
            bars_1m = rest_client.fetch_intraday_candles(sym, timeframe=1)
            trades = rest_client.fetch_intraday_trades(sym)
            orderflow_mode = OrderflowMode.TICK_AGGRESSOR if trades else OrderflowMode.BAR_PROXY

            engine = SymbolAuctionEngine(
                sym,
                prior_profile,
                prior_pocs=prior_pocs,
                allow_short=settings.allow_short,
                can_day_trade=meta.can_day_trade,
                orderflow_mode=orderflow_mode,
            )
            last_price = _replay_chronologically(engine, bars_5m, bars_1m, trades, scan_date)
            rows.append(
                SymbolScanRow(
                    symbol=sym,
                    name=meta.name,
                    can_day_trade=meta.can_day_trade,
                    prior_val=prior_profile.val,
                    prior_poc=prior_profile.poc,
                    prior_vah=prior_profile.vah,
                    last_price=last_price,
                    state=engine.state.value,
                    active_lvns=list(engine.active_lvns),
                    cvd=engine.current_cvd,
                    orderflow_mode=orderflow_mode,
                )
            )
        except Exception as exc:
            logger.warning(
                "status=DEGRADED scan symbol=%s cause=%s",
                sym,
                type(exc).__name__,
            )
            rows.append(SymbolScanRow(symbol=sym, degraded_reason=type(exc).__name__))

    if notifier is not None and rows:
        notifier.send_payload(notifier.format_scan_embed(rows), dry_run=dry_run)
    return rows


def _process_live_events(
    events: list[SignalEvent],
    *,
    meta_by_symbol: dict[str, TickerMeta],
    engines: dict[str, SymbolAuctionEngine],
    open_trades: dict[str, _OpenLiveTrade],
    emitted_events: list[SignalEvent],
    risk_engine: IntradayRiskEngine,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    settings: AppSettings,
    dry_run: bool,
    aggressive_profit_roll: bool,
    halted_notified: bool,
) -> bool:
    for event in events:
        emitted_events.append(event)
        meta = meta_by_symbol[event.symbol]
        engine = engines[event.symbol]
        sizing: SizingDecision | None = None

        if event.event_type == SignalEventType.ENTRY_TRIGGER:
            if (
                event.symbol not in open_trades
                and event.side is not None
                and event.stop_price is not None
            ):
                sizing = risk_engine.evaluate_entry(
                    event.symbol,
                    event.side,
                    event.price,
                    event.stop_price,
                    board_lot=meta.board_lot,
                    allow_odd_lot=settings.allow_odd_lot,
                    fee_discount=settings.broker_fee_discount,
                    aggressive_profit_roll=aggressive_profit_roll,
                )
                if sizing.approved:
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
                    risk_engine.register_open_risk(event.symbol, sizing.estimated_max_loss)
                    open_trades[event.symbol] = _OpenLiveTrade(
                        side=event.side,
                        entry_time=event.timestamp,
                        entry_price=event.price,
                        initial_stop=event.stop_price,
                        shares=sizing.shares,
                        max_loss=sizing.estimated_max_loss,
                        cost_adjusted_be=sizing.cost_adjusted_be,
                    )
                    journal.upsert_daily_session(risk_engine.state)

        elif event.event_type == SignalEventType.MOVE_TO_BE:
            active = open_trades.get(event.symbol)
            if active is not None and active.cost_adjusted_be is not None:
                engine.update_stop_price(active.cost_adjusted_be, moved_to_be=True)

        elif event.event_type in _EXIT_EVENTS:
            active = open_trades.pop(event.symbol, None)
            if active is not None:
                gross, fees, net = calculate_trade_pnl(
                    active.side,
                    active.entry_price,
                    event.price,
                    active.shares,
                    settings.broker_fee_discount,
                )
                r_mult = net / active.max_loss if active.max_loss > Decimal("0") else None
                risk_engine.record_closed_trade(event.symbol, net)
                engine.mark_position_closed()
                trade_day = event.timestamp.astimezone(TAIPEI_TZ).date()
                journal.record_trade(
                    JournalTradeRecord(
                        trade_date=trade_day,
                        symbol=event.symbol,
                        side=active.side,
                        mode="LIVE",
                        entry_time=active.entry_time,
                        exit_time=event.timestamp,
                        entry_price=active.entry_price,
                        exit_price=event.price,
                        stop_price=active.initial_stop,
                        shares=active.shares,
                        gross_pnl=gross,
                        fees_and_tax=fees,
                        net_pnl=net,
                        r_multiple=r_mult,
                        exit_reason=event.event_type.value,
                        notes=f"orderflow_mode={event.orderflow_mode.value}",
                    )
                )
                journal.upsert_daily_session(risk_engine.state)
                if risk_engine.state.halted and not halted_notified:
                    halted_notified = True
                    notifier.send_payload(
                        notifier.format_halt_embed(risk_engine.state),
                        dry_run=dry_run,
                    )

        journal.record_signal_event(
            timestamp=event.timestamp,
            symbol=event.symbol,
            event_type=event.event_type.value,
            side=event.side,
            price=event.price,
            details={
                "orderflow_mode": event.orderflow_mode.value,
                "cvd": event.cvd,
                "reason": event.reason,
                "stop_price": event.stop_price,
                "target_poc": event.target_poc,
                "lvn_price": event.lvn_price,
                "approved": sizing.approved if sizing is not None else None,
                "reject_reason": sizing.reject_reason if sizing is not None else None,
            },
        )
        notifier.send_payload(
            notifier.format_signal_embed(event, sizing=sizing, risk_state=risk_engine.state),
            dry_run=dry_run,
        )
    return halted_notified


def _process_live_trade_step(
    trade: TradePrint,
    *,
    aggregator: LocalBarAggregator,
    meta_by_symbol: dict[str, TickerMeta],
    engines: dict[str, SymbolAuctionEngine],
    open_trades: dict[str, _OpenLiveTrade],
    emitted_events: list[SignalEvent],
    risk_engine: IntradayRiskEngine,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    settings: AppSettings,
    dry_run: bool,
    aggressive_profit_roll: bool,
    halted_notified: bool,
) -> bool:
    """Ingest one live trade print into aggregator + engine and dispatch resulting events."""
    engine = engines.get(trade.symbol)
    if engine is None:
        return halted_notified

    completed_bars = sorted(
        aggregator.ingest(trade),
        key=lambda b: (
            b.timestamp + timedelta(minutes=b.timeframe_minutes),
            b.timeframe_minutes,
        ),
    )
    for bar in completed_bars:
        bar_events = (
            engine.on_1m_bar(bar) if bar.timeframe_minutes == 1 else engine.on_5m_bar(bar)
        )
        if bar_events:
            halted_notified = _process_live_events(
                bar_events,
                meta_by_symbol=meta_by_symbol,
                engines=engines,
                open_trades=open_trades,
                emitted_events=emitted_events,
                risk_engine=risk_engine,
                journal=journal,
                notifier=notifier,
                settings=settings,
                dry_run=dry_run,
                aggressive_profit_roll=aggressive_profit_roll,
                halted_notified=halted_notified,
            )

    trade_events = engine.on_trade(trade)
    if trade_events:
        halted_notified = _process_live_events(
            trade_events,
            meta_by_symbol=meta_by_symbol,
            engines=engines,
            open_trades=open_trades,
            emitted_events=emitted_events,
            risk_engine=risk_engine,
            journal=journal,
            notifier=notifier,
            settings=settings,
            dry_run=dry_run,
            aggressive_profit_roll=aggressive_profit_roll,
            halted_notified=halted_notified,
        )
    return halted_notified


async def run_watch(
    symbols: Sequence[str],
    *,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    stream_client: _StreamClientProtocol,
    calendar: TWSessionCalendar,
    risk_engine: IntradayRiskEngine,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    dry_run: bool = False,
    max_events: int | None = None,
    aggressive_profit_roll: bool = False,
) -> list[SignalEvent]:
    """Stream live ``trades`` ticks (<= 5 symbols) through engine, risk, journal, and Discord."""
    validated = stream_client.validate_symbols(symbols)
    if len(validated) > settings.fugle_ws_max_symbols:
        raise ValueError(
            f"Fugle Free Tier allows at most {settings.fugle_ws_max_symbols} streamed symbols, "
            f"got {len(validated)}"
        )

    session_date = risk_engine.state.trade_date
    bootstrapped = bootstrap_watch_session(
        validated,
        session_date=session_date,
        settings=settings,
        rest_client=rest_client,
        calendar=calendar,
    )
    engines = bootstrapped.engines
    meta_by_symbol = bootstrapped.meta_by_symbol

    if not engines:
        logger.warning("status=DEGRADED watch cause=no_symbols_bootstrapped")
        return []

    aggregator = LocalBarAggregator((1, 5))
    open_trades: dict[str, _OpenLiveTrade] = {}
    emitted_events: list[SignalEvent] = []
    halted_notified = risk_engine.state.halted

    async for trade in stream_client.stream_trades(validated):
        engine = engines.get(trade.symbol)
        if engine is None:
            continue

        trade_day = trade.timestamp.astimezone(TAIPEI_TZ).date()
        if trade_day != risk_engine.state.trade_date:
            next_equity = risk_engine.state.starting_equity + risk_engine.state.realized_pnl
            risk_engine.reset_for_day(trade_day, next_equity)
            journal.upsert_daily_session(risk_engine.state)
            halted_notified = False

        halted_notified = _process_live_trade_step(
            trade,
            aggregator=aggregator,
            meta_by_symbol=meta_by_symbol,
            engines=engines,
            open_trades=open_trades,
            emitted_events=emitted_events,
            risk_engine=risk_engine,
            journal=journal,
            notifier=notifier,
            settings=settings,
            dry_run=dry_run,
            aggressive_profit_roll=aggressive_profit_roll,
            halted_notified=halted_notified,
        )

        if max_events is not None and len(emitted_events) >= max_events:
            break

    return emitted_events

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
from stockpulse.engine.lifecycle import (
    OpenIntradayTrade,
    apply_intraday_position_event,
)
from stockpulse.engine.state_machine import (
    EngineState,
    SignalEvent,
    SymbolAuctionEngine,
)
from stockpulse.engine.volume_profile import (
    PRIOR_POC_LOOKBACK_DAYS,
    VolumeProfile,
    build_volume_profile_from_bars,
    compute_untouched_prior_pocs,
)
from stockpulse.journal.store import IntradayJournal
from stockpulse.market.calendar import EOD_FLATTEN_TIME, TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import LocalBarAggregator
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradePrint
from stockpulse.notify.discord import DiscordNotifier
from stockpulse.risk.engine import IntradayRiskEngine

logger = logging.getLogger(__name__)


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
                session_date,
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


def _load_prior_profile_and_pocs(
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
    symbol: str,
    session_date: date,
) -> tuple[VolumeProfile | None, list[Decimal]]:
    prior_days = calendar.previous_n_trading_days(session_date, PRIOR_POC_LOOKBACK_DAYS)
    prev_day = prior_days[-1]
    prior_day_set = set(prior_days)
    raw_bars = rest_client.fetch_historical_candles(symbol, prior_days[0], prev_day, timeframe=5)
    by_day: dict[date, list[CandleBar]] = defaultdict(list)
    for bar in raw_bars:
        bar_day = bar.timestamp.astimezone(TAIPEI_TZ).date()
        if bar_day in prior_day_set:
            by_day[bar_day].append(bar)

    prev_bars = by_day.get(prev_day, [])
    prior_profile = build_volume_profile_from_bars(prev_bars)
    if prior_profile is None:
        return None, []

    return prior_profile, compute_untouched_prior_pocs(by_day, prior_days)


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
    rows: list[SymbolScanRow] = []

    for sym in dedupe_tw_symbols(symbols):
        try:
            meta = rest_client.fetch_ticker_meta(sym)
            prior_profile, prior_pocs = _load_prior_profile_and_pocs(
                rest_client, calendar, sym, scan_date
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
        notifier.send_payload(
            notifier.format_scan_embed(rows),
            dry_run=dry_run,
        )
    return rows


def _process_live_events(
    events: list[SignalEvent],
    *,
    meta_by_symbol: dict[str, TickerMeta],
    engines: dict[str, SymbolAuctionEngine],
    open_trades: dict[str, OpenIntradayTrade],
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
        outcome = apply_intraday_position_event(
            event,
            open_trade=open_trades.get(event.symbol),
            engine=engine,
            risk_engine=risk_engine,
            board_lot=meta.board_lot,
            settings=settings,
            mode="LIVE",
            aggressive_profit_roll=aggressive_profit_roll,
        )
        sizing = outcome.sizing
        if outcome.open_trade is not None:
            open_trades[event.symbol] = outcome.open_trade
        else:
            open_trades.pop(event.symbol, None)

        if outcome.opened:
            journal.upsert_daily_session(risk_engine.state)
        elif outcome.closed_trade is not None:
            journal.record_trade(outcome.closed_trade)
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
    open_trades: dict[str, OpenIntradayTrade],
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
    session_date: date | None = None,
) -> list[SignalEvent]:
    """Stream live ``trades`` ticks (<= 5 symbols) through engine, risk, journal, and Discord."""
    validated = stream_client.validate_symbols(symbols)
    if len(validated) > settings.fugle_ws_max_symbols:
        raise ValueError(
            f"Fugle Free Tier allows at most {settings.fugle_ws_max_symbols} streamed symbols, "
            f"got {len(validated)}"
        )

    watch_date = session_date or risk_engine.state.trade_date
    bootstrapped = bootstrap_watch_session(
        validated,
        session_date=watch_date,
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
    open_trades: dict[str, OpenIntradayTrade] = {}
    last_prices = dict(bootstrapped.last_prices)
    emitted_events: list[SignalEvent] = []
    halted_notified = risk_engine.state.halted

    async for trade in stream_client.stream_trades(validated):
        trade_day = trade.timestamp.astimezone(TAIPEI_TZ).date()
        if trade_day < risk_engine.state.trade_date:
            continue

        if trade_day > risk_engine.state.trade_date:
            if open_trades:
                prev_eod_ts = datetime.combine(
                    risk_engine.state.trade_date, EOD_FLATTEN_TIME, tzinfo=TAIPEI_TZ
                )
                flatten_events: list[SignalEvent] = []
                for sym, active in list(open_trades.items()):
                    prev_engine = engines.get(sym)
                    if prev_engine is None:
                        continue
                    ev = prev_engine.check_eod_flatten(
                        prev_eod_ts, last_prices.get(sym, active.entry_price)
                    )
                    if ev is not None:
                        flatten_events.append(ev)
                if flatten_events:
                    halted_notified = _process_live_events(
                        flatten_events,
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

            next_equity = risk_engine.state.starting_equity + risk_engine.state.realized_pnl
            risk_engine.reset_for_day(trade_day, next_equity)
            journal.upsert_daily_session(risk_engine.state)
            halted_notified = False

            rolled = bootstrap_watch_session(
                validated,
                session_date=trade_day,
                settings=settings,
                rest_client=rest_client,
                calendar=calendar,
            )
            engines = rolled.engines
            meta_by_symbol = rolled.meta_by_symbol
            last_prices = dict(rolled.last_prices)
            aggregator = LocalBarAggregator((1, 5))
            open_trades = {}
            if not engines:
                logger.warning(
                    "status=DEGRADED watch_rollover trade_date=%s cause=no_symbols_bootstrapped",
                    trade_day.isoformat(),
                )
                continue

        if trade.symbol not in engines:
            continue
        last_prices[trade.symbol] = trade.price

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

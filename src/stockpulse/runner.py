from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from stockpulse.config import AppSettings, StrategyMode, dedupe_tw_symbols
from stockpulse.engine.lifecycle import (
    SWING_EXIT_EVENTS,
    OpenIntradayTrade,
    apply_intraday_position_event,
    close_swing_position,
    open_swing_position,
    promote_swing_stop_to_be,
)
from stockpulse.engine.state_machine import (
    EngineState,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.engine.swing_machine import SwingAuctionEngine
from stockpulse.engine.volume_profile import (
    PRIOR_POC_LOOKBACK_DAYS,
    VolumeProfile,
    build_volume_profile_from_bars,
    compute_untouched_prior_pocs,
)
from stockpulse.journal.store import IntradayJournal
from stockpulse.market.calendar import EOD_FLATTEN_TIME, TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import LocalBarAggregator
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradePrint, TradeSide
from stockpulse.notify.discord import DiscordNotifier
from stockpulse.risk.engine import (
    IntradayRiskEngine,
    compute_cost_adjusted_be,
)
from stockpulse.risk.swing import (
    OpenSwingPosition,
    SwingRiskEngine,
    SwingSizingDecision,
)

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

    engines: dict[str, SymbolAuctionEngine | SwingAuctionEngine]
    meta_by_symbol: dict[str, TickerMeta]
    last_prices: dict[str, Decimal]
    rows: list[SymbolScanRow]


def load_swing_risk_engine(
    journal: IntradayJournal,
    settings: AppSettings,
) -> SwingRiskEngine:
    """Rebuild a ``SwingRiskEngine`` from persisted SQLite state, or initialize from settings."""
    state = journal.get_portfolio_state(mode="swing")
    if state is not None:
        return SwingRiskEngine.from_state(state)
    engine = SwingRiskEngine(
        settings.account_equity,
        risk_pct=settings.swing_risk_pct,
        max_positions=settings.swing_max_positions,
        max_drawdown_pct=settings.swing_max_drawdown_pct,
    )
    # Recover any persisted positions even if the swing state row was lost.
    for position in journal.list_open_positions():
        engine.state.open_positions[position.symbol] = position
    return engine


def _restore_swing_position(
    engine: SwingAuctionEngine,
    pos: OpenSwingPosition,
    meta: TickerMeta,
    settings: AppSettings,
) -> None:
    try:
        cost_adjusted_be = compute_cost_adjusted_be(
            TradeSide.LONG,
            pos.entry_price,
            pos.shares,
            settings.broker_fee_discount,
            day_trade=False,
            symbol=pos.symbol,
            board_lot=meta.board_lot,
            odd_lot_min_commission=settings.odd_lot_min_commission,
        )
    except ValueError as exc:
        logger.warning(
            "status=DEGRADED restore_swing_position symbol=%s "
            "cause=cost_adjusted_be_unreachable error=%s",
            pos.symbol,
            exc,
        )
        raise
    engine.restore_open_position(
        entry_price=pos.entry_price,
        stop_price=pos.stop_price,
        entry_date=pos.entry_date,
        cost_adjusted_be=cost_adjusted_be,
        target_price=pos.target_price,
        is_trend_extension=pos.target_price is None,
        moved_to_be=pos.stop_price >= cost_adjusted_be,
        t0_stop_breached=pos.t0_stop_breached,
    )


def _bootstrap_swing_symbol(
    sym: str,
    *,
    session_date: date,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
    open_position: OpenSwingPosition | None,
) -> tuple[SwingAuctionEngine | None, TickerMeta, Decimal | None, SymbolScanRow]:
    meta = rest_client.fetch_ticker_meta(sym)
    weekly_profile, prior_pocs = _load_weekly_profile_and_pocs(
        rest_client,
        calendar,
        sym,
        session_date,
        settings.swing_profile_days,
    )
    if weekly_profile is None:
        logger.warning(
            "status=DEGRADED watch_bootstrap symbol=%s cause=missing_weekly_volume_profile",
            sym,
        )
        return (
            None,
            meta,
            None,
            SymbolScanRow(
                symbol=sym,
                name=meta.name,
                can_day_trade=meta.can_day_trade,
                degraded_reason="missing_weekly_volume_profile",
            ),
        )

    engine = SwingAuctionEngine(
        sym,
        weekly_profile,
        prior_pocs=prior_pocs,
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
    )
    last_price: Decimal | None = None
    if open_position is not None:
        _restore_swing_position(engine, open_position, meta, settings)
    else:
        bars_60m = rest_client.fetch_intraday_candles(sym, timeframe=60)
        bars_15m = rest_client.fetch_intraday_candles(sym, timeframe=15)
        trades = rest_client.fetch_intraday_trades(sym)
        last_price = _replay_swing_chronologically(
            engine, bars_60m, bars_15m, trades, session_date
        )

    row = SymbolScanRow(
        symbol=sym,
        name=meta.name,
        can_day_trade=meta.can_day_trade,
        prior_val=weekly_profile.val,
        prior_poc=weekly_profile.poc,
        prior_vah=weekly_profile.vah,
        last_price=last_price,
        state=engine.state.value,
        active_lvns=list(engine.active_lvns),
        cvd=engine.current_cvd,
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
    )
    return engine, meta, last_price, row


def bootstrap_watch_session(
    validated_symbols: Sequence[str],
    *,
    session_date: date,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
    open_positions: Mapping[str, OpenSwingPosition] | None = None,
) -> WatchBootstrapResult:
    """Bootstrap prior volume profiles and intraday history for live watching."""
    is_swing = settings.strategy_mode == StrategyMode.SWING
    engines: dict[str, SymbolAuctionEngine | SwingAuctionEngine] = {}
    meta_by_symbol: dict[str, TickerMeta] = {}
    last_prices: dict[str, Decimal] = {}
    rows: list[SymbolScanRow] = []

    for sym in validated_symbols:
        try:
            if is_swing:
                swing_engine, meta, last_price, row = _bootstrap_swing_symbol(
                    sym,
                    session_date=session_date,
                    settings=settings,
                    rest_client=rest_client,
                    calendar=calendar,
                    open_position=(open_positions or {}).get(sym),
                )
                rows.append(row)
                if swing_engine is not None:
                    meta_by_symbol[sym] = meta
                    engines[sym] = swing_engine
                    if last_price is not None:
                        last_prices[sym] = last_price
                continue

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

    untouched = compute_untouched_prior_pocs(by_day, prior_days)
    if prior_profile.poc not in untouched:
        untouched = sorted({*untouched, prior_profile.poc})
    return prior_profile, untouched


def _load_weekly_profile_and_pocs(
    rest_client: _RestClientProtocol,
    calendar: TWSessionCalendar,
    symbol: str,
    as_of_date: date,
    profile_days: int,
) -> tuple[VolumeProfile | None, list[Decimal]]:
    """Build strictly completed prior ``profile_days`` Rolling Weekly Volume Profile."""
    prior_days = calendar.previous_n_trading_days(as_of_date, profile_days)
    prior_day_set = set(prior_days)
    raw_bars = rest_client.fetch_historical_candles(
        symbol, prior_days[0], prior_days[-1], timeframe=15
    )
    by_day: dict[date, list[CandleBar]] = defaultdict(list)
    prior_15m_bars: list[CandleBar] = []
    for bar in raw_bars:
        bar_day = bar.timestamp.astimezone(TAIPEI_TZ).date()
        if bar_day < as_of_date and bar_day in prior_day_set:
            by_day[bar_day].append(bar)
            prior_15m_bars.append(bar)

    prior_15m_bars.sort(
        key=lambda b: (
            b.timestamp.astimezone(TAIPEI_TZ) + timedelta(minutes=b.timeframe_minutes),
            b.timeframe_minutes,
        )
    )
    weekly_profile = build_volume_profile_from_bars(prior_15m_bars)
    if weekly_profile is None:
        return None, []

    untouched = set(compute_untouched_prior_pocs(by_day, prior_days))
    untouched.add(weekly_profile.poc)
    return weekly_profile, sorted(untouched)


def _replay_swing_chronologically(
    engine: SwingAuctionEngine,
    bars_60m: list[CandleBar],
    bars_15m: list[CandleBar],
    trades: list[TradePrint],
    session_date: date,
) -> Decimal | None:
    """Replay trades and completed 15m/60m bars strictly by completion timestamp."""
    timeline: list[tuple[datetime, int, str, TradePrint | CandleBar]] = []
    for trade in trades:
        local_ts = trade.timestamp.astimezone(TAIPEI_TZ)
        if local_ts.date() == session_date:
            timeline.append((local_ts, 0, "trade", trade))
    for bar in bars_15m:
        local_ts = bar.timestamp.astimezone(TAIPEI_TZ)
        if local_ts.date() == session_date:
            timeline.append((local_ts + timedelta(minutes=15), 1, "15m", bar))
    for bar in bars_60m:
        local_ts = bar.timestamp.astimezone(TAIPEI_TZ)
        if local_ts.date() == session_date:
            timeline.append((local_ts + timedelta(minutes=60), 2, "60m", bar))

    timeline.sort(key=lambda item: (item[0], item[1]))
    last_price: Decimal | None = None
    for _, _, kind, obj in timeline:
        if kind == "trade":
            assert isinstance(obj, TradePrint)
            engine.on_trade(obj)
            last_price = obj.price
        elif kind == "15m":
            assert isinstance(obj, CandleBar)
            engine.on_15m_bar(obj)
            last_price = obj.close
        else:
            assert isinstance(obj, CandleBar)
            engine.on_60m_bar(obj)
            last_price = obj.close
    return last_price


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
    is_swing = settings.strategy_mode == StrategyMode.SWING
    rows: list[SymbolScanRow] = []

    for sym in dedupe_tw_symbols(symbols):
        try:
            meta = rest_client.fetch_ticker_meta(sym)
            if is_swing:
                weekly_profile, prior_pocs = _load_weekly_profile_and_pocs(
                    rest_client,
                    calendar,
                    sym,
                    scan_date,
                    settings.swing_profile_days,
                )
                if weekly_profile is None:
                    logger.warning(
                        "status=DEGRADED scan symbol=%s cause=missing_weekly_volume_profile",
                        sym,
                    )
                    rows.append(
                        SymbolScanRow(
                            symbol=sym,
                            name=meta.name,
                            can_day_trade=meta.can_day_trade,
                            degraded_reason="missing_weekly_volume_profile",
                        )
                    )
                    continue

                bars_60m = rest_client.fetch_intraday_candles(sym, timeframe=60)
                bars_15m = rest_client.fetch_intraday_candles(sym, timeframe=15)
                trades = rest_client.fetch_intraday_trades(sym)
                orderflow_mode = OrderflowMode.TICK_AGGRESSOR if trades else OrderflowMode.BAR_PROXY
                swing_engine = SwingAuctionEngine(
                    sym,
                    weekly_profile,
                    prior_pocs=prior_pocs,
                    orderflow_mode=orderflow_mode,
                )
                last_price = _replay_swing_chronologically(
                    swing_engine, bars_60m, bars_15m, trades, scan_date
                )
                rows.append(
                    SymbolScanRow(
                        symbol=sym,
                        name=meta.name,
                        can_day_trade=meta.can_day_trade,
                        prior_val=weekly_profile.val,
                        prior_poc=weekly_profile.poc,
                        prior_vah=weekly_profile.vah,
                        last_price=last_price,
                        state=swing_engine.state.value,
                        active_lvns=list(swing_engine.active_lvns),
                        cvd=swing_engine.current_cvd,
                        orderflow_mode=orderflow_mode,
                    )
                )
                continue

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
            notifier.format_scan_embed(rows, strategy_mode=settings.strategy_mode),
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


def _process_swing_live_events(
    events: list[SignalEvent],
    *,
    meta_by_symbol: dict[str, TickerMeta],
    engines: dict[str, SwingAuctionEngine],
    entry_times: dict[str, datetime],
    emitted_events: list[SignalEvent],
    risk_engine: SwingRiskEngine,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    settings: AppSettings,
    dry_run: bool,
    halted_notified: bool,
) -> bool:
    for event in events:
        emitted_events.append(event)
        meta = meta_by_symbol[event.symbol]
        engine = engines[event.symbol]
        sizing: SwingSizingDecision | None = None

        if event.event_type == SignalEventType.ENTRY_TRIGGER:
            entry_date = event.timestamp.astimezone(TAIPEI_TZ).date()
            pos, sizing = open_swing_position(
                event,
                entry_date=entry_date,
                engine=engine,
                risk_engine=risk_engine,
                board_lot=meta.board_lot,
                settings=settings,
            )
            if pos is not None:
                entry_times[event.symbol] = event.timestamp
                with journal.transaction():
                    journal.upsert_open_position(pos, source="SWING_LIVE")
                    journal.upsert_portfolio_state(risk_engine.state, mode="swing")

        elif event.event_type == SignalEventType.MOVE_TO_BE:
            active_pos = engine.active_position
            new_stop = (
                active_pos.stop_price if active_pos is not None else event.stop_price
            )
            if new_stop is not None:
                updated = promote_swing_stop_to_be(
                    event.symbol,
                    new_stop,
                    engine=engine,
                    risk_engine=risk_engine,
                )
                if updated is not None:
                    with journal.transaction():
                        journal.upsert_open_position(updated, source="SWING_LIVE")
                        journal.upsert_portfolio_state(risk_engine.state, mode="swing")

        elif event.event_type == SignalEventType.STOP_BREACHED_T0_LOCKED:
            pos = risk_engine.state.open_positions.get(event.symbol)
            if pos is not None:
                updated = pos.model_copy(update={"t0_stop_breached": True})
                risk_engine.state.open_positions[event.symbol] = updated
                with journal.transaction():
                    journal.upsert_open_position(updated, source="SWING_LIVE")
                    journal.upsert_portfolio_state(risk_engine.state, mode="swing")

        elif event.event_type in SWING_EXIT_EVENTS:
            pos = risk_engine.state.open_positions.get(event.symbol)
            if pos is not None:
                exit_date = event.timestamp.astimezone(TAIPEI_TZ).date()
                entry_time = entry_times.get(
                    event.symbol,
                    datetime.combine(pos.entry_date, datetime.min.time(), tzinfo=TAIPEI_TZ),
                )
                try:
                    record = close_swing_position(
                        event,
                        pos=pos,
                        entry_time=entry_time,
                        exit_date=exit_date,
                        engine=engine,
                        risk_engine=risk_engine,
                        board_lot=meta.board_lot,
                        settings=settings,
                        mode="SWING_LIVE",
                    )
                except ValueError as exc:
                    logger.warning(
                        "status=DEGRADED swing_exit symbol=%s cause=%s",
                        event.symbol,
                        exc,
                    )
                    _restore_swing_position(engine, pos, meta, settings)
                else:
                    entry_times.pop(event.symbol, None)
                    with journal.transaction():
                        journal.record_trade(record)
                        journal.delete_open_position(event.symbol)
                        journal.upsert_portfolio_state(risk_engine.state, mode="swing")
                    if risk_engine.state.halted and not halted_notified:
                        halted_notified = True
                        journal.record_signal_event(
                            timestamp=event.timestamp,
                            symbol=event.symbol,
                            event_type=SignalEventType.PORTFOLIO_DRAWDOWN_HALT.value,
                            side=None,
                            price=event.price,
                            details={
                                "equity": risk_engine.state.equity,
                                "high_water_mark": risk_engine.state.high_water_mark,
                                "halt_reason": risk_engine.state.halt_reason,
                            },
                        )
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
            notifier.format_signal_embed(
                event,
                sizing=sizing,
                risk_state=risk_engine.state,
                strategy_mode=StrategyMode.SWING,
            ),
            dry_run=dry_run,
        )
    return halted_notified


def _process_swing_live_trade_step(
    trade: TradePrint,
    *,
    aggregator: LocalBarAggregator,
    meta_by_symbol: dict[str, TickerMeta],
    engines: dict[str, SwingAuctionEngine],
    entry_times: dict[str, datetime],
    emitted_events: list[SignalEvent],
    risk_engine: SwingRiskEngine,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    settings: AppSettings,
    dry_run: bool,
    halted_notified: bool,
) -> bool:
    """Ingest one live trade print into 15m/60m aggregator + ``SwingAuctionEngine``."""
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
            engine.on_15m_bar(bar) if bar.timeframe_minutes == 15 else engine.on_60m_bar(bar)
        )
        if bar_events:
            halted_notified = _process_swing_live_events(
                bar_events,
                meta_by_symbol=meta_by_symbol,
                engines=engines,
                entry_times=entry_times,
                emitted_events=emitted_events,
                risk_engine=risk_engine,
                journal=journal,
                notifier=notifier,
                settings=settings,
                dry_run=dry_run,
                halted_notified=halted_notified,
            )
        # Persist any monotonic 60m trailing stop promotion for Trend Extension positions.
        if bar.timeframe_minutes == 60 and engine.active_position is not None:
            pos = risk_engine.state.open_positions.get(trade.symbol)
            if pos is not None and engine.active_position.stop_price > pos.stop_price:
                updated = risk_engine.update_open_stop(
                    trade.symbol,
                    engine.active_position.stop_price,
                )
                with journal.transaction():
                    journal.upsert_open_position(updated, source="SWING_LIVE")
                    journal.upsert_portfolio_state(risk_engine.state, mode="swing")

    trade_events = engine.on_trade(trade)
    if trade_events:
        halted_notified = _process_swing_live_events(
            trade_events,
            meta_by_symbol=meta_by_symbol,
            engines=engines,
            entry_times=entry_times,
            emitted_events=emitted_events,
            risk_engine=risk_engine,
            journal=journal,
            notifier=notifier,
            settings=settings,
            dry_run=dry_run,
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
    risk_engine: IntradayRiskEngine | SwingRiskEngine,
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

    is_swing = settings.strategy_mode == StrategyMode.SWING or isinstance(
        risk_engine, SwingRiskEngine
    )
    if is_swing:
        if not isinstance(risk_engine, SwingRiskEngine):
            raise TypeError("swing mode requires a SwingRiskEngine instance")
        watch_date = session_date or datetime.now(TAIPEI_TZ).date()
        swing_settings = settings.model_copy(update={"strategy_mode": StrategyMode.SWING})
        bootstrapped = bootstrap_watch_session(
            validated,
            session_date=watch_date,
            settings=swing_settings,
            rest_client=rest_client,
            calendar=calendar,
            open_positions=risk_engine.state.open_positions,
        )
        swing_engines: dict[str, SwingAuctionEngine] = {
            sym: eng
            for sym, eng in bootstrapped.engines.items()
            if isinstance(eng, SwingAuctionEngine)
        }
        if not swing_engines:
            logger.warning("status=DEGRADED watch cause=no_symbols_bootstrapped")
            return []

        aggregator = LocalBarAggregator((15, 60))
        entry_times: dict[str, datetime] = {}
        emitted_events: list[SignalEvent] = []
        halted_notified = risk_engine.state.halted

        async for trade in stream_client.stream_trades(validated):
            if trade.symbol not in swing_engines:
                continue
            # Never reset daily PnL or flatten holdings across dates in Cash Swing mode.
            halted_notified = _process_swing_live_trade_step(
                trade,
                aggregator=aggregator,
                meta_by_symbol=bootstrapped.meta_by_symbol,
                engines=swing_engines,
                entry_times=entry_times,
                emitted_events=emitted_events,
                risk_engine=risk_engine,
                journal=journal,
                notifier=notifier,
                settings=swing_settings,
                dry_run=dry_run,
                halted_notified=halted_notified,
            )
            if max_events is not None and len(emitted_events) >= max_events:
                break

        return emitted_events

    if not isinstance(risk_engine, IntradayRiskEngine):
        raise TypeError("intraday mode requires an IntradayRiskEngine instance")

    watch_date = session_date or risk_engine.state.trade_date
    bootstrapped = bootstrap_watch_session(
        validated,
        session_date=watch_date,
        settings=settings,
        rest_client=rest_client,
        calendar=calendar,
    )
    engines: dict[str, SymbolAuctionEngine] = {
        sym: eng
        for sym, eng in bootstrapped.engines.items()
        if isinstance(eng, SymbolAuctionEngine)
    }
    meta_by_symbol = bootstrapped.meta_by_symbol

    if not engines:
        logger.warning("status=DEGRADED watch cause=no_symbols_bootstrapped")
        return []

    aggregator = LocalBarAggregator((1, 5))
    open_trades: dict[str, OpenIntradayTrade] = {}
    last_prices = dict(bootstrapped.last_prices)
    emitted_events = []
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
            engines = {
                sym: eng
                for sym, eng in rolled.engines.items()
                if isinstance(eng, SymbolAuctionEngine)
            }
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

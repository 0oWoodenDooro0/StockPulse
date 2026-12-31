from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

from stockpulse.config import AppSettings, StrategyMode
from stockpulse.engine.lifecycle import OpenIntradayTrade
from stockpulse.engine.state_machine import SignalEvent, SymbolAuctionEngine
from stockpulse.engine.swing_machine import SwingAuctionEngine
from stockpulse.journal.store import IntradayJournal
from stockpulse.market.calendar import TAIPEI_TZ, SessionWindow, TWSessionCalendar
from stockpulse.market.fugle import LocalBarAggregator
from stockpulse.notify.discord import DiscordNotifier
from stockpulse.risk.engine import DailySessionRiskState, IntradayRiskEngine
from stockpulse.risk.swing import PortfolioRiskState, SwingRiskEngine
from stockpulse.runner import (
    _process_live_events,
    _process_live_trade_step,
    _process_swing_live_trade_step,
    _RestClientProtocol,
    _StreamClientProtocol,
    bootstrap_watch_session,
    load_swing_risk_engine,
)
from stockpulse.screener import select_daily_symbols

logger = logging.getLogger(__name__)

_DEFAULT_WAIT_CHUNK_SECONDS = 300.0
_INITIAL_BACKOFF_SECONDS = 15.0
_MAX_BACKOFF_SECONDS = 120.0

ClockFn = Callable[[], datetime]
SleepFn = Callable[[float], Awaitable[None]]


def _default_clock() -> datetime:
    return datetime.now(TAIPEI_TZ)


def _now_taipei(clock: ClockFn) -> datetime:
    ts = clock()
    return ts.replace(tzinfo=TAIPEI_TZ) if ts.tzinfo is None else ts.astimezone(TAIPEI_TZ)


@dataclass(frozen=True)
class SessionSummary:
    """Outcome summary produced by one supervised XTAI trading session."""

    trade_date: date
    bootstrapped_symbols: list[str]
    degraded_symbols: list[str]
    events: list[SignalEvent] = field(default_factory=list)
    trades_closed: int = 0
    net_pnl: Decimal = Decimal("0")
    halted: bool = False
    completed_session: bool = False


async def _as_coroutine[T](awaitable: Awaitable[T]) -> T:
    """Wrap an arbitrary ``Awaitable`` into a coroutine for ``asyncio.create_task``."""
    return await awaitable


async def _cancel_task(task: asyncio.Task[object] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


async def _sleep_interruptible(
    seconds: float,
    *,
    sleep: SleepFn,
    stop_event: asyncio.Event | None,
) -> bool:
    """Sleep up to ``seconds``, waking early if ``stop_event`` is set.

    Returns ``True`` if interrupted by ``stop_event``, ``False`` otherwise.
    """
    if stop_event is not None and stop_event.is_set():
        return True
    if seconds <= 0:
        return False
    if stop_event is None:
        await sleep(seconds)
        return False

    sleep_task = asyncio.create_task(_as_coroutine(sleep(seconds)))
    stop_task = asyncio.create_task(stop_event.wait())
    try:
        done, _ = await asyncio.wait(
            {sleep_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if stop_task in done:
            await _cancel_task(sleep_task)
            return True
        await _cancel_task(stop_task)
        return stop_event.is_set()
    finally:
        await _cancel_task(sleep_task)
        await _cancel_task(stop_task)


async def _wait_until(
    target: datetime,
    *,
    clock: ClockFn,
    sleep: SleepFn,
    stop_event: asyncio.Event | None,
    chunk_seconds: float = _DEFAULT_WAIT_CHUNK_SECONDS,
) -> bool:
    """Sleep in interruptible chunks until ``clock() >= target`` or stopped."""
    while True:
        if stop_event is not None and stop_event.is_set():
            return True
        remaining = (target - _now_taipei(clock)).total_seconds()
        if remaining <= 0:
            return False
        step = min(remaining, chunk_seconds) if chunk_seconds > 0 else remaining
        interrupted = await _sleep_interruptible(step, sleep=sleep, stop_event=stop_event)
        if interrupted:
            return True


def _init_session_risk_engine(
    trade_date: date,
    *,
    settings: AppSettings,
    journal: IntradayJournal,
    previous_risk_state: DailySessionRiskState | None,
) -> IntradayRiskEngine:
    existing = journal.get_daily_session(trade_date)
    if existing is not None:
        risk_engine = IntradayRiskEngine(
            existing.starting_equity,
            trade_date,
            base_risk_pct=existing.base_risk_pct,
            daily_max_loss_pct=existing.daily_max_loss_pct,
            enforce_cash_cap=settings.enforce_cash_cap,
        )
        risk_engine.state = existing
        return risk_engine

    starting_equity = settings.account_equity
    if previous_risk_state is not None and previous_risk_state.trade_date != trade_date:
        carried = previous_risk_state.starting_equity + previous_risk_state.realized_pnl
        if carried > Decimal("0"):
            starting_equity = carried

    risk_engine = IntradayRiskEngine(
        starting_equity,
        trade_date,
        base_risk_pct=settings.intraday_risk_pct,
        daily_max_loss_pct=settings.intraday_daily_max_loss_pct,
        enforce_cash_cap=settings.enforce_cash_cap,
    )
    journal.upsert_daily_session(risk_engine.state)
    return risk_engine


async def run_trading_session(
    validated_symbols: Sequence[str],
    *,
    window: SessionWindow,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    stream_client: _StreamClientProtocol,
    calendar: TWSessionCalendar,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    previous_risk_state: DailySessionRiskState | PortfolioRiskState | None = None,
    dry_run: bool = False,
    aggressive_profit_roll: bool = False,
    stop_event: asyncio.Event | None = None,
    clock: ClockFn = _default_clock,
    sleep: SleepFn = asyncio.sleep,
) -> tuple[SessionSummary, DailySessionRiskState | PortfolioRiskState]:
    """Supervise one XTAI trading session from pre-market bootstrap through EOD summary."""
    is_swing = settings.strategy_mode == StrategyMode.SWING
    intraday_risk_engine: IntradayRiskEngine | None = None
    swing_risk_engine: SwingRiskEngine | None = None
    if is_swing:
        swing_risk_engine = load_swing_risk_engine(journal, settings)
        journal.upsert_portfolio_state(swing_risk_engine.state, mode="swing")
        current_state: DailySessionRiskState | PortfolioRiskState = swing_risk_engine.state
        open_positions = swing_risk_engine.state.open_positions
    else:
        prev_daily = (
            previous_risk_state
            if isinstance(previous_risk_state, DailySessionRiskState)
            else None
        )
        intraday_risk_engine = _init_session_risk_engine(
            window.trade_date,
            settings=settings,
            journal=journal,
            previous_risk_state=prev_daily,
        )
        current_state = intraday_risk_engine.state
        open_positions = None

    bootstrapped = None
    bootstrap_backoff = _INITIAL_BACKOFF_SECONDS
    while _now_taipei(clock) < window.session_end:
        if stop_event is not None and stop_event.is_set():
            return (
                SessionSummary(
                    trade_date=window.trade_date,
                    bootstrapped_symbols=[],
                    degraded_symbols=list(validated_symbols),
                    trades_closed=current_state.trades_closed,
                    net_pnl=current_state.realized_pnl,
                    halted=current_state.halted,
                    completed_session=False,
                ),
                current_state,
            )

        candidate = bootstrap_watch_session(
            validated_symbols,
            session_date=window.trade_date,
            settings=settings,
            rest_client=rest_client,
            calendar=calendar,
            open_positions=open_positions,
        )
        if candidate.engines:
            bootstrapped = candidate
            break

        logger.warning(
            "status=DEGRADED supervisor_bootstrap trade_date=%s cause=no_symbols_bootstrapped",
            window.trade_date.isoformat(),
        )
        profile_label = "前週滾動價值區" if is_swing else "前日價值區"
        notifier.send_payload(
            notifier.format_system_alert_embed(
                "盤前初始化失敗",
                f"所有監控標的均無法完成{profile_label}初始化，將於退避後自動重試。",
                level="ERROR",
                fields=[
                    ("交易日期", window.trade_date.isoformat()),
                    ("標的清單", ", ".join(validated_symbols)),
                ],
            ),
            dry_run=dry_run,
        )
        remaining = (window.session_end - _now_taipei(clock)).total_seconds()
        if remaining <= 0:
            break
        interrupted = await _sleep_interruptible(
            min(bootstrap_backoff, remaining),
            sleep=sleep,
            stop_event=stop_event,
        )
        if interrupted:
            return (
                SessionSummary(
                    trade_date=window.trade_date,
                    bootstrapped_symbols=[],
                    degraded_symbols=list(validated_symbols),
                    trades_closed=current_state.trades_closed,
                    net_pnl=current_state.realized_pnl,
                    halted=current_state.halted,
                    completed_session=False,
                ),
                current_state,
            )
        bootstrap_backoff = min(bootstrap_backoff * 2, _MAX_BACKOFF_SECONDS)

    if bootstrapped is None:
        return (
            SessionSummary(
                trade_date=window.trade_date,
                bootstrapped_symbols=[],
                degraded_symbols=list(validated_symbols),
                trades_closed=current_state.trades_closed,
                net_pnl=current_state.realized_pnl,
                halted=current_state.halted,
                completed_session=_now_taipei(clock) >= window.market_close,
            ),
            current_state,
        )

    engines = bootstrapped.engines
    intraday_engines: dict[str, SymbolAuctionEngine] = {
        sym: eng for sym, eng in engines.items() if isinstance(eng, SymbolAuctionEngine)
    }
    swing_engines: dict[str, SwingAuctionEngine] = {
        sym: eng for sym, eng in engines.items() if isinstance(eng, SwingAuctionEngine)
    }
    meta_by_symbol = bootstrapped.meta_by_symbol
    last_prices = dict(bootstrapped.last_prices)
    degraded_symbols = [r.symbol for r in bootstrapped.rows if r.degraded_reason]
    resumed = _now_taipei(clock) >= window.market_open

    notifier.send_payload(
        notifier.format_session_start_embed(
            window.trade_date,
            bootstrapped.rows,
            risk_state=current_state,
            resumed=resumed,
        ),
        dry_run=dry_run,
    )

    aggregator = LocalBarAggregator((15, 60) if is_swing else (1, 5))
    open_trades: dict[str, OpenIntradayTrade] = {}
    swing_entry_times: dict[str, datetime] = {}
    emitted_events: list[SignalEvent] = []
    halted_notified = current_state.halted
    # In Cash Swing mode the 13:15 wall-clock flatten guard is permanently disabled.
    eod_flattened = is_swing

    def enforce_eod_flatten(ts: datetime) -> None:
        nonlocal halted_notified, eod_flattened
        if is_swing or eod_flattened or intraday_risk_engine is None:
            return
        flatten_events: list[SignalEvent] = []
        for sym, engine in intraday_engines.items():
            fallback_price = (
                open_trades[sym].entry_price
                if sym in open_trades
                else meta_by_symbol[sym].reference_price
            )
            price = last_prices.get(sym, fallback_price)
            ev = engine.check_eod_flatten(ts, price)
            if ev is not None:
                flatten_events.append(ev)
        if flatten_events:
            halted_notified = _process_live_events(
                flatten_events,
                meta_by_symbol=meta_by_symbol,
                engines=intraday_engines,
                open_trades=open_trades,
                emitted_events=emitted_events,
                risk_engine=intraday_risk_engine,
                journal=journal,
                notifier=notifier,
                settings=settings,
                dry_run=dry_run,
                aggressive_profit_roll=aggressive_profit_roll,
                halted_notified=halted_notified,
            )
        eod_flattened = True

    active_symbols = list(engines)
    stream_backoff = _INITIAL_BACKOFF_SECONDS
    stopped_early = False

    while _now_taipei(clock) < window.session_end:
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            break

        now = _now_taipei(clock)
        if not eod_flattened and now >= window.eod_flatten_at:
            enforce_eod_flatten(now)

        aiter = stream_client.stream_trades(active_symbols).__aiter__()
        next_trade_task: asyncio.Task[object] | None = None
        stream_error: Exception | None = None
        stream_ended_cleanly = False

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    stopped_early = True
                    break

                now = _now_taipei(clock)
                if not eod_flattened and now >= window.eod_flatten_at:
                    enforce_eod_flatten(now)
                if now >= window.session_end:
                    break

                next_deadline = (
                    window.eod_flatten_at
                    if (not eod_flattened and now < window.eod_flatten_at)
                    else window.session_end
                )
                wait_seconds = max(0.0, (next_deadline - now).total_seconds())

                if next_trade_task is None:
                    next_trade_task = asyncio.create_task(_as_coroutine(aiter.__anext__()))
                deadline_task = asyncio.create_task(_as_coroutine(sleep(wait_seconds)))
                stop_task = (
                    asyncio.create_task(stop_event.wait()) if stop_event is not None else None
                )
                wait_set: set[asyncio.Task[object]] = {next_trade_task, deadline_task}
                if stop_task is not None:
                    wait_set.add(stop_task)

                try:
                    done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    await _cancel_task(deadline_task)
                    await _cancel_task(stop_task)

                if stop_task is not None and stop_task in done:
                    stopped_early = True
                    break

                if next_trade_task in done:
                    completed_task = next_trade_task
                    next_trade_task = None
                    try:
                        trade = completed_task.result()
                    except StopAsyncIteration:
                        stream_ended_cleanly = True
                        break
                    except Exception as exc:
                        stream_error = exc
                        break

                    stream_backoff = _INITIAL_BACKOFF_SECONDS
                    if trade.symbol not in engines:
                        continue
                    last_prices[trade.symbol] = trade.price
                    if is_swing and swing_risk_engine is not None:
                        halted_notified = _process_swing_live_trade_step(
                            trade,
                            aggregator=aggregator,
                            meta_by_symbol=meta_by_symbol,
                            engines=swing_engines,
                            entry_times=swing_entry_times,
                            emitted_events=emitted_events,
                            risk_engine=swing_risk_engine,
                            journal=journal,
                            notifier=notifier,
                            settings=settings,
                            dry_run=dry_run,
                            halted_notified=halted_notified,
                        )
                    elif intraday_risk_engine is not None:
                        halted_notified = _process_live_trade_step(
                            trade,
                            aggregator=aggregator,
                            meta_by_symbol=meta_by_symbol,
                            engines=intraday_engines,
                            open_trades=open_trades,
                            emitted_events=emitted_events,
                            risk_engine=intraday_risk_engine,
                            journal=journal,
                            notifier=notifier,
                            settings=settings,
                            dry_run=dry_run,
                            aggressive_profit_roll=aggressive_profit_roll,
                            halted_notified=halted_notified,
                        )
                    continue

                # Deadline fired while waiting for next trade; enforce EOD flatten or close.
                now = _now_taipei(clock)
                if not eod_flattened and now >= window.eod_flatten_at:
                    enforce_eod_flatten(now)
                if now >= window.session_end:
                    break
        finally:
            await _cancel_task(next_trade_task)
            aclose = getattr(aiter, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()

        if stopped_early:
            break

        now = _now_taipei(clock)
        if now >= window.session_end or (stream_ended_cleanly and now >= window.market_close):
            break

        if stream_error is not None:
            logger.warning(
                "status=DEGRADED supervisor_stream trade_date=%s cause=%s",
                window.trade_date.isoformat(),
                type(stream_error).__name__,
            )
            notifier.send_payload(
                notifier.format_system_alert_embed(
                    "WebSocket 串流中斷",
                    "盤中即時成交串流連線中斷，將於退避後自動重新連線。",
                    level="ERROR",
                    fields=[
                        ("交易日期", window.trade_date.isoformat()),
                        ("原因", type(stream_error).__name__),
                        ("下次重試", f"{int(stream_backoff)} 秒後"),
                    ],
                ),
                dry_run=dry_run,
            )
        elif stream_ended_cleanly:
            logger.warning(
                "status=DEGRADED supervisor_stream trade_date=%s cause=premature_stream_eof",
                window.trade_date.isoformat(),
            )
            notifier.send_payload(
                notifier.format_system_alert_embed(
                    "WebSocket 串流提前結束",
                    "盤中即時成交串流於收盤前關閉，將於退避後自動重新連線。",
                    level="WARNING",
                    fields=[
                        ("交易日期", window.trade_date.isoformat()),
                        ("原因", "premature_stream_eof"),
                        ("下次重試", f"{int(stream_backoff)} 秒後"),
                    ],
                ),
                dry_run=dry_run,
            )

        next_deadline = (
            window.eod_flatten_at
            if (not eod_flattened and now < window.eod_flatten_at)
            else window.session_end
        )
        wait_cap = max(0.0, (next_deadline - now).total_seconds())
        interrupted = await _sleep_interruptible(
            min(stream_backoff, wait_cap),
            sleep=sleep,
            stop_event=stop_event,
        )
        if interrupted:
            stopped_early = True
            break
        stream_backoff = min(stream_backoff * 2, _MAX_BACKOFF_SECONDS)

    completed_session = not stopped_early and _now_taipei(clock) >= window.market_close
    if completed_session:
        if is_swing and swing_risk_engine is not None:
            journal.upsert_portfolio_state(swing_risk_engine.state, mode="swing")
            day_trades = [
                t
                for t in journal.list_trades(mode="SWING_LIVE")
                if t.trade_date == window.trade_date
            ]
        else:
            enforce_eod_flatten(_now_taipei(clock))
            day_trades = [
                t for t in journal.list_trades(mode="LIVE") if t.trade_date == window.trade_date
            ]
        day_events = [
            ev
            for ev in journal.list_signal_events()
            if ev["timestamp"].astimezone(TAIPEI_TZ).date() == window.trade_date
        ]
        signal_counts = Counter(str(ev["event_type"]) for ev in day_events)
        notifier.send_payload(
            notifier.format_eod_summary_embed(
                window.trade_date,
                risk_state=current_state,
                signal_counts=signal_counts,
                trades=day_trades,
            ),
            dry_run=dry_run,
        )

    return (
        SessionSummary(
            trade_date=window.trade_date,
            bootstrapped_symbols=list(engines),
            degraded_symbols=degraded_symbols,
            events=emitted_events,
            trades_closed=current_state.trades_closed,
            net_pnl=current_state.realized_pnl,
            halted=current_state.halted,
            completed_session=completed_session,
        ),
        current_state,
    )


async def run_serve(
    symbols: Sequence[str],
    *,
    settings: AppSettings,
    rest_client: _RestClientProtocol,
    stream_client: _StreamClientProtocol,
    calendar: TWSessionCalendar,
    journal: IntradayJournal,
    notifier: DiscordNotifier,
    once: bool = False,
    dry_run: bool = False,
    aggressive_profit_roll: bool = False,
    auto_select_symbols: bool = False,
    candidate_symbols: Sequence[str] | None = None,
    max_sessions: int | None = None,
    stop_event: asyncio.Event | None = None,
    clock: ClockFn = _default_clock,
    sleep: SleepFn = asyncio.sleep,
) -> list[SessionSummary]:
    """Run the XTAI trading-day supervisor continuously or for a single session (``once=True``)."""
    validated = stream_client.validate_symbols(symbols)
    if len(validated) > settings.fugle_ws_max_symbols:
        raise ValueError(
            f"Fugle Free Tier allows at most {settings.fugle_ws_max_symbols} streamed symbols, "
            f"got {len(validated)}"
        )
    screener_pool = (
        list(candidate_symbols)
        if candidate_symbols is not None
        else settings.candidate_symbol_list
    )

    summaries: list[SessionSummary] = []
    last_completed_date: date | None = None
    last_risk_state: DailySessionRiskState | PortfolioRiskState | None = None

    while True:
        if stop_event is not None and stop_event.is_set():
            break
        if max_sessions is not None and len(summaries) >= max_sessions:
            break

        now = _now_taipei(clock)
        if once:
            today = now.date()
            if not calendar.is_trading_day(today):
                logger.info(
                    "supervisor_skip reason=non_trading_day date=%s next_trading_day=%s",
                    today.isoformat(),
                    calendar.next_trading_day(today).isoformat(),
                )
                break
            window = calendar.session_window(
                today,
                pre_market_lead_minutes=settings.pre_market_lead_minutes,
                post_close_grace_minutes=settings.post_close_grace_minutes,
            )
            if now >= window.session_end:
                logger.info(
                    "supervisor_skip reason=session_already_closed date=%s session_end=%s",
                    today.isoformat(),
                    window.session_end.isoformat(),
                )
                break
        else:
            window = calendar.next_session_window(
                now,
                pre_market_lead_minutes=settings.pre_market_lead_minutes,
                post_close_grace_minutes=settings.post_close_grace_minutes,
            )
            if last_completed_date is not None and window.trade_date == last_completed_date:
                next_day = calendar.next_trading_day(last_completed_date)
                window = calendar.session_window(
                    next_day,
                    pre_market_lead_minutes=settings.pre_market_lead_minutes,
                    post_close_grace_minutes=settings.post_close_grace_minutes,
                )

        if now < window.pre_market_start:
            logger.info(
                "supervisor_idle next_trade_date=%s wake_at=%s",
                window.trade_date.isoformat(),
                window.pre_market_start.isoformat(),
            )
            interrupted = await _wait_until(
                window.pre_market_start,
                clock=clock,
                sleep=sleep,
                stop_event=stop_event,
            )
            if interrupted:
                break

        session_symbols: Sequence[str] = validated
        if (
            auto_select_symbols
            and settings.strategy_mode == StrategyMode.INTRADAY
            and screener_pool
        ):
            today_equity = settings.account_equity
            existing_day = journal.get_daily_session(window.trade_date)
            if existing_day is not None:
                persisted_eq = existing_day.starting_equity + existing_day.realized_pnl
                if persisted_eq > Decimal("0"):
                    today_equity = persisted_eq
            elif (
                isinstance(last_risk_state, DailySessionRiskState)
                and last_risk_state.trade_date != window.trade_date
            ):
                carried = last_risk_state.starting_equity + last_risk_state.realized_pnl
                if carried > Decimal("0"):
                    today_equity = carried
            selection = select_daily_symbols(
                screener_pool,
                trade_date=window.trade_date,
                settings=settings,
                rest_client=rest_client,
                calendar=calendar,
                equity_override=today_equity,
            )
            if selection.selected_symbols:
                session_symbols = selection.selected_symbols
                logger.info(
                    "supervisor_daily_selection trade_date=%s equity=%s selected=%s",
                    window.trade_date.isoformat(),
                    today_equity,
                    ",".join(session_symbols),
                )
            else:
                logger.warning(
                    "status=DEGRADED supervisor_screener trade_date=%s "
                    "cause=no_eligible_candidates fallback=%s",
                    window.trade_date.isoformat(),
                    ",".join(validated),
                )

        summary, last_risk_state = await run_trading_session(
            session_symbols,
            window=window,
            settings=settings,
            rest_client=rest_client,
            stream_client=stream_client,
            calendar=calendar,
            journal=journal,
            notifier=notifier,
            previous_risk_state=last_risk_state,
            dry_run=dry_run,
            aggressive_profit_roll=aggressive_profit_roll,
            stop_event=stop_event,
            clock=clock,
            sleep=sleep,
        )
        summaries.append(summary)
        if summary.completed_session:
            last_completed_date = window.trade_date

        if once:
            break

    return summaries

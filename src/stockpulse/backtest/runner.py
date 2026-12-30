from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from stockpulse.config import AppSettings, StrategyMode, dedupe_tw_symbols, normalize_tw_symbol
from stockpulse.engine.state_machine import (
    ActivePositionPlan,
    SignalEvent,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.engine.swing_machine import SwingAuctionEngine
from stockpulse.engine.volume_profile import VolumeProfile, build_volume_profile_from_bars
from stockpulse.journal.store import IntradayJournal, JournalSummary, JournalTradeRecord
from stockpulse.market.calendar import EOD_FLATTEN_TIME, TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradeSide
from stockpulse.risk.engine import IntradayRiskEngine, calculate_trade_pnl
from stockpulse.risk.swing import OpenSwingPosition, SwingRiskEngine
from stockpulse.screener import evaluate_candidate, rank_daily_candidates

logger = logging.getLogger(__name__)

_EXIT_EVENTS = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.EOD_FLATTEN,
    }
)

_SWING_EXIT_EVENTS = frozenset(
    {
        SignalEventType.STOP_LOSS,
        SignalEventType.TAKE_PROFIT_POC,
        SignalEventType.TRAILING_STOP,
        SignalEventType.BALANCE_RETURN_EXIT,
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
    strategy_mode: StrategyMode = StrategyMode.INTRADAY
    open_positions_at_end: int = 0
    ending_unrealized_pnl: Decimal = Decimal("0")


class DynamicBacktestReport(BaseModel):
    """Summary report for a zero-lookahead daily dynamic-selection intraday replay."""

    model_config = ConfigDict(frozen=True)

    candidate_symbols: list[str]
    start_date: date
    end_date: date
    orderflow_mode: OrderflowMode
    trading_days_evaluated: int
    starting_equity: Decimal
    ending_equity: Decimal
    summary: JournalSummary
    trades: list[JournalTradeRecord]
    daily_halts: int
    daily_selections: dict[date, list[str]] = Field(default_factory=dict)
    per_symbol_net_pnl: dict[str, Decimal] = Field(default_factory=dict)
    per_symbol_trades: dict[str, int] = Field(default_factory=dict)


@dataclass
class _OpenBacktestTrade:
    side: TradeSide
    entry_time: datetime
    entry_price: Decimal
    initial_stop: Decimal
    shares: int
    max_loss: Decimal
    cost_adjusted_be: Decimal | None


@dataclass
class _OpenSwingBacktestTrade:
    entry_time: datetime
    entry_price: Decimal
    initial_stop: Decimal
    current_stop: Decimal
    shares: int
    max_loss: Decimal
    cost_adjusted_be: Decimal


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


def _update_untouched_pocs(
    untouched_pocs: set[Decimal],
    day_15m: list[CandleBar],
    day_60m: list[CandleBar],
) -> set[Decimal]:
    """Drop POCs touched during a completed session and add that session's 15m POC."""
    all_bars = day_15m + day_60m
    if all_bars:
        low = min(b.low for b in all_bars)
        high = max(b.high for b in all_bars)
        untouched_pocs = {poc for poc in untouched_pocs if not (low <= poc <= high)}
    day_profile = build_volume_profile_from_bars(sorted(day_15m, key=_bar_completion_key))
    if day_profile is not None:
        untouched_pocs.add(day_profile.poc)
    return untouched_pocs


def _summarize_records(
    trades: list[JournalTradeRecord],
    mode: str = "BACKTEST",
) -> JournalSummary:
    with IntradayJournal(Path(":memory:")) as temp_journal:
        for record in trades:
            temp_journal.record_trade(record)
        return temp_journal.summarize(mode=mode)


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
        """Replay historical bars with zero look-ahead according to ``settings.strategy_mode``."""
        norm_symbol = normalize_tw_symbol(symbol)
        if start_date > end_date:
            raise ValueError(f"start_date {start_date} must not follow end_date {end_date}")

        if self._settings.strategy_mode == StrategyMode.SWING:
            return self._run_swing(
                norm_symbol,
                start_date,
                end_date,
                record_to_journal=record_to_journal,
            )
        return self._run_intraday(
            norm_symbol,
            start_date,
            end_date,
            record_to_journal=record_to_journal,
            aggressive_profit_roll=aggressive_profit_roll,
        )

    def _run_swing(
        self,
        norm_symbol: str,
        start_date: date,
        end_date: date,
        *,
        record_to_journal: bool = False,
    ) -> BacktestReport:
        """Replay historical 15m/60m bars across days with zero-lookahead Cash Swing rules."""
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
                summary=_summarize_records([], mode="SWING_BACKTEST"),
                trades=[],
                daily_halts=0,
                strategy_mode=StrategyMode.SWING,
                open_positions_at_end=0,
                ending_unrealized_pnl=Decimal("0"),
            )

        ticker_meta = self._rest_client.fetch_ticker_meta(norm_symbol)
        warmup_days = self._calendar.previous_n_trading_days(
            trading_days[0], self._settings.swing_profile_days
        )
        fetch_start = warmup_days[0]
        bars_60m = self._rest_client.fetch_historical_candles(
            norm_symbol, fetch_start, end_date, timeframe=60
        )
        bars_15m = self._rest_client.fetch_historical_candles(
            norm_symbol, fetch_start, end_date, timeframe=15
        )
        bars_60m_by_day = _group_bars_by_day(bars_60m)
        bars_15m_by_day = _group_bars_by_day(bars_15m)

        risk_engine = SwingRiskEngine(
            starting_equity,
            risk_pct=self._settings.swing_risk_pct,
            max_positions=self._settings.swing_max_positions,
            max_drawdown_pct=self._settings.swing_max_drawdown_pct,
        )
        engine: SwingAuctionEngine | None = None
        open_trade: _OpenSwingBacktestTrade | None = None
        trades: list[JournalTradeRecord] = []
        trading_days_evaluated = 0
        daily_halts = 0
        last_close: Decimal | None = None
        untouched_prior_pocs: set[Decimal] = set()

        for wd in warmup_days:
            untouched_prior_pocs = _update_untouched_pocs(
                untouched_prior_pocs,
                bars_15m_by_day.get(wd, []),
                bars_60m_by_day.get(wd, []),
            )

        for day in trading_days:
            prior_window_days = self._calendar.previous_n_trading_days(
                day, self._settings.swing_profile_days
            )
            prior_15m_bars: list[CandleBar] = []
            for prior_day in prior_window_days:
                prior_15m_bars.extend(bars_15m_by_day.get(prior_day, []))
            prior_15m_bars.sort(key=_bar_completion_key)
            weekly_profile = build_volume_profile_from_bars(prior_15m_bars)
            if weekly_profile is None:
                logger.warning(
                    "status=DEGRADED swing_backtest symbol=%s day=%s "
                    "cause=missing_weekly_volume_profile",
                    norm_symbol,
                    day.isoformat(),
                )
                if engine is None or open_trade is None:
                    continue
            else:
                untouched_prior_pocs.add(weekly_profile.poc)
                prior_pocs = sorted(untouched_prior_pocs)
                if engine is None:
                    engine = SwingAuctionEngine(
                        norm_symbol,
                        weekly_profile,
                        prior_pocs=prior_pocs,
                        orderflow_mode=OrderflowMode.BAR_PROXY,
                    )
                else:
                    engine.update_weekly_profile(weekly_profile, prior_pocs)
                trading_days_evaluated += 1

            day_15m = bars_15m_by_day.get(day, [])
            day_bars = sorted(day_15m + bars_60m_by_day.get(day, []), key=_bar_completion_key)
            for bar in day_bars:
                last_close = bar.close
                events = (
                    engine.on_15m_bar(bar)
                    if bar.timeframe_minutes == 15
                    else engine.on_60m_bar(bar)
                )
                open_trade, halt_triggered = self._process_swing_events(
                    events=events,
                    day=day,
                    symbol=norm_symbol,
                    board_lot=ticker_meta.board_lot,
                    engine=engine,
                    risk_engine=risk_engine,
                    open_trade=open_trade,
                    trades=trades,
                    record_to_journal=record_to_journal,
                )
                if halt_triggered:
                    daily_halts += 1

            untouched_prior_pocs = _update_untouched_pocs(
                untouched_prior_pocs,
                day_15m,
                bars_60m_by_day.get(day, []),
            )

        open_positions_at_end = 1 if open_trade is not None else 0
        ending_unrealized_pnl = Decimal("0")
        if open_trade is not None and last_close is not None:
            _, _, ending_unrealized_pnl = calculate_trade_pnl(
                TradeSide.LONG,
                open_trade.entry_price,
                last_close,
                open_trade.shares,
                self._settings.broker_fee_discount,
                day_trade=False,
                symbol=norm_symbol,
                board_lot=ticker_meta.board_lot,
                odd_lot_min_commission=self._settings.odd_lot_min_commission,
            )

        summary = _summarize_records(trades, mode="SWING_BACKTEST")
        ending_equity = starting_equity + summary.net_pnl + ending_unrealized_pnl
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
            strategy_mode=StrategyMode.SWING,
            open_positions_at_end=open_positions_at_end,
            ending_unrealized_pnl=ending_unrealized_pnl,
        )

    def _process_swing_events(
        self,
        *,
        events: list[SignalEvent],
        day: date,
        symbol: str,
        board_lot: int,
        engine: SwingAuctionEngine,
        risk_engine: SwingRiskEngine,
        open_trade: _OpenSwingBacktestTrade | None,
        trades: list[JournalTradeRecord],
        record_to_journal: bool,
    ) -> tuple[_OpenSwingBacktestTrade | None, bool]:
        halt_triggered = False
        for event in events:
            if event.event_type == SignalEventType.ENTRY_TRIGGER:
                if open_trade is not None or event.stop_price is None:
                    continue
                sizing = risk_engine.evaluate_entry(
                    symbol,
                    TradeSide.LONG,
                    event.price,
                    event.stop_price,
                    allow_odd_lot=self._settings.allow_odd_lot,
                    board_lot=board_lot,
                    fee_discount=self._settings.broker_fee_discount,
                    odd_lot_min_commission=self._settings.odd_lot_min_commission,
                )
                if not sizing.approved or sizing.cost_adjusted_be is None:
                    continue
                risk_engine.register_open_position(
                    OpenSwingPosition(
                        symbol=symbol,
                        entry_date=day,
                        entry_price=event.price,
                        stop_price=event.stop_price,
                        shares=sizing.shares,
                        cost_basis=sizing.cost_basis,
                        risk_amount=sizing.estimated_max_loss,
                        target_price=event.target_poc,
                    )
                )
                engine.confirm_position_opened(
                    entry_price=event.price,
                    stop_price=event.stop_price,
                    entry_date=day,
                    cost_adjusted_be=sizing.cost_adjusted_be,
                    target_price=event.target_poc,
                    is_trend_extension=event.is_trend_extension,
                    retest_swing_high=event.retest_extreme,
                )
                open_trade = _OpenSwingBacktestTrade(
                    entry_time=event.timestamp,
                    entry_price=event.price,
                    initial_stop=event.stop_price,
                    current_stop=event.stop_price,
                    shares=sizing.shares,
                    max_loss=sizing.estimated_max_loss,
                    cost_adjusted_be=sizing.cost_adjusted_be,
                )
            elif event.event_type == SignalEventType.MOVE_TO_BE:
                if open_trade is not None and open_trade.cost_adjusted_be > open_trade.current_stop:
                    open_trade.current_stop = open_trade.cost_adjusted_be
                    risk_engine.update_open_stop(
                        symbol,
                        open_trade.cost_adjusted_be,
                        new_risk_amount=Decimal("0"),
                    )
                    engine.update_stop_price(open_trade.cost_adjusted_be, moved_to_be=True)
            elif event.event_type in _SWING_EXIT_EVENTS and open_trade is not None:
                gross, fees, net = calculate_trade_pnl(
                    TradeSide.LONG,
                    open_trade.entry_price,
                    event.price,
                    open_trade.shares,
                    self._settings.broker_fee_discount,
                    day_trade=False,
                    symbol=symbol,
                    board_lot=board_lot,
                    odd_lot_min_commission=self._settings.odd_lot_min_commission,
                )
                r_mult = net / open_trade.max_loss if open_trade.max_loss > Decimal("0") else None
                was_halted = risk_engine.state.halted
                risk_engine.record_closed_trade(symbol, day, net)
                if not was_halted and risk_engine.state.halted:
                    halt_triggered = True
                engine.mark_position_closed()
                notes = f"orderflow_mode={OrderflowMode.BAR_PROXY.value}"
                if event.reason:
                    notes = f"{notes};reason={event.reason}"
                record = JournalTradeRecord(
                    trade_date=day,
                    symbol=symbol,
                    side=TradeSide.LONG,
                    mode="SWING_BACKTEST",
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
                    notes=notes,
                )
                trades.append(record)
                if record_to_journal and self._journal is not None:
                    self._journal.record_trade(record)
                open_trade = None
        return open_trade, halt_triggered

    def _run_intraday(
        self,
        norm_symbol: str,
        start_date: date,
        end_date: date,
        *,
        record_to_journal: bool = False,
        aggressive_profit_roll: bool = False,
    ) -> BacktestReport:
        """Replay historical 1m/5m bars strictly day-by-day with zero look-ahead."""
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

        risk_engine = IntradayRiskEngine(
            starting_equity,
            trading_days[0],
            base_risk_pct=self._settings.intraday_risk_pct,
            daily_max_loss_pct=self._settings.intraday_daily_max_loss_pct,
            enforce_cash_cap=self._settings.enforce_cash_cap,
        )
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

    def run_dynamic(
        self,
        candidate_symbols: Sequence[str],
        start_date: date,
        end_date: date,
        *,
        max_symbols: int | None = None,
        record_to_journal: bool = False,
        aggressive_profit_roll: bool = False,
    ) -> DynamicBacktestReport:
        """Replay intraday bars with daily zero-lookahead symbol selection and shared risk."""
        candidates = dedupe_tw_symbols(candidate_symbols)
        if not candidates:
            raise ValueError("candidate_symbols must contain at least one Taiwan symbol")
        if start_date > end_date:
            raise ValueError(f"start_date {start_date} must not follow end_date {end_date}")

        cap = self._settings.fugle_ws_max_symbols if max_symbols is None else max_symbols
        if cap < 1 or cap > self._settings.fugle_ws_max_symbols:
            raise ValueError(
                f"max_symbols must be within 1..{self._settings.fugle_ws_max_symbols}, got {cap}"
            )

        starting_equity = self._settings.account_equity
        trading_days = self._calendar.trading_days_between(start_date, end_date)
        if not trading_days:
            return DynamicBacktestReport(
                candidate_symbols=candidates,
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

        first_prior_day = self._calendar.previous_trading_day(trading_days[0])
        meta_by_sym: dict[str, TickerMeta] = {}
        bars_5m_by_sym: dict[str, dict[date, list[CandleBar]]] = {}
        bars_1m_by_sym: dict[str, dict[date, list[CandleBar]]] = {}
        for sym in candidates:
            try:
                meta_by_sym[sym] = self._rest_client.fetch_ticker_meta(sym)
                bars_5m_by_sym[sym] = _group_bars_by_day(
                    self._rest_client.fetch_historical_candles(
                        sym, first_prior_day, end_date, timeframe=5
                    )
                )
                bars_1m_by_sym[sym] = _group_bars_by_day(
                    self._rest_client.fetch_historical_candles(
                        sym, trading_days[0], end_date, timeframe=1
                    )
                )
            except Exception as exc:
                logger.warning(
                    "status=DEGRADED dynamic_backtest symbol=%s cause=%s",
                    sym,
                    type(exc).__name__,
                )

        risk_engine = IntradayRiskEngine(
            starting_equity,
            trading_days[0],
            base_risk_pct=self._settings.intraday_risk_pct,
            daily_max_loss_pct=self._settings.intraday_daily_max_loss_pct,
            enforce_cash_cap=self._settings.enforce_cash_cap,
        )
        current_equity = starting_equity
        trades: list[JournalTradeRecord] = []
        trading_days_evaluated = 0
        daily_halts = 0
        daily_selections: dict[date, list[str]] = {}
        untouched_pocs: dict[str, set[Decimal]] = {sym: set() for sym in meta_by_sym}

        for day in trading_days:
            if current_equity <= Decimal("0"):
                break
            prev_day = self._calendar.previous_trading_day(day)
            evals = []
            prior_profiles: dict[str, VolumeProfile] = {}

            for sym, meta in meta_by_sym.items():
                prior_5m = sorted(
                    bars_5m_by_sym[sym].get(prev_day, []), key=_bar_completion_key
                )
                if not prior_5m:
                    continue
                prior_profile = build_volume_profile_from_bars(prior_5m)
                if prior_profile is None:
                    continue
                prior_profiles[sym] = prior_profile
                untouched_pocs[sym].add(prior_profile.poc)
                # Prior session's final close is Taiwan's statutory reference price for `day`.
                evals.append(
                    evaluate_candidate(
                        symbol=sym,
                        name=meta.name,
                        reference_price=prior_5m[-1].close,
                        board_lot=meta.board_lot,
                        can_day_trade=meta.can_day_trade,
                        can_buy_day_trade=meta.can_buy_day_trade,
                        prior_bars=prior_5m,
                        prior_trade_date=prev_day,
                        equity_budget=current_equity,
                        allow_short=self._settings.allow_short,
                        allow_odd_lot=self._settings.allow_odd_lot,
                        fee_discount=self._settings.broker_fee_discount,
                    )
                )

            selection = rank_daily_candidates(
                evals,
                trade_date=day,
                prior_trade_date=prev_day,
                equity_budget=current_equity,
                max_symbols=cap,
            )
            selected = selection.selected_symbols
            daily_selections[day] = selected

            if selected:
                risk_engine.reset_for_day(day, current_equity)
                trading_days_evaluated += 1
                engines: dict[str, SymbolAuctionEngine] = {}
                for sym in selected:
                    meta = meta_by_sym[sym]
                    prior_profile = prior_profiles[sym]
                    engines[sym] = SymbolAuctionEngine(
                        sym,
                        prior_profile,
                        prior_pocs=sorted(untouched_pocs[sym]),
                        allow_short=self._settings.allow_short,
                        can_day_trade=meta.can_day_trade,
                        orderflow_mode=OrderflowMode.BAR_PROXY,
                    )

                merged_bars: list[CandleBar] = []
                for sym in selected:
                    merged_bars.extend(bars_1m_by_sym[sym].get(day, []))
                    merged_bars.extend(bars_5m_by_sym[sym].get(day, []))
                merged_bars.sort(key=lambda b: (_bar_completion_key(b), b.symbol))

                open_trades: dict[str, _OpenBacktestTrade | None] = {sym: None for sym in selected}
                last_close: dict[str, Decimal] = {}
                last_ts: dict[str, datetime] = {}

                for bar in merged_bars:
                    sym = bar.symbol
                    engine = engines[sym]
                    last_close[sym] = bar.close
                    last_ts[sym] = bar.timestamp.astimezone(TAIPEI_TZ)
                    events = (
                        engine.on_1m_bar(bar)
                        if bar.timeframe_minutes == 1
                        else engine.on_5m_bar(bar)
                    )
                    open_trades[sym] = self._process_events(
                        events=events,
                        day=day,
                        symbol=sym,
                        board_lot=meta_by_sym[sym].board_lot,
                        engine=engine,
                        risk_engine=risk_engine,
                        open_trade=open_trades[sym],
                        trades=trades,
                        record_to_journal=record_to_journal,
                        aggressive_profit_roll=aggressive_profit_roll,
                    )

                for sym in selected:
                    if open_trades[sym] is not None and sym in last_close:
                        eod_ts = datetime.combine(day, EOD_FLATTEN_TIME, tzinfo=TAIPEI_TZ)
                        flatten_ts = max(eod_ts, last_ts[sym]) if sym in last_ts else eod_ts
                        eod_event = engines[sym].check_eod_flatten(flatten_ts, last_close[sym])
                        if eod_event is not None:
                            open_trades[sym] = self._process_events(
                                events=[eod_event],
                                day=day,
                                symbol=sym,
                                board_lot=meta_by_sym[sym].board_lot,
                                engine=engines[sym],
                                risk_engine=risk_engine,
                                open_trade=open_trades[sym],
                                trades=trades,
                                record_to_journal=record_to_journal,
                                aggressive_profit_roll=aggressive_profit_roll,
                            )

                if risk_engine.state.halted:
                    daily_halts += 1
                current_equity += risk_engine.state.realized_pnl
                if record_to_journal and self._journal is not None:
                    self._journal.upsert_daily_session(risk_engine.state)

            # Update untouched POCs across every candidate symbol for the completed session.
            for sym in meta_by_sym:
                day_5m = bars_5m_by_sym[sym].get(day, [])
                if day_5m:
                    lo = min(b.low for b in day_5m)
                    hi = max(b.high for b in day_5m)
                    untouched_pocs[sym] = {
                        poc for poc in untouched_pocs[sym] if not (lo <= poc <= hi)
                    }

        summary = _summarize_records(trades)
        per_sym_pnl: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
        per_sym_count: dict[str, int] = defaultdict(int)
        for tr in trades:
            per_sym_pnl[tr.symbol] += tr.net_pnl
            per_sym_count[tr.symbol] += 1

        return DynamicBacktestReport(
            candidate_symbols=candidates,
            start_date=start_date,
            end_date=end_date,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            trading_days_evaluated=trading_days_evaluated,
            starting_equity=starting_equity,
            ending_equity=starting_equity + summary.net_pnl,
            summary=summary,
            trades=trades,
            daily_halts=daily_halts,
            daily_selections=daily_selections,
            per_symbol_net_pnl=dict(per_sym_pnl),
            per_symbol_trades=dict(per_sym_count),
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
                    enforce_cash_cap=self._settings.enforce_cash_cap,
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
                risk_engine.register_open_risk(
                    symbol,
                    sizing.estimated_max_loss,
                    notional=sizing.required_cash,
                )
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

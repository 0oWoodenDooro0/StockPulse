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

from stockpulse.config import AppSettings, dedupe_tw_symbols, normalize_tw_symbol
from stockpulse.engine.lifecycle import (
    OpenIntradayTrade,
    apply_intraday_position_event,
)
from stockpulse.engine.state_machine import (
    SignalEvent,
    SymbolAuctionEngine,
)
from stockpulse.engine.volume_profile import (
    PRIOR_POC_LOOKBACK_DAYS,
    VolumeProfile,
    build_volume_profile_from_bars,
    compute_untouched_prior_pocs,
)
from stockpulse.journal.store import IntradayJournal, JournalSummary, JournalTradeRecord
from stockpulse.market.calendar import EOD_FLATTEN_TIME, TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta
from stockpulse.risk.engine import IntradayRiskEngine
from stockpulse.screener import evaluate_candidate, rank_daily_candidates

logger = logging.getLogger(__name__)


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


def _summarize_records(
    trades: list[JournalTradeRecord],
    mode: str = "BACKTEST",
) -> JournalSummary:
    with IntradayJournal(Path(":memory:")) as temp_journal:
        for record in trades:
            temp_journal.record_trade(record)
        return temp_journal.summarize(mode=mode)


@dataclass(frozen=True)
class _DynamicHistoryData:
    """Per-symbol ticker metadata and grouped 1m/5m candles for dynamic replay."""

    meta_by_sym: dict[str, TickerMeta]
    bars_5m_by_sym: dict[str, dict[date, list[CandleBar]]]
    bars_1m_by_sym: dict[str, dict[date, list[CandleBar]]]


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

        return self._run_intraday(
            norm_symbol,
            start_date,
            end_date,
            record_to_journal=record_to_journal,
            aggressive_profit_roll=aggressive_profit_roll,
        )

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
        warmup_days = self._calendar.previous_n_trading_days(
            trading_days[0], PRIOR_POC_LOOKBACK_DAYS
        )
        bars_5m = self._rest_client.fetch_historical_candles(
            norm_symbol, warmup_days[0], end_date, timeframe=5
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

        for day in trading_days:
            prior_days = self._calendar.previous_n_trading_days(day, PRIOR_POC_LOOKBACK_DAYS)
            prev_day = prior_days[-1]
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

            prior_pocs = compute_untouched_prior_pocs(bars_5m_by_day, prior_days)
            risk_engine.reset_for_day(day, current_equity)
            trading_days_evaluated += 1

            engine = SymbolAuctionEngine(
                norm_symbol,
                prior_profile,
                prior_pocs=prior_pocs,
                allow_short=self._settings.allow_short,
                can_day_trade=ticker_meta.can_day_trade,
                orderflow_mode=OrderflowMode.BAR_PROXY,
            )

            day_bars = sorted(
                bars_1m_by_day.get(day, []) + bars_5m_by_day.get(day, []),
                key=_bar_completion_key,
            )
            open_trade: OpenIntradayTrade | None = None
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
                        board_lot=ticker_meta.board_lot,
                        engine=engine,
                        risk_engine=risk_engine,
                        open_trade=open_trade,
                        trades=trades,
                        record_to_journal=record_to_journal,
                        aggressive_profit_roll=aggressive_profit_roll,
                    )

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
        """Replay intraday bars with daily zero-lookahead dynamic symbol selection.

        Per-day screening consumes only prior-session Volume Profile / POC data,
        and the shared risk engine enforces board-lot multiples, tick-aligned
        stops, cash cap, and the 2.0% daily loss halt across the selected basket.

        Note: eligibility is evaluated with the *current* ``fetch_ticker_meta``
        response (``can_day_trade`` / ``board_lot``) because the Fugle Free Tier
        exposes no historical ticker-metadata endpoint; day-trade eligibility may
        therefore diverge from the live session when a listing's status changed
        inside the replay window.
        """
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

        warmup_start = self._calendar.previous_n_trading_days(
            trading_days[0], PRIOR_POC_LOOKBACK_DAYS
        )[0]
        history = self._preload_dynamic_history(
            candidates,
            warmup_start=warmup_start,
            start_date=trading_days[0],
            end_date=end_date,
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

        for day in trading_days:
            if current_equity <= Decimal("0"):
                break
            prior_days = self._calendar.previous_n_trading_days(day, PRIOR_POC_LOOKBACK_DAYS)
            selected, prior_profiles = self._screen_dynamic_day(
                day=day,
                prior_days=prior_days,
                current_equity=current_equity,
                cap=cap,
                history=history,
            )
            daily_selections[day] = selected
            if not selected:
                continue

            risk_engine.reset_for_day(day, current_equity)
            trading_days_evaluated += 1
            self._replay_dynamic_session(
                day=day,
                prior_days=prior_days,
                selected=selected,
                history=history,
                prior_profiles=prior_profiles,
                risk_engine=risk_engine,
                trades=trades,
                record_to_journal=record_to_journal,
                aggressive_profit_roll=aggressive_profit_roll,
            )
            if risk_engine.state.halted:
                daily_halts += 1
            current_equity += risk_engine.state.realized_pnl
            if record_to_journal and self._journal is not None:
                self._journal.upsert_daily_session(risk_engine.state)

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

    def _preload_dynamic_history(
        self,
        candidates: Sequence[str],
        *,
        warmup_start: date,
        start_date: date,
        end_date: date,
    ) -> _DynamicHistoryData:
        """Fetch per-symbol meta + 1m/5m candles, isolating per-symbol failures.

        A symbol whose metadata or candles cannot be fetched is logged as
        ``status=DEGRADED dynamic_backtest`` and skipped for the whole replay
        instead of aborting the run. Ticker metadata is always the current
        snapshot (Fugle Free Tier has no historical ticker-meta endpoint).
        """
        meta_by_sym: dict[str, TickerMeta] = {}
        bars_5m_by_sym: dict[str, dict[date, list[CandleBar]]] = {}
        bars_1m_by_sym: dict[str, dict[date, list[CandleBar]]] = {}
        for sym in candidates:
            try:
                meta_by_sym[sym] = self._rest_client.fetch_ticker_meta(sym)
                bars_5m_by_sym[sym] = _group_bars_by_day(
                    self._rest_client.fetch_historical_candles(
                        sym, warmup_start, end_date, timeframe=5
                    )
                )
                bars_1m_by_sym[sym] = _group_bars_by_day(
                    self._rest_client.fetch_historical_candles(
                        sym, start_date, end_date, timeframe=1
                    )
                )
            except Exception as exc:
                logger.warning(
                    "status=DEGRADED dynamic_backtest symbol=%s cause=%s",
                    sym,
                    type(exc).__name__,
                )
        return _DynamicHistoryData(
            meta_by_sym=meta_by_sym,
            bars_5m_by_sym=bars_5m_by_sym,
            bars_1m_by_sym=bars_1m_by_sym,
        )

    def _screen_dynamic_day(
        self,
        *,
        day: date,
        prior_days: list[date],
        current_equity: Decimal,
        cap: int,
        history: _DynamicHistoryData,
    ) -> tuple[list[str], dict[str, VolumeProfile]]:
        """Rank candidates for ``day`` using strictly prior-session data (zero look-ahead).

        Returns the selected symbols plus each candidate's prior-session Volume
        Profile so the replay step can rebuild engines deterministically.
        """
        prev_day = prior_days[-1]
        evals = []
        prior_profiles: dict[str, VolumeProfile] = {}

        for sym, meta in history.meta_by_sym.items():
            prior_5m = sorted(
                history.bars_5m_by_sym[sym].get(prev_day, []), key=_bar_completion_key
            )
            if not prior_5m:
                continue
            prior_profile = build_volume_profile_from_bars(prior_5m)
            if prior_profile is None:
                continue
            prior_profiles[sym] = prior_profile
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
        return selection.selected_symbols, prior_profiles

    def _replay_dynamic_session(
        self,
        *,
        day: date,
        prior_days: list[date],
        selected: Sequence[str],
        history: _DynamicHistoryData,
        prior_profiles: dict[str, VolumeProfile],
        risk_engine: IntradayRiskEngine,
        trades: list[JournalTradeRecord],
        record_to_journal: bool,
        aggressive_profit_roll: bool,
    ) -> None:
        """Replay one selected day: per-symbol engines, merged bars, EOD flatten.

        Mutates ``risk_engine`` state and appends closed trades to ``trades``;
        halt accounting, equity roll-forward, and journal snapshotting stay with
        the caller.
        """
        engines: dict[str, SymbolAuctionEngine] = {}
        for sym in selected:
            meta = history.meta_by_sym[sym]
            engines[sym] = SymbolAuctionEngine(
                sym,
                prior_profiles[sym],
                prior_pocs=compute_untouched_prior_pocs(history.bars_5m_by_sym[sym], prior_days),
                allow_short=self._settings.allow_short,
                can_day_trade=meta.can_day_trade,
                orderflow_mode=OrderflowMode.BAR_PROXY,
            )

        merged_bars: list[CandleBar] = []
        for sym in selected:
            merged_bars.extend(history.bars_1m_by_sym[sym].get(day, []))
            merged_bars.extend(history.bars_5m_by_sym[sym].get(day, []))
        merged_bars.sort(key=lambda b: (_bar_completion_key(b), b.symbol))

        open_trades: dict[str, OpenIntradayTrade | None] = {sym: None for sym in selected}
        last_close: dict[str, Decimal] = {}
        last_ts: dict[str, datetime] = {}

        for bar in merged_bars:
            sym = bar.symbol
            engine = engines[sym]
            last_close[sym] = bar.close
            last_ts[sym] = bar.timestamp.astimezone(TAIPEI_TZ)
            events = (
                engine.on_1m_bar(bar) if bar.timeframe_minutes == 1 else engine.on_5m_bar(bar)
            )
            open_trades[sym] = self._process_events(
                events=events,
                day=day,
                board_lot=history.meta_by_sym[sym].board_lot,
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
                flatten_ts = max(eod_ts, last_ts[sym])
                eod_event = engines[sym].check_eod_flatten(flatten_ts, last_close[sym])
                if eod_event is not None:
                    open_trades[sym] = self._process_events(
                        events=[eod_event],
                        day=day,
                        board_lot=history.meta_by_sym[sym].board_lot,
                        engine=engines[sym],
                        risk_engine=risk_engine,
                        open_trade=open_trades[sym],
                        trades=trades,
                        record_to_journal=record_to_journal,
                        aggressive_profit_roll=aggressive_profit_roll,
                    )

    def _process_events(
        self,
        *,
        events: list[SignalEvent],
        day: date,
        board_lot: int,
        engine: SymbolAuctionEngine,
        risk_engine: IntradayRiskEngine,
        open_trade: OpenIntradayTrade | None,
        trades: list[JournalTradeRecord],
        record_to_journal: bool,
        aggressive_profit_roll: bool,
    ) -> OpenIntradayTrade | None:
        for event in events:
            outcome = apply_intraday_position_event(
                event,
                open_trade=open_trade,
                engine=engine,
                risk_engine=risk_engine,
                board_lot=board_lot,
                settings=self._settings,
                mode="BACKTEST",
                trade_date=day,
                aggressive_profit_roll=aggressive_profit_roll,
            )
            open_trade = outcome.open_trade
            if outcome.closed_trade is not None:
                trades.append(outcome.closed_trade)
                if record_to_journal and self._journal is not None:
                    self._journal.record_trade(outcome.closed_trade)
        return open_trade

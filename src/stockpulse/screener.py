"""Objective zero-lookahead daily pre-market watchlist screener (ADR-0002, ADR-0006)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from stockpulse.config import AppSettings, dedupe_tw_symbols, normalize_tw_symbol
from stockpulse.engine.volume_profile import build_volume_profile_from_bars
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, TickerMeta
from stockpulse.risk.engine import BOARD_LOT_SHARES, calculate_leg_commission

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")


class _ScreenerRestClient(Protocol):
    def fetch_ticker_meta(self, symbol: str) -> TickerMeta: ...

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]: ...


class CandidateEvaluation(BaseModel):
    """Objective per-symbol screening result using strictly prior-session data."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    name: str = ""
    reference_price: Decimal | None = None
    board_lot: int = BOARD_LOT_SHARES
    board_lot_cost: Decimal | None = None
    can_day_trade: bool = False
    can_buy_day_trade: bool = False
    prior_turnover: Decimal = _ZERO
    prior_volume: int = 0
    prior_va_width: Decimal | None = None
    eligible: bool = False
    selected: bool = False
    reject_reason: str | None = None


class DailySelectionResult(BaseModel):
    """Deterministic daily pre-market watchlist selection outcome."""

    model_config = ConfigDict(frozen=True)

    trade_date: date
    prior_trade_date: date
    equity_budget: Decimal
    max_symbols: int
    selected_symbols: list[str]
    evaluations: list[CandidateEvaluation]


def _check_static_eligibility(
    *,
    reference_price: Decimal,
    board_lot: int,
    can_day_trade: bool,
    can_buy_day_trade: bool,
    equity_budget: Decimal,
    allow_short: bool,
    allow_odd_lot: bool,
    fee_discount: Decimal,
) -> tuple[Decimal, str | None]:
    """Check statutory day-trade eligibility and exact Decimal board-lot affordability."""
    lot_notional = reference_price * Decimal(board_lot)
    buy_commission = calculate_leg_commission(lot_notional, fee_discount)
    board_lot_cost = lot_notional + buy_commission

    dt_ok = can_day_trade if allow_short else (can_day_trade or can_buy_day_trade)
    if not dt_ok:
        return board_lot_cost, "NOT_DAY_TRADE_ELIGIBLE"
    if not allow_odd_lot and board_lot_cost > equity_budget:
        return board_lot_cost, "EXCEEDS_EQUITY_FOR_BOARD_LOT"
    return board_lot_cost, None


def _evaluate_prior_bars(
    *,
    norm_symbol: str,
    name: str,
    reference_price: Decimal,
    board_lot: int,
    board_lot_cost: Decimal,
    can_day_trade: bool,
    can_buy_day_trade: bool,
    prior_bars: Sequence[CandleBar],
    prior_trade_date: date,
) -> CandidateEvaluation:
    """Build evaluation from strictly prior-day bars after static checks pass."""
    # Anti-leakage: strictly accept bars belonging to prior_trade_date only.
    strict_prior = [
        bar
        for bar in prior_bars
        if bar.timestamp.astimezone(TAIPEI_TZ).date() == prior_trade_date
    ]
    profile = build_volume_profile_from_bars(strict_prior)
    if profile is None or profile.total_volume <= 0:
        return CandidateEvaluation(
            symbol=norm_symbol,
            name=name,
            reference_price=reference_price,
            board_lot=board_lot,
            board_lot_cost=board_lot_cost,
            can_day_trade=can_day_trade,
            can_buy_day_trade=can_buy_day_trade,
            eligible=False,
            reject_reason="MISSING_PRIOR_VOLUME_PROFILE",
        )

    prior_turnover = sum((bar.close * Decimal(bar.volume) for bar in strict_prior), _ZERO)
    prior_volume = sum(bar.volume for bar in strict_prior)
    return CandidateEvaluation(
        symbol=norm_symbol,
        name=name,
        reference_price=reference_price,
        board_lot=board_lot,
        board_lot_cost=board_lot_cost,
        can_day_trade=can_day_trade,
        can_buy_day_trade=can_buy_day_trade,
        prior_turnover=prior_turnover,
        prior_volume=prior_volume,
        prior_va_width=profile.va_width,
        eligible=True,
    )


def evaluate_candidate(
    *,
    symbol: str,
    name: str,
    reference_price: Decimal,
    board_lot: int,
    can_day_trade: bool,
    can_buy_day_trade: bool,
    prior_bars: Sequence[CandleBar],
    prior_trade_date: date,
    equity_budget: Decimal,
    allow_short: bool,
    allow_odd_lot: bool,
    fee_discount: Decimal,
) -> CandidateEvaluation:
    """Evaluate one candidate symbol strictly using prior-session data (zero look-ahead)."""
    norm_symbol = normalize_tw_symbol(symbol)
    board_lot_cost, static_reject = _check_static_eligibility(
        reference_price=reference_price,
        board_lot=board_lot,
        can_day_trade=can_day_trade,
        can_buy_day_trade=can_buy_day_trade,
        equity_budget=equity_budget,
        allow_short=allow_short,
        allow_odd_lot=allow_odd_lot,
        fee_discount=fee_discount,
    )
    if static_reject is not None:
        return CandidateEvaluation(
            symbol=norm_symbol,
            name=name,
            reference_price=reference_price,
            board_lot=board_lot,
            board_lot_cost=board_lot_cost,
            can_day_trade=can_day_trade,
            can_buy_day_trade=can_buy_day_trade,
            eligible=False,
            reject_reason=static_reject,
        )

    return _evaluate_prior_bars(
        norm_symbol=norm_symbol,
        name=name,
        reference_price=reference_price,
        board_lot=board_lot,
        board_lot_cost=board_lot_cost,
        can_day_trade=can_day_trade,
        can_buy_day_trade=can_buy_day_trade,
        prior_bars=prior_bars,
        prior_trade_date=prior_trade_date,
    )


def rank_daily_candidates(
    evaluations: Sequence[CandidateEvaluation],
    *,
    trade_date: date,
    prior_trade_date: date,
    equity_budget: Decimal,
    max_symbols: int,
) -> DailySelectionResult:
    """Rank eligible candidates by prior-session TWD turnover descending, capping at max."""
    if max_symbols < 1:
        raise ValueError(f"max_symbols must be >= 1, got {max_symbols}")

    indexed_eligible = [
        (idx, ev) for idx, ev in enumerate(evaluations) if ev.eligible
    ]
    indexed_eligible.sort(
        key=lambda item: (-item[1].prior_turnover, -item[1].prior_volume, item[0])
    )
    chosen_ordered = [ev.symbol for _, ev in indexed_eligible[:max_symbols]]
    chosen_set = set(chosen_ordered)

    updated = [
        ev.model_copy(update={"selected": ev.symbol in chosen_set}) for ev in evaluations
    ]
    return DailySelectionResult(
        trade_date=trade_date,
        prior_trade_date=prior_trade_date,
        equity_budget=equity_budget,
        max_symbols=max_symbols,
        selected_symbols=chosen_ordered,
        evaluations=updated,
    )


def select_daily_symbols(
    candidates: Sequence[str],
    *,
    trade_date: date,
    settings: AppSettings,
    rest_client: _ScreenerRestClient,
    calendar: TWSessionCalendar,
    equity_override: Decimal | None = None,
    max_symbols: int | None = None,
) -> DailySelectionResult:
    """Screen candidate symbols for ``trade_date`` using strictly prior-session data."""
    cap = settings.fugle_ws_max_symbols if max_symbols is None else max_symbols
    if cap < 1 or cap > settings.fugle_ws_max_symbols:
        raise ValueError(
            f"max_symbols must be within 1..{settings.fugle_ws_max_symbols}, got {cap}"
        )

    equity_budget = settings.account_equity if equity_override is None else equity_override
    prior_day = calendar.previous_trading_day(trade_date)
    evaluations: list[CandidateEvaluation] = []

    for sym in dedupe_tw_symbols(candidates):
        try:
            meta = rest_client.fetch_ticker_meta(sym)
            board_lot_cost, static_reject = _check_static_eligibility(
                reference_price=meta.reference_price,
                board_lot=meta.board_lot,
                can_day_trade=meta.can_day_trade,
                can_buy_day_trade=meta.can_buy_day_trade,
                equity_budget=equity_budget,
                allow_short=settings.allow_short,
                allow_odd_lot=settings.allow_odd_lot,
                fee_discount=settings.broker_fee_discount,
            )
            if static_reject is not None:
                evaluations.append(
                    CandidateEvaluation(
                        symbol=sym,
                        name=meta.name,
                        reference_price=meta.reference_price,
                        board_lot=meta.board_lot,
                        board_lot_cost=board_lot_cost,
                        can_day_trade=meta.can_day_trade,
                        can_buy_day_trade=meta.can_buy_day_trade,
                        eligible=False,
                        reject_reason=static_reject,
                    )
                )
                continue

            prior_bars = rest_client.fetch_historical_candles(
                sym, prior_day, prior_day, timeframe=5
            )
            evaluations.append(
                _evaluate_prior_bars(
                    norm_symbol=sym,
                    name=meta.name,
                    reference_price=meta.reference_price,
                    board_lot=meta.board_lot,
                    board_lot_cost=board_lot_cost,
                    can_day_trade=meta.can_day_trade,
                    can_buy_day_trade=meta.can_buy_day_trade,
                    prior_bars=prior_bars,
                    prior_trade_date=prior_day,
                )
            )
        except Exception as exc:
            logger.warning(
                "status=DEGRADED screener symbol=%s trade_date=%s cause=%s",
                sym,
                trade_date.isoformat(),
                type(exc).__name__,
            )
            evaluations.append(
                CandidateEvaluation(
                    symbol=sym,
                    eligible=False,
                    reject_reason=f"DEGRADED:{type(exc).__name__}",
                )
            )

    return rank_daily_candidates(
        evaluations,
        trade_date=trade_date,
        prior_trade_date=prior_day,
        equity_budget=equity_budget,
        max_symbols=cap,
    )

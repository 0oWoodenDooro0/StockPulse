from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

import exchange_calendars as xcals

TAIPEI_TZ = ZoneInfo("Asia/Taipei")

REGULAR_OPEN_TIME = time(9, 0)
EOD_FLATTEN_TIME = time(13, 15)
CLOSING_AUCTION_TIME = time(13, 25)
REGULAR_CLOSE_TIME = time(13, 30)


class SessionPhase(StrEnum):
    PRE_MARKET = "PRE_MARKET"
    REGULAR = "REGULAR"
    EOD_FLATTEN_WINDOW = "EOD_FLATTEN_WINDOW"
    CLOSING_AUCTION = "CLOSING_AUCTION"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class SessionWindow:
    """Resolved Asia/Taipei timestamps for one XTAI trading session lifecycle."""

    trade_date: date
    pre_market_start: datetime
    market_open: datetime
    eod_flatten_at: datetime
    market_close: datetime
    session_end: datetime


class TWSessionCalendar:
    """Taiwan Stock Exchange (XTAI) trading calendar and intraday session phase resolver."""

    def __init__(self) -> None:
        self._cal = xcals.get_calendar("XTAI")

    def is_trading_day(self, day: date) -> bool:
        return bool(self._cal.is_session(day))

    def previous_trading_day(self, day: date) -> date:
        if self.is_trading_day(day):
            return self._cal.previous_session(day).date()
        cursor = day - timedelta(days=1)
        while not self.is_trading_day(cursor):
            cursor -= timedelta(days=1)
        return cursor

    def previous_n_trading_days(self, ref_date: date, n: int) -> list[date]:
        """Return the ``n`` XTAI trading days strictly before ``ref_date``, ascending."""
        if n <= 0:
            raise ValueError(f"n must be strictly positive, got {n}")
        cursor = ref_date - timedelta(days=1)
        while not self.is_trading_day(cursor):
            cursor -= timedelta(days=1)
        days = [cursor]
        for _ in range(n - 1):
            cursor = self.previous_trading_day(cursor)
            days.append(cursor)
        days.reverse()
        return days

    def trading_days_between(self, start: date, end: date) -> list[date]:
        if start > end:
            return []
        sessions = self._cal.sessions_in_range(start, end)
        return [s.date() for s in sessions]

    def session_phase(self, ts: datetime) -> SessionPhase:
        local_ts = ts.replace(tzinfo=TAIPEI_TZ) if ts.tzinfo is None else ts.astimezone(TAIPEI_TZ)
        if not self.is_trading_day(local_ts.date()):
            return SessionPhase.CLOSED

        t = local_ts.time()
        if t < REGULAR_OPEN_TIME:
            return SessionPhase.PRE_MARKET
        if t < EOD_FLATTEN_TIME:
            return SessionPhase.REGULAR
        if t < CLOSING_AUCTION_TIME:
            return SessionPhase.EOD_FLATTEN_WINDOW
        if t < REGULAR_CLOSE_TIME:
            return SessionPhase.CLOSING_AUCTION
        return SessionPhase.CLOSED

    def next_trading_day(self, day: date) -> date:
        cursor = day + timedelta(days=1)
        while not self.is_trading_day(cursor):
            cursor += timedelta(days=1)
        return cursor

    def session_window(
        self,
        day: date,
        *,
        pre_market_lead_minutes: int = 10,
        post_close_grace_minutes: int = 1,
    ) -> SessionWindow:
        """Build the Asia/Taipei session lifecycle timestamps for an XTAI trading day."""
        if not self.is_trading_day(day):
            raise ValueError(f"{day.isoformat()} is not an XTAI trading day")
        if pre_market_lead_minutes < 0 or post_close_grace_minutes < 0:
            raise ValueError("Lead and grace minutes must be non-negative")

        market_open = datetime.combine(day, REGULAR_OPEN_TIME, tzinfo=TAIPEI_TZ)
        eod_flatten_at = datetime.combine(day, EOD_FLATTEN_TIME, tzinfo=TAIPEI_TZ)
        market_close = datetime.combine(day, REGULAR_CLOSE_TIME, tzinfo=TAIPEI_TZ)
        return SessionWindow(
            trade_date=day,
            pre_market_start=market_open - timedelta(minutes=pre_market_lead_minutes),
            market_open=market_open,
            eod_flatten_at=eod_flatten_at,
            market_close=market_close,
            session_end=market_close + timedelta(minutes=post_close_grace_minutes),
        )

    def next_session_window(
        self,
        ts: datetime,
        *,
        pre_market_lead_minutes: int = 10,
        post_close_grace_minutes: int = 1,
    ) -> SessionWindow:
        """Return the current active/upcoming session window for ``ts`` in Asia/Taipei."""
        local_ts = ts.replace(tzinfo=TAIPEI_TZ) if ts.tzinfo is None else ts.astimezone(TAIPEI_TZ)
        today = local_ts.date()
        if self.is_trading_day(today):
            today_window = self.session_window(
                today,
                pre_market_lead_minutes=pre_market_lead_minutes,
                post_close_grace_minutes=post_close_grace_minutes,
            )
            if local_ts < today_window.session_end:
                return today_window
        next_day = self.next_trading_day(today)
        return self.session_window(
            next_day,
            pre_market_lead_minutes=pre_market_lead_minutes,
            post_close_grace_minutes=post_close_grace_minutes,
        )

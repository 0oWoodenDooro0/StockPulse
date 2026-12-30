from __future__ import annotations

from datetime import date, datetime, time, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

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


class TWSessionCalendar:
    """Taiwan Stock Exchange (XTAI) trading calendar and intraday session phase resolver."""

    def __init__(self) -> None:
        self._cal = xcals.get_calendar("XTAI")

    def is_trading_day(self, day: date) -> bool:
        return bool(self._cal.is_session(pd.Timestamp(day)))

    def previous_trading_day(self, day: date) -> date:
        ts = pd.Timestamp(day)
        prev = self._cal.previous_session(ts)
        return prev.date()

    def trading_days_between(self, start: date, end: date) -> list[date]:
        if start > end:
            return []
        sessions = self._cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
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

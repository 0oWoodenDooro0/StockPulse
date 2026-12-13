from __future__ import annotations

from datetime import date, timedelta
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

from stockpulse.config import Market
from stockpulse.market.models import MarketSessionInfo

TAIPEI_TZ = ZoneInfo("Asia/Taipei")


class TradingCalendar:
    """Exchange-aware trading day and post-open (+1h) schedule resolver."""

    def __init__(self) -> None:
        self._calendars: dict[Market, xcals.ExchangeCalendar] = {}

    def _calendar(self, market: Market) -> xcals.ExchangeCalendar:
        if market not in self._calendars:
            self._calendars[market] = xcals.get_calendar(market.calendar_code)
        return self._calendars[market]

    def is_trading_day(self, market: Market, session_date: date) -> bool:
        cal = self._calendar(market)
        return bool(cal.is_session(pd.Timestamp(session_date)))

    def session_info(self, market: Market, session_date: date) -> MarketSessionInfo:
        cal = self._calendar(market)
        ts = pd.Timestamp(session_date)
        if not cal.is_session(ts):
            return MarketSessionInfo(
                market=market,
                session_date=session_date,
                is_trading_day=False,
            )

        open_utc = cal.session_open(ts).to_pydatetime()
        market_tz = ZoneInfo(market.timezone_name)
        open_local = open_utc.astimezone(market_tz)
        post_open_local = open_local + timedelta(hours=1)
        post_open_taipei = post_open_local.astimezone(TAIPEI_TZ)

        return MarketSessionInfo(
            market=market,
            session_date=session_date,
            is_trading_day=True,
            market_open_local=open_local,
            post_open_run_local=post_open_local,
            post_open_run_taipei=post_open_taipei,
        )

    def next_trading_day(self, market: Market, after_date: date) -> date:
        cal = self._calendar(market)
        next_session = cal.date_to_session(pd.Timestamp(after_date), direction="next")
        next_d = next_session.date()
        if next_d == after_date:
            next_d = cal.next_session(next_session).date()
        return next_d

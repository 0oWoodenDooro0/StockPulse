from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel

from stockpulse.config import Market

DAILY_BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
CHIPS_COLUMNS = ["date", "foreign_net", "trust_net", "dealer_net"]
MARGIN_COLUMNS = [
    "date",
    "margin_balance",
    "margin_balance_change",
    "short_balance",
    "short_balance_change",
]


class MarketSessionInfo(BaseModel):
    market: Market
    session_date: date
    is_trading_day: bool
    market_open_local: datetime | None = None
    post_open_run_local: datetime | None = None
    post_open_run_taipei: datetime | None = None


class IntradaySnapshot(BaseModel):
    market: Market
    symbol: str
    as_of: datetime
    prev_close: Decimal
    open_price: Decimal
    price_1h: Decimal
    high_1h: Decimal
    low_1h: Decimal
    volume_1h: int
    gap_from_prev_close_pct: Decimal
    change_from_open_pct: Decimal
    source: str

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel

from stockpulse.config import Market, normalize_symbol

DAILY_BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
CHIPS_COLUMNS = ["date", "foreign_net", "trust_net", "dealer_net"]
MARGIN_COLUMNS = [
    "date",
    "margin_balance",
    "margin_balance_change",
    "short_balance",
    "short_balance_change",
]

US_SECTOR_ETF_MAP: dict[str, str] = {
    # Technology (XLK)
    "AAPL": "XLK",
    "MSFT": "XLK",
    "NVDA": "XLK",
    "AVGO": "XLK",
    "CRM": "XLK",
    "AMD": "XLK",
    "ORCL": "XLK",
    "ADBE": "XLK",
    "CSCO": "XLK",
    "INTC": "XLK",
    "QCOM": "XLK",
    "TXN": "XLK",
    "AMAT": "XLK",
    "PLTR": "XLK",
    "QQQ": "XLK",
    # Communication Services (XLC)
    "GOOGL": "XLC",
    "GOOG": "XLC",
    "META": "XLC",
    "NFLX": "XLC",
    # Consumer Discretionary (XLY)
    "AMZN": "XLY",
    "TSLA": "XLY",
    "HD": "XLY",
    # Financials (XLF)
    "BRK-B": "XLF",
    "JPM": "XLF",
    "V": "XLF",
    "MA": "XLF",
    # Health Care (XLV)
    "LLY": "XLV",
    "UNH": "XLV",
    "JNJ": "XLV",
    "ABBV": "XLV",
    "MRK": "XLV",
    # Consumer Staples (XLP)
    "COST": "XLP",
    "PG": "XLP",
    "PEP": "XLP",
    "KO": "XLP",
    # Energy (XLE)
    "XOM": "XLE",
    "CVX": "XLE",
    # Broad S&P 500 ETFs (SPY)
    "VOO": "SPY",
    "SPY": "SPY",
    "IVV": "SPY",
}


def resolve_us_sector_etf(symbol: str) -> str | None:
    """Return the mapped SPDR sector ETF ticker for a US symbol, or ``None`` if unmapped."""
    return US_SECTOR_ETF_MAP.get(normalize_symbol(symbol))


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

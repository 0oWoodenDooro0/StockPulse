from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from stockpulse.config import normalize_tw_symbol

SESSION_MARKER_SERIAL = 99999999


class TradeSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"


class AggressorSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    NEUTRAL = "NEUTRAL"


class OrderflowMode(StrEnum):
    TICK_AGGRESSOR = "TICK_AGGRESSOR"
    BAR_PROXY = "BAR_PROXY"


def _check_positive_decimal(v: Decimal) -> Decimal:
    if not v.is_finite() or v <= Decimal("0"):
        raise ValueError(f"Price must be finite and positive, got {v!r}")
    return v


class TickerMeta(BaseModel):
    """Static session metadata returned by Fugle ``/intraday/ticker/{symbol}``."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    name: str = ""
    reference_price: Decimal
    limit_up_price: Decimal
    limit_down_price: Decimal
    board_lot: int = Field(default=1000, ge=1)
    can_day_trade: bool = False
    can_buy_day_trade: bool = False

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, v: str) -> str:
        return normalize_tw_symbol(v)

    @field_validator("reference_price", "limit_up_price", "limit_down_price")
    @classmethod
    def _valid_prices(cls, v: Decimal) -> Decimal:
        return _check_positive_decimal(v)


class TradePrint(BaseModel):
    """Single non-trial Taiwan equity trade print (volume denominated in lots / 張)."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    timestamp: datetime
    price: Decimal
    size: int = Field(gt=0)
    volume: int = Field(ge=0)
    bid: Decimal | None = None
    ask: Decimal | None = None
    serial: int | None = None
    is_trial: bool = False

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, v: str) -> str:
        return normalize_tw_symbol(v)

    @field_validator("price")
    @classmethod
    def _valid_price(cls, v: Decimal) -> Decimal:
        return _check_positive_decimal(v)

    @field_validator("bid", "ask")
    @classmethod
    def _valid_optional_quote(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        return _check_positive_decimal(v)


class CandleBar(BaseModel):
    """Completed intraday OHLCV candle bar (volume denominated in lots / 張)."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    timestamp: datetime
    timeframe_minutes: int = Field(ge=1)
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int = Field(ge=0)

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, v: str) -> str:
        return normalize_tw_symbol(v)

    @field_validator("open", "high", "low", "close")
    @classmethod
    def _valid_ohlc(cls, v: Decimal) -> Decimal:
        return _check_positive_decimal(v)

    @model_validator(mode="after")
    def _check_high_low_bounds(self) -> CandleBar:
        if self.high < self.low:
            raise ValueError(f"Candle high ({self.high}) cannot be below low ({self.low})")
        if self.high < max(self.open, self.close):
            raise ValueError("Candle high must be >= max(open, close)")
        if self.low > min(self.open, self.close):
            raise ValueError("Candle low must be <= min(open, close)")
        return self

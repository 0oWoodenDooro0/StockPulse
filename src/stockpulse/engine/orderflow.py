from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from pydantic import BaseModel, ConfigDict

from stockpulse.config import normalize_tw_symbol
from stockpulse.market.models import (
    SESSION_MARKER_SERIAL,
    AggressorSide,
    CandleBar,
    TradePrint,
    TradeSide,
)

_MAD_CONSISTENCY_CONSTANT = 0.6745


def classify_aggressor(
    price: Decimal,
    bid: Decimal | None,
    ask: Decimal | None,
    prev_price: Decimal | None = None,
) -> AggressorSide:
    """Classify aggressive orderflow side using live bid/ask quotes with tick-rule fallback."""
    if ask is not None and price >= ask:
        return AggressorSide.BUY
    if bid is not None and price <= bid:
        return AggressorSide.SELL
    if prev_price is not None:
        if price > prev_price:
            return AggressorSide.BUY
        if price < prev_price:
            return AggressorSide.SELL
    return AggressorSide.NEUTRAL


class BigTradeEvent(BaseModel):
    """Statistical outlier trade print (or proxy volume bar) detected strictly online."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    symbol: str
    price: Decimal
    size: int
    aggressor: AggressorSide
    p99_threshold: float
    modified_z_score: float


def _evaluate_outlier(
    size: int,
    past_sizes: Sequence[int],
    min_samples: int,
    z_threshold: float,
) -> tuple[bool, float, float]:
    """Evaluate outlier status strictly against prior observations (zero look-ahead)."""
    if len(past_sizes) < min_samples:
        return False, 0.0, 0.0

    arr = np.asarray(past_sizes, dtype=np.float64)
    p99 = float(np.percentile(arr, 99))
    if size < p99:
        return False, p99, 0.0

    log_past = np.log1p(arr)
    med = float(np.median(log_past))
    mad = float(np.median(np.abs(log_past - med)))
    log_x = math.log1p(size)

    if mad > 0.0:
        mod_z = _MAD_CONSISTENCY_CONSTANT * (log_x - med) / mad
        return (size >= p99 and mod_z >= z_threshold), p99, float(mod_z)

    # Fallback when MAD == 0 (>= 50% of prior observations share the same size).
    past_max = float(np.max(arr))
    past_median = float(np.median(arr))
    if size <= past_max or size < 2.0 * past_median:
        return False, p99, 0.0

    std = float(np.std(log_past))
    if std > 0.0:
        z_score = (log_x - float(np.mean(log_past))) / std
        return z_score >= z_threshold, p99, float(z_score)

    ratio_score = float(size) / past_median if past_median > 0.0 else z_threshold
    return True, p99, max(z_threshold, ratio_score)


def estimate_bar_delta(bar: CandleBar) -> int:
    """Estimate signed aggressive delta from an OHLCV bar using exact Decimal proportion."""
    spread = bar.high - bar.low
    if spread <= Decimal("0") or bar.volume <= 0:
        return 0
    ratio = ((bar.close - bar.low) - (bar.high - bar.close)) / spread
    return int((ratio * Decimal(bar.volume)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


class OrderflowTracker:
    """Online, zero-lookahead per-symbol trade-print CVD and Outlier Big Trade tracker."""

    def __init__(
        self,
        symbol: str,
        *,
        min_samples: int = 30,
        z_threshold: float = 3.5,
    ) -> None:
        self.symbol = normalize_tw_symbol(symbol)
        self.min_samples = min_samples
        self.z_threshold = z_threshold
        self.cvd: int = 0
        self.prev_price: Decimal | None = None
        self.last_aggressor: AggressorSide = AggressorSide.NEUTRAL
        self._past_sizes: list[int] = []

    @property
    def observed_count(self) -> int:
        return len(self._past_sizes)

    def reset(self) -> None:
        self.cvd = 0
        self.prev_price = None
        self.last_aggressor = AggressorSide.NEUTRAL
        self._past_sizes.clear()

    def ingest_trade(self, trade: TradePrint) -> BigTradeEvent | None:
        """Ingest one trade print, updating CVD and returning an event if statistically outlier."""
        if trade.is_trial or trade.serial == SESSION_MARKER_SERIAL:
            return None

        aggressor = classify_aggressor(trade.price, trade.bid, trade.ask, self.prev_price)
        self.prev_price = trade.price
        self.last_aggressor = aggressor

        if aggressor == AggressorSide.BUY:
            self.cvd += trade.size
        elif aggressor == AggressorSide.SELL:
            self.cvd -= trade.size

        # Evaluate strictly against prior sizes BEFORE appending the current trade.
        is_outlier, p99, mod_z = _evaluate_outlier(
            trade.size, self._past_sizes, self.min_samples, self.z_threshold
        )
        self._past_sizes.append(trade.size)

        if not is_outlier:
            return None

        return BigTradeEvent(
            timestamp=trade.timestamp,
            symbol=trade.symbol,
            price=trade.price,
            size=trade.size,
            aggressor=aggressor,
            p99_threshold=p99,
            modified_z_score=mod_z,
        )


class BarOrderflowProxy:
    """Online bar-level orderflow proxy for historical backtests (``OrderflowMode.BAR_PROXY``)."""

    def __init__(
        self,
        symbol: str,
        *,
        min_samples: int = 20,
        z_threshold: float = 3.5,
    ) -> None:
        self.symbol = normalize_tw_symbol(symbol)
        self.min_samples = min_samples
        self.z_threshold = z_threshold
        self.cvd: int = 0
        self.last_delta: int = 0
        self._past_volumes: list[int] = []

    @property
    def observed_count(self) -> int:
        return len(self._past_volumes)

    def reset(self) -> None:
        self.cvd = 0
        self.last_delta = 0
        self._past_volumes.clear()

    def ingest_bar(self, bar: CandleBar) -> BigTradeEvent | None:
        """Ingest one completed bar, update proxy CVD, and detect volume outliers online."""
        delta = estimate_bar_delta(bar)
        self.last_delta = delta
        self.cvd += delta

        if delta > 0:
            aggressor = AggressorSide.BUY
        elif delta < 0:
            aggressor = AggressorSide.SELL
        else:
            aggressor = AggressorSide.NEUTRAL

        is_outlier, p99, mod_z = _evaluate_outlier(
            bar.volume, self._past_volumes, self.min_samples, self.z_threshold
        )
        self._past_volumes.append(bar.volume)

        if not is_outlier:
            return None

        return BigTradeEvent(
            timestamp=bar.timestamp,
            symbol=bar.symbol,
            price=bar.close,
            size=bar.volume,
            aggressor=aggressor,
            p99_threshold=p99,
            modified_z_score=mod_z,
        )


def is_full_body_confirmation(bar: CandleBar, side: TradeSide, lvn_price: Decimal) -> bool:
    """Return True iff body strictly exceeds combined wicks and closes pro-trend past LVN."""
    body = abs(bar.close - bar.open)
    total_range = bar.high - bar.low
    if total_range <= Decimal("0"):
        return False
    combined_wicks = total_range - body
    if body <= combined_wicks:
        return False
    if side == TradeSide.LONG:
        return bar.close > bar.open and bar.close > lvn_price
    return bar.close < bar.open and bar.close < lvn_price

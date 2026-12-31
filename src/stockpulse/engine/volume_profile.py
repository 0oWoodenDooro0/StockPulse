from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal

import numpy as np
from pydantic import BaseModel, ConfigDict

from stockpulse.market.models import SESSION_MARKER_SERIAL, CandleBar, TradePrint
from stockpulse.market.ticks import round_to_tick, step_ticks

_VALUE_AREA_RATIO = Decimal("0.70")
PRIOR_POC_LOOKBACK_DAYS = 5


class VolumeProfile(BaseModel):
    """Volume-by-price histogram aligned to official TWSE/TPEx tick increments."""

    model_config = ConfigDict(frozen=True)

    poc: Decimal
    vah: Decimal
    val: Decimal
    total_volume: int
    bins: dict[Decimal, int]

    @property
    def va_width(self) -> Decimal:
        """Width of the 70% Value Area (``VAH - VAL``)."""
        return self.vah - self.val


def _tick_range(low_tick: Decimal, high_tick: Decimal) -> list[Decimal]:
    """Return ordered valid TW ticks inclusively from ``low_tick`` to ``high_tick``."""
    if high_tick < low_tick:
        low_tick, high_tick = high_tick, low_tick
    levels: list[Decimal] = []
    cursor = low_tick
    while cursor <= high_tick:
        levels.append(cursor)
        if cursor == high_tick:
            break
        cursor = step_ticks(cursor, 1)
    return levels


def _build_profile_from_bins(raw_bins: dict[Decimal, int]) -> VolumeProfile | None:
    bins = {price: vol for price, vol in sorted(raw_bins.items()) if vol > 0}
    total_volume = sum(bins.values())
    if not bins or total_volume <= 0:
        return None

    sorted_prices = sorted(bins)
    vwap = sum((p * Decimal(v) for p, v in bins.items()), Decimal("0")) / Decimal(total_volume)
    midpoint = (sorted_prices[0] + sorted_prices[-1]) / Decimal("2")

    max_vol = max(bins.values())
    poc_candidates = [p for p in sorted_prices if bins[p] == max_vol]
    poc = min(
        poc_candidates,
        key=lambda p: (abs(p - vwap), abs(p - midpoint), p),
    )

    target_volume = Decimal(total_volume) * _VALUE_AREA_RATIO
    low_idx = sorted_prices.index(poc)
    high_idx = low_idx
    acc_volume = bins[poc]

    # Classic Market Profile 70% Value Area expansion comparing adjacent 2-tick sums.
    while Decimal(acc_volume) < target_volume and (
        low_idx > 0 or high_idx < len(sorted_prices) - 1
    ):
        up_prices = sorted_prices[high_idx + 1 : high_idx + 3]
        down_prices = sorted_prices[max(0, low_idx - 2) : low_idx]
        up_vol = sum(bins[p] for p in up_prices)
        down_vol = sum(bins[p] for p in down_prices)

        if up_prices and (not down_prices or up_vol > down_vol):
            high_idx += len(up_prices)
            acc_volume += up_vol
        elif down_prices and (not up_prices or down_vol > up_vol):
            low_idx -= len(down_prices)
            acc_volume += down_vol
        else:
            high_idx += len(up_prices)
            low_idx -= len(down_prices)
            acc_volume += up_vol + down_vol

    return VolumeProfile(
        poc=poc,
        vah=sorted_prices[high_idx],
        val=sorted_prices[low_idx],
        total_volume=total_volume,
        bins=bins,
    )


def build_volume_profile_from_bars(bars: Sequence[CandleBar]) -> VolumeProfile | None:
    """Build a Volume Profile from completed candle bars, conserving exact integer volume."""
    raw_bins: dict[Decimal, int] = defaultdict(int)
    for bar in bars:
        if bar.volume <= 0:
            continue
        low_tick = round_to_tick(bar.low, "nearest")
        high_tick = round_to_tick(bar.high, "nearest")
        close_tick = round_to_tick(bar.close, "nearest")
        levels = _tick_range(low_tick, high_tick)
        if not levels:
            continue
        if close_tick not in levels:
            close_tick = min(levels, key=lambda p: abs(p - bar.close))
        base, remainder = divmod(bar.volume, len(levels))
        for level in levels:
            raw_bins[level] += base
        if remainder:
            raw_bins[close_tick] += remainder

    return _build_profile_from_bins(raw_bins)


def build_volume_profile_from_trades(trades: Sequence[TradePrint]) -> VolumeProfile | None:
    """Build a Volume Profile from non-trial trade prints aligned to TW tick sizes."""
    raw_bins: dict[Decimal, int] = defaultdict(int)
    for trade in trades:
        if trade.is_trial or trade.serial == SESSION_MARKER_SERIAL or trade.size <= 0:
            continue
        tick_price = round_to_tick(trade.price, "nearest")
        raw_bins[tick_price] += trade.size

    return _build_profile_from_bins(raw_bins)


def find_impulse_lvns(
    profile: VolumeProfile,
    impulse_start: Decimal,
    impulse_end: Decimal,
) -> list[Decimal]:
    """Return strict local volume minima at or below Q1 strictly between impulse endpoints."""
    p_start = round_to_tick(impulse_start, "nearest")
    p_end = round_to_tick(impulse_end, "nearest")
    lo, hi = (p_start, p_end) if p_start <= p_end else (p_end, p_start)

    if lo == hi:
        return []

    inner_prices: list[Decimal] = []
    cursor = step_ticks(lo, 1)
    while cursor < hi:
        inner_prices.append(cursor)
        cursor = step_ticks(cursor, 1)

    if len(inner_prices) < 3:
        return []

    vols = [profile.bins.get(p, 0) for p in inner_prices]
    active_vols = [v for v in vols if v > 0]
    if not active_vols:
        return []

    q1 = float(np.percentile(active_vols, 25))
    lvns: list[Decimal] = []
    for i in range(1, len(inner_prices) - 1):
        v = vols[i]
        left = vols[i - 1]
        right = vols[i + 1]
        is_local_min = (v < left and v <= right) or (v <= left and v < right)
        if is_local_min and v <= q1:
            lvns.append(inner_prices[i])
    return lvns


def compute_untouched_prior_pocs(
    bars_by_day: Mapping[date, Sequence[CandleBar]],
    ordered_days: Sequence[date],
) -> list[Decimal]:
    """Return sorted prior-session POCs untouched by subsequent sessions in ``ordered_days``.

    ``ordered_days`` must list strictly prior completed trading dates in chronological order
    (typically the trailing ``PRIOR_POC_LOOKBACK_DAYS`` = 5 XTAI sessions, one trading week).
    """
    untouched: set[Decimal] = set()
    for day in ordered_days:
        day_bars = bars_by_day.get(day, ())
        if not day_bars:
            continue
        day_low = min(b.low for b in day_bars)
        day_high = max(b.high for b in day_bars)
        untouched = {p for p in untouched if not (day_low <= p <= day_high)}
        day_vp = build_volume_profile_from_bars(day_bars)
        if day_vp is not None:
            untouched.add(day_vp.poc)
    return sorted(untouched)

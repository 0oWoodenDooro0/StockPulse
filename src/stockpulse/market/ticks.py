from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Literal

# Official TWSE / TPEx tiered tick size bands: (upper_bound_exclusive, tick_size)
_TICK_BANDS: tuple[tuple[Decimal | None, Decimal], ...] = (
    (Decimal("10"), Decimal("0.01")),
    (Decimal("50"), Decimal("0.05")),
    (Decimal("100"), Decimal("0.1")),
    (Decimal("500"), Decimal("0.5")),
    (Decimal("1000"), Decimal("1")),
    (None, Decimal("5")),
)

_BAND_BOUNDARIES: tuple[tuple[Decimal, Decimal], ...] = (
    (Decimal("10"), Decimal("0.01")),
    (Decimal("50"), Decimal("0.05")),
    (Decimal("100"), Decimal("0.1")),
    (Decimal("500"), Decimal("0.5")),
    (Decimal("1000"), Decimal("1")),
)


def _validate_positive_decimal(name: str, value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= Decimal("0"):
        raise ValueError(f"{name} must be a finite strictly positive Decimal, got {value!r}")
    return value


def _normalize_price(value: Decimal) -> Decimal:
    """Return canonical Decimal without trailing exponent noise while keeping precision."""
    normalized = value.normalize()
    if normalized == normalized.to_integral():
        return normalized.quantize(Decimal("1"))
    return normalized


def tick_size_for(price: Decimal) -> Decimal:
    """Return the official TWSE/TPEx tick size for a positive price."""
    _validate_positive_decimal("price", price)
    for upper, tick in _TICK_BANDS:
        if upper is None or price < upper:
            return tick
    return Decimal("5")  # pragma: no cover


def _tick_size_below(price: Decimal) -> Decimal:
    """Return the tick size immediately below ``price`` (handles exact band boundaries)."""
    _validate_positive_decimal("price", price)
    for boundary, lower_tick in _BAND_BOUNDARIES:
        if price == boundary:
            return lower_tick
    return tick_size_for(price)


def is_valid_tick(price: Decimal) -> bool:
    """Check whether ``price`` lies strictly on a valid TWSE/TPEx tick increment."""
    if not isinstance(price, Decimal) or not price.is_finite() or price <= Decimal("0"):
        return False
    tick = tick_size_for(price)
    return (price % tick) == Decimal("0")


def round_to_tick(
    price: Decimal,
    direction: Literal["up", "down", "nearest"] = "nearest",
) -> Decimal:
    """Round a positive price to a valid TWSE/TPEx tick size."""
    _validate_positive_decimal("price", price)
    tick = tick_size_for(price)
    units = price / tick

    if direction == "up":
        rounded = units.to_integral_value(rounding=ROUND_CEILING) * tick
    elif direction == "down":
        rounded = units.to_integral_value(rounding=ROUND_FLOOR) * tick
    elif direction == "nearest":
        rounded = units.to_integral_value(rounding=ROUND_HALF_UP) * tick
    else:
        raise ValueError(f"Unsupported rounding direction: {direction!r}")

    if rounded <= Decimal("0"):
        rounded = Decimal("0.01")

    # Handle rounding across an upper band boundary (e.g., 999.01 -> 1000 is valid,
    # 1000.01 -> 1005 is valid; 49.99 up -> 50.00 is valid).
    if not is_valid_tick(rounded):
        return round_to_tick(rounded, direction)
    return _normalize_price(rounded)


def step_ticks(price: Decimal, steps: int) -> Decimal:
    """Move ``price`` by ``steps`` exact TWSE/TPEx ticks, crossing band boundaries cleanly."""
    _validate_positive_decimal("price", price)
    current = round_to_tick(price, "nearest") if not is_valid_tick(price) else price

    if steps == 0:
        return _normalize_price(current)

    if steps > 0:
        for _ in range(steps):
            current = current + tick_size_for(current)
        return _normalize_price(current)

    for _ in range(-steps):
        step = _tick_size_below(current)
        nxt = current - step
        if nxt <= Decimal("0"):
            raise ValueError(f"Stepping {steps} ticks from {price} produces non-positive price")
        current = nxt
    return _normalize_price(current)


def daily_price_limits(ref_price: Decimal) -> tuple[Decimal, Decimal]:
    """Return statutory TWSE/TPEx ±10% daily ``(limit_up, limit_down)`` rounded inward."""
    _validate_positive_decimal("ref_price", ref_price)
    limit_up = round_to_tick(ref_price * Decimal("1.10"), "down")
    limit_down = round_to_tick(ref_price * Decimal("0.90"), "up")
    return limit_up, limit_down

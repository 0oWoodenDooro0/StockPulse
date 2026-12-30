from __future__ import annotations

from datetime import date
from decimal import ROUND_CEILING, Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from stockpulse.config import normalize_tw_symbol
from stockpulse.market.models import TradeSide
from stockpulse.market.ticks import round_to_tick, step_ticks

COMMISSION_RATE = Decimal("0.001425")
MIN_COMMISSION = Decimal("20")
DEFAULT_ODD_LOT_MIN_COMMISSION = Decimal("1")
DAY_TRADE_TAX_RATE = Decimal("0.0015")
EQUITY_SELL_TAX_RATE = Decimal("0.003")
ETF_SELL_TAX_RATE = Decimal("0.001")
DEFAULT_BASE_RISK_PCT = Decimal("0.0025")
DEFAULT_DAILY_MAX_LOSS_PCT = Decimal("0.02")
DEFAULT_FEE_DISCOUNT = Decimal("0.28")
BOARD_LOT_SHARES = 1000

_ZERO = Decimal("0")
_ONE = Decimal("1")


def _require_positive_decimal(name: str, value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= _ZERO:
        raise ValueError(f"{name} must be a finite strictly positive Decimal, got {value!r}")
    return value


def _require_non_negative_decimal(name: str, value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value < _ZERO:
        raise ValueError(f"{name} must be a finite non-negative Decimal, got {value!r}")
    return value


def _require_finite_decimal(name: str, value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal, got {value!r}")
    return value


def _require_fraction(name: str, value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= _ZERO or value > _ONE:
        raise ValueError(f"{name} must be a finite Decimal in (0, 1], got {value!r}")
    return value


def _require_fee_discount(fee_discount: Decimal) -> Decimal:
    return _require_fraction("fee_discount", fee_discount)


def _require_positive_shares(shares: int) -> int:
    if not isinstance(shares, int) or isinstance(shares, bool) or shares <= 0:
        raise ValueError(f"shares must be a positive integer, got {shares!r}")
    return shares


def _require_board_lot(board_lot: int) -> int:
    if not isinstance(board_lot, int) or isinstance(board_lot, bool) or board_lot <= 0:
        raise ValueError(f"board_lot must be a positive integer, got {board_lot!r}")
    return board_lot


def _is_valid_positive_price(value: Decimal) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value > _ZERO


def is_tw_etf_symbol(symbol: str) -> bool:
    """Return ``True`` for ``00``-prefixed Taiwan ETFs (0.10% non-day-trade sell tax)."""
    return normalize_tw_symbol(symbol).startswith("00")


def calculate_leg_commission(
    notional: Decimal,
    fee_discount: Decimal = DEFAULT_FEE_DISCOUNT,
    *,
    is_odd_lot: bool = False,
    odd_lot_min_commission: Decimal = DEFAULT_ODD_LOT_MIN_COMMISSION,
) -> Decimal:
    """Compute conservative whole-TWD brokerage commission for one execution leg.

    Uses ``ROUND_CEILING`` so risk sizing and Cost-Adjusted Break-Even never
    underestimate trading costs. Applies ``odd_lot_min_commission`` (default
    NT$ 1) when ``is_odd_lot=True`` and ``MIN_COMMISSION`` (NT$ 20) otherwise.
    """
    _require_non_negative_decimal("notional", notional)
    _require_fee_discount(fee_discount)
    _require_non_negative_decimal("odd_lot_min_commission", odd_lot_min_commission)
    if notional == _ZERO:
        return _ZERO
    min_commission = odd_lot_min_commission if is_odd_lot else MIN_COMMISSION
    raw = (notional * COMMISSION_RATE * fee_discount).quantize(_ONE, rounding=ROUND_CEILING)
    return max(min_commission, raw)


def calculate_day_trade_tax(sell_notional: Decimal) -> Decimal:
    """Compute conservative whole-TWD ``0.15%`` Taiwan day-trade securities tax on sell leg."""
    _require_non_negative_decimal("sell_notional", sell_notional)
    if sell_notional == _ZERO:
        return _ZERO
    return (sell_notional * DAY_TRADE_TAX_RATE).quantize(_ONE, rounding=ROUND_CEILING)


def calculate_sell_tax(
    sell_notional: Decimal,
    *,
    day_trade: bool = True,
    symbol: str | None = None,
) -> Decimal:
    """Compute conservative whole-TWD Taiwan securities transaction tax on sell leg.

    When ``day_trade=True``, applies the statutory ``0.15%`` day-trade tax.
    When ``day_trade=False``, applies ``0.10%`` for ``00``-prefixed Taiwan ETFs
    and ``0.30%`` for regular stocks (defaulting to ``0.30%`` if ``symbol`` is omitted).
    """
    _require_non_negative_decimal("sell_notional", sell_notional)
    is_etf = is_tw_etf_symbol(symbol) if symbol is not None else False
    if sell_notional == _ZERO:
        return _ZERO
    if day_trade:
        rate = DAY_TRADE_TAX_RATE
    else:
        rate = ETF_SELL_TAX_RATE if is_etf else EQUITY_SELL_TAX_RATE
    return (sell_notional * rate).quantize(_ONE, rounding=ROUND_CEILING)


def calculate_roundtrip_cost(
    entry_price: Decimal,
    exit_price: Decimal,
    shares: int,
    side: TradeSide,
    fee_discount: Decimal = DEFAULT_FEE_DISCOUNT,
    *,
    day_trade: bool = True,
    symbol: str | None = None,
    board_lot: int = BOARD_LOT_SHARES,
    odd_lot_min_commission: Decimal = DEFAULT_ODD_LOT_MIN_COMMISSION,
) -> Decimal:
    """Compute total round-trip commission (both legs) plus sell-leg securities tax.

    Defaults to intraday day-trade rules (``0.15%`` tax, NT$ 20 min commission)
    for backward compatibility. When ``day_trade=False``, uses statutory sell tax
    (``0.10%`` ETF / ``0.30%`` equity) and applies ``odd_lot_min_commission`` for
    quantities strictly below ``board_lot``.
    """
    _require_positive_decimal("entry_price", entry_price)
    _require_positive_decimal("exit_price", exit_price)
    _require_positive_shares(shares)
    _require_fee_discount(fee_discount)
    _require_board_lot(board_lot)
    _require_non_negative_decimal("odd_lot_min_commission", odd_lot_min_commission)

    share_qty = Decimal(shares)
    if side is TradeSide.LONG:
        buy_notional = entry_price * share_qty
        sell_notional = exit_price * share_qty
    elif side is TradeSide.SHORT:
        sell_notional = entry_price * share_qty
        buy_notional = exit_price * share_qty
    else:
        raise ValueError(f"Unsupported TradeSide: {side!r}")

    is_odd_lot = (not day_trade) and (shares < board_lot)
    return (
        calculate_leg_commission(
            buy_notional,
            fee_discount,
            is_odd_lot=is_odd_lot,
            odd_lot_min_commission=odd_lot_min_commission,
        )
        + calculate_leg_commission(
            sell_notional,
            fee_discount,
            is_odd_lot=is_odd_lot,
            odd_lot_min_commission=odd_lot_min_commission,
        )
        + calculate_sell_tax(sell_notional, day_trade=day_trade, symbol=symbol)
    )


def calculate_trade_pnl(
    side: TradeSide,
    entry_price: Decimal,
    exit_price: Decimal,
    shares: int,
    fee_discount: Decimal = DEFAULT_FEE_DISCOUNT,
    *,
    day_trade: bool = True,
    symbol: str | None = None,
    board_lot: int = BOARD_LOT_SHARES,
    odd_lot_min_commission: Decimal = DEFAULT_ODD_LOT_MIN_COMMISSION,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return ``(gross_pnl, fees_and_tax, net_pnl)`` using exact ``Decimal`` arithmetic."""
    _require_positive_decimal("entry_price", entry_price)
    _require_positive_decimal("exit_price", exit_price)
    _require_positive_shares(shares)
    _require_fee_discount(fee_discount)
    _require_board_lot(board_lot)
    _require_non_negative_decimal("odd_lot_min_commission", odd_lot_min_commission)

    share_qty = Decimal(shares)
    if side is TradeSide.LONG:
        gross_pnl = (exit_price - entry_price) * share_qty
    elif side is TradeSide.SHORT:
        gross_pnl = (entry_price - exit_price) * share_qty
    else:
        raise ValueError(f"Unsupported TradeSide: {side!r}")

    fees_and_tax = calculate_roundtrip_cost(
        entry_price,
        exit_price,
        shares,
        side,
        fee_discount,
        day_trade=day_trade,
        symbol=symbol,
        board_lot=board_lot,
        odd_lot_min_commission=odd_lot_min_commission,
    )
    return gross_pnl, fees_and_tax, gross_pnl - fees_and_tax


def compute_cost_adjusted_be(
    side: TradeSide,
    entry_price: Decimal,
    shares: int,
    fee_discount: Decimal = DEFAULT_FEE_DISCOUNT,
    *,
    day_trade: bool = True,
    symbol: str | None = None,
    board_lot: int = BOARD_LOT_SHARES,
    odd_lot_min_commission: Decimal = DEFAULT_ODD_LOT_MIN_COMMISSION,
) -> Decimal:
    """Return the tightest valid TW tick price where net round-trip PnL is ``>= 0``.

    Rounds outward (``>= entry_price`` for ``LONG``, ``<= entry_price`` for ``SHORT``)
    accounting for both legs' brokerage commissions and applicable sell-leg tax.
    """
    _require_positive_decimal("entry_price", entry_price)
    _require_positive_shares(shares)
    _require_fee_discount(fee_discount)
    _require_board_lot(board_lot)
    _require_non_negative_decimal("odd_lot_min_commission", odd_lot_min_commission)

    share_qty = Decimal(shares)
    is_odd_lot = (not day_trade) and (shares < board_lot)
    if side is TradeSide.LONG:
        min_cost = calculate_roundtrip_cost(
            entry_price,
            entry_price,
            shares,
            side,
            fee_discount,
            day_trade=day_trade,
            symbol=symbol,
            board_lot=board_lot,
            odd_lot_min_commission=odd_lot_min_commission,
        )
        candidate = round_to_tick(entry_price + (min_cost / share_qty), "up")
        while (
            calculate_trade_pnl(
                side,
                entry_price,
                candidate,
                shares,
                fee_discount,
                day_trade=day_trade,
                symbol=symbol,
                board_lot=board_lot,
                odd_lot_min_commission=odd_lot_min_commission,
            )[2]
            < _ZERO
        ):
            candidate = step_ticks(candidate, 1)
        return candidate

    if side is TradeSide.SHORT:
        entry_notional = entry_price * share_qty
        min_comm = odd_lot_min_commission if is_odd_lot else MIN_COMMISSION
        min_cost = (
            calculate_leg_commission(
                entry_notional,
                fee_discount,
                is_odd_lot=is_odd_lot,
                odd_lot_min_commission=odd_lot_min_commission,
            )
            + calculate_sell_tax(entry_notional, day_trade=day_trade, symbol=symbol)
            + min_comm
        )
        upper_price = entry_price - (min_cost / share_qty)
        if upper_price <= _ZERO:
            raise ValueError(
                f"Cost-adjusted break-even is unreachable at a positive price for "
                f"SHORT {shares} shares @ {entry_price}"
            )
        candidate = round_to_tick(upper_price, "down")
        while (
            calculate_trade_pnl(
                side,
                entry_price,
                candidate,
                shares,
                fee_discount,
                day_trade=day_trade,
                symbol=symbol,
                board_lot=board_lot,
                odd_lot_min_commission=odd_lot_min_commission,
            )[2]
            < _ZERO
        ):
            try:
                candidate = step_ticks(candidate, -1)
            except ValueError as exc:
                raise ValueError(
                    f"Cost-adjusted break-even is unreachable at a positive price for "
                    f"SHORT {shares} shares @ {entry_price}"
                ) from exc
        return candidate

    raise ValueError(f"Unsupported TradeSide: {side!r}")


class SizingDecision(BaseModel):
    """Result of deterministic intraday entry risk evaluation."""

    model_config = ConfigDict(frozen=True)

    approved: bool
    shares: int = Field(ge=0)
    lots: int = Field(ge=0)
    risk_budget: Decimal
    estimated_max_loss: Decimal
    cost_adjusted_be: Decimal | None
    profit_rolling_active: bool
    notional: Decimal = _ZERO
    required_cash: Decimal = _ZERO
    reject_reason: str | None = None


class DailySessionRiskState(BaseModel):
    """Mutable session risk ledger reset strictly at each new trading date."""

    trade_date: date
    starting_equity: Decimal
    realized_pnl: Decimal = _ZERO
    open_risk_by_symbol: dict[str, Decimal] = Field(default_factory=dict)
    open_notional_by_symbol: dict[str, Decimal] = Field(default_factory=dict)
    trades_closed: int = Field(default=0, ge=0)
    halted: bool = False
    halt_reason: str | None = None
    base_risk_pct: Decimal = DEFAULT_BASE_RISK_PCT
    daily_max_loss_pct: Decimal = DEFAULT_DAILY_MAX_LOSS_PCT

    @field_validator("starting_equity")
    @classmethod
    def _valid_starting_equity(cls, v: Decimal) -> Decimal:
        return _require_positive_decimal("starting_equity", v)

    @field_validator("realized_pnl")
    @classmethod
    def _valid_realized_pnl(cls, v: Decimal) -> Decimal:
        return _require_finite_decimal("realized_pnl", v)

    @field_validator("base_risk_pct", "daily_max_loss_pct")
    @classmethod
    def _valid_pct(cls, v: Decimal) -> Decimal:
        return _require_fraction("risk_pct", v)


class IntradayRiskEngine:
    """Deterministic TW intraday risk manager implementing Daily Reset & Profit Rolling."""

    def __init__(
        self,
        starting_equity: Decimal,
        trade_date: date,
        *,
        base_risk_pct: Decimal = DEFAULT_BASE_RISK_PCT,
        daily_max_loss_pct: Decimal = DEFAULT_DAILY_MAX_LOSS_PCT,
        profit_roll_fraction: Decimal = _ONE,
        enforce_cash_cap: bool = False,
    ) -> None:
        _require_positive_decimal("starting_equity", starting_equity)
        _require_fraction("base_risk_pct", base_risk_pct)
        _require_fraction("daily_max_loss_pct", daily_max_loss_pct)
        _require_fraction("profit_roll_fraction", profit_roll_fraction)

        self.profit_roll_fraction = profit_roll_fraction
        self.enforce_cash_cap = enforce_cash_cap
        self.state = DailySessionRiskState(
            trade_date=trade_date,
            starting_equity=starting_equity,
            base_risk_pct=base_risk_pct,
            daily_max_loss_pct=daily_max_loss_pct,
        )

    def reset_for_day(
        self,
        trade_date: date,
        starting_equity: Decimal | None = None,
    ) -> DailySessionRiskState:
        """Reset intraday realized PnL, open risk, and halt status for a new trading day."""
        equity = self.state.starting_equity if starting_equity is None else starting_equity
        _require_positive_decimal("starting_equity", equity)
        self.state = DailySessionRiskState(
            trade_date=trade_date,
            starting_equity=equity,
            base_risk_pct=self.state.base_risk_pct,
            daily_max_loss_pct=self.state.daily_max_loss_pct,
        )
        return self.state

    @property
    def open_risk_total(self) -> Decimal:
        return sum(self.state.open_risk_by_symbol.values(), _ZERO)

    @property
    def open_notional_total(self) -> Decimal:
        """Total reserved intraday cash notional (incl. entry commission) across open symbols."""
        return sum(self.state.open_notional_by_symbol.values(), _ZERO)

    @property
    def available_cash(self) -> Decimal:
        """Unencumbered intraday cash available for new board-lot entries."""
        return max(
            _ZERO,
            self.state.starting_equity + self.state.realized_pnl - self.open_notional_total,
        )

    def active_trade_risk_budget(self, aggressive_profit_roll: bool = False) -> Decimal:
        """Return allowed worst-case TWD loss for the next new position."""
        if self.state.halted:
            return _ZERO

        daily_loss_limit = self.state.starting_equity * self.state.daily_max_loss_pct
        open_risk = self.open_risk_total
        remaining_daily_allowance = max(
            _ZERO,
            daily_loss_limit + self.state.realized_pnl - open_risk,
        )
        base_budget = self.state.starting_equity * self.state.base_risk_pct

        if aggressive_profit_roll and self.state.realized_pnl > _ZERO:
            house_money = max(
                _ZERO,
                (self.state.realized_pnl * self.profit_roll_fraction) - open_risk,
            )
            raw_budget = min(base_budget, house_money)
        else:
            raw_budget = base_budget

        return min(raw_budget, remaining_daily_allowance)

    def evaluate_entry(
        self,
        symbol: str,
        side: TradeSide,
        entry_price: Decimal,
        stop_price: Decimal,
        *,
        board_lot: int = BOARD_LOT_SHARES,
        allow_odd_lot: bool = False,
        fee_discount: Decimal = DEFAULT_FEE_DISCOUNT,
        aggressive_profit_roll: bool = False,
        enforce_cash_cap: bool | None = None,
    ) -> SizingDecision:
        """Size the largest valid share count whose stop-out loss (incl. fees/tax) fits budget."""
        normalize_tw_symbol(symbol)
        if not isinstance(board_lot, int) or isinstance(board_lot, bool) or board_lot <= 0:
            raise ValueError(f"board_lot must be a positive integer, got {board_lot!r}")
        _require_fee_discount(fee_discount)

        use_cash_cap = self.enforce_cash_cap if enforce_cash_cap is None else enforce_cash_cap
        profit_rolling_active = aggressive_profit_roll and self.state.realized_pnl > _ZERO

        if self.state.halted:
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=_ZERO,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason=self.state.halt_reason or "DAILY_LOSS_HALT",
            )

        if not _is_valid_positive_price(entry_price) or not _is_valid_positive_price(stop_price):
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=_ZERO,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason="NON_POSITIVE_PRICE",
            )

        if (side is TradeSide.LONG and stop_price >= entry_price) or (
            side is TradeSide.SHORT and stop_price <= entry_price
        ):
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=_ZERO,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason="INVALID_STOP_SIDE",
            )

        risk_budget = self.active_trade_risk_budget(aggressive_profit_roll=aggressive_profit_roll)
        if risk_budget <= _ZERO:
            reason = (
                "PROFIT_ROLL_EXHAUSTED"
                if profit_rolling_active
                else "DAILY_LOSS_LIMIT_EXHAUSTED"
            )
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=_ZERO,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason=reason,
            )

        unit = 1 if allow_odd_lot else board_lot

        def _required_cash(qty: int) -> Decimal:
            notional = entry_price * Decimal(qty)
            return notional + calculate_leg_commission(notional, fee_discount)

        cash_cap = self.available_cash
        if use_cash_cap and (cash_cap <= _ZERO or _required_cash(unit) > cash_cap):
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=risk_budget,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason="INSUFFICIENT_CASH_FOR_MIN_UNIT",
            )

        per_share_price_risk = abs(entry_price - stop_price)
        max_units = int(risk_budget // (per_share_price_risk * Decimal(unit)))
        if use_cash_cap:
            max_units_cash = int(cash_cap // (entry_price * Decimal(unit)))
            max_units = min(max_units, max_units_cash)
        if max_units <= 0:
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=risk_budget,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason="INSUFFICIENT_RISK_BUDGET_FOR_MIN_UNIT",
            )

        lo = 0
        hi = max_units
        while lo < hi:
            mid = (lo + hi + 1) // 2
            mid_shares = mid * unit
            mid_loss = -calculate_trade_pnl(
                side, entry_price, stop_price, mid_shares, fee_discount
            )[2]
            fits_cash = (not use_cash_cap) or (_required_cash(mid_shares) <= cash_cap)
            if mid_loss <= risk_budget and fits_cash:
                lo = mid
            else:
                hi = mid - 1

        if lo == 0:
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=risk_budget,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason="INSUFFICIENT_RISK_BUDGET_FOR_MIN_UNIT",
            )

        shares = lo * unit
        notional = entry_price * Decimal(shares)
        required_cash = _required_cash(shares)
        estimated_max_loss = -calculate_trade_pnl(
            side, entry_price, stop_price, shares, fee_discount
        )[2]
        try:
            be_price = compute_cost_adjusted_be(side, entry_price, shares, fee_discount)
        except ValueError:
            return SizingDecision(
                approved=False,
                shares=0,
                lots=0,
                risk_budget=risk_budget,
                estimated_max_loss=_ZERO,
                cost_adjusted_be=None,
                profit_rolling_active=profit_rolling_active,
                reject_reason="COST_ADJUSTED_BE_UNREACHABLE",
            )

        return SizingDecision(
            approved=True,
            shares=shares,
            lots=shares // board_lot,
            risk_budget=risk_budget,
            estimated_max_loss=estimated_max_loss,
            cost_adjusted_be=be_price,
            profit_rolling_active=profit_rolling_active,
            notional=notional,
            required_cash=required_cash,
        )

    def register_open_risk(
        self,
        symbol: str,
        max_loss: Decimal,
        *,
        notional: Decimal = _ZERO,
    ) -> None:
        """Reserve worst-case stop-out risk (and optional cash notional) for an open symbol."""
        norm = normalize_tw_symbol(symbol)
        _require_non_negative_decimal("max_loss", max_loss)
        _require_non_negative_decimal("notional", notional)
        if self.state.halted and (max_loss > _ZERO or notional > _ZERO):
            raise ValueError("DAILY_LOSS_HALT active; cannot register new open risk")
        if max_loss == _ZERO:
            self.state.open_risk_by_symbol.pop(norm, None)
        else:
            self.state.open_risk_by_symbol[norm] = max_loss
        if notional == _ZERO:
            self.state.open_notional_by_symbol.pop(norm, None)
        else:
            self.state.open_notional_by_symbol[norm] = notional

    def record_closed_trade(self, symbol: str, net_pnl: Decimal) -> DailySessionRiskState:
        """Apply realized net PnL, clear open risk/notional, and enforce ``DAILY_LOSS_HALT``."""
        norm = normalize_tw_symbol(symbol)
        _require_finite_decimal("net_pnl", net_pnl)

        self.state.realized_pnl += net_pnl
        self.state.open_risk_by_symbol.pop(norm, None)
        self.state.open_notional_by_symbol.pop(norm, None)
        self.state.trades_closed += 1

        daily_loss_limit = self.state.starting_equity * self.state.daily_max_loss_pct
        if self.state.realized_pnl <= -daily_loss_limit:
            self.state.halted = True
            self.state.halt_reason = "DAILY_LOSS_HALT"

        return self.state

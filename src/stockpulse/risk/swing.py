from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from stockpulse.config import normalize_tw_symbol
from stockpulse.market.models import TradeSide
from stockpulse.risk.engine import (
    BOARD_LOT_SHARES,
    DEFAULT_FEE_DISCOUNT,
    DEFAULT_ODD_LOT_MIN_COMMISSION,
    _is_valid_positive_price,
    _require_board_lot,
    _require_fee_discount,
    _require_finite_decimal,
    _require_fraction,
    _require_non_negative_decimal,
    _require_positive_decimal,
    calculate_leg_commission,
    calculate_trade_pnl,
    compute_cost_adjusted_be,
)

DEFAULT_SWING_RISK_PCT = Decimal("0.01")
DEFAULT_SWING_MAX_POSITIONS = 3
DEFAULT_SWING_MAX_DRAWDOWN_PCT = Decimal("0.06")

_ZERO = Decimal("0")


class OpenSwingPosition(BaseModel):
    """Persistent long-only Cash Swing position state."""

    symbol: str
    entry_date: date
    entry_price: Decimal
    stop_price: Decimal
    shares: int = Field(gt=0)
    cost_basis: Decimal
    risk_amount: Decimal
    t0_stop_breached: bool = False
    target_price: Decimal | None = None

    @field_validator("symbol")
    @classmethod
    def _valid_symbol(cls, v: str) -> str:
        return normalize_tw_symbol(v)

    @field_validator("entry_price", "stop_price", "cost_basis")
    @classmethod
    def _valid_positive(cls, v: Decimal) -> Decimal:
        return _require_positive_decimal("price_or_cost", v)

    @field_validator("risk_amount")
    @classmethod
    def _valid_risk_amount(cls, v: Decimal) -> Decimal:
        return _require_non_negative_decimal("risk_amount", v)

    @field_validator("target_price")
    @classmethod
    def _valid_target(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        return _require_positive_decimal("target_price", v)


class PortfolioRiskState(BaseModel):
    """Cross-day Cash Swing portfolio ledger tracking equity, HWM, and open positions."""

    starting_equity: Decimal
    equity: Decimal
    high_water_mark: Decimal
    realized_pnl: Decimal = _ZERO
    open_positions: dict[str, OpenSwingPosition] = Field(default_factory=dict)
    trades_closed: int = Field(default=0, ge=0)
    halted: bool = False
    halt_reason: str | None = None
    risk_pct: Decimal = DEFAULT_SWING_RISK_PCT
    max_positions: int = Field(default=DEFAULT_SWING_MAX_POSITIONS, ge=1)
    max_drawdown_pct: Decimal = DEFAULT_SWING_MAX_DRAWDOWN_PCT

    @field_validator("starting_equity", "high_water_mark")
    @classmethod
    def _valid_positive_equity(cls, v: Decimal) -> Decimal:
        return _require_positive_decimal("equity", v)

    @field_validator("equity")
    @classmethod
    def _valid_equity(cls, v: Decimal) -> Decimal:
        return _require_non_negative_decimal("equity", v)

    @field_validator("realized_pnl")
    @classmethod
    def _valid_realized_pnl(cls, v: Decimal) -> Decimal:
        return _require_finite_decimal("realized_pnl", v)

    @field_validator("risk_pct", "max_drawdown_pct")
    @classmethod
    def _valid_pct(cls, v: Decimal) -> Decimal:
        return _require_fraction("pct", v)


class SwingSizingDecision(BaseModel):
    """Result of deterministic Cash Swing entry risk and Cash Buying Power evaluation."""

    model_config = ConfigDict(frozen=True)

    approved: bool
    shares: int = Field(ge=0)
    lots: int = Field(ge=0)
    risk_budget: Decimal
    cash_cap: Decimal
    cost_basis: Decimal
    buy_commission: Decimal
    estimated_max_loss: Decimal
    cost_adjusted_be: Decimal | None
    is_odd_lot: bool
    reject_reason: str | None = None


def _reject(
    reason: str,
    *,
    risk_budget: Decimal = _ZERO,
    cash_cap: Decimal = _ZERO,
) -> SwingSizingDecision:
    return SwingSizingDecision(
        approved=False,
        shares=0,
        lots=0,
        risk_budget=risk_budget,
        cash_cap=cash_cap,
        cost_basis=_ZERO,
        buy_commission=_ZERO,
        estimated_max_loss=_ZERO,
        cost_adjusted_be=None,
        is_odd_lot=False,
        reject_reason=reason,
    )


class SwingRiskEngine:
    """Deterministic long-only, cash-secured Taiwan Cash Swing risk engine.

    Enforces:
    - 100% Cash Buying Power cap (``cost_basis = entry_price * shares + buy_commission``)
    - Per-position cap ``equity / max_positions`` and total open risk cap
      ``equity * risk_pct * max_positions``
    - Non-day-trade statutory sell tax (0.30% equity / 0.10% ETF) and odd-lot min fee
    - Taiwan T+1 Sellability (``exit_date > entry_date``)
    - Monotone ``PORTFOLIO_DRAWDOWN_HALT`` at ``>= max_drawdown_pct`` from High-Water Mark
    """

    def __init__(
        self,
        starting_equity: Decimal,
        *,
        risk_pct: Decimal = DEFAULT_SWING_RISK_PCT,
        max_positions: int = DEFAULT_SWING_MAX_POSITIONS,
        max_drawdown_pct: Decimal = DEFAULT_SWING_MAX_DRAWDOWN_PCT,
    ) -> None:
        _require_positive_decimal("starting_equity", starting_equity)
        _require_fraction("risk_pct", risk_pct)
        _require_fraction("max_drawdown_pct", max_drawdown_pct)
        if (
            not isinstance(max_positions, int)
            or isinstance(max_positions, bool)
            or max_positions < 1
        ):
            raise ValueError(f"max_positions must be a positive integer, got {max_positions!r}")

        self.state = PortfolioRiskState(
            starting_equity=starting_equity,
            equity=starting_equity,
            high_water_mark=starting_equity,
            risk_pct=risk_pct,
            max_positions=max_positions,
            max_drawdown_pct=max_drawdown_pct,
        )

    @classmethod
    def from_state(cls, state: PortfolioRiskState) -> SwingRiskEngine:
        """Restore a ``SwingRiskEngine`` from a deep copy of ``PortfolioRiskState``."""
        engine = cls(
            state.starting_equity,
            risk_pct=state.risk_pct,
            max_positions=state.max_positions,
            max_drawdown_pct=state.max_drawdown_pct,
        )
        engine.state = state.model_copy(deep=True)
        return engine

    @property
    def open_cost_basis(self) -> Decimal:
        """Total unencumbered cash tied up across open positions (incl. buy commissions)."""
        return sum((pos.cost_basis for pos in self.state.open_positions.values()), _ZERO)

    @property
    def open_risk_total(self) -> Decimal:
        """Sum of worst-case stop-out risk amounts across open positions."""
        return sum((pos.risk_amount for pos in self.state.open_positions.values()), _ZERO)

    @property
    def available_cash(self) -> Decimal:
        """Cash available for new entries without margin (``equity - open_cost_basis``)."""
        return max(_ZERO, self.state.equity - self.open_cost_basis)

    @property
    def per_position_cash_cap(self) -> Decimal:
        """Maximum capital allocation allowed per single position."""
        return self.state.equity / Decimal(self.state.max_positions)

    @property
    def effective_cash_cap(self) -> Decimal:
        """Effective Cash Buying Power cap for the next entry."""
        return min(self.available_cash, self.per_position_cash_cap)

    @property
    def current_drawdown_pct(self) -> Decimal:
        """Current realized drawdown fraction from portfolio High-Water Mark."""
        if self.state.equity >= self.state.high_water_mark:
            return _ZERO
        return (self.state.high_water_mark - self.state.equity) / self.state.high_water_mark

    def active_trade_risk_budget(self) -> Decimal:
        """Return allowed worst-case TWD loss for the next new swing position."""
        if self.state.halted or len(self.state.open_positions) >= self.state.max_positions:
            return _ZERO
        base_budget = self.state.equity * self.state.risk_pct
        max_total_open_risk = base_budget * Decimal(self.state.max_positions)
        remaining_open_risk = max(_ZERO, max_total_open_risk - self.open_risk_total)
        return min(base_budget, remaining_open_risk)

    def evaluate_entry(
        self,
        symbol: str,
        side: TradeSide,
        entry_price: Decimal,
        stop_price: Decimal,
        *,
        allow_odd_lot: bool = True,
        board_lot: int = BOARD_LOT_SHARES,
        fee_discount: Decimal = DEFAULT_FEE_DISCOUNT,
        odd_lot_min_commission: Decimal = DEFAULT_ODD_LOT_MIN_COMMISSION,
    ) -> SwingSizingDecision:
        """Size the largest valid long share qty fitting both Cash Buying Power and risk budget."""
        norm_symbol = normalize_tw_symbol(symbol)
        _require_board_lot(board_lot)
        _require_fee_discount(fee_discount)
        _require_non_negative_decimal("odd_lot_min_commission", odd_lot_min_commission)

        if self.state.halted:
            return _reject(self.state.halt_reason or "PORTFOLIO_DRAWDOWN_HALT")

        if side is not TradeSide.LONG:
            return _reject("SHORT_FORBIDDEN_IN_SWING")

        if norm_symbol in self.state.open_positions:
            return _reject("DUPLICATE_SYMBOL_POSITION")

        if len(self.state.open_positions) >= self.state.max_positions:
            return _reject("MAX_POSITIONS_REACHED")

        if not _is_valid_positive_price(entry_price) or not _is_valid_positive_price(stop_price):
            return _reject("NON_POSITIVE_PRICE")

        if stop_price >= entry_price:
            return _reject("INVALID_STOP_SIDE")

        cash_cap = self.effective_cash_cap
        risk_budget = self.active_trade_risk_budget()
        unit = 1 if allow_odd_lot else board_lot

        def _cost_and_loss(qty: int) -> tuple[Decimal, Decimal, Decimal]:
            is_odd = qty < board_lot
            buy_comm = calculate_leg_commission(
                entry_price * Decimal(qty),
                fee_discount,
                is_odd_lot=is_odd,
                odd_lot_min_commission=odd_lot_min_commission,
            )
            cost = entry_price * Decimal(qty) + buy_comm
            loss = -calculate_trade_pnl(
                TradeSide.LONG,
                entry_price,
                stop_price,
                qty,
                fee_discount,
                day_trade=False,
                symbol=norm_symbol,
                board_lot=board_lot,
                odd_lot_min_commission=odd_lot_min_commission,
            )[2]
            return buy_comm, cost, loss

        _, min_cost, min_loss = _cost_and_loss(unit)
        if min_cost > cash_cap:
            return _reject(
                "INSUFFICIENT_CASH_FOR_MIN_UNIT",
                risk_budget=risk_budget,
                cash_cap=cash_cap,
            )
        if risk_budget <= _ZERO or min_loss > risk_budget:
            return _reject(
                "INSUFFICIENT_RISK_BUDGET_FOR_MIN_UNIT",
                risk_budget=risk_budget,
                cash_cap=cash_cap,
            )

        max_units_cash = int(cash_cap // (entry_price * Decimal(unit)))
        max_units_risk = int(risk_budget // ((entry_price - stop_price) * Decimal(unit)))
        max_units = min(max_units_cash, max_units_risk)

        def _search_interval(lo_u: int, hi_u: int) -> int:
            if lo_u > hi_u:
                return 0
            _, lo_cost, lo_loss = _cost_and_loss(lo_u * unit)
            if lo_cost > cash_cap or lo_loss > risk_budget:
                return 0
            lo, hi = lo_u, hi_u
            while lo < hi:
                mid = (lo + hi + 1) // 2
                _, mid_cost, mid_loss = _cost_and_loss(mid * unit)
                if mid_cost <= cash_cap and mid_loss <= risk_budget:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        # Search board-lot and odd-lot intervals separately so any fee-floor jump at
        # board_lot preserves exact optimality.
        if not allow_odd_lot:
            best_units = _search_interval(1, max_units)
        else:
            best_units = _search_interval(board_lot, max_units)
            if best_units == 0:
                best_units = _search_interval(1, min(max_units, board_lot - 1))

        if best_units == 0:
            return _reject(
                "INSUFFICIENT_RISK_BUDGET_FOR_MIN_UNIT",
                risk_budget=risk_budget,
                cash_cap=cash_cap,
            )

        shares = best_units * unit
        buy_commission, cost_basis, estimated_max_loss = _cost_and_loss(shares)
        try:
            be_price = compute_cost_adjusted_be(
                TradeSide.LONG,
                entry_price,
                shares,
                fee_discount,
                day_trade=False,
                symbol=norm_symbol,
                board_lot=board_lot,
                odd_lot_min_commission=odd_lot_min_commission,
            )
        except ValueError:
            return _reject(
                "COST_ADJUSTED_BE_UNREACHABLE",
                risk_budget=risk_budget,
                cash_cap=cash_cap,
            )

        return SwingSizingDecision(
            approved=True,
            shares=shares,
            lots=shares // board_lot,
            risk_budget=risk_budget,
            cash_cap=cash_cap,
            cost_basis=cost_basis,
            buy_commission=buy_commission,
            estimated_max_loss=estimated_max_loss,
            cost_adjusted_be=be_price,
            is_odd_lot=shares < board_lot,
        )

    def register_open_position(self, position: OpenSwingPosition) -> PortfolioRiskState:
        """Record a newly opened Cash Swing position enforcing cash and position caps."""
        if self.state.halted:
            raise ValueError("PORTFOLIO_DRAWDOWN_HALT active; cannot register new open position")
        if position.symbol in self.state.open_positions:
            raise ValueError(f"DUPLICATE_SYMBOL_POSITION: {position.symbol}")
        if len(self.state.open_positions) >= self.state.max_positions:
            raise ValueError("MAX_POSITIONS_REACHED")
        if position.stop_price >= position.entry_price:
            raise ValueError("INVALID_STOP_SIDE")
        if position.cost_basis > self.available_cash:
            raise ValueError("INSUFFICIENT_CASH_FOR_POSITION")

        self.state.open_positions[position.symbol] = position
        return self.state

    def update_open_stop(
        self,
        symbol: str,
        new_stop_price: Decimal,
        *,
        new_risk_amount: Decimal | None = None,
    ) -> OpenSwingPosition:
        """Update the stop price (and optionally residual risk) for an open position."""
        norm_symbol = normalize_tw_symbol(symbol)
        _require_positive_decimal("new_stop_price", new_stop_price)
        if new_risk_amount is not None:
            _require_non_negative_decimal("new_risk_amount", new_risk_amount)

        pos = self.state.open_positions[norm_symbol]
        updated = pos.model_copy(
            update={
                "stop_price": new_stop_price,
                "risk_amount": pos.risk_amount if new_risk_amount is None else new_risk_amount,
            }
        )
        self.state.open_positions[norm_symbol] = updated
        return updated

    def record_closed_trade(
        self,
        symbol: str,
        exit_date: date,
        net_pnl: Decimal,
    ) -> PortfolioRiskState:
        """Close a position enforcing T+1 Sellability, update equity/HWM, and check halt."""
        norm_symbol = normalize_tw_symbol(symbol)
        _require_finite_decimal("net_pnl", net_pnl)

        open_pos = self.state.open_positions.get(norm_symbol)
        if open_pos is not None and exit_date <= open_pos.entry_date:
            raise ValueError("T0_SELL_FORBIDDEN")

        if open_pos is not None:
            self.state.open_positions.pop(norm_symbol)

        self.state.realized_pnl += net_pnl
        self.state.equity = max(_ZERO, self.state.equity + net_pnl)
        if self.state.equity > self.state.high_water_mark:
            self.state.high_water_mark = self.state.equity
        self.state.trades_closed += 1

        # Exact cross-multiplication avoids Decimal division rounding drift at threshold.
        drawdown_amount = self.state.high_water_mark - self.state.equity
        halt_threshold = self.state.high_water_mark * self.state.max_drawdown_pct
        if drawdown_amount >= halt_threshold:
            self.state.halted = True
            self.state.halt_reason = "PORTFOLIO_DRAWDOWN_HALT"

        return self.state

    def reset_drawdown_halt(self) -> PortfolioRiskState:
        """Explicitly clear ``PORTFOLIO_DRAWDOWN_HALT`` and rebase High-Water Mark to equity."""
        if self.state.equity <= _ZERO:
            raise ValueError("Cannot reset drawdown halt with non-positive equity")
        self.state.halted = False
        self.state.halt_reason = None
        self.state.high_water_mark = self.state.equity
        return self.state

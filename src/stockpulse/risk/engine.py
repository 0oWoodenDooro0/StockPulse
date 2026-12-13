from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field

from stockpulse.config import (
    HoldingPosition,
    Market,
    PortfolioConfig,
    RiskConfig,
    normalize_symbol,
)


class RiskFlag(StrEnum):
    STOP_LOSS_BREACHED = "STOP_LOSS_BREACHED"
    TRAILING_STOP_HIT = "TRAILING_STOP_HIT"
    OVERWEIGHT = "OVERWEIGHT"


class TradeResult(BaseModel):
    holding: HoldingPosition | None
    realized_pnl: Decimal


class PositionRiskAssessment(BaseModel):
    market: Market
    symbol: str
    currency: str
    shares: Decimal
    avg_cost: Decimal
    current_price: Decimal
    market_value: Decimal
    total_cost: Decimal
    unrealized_pnl: Decimal
    unrealized_pnl_pct: Decimal
    position_weight: Decimal | None
    peak_price: Decimal
    drawdown_from_peak_pct: Decimal
    distance_to_stop_loss_pct: Decimal
    flags: list[RiskFlag] = Field(default_factory=list)
    forbid_add: bool = False


def _validate_positive(name: str, value: Decimal) -> None:
    if not value.is_finite() or value <= Decimal("0"):
        raise ValueError(f"{name} must be a finite strictly positive number, got {value}")


def _validate_non_negative(name: str, value: Decimal) -> None:
    if not value.is_finite() or value < Decimal("0"):
        raise ValueError(f"{name} must be a finite non-negative number, got {value}")


def apply_buy(
    portfolio: PortfolioConfig,
    market: Market,
    symbol: str,
    shares: Decimal,
    price: Decimal,
    fee: Decimal = Decimal("0"),
    name: str = "",
) -> tuple[PortfolioConfig, HoldingPosition]:
    """Record a long equity buy using moving weighted average cost basis."""
    norm_symbol = normalize_symbol(symbol)
    _validate_positive("shares", shares)
    _validate_positive("price", price)
    _validate_non_negative("fee", fee)

    existing = portfolio.find(market, norm_symbol)
    cost_added = shares * price + fee

    if existing is None:
        new_shares = shares
        new_total_cost = cost_added
        new_avg_cost = new_total_cost / new_shares
        updated = HoldingPosition(
            market=market,
            symbol=norm_symbol,
            name=name.strip(),
            shares=new_shares,
            avg_cost=new_avg_cost,
            total_cost=new_total_cost,
            peak_price=price,
            currency=market.default_currency,
        )
        new_holdings = [*portfolio.holdings, updated]
    else:
        new_shares = existing.shares + shares
        new_total_cost = existing.total_cost + cost_added
        new_avg_cost = new_total_cost / new_shares
        new_peak = max(existing.peak_price, price) if existing.peak_price is not None else price
        updated = existing.model_copy(
            update={
                "name": name.strip() or existing.name,
                "shares": new_shares,
                "avg_cost": new_avg_cost,
                "total_cost": new_total_cost,
                "peak_price": new_peak,
            }
        )
        new_holdings = [
            updated if (h.market is market and h.symbol == norm_symbol) else h
            for h in portfolio.holdings
        ]

    return PortfolioConfig(holdings=new_holdings), updated


def apply_sell(
    portfolio: PortfolioConfig,
    market: Market,
    symbol: str,
    shares: Decimal,
    price: Decimal,
    fee: Decimal = Decimal("0"),
) -> tuple[PortfolioConfig, TradeResult]:
    """Record a long-only equity sell using proportional moving weighted average cost removal."""
    norm_symbol = normalize_symbol(symbol)
    _validate_positive("shares", shares)
    _validate_positive("price", price)
    _validate_non_negative("fee", fee)

    existing = portfolio.find(market, norm_symbol)
    if existing is None:
        raise ValueError(f"Cannot sell {market.value}:{norm_symbol}: no active holding")
    if shares > existing.shares:
        raise ValueError(
            f"Oversell rejected for {market.value}:{norm_symbol}: "
            f"requested {shares} > held {existing.shares}"
        )

    net_proceeds = shares * price - fee
    if shares == existing.shares:
        cost_removed = existing.total_cost
        realized_pnl = net_proceeds - cost_removed
        new_holdings = [
            h for h in portfolio.holdings if not (h.market is market and h.symbol == norm_symbol)
        ]
        return PortfolioConfig(holdings=new_holdings), TradeResult(
            holding=None, realized_pnl=realized_pnl
        )

    cost_removed = (existing.total_cost * shares) / existing.shares
    realized_pnl = net_proceeds - cost_removed
    remaining_shares = existing.shares - shares
    remaining_cost = existing.total_cost - cost_removed
    updated = existing.model_copy(
        update={
            "shares": remaining_shares,
            "total_cost": remaining_cost,
            "avg_cost": remaining_cost / remaining_shares,
        }
    )
    new_holdings = [
        updated if (h.market is market and h.symbol == norm_symbol) else h
        for h in portfolio.holdings
    ]
    return PortfolioConfig(holdings=new_holdings), TradeResult(
        holding=updated, realized_pnl=realized_pnl
    )


def evaluate_position_risk(
    holding: HoldingPosition,
    current_price: Decimal,
    total_market_value: Decimal,
    risk_config: RiskConfig,
) -> PositionRiskAssessment:
    """Deterministically evaluate unrealized PnL, weight, drawdown, and hard risk guardrails."""
    _validate_positive("current_price", current_price)
    _validate_non_negative("total_market_value", total_market_value)

    rule = risk_config.rule_for(holding.market, holding.symbol)
    market_value = holding.shares * current_price
    unrealized_pnl = market_value - holding.total_cost
    unrealized_pnl_pct = (
        unrealized_pnl / holding.total_cost if holding.total_cost > Decimal("0") else Decimal("0")
    )

    peak_price = (
        max(holding.peak_price, current_price)
        if holding.peak_price is not None
        else current_price
    )
    drawdown_from_peak_pct = (current_price - peak_price) / peak_price
    distance_to_stop_loss_pct = unrealized_pnl_pct - rule.stop_loss_pct
    position_weight = (
        market_value / total_market_value if total_market_value > Decimal("0") else None
    )

    flags: list[RiskFlag] = []
    if unrealized_pnl_pct <= rule.stop_loss_pct:
        flags.append(RiskFlag.STOP_LOSS_BREACHED)
    if drawdown_from_peak_pct <= rule.trailing_stop_pct:
        flags.append(RiskFlag.TRAILING_STOP_HIT)
    if position_weight is not None and position_weight > rule.max_position_weight:
        flags.append(RiskFlag.OVERWEIGHT)

    forbid_add = (
        RiskFlag.STOP_LOSS_BREACHED in flags or RiskFlag.OVERWEIGHT in flags
    )

    return PositionRiskAssessment(
        market=holding.market,
        symbol=holding.symbol,
        currency=holding.currency,
        shares=holding.shares,
        avg_cost=holding.avg_cost,
        current_price=current_price,
        market_value=market_value,
        total_cost=holding.total_cost,
        unrealized_pnl=unrealized_pnl,
        unrealized_pnl_pct=unrealized_pnl_pct,
        position_weight=position_weight,
        peak_price=peak_price,
        drawdown_from_peak_pct=drawdown_from_peak_pct,
        distance_to_stop_loss_pct=distance_to_stop_loss_pct,
        flags=flags,
        forbid_add=forbid_add,
    )


def enforce_risk_guardrail(
    action: str, assessment: PositionRiskAssessment
) -> tuple[str, str | None]:
    """Post-validate LLM-proposed portfolio action against deterministic risk guardrails."""
    normalized = action.strip().upper()
    if normalized == "ADD" and assessment.forbid_add:
        if RiskFlag.STOP_LOSS_BREACHED in assessment.flags:
            return (
                "STOP_LOSS",
                "Overridden by deterministic risk guardrail: STOP_LOSS_BREACHED forbids ADD.",
            )
        return (
            "HOLD",
            "Overridden by deterministic risk guardrail: OVERWEIGHT forbids ADD.",
        )
    return normalized, None

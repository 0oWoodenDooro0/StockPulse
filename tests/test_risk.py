from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from stockpulse.config import HoldingPosition, Market, PortfolioConfig, RiskConfig
from stockpulse.risk import (
    RiskFlag,
    apply_buy,
    apply_sell,
    enforce_risk_guardrail,
    evaluate_position_risk,
)


def test_buy_and_partial_then_full_sell_worked_example() -> None:
    pf = PortfolioConfig()

    # Buy 1000 shares @ 900 with 1000 fee => total_cost = 901000, avg_cost = 901
    pf, h1 = apply_buy(
        pf, Market.TW, "2330", Decimal("1000"), Decimal("900"), Decimal("1000"), name="台積電"
    )
    assert h1.shares == Decimal("1000")
    assert h1.total_cost == Decimal("901000")
    assert h1.avg_cost == Decimal("901")

    # Buy another 1000 shares @ 1000 with 1000 fee => total_cost = 1902000, avg_cost = 951
    pf, h2 = apply_buy(pf, Market.TW, "2330", Decimal("1000"), Decimal("1000"), Decimal("1000"))
    assert h2.shares == Decimal("2000")
    assert h2.total_cost == Decimal("1902000")
    assert h2.avg_cost == Decimal("951")
    assert h2.name == "台積電"

    # Partial sell 500 shares @ 1100 with 1000 fee
    # cost_removed = 1902000 * 500 / 2000 = 475500
    # net_proceeds = 550000 - 1000 = 549000 => realized_pnl = 73500
    pf, res1 = apply_sell(pf, Market.TW, "2330", Decimal("500"), Decimal("1100"), Decimal("1000"))
    assert res1.realized_pnl == Decimal("73500")
    assert res1.holding is not None
    assert res1.holding.shares == Decimal("1500")
    assert res1.holding.total_cost == Decimal("1426500")
    assert res1.holding.avg_cost == Decimal("951")

    # Full exit remaining 1500 shares @ 1000 with 1500 fee
    # net_proceeds = 1500000 - 1500 = 1498500 => realized_pnl = 1498500 - 1426500 = 72000
    pf, res2 = apply_sell(pf, Market.TW, "2330", Decimal("1500"), Decimal("1000"), Decimal("1500"))
    assert res2.realized_pnl == Decimal("72000")
    assert res2.holding is None
    assert pf.holdings == []


def test_buy_and_sell_refuse_invalid_inputs_without_mutating_portfolio() -> None:
    pf = PortfolioConfig()
    pf, _ = apply_buy(pf, Market.US, "NVDA", Decimal("10"), Decimal("100"))

    with pytest.raises(ValueError):
        apply_buy(pf, Market.US, "NVDA", Decimal("0"), Decimal("100"))
    with pytest.raises(ValueError):
        apply_buy(pf, Market.US, "NVDA", Decimal("5"), Decimal("-1"))
    with pytest.raises(ValueError):
        apply_buy(pf, Market.US, "NVDA", Decimal("5"), Decimal("100"), Decimal("-0.01"))
    with pytest.raises(ValueError):
        apply_sell(pf, Market.US, "NVDA", Decimal("10.0001"), Decimal("100"))
    with pytest.raises(ValueError):
        apply_sell(pf, Market.US, "AAPL", Decimal("1"), Decimal("100"))

    # Original holding completely unchanged
    holding = pf.find(Market.US, "NVDA")
    assert holding is not None
    assert holding.shares == Decimal("10")
    assert holding.total_cost == Decimal("1000")


@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_risk_rejects_non_finite_decimals(bad: Decimal) -> None:
    pf = PortfolioConfig()
    pf, holding = apply_buy(pf, Market.US, "NVDA", Decimal("10"), Decimal("100"))
    cfg = RiskConfig()

    with pytest.raises(ValueError, match="finite"):
        apply_buy(pf, Market.US, "NVDA", bad, Decimal("100"))
    with pytest.raises(ValueError, match="finite"):
        apply_buy(pf, Market.US, "NVDA", Decimal("1"), Decimal("100"), fee=bad)
    with pytest.raises(ValueError, match="finite"):
        apply_sell(pf, Market.US, "NVDA", Decimal("1"), bad)
    with pytest.raises(ValueError, match="finite"):
        evaluate_position_risk(holding, bad, Decimal("1000"), cfg)
    with pytest.raises(ValueError, match="finite"):
        evaluate_position_risk(holding, Decimal("100"), bad, cfg)


def test_evaluate_position_risk_flags_and_guardrail_override() -> None:
    holding = HoldingPosition(
        market=Market.US,
        symbol="NVDA",
        shares=Decimal("10"),
        avg_cost=Decimal("100"),
        total_cost=Decimal("1000"),
        peak_price=Decimal("120"),
    )
    risk_cfg = RiskConfig()

    # Current price 90 => -10% vs avg_cost (breaches -8% stop loss)
    # and -25% vs peak 120 (breaches -6% trailing stop), weight 900/2000 = 0.45 (> 0.25 overweight)
    assessment = evaluate_position_risk(
        holding=holding,
        current_price=Decimal("90"),
        total_market_value=Decimal("2000"),
        risk_config=risk_cfg,
    )
    assert assessment.unrealized_pnl == Decimal("-100")
    assert assessment.unrealized_pnl_pct == Decimal("-0.1")
    assert assessment.position_weight == Decimal("0.45")
    assert RiskFlag.STOP_LOSS_BREACHED in assessment.flags
    assert RiskFlag.TRAILING_STOP_HIT in assessment.flags
    assert RiskFlag.OVERWEIGHT in assessment.flags
    assert assessment.forbid_add is True

    action, reason = enforce_risk_guardrail("ADD", assessment)
    assert action == "STOP_LOSS"
    assert reason is not None

    # Healthy position: price 105, weight 0.20, peak 105 => no flags
    healthy = evaluate_position_risk(
        holding=HoldingPosition(
            market=Market.US,
            symbol="NVDA",
            shares=Decimal("10"),
            avg_cost=Decimal("100"),
            total_cost=Decimal("1000"),
            peak_price=Decimal("100"),
        ),
        current_price=Decimal("105"),
        total_market_value=Decimal("5250"),
        risk_config=risk_cfg,
    )
    assert healthy.flags == []
    assert healthy.forbid_add is False
    assert healthy.peak_price == Decimal("105")
    assert enforce_risk_guardrail("ADD", healthy) == ("ADD", None)


class PortfolioLedgerMachine(RuleBasedStateMachine):
    """Stateful property checker verifying moving weighted average cost and long-only invariants."""

    def __init__(self) -> None:
        super().__init__()
        self.portfolio = PortfolioConfig()
        self.cash_in = Decimal("0")
        self.cash_out = Decimal("0")
        self.realized_pnl = Decimal("0")

    @rule(
        shares=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("500"), places=2),
        price=st.decimals(min_value=Decimal("1"), max_value=Decimal("2000"), places=2),
        fee=st.decimals(min_value=Decimal("0"), max_value=Decimal("50"), places=2),
    )
    def buy_valid(self, shares: Decimal, price: Decimal, fee: Decimal) -> None:
        prev = self.portfolio.find(Market.US, "AAPL")
        prev_shares = prev.shares if prev else Decimal("0")
        prev_cost = prev.total_cost if prev else Decimal("0")

        self.portfolio, updated = apply_buy(self.portfolio, Market.US, "AAPL", shares, price, fee)
        self.cash_in += shares * price + fee

        assert updated.shares == prev_shares + shares
        assert updated.total_cost == prev_cost + shares * price + fee
        assert updated.avg_cost == updated.total_cost / updated.shares

    @rule(
        fraction=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("1.00"), places=2),
        price=st.decimals(min_value=Decimal("1"), max_value=Decimal("2000"), places=2),
        fee=st.decimals(min_value=Decimal("0"), max_value=Decimal("50"), places=2),
    )
    def sell_valid(self, fraction: Decimal, price: Decimal, fee: Decimal) -> None:
        prev = self.portfolio.find(Market.US, "AAPL")
        if prev is None:
            return
        sell_shares = prev.shares if fraction == Decimal("1.00") else (prev.shares * fraction)
        if sell_shares <= Decimal("0"):
            return

        self.portfolio, res = apply_sell(self.portfolio, Market.US, "AAPL", sell_shares, price, fee)
        self.cash_out += sell_shares * price - fee
        self.realized_pnl += res.realized_pnl

        if sell_shares == prev.shares:
            assert res.holding is None
            assert self.portfolio.find(Market.US, "AAPL") is None
        else:
            assert res.holding is not None
            assert res.holding.shares == prev.shares - sell_shares

    @rule(
        extra=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("100"), places=2),
        price=st.decimals(min_value=Decimal("1"), max_value=Decimal("500"), places=2),
    )
    def sell_oversell_refused(self, extra: Decimal, price: Decimal) -> None:
        prev = self.portfolio.find(Market.US, "AAPL")
        oversell_qty = (prev.shares if prev else Decimal("0")) + extra
        snapshot = self.portfolio.model_dump()
        with pytest.raises(ValueError):
            apply_sell(self.portfolio, Market.US, "AAPL", oversell_qty, price)
        assert self.portfolio.model_dump() == snapshot

    @invariant()
    def conservation_of_cost_and_non_negative_shares(self) -> None:
        holding = self.portfolio.find(Market.US, "AAPL")
        remaining_cost = holding.total_cost if holding else Decimal("0")
        if holding is not None:
            assert holding.shares > Decimal("0")
            assert holding.total_cost >= Decimal("0")
            assert holding.avg_cost >= Decimal("0")
        # Accounting identity: realized_pnl == cash_out - (cash_in - remaining_cost)
        diff = abs(self.realized_pnl - (self.cash_out - (self.cash_in - remaining_cost)))
        assert diff <= Decimal("1e-20")


TestPortfolioLedgerProperties = PortfolioLedgerMachine.TestCase
TestPortfolioLedgerProperties.settings = settings(max_examples=80, stateful_step_count=20)


@given(
    avg_cost=st.decimals(min_value=Decimal("1"), max_value=Decimal("5000"), places=2),
    price_ratio=st.decimals(min_value=Decimal("0.50"), max_value=Decimal("1.50"), places=3),
)
@settings(max_examples=80)
def test_risk_stop_loss_flag_matches_exact_threshold(
    avg_cost: Decimal, price_ratio: Decimal
) -> None:
    holding = HoldingPosition(
        market=Market.TW,
        symbol="2330",
        shares=Decimal("1000"),
        avg_cost=avg_cost,
        total_cost=avg_cost * Decimal("1000"),
    )
    current_price = avg_cost * price_ratio
    cfg = RiskConfig()
    assessment = evaluate_position_risk(
        holding=holding,
        current_price=current_price,
        total_market_value=current_price * Decimal("10000"),
        risk_config=cfg,
    )
    expected_breach = (current_price - avg_cost) / avg_cost <= cfg.defaults.stop_loss_pct
    assert (RiskFlag.STOP_LOSS_BREACHED in assessment.flags) is expected_breach
    if expected_breach:
        assert assessment.forbid_add is True
        action, _ = enforce_risk_guardrail("ADD", assessment)
        assert action != "ADD"

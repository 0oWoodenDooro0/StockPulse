"""Ticket #29: cross-day swing position persistence + `stockcli position` CLI."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from typer.testing import CliRunner

from stockpulse.cli import app
from stockpulse.journal import IntradayJournal, JournalTradeRecord
from stockpulse.market.models import TradeSide
from stockpulse.risk.swing import (
    OpenSwingPosition,
    PortfolioRiskState,
    SwingRiskEngine,
)

runner = CliRunner()


def _position(
    symbol: str = "2330",
    entry_date: date = date(2025, 1, 6),
    entry_price: Decimal = Decimal("100"),
    stop_price: Decimal = Decimal("99.5"),
    shares: int = 300,
    risk_amount: Decimal = Decimal("879"),
) -> OpenSwingPosition:
    return OpenSwingPosition(
        symbol=symbol,
        entry_date=entry_date,
        entry_price=entry_price,
        stop_price=stop_price,
        shares=shares,
        cost_basis=entry_price * Decimal(shares) + Decimal("20"),
        risk_amount=risk_amount,
        target_price=Decimal("110"),
    )


def _state(
    *,
    starting_equity: Decimal = Decimal("100000"),
    equity: Decimal = Decimal("99000"),
    high_water_mark: Decimal = Decimal("100000"),
    realized_pnl: Decimal = Decimal("-1000"),
    trades_closed: int = 2,
    halted: bool = False,
    halt_reason: str | None = None,
) -> PortfolioRiskState:
    return PortfolioRiskState(
        starting_equity=starting_equity,
        equity=equity,
        high_water_mark=high_water_mark,
        realized_pnl=realized_pnl,
        trades_closed=trades_closed,
        halted=halted,
        halt_reason=halt_reason,
    )


# ---------------------------------------------------------------------------
# Journal persistence (open_positions / portfolio_state)
# ---------------------------------------------------------------------------


def test_position_roundtrip_uses_exact_decimal_text(tmp_path: Path) -> None:
    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_open_position(_position())
        loaded = journal.get_open_position("2330")
        assert loaded is not None
        assert loaded == _position()
        # Exact text-encoded Decimal round trip (no float drift).
        assert isinstance(loaded.entry_price, Decimal)
        assert str(loaded.entry_price) == "100"
        assert str(loaded.cost_basis) == str(_position().cost_basis)
        assert loaded.target_price == Decimal("110")
        assert loaded.t0_stop_breached is False


def test_position_upsert_overwrites_and_delete_reports_presence(tmp_path: Path) -> None:
    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_open_position(_position())
        journal.upsert_open_position(
            _position(stop_price=Decimal("99"), risk_amount=Decimal("1500"))
        )
        loaded = journal.get_open_position("2330")
        assert loaded is not None
        assert loaded.stop_price == Decimal("99")
        assert loaded.risk_amount == Decimal("1500")

        assert journal.delete_open_position("2330") is True
        assert journal.delete_open_position("2330") is False
        assert journal.get_open_position("2330") is None


def test_list_open_positions_ordered_by_entry_date(tmp_path: Path) -> None:
    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_open_position(_position(symbol="2317", entry_date=date(2025, 1, 7)))
        journal.upsert_open_position(_position(symbol="2330", entry_date=date(2025, 1, 6)))
        journal.upsert_open_position(_position(symbol="2454", entry_date=date(2025, 1, 6)))
        symbols = [p.symbol for p in journal.list_open_positions()]
        assert symbols == ["2330", "2454", "2317"]


def test_portfolio_state_roundtrip_hydrates_open_positions(tmp_path: Path) -> None:
    with IntradayJournal(tmp_path / "journal.db") as journal:
        assert journal.get_portfolio_state() is None

        journal.upsert_open_position(_position())
        journal.upsert_portfolio_state(
            _state(halted=True, halt_reason="PORTFOLIO_DRAWDOWN_HALT")
        )
        loaded = journal.get_portfolio_state()
        assert loaded is not None
        assert loaded.starting_equity == Decimal("100000")
        assert loaded.equity == Decimal("99000")
        assert loaded.high_water_mark == Decimal("100000")
        assert loaded.realized_pnl == Decimal("-1000")
        assert loaded.trades_closed == 2
        assert loaded.halted is True
        assert loaded.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"
        assert loaded.risk_pct == Decimal("0.01")
        assert loaded.max_positions == 3
        assert loaded.max_drawdown_pct == Decimal("0.06")
        # open_positions table hydrated so SwingRiskEngine.from_state works.
        assert list(loaded.open_positions) == ["2330"]

        engine = SwingRiskEngine.from_state(loaded)
        assert engine.state.halted is True
        assert engine.open_cost_basis == _position().cost_basis


def test_portfolio_state_mode_scoping(tmp_path: Path) -> None:
    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_portfolio_state(_state(), mode="swing")
        assert journal.get_portfolio_state(mode="swing") is not None
        assert journal.get_portfolio_state(mode="other") is None


def test_existing_tables_untouched(tmp_path: Path) -> None:
    # Additive migration only: a journal created before the new tables still works,
    # and new tables are created idempotently alongside existing ones.
    db_path = tmp_path / "journal.db"
    with IntradayJournal(db_path) as journal:
        record = JournalTradeRecord(
            trade_date=date(2025, 1, 6),
            symbol="2330",
            side=TradeSide.LONG,
            mode="SWING_LIVE",
            entry_time="2025-01-06T09:10:00",
            exit_time="2025-01-06T10:00:00",
            entry_price=Decimal("100"),
            exit_price=Decimal("102"),
            stop_price=Decimal("99.5"),
            shares=1000,
            gross_pnl=Decimal("2000"),
            fees_and_tax=Decimal("387"),
            net_pnl=Decimal("1613"),
            exit_reason="MANUAL_CLOSE",
        )
        journal.record_trade(record)
    # Re-opening (schema migration is additive & idempotent) preserves data.
    with IntradayJournal(db_path) as journal:
        trades = journal.list_trades(mode="SWING_LIVE")
        assert len(trades) == 1
        assert journal.list_open_positions() == []


def test_journal_transaction_rolls_back_all_tables_on_error(tmp_path: Path) -> None:
    db_path = tmp_path / "journal.db"
    with IntradayJournal(db_path) as journal:
        with pytest.raises(RuntimeError, match="simulated crash"), journal.transaction():
            journal.upsert_open_position(_position())
            journal.upsert_portfolio_state(_state(), mode="swing")
            raise RuntimeError("simulated crash")

        assert journal.list_open_positions() == []
        assert journal.get_portfolio_state(mode="swing") is None


# ---------------------------------------------------------------------------
# CLI: stockcli position ...
# ---------------------------------------------------------------------------


@pytest.fixture()
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STOCKPULSE_ACCOUNT_EQUITY", "100000")


def _journal(tmp_path: Path) -> IntradayJournal:
    return IntradayJournal(tmp_path / "journal.db")


def test_position_list_empty(cli_env: None, tmp_path: Path) -> None:
    result = runner.invoke(app, ["position", "list"])
    assert result.exit_code == 0, result.output
    assert "No open swing positions" in result.output
    assert "Equity" in result.output


def test_position_open_persists_position_and_state(
    cli_env: None, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "position",
            "open",
            "2330",
            "--shares",
            "300",
            "--entry",
            "100",
            "--stop",
            "99.5",
            "--entry-date",
            "2025-01-06",
            "--target",
            "110",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2330" in result.output
    assert "BE " in result.output

    with _journal(tmp_path) as journal:
        pos = journal.get_open_position("2330")
        assert pos is not None
        assert pos.shares == 300
        assert pos.entry_date == date(2025, 1, 6)
        # cost_basis = 300 * 100 + ceil(30000 * 0.001425 * 0.28) = 30000 + 12
        assert pos.cost_basis == Decimal("30012")
        state = journal.get_portfolio_state()
        assert state is not None
        assert state.equity == Decimal("100000")
        assert list(state.open_positions) == ["2330"]

    listed = runner.invoke(app, ["position", "list"])
    assert listed.exit_code == 0, listed.output
    assert "2330" in listed.output
    assert "30012" in listed.output


def test_position_open_validates_inputs(cli_env: None) -> None:
    base = ["position", "open", "2330", "--shares", "300", "--entry", "100", "--stop", "99.5"]

    bad_symbol = runner.invoke(app, base[:2] + ["!!bad", *base[3:]])
    assert bad_symbol.exit_code == 1
    assert "Error" in bad_symbol.output

    stop_above = runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "300", "--entry", "100", "--stop", "101"],
    )
    assert stop_above.exit_code == 1
    assert "stop" in stop_above.output.lower()

    bad_tick = runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "300", "--entry", "100.03", "--stop", "99"],
    )
    assert bad_tick.exit_code == 1
    assert "tick" in bad_tick.output.lower()

    non_numeric = runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "300", "--entry", "abc", "--stop", "99"],
    )
    assert non_numeric.exit_code == 1


def test_position_open_enforces_risk_constraints(cli_env: None, tmp_path: Path) -> None:
    # Duplicate symbol.
    runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "300", "--entry", "100", "--stop", "99.5"],
    )
    dup = runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "300", "--entry", "100", "--stop", "99"],
    )
    assert dup.exit_code == 1
    assert "DUPLICATE" in dup.output.upper()

    # Max positions reached (default 3).
    runner.invoke(
        app,
        ["position", "open", "2317", "--shares", "100", "--entry", "100", "--stop", "99"],
    )
    runner.invoke(
        app,
        ["position", "open", "2454", "--shares", "100", "--entry", "100", "--stop", "99"],
    )
    over = runner.invoke(
        app,
        ["position", "open", "2308", "--shares", "100", "--entry", "100", "--stop", "99"],
    )
    assert over.exit_code == 1
    assert "MAX_POSITIONS" in over.output.upper()


def test_position_open_rejects_when_halted(cli_env: None, tmp_path: Path) -> None:
    with _journal(tmp_path) as journal:
        journal.upsert_portfolio_state(
            _state(halted=True, halt_reason="PORTFOLIO_DRAWDOWN_HALT")
        )
    result = runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "300", "--entry", "100", "--stop", "99.5"],
    )
    assert result.exit_code == 1
    assert "PORTFOLIO_DRAWDOWN_HALT" in result.output


def test_position_open_checks_cash_buying_power(cli_env: None, tmp_path: Path) -> None:
    # Equity 100,000 -> 1,100 shares * 100 + commission exceeds available cash.
    result = runner.invoke(
        app,
        ["position", "open", "2330", "--shares", "1100", "--entry", "100", "--stop", "99.5"],
    )
    assert result.exit_code == 1
    assert "CASH" in result.output.upper() or "INSUFFICIENT" in result.output.upper()


def test_position_close_records_trade_and_updates_state(cli_env: None, tmp_path: Path) -> None:
    runner.invoke(
        app,
        [
            "position",
            "open",
            "2330",
            "--shares",
            "900",
            "--entry",
            "100",
            "--stop",
            "99",
            "--entry-date",
            "2025-01-06",
        ],
    )
    result = runner.invoke(
        app,
        [
            "position",
            "close",
            "2330",
            "--exit",
            "102",
            "--exit-date",
            "2025-01-07",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "1451" in result.output  # net PnL (gross 1800 - fees/tax 349)

    with _journal(tmp_path) as journal:
        assert journal.get_open_position("2330") is None
        trades = journal.list_trades(mode="SWING_LIVE")
        assert len(trades) == 1
        trade = trades[0]
        assert trade.trade_date == date(2025, 1, 7)
        assert trade.gross_pnl == Decimal("1800")
        # fees: buy 36 + sell 37 + 0.30% sell tax 276 = 349
        assert trade.fees_and_tax == Decimal("349")
        assert trade.net_pnl == Decimal("1451")
        assert trade.exit_reason == "MANUAL_CLOSE"
        state = journal.get_portfolio_state()
        assert state is not None
        assert state.realized_pnl == Decimal("1451")
        assert state.equity == Decimal("101451")
        assert state.high_water_mark == Decimal("101451")
        assert state.trades_closed == 1


def test_position_close_enforces_t_plus_1_without_mutating_db(
    cli_env: None, tmp_path: Path
) -> None:
    runner.invoke(
        app,
        [
            "position",
            "open",
            "2330",
            "--shares",
            "300",
            "--entry",
            "100",
            "--stop",
            "99.5",
            "--entry-date",
            "2025-01-06",
        ],
    )
    result = runner.invoke(
        app,
        ["position", "close", "2330", "--exit", "102", "--exit-date", "2025-01-06"],
    )
    assert result.exit_code == 1
    assert "T0_SELL_FORBIDDEN" in result.output

    with _journal(tmp_path) as journal:
        assert journal.get_open_position("2330") is not None
        assert journal.list_trades(mode="SWING_LIVE") == []
        state = journal.get_portfolio_state()
        assert state is not None
        assert state.trades_closed == 0


def test_position_close_validates_exit_price(cli_env: None) -> None:
    result = runner.invoke(
        app,
        ["position", "close", "2330", "--exit", "100.03"],
    )
    assert result.exit_code == 1

    missing = runner.invoke(app, ["position", "close", "9999", "--exit", "100"])
    assert missing.exit_code == 1


def test_position_close_triggers_drawdown_halt_and_reset(
    cli_env: None, tmp_path: Path
) -> None:
    runner.invoke(
        app,
        [
            "position",
            "open",
            "2330",
            "--shares",
            "1000",
            "--entry",
            "50",
            "--stop",
            "49",
            "--entry-date",
            "2025-01-06",
        ],
    )
    closed = runner.invoke(
        app,
        ["position", "close", "2330", "--exit", "44", "--exit-date", "2025-01-07"],
    )
    assert closed.exit_code == 0, closed.output
    # gross -6000, fees ~ (20 + 18 + 132) -> net -6170 >= 6% of 100,000 HWM.
    assert "PORTFOLIO_DRAWDOWN_HALT" in closed.output

    with _journal(tmp_path) as journal:
        state = journal.get_portfolio_state()
        assert state is not None
        assert state.halted is True
        assert state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"

    # Entries blocked while halted.
    blocked = runner.invoke(
        app,
        ["position", "open", "2317", "--shares", "100", "--entry", "100", "--stop", "99"],
    )
    assert blocked.exit_code == 1

    reset = runner.invoke(app, ["position", "reset-halt"])
    assert reset.exit_code == 0, reset.output
    with _journal(tmp_path) as journal:
        state = journal.get_portfolio_state()
        assert state is not None
        assert state.halted is False
        assert state.halt_reason is None
        assert state.high_water_mark == state.equity

    allowed = runner.invoke(
        app,
        ["position", "open", "2317", "--shares", "100", "--entry", "100", "--stop", "99"],
    )
    assert allowed.exit_code == 0, allowed.output
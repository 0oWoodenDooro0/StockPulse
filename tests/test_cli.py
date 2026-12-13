from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from stockpulse.cli import app

runner = CliRunner()


def test_cli_init_watchlist_and_portfolio_end_to_end(tmp_path: Path) -> None:
    env = {"STOCKPULSE_WORKSPACE_ROOT": str(tmp_path)}

    res = runner.invoke(app, ["init"], env=env)
    assert res.exit_code == 0
    assert (tmp_path / "config/watchlist.yaml").is_file()
    assert (tmp_path / "config/portfolio.yaml").is_file()
    assert (tmp_path / "config/risk.yaml").is_file()

    # Add & remove watchlist ticker
    res = runner.invoke(
        app, ["watchlist", "add", "TW", "2454", "--name", "聯發科", "--exchange", "TWSE"], env=env
    )
    assert res.exit_code == 0
    res = runner.invoke(app, ["watchlist", "list"], env=env)
    assert res.exit_code == 0
    assert "2454" in res.stdout

    res = runner.invoke(app, ["watchlist", "remove", "TW", "2454"], env=env)
    assert res.exit_code == 0

    # Record buy & partial sell, verify oversell fails cleanly
    res = runner.invoke(
        app,
        ["portfolio", "buy", "US", "AAPL", "10", "200.50", "--fee", "1.00", "--name", "Apple"],
        env=env,
    )
    assert res.exit_code == 0

    res = runner.invoke(app, ["portfolio", "show"], env=env)
    assert res.exit_code == 0
    assert "AAPL" in res.stdout
    assert "200.6" in res.stdout

    # Oversell rejected
    res = runner.invoke(app, ["portfolio", "sell", "US", "AAPL", "20", "210"], env=env)
    assert res.exit_code != 0
    assert "Oversell" in res.output

    # Valid partial sell succeeds
    res = runner.invoke(app, ["portfolio", "sell", "US", "AAPL", "4", "220.60"], env=env)
    assert res.exit_code == 0
    assert "80" in res.stdout


def test_cli_market_status_for_known_trading_day_and_holiday() -> None:
    res = runner.invoke(app, ["market", "status", "--date", "2026-07-08"])
    assert res.exit_code == 0
    assert "10:00" in res.stdout
    assert "22:30" in res.stdout

    res_hol = runner.invoke(app, ["market", "status", "--date", "2026-01-01"])
    assert res_hol.exit_code == 0
    assert "CLOSED" in res_hol.stdout


def test_cli_rejects_non_finite_decimals(tmp_path: Path) -> None:
    env = {"STOCKPULSE_WORKSPACE_ROOT": str(tmp_path)}
    runner.invoke(app, ["init"], env=env)

    for bad in ("NaN", "Infinity", "-Infinity"):
        res = runner.invoke(
            app, ["portfolio", "buy", "--", "US", "AAPL", bad, "100"], env=env
        )
        assert res.exit_code != 0
        assert "finite" in res.output

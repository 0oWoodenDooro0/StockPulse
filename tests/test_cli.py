from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from stockpulse.cli import app
from stockpulse.config import Market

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


def test_cli_train_dry_run_and_report_and_run_holiday(tmp_path: Path) -> None:
    env = {"STOCKPULSE_WORKSPACE_ROOT": str(tmp_path)}
    runner.invoke(app, ["init"], env=env)

    # stockcli train --dry-run plans colab commands cleanly and redacts secrets
    res_train = runner.invoke(
        app,
        ["train", "--market", "tw", "--gpu", "L4", "--dry-run"],
        env={**env, "STOCKPULSE_FINMIND_TOKEN": "super-secret-token-value"},
    )
    assert res_train.exit_code == 0
    assert "colab new" in res_train.stdout
    assert "colab stop" in res_train.stdout
    assert "FINMIND_TOKEN=***" in res_train.stdout
    assert "super-secret-token-value" not in res_train.stdout

    # Invalid GPU rejected
    res_bad_gpu = runner.invoke(
        app, ["train", "--market", "us", "--gpu", "RTX9999", "--dry-run"], env=env
    )
    assert res_bad_gpu.exit_code != 0

    # stockcli run on holiday skips cleanly
    res_run = runner.invoke(
        app, ["run", "--market", "us", "--date", "2026-01-01", "--dry-run"], env=env
    )
    assert res_run.exit_code == 0
    assert "closed" in res_run.stdout.lower() or "skipped" in res_run.stdout.lower()

    # stockcli report on empty journal reports insufficient data cleanly
    res_report = runner.invoke(
        app, ["report", "--market", "tw", "--date", "2026-07-10"], env=env
    )
    assert res_report.exit_code == 0
    assert "TW" in res_report.stdout


def test_cli_train_colab_non_dry_run_promotes_and_updates_active_version(
    monkeypatch, tmp_path: Path
) -> None:
    import json
    from datetime import UTC, datetime

    import stockpulse.cli as cli_mod
    from stockpulse.config import Market
    from stockpulse.training.artifacts import REQUIRED_ARTIFACT_FILES, ArtifactStore
    from stockpulse.training.colab_runner import ColabRunResult

    env = {
        "STOCKPULSE_WORKSPACE_ROOT": str(tmp_path),
        "STOCKPULSE_FINMIND_TOKEN": "tok_secret_123",
    }
    runner.invoke(app, ["init"], env=env)

    captured_kwargs: dict[str, object] = {}

    class MockColabRunner:
        def run(self, **kwargs) -> ColabRunResult:
            captured_kwargs.update(kwargs)
            out_dir = Path(kwargs["output_dir"])
            ver = kwargs["version"] or "v_colab_test"
            bundle_dir = out_dir / "artifacts" / "tw" / ver
            bundle_dir.mkdir(parents=True, exist_ok=True)
            report_payload = {
                "market": "TW",
                "version": ver,
                "created_at": datetime.now(UTC).isoformat(),
                "n_folds": 3,
                "n_samples": 120,
                "oos_ic_5d": 0.08,
                "oos_brier_1d": 0.21,
                "oos_brier_5d": 0.20,
                "oos_accuracy_1d": 0.56,
                "oos_accuracy_5d": 0.58,
                "oos_auc_5d": 0.62,
                "fold_metrics": [],
                "promoted": False,
                "rejection_reasons": [],
            }
            for fname in REQUIRED_ARTIFACT_FILES:
                content = (
                    json.dumps(report_payload).encode("utf-8")
                    if fname == "walkforward_report.json"
                    else b"dummy-artifact"
                )
                (bundle_dir / fname).write_bytes(content)
            return ColabRunResult(
                session_name="stockpulse-tw-v_colab_test",
                gpu=str(kwargs["gpu"]),
                market=Market.TW,
                version=ver,
                commands=[],
                downloaded_files=[str(bundle_dir / f) for f in REQUIRED_ARTIFACT_FILES],
                dry_run=False,
                local_artifact_dir=bundle_dir,
            )

    monkeypatch.setattr(cli_mod, "ColabTrainingRunner", MockColabRunner)

    res = runner.invoke(
        app,
        ["train", "--market", "tw", "--gpu", "L4", "--version", "v_colab_test"],
        env=env,
    )
    assert res.exit_code == 0, res.output
    assert captured_kwargs["output_dir"] == tmp_path
    assert captured_kwargs["env"] == {"FINMIND_TOKEN": "tok_secret_123"}
    assert "PROMOTED" in res.stdout

    from stockpulse.storage import LocalStorage

    store = ArtifactStore(LocalStorage(tmp_path))
    active = store.read_active_version(Market.TW)
    assert active is not None
    assert active.version == "v_colab_test"
    assert active.metrics["oos_ic_5d"] == 0.08

    # Verify --val-dates forwards to ColabTrainingRunner and rejects values < 5
    res_val40 = runner.invoke(
        app,
        ["train", "--market", "us", "--gpu", "L4", "--val-dates", "40", "--dry-run"],
        env=env,
    )
    assert res_val40.exit_code == 0, res_val40.output
    assert captured_kwargs["val_dates"] == 40

    res_bad = runner.invoke(
        app,
        ["train", "--market", "us", "--val-dates", "3", "--dry-run"],
        env=env,
    )
    assert res_bad.exit_code != 0

    # Verify STOCKPULSE_COLAB_AUTH env var and --colab-auth CLI override
    res_adc_env = runner.invoke(
        app,
        ["train", "--market", "us", "--gpu", "L4", "--dry-run"],
        env={**env, "STOCKPULSE_COLAB_AUTH": "adc"},
    )
    assert res_adc_env.exit_code == 0, res_adc_env.output
    assert captured_kwargs["auth"] == "adc"

    res_oauth_override = runner.invoke(
        app,
        ["train", "--market", "us", "--gpu", "L4", "--colab-auth", "oauth2", "--dry-run"],
        env={**env, "STOCKPULSE_COLAB_AUTH": "adc"},
    )
    assert res_oauth_override.exit_code == 0, res_oauth_override.output
    assert captured_kwargs["auth"] == "oauth2"

    res_bad_auth = runner.invoke(
        app,
        ["train", "--market", "us", "--colab-auth", "invalid", "--dry-run"],
        env=env,
    )
    assert res_bad_auth.exit_code != 0


def test_cli_train_local_us_fetches_auxiliary_bars_and_tw_skips_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import date
    from types import SimpleNamespace

    import pandas as pd

    from stockpulse import cli as cli_mod

    env = {"STOCKPULSE_WORKSPACE_ROOT": str(tmp_path)}
    assert runner.invoke(app, ["init"], env=env).exit_code == 0

    fetched_symbols: list[str] = []
    captured_kwargs: dict[str, object] = {}

    def _bar_df(close: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": [date(2026, 7, 8)],
                "open": [close],
                "high": [close + 1.0],
                "low": [close - 1.0],
                "close": [close],
                "volume": [1000.0],
            }
        )

    class _DummyProvider:
        def fetch_daily_history(
            self, symbol: str, start: date, end: date, exchange: str = ""
        ) -> pd.DataFrame:
            fetched_symbols.append(symbol)
            if symbol == "^TNX":
                raise RuntimeError("tnx unavailable")
            return _bar_df(100.0)

        def fetch_intraday_snapshot(
            self, symbol: str, exchange: str = "", expected_date: date | None = None
        ) -> object:
            raise NotImplementedError

    class _CapturingTrainer:
        def __init__(self, *, storage: object, config: object) -> None:
            pass

        def train_from_panel(self, **kwargs: object) -> object:
            captured_kwargs.clear()
            captured_kwargs.update(kwargs)
            return SimpleNamespace(
                promoted=True,
                version="v_local",
                report=SimpleNamespace(oos_ic_5d=0.05, oos_brier_5d=0.22, oos_accuracy_5d=0.55),
                rejection_reasons=[],
            )

    monkeypatch.setattr(
        cli_mod, "build_market_provider", lambda mkt, cfg, storage: _DummyProvider()
    )
    monkeypatch.setattr(
        cli_mod,
        "build_training_universe",
        lambda mkt, watchlist=None: ["NVDA", "GOOGL"] if mkt is Market.US else ["2330"],
    )
    monkeypatch.setattr(cli_mod, "EnsembleTrainer", _CapturingTrainer)

    res_us = runner.invoke(
        app, ["train", "--market", "us", "--local", "--version", "v_local"], env=env
    )
    assert res_us.exit_code == 0, res_us.output
    assert {"^VIX", "^TNX", "XLK", "XLC"}.issubset(set(fetched_symbols))
    assert captured_kwargs["vix_bars"] is not None
    assert captured_kwargs["tnx_bars"] is None
    sector_map = captured_kwargs["sector_bars_by_etf"]
    assert isinstance(sector_map, dict)
    assert set(sector_map.keys()) == {"XLK", "XLC"}

    fetched_symbols.clear()
    res_tw = runner.invoke(
        app, ["train", "--market", "tw", "--local", "--version", "v_local_tw"], env=env
    )
    assert res_tw.exit_code == 0, res_tw.output
    assert "^VIX" not in fetched_symbols
    assert "^TNX" not in fetched_symbols
    assert captured_kwargs["vix_bars"] is None
    assert captured_kwargs["tnx_bars"] is None
    assert captured_kwargs["sector_bars_by_etf"] is None


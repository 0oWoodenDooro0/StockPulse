from __future__ import annotations

import re
import subprocess
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from stockpulse.config import AppSettings, StrategyMode, normalize_tw_symbol
from stockpulse.market import (
    TAIPEI_TZ,
    AggressorSide,
    CandleBar,
    OrderflowMode,
    SessionPhase,
    TickerMeta,
    TradePrint,
    TradeSide,
    TWSessionCalendar,
    daily_price_limits,
    is_valid_tick,
    round_to_tick,
    step_ticks,
    tick_size_for,
)


class TestAppSettings:
    def test_no_yaml_config_files_exist(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        allowed_infra_yaml = {repo_root / "docker-compose.yml"}
        git_proc = subprocess.run(
            ["git", "ls-files", "-z", "*.yml", "*.yaml", "**/*.yml", "**/*.yaml"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if git_proc.returncode == 0:
            candidates = [
                repo_root / rel for rel in git_proc.stdout.split("\0") if rel
            ]
        else:
            candidates = list(repo_root.rglob("*.y*ml"))
        yaml_files = [
            p
            for p in candidates
            if ".github" not in p.parts
            and ".venv" not in p.parts
            and p not in allowed_infra_yaml
        ]
        assert yaml_files == []

    def test_deployment_configs_target_trading_day_supervisor(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
        unit = (
            repo_root / "deploy" / "systemd" / "stockpulse-tw-watch.service"
        ).read_text(encoding="utf-8")
        assert 'ENTRYPOINT ["stockcli"]' in dockerfile
        assert 'CMD ["serve"]' in dockerfile
        assert "restart: unless-stopped" in compose
        assert "Asia/Taipei" in compose
        assert "stockcli serve" in unit

    def test_env_example_keys_match_app_settings(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env_example = repo_root / ".env.example"
        assert env_example.exists()
        documented_fields: set[str] = set()
        for raw_line in env_example.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key = line.split("=", 1)[0].strip()
            assert key.startswith("STOCKPULSE_"), f"Unexpected non-prefixed env key: {key!r}"
            documented_fields.add(key.removeprefix("STOCKPULSE_").lower())
        assert documented_fields == set(AppSettings.model_fields.keys())

    def test_defaults_and_symbol_normalization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("STOCKPULSE_SYMBOLS", raising=False)
        monkeypatch.delenv("STOCKPULSE_CANDIDATE_SYMBOLS", raising=False)
        monkeypatch.delenv("STOCKPULSE_ACCOUNT_EQUITY", raising=False)
        monkeypatch.delenv("STOCKPULSE_STRATEGY_MODE", raising=False)
        monkeypatch.delenv("STOCKPULSE_ALLOW_SHORT", raising=False)
        monkeypatch.delenv("STOCKPULSE_ALLOW_ODD_LOT", raising=False)
        monkeypatch.delenv("STOCKPULSE_INTRADAY_RISK_PCT", raising=False)
        monkeypatch.delenv("STOCKPULSE_INTRADAY_DAILY_MAX_LOSS_PCT", raising=False)
        monkeypatch.delenv("STOCKPULSE_ENFORCE_CASH_CAP", raising=False)
        monkeypatch.delenv("STOCKPULSE_AUTO_SELECT_SYMBOLS", raising=False)
        defaults = AppSettings(_env_file=None)
        assert defaults.strategy_mode is StrategyMode.INTRADAY
        assert defaults.symbol_list == ["2303", "2609", "2337", "2618", "2356"]
        assert len(defaults.candidate_symbol_list) >= 10
        assert "2303" in defaults.candidate_symbol_list
        assert defaults.account_equity == Decimal("100000")
        assert defaults.allow_short is True
        assert defaults.allow_odd_lot is False
        assert defaults.intraday_risk_pct == Decimal("0.01")
        assert defaults.intraday_daily_max_loss_pct == Decimal("0.02")
        assert defaults.enforce_cash_cap is True
        assert defaults.auto_select_symbols is True
        assert defaults.odd_lot_min_commission == Decimal("1")
        assert defaults.swing_risk_pct == Decimal("0.01")
        assert defaults.swing_max_positions == 3
        assert defaults.swing_max_drawdown_pct == Decimal("0.06")
        assert defaults.swing_profile_days == 5
        assert defaults.fugle_ws_max_symbols == 5
        assert defaults.fugle_rest_rpm == 50
        assert defaults.pre_market_lead_minutes == 10
        assert defaults.post_close_grace_minutes == 1

        monkeypatch.setenv("STOCKPULSE_STRATEGY_MODE", "swing")
        monkeypatch.setenv("STOCKPULSE_SYMBOLS", " 2330, 2317 , 2330, 00631l ")
        monkeypatch.setenv("STOCKPULSE_ACCOUNT_EQUITY", "2500000")
        cfg = AppSettings(_env_file=None)
        assert cfg.strategy_mode is StrategyMode.SWING
        assert cfg.allow_odd_lot is True
        assert cfg.symbol_list == ["2330", "2317", "00631L"]
        assert cfg.account_equity == Decimal("2500000")

        # Explicit STOCKPULSE_ALLOW_ODD_LOT=false still overrides swing's odd-lot default.
        monkeypatch.setenv("STOCKPULSE_ALLOW_ODD_LOT", "false")
        cfg_board_swing = AppSettings(_env_file=None)
        assert cfg_board_swing.strategy_mode is StrategyMode.SWING
        assert cfg_board_swing.allow_odd_lot is False

    @pytest.mark.parametrize("bad", ["", "   ", "2330!", "23 30"])
    def test_normalize_tw_symbol_rejects_invalid(self, bad: str) -> None:
        with pytest.raises(ValueError):
            normalize_tw_symbol(bad)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("strategy_mode", "invalid"),
            ("account_equity", Decimal("0")),
            ("account_equity", Decimal("-100")),
            ("broker_fee_discount", Decimal("0")),
            ("broker_fee_discount", Decimal("1.1")),
            ("intraday_risk_pct", Decimal("0")),
            ("intraday_risk_pct", Decimal("1.1")),
            ("intraday_daily_max_loss_pct", Decimal("0")),
            ("intraday_daily_max_loss_pct", Decimal("1.1")),
            ("odd_lot_min_commission", Decimal("-1")),
            ("swing_risk_pct", Decimal("0")),
            ("swing_risk_pct", Decimal("1.1")),
            ("swing_max_positions", 0),
            ("swing_max_drawdown_pct", Decimal("0")),
            ("swing_max_drawdown_pct", Decimal("1.1")),
            ("swing_profile_days", 0),
            ("fugle_rest_rpm", 0),
            ("fugle_rest_rpm", 61),
            ("fugle_ws_max_symbols", 0),
            ("fugle_ws_max_symbols", 6),
            ("pre_market_lead_minutes", -1),
            ("pre_market_lead_minutes", 121),
            ("post_close_grace_minutes", -1),
            ("post_close_grace_minutes", 31),
        ],
    )
    def test_settings_rejects_out_of_bounds(self, field: str, value: object) -> None:
        kwargs: dict[str, Any] = {field: value}
        with pytest.raises(ValidationError):
            AppSettings(_env_file=None, **kwargs)


class TestTaiwanTicks:
    @pytest.mark.parametrize(
        ("price", "expected_tick"),
        [
            (Decimal("5.50"), Decimal("0.01")),
            (Decimal("9.99"), Decimal("0.01")),
            (Decimal("10.00"), Decimal("0.05")),
            (Decimal("49.95"), Decimal("0.05")),
            (Decimal("50.00"), Decimal("0.1")),
            (Decimal("99.90"), Decimal("0.1")),
            (Decimal("100.0"), Decimal("0.5")),
            (Decimal("499.5"), Decimal("0.5")),
            (Decimal("500.0"), Decimal("1.0")),
            (Decimal("999.0"), Decimal("1.0")),
            (Decimal("1000.0"), Decimal("5.0")),
            (Decimal("1525.0"), Decimal("5.0")),
        ],
    )
    def test_tick_size_bands(self, price: Decimal, expected_tick: Decimal) -> None:
        assert tick_size_for(price) == expected_tick

    @pytest.mark.parametrize(
        ("boundary", "down_expected", "up_expected"),
        [
            (Decimal("10.00"), Decimal("9.99"), Decimal("10.05")),
            (Decimal("50.00"), Decimal("49.95"), Decimal("50.1")),
            (Decimal("100.0"), Decimal("99.9"), Decimal("100.5")),
            (Decimal("500.0"), Decimal("499.5"), Decimal("501")),
            (Decimal("1000.0"), Decimal("999"), Decimal("1005")),
        ],
    )
    def test_step_ticks_across_band_boundaries(
        self, boundary: Decimal, down_expected: Decimal, up_expected: Decimal
    ) -> None:
        assert step_ticks(boundary, -1) == down_expected
        assert step_ticks(boundary, 1) == up_expected
        assert step_ticks(down_expected, 1) == boundary
        assert step_ticks(up_expected, -1) == boundary

    def test_round_to_tick_directions(self) -> None:
        assert round_to_tick(Decimal("50.03"), "up") == Decimal("50.1")
        assert round_to_tick(Decimal("50.03"), "down") == Decimal("50.0")
        assert round_to_tick(Decimal("100.26"), "nearest") == Decimal("100.5")
        assert round_to_tick(Decimal("100.24"), "nearest") == Decimal("100.0")
        assert round_to_tick(Decimal("1000.01"), "up") == Decimal("1005")
        assert round_to_tick(Decimal("999.01"), "up") == Decimal("1000")

    def test_daily_price_limits_inward_rounding(self) -> None:
        # 1000 * 1.10 = 1100, 1000 * 0.90 = 900
        assert daily_price_limits(Decimal("1000")) == (Decimal("1100"), Decimal("900"))
        # 52.3 * 1.10 = 57.53 -> down to 57.5; 52.3 * 0.90 = 47.07 -> up to 47.10
        assert daily_price_limits(Decimal("52.3")) == (Decimal("57.5"), Decimal("47.10"))
        # 105 * 1.10 = 115.5; 105 * 0.90 = 94.5
        assert daily_price_limits(Decimal("105")) == (Decimal("115.5"), Decimal("94.5"))

    @pytest.mark.parametrize("bad", [Decimal("0"), Decimal("-5"), Decimal("NaN"), Decimal("Inf")])
    def test_rejects_non_positive_or_non_finite_prices(self, bad: Decimal) -> None:
        with pytest.raises(ValueError):
            tick_size_for(bad)
        with pytest.raises(ValueError):
            round_to_tick(bad, "nearest")
        with pytest.raises(ValueError):
            step_ticks(bad, 1)

    @given(
        raw_price=st.decimals(
            min_value=Decimal("1.00"),
            max_value=Decimal("3000.00"),
            places=2,
            allow_nan=False,
            allow_infinity=False,
        ),
        steps=st.integers(min_value=-15, max_value=15),
    )
    @settings(max_examples=200)
    def test_property_step_ticks_invertibility_and_validity(
        self, raw_price: Decimal, steps: int
    ) -> None:
        valid = round_to_tick(raw_price, "nearest")
        assert is_valid_tick(valid)
        if valid <= Decimal("0.50") and steps < 0:
            return
        moved = step_ticks(valid, steps)
        assert is_valid_tick(moved)
        assert step_ticks(moved, -steps) == valid


class TestTWSessionCalendar:
    def test_session_phases_on_trading_day(self) -> None:
        cal = TWSessionCalendar()
        trading_day = date(2025, 1, 6)  # Monday, regular TWSE trading day
        assert cal.is_trading_day(trading_day)
        assert cal.previous_trading_day(trading_day) == date(2025, 1, 3)

        assert (
            cal.session_phase(datetime(2025, 1, 6, 8, 59, 59, tzinfo=TAIPEI_TZ))
            is SessionPhase.PRE_MARKET
        )
        assert (
            cal.session_phase(datetime(2025, 1, 6, 9, 0, 0, tzinfo=TAIPEI_TZ))
            is SessionPhase.REGULAR
        )
        assert (
            cal.session_phase(datetime(2025, 1, 6, 13, 14, 59, tzinfo=TAIPEI_TZ))
            is SessionPhase.REGULAR
        )
        assert (
            cal.session_phase(datetime(2025, 1, 6, 13, 15, 0, tzinfo=TAIPEI_TZ))
            is SessionPhase.EOD_FLATTEN_WINDOW
        )
        assert (
            cal.session_phase(datetime(2025, 1, 6, 13, 25, 0, tzinfo=TAIPEI_TZ))
            is SessionPhase.CLOSING_AUCTION
        )
        assert (
            cal.session_phase(datetime(2025, 1, 6, 13, 30, 0, tzinfo=TAIPEI_TZ))
            is SessionPhase.CLOSED
        )

    def test_weekend_is_closed(self) -> None:
        cal = TWSessionCalendar()
        assert not cal.is_trading_day(date(2025, 1, 5))
        assert (
            cal.session_phase(datetime(2025, 1, 5, 10, 0, 0, tzinfo=TAIPEI_TZ))
            is SessionPhase.CLOSED
        )

    def test_session_window_and_next_session_window(self) -> None:
        cal = TWSessionCalendar()
        # 2025-01-06 is Monday (trading day); 2025-01-05 is Sunday (weekend)
        win = cal.session_window(
            date(2025, 1, 6),
            pre_market_lead_minutes=10,
            post_close_grace_minutes=1,
        )
        assert win.trade_date == date(2025, 1, 6)
        assert win.pre_market_start == datetime(2025, 1, 6, 8, 50, tzinfo=TAIPEI_TZ)
        assert win.market_open == datetime(2025, 1, 6, 9, 0, tzinfo=TAIPEI_TZ)
        assert win.eod_flatten_at == datetime(2025, 1, 6, 13, 15, tzinfo=TAIPEI_TZ)
        assert win.market_close == datetime(2025, 1, 6, 13, 30, tzinfo=TAIPEI_TZ)
        assert win.session_end == datetime(2025, 1, 6, 13, 31, tzinfo=TAIPEI_TZ)

        # Before pre-market on trading day -> same day's window
        w_pre = cal.next_session_window(datetime(2025, 1, 6, 7, 30, tzinfo=TAIPEI_TZ))
        assert w_pre == win

        # Mid-session on trading day -> still same day's window
        w_mid = cal.next_session_window(datetime(2025, 1, 6, 10, 15, tzinfo=TAIPEI_TZ))
        assert w_mid == win

        # At or after session_end -> advances to next trading day (2025-01-07)
        w_after = cal.next_session_window(datetime(2025, 1, 6, 13, 31, tzinfo=TAIPEI_TZ))
        assert w_after.trade_date == date(2025, 1, 7)
        assert w_after.pre_market_start == datetime(2025, 1, 7, 8, 50, tzinfo=TAIPEI_TZ)

        # On Sunday -> advances to Monday 2025-01-06
        w_sun = cal.next_session_window(datetime(2025, 1, 5, 10, 0, tzinfo=TAIPEI_TZ))
        assert w_sun == win

        # Non-trading day rejected by session_window
        with pytest.raises(ValueError, match="not an XTAI trading day"):
            cal.session_window(date(2025, 1, 5))


class TestDomainModels:
    def test_candle_bar_and_trade_print_validation(self) -> None:
        ts = datetime(2025, 1, 6, 9, 5, 0, tzinfo=TAIPEI_TZ)
        bar = CandleBar(
            symbol="2330",
            timestamp=ts,
            timeframe_minutes=5,
            open=Decimal("1000"),
            high=Decimal("1010"),
            low=Decimal("995"),
            close=Decimal("1005"),
            volume=120,
        )
        assert bar.symbol == "2330"

        with pytest.raises(ValidationError):
            CandleBar(
                symbol="2330",
                timestamp=ts,
                timeframe_minutes=5,
                open=Decimal("1000"),
                high=Decimal("990"),
                low=Decimal("995"),
                close=Decimal("1005"),
                volume=10,
            )

        tp = TradePrint(
            symbol="2330",
            timestamp=ts,
            price=Decimal("1005"),
            size=5,
            volume=125,
            bid=Decimal("1000"),
            ask=Decimal("1005"),
        )
        assert tp.size == 5
        assert TradeSide.LONG.value == "LONG"
        assert AggressorSide.BUY.value == "BUY"
        assert OrderflowMode.TICK_AGGRESSOR.value == "TICK_AGGRESSOR"

        meta = TickerMeta(
            symbol="2330",
            name="台積電",
            reference_price=Decimal("1000"),
            limit_up_price=Decimal("1100"),
            limit_down_price=Decimal("900"),
            board_lot=1000,
            can_day_trade=True,
            can_buy_day_trade=True,
        )
        assert meta.can_day_trade is True


_TYPE_IGNORE_COMMENT_RE = re.compile(r"#\s*(?:type|ty):\s*ignore\b")


def test_no_type_ignore_suppressions_in_src_or_tests() -> None:
    """Prevent agents/PRs from silencing typing issues with type/ty ignore comments."""
    import tokenize

    repo_root = Path(__file__).resolve().parent.parent
    offenders: list[str] = []
    for folder in ("src", "tests"):
        for py_file in sorted((repo_root / folder).rglob("*.py")):
            with py_file.open("rb") as fh:
                for tok in tokenize.tokenize(fh.readline):
                    if tok.type == tokenize.COMMENT and _TYPE_IGNORE_COMMENT_RE.search(tok.string):
                        rel = py_file.relative_to(repo_root)
                        offenders.append(f"{rel}:{tok.start[0]}: {tok.string}")
    assert offenders == [], f"Unexpected type-ignore comments found: {offenders}"


@pytest.mark.parametrize(
    ("comment", "should_match"),
    [
        ("# type: ignore", True),
        ("# type: ignore[arg-type]", True),
        ("#type:ignore", True),
        ("# ty: ignore", True),
        ("# ty: ignore[invalid-argument-type]", True),
        ("#ty:ignore", True),
        ("# type annotation note", False),
        ("# ty check runs in CI", False),
    ],
)
def test_type_ignore_guardrail_pattern_matches_type_and_ty(
    comment: str, should_match: bool
) -> None:
    assert bool(_TYPE_IGNORE_COMMENT_RE.search(comment)) is should_match

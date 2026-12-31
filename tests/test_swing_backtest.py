from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from stockpulse.backtest import BacktestReport, BacktestRunner
from stockpulse.config import AppSettings, StrategyMode
from stockpulse.journal import IntradayJournal
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradeSide
from stockpulse.risk.engine import calculate_trade_pnl


def _bar(
    symbol: str,
    ts: datetime,
    tf: int,
    open_: str,
    high: str,
    low: str,
    close: str,
    volume: int,
) -> CandleBar:
    return CandleBar(
        symbol=symbol,
        timestamp=ts,
        timeframe_minutes=tf,
        open=Decimal(open_),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(close),
        volume=volume,
    )


def _meta(symbol: str = "2330", *, board_lot: int = 1000) -> TickerMeta:
    return TickerMeta(
        symbol=symbol,
        name="Test Equity",
        reference_price=Decimal("100"),
        limit_up_price=Decimal("110"),
        limit_down_price=Decimal("90"),
        board_lot=board_lot,
        can_day_trade=True,
    )


class _FakeSwingRestClient:
    """In-memory REST client recording requested fetch windows per timeframe."""

    def __init__(
        self,
        meta: TickerMeta,
        bars_15m: list[CandleBar] | None = None,
        bars_60m: list[CandleBar] | None = None,
    ) -> None:
        self._meta = meta
        self._bars_15m = list(bars_15m or [])
        self._bars_60m = list(bars_60m or [])
        self.calls: list[tuple[str, date, date, int]] = []

    def fetch_ticker_meta(self, symbol: str) -> TickerMeta:
        return self._meta

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]:
        self.calls.append((symbol, start, end, timeframe))
        source = self._bars_15m if timeframe == 15 else self._bars_60m if timeframe == 60 else []
        return [b for b in source if start <= b.timestamp.astimezone(TAIPEI_TZ).date() <= end]


def _make_swing_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    defaults: dict[str, Any] = {
        "strategy_mode": StrategyMode.SWING,
        "account_equity": Decimal("100000"),
        "allow_odd_lot": True,
        "allow_short": False,
        "odd_lot_min_commission": Decimal("1"),
        "swing_risk_pct": Decimal("0.01"),
        "swing_max_positions": 3,
        "swing_max_drawdown_pct": Decimal("0.06"),
        "swing_profile_days": 5,
        "data_dir": tmp_path,
    }
    defaults.update(overrides)
    return AppSettings(**defaults)


def test_swing_backtest_empty_trading_days_and_invalid_range(tmp_path: Path) -> None:
    calendar = TWSessionCalendar()
    client = _FakeSwingRestClient(_meta("2330"))
    runner = BacktestRunner(client, calendar, _make_swing_settings(tmp_path))

    # Weekend range has zero XTAI trading days.
    report = runner.run("2330", date(2026, 1, 3), date(2026, 1, 4))
    assert isinstance(report, BacktestReport)
    assert report.strategy_mode is StrategyMode.SWING
    assert report.orderflow_mode is OrderflowMode.BAR_PROXY
    assert report.trading_days_evaluated == 0
    assert report.trades == []
    assert report.open_positions_at_end == 0
    assert report.ending_unrealized_pnl == Decimal("0")
    assert report.ending_equity == report.starting_equity
    assert report.daily_halts == 0
    assert client.calls == []

    with pytest.raises(ValueError, match="start_date"):
        runner.run("2330", date(2026, 1, 6), date(2026, 1, 5))


def test_swing_backtest_fetches_warmup_window_once_and_skips_missing_weekly_profile(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calendar = TWSessionCalendar()
    start = date(2026, 1, 12)  # Monday
    end = date(2026, 1, 13)  # Tuesday
    expected_warmup = calendar.previous_n_trading_days(start, 5)
    assert len(expected_warmup) == 5
    assert expected_warmup[-1] < start

    client = _FakeSwingRestClient(_meta("2330"), bars_15m=[], bars_60m=[])
    runner = BacktestRunner(client, calendar, _make_swing_settings(tmp_path))

    with caplog.at_level(logging.WARNING):
        report = runner.run("2330", start, end)

    assert report.strategy_mode is StrategyMode.SWING
    assert report.orderflow_mode is OrderflowMode.BAR_PROXY
    assert report.trading_days_evaluated == 0
    assert report.trades == []
    assert any("status=DEGRADED" in rec.message for rec in caplog.records)
    # Exactly one fetch per timeframe (15m and 60m) spanning [warmup_days[0], end_date].
    assert len(client.calls) == 2
    by_tf = {tf: (sym, s, e) for sym, s, e, tf in client.calls}
    assert by_tf[15] == ("2330", expected_warmup[0], end)
    assert by_tf[60] == ("2330", expected_warmup[0], end)


def _build_weekly_warmup_bars(
    symbol: str,
    warmup_days: list[date],
    *,
    ahead_poc: str | None = None,
) -> list[CandleBar]:
    """Build 5-day rolling weekly profile centered at val=100, poc=103, vah=106."""
    bars: list[CandleBar] = []
    for idx, wd in enumerate(warmup_days):
        t0 = datetime(wd.year, wd.month, wd.day, 9, 0, tzinfo=TAIPEI_TZ)
        if idx == 0 and ahead_poc is not None:
            # Earlier untouched session POC above VAH (tiny share so weekly VA stays 100..106).
            p = Decimal(ahead_poc)
            bars.append(
                _bar(
                    symbol,
                    t0,
                    15,
                    str(p),
                    str(p + Decimal("0.5")),
                    str(p - Decimal("0.5")),
                    str(p),
                    100,
                )
            )
            continue
        for i in range(6):
            ts = t0 + timedelta(minutes=15 * i)
            # 17 ticks across 99..107 (100/tick) + slight peak at 103 -> VAL=100, POC=103, VAH=106.
            bars.append(_bar(symbol, ts, 15, "102", "107", "99", "103", 1700))
            bars.append(_bar(symbol, ts, 15, "103", "103", "103", "103", 50))
    return bars


def _build_baseline_15m_bars(symbol: str, day1: date, day2: date) -> list[CandleBar]:
    """Seed 20 quiet balance 15m bars across day1 (16) and day2 morning (4)."""
    bars: list[CandleBar] = []
    for i in range(20):
        day = day1 if i < 16 else day2
        idx = i if i < 16 else i - 16
        ts = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ) + timedelta(
            minutes=15 * idx
        )
        vol = 100 + (i % 5) * 4
        bars.append(_bar(symbol, ts, 15, "103", "104", "102", "103", vol))
    return bars


def _build_day2_entry_bars(symbol: str, day2: date) -> tuple[list[CandleBar], list[CandleBar]]:
    """Build chronological 15m/60m impulse + LVN retest + ENTRY_TRIGGER on day2."""
    base = datetime(day2.year, day2.month, day2.day, 10, 0, tzinfo=TAIPEI_TZ)
    bars_15m = [
        _bar(symbol, base + timedelta(minutes=0), 15, "106", "107.5", "106", "107.5", 140),
        _bar(symbol, base + timedelta(minutes=15), 15, "107.5", "108", "107", "108", 140),
        # Thin trough creating Q1 LVN around 108.5
        _bar(symbol, base + timedelta(minutes=30), 15, "108", "109", "108", "109", 10),
        _bar(symbol, base + timedelta(minutes=45), 15, "109", "112", "109", "111.5", 150),
        # Pullback into LVN 108.5 with negative delta -> LVN_ALERT
        _bar(symbol, base + timedelta(minutes=60), 15, "111", "111", "108.5", "109", 120),
        # Outlier BUY volume + full-body confirmation closing > LVN -> ENTRY_TRIGGER @ 110.5
        _bar(symbol, base + timedelta(minutes=75), 15, "108.5", "110.5", "108.5", "110.5", 5000),
    ]
    bars_60m = [
        # Stamped 10:00, completes 11:00 -> MUST replay strictly AFTER 15m 10:45 bar!
        _bar(symbol, base, 60, "106", "112", "106", "111.5", 440),
    ]
    return bars_15m, bars_60m


@pytest.mark.parametrize("symbol", ["2330", "0050"])
def test_swing_backtest_multi_day_carry_move_to_be_poc_tp_and_exact_statutory_tax(
    tmp_path: Path,
    symbol: str,
) -> None:
    calendar = TWSessionCalendar()
    day1 = date(2026, 1, 12)  # Mon
    day2 = date(2026, 1, 13)  # Tue (entry day; carries overnight past 13:15!)
    day3 = date(2026, 1, 14)  # Wed (MOVE_TO_BE then TAKE_PROFIT_POC @ 125)
    warmup = calendar.previous_n_trading_days(day1, 5)

    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    day3_t0 = datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ)
    exit_15m = [
        # Breaks retest extreme (112) -> MOVE_TO_BE
        _bar(symbol, day3_t0, 15, "111", "113", "111", "112.5", 120),
        # Reaches untouched prior POC (125) -> TAKE_PROFIT_POC
        _bar(symbol, day3_t0 + timedelta(minutes=15), 15, "112.5", "125.5", "112.5", "125", 150),
    ]
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
        + exit_15m
    )

    settings = _make_swing_settings(tmp_path)
    journal = IntradayJournal(tmp_path / "journal.db")
    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=entry_60m),
        calendar,
        settings,
        journal=journal,
    )

    report = runner.run(symbol, day1, day3, record_to_journal=True)

    assert report.strategy_mode is StrategyMode.SWING
    assert report.orderflow_mode is OrderflowMode.BAR_PROXY
    assert report.trading_days_evaluated == 3
    assert report.open_positions_at_end == 0
    assert report.ending_unrealized_pnl == Decimal("0")
    assert len(report.trades) == 1

    trade = report.trades[0]
    assert trade.mode == "SWING_BACKTEST"
    assert trade.side is TradeSide.LONG
    assert trade.trade_date == day3
    assert trade.entry_time.astimezone(TAIPEI_TZ).date() == day2
    assert trade.exit_reason == "TAKE_PROFIT_POC"
    assert trade.entry_price == Decimal("110.5")
    assert trade.exit_price == Decimal("125")
    assert 0 < trade.shares < 1000  # Odd lot sizing on NT$ 100k account

    expected_gross, expected_fees, expected_net = calculate_trade_pnl(
        TradeSide.LONG,
        trade.entry_price,
        trade.exit_price,
        trade.shares,
        settings.broker_fee_discount,
        day_trade=False,
        symbol=symbol,
        board_lot=1000,
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )
    assert trade.gross_pnl == expected_gross
    assert trade.fees_and_tax == expected_fees
    assert trade.net_pnl == expected_net
    assert report.summary.net_pnl == expected_net
    assert report.ending_equity == report.starting_equity + expected_net

    stored = journal.list_trades(mode="SWING_BACKTEST")
    assert len(stored) == 1
    assert stored[0].net_pnl == expected_net
    journal.close()


def test_swing_backtest_t0_stop_breach_locks_and_exits_at_t1_open(tmp_path: Path) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)  # Mon
    day2 = date(2026, 1, 13)  # Tue (entry @ 110.5, stop @ 108.0, then T+0 breach @ 107.0)
    day3 = date(2026, 1, 14)  # Wed (gaps open at 105.0 -> fills at exact 105.0)
    warmup = calendar.previous_n_trading_days(day1, 5)

    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    day2_breach = _bar(
        symbol,
        datetime(day2.year, day2.month, day2.day, 11, 30, tzinfo=TAIPEI_TZ),
        15,
        "110",
        "110",
        "107",
        "107.5",
        100,
    )
    day3_open = _bar(
        symbol,
        datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ),
        15,
        "105",
        "106",
        "104.5",
        "105.5",
        120,
    )
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
        + [day2_breach, day3_open]
    )

    settings = _make_swing_settings(tmp_path)
    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=entry_60m),
        calendar,
        settings,
    )
    report = runner.run(symbol, day1, day3)

    assert len(report.trades) == 1
    trade = report.trades[0]
    assert trade.entry_time.astimezone(TAIPEI_TZ).date() == day2
    assert trade.trade_date == day3  # Strict T+1 sellability (never sold on T+0)
    assert trade.exit_reason == "STOP_LOSS"
    assert trade.exit_price == Decimal("105")  # Exact T+1 bar.open
    assert "t0_breached_exit_at_t1_open" in trade.notes
    assert report.open_positions_at_end == 0
    assert report.ending_equity == report.starting_equity + trade.net_pnl


def test_swing_backtest_overnight_gap_through_stop_settles_at_bar_open(tmp_path: Path) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)
    day3 = date(2026, 1, 14)
    warmup = calendar.previous_n_trading_days(day1, 5)

    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    # T+1 opens sharply below stop (108.0) at 101.0 -> must fill at 101.0, not 108.0.
    day3_gap = _bar(
        symbol,
        datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ),
        15,
        "101",
        "103",
        "100.5",
        "102",
        200,
    )
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
        + [day3_gap]
    )

    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=entry_60m),
        calendar,
        _make_swing_settings(tmp_path),
    )
    report = runner.run(symbol, day1, day3)

    assert len(report.trades) == 1
    trade = report.trades[0]
    assert trade.exit_reason == "STOP_LOSS"
    assert trade.exit_price == Decimal("101")
    assert "overnight_gap_stop_hit" in trade.notes
    assert trade.trade_date == day3


def test_swing_backtest_balance_return_exit_on_60m_close_below_weekly_vah(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)
    day3 = date(2026, 1, 14)
    warmup = calendar.previous_n_trading_days(day1, 5)

    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    # Day 3 trades heavily around 110..111.5 so Day 4's rolling weekly VAH rises above stop (108).
    day3_t0 = datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ)
    day3_15m = [
        _bar(symbol, day3_t0 + timedelta(minutes=15 * i), 15, "110.5", "111.5", "110", "111", 8000)
        for i in range(6)
    ]
    day4 = date(2026, 1, 15)
    day4_60m = [
        _bar(
            symbol,
            datetime(day4.year, day4.month, day4.day, 9, 0, tzinfo=TAIPEI_TZ),
            60,
            "110",
            "110.5",
            "108.5",
            "108.5",
            300,
        )
    ]
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
        + day3_15m
    )
    bars_60m = entry_60m + day4_60m

    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=bars_60m),
        calendar,
        _make_swing_settings(tmp_path),
    )
    report = runner.run(symbol, day1, day4)

    assert len(report.trades) == 1
    trade = report.trades[0]
    assert trade.exit_reason == "BALANCE_RETURN_EXIT"
    assert trade.exit_price == Decimal("108.5")
    assert trade.trade_date == day4


def test_swing_backtest_trend_extension_trailing_stop_exit(tmp_path: Path) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)
    day3 = date(2026, 1, 14)
    day4 = date(2026, 1, 15)
    warmup = calendar.previous_n_trading_days(day1, 5)

    # No ahead_poc -> Trend Extension mode with 60m monotonic trailing stop.
    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    day3_t0 = datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ)
    day4_t0 = datetime(day4.year, day4.month, day4.day, 9, 0, tzinfo=TAIPEI_TZ)
    trail_60m = [
        # Push best high to 116
        _bar(symbol, day3_t0, 60, "111", "116", "111", "115.5", 300),
        # Pullback creating confirmed swing low at 113.5
        _bar(symbol, day3_t0 + timedelta(hours=1), 60, "115.5", "115.5", "113.5", "114", 200),
        # New high 118 -> promotes trailing stop to 1 tick below 113.5 = 113.0
        _bar(symbol, day3_t0 + timedelta(hours=2), 60, "114", "118", "114", "117.5", 300),
        # Day 4 drops intrabar through 113.0 -> TRAILING_STOP @ 113.0
        _bar(symbol, day4_t0, 60, "116", "116", "112", "112.5", 250),
    ]
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc=None)
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
    )
    bars_60m = entry_60m + trail_60m

    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=bars_60m),
        calendar,
        _make_swing_settings(tmp_path),
    )
    report = runner.run(symbol, day1, day4)

    assert len(report.trades) == 1
    trade = report.trades[0]
    assert trade.exit_reason == "TRAILING_STOP"
    assert trade.exit_price == Decimal("113")
    assert trade.trade_date == day4
    assert trade.net_pnl > Decimal("0")


def test_swing_backtest_preserves_open_position_at_end_date_with_exact_mtm(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)
    warmup = calendar.previous_n_trading_days(day1, 5)

    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    # Final bar at 13:15 closes at 111.5 (above stop 108, no EOD flatten in swing mode).
    final_bar = _bar(
        symbol,
        datetime(day2.year, day2.month, day2.day, 13, 15, tzinfo=TAIPEI_TZ),
        15,
        "110.5",
        "111.5",
        "110",
        "111.5",
        100,
    )
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
        + [final_bar]
    )

    settings = _make_swing_settings(tmp_path)
    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=entry_60m),
        calendar,
        settings,
    )
    report = runner.run(symbol, day1, day2)

    assert report.trades == []  # No fabricated forced close at end_date or 13:15!
    assert report.open_positions_at_end == 1
    assert report.summary.net_pnl == Decimal("0")
    assert report.ending_unrealized_pnl != Decimal("0")
    assert report.ending_equity == report.starting_equity + report.ending_unrealized_pnl


def test_swing_backtest_portfolio_drawdown_halt_blocks_subsequent_entries(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)  # Entry #1 @ 110.5 (stop 108.0)
    day3 = date(2026, 1, 14)  # Gap down to 85 -> > 6% loss triggers PORTFOLIO_DRAWDOWN_HALT
    day4 = date(2026, 1, 15)  # Valid ENTRY_TRIGGER #2 -> MUST be blocked by halt!
    warmup = calendar.previous_n_trading_days(day1, 5)

    entry1_15m, entry1_60m = _build_day2_entry_bars(symbol, day2)
    # Day 3: severe gap-down stop out hitting >= 6% portfolio drawdown.
    day3_gap = _bar(
        symbol,
        datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ),
        15,
        "85",
        "86",
        "84",
        "85",
        100,
    )
    # Re-create baseline and a fresh valid impulse/retest/entry on day4 using day3..4 profile.
    # Actually, keep day3 low volume so day4's rolling 5-day weekly profile stays ~100..106.
    entry2_15m, entry2_60m = _build_day2_entry_bars(symbol, day4)
    # Replace day4 outlier volume with huge volume so it definitely triggers an outlier bar.
    entry2_15m[-1] = entry2_15m[-1].model_copy(update={"volume": 50000})

    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry1_15m
        + [day3_gap]
        + entry2_15m
    )
    bars_60m = entry1_60m + entry2_60m

    # Allow 3% risk and max_positions=1 so full cash cap (~NT$100k -> ~900 shares) hits >6% dd
    # on the gap from 110.5 to 85 (~-NT$23,000 = -23%!).
    settings = _make_swing_settings(
        tmp_path,
        swing_risk_pct=Decimal("0.03"),
        swing_max_positions=1,
        swing_max_drawdown_pct=Decimal("0.06"),
    )
    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=bars_60m),
        calendar,
        settings,
    )
    report = runner.run(symbol, day1, day4)

    assert len(report.trades) == 1
    assert report.trades[0].exit_price == Decimal("85")
    assert report.daily_halts == 1
    assert report.open_positions_at_end == 0
    assert report.ending_equity < report.starting_equity * Decimal("0.94")

    # Control: relaxing drawdown limit proves day4 actually emitted a valid ENTRY_TRIGGER.
    unhalted_settings = _make_swing_settings(
        tmp_path,
        swing_risk_pct=Decimal("0.03"),
        swing_max_positions=1,
        swing_max_drawdown_pct=Decimal("0.50"),
    )
    unhalted_report = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=bars_60m),
        calendar,
        unhalted_settings,
    ).run(symbol, day1, day4)
    assert unhalted_report.daily_halts == 0
    assert unhalted_report.open_positions_at_end == 1


def test_swing_backtest_etf_tax_lower_than_equity_and_zero_future_leakage(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)
    day3 = date(2026, 1, 14)
    warmup = calendar.previous_n_trading_days(day1, 5)

    def _run_pair(symbol: str, *, extra_future_bars: list[CandleBar]) -> BacktestReport:
        entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
        day3_t0 = datetime(day3.year, day3.month, day3.day, 9, 0, tzinfo=TAIPEI_TZ)
        exit_15m = [
            _bar(symbol, day3_t0, 15, "111", "113", "111", "112.5", 120),
            _bar(
                symbol,
                day3_t0 + timedelta(minutes=15),
                15,
                "112.5",
                "125.5",
                "112.5",
                "125",
                150,
            ),
        ]
        bars_15m = (
            _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
            + _build_baseline_15m_bars(symbol, day1, day2)
            + entry_15m
            + exit_15m
            + extra_future_bars
        )
        return BacktestRunner(
            _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=entry_60m),
            calendar,
            _make_swing_settings(tmp_path),
        ).run(symbol, day1, day3)

    equity_report = _run_pair("2330", extra_future_bars=[])
    etf_report = _run_pair("0050", extra_future_bars=[])
    assert equity_report.trades[0].shares == etf_report.trades[0].shares
    assert etf_report.trades[0].fees_and_tax < equity_report.trades[0].fees_and_tax
    assert etf_report.trades[0].net_pnl > equity_report.trades[0].net_pnl

    # Injecting extreme future bars past end_date must have zero effect on results.
    future_bar = _bar(
        "2330",
        datetime(2026, 1, 20, 9, 0, tzinfo=TAIPEI_TZ),
        15,
        "200",
        "220",
        "190",
        "215",
        999999,
    )
    leaked_report = _run_pair("2330", extra_future_bars=[future_bar])
    assert leaked_report.trades == equity_report.trades
    assert leaked_report.ending_equity == equity_report.ending_equity


def test_swing_backtest_dispatches_intraday_defaults_cleanly(tmp_path: Path) -> None:
    calendar = TWSessionCalendar()
    day = date(2026, 1, 12)
    settings = AppSettings(
        strategy_mode=StrategyMode.INTRADAY,
        account_equity=Decimal("1000000"),
        allow_short=True,
        allow_odd_lot=False,
        data_dir=tmp_path,
    )
    report = BacktestRunner(_FakeSwingRestClient(_meta("2330")), calendar, settings).run(
        "2330", day, day
    )
    assert report.strategy_mode is StrategyMode.INTRADAY
    assert report.open_positions_at_end == 0
    assert report.ending_unrealized_pnl == Decimal("0")
    assert report.trading_days_evaluated == 0


def test_swing_backtest_replays_exits_when_weekly_profile_missing_for_open_position(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calendar = TWSessionCalendar()
    symbol = "2330"
    day1 = date(2026, 1, 12)
    day2 = date(2026, 1, 13)
    warmup = calendar.previous_n_trading_days(day1, 5)
    # Jump far ahead to a date whose prior 5 trading days have zero bars.
    far_future = date(2026, 1, 26)
    entry_15m, entry_60m = _build_day2_entry_bars(symbol, day2)
    stop_bar = _bar(
        symbol,
        datetime(far_future.year, far_future.month, far_future.day, 9, 0, tzinfo=TAIPEI_TZ),
        15,
        "105",
        "106",
        "104",
        "105",
        100,
    )
    bars_15m = (
        _build_weekly_warmup_bars(symbol, warmup, ahead_poc="125")
        + _build_baseline_15m_bars(symbol, day1, day2)
        + entry_15m
        + [stop_bar]
    )
    runner = BacktestRunner(
        _FakeSwingRestClient(_meta(symbol), bars_15m=bars_15m, bars_60m=entry_60m),
        calendar,
        _make_swing_settings(tmp_path),
    )
    with caplog.at_level(logging.WARNING):
        report = runner.run(symbol, day1, far_future)

    assert len(report.trades) == 1
    assert report.trades[0].trade_date == far_future
    assert report.trades[0].exit_reason == "STOP_LOSS"
    assert report.trades[0].exit_price == Decimal("105")
    assert report.open_positions_at_end == 0
    assert any("missing_weekly_volume_profile" in rec.message for rec in caplog.records)





from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

import pytest

from stockpulse.config import AppSettings, StrategyMode
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.models import CandleBar, TickerMeta
from stockpulse.screener import evaluate_candidate, select_daily_symbols


def _bar(
    symbol: str,
    day: date,
    hour: int,
    minute: int,
    price: str,
    volume: int,
) -> CandleBar:
    p = Decimal(price)
    return CandleBar(
        symbol=symbol,
        timestamp=datetime(day.year, day.month, day.day, hour, minute, tzinfo=TAIPEI_TZ),
        timeframe_minutes=5,
        open=p,
        high=p + Decimal("0.2"),
        low=p - Decimal("0.2"),
        close=p,
        volume=volume,
    )


def _meta(
    symbol: str,
    ref_price: str,
    *,
    can_day_trade: bool = True,
    can_buy_day_trade: bool = True,
    board_lot: int = 1000,
    name: str = "",
) -> TickerMeta:
    ref = Decimal(ref_price)
    return TickerMeta(
        symbol=symbol,
        name=name or symbol,
        reference_price=ref,
        limit_up_price=ref * Decimal("1.1"),
        limit_down_price=ref * Decimal("0.9"),
        board_lot=board_lot,
        can_day_trade=can_day_trade,
        can_buy_day_trade=can_buy_day_trade,
    )


class _FakeScreenerClient:
    def __init__(
        self,
        metas: dict[str, TickerMeta],
        candles: dict[str, list[CandleBar]],
        fail_symbols: set[str] | None = None,
    ) -> None:
        self._metas = metas
        self._candles = candles
        self._fail = fail_symbols or set()
        self.candle_calls: list[str] = []

    def fetch_ticker_meta(self, symbol: str) -> TickerMeta:
        if symbol in self._fail:
            raise RuntimeError(f"boom {symbol}")
        return self._metas[symbol]

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]:
        self.candle_calls.append(symbol)
        return list(self._candles.get(symbol, []))


class TestDailyScreener:
    def test_filters_day_trade_and_board_lot_affordability_strictly(self) -> None:
        prior_day = date(2026, 12, 29)
        bars = [_bar("2303", prior_day, 9, 0, "80.0", 500)]

        # 100.0 TWD -> 100,000 + 40 buy commission = 100,040 > 100,000 -> rejected
        ev_expensive = evaluate_candidate(
            symbol="2303",
            name="UMC",
            reference_price=Decimal("100.0"),
            board_lot=1000,
            can_day_trade=True,
            can_buy_day_trade=True,
            prior_bars=bars,
            prior_trade_date=prior_day,
            equity_budget=Decimal("100000"),
            allow_short=True,
            allow_odd_lot=False,
            fee_discount=Decimal("0.28"),
        )
        assert ev_expensive.eligible is False
        assert ev_expensive.reject_reason == "EXCEEDS_EQUITY_FOR_BOARD_LOT"
        assert ev_expensive.board_lot_cost == Decimal("100040")

        # Non-day-trade symbol rejected when allow_short=True (even if can_buy_day_trade=True)
        ev_no_short_dt = evaluate_candidate(
            symbol="2454",
            name="MTK",
            reference_price=Decimal("50.0"),
            board_lot=1000,
            can_day_trade=False,
            can_buy_day_trade=True,
            prior_bars=bars,
            prior_trade_date=prior_day,
            equity_budget=Decimal("100000"),
            allow_short=True,
            allow_odd_lot=False,
            fee_discount=Decimal("0.28"),
        )
        assert ev_no_short_dt.eligible is False
        assert ev_no_short_dt.reject_reason == "NOT_DAY_TRADE_ELIGIBLE"

        # Same symbol is eligible when allow_short=False because can_buy_day_trade=True
        ev_buy_dt_ok = evaluate_candidate(
            symbol="2454",
            name="MTK",
            reference_price=Decimal("50.0"),
            board_lot=1000,
            can_day_trade=False,
            can_buy_day_trade=True,
            prior_bars=bars,
            prior_trade_date=prior_day,
            equity_budget=Decimal("100000"),
            allow_short=False,
            allow_odd_lot=False,
            fee_discount=Decimal("0.28"),
        )
        assert ev_buy_dt_ok.eligible is True

    def test_zero_lookahead_ignores_same_day_bars(self) -> None:
        prior_day = date(2026, 12, 29)
        today = date(2026, 12, 30)
        # Only bars from `today` (look-ahead!) -> must reject as missing prior volume profile
        future_bars = [_bar("2303", today, 9, 0, "80.0", 99999)]
        ev = evaluate_candidate(
            symbol="2303",
            name="UMC",
            reference_price=Decimal("80.0"),
            board_lot=1000,
            can_day_trade=True,
            can_buy_day_trade=True,
            prior_bars=future_bars,
            prior_trade_date=prior_day,
            equity_budget=Decimal("100000"),
            allow_short=True,
            allow_odd_lot=False,
            fee_discount=Decimal("0.28"),
        )
        assert ev.eligible is False
        assert ev.reject_reason == "MISSING_PRIOR_VOLUME_PROFILE"
        assert ev.prior_turnover == Decimal("0")

    def test_select_daily_symbols_ranks_by_turnover_caps_at_max_and_skips_redundant_fetches(
        self,
    ) -> None:
        cal = TWSessionCalendar()
        trade_date = date(2026, 12, 30)
        prior_day = cal.previous_trading_day(trade_date)

        metas = {
            "2330": _meta("2330", "1050"),  # too expensive (>100k) -> must not fetch candles
            "9999": _meta("9999", "40", can_day_trade=False),  # not DT -> must not fetch candles
            "2303": _meta("2303", "80"),  # turnover: 80 * 5000 = 400,000 (#2)
            "2609": _meta("2609", "60"),  # turnover: 60 * 10000 = 600,000 (#1)
            "2618": _meta("2618", "45"),  # turnover: 45 * 4000 = 180,000 (#3)
            "2610": _meta("2610", "20"),  # turnover: 20 * 2000 = 40,000 (#4, cut by max_symbols=3)
            "1101": _meta("1101", "25"),  # missing candles
        }
        candles = {
            "2303": [_bar("2303", prior_day, 9, 0, "80", 5000)],
            "2609": [_bar("2609", prior_day, 9, 0, "60", 10000)],
            "2618": [_bar("2618", prior_day, 9, 0, "45", 4000)],
            "2610": [_bar("2610", prior_day, 9, 0, "20", 2000)],
            "1101": [],
        }
        client = _FakeScreenerClient(metas, candles, fail_symbols={"8888"})
        settings = AppSettings(
            _env_file=None,
            strategy_mode=StrategyMode.INTRADAY,
            account_equity=Decimal("100000"),
            allow_short=True,
            allow_odd_lot=False,
            fugle_ws_max_symbols=3,
        )

        result = select_daily_symbols(
            ["2330", "9999", "8888", "2303", "2609", "2618", "2610", "1101"],
            trade_date=trade_date,
            settings=settings,
            rest_client=client,
            calendar=cal,
        )

        assert result.trade_date == trade_date
        assert result.prior_trade_date == prior_day
        assert result.selected_symbols == ["2609", "2303", "2618"]
        # Fast-reject saved REST calls for 2330 (unaffordable) and 9999 (not day-trade)
        assert "2330" not in client.candle_calls
        assert "9999" not in client.candle_calls
        by_sym = {ev.symbol: ev for ev in result.evaluations}
        assert by_sym["2330"].reject_reason == "EXCEEDS_EQUITY_FOR_BOARD_LOT"
        assert by_sym["9999"].reject_reason == "NOT_DAY_TRADE_ELIGIBLE"
        assert by_sym["8888"].reject_reason == "DEGRADED:RuntimeError"
        assert by_sym["1101"].reject_reason == "MISSING_PRIOR_VOLUME_PROFILE"
        assert by_sym["2610"].eligible is True
        assert by_sym["2610"].selected is False
        assert by_sym["2609"].selected is True

    def test_select_daily_symbols_validates_max_symbols(self) -> None:
        cal = TWSessionCalendar()
        settings = AppSettings(_env_file=None)
        client = _FakeScreenerClient({}, {})
        with pytest.raises(ValueError, match="max_symbols"):
            select_daily_symbols(
                ["2303"],
                trade_date=date(2026, 12, 30),
                settings=settings,
                rest_client=client,
                calendar=cal,
                max_symbols=0,
            )

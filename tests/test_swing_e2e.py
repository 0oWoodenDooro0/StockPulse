from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from stockpulse.cli import app
from stockpulse.config import AppSettings, StrategyMode
from stockpulse.engine.state_machine import EngineState, SignalEvent, SignalEventType
from stockpulse.journal import IntradayJournal, JournalTradeRecord
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import FugleAPIError
from stockpulse.market.models import CandleBar, OrderflowMode, TickerMeta, TradePrint, TradeSide
from stockpulse.notify import DiscordNotifier
from stockpulse.risk.engine import calculate_trade_pnl
from stockpulse.risk.swing import (
    OpenSwingPosition,
    PortfolioRiskState,
    SwingRiskEngine,
    SwingSizingDecision,
)
from stockpulse.runner import run_scan, run_watch
from stockpulse.scheduler import run_serve


def _swing_event(
    event_type: SignalEventType,
    *,
    ts: datetime | None = None,
    price: str = "107",
    stop: str | None = "105",
    target: str | None = "112",
    reason: str = "swing_test",
) -> SignalEvent:
    return SignalEvent(
        timestamp=ts or datetime(2026, 1, 5, 10, 0, tzinfo=TAIPEI_TZ),
        symbol="2330",
        event_type=event_type,
        side=TradeSide.LONG,
        price=Decimal(price),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        stop_price=Decimal(stop) if stop is not None else None,
        target_poc=Decimal(target) if target is not None else None,
        retest_extreme=Decimal("108"),
        lvn_price=Decimal("105.5"),
        is_trend_extension=False,
        cvd=320,
        reason=reason,
    )


def _sample_portfolio_state(*, halted: bool = False) -> PortfolioRiskState:
    pos = OpenSwingPosition(
        symbol="0050",
        entry_date=date(2026, 1, 2),
        entry_price=Decimal("180"),
        stop_price=Decimal("175"),
        shares=100,
        cost_basis=Decimal("18007"),
        risk_amount=Decimal("530"),
        target_price=Decimal("190"),
    )
    return PortfolioRiskState(
        starting_equity=Decimal("100000"),
        equity=Decimal("93800") if halted else Decimal("102500"),
        high_water_mark=Decimal("100000") if halted else Decimal("105000"),
        realized_pnl=Decimal("-6200") if halted else Decimal("2500"),
        open_positions={"0050": pos},
        trades_closed=3 if halted else 1,
        halted=halted,
        halt_reason="PORTFOLIO_DRAWDOWN_HALT" if halted else None,
        risk_pct=Decimal("0.01"),
        max_positions=3,
        max_drawdown_pct=Decimal("0.06"),
    )


def _sample_swing_sizing(*, approved: bool = True) -> SwingSizingDecision:
    return SwingSizingDecision(
        approved=approved,
        shares=200 if approved else 0,
        lots=0,
        risk_budget=Decimal("1000"),
        cash_cap=Decimal("33333.33"),
        cost_basis=Decimal("21409") if approved else Decimal("0"),
        buy_commission=Decimal("9") if approved else Decimal("0"),
        estimated_max_loss=Decimal("470") if approved else Decimal("0"),
        cost_adjusted_be=Decimal("107.5") if approved else None,
        is_odd_lot=approved,
        reject_reason=None if approved else "INSUFFICIENT_CASH_FOR_MIN_UNIT",
    )


def _sample_scan_row(
    symbol: str = "2330",
    *,
    name: str = "台積電",
    degraded_reason: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        name=name,
        can_day_trade=True,
        prior_val=None if degraded_reason else Decimal("93"),
        prior_poc=None if degraded_reason else Decimal("100"),
        prior_vah=None if degraded_reason else Decimal("101"),
        last_price=None if degraded_reason else Decimal("107.5"),
        state=EngineState.BALANCED.value if degraded_reason else EngineState.IMBALANCE_LONG.value,
        active_lvns=[] if degraded_reason else [Decimal("105.5")],
        cvd=0 if degraded_reason else 250,
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        degraded_reason=degraded_reason,
    )


def test_discord_swing_signal_embeds_avoid_day_trade_tax_and_show_portfolio_fields() -> None:
    notifier = DiscordNotifier()
    state = _sample_portfolio_state(halted=False)
    sizing = _sample_swing_sizing(approved=True)

    be_payload = notifier.format_signal_embed(
        _swing_event(SignalEventType.MOVE_TO_BE),
        sizing=sizing,
        risk_state=state,
        strategy_mode=StrategyMode.SWING,
    )
    be_embed = be_payload["embeds"][0]
    be_text = str(be_embed)
    assert "0.15% 當沖稅" not in be_text
    assert "0.30%" in be_text and "0.10%" in be_text
    assert "200 股" in be_text and "零股" in be_text
    assert "84493" in be_text  # Cash Buying Power = 102500 - 18007
    assert "105000" in be_text  # High-Water Mark
    assert "2.38%" in be_text  # Drawdown = (105000 - 102500) / 105000
    assert "1 / 3" in be_text  # Held positions count

    for event_type in (
        SignalEventType.STOP_BREACHED_T0_LOCKED,
        SignalEventType.BALANCE_RETURN_EXIT,
        SignalEventType.PORTFOLIO_DRAWDOWN_HALT,
    ):
        payload = notifier.format_signal_embed(
            _swing_event(event_type),
            risk_state=state,
        )
        assert "0.15% 當沖稅" not in str(payload)
        assert "2330" in payload["embeds"][0]["title"]


def test_discord_swing_halt_session_start_eod_and_scan_embeds() -> None:
    notifier = DiscordNotifier()
    halted_state = _sample_portfolio_state(halted=True)
    halt_payload = notifier.format_halt_embed(halted_state)
    halt_embed = halt_payload["embeds"][0]
    halt_text = str(halt_embed)
    assert "PORTFOLIO_DRAWDOWN_HALT" in halt_embed["title"]
    assert "100000" in halt_text
    assert "93800" in halt_text
    assert "6.20%" in halt_text
    assert "75793" in halt_text  # 93800 - 18007
    assert "0050" in halt_text
    assert "0.15% 當沖稅" not in halt_text

    rows = [_sample_scan_row("2330"), _sample_scan_row("2317", name="鴻海", degraded_reason="ERR")]
    start_payload = notifier.format_session_start_embed(
        date(2026, 1, 5),
        rows,
        risk_state=halted_state,
        resumed=False,
    )
    start_text = str(start_payload["embeds"][0])
    assert "波段" in start_payload["embeds"][0]["title"]
    assert "0050" in start_text
    assert "75793" in start_text
    assert "前週" in start_text
    assert "DEGRADED" in start_text
    assert "0.15% 當沖稅" not in start_text

    trade = JournalTradeRecord(
        trade_date=date(2026, 1, 5),
        symbol="2330",
        side=TradeSide.LONG,
        mode="SWING_LIVE",
        entry_time=datetime(2026, 1, 2, 10, 0, tzinfo=TAIPEI_TZ),
        exit_time=datetime(2026, 1, 5, 11, 0, tzinfo=TAIPEI_TZ),
        entry_price=Decimal("107"),
        exit_price=Decimal("112"),
        stop_price=Decimal("105"),
        shares=200,
        gross_pnl=Decimal("1000"),
        fees_and_tax=Decimal("77"),
        net_pnl=Decimal("923"),
        exit_reason="TAKE_PROFIT_POC",
    )
    eod_payload = notifier.format_eod_summary_embed(
        date(2026, 1, 5),
        risk_state=halted_state,
        signal_counts={SignalEventType.ENTRY_TRIGGER.value: 1},
        trades=[trade],
    )
    eod_text = str(eod_payload["embeds"][0])
    assert "波段" in eod_payload["embeds"][0]["title"]
    assert "0050" in eod_text
    assert "923" in eod_text
    assert "PORTFOLIO_DRAWDOWN_HALT" in eod_text
    assert "0.15% 當沖稅" not in eod_text

    scan_payload = notifier.format_scan_embed(rows, strategy_mode=StrategyMode.SWING)
    scan_text = str(scan_payload["embeds"][0])
    assert "波段" in scan_payload["embeds"][0]["title"]
    assert "前週" in scan_text


# ---------------------------------------------------------------------------
# Helpers for Swing runner / scheduler / CLI E2E tests
# ---------------------------------------------------------------------------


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


def _trade(
    symbol: str,
    ts: datetime,
    price: str,
    size: int,
    *,
    buy: bool = True,
) -> TradePrint:
    p = Decimal(price)
    return TradePrint(
        symbol=symbol,
        timestamp=ts,
        price=p,
        size=size,
        volume=size,
        bid=p - Decimal("0.5") if buy else p,
        ask=p if buy else p + Decimal("0.5"),
    )


def _meta(symbol: str = "2330", name: str = "台積電") -> TickerMeta:
    return TickerMeta(
        symbol=symbol,
        name=name,
        reference_price=Decimal("100"),
        limit_up_price=Decimal("110"),
        limit_down_price=Decimal("90"),
        board_lot=1000,
        can_day_trade=True,
    )


def _build_weekly_15m_bars(
    symbol: str,
    days: list[date],
    *,
    low: str = "93",
    high: str = "101",
    poc: str = "100",
) -> list[CandleBar]:
    bars: list[CandleBar] = []
    for d in days:
        t0 = datetime(d.year, d.month, d.day, 9, 0, tzinfo=TAIPEI_TZ)
        for i in range(4):
            bars.append(
                _bar(symbol, t0 + timedelta(minutes=15 * i), 15, low, high, low, poc, 100)
            )
    return bars


class _FakeSwingRest:
    def __init__(
        self,
        meta: dict[str, TickerMeta],
        bars_15m: dict[str, list[CandleBar]] | None = None,
        bars_60m: dict[str, list[CandleBar]] | None = None,
        intraday_15m: dict[str, list[CandleBar]] | None = None,
        intraday_60m: dict[str, list[CandleBar]] | None = None,
        trades: dict[str, list[TradePrint]] | None = None,
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self._meta = meta
        self._bars_15m = bars_15m or {}
        self._bars_60m = bars_60m or {}
        self._intraday_15m = intraday_15m or {}
        self._intraday_60m = intraday_60m or {}
        self._trades = trades or {}
        self._errors = errors or {}
        self.hist_calls: list[tuple[str, date, date, int]] = []

    def fetch_ticker_meta(self, symbol: str) -> TickerMeta:
        if symbol in self._errors:
            raise self._errors[symbol]
        return self._meta[symbol]

    def fetch_historical_candles(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: int = 5,
    ) -> list[CandleBar]:
        self.hist_calls.append((symbol, start, end, timeframe))
        if symbol in self._errors:
            raise self._errors[symbol]
        source = (
            self._bars_15m.get(symbol, [])
            if timeframe == 15
            else self._bars_60m.get(symbol, [])
            if timeframe == 60
            else []
        )
        return [b for b in source if start <= b.timestamp.astimezone(TAIPEI_TZ).date() <= end]

    def fetch_intraday_candles(self, symbol: str, timeframe: int = 5) -> list[CandleBar]:
        if symbol in self._errors:
            raise self._errors[symbol]
        if timeframe == 15:
            return list(self._intraday_15m.get(symbol, []))
        if timeframe == 60:
            return list(self._intraday_60m.get(symbol, []))
        return []

    def fetch_intraday_trades(self, symbol: str, *, limit: int = 500) -> list[TradePrint]:
        if symbol in self._errors:
            raise self._errors[symbol]
        return list(self._trades.get(symbol, []))


class _FakeSwingStream:
    def __init__(self, prints: list[TradePrint], max_symbols: int = 5) -> None:
        self._prints = prints
        self._max_symbols = max_symbols
        self.connected = False

    def validate_symbols(self, symbols):
        from stockpulse.config import dedupe_tw_symbols

        deduped = dedupe_tw_symbols(symbols)
        if not deduped:
            raise ValueError("at least one symbol required")
        if len(deduped) > self._max_symbols:
            raise ValueError(
                f"Fugle Free Tier allows at most {self._max_symbols} streamed symbols, "
                f"got {len(deduped)}"
            )
        return deduped

    async def stream_trades(self, symbols, *, max_reconnects: int = 3):
        self.validate_symbols(symbols)
        self.connected = True
        for p in self._prints:
            yield p


class _RecordingNotifier(DiscordNotifier):
    def __init__(self) -> None:
        super().__init__("https://discord.com/api/webhooks/111/SECRET")
        self.sent: list[dict] = []

    def send_payload(self, payload: dict, *, dry_run: bool = False) -> bool:
        if dry_run:
            return False
        self.sent.append(payload)
        return True


def _swing_settings(tmp_path: Path, **overrides: object) -> AppSettings:
    defaults: dict[str, object] = {
        "strategy_mode": StrategyMode.SWING,
        "account_equity": Decimal("100000"),
        "allow_short": False,
        "allow_odd_lot": True,
        "odd_lot_min_commission": Decimal("1"),
        "swing_risk_pct": Decimal("0.01"),
        "swing_max_positions": 3,
        "swing_max_drawdown_pct": Decimal("0.06"),
        "swing_profile_days": 5,
        "data_dir": tmp_path,
    }
    defaults.update(overrides)
    return AppSettings(**defaults)


def _swing_entry_prints(symbol: str, day: date) -> list[TradePrint]:
    """Produce live ticks driving 60m OUT_OF_BALANCE -> LVN_ALERT -> 15m ENTRY_TRIGGER.

    Uses prior weekly VA [93..101] with POC 100.
    - 09:00..09:59 forms 60m breakout bar (101 -> 108) with positive delta AND
      15m impulse bars creating an LVN around 105.5.
    - 10:00 rolls over 09:00 60m bar -> OUT_OF_BALANCE. Quiet prints build >= 30
      samples for OrderflowTracker with non-zero MAD.
    - 10:15 pullback into LVN 105.5 (sell aggressor) -> LVN_ALERT & negative retest delta.
    - 10:30 full-body bullish 15m bar (105.5 -> 107) with outlier BUY print (5000).
    - 10:45 rollover emits 10:30 15m bar -> ENTRY_TRIGGER @ 107 (stop 105).
    """
    t0 = datetime(day.year, day.month, day.day, 9, 0, tzinfo=TAIPEI_TZ)
    prints: list[TradePrint] = [
        # 09:00..09:14
        _trade(symbol, t0 + timedelta(minutes=1), "101", 20),
        _trade(symbol, t0 + timedelta(minutes=5), "102", 20),
        # 09:15..09:29
        _trade(symbol, t0 + timedelta(minutes=16), "102", 20),
        # 09:30..09:44 thin volume trough around 102..104.5
        _trade(symbol, t0 + timedelta(minutes=31), "102", 2),
        _trade(symbol, t0 + timedelta(minutes=35), "104.5", 2),
        # 09:45..09:59 high-volume leg to 108
        _trade(symbol, t0 + timedelta(minutes=46), "106", 25),
        _trade(symbol, t0 + timedelta(minutes=55), "108", 25),
    ]
    # 10:00 rollover emits 09:00 60m bar (OUT_OF_BALANCE) and 09:45 15m bar.
    # Build >= 30 OrderflowTracker samples at impulse high 108.
    for i in range(25):
        prints.append(
            _trade(
                symbol,
                t0 + timedelta(minutes=60, seconds=i + 1),
                "108",
                10 if i % 2 == 0 else 12,
                buy=True,
            )
        )
    # 10:15 pullback into LVN 105.5 (sell aggressor) -> LVN_ALERT + negative retest delta
    prints.append(_trade(symbol, t0 + timedelta(minutes=75, seconds=5), "105.5", 15, buy=False))
    prints.append(_trade(symbol, t0 + timedelta(minutes=75, seconds=15), "105.5", 15, buy=False))
    # 10:30 full-body bullish 15m bar (105.5 -> 107) with outlier BUY trade
    prints.append(_trade(symbol, t0 + timedelta(minutes=90, seconds=5), "105.5", 10, buy=False))
    prints.append(_trade(symbol, t0 + timedelta(minutes=90, seconds=20), "107", 5000, buy=True))
    # 10:45 rollover emits 10:30 15m bar -> ENTRY_TRIGGER @ 107
    prints.append(_trade(symbol, t0 + timedelta(minutes=105, seconds=1), "107.5", 10, buy=True))
    return prints


def test_run_scan_swing_uses_prior_5_days_and_isolates_errors(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calendar = TWSessionCalendar()
    scan_day = date(2026, 1, 9)  # Friday
    prior_days = calendar.previous_n_trading_days(scan_day, 5)

    # Inject a poisonous bar on scan_day at price 999 to prove zero look-ahead.
    bars_15m = _build_weekly_15m_bars("2330", prior_days, low="93", high="101", poc="100")
    bars_15m.append(
        _bar(
            "2330",
            datetime(scan_day.year, scan_day.month, scan_day.day, 9, 0, tzinfo=TAIPEI_TZ),
            15,
            "999",
            "999",
            "999",
            "999",
            100000,
        )
    )
    intraday_60m = [
        _bar(
            "2330",
            datetime(scan_day.year, scan_day.month, scan_day.day, 9, 0, tzinfo=TAIPEI_TZ),
            60,
            "101",
            "108",
            "101",
            "107.5",
            500,
        )
    ]
    intraday_15m = [
        _bar(
            "2330",
            datetime(scan_day.year, scan_day.month, scan_day.day, 9, 0, tzinfo=TAIPEI_TZ),
            15,
            "101",
            "103",
            "101",
            "102.5",
            120,
        )
    ]
    rest = _FakeSwingRest(
        meta={"2330": _meta("2330")},
        bars_15m={"2330": bars_15m},
        intraday_15m={"2330": intraday_15m},
        intraday_60m={"2330": intraday_60m},
        errors={"2317": FugleAPIError("rate limited", status_code=429)},
    )
    notifier = _RecordingNotifier()

    with caplog.at_level(logging.WARNING):
        rows = run_scan(
            ["2330", "2317"],
            settings=_swing_settings(tmp_path),
            rest_client=rest,
            calendar=calendar,
            notifier=notifier,
            dry_run=False,
            as_of_date=scan_day,
        )

    assert len(rows) == 2
    assert rest.hist_calls[0] == ("2330", prior_days[0], prior_days[-1], 15)
    tsmc = rows[0]
    assert tsmc.degraded_reason is None
    assert tsmc.prior_poc == Decimal("100")
    assert tsmc.state == EngineState.IMBALANCE_LONG.value
    assert tsmc.last_price == Decimal("107.5")
    assert tsmc.orderflow_mode == OrderflowMode.BAR_PROXY

    hon_hai = rows[1]
    assert hon_hai.degraded_reason == "FugleAPIError"
    assert any("status=DEGRADED" in r.message for r in caplog.records)
    assert len(notifier.sent) == 1
    assert "波段" in notifier.sent[0]["embeds"][0]["title"]


async def test_run_watch_swing_rejects_over_five_symbols_before_connecting(
    tmp_path: Path,
) -> None:
    stream = _FakeSwingStream([])
    rest = _FakeSwingRest({})
    risk = SwingRiskEngine(Decimal("100000"))
    with (
        IntradayJournal(tmp_path / "journal.db") as journal,
        pytest.raises(ValueError, match="at most 5"),
    ):
        await run_watch(
            ["0050", "2330", "2317", "2308", "2454", "2881"],
            settings=_swing_settings(tmp_path),
            rest_client=rest,
            stream_client=stream,
            calendar=TWSessionCalendar(),
            risk_engine=risk,
            journal=journal,
            notifier=DiscordNotifier(),
            dry_run=True,
        )
    assert stream.connected is False


async def test_run_watch_swing_entry_t0_lock_t1_exit_and_drawdown_halt(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    day_entry = date(2026, 1, 9)  # Friday
    day_next = calendar.next_trading_day(day_entry)  # Monday 2026-01-12
    prior_days = calendar.previous_n_trading_days(day_entry, 5)
    bars_15m = _build_weekly_15m_bars("2330", prior_days, low="93", high="101", poc="100")

    prints = _swing_entry_prints("2330", day_entry)
    # T+0 drop below stop (105) -> MUST lock as STOP_BREACHED_T0_LOCKED, NOT sell!
    t0_entry = datetime(day_entry.year, day_entry.month, day_entry.day, 11, 0, tzinfo=TAIPEI_TZ)
    prints.append(_trade("2330", t0_entry, "104", 10, buy=False))
    # T+1 morning open gap-down at 95 -> MUST exit at actual open price (95)!
    # With ~311 odd-lot shares @ 107 -> 95, loss ~ -3,800 TWD; combined with pre-existing
    # drawdown to 97,000 HWM 100,000, this pushes equity below 94,000 -> PORTFOLIO_DRAWDOWN_HALT!
    t1_open = datetime(day_next.year, day_next.month, day_next.day, 9, 0, 5, tzinfo=TAIPEI_TZ)
    prints.append(_trade("2330", t1_open, "95", 10, buy=False))

    rest = _FakeSwingRest(meta={"2330": _meta("2330")}, bars_15m={"2330": bars_15m})
    stream = _FakeSwingStream(prints)
    settings = _swing_settings(tmp_path)
    notifier = _RecordingNotifier()

    risk = SwingRiskEngine(Decimal("100000"))
    # Pre-set equity to 97000 with HWM 100000 so the T+1 gap loss crosses >= 6% drawdown.
    risk.state.equity = Decimal("97000")
    risk.state.realized_pnl = Decimal("-3000")

    with IntradayJournal(tmp_path / "journal.db") as journal:
        journal.upsert_portfolio_state(risk.state, mode="swing")
        events = await run_watch(
            ["2330"],
            settings=settings,
            rest_client=rest,
            stream_client=stream,
            calendar=calendar,
            risk_engine=risk,
            journal=journal,
            notifier=notifier,
            dry_run=False,
            session_date=day_entry,
        )
        trades = journal.list_trades(mode="SWING_LIVE")
        open_positions = journal.list_open_positions()
        persisted_state = journal.get_portfolio_state(mode="swing")
        signal_events = journal.list_signal_events(symbol="2330")

    event_types = [e.event_type for e in events]
    assert event_types == [
        SignalEventType.OUT_OF_BALANCE,
        SignalEventType.LVN_ALERT,
        SignalEventType.ENTRY_TRIGGER,
        SignalEventType.STOP_BREACHED_T0_LOCKED,
        SignalEventType.STOP_LOSS,
    ]
    assert open_positions == []
    assert len(trades) == 1
    trade = trades[0]
    assert trade.trade_date == day_next
    assert trade.mode == "SWING_LIVE"
    assert trade.entry_price == Decimal("107")
    assert trade.exit_price == Decimal("95")
    assert trade.shares < 1000  # odd-lot sizing
    expected_gross, expected_fees, expected_net = calculate_trade_pnl(
        TradeSide.LONG,
        Decimal("107"),
        Decimal("95"),
        trade.shares,
        settings.broker_fee_discount,
        day_trade=False,
        symbol="2330",
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )
    assert trade.gross_pnl == expected_gross
    assert trade.fees_and_tax == expected_fees
    assert trade.net_pnl == expected_net

    assert persisted_state is not None
    assert persisted_state.halted is True
    assert persisted_state.halt_reason == "PORTFOLIO_DRAWDOWN_HALT"
    assert persisted_state.equity == Decimal("97000") + expected_net
    assert any(ev["event_type"] == "PORTFOLIO_DRAWDOWN_HALT" for ev in signal_events)
    assert any(
        "PORTFOLIO_DRAWDOWN_HALT" in p["embeds"][0]["title"] for p in notifier.sent
    )


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start
        self.sleep_calls: list[float] = []

    def __call__(self) -> datetime:
        return self.now

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.sleep_calls.append(seconds)
        if seconds > 0:
            self.now = self.now + timedelta(seconds=seconds)


class _SessionFakeStream:
    def __init__(
        self,
        prints_by_call: list[list[TradePrint]],
        clock: _FakeClock,
        *,
        hold_open_after_prints: bool = True,
    ) -> None:
        self._prints_by_call = list(prints_by_call)
        self._clock = clock
        self._hold_open = hold_open_after_prints
        self.connect_calls = 0

    def validate_symbols(self, symbols):
        from stockpulse.config import dedupe_tw_symbols

        deduped = dedupe_tw_symbols(symbols)
        if len(deduped) > 5:
            raise ValueError("Fugle Free Tier allows at most 5 streamed symbols")
        return deduped

    async def stream_trades(self, symbols, *, max_reconnects: int = 3):
        self.validate_symbols(symbols)
        idx = self.connect_calls
        self.connect_calls += 1
        prints = self._prints_by_call[idx] if idx < len(self._prints_by_call) else []
        for p in prints:
            if p.timestamp > self._clock.now:
                self._clock.now = p.timestamp
            yield p
        if self._hold_open:
            await asyncio.Future()


async def test_run_serve_swing_disables_eod_flatten_and_persists_open_position(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    day = date(2026, 1, 9)  # Friday
    prior_days = calendar.previous_n_trading_days(day, 5)
    bars_15m = _build_weekly_15m_bars("2330", prior_days, low="93", high="101", poc="100")

    clock = _FakeClock(datetime(2026, 1, 9, 8, 50, tzinfo=TAIPEI_TZ))
    rest = _FakeSwingRest(meta={"2330": _meta("2330")}, bars_15m={"2330": bars_15m})
    stream = _SessionFakeStream([_swing_entry_prints("2330", day)], clock=clock)
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        summaries = await run_serve(
            ["2330"],
            settings=_swing_settings(tmp_path),
            rest_client=rest,
            stream_client=stream,
            calendar=calendar,
            journal=journal,
            notifier=notifier,
            once=True,
            clock=clock,
            sleep=clock.sleep,
        )
        open_positions = journal.list_open_positions()
        trades = journal.list_trades(mode="SWING_LIVE")
        persisted_state = journal.get_portfolio_state(mode="swing")

    assert len(summaries) == 1
    assert summaries[0].completed_session is True
    assert summaries[0].trades_closed == 0
    assert trades == []
    assert len(open_positions) == 1
    assert open_positions[0].symbol == "2330"
    assert open_positions[0].entry_price == Decimal("107")
    assert persisted_state is not None
    assert "2330" in persisted_state.open_positions

    titles = [p["embeds"][0]["title"] for p in notifier.sent]
    assert any("盤前就緒" in t and "波段" in t for t in titles)
    assert any("盤後摘要" in t and "波段" in t for t in titles)
    assert not any("EOD_FLATTEN" in t for t in titles)


async def test_run_serve_swing_carries_position_and_state_across_weekend(
    tmp_path: Path,
) -> None:
    calendar = TWSessionCalendar()
    day1 = date(2026, 1, 9)  # Friday
    day2 = calendar.next_trading_day(day1)  # Monday 2026-01-12
    # Build 6 prior days covering both day1's and day2's 5-day rolling windows.
    prior_days = calendar.previous_n_trading_days(day1, 5)
    bars_15m = _build_weekly_15m_bars("2330", prior_days, low="93", high="101", poc="100")
    # Also add flat day1 bars so day2's 5-day profile still builds cleanly.
    bars_15m.extend(_build_weekly_15m_bars("2330", [day1], low="93", high="101", poc="100"))

    day2_exit_tick = _trade(
        "2330",
        datetime(day2.year, day2.month, day2.day, 9, 5, tzinfo=TAIPEI_TZ),
        "104",
        10,
        buy=False,
    )
    clock = _FakeClock(datetime(2026, 1, 9, 8, 50, tzinfo=TAIPEI_TZ))
    rest = _FakeSwingRest(meta={"2330": _meta("2330")}, bars_15m={"2330": bars_15m})
    stream = _SessionFakeStream([_swing_entry_prints("2330", day1), [day2_exit_tick]], clock=clock)
    notifier = _RecordingNotifier()

    with IntradayJournal(tmp_path / "journal.db") as journal:
        # Seed pre-existing realized profit to verify zero daily reset across days.
        seeded = SwingRiskEngine(Decimal("100000"))
        seeded.state.realized_pnl = Decimal("2000")
        seeded.state.equity = Decimal("102000")
        seeded.state.high_water_mark = Decimal("102000")
        journal.upsert_portfolio_state(seeded.state, mode="swing")

        summaries = await run_serve(
            ["2330"],
            settings=_swing_settings(tmp_path),
            rest_client=rest,
            stream_client=stream,
            calendar=calendar,
            journal=journal,
            notifier=notifier,
            once=False,
            max_sessions=2,
            clock=clock,
            sleep=clock.sleep,
        )
        open_positions = journal.list_open_positions()
        trades = journal.list_trades(mode="SWING_LIVE")
        persisted_state = journal.get_portfolio_state(mode="swing")

    assert [s.trade_date for s in summaries] == [day1, day2]
    assert all(s.completed_session for s in summaries)
    assert open_positions == []
    assert len(trades) == 1
    assert trades[0].trade_date == day2
    assert trades[0].exit_price == Decimal("104")
    assert trades[0].exit_reason == "STOP_LOSS"
    assert persisted_state is not None
    # Realized PnL carries across weekend without resetting to 0!
    assert persisted_state.realized_pnl == Decimal("2000") + trades[0].net_pnl
    assert persisted_state.equity == Decimal("102000") + trades[0].net_pnl
    # Day 2 pre-market embed mentions held position 2330.
    start_embeds = [
        p["embeds"][0]
        for p in notifier.sent
        if "盤前就緒" in p["embeds"][0]["title"]
    ]
    assert len(start_embeds) == 2
    assert "2330" in str(start_embeds[1])
    assert "1 / 3" in str(start_embeds[1])


def test_cli_swing_mode_flags_backtest_output_and_journal_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calendar = TWSessionCalendar()
    day_trade = date(2026, 1, 9)
    prior_days = calendar.previous_n_trading_days(day_trade, 5)
    bars_15m = _build_weekly_15m_bars("2330", prior_days, low="93", high="101", poc="100")
    bars_60m = [
        _bar(
            "2330",
            datetime(day_trade.year, day_trade.month, day_trade.day, 9, 0, tzinfo=TAIPEI_TZ),
            60,
            "101",
            "108",
            "101",
            "107.5",
            500,
        )
    ]

    class _CtxFakeSwingRest(_FakeSwingRest):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(
                meta={"2330": _meta("2330")},
                bars_15m={"2330": bars_15m},
                bars_60m={"2330": bars_60m},
                intraday_60m={"2330": bars_60m},
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "test-key")
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STOCKPULSE_STRATEGY_MODE", "intraday")
    monkeypatch.setattr("stockpulse.cli.FugleRestClient", _CtxFakeSwingRest)

    runner = CliRunner()

    # --mode swing overrides env var on scan
    scan_res = runner.invoke(app, ["scan", "2330", "--mode", "swing", "--dry-run"])
    assert scan_res.exit_code == 0, scan_res.output
    assert "2330" in scan_res.output

    # --mode swing on backtest renders swing report fields
    bt_res = runner.invoke(
        app,
        [
            "backtest",
            "2330",
            "--start",
            "2026-01-09",
            "--end",
            "2026-01-09",
            "--mode",
            "swing",
            "--record",
        ],
    )
    assert bt_res.exit_code == 0, bt_res.output
    assert "Strategy Mode" in bt_res.output
    assert "swing" in bt_res.output
    assert "Open Positions" in bt_res.output
    assert "Ending Unrealized PnL" in bt_res.output
    assert "Drawdown Halts" in bt_res.output

    # journal accepts SWING_LIVE, SWING_BACKTEST, LIVE, BACKTEST, ALL
    for mode in ("SWING_LIVE", "SWING_BACKTEST", "LIVE", "BACKTEST", "ALL"):
        res = runner.invoke(app, ["journal", "--mode", mode])
        assert res.exit_code == 0, f"{mode}: {res.output}"

    bad_journal = runner.invoke(app, ["journal", "--mode", "INVALID"])
    assert bad_journal.exit_code != 0
    assert "SWING_LIVE" in bad_journal.output
    assert "SWING_BACKTEST" in bad_journal.output
    assert "ALL" in bad_journal.output

    # Invalid --mode rejected on scan / watch / serve / backtest
    assert runner.invoke(app, ["scan", "2330", "--mode", "invalid"]).exit_code != 0
    assert runner.invoke(app, ["watch", "2330", "--mode", "invalid"]).exit_code != 0
    assert runner.invoke(app, ["serve", "2330", "--mode", "invalid"]).exit_code != 0
    bad_bt = runner.invoke(
        app,
        ["backtest", "2330", "--start", "2026-01-09", "--end", "2026-01-09", "--mode", "invalid"],
    )
    assert bad_bt.exit_code != 0

    # serve --mode swing forwards StrategyMode.SWING
    captured_serve: dict = {}

    async def _fake_run_serve(symbols, **kwargs):
        captured_serve["mode"] = kwargs["settings"].strategy_mode
        return []

    monkeypatch.setattr("stockpulse.cli.run_serve", _fake_run_serve)
    serve_res = runner.invoke(app, ["serve", "2330", "--mode", "swing", "--once", "--dry-run"])
    assert serve_res.exit_code == 0, serve_res.output
    assert captured_serve["mode"] is StrategyMode.SWING

    # watch --mode swing vs --mode intraday selects matching risk engine
    captured_watch: list[tuple[StrategyMode, type]] = []

    async def _fake_run_watch(symbols, **kwargs):
        captured_watch.append((kwargs["settings"].strategy_mode, type(kwargs["risk_engine"])))
        return []

    monkeypatch.setattr("stockpulse.cli.run_watch", _fake_run_watch)
    from stockpulse.risk.engine import IntradayRiskEngine

    w_swing = runner.invoke(app, ["watch", "2330", "--mode", "swing", "--dry-run"])
    assert w_swing.exit_code == 0, w_swing.output
    w_intra = runner.invoke(app, ["watch", "2330", "--mode", "intraday", "--dry-run"])
    assert w_intra.exit_code == 0, w_intra.output
    assert captured_watch == [
        (StrategyMode.SWING, SwingRiskEngine),
        (StrategyMode.INTRADAY, IntradayRiskEngine),
    ]


def test_restore_swing_position_logs_degraded_and_raises_on_be_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from stockpulse.engine.swing_machine import SwingAuctionEngine
    from stockpulse.engine.volume_profile import VolumeProfile
    from stockpulse.runner import _restore_swing_position

    vp = VolumeProfile(
        bins={Decimal("98"): 100, Decimal("100"): 300, Decimal("102"): 100},
        poc=Decimal("100"),
        vah=Decimal("102"),
        val=Decimal("98"),
        total_volume=500,
    )
    engine = SwingAuctionEngine("2330", vp)
    pos = OpenSwingPosition(
        symbol="2330",
        entry_date=date(2026, 1, 9),
        entry_price=Decimal("105"),
        stop_price=Decimal("105"),
        shares=100,
        cost_basis=Decimal("10505"),
        risk_amount=Decimal("0"),
    )
    meta = TickerMeta(
        symbol="2330",
        name="TSMC",
        reference_price=Decimal("105"),
        limit_up_price=Decimal("115.5"),
        limit_down_price=Decimal("94.5"),
        board_lot=1000,
    )

    def _boom(*args, **kwargs):
        raise ValueError("be unreachable")

    monkeypatch.setattr("stockpulse.runner.compute_cost_adjusted_be", _boom)
    with caplog.at_level("WARNING"), pytest.raises(ValueError, match="be unreachable"):
        _restore_swing_position(engine, pos, meta, AppSettings())

    assert "status=DEGRADED" in caplog.text
    assert engine.active_position is None


def test_process_swing_live_events_resyncs_engine_when_exit_rejected(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from stockpulse.engine.state_machine import SignalEvent
    from stockpulse.engine.swing_machine import SwingAuctionEngine
    from stockpulse.engine.volume_profile import VolumeProfile
    from stockpulse.market.models import OrderflowMode
    from stockpulse.runner import _process_swing_live_events

    vp = VolumeProfile(
        bins={Decimal("98"): 100, Decimal("100"): 300, Decimal("102"): 100},
        poc=Decimal("100"),
        vah=Decimal("102"),
        val=Decimal("98"),
        total_volume=500,
    )
    engine = SwingAuctionEngine("2330", vp)
    risk = SwingRiskEngine(Decimal("100000"))
    pos = OpenSwingPosition(
        symbol="2330",
        entry_date=date(2026, 1, 9),
        entry_price=Decimal("105"),
        stop_price=Decimal("100"),
        shares=100,
        cost_basis=Decimal("10505"),
        risk_amount=Decimal("540"),
    )
    risk.register_open_position(pos)
    # Simulate engine already having called mark_position_closed() when emitting an exit
    engine.mark_position_closed()

    meta = TickerMeta(
        symbol="2330",
        name="TSMC",
        reference_price=Decimal("105"),
        limit_up_price=Decimal("115.5"),
        limit_down_price=Decimal("94.5"),
        board_lot=1000,
    )
    same_day_exit = SignalEvent(
        timestamp=datetime(2026, 1, 9, 10, 30, tzinfo=TAIPEI_TZ),
        symbol="2330",
        event_type=SignalEventType.STOP_LOSS,
        side=TradeSide.LONG,
        price=Decimal("100"),
        orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        stop_price=Decimal("100"),
        reason="rejected_t0_test",
    )

    with IntradayJournal(tmp_path / "journal.db") as journal, caplog.at_level("WARNING"):
        _process_swing_live_events(
            [same_day_exit],
            meta_by_symbol={"2330": meta},
            engines={"2330": engine},
            entry_times={},
            emitted_events=[],
            risk_engine=risk,
            journal=journal,
            notifier=DiscordNotifier(""),
            settings=AppSettings(data_dir=tmp_path),
            dry_run=True,
            halted_notified=False,
        )

    assert "status=DEGRADED" in caplog.text
    assert "2330" in risk.state.open_positions
    assert engine.active_position is not None
    assert engine.active_position.entry_price == Decimal("105")
    assert engine.active_position.stop_price == Decimal("100")


def test_cli_swing_mode_preserves_odd_lot_and_skips_intraday_auto_select(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from stockpulse.cli import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("STOCKPULSE_ALLOW_ODD_LOT", raising=False)
    monkeypatch.setenv("STOCKPULSE_FUGLE_API_KEY", "test-key")
    monkeypatch.setenv("STOCKPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STOCKPULSE_SYMBOLS", "2330")
    monkeypatch.setenv("STOCKPULSE_AUTO_SELECT_SYMBOLS", "true")

    captured: dict[str, object] = {}

    async def _fake_run_serve(symbols, **kwargs):
        captured["symbols"] = list(symbols)
        captured["auto_select"] = kwargs["auto_select_symbols"]
        captured["allow_odd_lot"] = kwargs["settings"].allow_odd_lot
        return []

    monkeypatch.setattr("stockpulse.cli.run_serve", _fake_run_serve)
    runner = CliRunner()

    res = runner.invoke(app, ["serve", "--mode", "swing", "--once", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert captured["symbols"] == ["2330"]
    assert captured["auto_select"] is False
    assert captured["allow_odd_lot"] is True

    # Explicit --auto-select in swing mode is rejected cleanly.
    bad = runner.invoke(app, ["serve", "--mode", "swing", "--auto-select", "--once"])
    assert bad.exit_code != 0
    assert "intraday mode only" in bad.output

    # Switching from STOCKPULSE_STRATEGY_MODE=swing to --mode intraday restores allow_odd_lot=False.
    monkeypatch.setenv("STOCKPULSE_STRATEGY_MODE", "swing")
    res_intra = runner.invoke(app, ["serve", "--mode", "intraday", "--once", "--dry-run"])
    assert res_intra.exit_code == 0, res_intra.output
    assert captured["allow_odd_lot"] is False
    assert captured["auto_select"] is True


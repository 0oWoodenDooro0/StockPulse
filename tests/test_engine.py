from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from stockpulse.engine.orderflow import (
    BarOrderflowProxy,
    BigTradeEvent,
    OrderflowTracker,
    classify_aggressor,
    is_full_body_confirmation,
)
from stockpulse.engine.state_machine import (
    ActivePositionPlan,
    EngineState,
    SignalEventType,
    SymbolAuctionEngine,
)
from stockpulse.engine.volume_profile import (
    VolumeProfile,
    build_volume_profile_from_bars,
    build_volume_profile_from_trades,
    find_impulse_lvns,
)
from stockpulse.market import (
    TAIPEI_TZ,
    AggressorSide,
    CandleBar,
    OrderflowMode,
    TradePrint,
    TradeSide,
    is_valid_tick,
    step_ticks,
)


def _ts(hour: int, minute: int, second: int = 0, day: int = 16) -> datetime:
    """Create a valid XTAI trading day timestamp (2026-12-16 is Wednesday)."""
    return datetime(2026, 12, day, hour, minute, second, tzinfo=TAIPEI_TZ)


def _bar(
    minute: int,
    open_: str,
    high: str,
    low: str,
    close: str,
    volume: int,
    *,
    hour: int = 9,
    timeframe: int = 1,
    symbol: str = "2330",
    day: int = 16,
) -> CandleBar:
    return CandleBar(
        symbol=symbol,
        timestamp=_ts(hour, minute, day=day),
        timeframe_minutes=timeframe,
        open=Decimal(open_),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(close),
        volume=volume,
    )


def _trade(
    minute: int,
    price: str,
    size: int,
    *,
    hour: int = 9,
    second: int = 0,
    bid: str | None = None,
    ask: str | None = None,
    is_trial: bool = False,
    serial: int | None = None,
    symbol: str = "2330",
    day: int = 16,
    volume: int = 0,
) -> TradePrint:
    return TradePrint(
        symbol=symbol,
        timestamp=_ts(hour, minute, second, day=day),
        price=Decimal(price),
        size=size,
        volume=volume,
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        is_trial=is_trial,
        serial=serial,
    )


class TestVolumeProfile:
    def test_from_bars_returns_none_when_empty_or_zero_volume(self) -> None:
        assert build_volume_profile_from_bars([]) is None
        assert build_volume_profile_from_bars([_bar(0, "100", "101", "99.5", "100.5", 0)]) is None

    def test_from_bars_conserves_volume_and_puts_remainder_on_close(self) -> None:
        # 100.0, 100.5, 101.0 -> 3 ticks. volume=10 -> base=3 each, remainder=1 on close=101.0
        bar = _bar(0, "100.0", "101.0", "100.0", "101.0", 10)
        vp = build_volume_profile_from_bars([bar])
        assert isinstance(vp, VolumeProfile)
        assert vp.total_volume == 10
        assert sum(vp.bins.values()) == 10
        assert vp.bins[Decimal("100")] == 3
        assert vp.bins[Decimal("100.5")] == 3
        assert vp.bins[Decimal("101")] == 4
        assert vp.poc == Decimal("101")
        assert vp.val <= vp.poc <= vp.vah
        assert vp.va_width == vp.vah - vp.val
        assert all(is_valid_tick(p) for p in vp.bins)

    def test_from_bars_computes_70pct_value_area_and_decimal_poc(self) -> None:
        # Construct clear bell-like volume across 100.0..103.0 (0.5 ticks)
        bars = [
            _bar(0, "100.0", "100.0", "100.0", "100.0", 5),
            _bar(1, "100.5", "100.5", "100.5", "100.5", 10),
            _bar(2, "101.0", "101.0", "101.0", "101.0", 20),
            _bar(3, "101.5", "101.5", "101.5", "101.5", 40),  # POC
            _bar(4, "102.0", "102.0", "102.0", "102.0", 15),
            _bar(5, "102.5", "102.5", "102.5", "102.5", 7),
            _bar(6, "103.0", "103.0", "103.0", "103.0", 3),
        ]
        # Total = 100, 70% = 70.
        # POC=101.5 (40). Expand comparing adjacent 2-tick sums:
        # up (102.0+102.5) = 22, down (101.0+100.5) = 30 -> add down -> 40+30=70 >= 70.
        # VA = [100.5, 101.5], width = 1.0
        vp = build_volume_profile_from_bars(bars)
        assert vp is not None
        assert vp.total_volume == 100
        assert vp.poc == Decimal("101.5")
        assert vp.val == Decimal("100.5")
        assert vp.vah == Decimal("101.5")
        assert vp.va_width == Decimal("1.0")
        va_vol = sum(v for p, v in vp.bins.items() if vp.val <= p <= vp.vah)
        assert Decimal(va_vol) >= Decimal(vp.total_volume) * Decimal("0.70")

    def test_from_bars_poc_tie_breaks_closest_to_vwap(self) -> None:
        # 100.0 (vol 10), 100.5 (vol 10), 102.0 (vol 2) -> VWAP = (1000+1005+204)/22 = 100.409...
        # Tied POC candidates: 100.0 (dist 0.409) and 100.5 (dist 0.091) -> 100.5 wins
        bars = [
            _bar(0, "100.0", "100.0", "100.0", "100.0", 10),
            _bar(1, "100.5", "100.5", "100.5", "100.5", 10),
            _bar(2, "102.0", "102.0", "102.0", "102.0", 2),
        ]
        vp = build_volume_profile_from_bars(bars)
        assert vp is not None
        assert vp.poc == Decimal("100.5")

    def test_from_bars_crosses_tw_tick_band_boundary(self) -> None:
        # 99.9 -> 100.0 -> 100.5 (3 valid TW ticks across 100.0 boundary)
        bar = _bar(0, "99.9", "100.5", "99.9", "100.0", 9)
        vp = build_volume_profile_from_bars([bar])
        assert vp is not None
        assert sorted(vp.bins.keys()) == [Decimal("99.9"), Decimal("100"), Decimal("100.5")]
        assert all(v == 3 for v in vp.bins.values())

    def test_from_trades_filters_trial_and_closing_serial(self) -> None:
        trades = [
            _trade(0, "100.0", 500, is_trial=True),
            _trade(1, "100.5", 300, serial=99999999),
            _trade(2, "101.0", 10),
            _trade(3, "101.5", 20),
            _trade(4, "101.5", 15),
        ]
        vp = build_volume_profile_from_trades(trades)
        assert vp is not None
        assert vp.total_volume == 45
        assert Decimal("100") not in vp.bins
        assert Decimal("100.5") not in vp.bins
        assert vp.poc == Decimal("101.5")

        only_trial = [_trade(0, "100.0", 500, is_trial=True)]
        assert build_volume_profile_from_trades(only_trial) is None

    def test_find_impulse_lvns_detects_q1_strict_local_minima_exclusive_endpoints(self) -> None:
        # Impulse from 100.0 (start) to 104.0 (end); inner bins: 100.5..103.5 (7 bins)
        # Active vols: [40, 5, 35, 30, 8, 50, 45]
        # Sorted active: [5, 8, 30, 35, 40, 45, 50] -> Q1 (25th pct) = 19.0
        # Local minima <= Q1: 101.0 (vol 5), 102.5 (vol 8). Endpoints excluded.
        bins = {
            Decimal("100"): 2,  # endpoint low, MUST be excluded
            Decimal("100.5"): 40,
            Decimal("101"): 5,  # LVN
            Decimal("101.5"): 35,
            Decimal("102"): 30,
            Decimal("102.5"): 8,  # LVN
            Decimal("103"): 50,
            Decimal("103.5"): 45,
            Decimal("104"): 1,  # endpoint high, MUST be excluded
        }
        vp = VolumeProfile(
            poc=Decimal("103"),
            vah=Decimal("103.5"),
            val=Decimal("100.5"),
            total_volume=sum(bins.values()),
            bins=bins,
        )
        assert find_impulse_lvns(vp, Decimal("100"), Decimal("104")) == [
            Decimal("101"),
            Decimal("102.5"),
        ]
        # Reversed (downward impulse) gives same ordered LVNs
        assert find_impulse_lvns(vp, Decimal("104"), Decimal("100")) == [
            Decimal("101"),
            Decimal("102.5"),
        ]

    def test_find_impulse_lvns_flat_or_short_range_returns_empty(self) -> None:
        bins = {Decimal("100"): 10, Decimal("100.5"): 10, Decimal("101"): 10}
        vp = VolumeProfile(
            poc=Decimal("100.5"),
            vah=Decimal("101"),
            val=Decimal("100"),
            total_volume=30,
            bins=bins,
        )
        assert find_impulse_lvns(vp, Decimal("100"), Decimal("101")) == []
        assert find_impulse_lvns(vp, Decimal("100"), Decimal("100")) == []
        flat_bins = {
            Decimal("100"): 10,
            Decimal("100.5"): 10,
            Decimal("101"): 10,
            Decimal("101.5"): 10,
            Decimal("102"): 10,
        }
        vp_flat = VolumeProfile(
            poc=Decimal("101"),
            vah=Decimal("102"),
            val=Decimal("100"),
            total_volume=50,
            bins=flat_bins,
        )
        assert find_impulse_lvns(vp_flat, Decimal("100"), Decimal("102")) == []


class TestOrderflow:
    @pytest.mark.parametrize(
        ("price", "bid", "ask", "prev", "expected"),
        [
            (Decimal("100.5"), Decimal("100.0"), Decimal("100.5"), None, AggressorSide.BUY),
            (Decimal("101.0"), Decimal("100.0"), Decimal("100.5"), None, AggressorSide.BUY),
            (Decimal("100.0"), Decimal("100.0"), Decimal("100.5"), None, AggressorSide.SELL),
            (Decimal("99.5"), Decimal("100.0"), Decimal("100.5"), None, AggressorSide.SELL),
            # Mid-quote or missing quotes -> tick rule fallback
            (
                Decimal("100.5"),
                Decimal("100.0"),
                Decimal("101.0"),
                Decimal("100.0"),
                AggressorSide.BUY,
            ),
            (
                Decimal("100.5"),
                Decimal("100.0"),
                Decimal("101.0"),
                Decimal("101.0"),
                AggressorSide.SELL,
            ),
            (Decimal("100.5"), None, None, Decimal("100.0"), AggressorSide.BUY),
            (Decimal("100.5"), None, None, Decimal("101.0"), AggressorSide.SELL),
            (Decimal("100.5"), None, None, Decimal("100.5"), AggressorSide.NEUTRAL),
            (Decimal("100.5"), None, None, None, AggressorSide.NEUTRAL),
        ],
    )
    def test_classify_aggressor(
        self,
        price: Decimal,
        bid: Decimal | None,
        ask: Decimal | None,
        prev: Decimal | None,
        expected: AggressorSide,
    ) -> None:
        assert classify_aggressor(price, bid, ask, prev) == expected

    def test_tracker_filters_trial_updates_cvd_and_detects_outlier_online(self) -> None:
        tracker = OrderflowTracker("2330")  # defaults: min_samples=30, z_threshold=3.5
        # Trial and closing auction prints ignored completely
        assert tracker.ingest_trade(_trade(0, "100.0", 5000, is_trial=True)) is None
        assert tracker.ingest_trade(_trade(0, "100.0", 5000, serial=99999999)) is None
        assert tracker.cvd == 0
        assert tracker.observed_count == 0

        # Feed 30 baseline trades with modest variance around 5..12 lots (alternating BUY/SELL)
        sizes = [5 + (i % 8) for i in range(30)]
        for i, sz in enumerate(sizes):
            is_buy = i % 2 == 0
            ev = tracker.ingest_trade(
                _trade(
                    1,
                    "100.5" if is_buy else "100.0",
                    sz,
                    second=i,
                    bid="100.0",
                    ask="100.5",
                )
            )
            assert ev is None

        expected_cvd = sum(sz if i % 2 == 0 else -sz for i, sz in enumerate(sizes))
        assert tracker.cvd == expected_cvd
        assert tracker.observed_count == 30

        # Normal trade (size=15) is NOT an outlier
        assert tracker.ingest_trade(_trade(2, "100.5", 15, bid="100.0", ask="100.5")) is None

        # Huge buy print (size=200) exceeds P99 AND log-MAD Z >= 3.5 strictly vs prior prints
        ev = tracker.ingest_trade(_trade(2, "100.5", 200, second=5, bid="100.0", ask="100.5"))
        assert isinstance(ev, BigTradeEvent)
        assert ev.aggressor == AggressorSide.BUY
        assert ev.price == Decimal("100.5")
        assert ev.size == 200
        assert ev.modified_z_score >= 3.5
        assert tracker.cvd == expected_cvd + 15 + 200

    def test_tracker_constant_size_stream_mad_zero_fallback(self) -> None:
        tracker = OrderflowTracker("2330")
        for i in range(30):
            assert (
                tracker.ingest_trade(_trade(0, "100.5", 10, second=i, bid="100.0", ask="100.5"))
                is None
            )
        # Slightly larger than max (15 < 2 * median=20) should NOT trigger
        assert tracker.ingest_trade(_trade(1, "100.5", 15, bid="100.0", ask="100.5")) is None
        # True spike (50 > max and >= 2 * median) triggers even when MAD == 0
        ev = tracker.ingest_trade(_trade(1, "100.5", 50, second=1, bid="100.0", ask="100.5"))
        assert ev is not None
        assert ev.modified_z_score >= 3.5
        assert ev.size == 50

    def test_tracker_no_outlier_before_min_samples(self) -> None:
        tracker = OrderflowTracker("2330")
        for i in range(29):
            sz = 10000 if i == 28 else 5
            assert (
                tracker.ingest_trade(_trade(0, "100.5", sz, second=i, bid="100.0", ask="100.5"))
                is None
            )

    def test_bar_orderflow_proxy_delta_cvd_and_outlier(self) -> None:
        proxy = BarOrderflowProxy("2330")  # default min_samples=20, z_threshold=3.5
        # Flat bar (H == L) -> delta 0
        assert proxy.ingest_bar(_bar(0, "100.0", "100.0", "100.0", "100.0", 50)) is None
        assert proxy.cvd == 0
        assert proxy.last_delta == 0

        # Bullish bar closing at high: delta = +volume
        assert proxy.ingest_bar(_bar(1, "100.0", "101.0", "100.0", "101.0", 40)) is None
        assert proxy.last_delta == 40
        assert proxy.cvd == 40

        # Bearish bar closing at low: delta = -volume
        assert proxy.ingest_bar(_bar(2, "101.0", "101.0", "100.0", "100.0", 60)) is None
        assert proxy.last_delta == -60
        assert proxy.cvd == -20

        # Fill up to 20 baseline bars
        for i in range(3, 20):
            bar = _bar(i, "100.0", "101.0", "100.0", "100.5", 45 + (i % 10))
            assert proxy.ingest_bar(bar) is None
        assert proxy.observed_count == 20

        # Outlier volume bar closing at high
        ev = proxy.ingest_bar(_bar(20, "100.0", "102.0", "100.0", "102.0", 500))
        assert isinstance(ev, BigTradeEvent)
        assert ev.aggressor == AggressorSide.BUY
        assert ev.modified_z_score >= 3.5

    def test_orderflow_zero_lookahead_perturbation(self) -> None:
        base_trades = [
            _trade(0, "100.5", 5 + (i % 6), second=i, bid="100.0", ask="100.5") for i in range(35)
        ]
        # Mutate trades AFTER index 31 drastically
        mutated_trades = list(base_trades[:32]) + [
            _trade(1, "100.0", 999999, second=i, bid="100.0", ask="100.5") for i in range(3)
        ]
        t1 = OrderflowTracker("2330")
        t2 = OrderflowTracker("2330")
        res1 = [t1.ingest_trade(tr) for tr in base_trades[:32]]
        res2 = [t2.ingest_trade(tr) for tr in mutated_trades[:32]]
        assert res1 == res2
        assert t1.cvd == t2.cvd
        # Continue feeding remaining trades
        for tr in base_trades[32:]:
            t1.ingest_trade(tr)
        for tr in mutated_trades[32:]:
            t2.ingest_trade(tr)
        assert t1.cvd != t2.cvd

    @pytest.mark.parametrize(
        ("open_", "high", "low", "close", "side", "lvn", "expected"),
        [
            # Strong bullish: body=1.5, range=2.0, wicks=0.5 -> 1.5 > 0.5, close > lvn
            ("100.0", "101.5", "99.5", "101.5", TradeSide.LONG, Decimal("100.5"), True),
            # Exact 50% body == wicks -> MUST be False (strict inequality!)
            ("100.0", "101.5", "99.5", "101.0", TradeSide.LONG, Decimal("100.5"), False),
            # Strong body but closes AT or BELOW lvn -> False
            ("100.0", "101.0", "100.0", "101.0", TradeSide.LONG, Decimal("101.0"), False),
            # Bearish bar cannot confirm LONG
            ("101.5", "101.5", "100.0", "100.0", TradeSide.LONG, Decimal("99.5"), False),
            # Doji (zero range) -> False
            ("100.5", "100.5", "100.5", "100.5", TradeSide.LONG, Decimal("100.0"), False),
            # Strong bearish confirming SHORT below lvn
            ("101.5", "102.0", "100.0", "100.0", TradeSide.SHORT, Decimal("101.0"), True),
            # Strong bearish but closes AT lvn -> False
            ("102.0", "102.0", "100.5", "100.5", TradeSide.SHORT, Decimal("100.5"), False),
        ],
    )
    def test_is_full_body_confirmation(
        self,
        open_: str,
        high: str,
        low: str,
        close: str,
        side: TradeSide,
        lvn: Decimal,
        expected: bool,
    ) -> None:
        bar = _bar(0, open_, high, low, close, 100)
        assert is_full_body_confirmation(bar, side, lvn) is expected


def _make_prior_profile(
    val: str = "100.0", poc: str = "101.0", vah: str = "102.0"
) -> VolumeProfile:
    v_lo, v_poc, v_hi = Decimal(val), Decimal(poc), Decimal(vah)
    bins = {v_lo: 20, v_poc: 60, v_hi: 20}
    return VolumeProfile(
        poc=v_poc,
        vah=v_hi,
        val=v_lo,
        total_volume=100,
        bins=bins,
    )


def _seed_tick_baseline(engine: SymbolAuctionEngine, minute: int = 0) -> None:
    """Feed 30 small alternating prints (positive net delta) so outlier stats are warm."""
    for i in range(30):
        is_buy = i % 3 != 0  # 20 buys, 10 sells -> positive CVD
        sz = 5 + (i % 6)
        engine.on_trade(
            _trade(
                minute,
                "102.5" if is_buy else "102.0",
                sz,
                second=i,
                bid="102.0",
                ask="102.5",
            )
        )


def _build_impulse_1m_bars_with_lvn(engine: SymbolAuctionEngine, start_min: int = 5) -> None:
    """Create 1m bars from 102.0 to 105.0 with a deep LVN strictly at 103.5."""
    # Bins 102..105 (0.5 ticks): 102.5(high), 103.0(high), 103.5(LVN), 104.0(high), 104.5(high)
    spec = [
        ("102.0", "103.0", "102.0", "103.0", 240),  # 80/tick across 102.0, 102.5, 103.0
        ("103.0", "103.0", "103.0", "103.0", 60),  # extra on 103.0
        ("103.5", "103.5", "103.5", "103.5", 5),  # sharp trough (LVN) at 103.5
        ("104.0", "105.0", "104.0", "105.0", 240),  # 80/tick across 104.0, 104.5, 105.0
    ]
    for offset, (o, h, lo, c, vol) in enumerate(spec):
        engine.on_1m_bar(_bar(start_min + offset, o, h, lo, c, vol))


class TestSymbolAuctionEngine:
    def test_full_long_tick_flow_emits_out_of_balance_lvn_alert_and_entry_trigger(self) -> None:
        # va_width = 3.0 -> 2 * va_width = 6.0 so session range 4.5 stays in POC-target mode.
        prior = _make_prior_profile("99.0", "100.5", "102.0")
        engine = SymbolAuctionEngine(
            symbol="2330",
            prior_profile=prior,
            prior_pocs=[Decimal("100.5"), Decimal("106.0")],  # 106.0 is untouched ahead POC
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            lvn_proximity_ticks=1,
        )
        assert engine.state == EngineState.BALANCED

        # Staying inside VA keeps BALANCED
        assert engine.on_5m_bar(_bar(0, "100.5", "101.5", "100.5", "101.5", 50, timeframe=5)) == []
        assert engine.state == EngineState.BALANCED

        # Seed positive delta baseline ticks
        _seed_tick_baseline(engine, minute=1)

        # 5m breakout bar closing above VAH (102.0) with positive CVD -> OUT_OF_BALANCE
        ev_oob = engine.on_5m_bar(_bar(5, "101.5", "103.0", "101.5", "102.5", 100, timeframe=5))
        assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]
        assert ev_oob[0].side == TradeSide.LONG
        assert ev_oob[0].target_poc == Decimal("106.0")
        assert ev_oob[0].is_trend_extension is False
        assert engine.state == EngineState.IMBALANCE_LONG

        # Build impulse 1m bars leaving a clear LVN at 103.5
        _build_impulse_1m_bars_with_lvn(engine, start_min=6)
        engine.on_5m_bar(_bar(10, "102.5", "105.0", "102.5", "104.5", 200, timeframe=5))
        assert Decimal("103.5") in engine.active_lvns

        # Price pulls back to 103.5 -> LVN_ALERT
        alert_events = engine.on_trade(_trade(11, "103.5", 8, second=0, bid="103.5", ask="104.0"))
        assert [e.event_type for e in alert_events] == [SignalEventType.LVN_ALERT]
        assert alert_events[0].lvn_price == Decimal("103.5")
        assert engine.state == EngineState.LVN_ALERT_LONG

        # Absorption: counter-trend SELL prints at LVN that fail to close 1m bar below 103.5
        engine.on_trade(_trade(11, "103.5", 10, second=5, bid="103.5", ask="104.0"))
        # Pro-trend BUY Outlier Big Trade at 104.0 (structural stop anchors below LVN/retest low)
        engine.on_trade(_trade(11, "104.0", 300, second=15, bid="103.5", ask="104.0"))

        # Weak doji candle does NOT trigger entry
        assert engine.on_1m_bar(_bar(11, "104.0", "104.5", "103.5", "104.0", 318)) == []

        # Completed Full-Body Confirmation 1m candle closing above LVN 103.5 triggers ENTRY
        # Wait: feed another pro-trend big trade? The absorbed big trade should persist until
        # confirmed on the completing 1m bar or consumed!
        # Let's check with a strong bullish bar at min 12
        entry_events = engine.on_1m_bar(_bar(12, "103.5", "105.0", "103.5", "105.0", 120))
        assert [e.event_type for e in entry_events] == [SignalEventType.ENTRY_TRIGGER]
        ev = entry_events[0]
        assert ev.side == TradeSide.LONG
        assert ev.stop_price == step_ticks(Decimal("103.5"), -1)
        assert ev.stop_price == Decimal("103.0")
        assert is_valid_tick(ev.stop_price)
        assert ev.target_poc == Decimal("106.0")
        assert ev.is_trend_extension is False
        assert ev.lvn_price == Decimal("103.5")

        # Duplicate next full-body bar does NOT re-fire without a fresh big trade
        assert engine.on_1m_bar(_bar(13, "104.5", "105.5", "104.5", "105.5", 100)) == []

    def test_short_blocked_when_not_allow_short_or_cannot_day_trade(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")
        for allow_short, can_dt in [(False, True), (True, False), (False, False)]:
            eng = SymbolAuctionEngine(
                symbol="2330",
                prior_profile=prior,
                allow_short=allow_short,
                can_day_trade=can_dt,
                orderflow_mode=OrderflowMode.BAR_PROXY,
            )
            evs = eng.on_5m_bar(_bar(5, "100.5", "100.5", "98.5", "98.5", 200, timeframe=5))
            assert evs == []
            assert eng.state == EngineState.BALANCED

    def test_short_bar_proxy_flow_and_stop_one_tick_above_big_trade(self) -> None:
        # Keep prices >= 100.0 (uniform 0.5 TW ticks) with va_width = 3.0 (2x = 6.0).
        prior = _make_prior_profile("104.0", "105.5", "107.0")
        engine = SymbolAuctionEngine(
            symbol="2330",
            prior_profile=prior,
            prior_pocs=[Decimal("99.0"), Decimal("105.5")],
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        # 5m breakdown below VAL 104.0 with bearish close (negative proxy delta)
        ev_oob = engine.on_5m_bar(_bar(5, "104.5", "104.5", "103.0", "103.0", 150, timeframe=5))
        assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]
        assert ev_oob[0].side == TradeSide.SHORT
        assert ev_oob[0].target_poc == Decimal("99.0")

        # Seed 20 1m bars forming downward impulse 104.0 -> 101.0 with sharp LVN at 102.5
        for i in range(20):
            if i < 9:
                engine.on_1m_bar(_bar(6 + i, "104.0", "104.0", "103.0", "103.5", 50 + (i % 5)))
            elif i == 9:
                engine.on_1m_bar(_bar(6 + i, "102.5", "102.5", "102.5", "102.5", 2))
            else:
                engine.on_1m_bar(_bar(6 + i, "102.0", "102.0", "101.0", "101.5", 50 + (i % 5)))

        engine.on_5m_bar(_bar(30, "103.0", "103.0", "101.0", "101.5", 200, timeframe=5))
        assert Decimal("102.5") in engine.active_lvns

        # Counter-trend BUY bar retesting 102.5 (fails to close above 102.5!)
        ev_retest = engine.on_1m_bar(_bar(31, "102.0", "102.5", "102.0", "102.5", 60))
        assert any(e.event_type == SignalEventType.LVN_ALERT for e in ev_retest)

        # Pro-trend SELL outlier volume bar (volume=500) closing strongly below LVN 102.5
        ev_entry = engine.on_1m_bar(_bar(32, "102.5", "102.5", "101.5", "101.5", 500))
        entries = [e for e in ev_entry if e.event_type == SignalEventType.ENTRY_TRIGGER]
        assert len(entries) == 1
        assert entries[0].side == TradeSide.SHORT
        # Structural stop sits 1 tick above max(big_trade, active_lvn, retest_extreme) = 102.5
        assert entries[0].stop_price == step_ticks(Decimal("102.5"), 1)
        assert entries[0].stop_price == Decimal("103.0")
        assert entries[0].stop_price is not None
        assert is_valid_tick(entries[0].stop_price)
        assert entries[0].target_poc == Decimal("99.0")

    def test_long_bar_proxy_structural_stop_anchors_below_retest_wick_and_lvn(self) -> None:
        prior = _make_prior_profile("99.0", "100.5", "102.0")
        engine = SymbolAuctionEngine(
            symbol="2303",
            prior_profile=prior,
            prior_pocs=[Decimal("100.5"), Decimal("108.0")],
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        ev_oob = engine.on_5m_bar(_bar(5, "101.5", "103.0", "101.5", "102.5", 150, timeframe=5))
        assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]

        for i in range(20):
            if i < 9:
                engine.on_1m_bar(_bar(6 + i, "102.5", "103.0", "102.5", "103.0", 50 + (i % 5)))
            elif i == 9:
                engine.on_1m_bar(_bar(6 + i, "103.5", "103.5", "103.5", "103.5", 2))
            else:
                engine.on_1m_bar(_bar(6 + i, "104.0", "105.0", "104.0", "104.5", 50 + (i % 5)))

        engine.on_5m_bar(_bar(30, "102.5", "105.0", "102.5", "104.5", 200, timeframe=5))
        assert Decimal("103.5") in engine.active_lvns

        # Counter-trend pullback bar wicks down to 103.0 while closing at LVN 103.5 (negative delta)
        ev_retest = engine.on_1m_bar(_bar(31, "104.5", "104.5", "103.0", "103.5", 60))
        assert any(e.event_type == SignalEventType.LVN_ALERT for e in ev_retest)

        # Full-body pro-trend outlier BUY bar closing at 105.0 -> stop must be 1 tick below 103.0
        ev_entry = engine.on_1m_bar(_bar(32, "103.5", "105.0", "103.5", "105.0", 500))
        entries = [e for e in ev_entry if e.event_type == SignalEventType.ENTRY_TRIGGER]
        assert len(entries) == 1
        assert entries[0].price == Decimal("105.0")
        assert entries[0].stop_price == Decimal("102.5")
        assert entries[0].stop_price is not None
        assert entries[0].lvn_price is not None
        assert entries[0].stop_price < entries[0].lvn_price

    def test_incomplete_trigger_does_not_fire_without_absorption_or_big_trade(self) -> None:
        prior = _make_prior_profile("99.0", "100.5", "102.0")
        eng = SymbolAuctionEngine(
            symbol="2330",
            prior_profile=prior,
            prior_pocs=[Decimal("100.5"), Decimal("106.0")],
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            lvn_proximity_ticks=1,
        )
        _seed_tick_baseline(eng, minute=1)
        eng.on_5m_bar(_bar(5, "101.5", "103.0", "101.5", "102.5", 100, timeframe=5))
        _build_impulse_1m_bars_with_lvn(eng, start_min=6)
        eng.on_5m_bar(_bar(10, "102.5", "105.0", "102.5", "104.5", 200, timeframe=5))

        # Touch LVN with BUY print only (no counter-trend SELL absorption) + big BUY trade
        eng.on_trade(_trade(11, "103.5", 8, second=0, bid="103.0", ask="103.5"))
        eng.on_trade(_trade(11, "104.0", 300, second=5, bid="103.5", ask="104.0"))
        assert eng.state == EngineState.LVN_ALERT_LONG
        assert eng.on_1m_bar(_bar(11, "103.5", "105.0", "103.5", "105.0", 308)) == []

        # Absorption occurs (SELL print), but close breaks strictly below LVN -> resets retest
        eng.on_trade(_trade(12, "103.5", 10, second=0, bid="103.5", ask="104.0"))
        eng.on_trade(_trade(12, "104.0", 350, second=5, bid="103.5", ask="104.0"))
        assert eng.on_1m_bar(_bar(12, "104.0", "104.0", "103.0", "103.0", 360)) == []

        # Subsequent full-body candle without a fresh big trade + absorption does NOT fire
        assert eng.on_1m_bar(_bar(13, "103.5", "105.0", "103.5", "105.0", 80)) == []

    def test_trend_extension_when_no_ahead_poc_or_range_gt_2x_va_width(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")  # va_width = 2.0
        # Case A: only prior_profile.poc (101.0) which is BELOW breakout -> no ahead POC
        eng_no_poc = SymbolAuctionEngine("2330", prior_profile=prior)
        evs = eng_no_poc.on_5m_bar(_bar(5, "101.5", "103.0", "101.5", "103.0", 200, timeframe=5))
        # No tick CVD yet in TICK_AGGRESSOR mode -> stays balanced; use BAR_PROXY
        assert evs == []

        eng_a = SymbolAuctionEngine(
            "2330", prior_profile=prior, orderflow_mode=OrderflowMode.BAR_PROXY
        )
        evs_a = eng_a.on_5m_bar(_bar(5, "101.5", "103.0", "101.5", "103.0", 200, timeframe=5))
        assert evs_a[0].is_trend_extension is True
        assert evs_a[0].target_poc is None

        # Case B: ahead POC exists (110.0), but session range 104.5 - 100.0 = 4.5 > 2 * 2.0 = 4.0
        eng_b = SymbolAuctionEngine(
            "2330",
            prior_profile=prior,
            prior_pocs=[Decimal("110.0")],
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        evs_b = eng_b.on_5m_bar(_bar(5, "100.0", "104.5", "100.0", "104.0", 200, timeframe=5))
        assert evs_b[0].is_trend_extension is True
        assert evs_b[0].target_poc is None

    def test_position_lifecycle_be_tp_poc_stop_trailing_and_eod_flatten(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")

        # 1) MOVE_TO_BE + update_stop_price + TAKE_PROFIT_POC
        eng_tp = SymbolAuctionEngine("2330", prior_profile=prior, prior_pocs=[Decimal("108.0")])
        eng_tp.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("103.0"),
                initial_stop_price=Decimal("103.0"),
                retest_extreme=Decimal("105.0"),
                target_poc=Decimal("108.0"),
                is_trend_extension=False,
            )
        )
        be_evs = eng_tp.on_trade(_trade(10, "105.5", 5, bid="105.0", ask="105.5"))
        assert [e.event_type for e in be_evs] == [SignalEventType.MOVE_TO_BE]
        eng_tp.update_stop_price(Decimal("104.5"), moved_to_be=True)
        assert eng_tp.position is not None
        assert eng_tp.position.stop_price == Decimal("104.5")
        assert eng_tp.position.moved_to_be is True

        tp_evs = eng_tp.on_trade(_trade(11, "108.0", 5, bid="107.5", ask="108.0"))
        assert [e.event_type for e in tp_evs] == [SignalEventType.TAKE_PROFIT_POC]
        assert eng_tp.position is None
        assert eng_tp.state == EngineState.BALANCED

        # 2) Trend Extension trailing stop ratchets upward and fires TRAILING_STOP
        eng_tr = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_tr.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("103.0"),
                initial_stop_price=Decimal("103.0"),
                retest_extreme=Decimal("105.0"),
                target_poc=None,
                is_trend_extension=True,
            )
        )
        eng_tr.on_1m_bar(_bar(10, "104.0", "105.5", "104.0", "105.5", 50))  # BE -> 104.0
        eng_tr.on_1m_bar(_bar(11, "105.5", "105.5", "105.0", "105.5", 50))  # pullback = 105.0
        eng_tr.on_1m_bar(_bar(12, "105.5", "107.0", "105.5", "106.5", 80))  # trail -> 104.5
        assert eng_tr.position is not None
        assert eng_tr.position.trailing_stop_price == Decimal("104.5")
        assert eng_tr.position.stop_price == Decimal("104.5")
        stop_evs = eng_tr.on_trade(_trade(13, "104.5", 5, bid="104.0", ask="104.5"))
        assert [e.event_type for e in stop_evs] == [SignalEventType.TRAILING_STOP]
        assert eng_tr.position is None

        # 3) STOP_LOSS when hitting initial stop
        eng_sl = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_sl.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("103.0"),
                initial_stop_price=Decimal("103.0"),
                retest_extreme=Decimal("105.0"),
                target_poc=Decimal("108.0"),
                is_trend_extension=False,
            )
        )
        sl_evs = eng_sl.on_trade(_trade(10, "103.0", 5, bid="103.0", ask="103.5"))
        assert [e.event_type for e in sl_evs] == [SignalEventType.STOP_LOSS]
        assert eng_sl.position is None

        # 4) EOD_FLATTEN at 13:15 Asia/Taipei (idempotent, blocks subsequent entries)
        eng_eod = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_eod.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("99.0"),
                stop_price=Decimal("100.0"),
                initial_stop_price=Decimal("100.0"),
                retest_extreme=Decimal("98.0"),
                target_poc=Decimal("95.0"),
                is_trend_extension=False,
            )
        )
        assert eng_eod.check_eod_flatten(_ts(13, 14), Decimal("98.5")) is None
        eod_ev = eng_eod.check_eod_flatten(_ts(13, 15), Decimal("98.5"))
        assert eod_ev is not None
        assert eod_ev.event_type == SignalEventType.EOD_FLATTEN
        assert eod_ev.side == TradeSide.SHORT
        assert eng_eod.state == EngineState.SESSION_CLOSED
        assert eng_eod.position is None
        assert eng_eod.check_eod_flatten(_ts(13, 16), Decimal("98.0")) is None
        bar_late = _bar(20, "99.0", "105.0", "99.0", "105.0", 500, hour=13, timeframe=5)
        assert eng_eod.on_5m_bar(bar_late) == []

    def test_state_machine_zero_lookahead_perturbation(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")
        prefix_5m = [
            _bar(0, "100.5", "101.5", "100.5", "101.5", 50, timeframe=5),
            _bar(5, "101.5", "103.5", "101.5", "103.0", 120, timeframe=5),
        ]
        prefix_1m = [
            _bar(6, "102.0", "103.0", "102.0", "103.0", 180),
            _bar(7, "103.5", "103.5", "103.5", "103.5", 4),
            _bar(8, "104.0", "105.0", "104.0", "105.0", 180),
        ]

        e1 = SymbolAuctionEngine(
            "2330", prior_profile=prior, orderflow_mode=OrderflowMode.BAR_PROXY
        )
        e2 = SymbolAuctionEngine(
            "2330", prior_profile=prior, orderflow_mode=OrderflowMode.BAR_PROXY
        )

        events1 = [e1.on_5m_bar(b) for b in prefix_5m] + [e1.on_1m_bar(b) for b in prefix_1m]
        events2 = [e2.on_5m_bar(b) for b in prefix_5m] + [e2.on_1m_bar(b) for b in prefix_1m]
        assert events1 == events2
        assert e1.state == e2.state
        assert e1.active_lvns == e2.active_lvns
        assert e1.current_cvd == e2.current_cvd

        # Drastically different futures MUST affect only future steps
        e1.on_5m_bar(_bar(10, "104.5", "105.5", "104.0", "105.0", 100, timeframe=5))
        e2.on_5m_bar(_bar(10, "104.5", "104.5", "95.0", "95.0", 5000, timeframe=5))
        assert e1.state != e2.state or e1.current_cvd != e2.current_cvd

    def test_move_to_be_emits_and_sets_cost_adjusted_be_for_long_and_short(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")

        # LONG: MOVE_TO_BE must emit and apply cost_adjusted_be (104.5), not entry (104.0)
        eng_long = SymbolAuctionEngine("2330", prior_profile=prior, prior_pocs=[Decimal("108.0")])
        eng_long.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("103.0"),
                initial_stop_price=Decimal("103.0"),
                retest_extreme=Decimal("105.0"),
                target_poc=Decimal("108.0"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("104.5"),
            )
        )
        be_long = eng_long.on_trade(_trade(10, "105.5", 5, bid="105.0", ask="105.5"))
        assert [e.event_type for e in be_long] == [SignalEventType.MOVE_TO_BE]
        assert be_long[0].stop_price == Decimal("104.5")
        assert eng_long.position is not None
        assert eng_long.position.stop_price == Decimal("104.5")
        assert eng_long.position.moved_to_be is True

        # SHORT: MOVE_TO_BE must emit and apply cost_adjusted_be (103.5), not entry (104.0)
        eng_short = SymbolAuctionEngine("2330", prior_profile=prior, prior_pocs=[Decimal("98.0")])
        eng_short.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("105.0"),
                initial_stop_price=Decimal("105.0"),
                retest_extreme=Decimal("103.0"),
                target_poc=Decimal("98.0"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("103.5"),
            )
        )
        be_short = eng_short.on_trade(_trade(10, "102.5", 5, bid="102.5", ask="103.0"))
        assert [e.event_type for e in be_short] == [SignalEventType.MOVE_TO_BE]
        assert be_short[0].stop_price == Decimal("103.5")
        assert eng_short.position is not None
        assert eng_short.position.stop_price == Decimal("103.5")
        assert eng_short.position.moved_to_be is True

    def test_entry_trigger_blocked_when_cvd_flips_against_trade_long_and_short(self) -> None:
        # LONG: CVD flips negative during LVN retest and stays negative after buy outlier
        prior_long = _make_prior_profile("99.0", "100.5", "102.0")
        eng_long = SymbolAuctionEngine(
            symbol="2330",
            prior_profile=prior_long,
            prior_pocs=[Decimal("100.5"), Decimal("106.0")],
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            lvn_proximity_ticks=1,
        )
        _seed_tick_baseline(eng_long, minute=1)
        eng_long.on_5m_bar(_bar(5, "101.5", "103.0", "101.5", "102.5", 100, timeframe=5))
        _build_impulse_1m_bars_with_lvn(eng_long, start_min=6)
        eng_long.on_5m_bar(_bar(10, "102.5", "105.0", "102.5", "104.5", 200, timeframe=5))

        # Heavy counter-trend SELL prints flip CVD strongly negative while preserving LVN retest
        eng_long.on_trade(_trade(11, "103.5", 50, second=0, bid="103.5", ask="104.0"))
        for i in range(60):
            eng_long.on_trade(
                _trade(11, "103.5", 10, second=1 + (i % 50), bid="103.5", ask="104.0")
            )
        assert eng_long.current_cvd < 0
        # Outlier BUY print (200 lots > P99 & Z>=3.5) leaves CVD still negative (< 0)
        eng_long.on_trade(_trade(11, "104.0", 200, second=58, bid="103.5", ask="104.0"))
        assert eng_long._retest_big_trade is not None
        assert eng_long.current_cvd < 0
        # Full-body confirmation candle closing above LVN must NOT trigger with negative CVD
        assert eng_long.on_1m_bar(_bar(11, "103.5", "105.0", "103.5", "105.0", 200)) == []

        # SHORT: CVD flips positive during LVN retest in BAR_PROXY mode
        prior_short = _make_prior_profile("104.0", "105.5", "107.0")
        eng_short = SymbolAuctionEngine(
            symbol="2330",
            prior_profile=prior_short,
            prior_pocs=[Decimal("99.0"), Decimal("105.5")],
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.BAR_PROXY,
            lvn_proximity_ticks=1,
        )
        eng_short.on_5m_bar(_bar(5, "104.5", "104.5", "103.0", "103.0", 150, timeframe=5))
        for i in range(20):
            if i < 9:
                eng_short.on_1m_bar(_bar(6 + i, "104.0", "104.0", "103.0", "103.5", 50 + (i % 5)))
            elif i == 9:
                eng_short.on_1m_bar(_bar(6 + i, "102.5", "102.5", "102.5", "102.5", 2))
            else:
                eng_short.on_1m_bar(_bar(6 + i, "102.0", "102.0", "101.0", "101.5", 50 + (i % 5)))
        eng_short.on_5m_bar(_bar(30, "103.0", "103.0", "101.0", "101.5", 200, timeframe=5))
        # Build strong positive CVD via repeated small bullish bars below LVN? Wait: use retest
        # bars at 102.0..102.5 closing at 102.5 (high) so delta = +vol without breaking LVN.
        for i in range(20):
            eng_short.on_1m_bar(_bar(31 + i, "102.0", "102.5", "102.0", "102.5", 60))
        assert eng_short.current_cvd > 0
        # Outlier SELL full-body bar (500 lots) still leaves CVD positive (+1200 - 150 - 500 > 0)
        ev_short = eng_short.on_1m_bar(_bar(51, "102.5", "102.5", "101.5", "101.5", 500))
        assert eng_short.current_cvd > 0
        assert [e for e in ev_short if e.event_type == SignalEventType.ENTRY_TRIGGER] == []

    def test_trailing_stop_not_triggered_by_same_bar_new_high_and_low(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")

        # LONG: bar making new high + low pullback below newly raised stop must stay open
        eng_long = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_long.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("103.0"),
                initial_stop_price=Decimal("103.0"),
                retest_extreme=Decimal("108.0"),
                target_poc=None,
                is_trend_extension=True,
            )
        )
        eng_long.on_1m_bar(_bar(10, "104.0", "106.0", "104.0", "106.0", 50))
        eng_long.on_1m_bar(_bar(11, "105.5", "105.5", "105.0", "105.0", 50))  # pullback = 105.0
        # Bar 12: high=107.0 raises stop to 104.5, low=104.0 (> prior 103.0, < new 104.5)
        evs_long = eng_long.on_1m_bar(_bar(12, "105.0", "107.0", "104.0", "106.5", 80))
        assert evs_long == []
        assert eng_long.position is not None
        assert eng_long.position.trailing_stop_price == Decimal("104.5")
        assert eng_long.position.stop_price == Decimal("104.5")
        # Subsequent bar hitting 104.5 triggers TRAILING_STOP
        hit_long = eng_long.on_1m_bar(_bar(13, "106.0", "106.0", "104.5", "104.5", 50))
        assert [e.event_type for e in hit_long] == [SignalEventType.TRAILING_STOP]
        assert hit_long[0].price == Decimal("104.5")

        # SHORT: bar making new low + high pullback above newly lowered stop must stay open
        eng_short = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_short.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("105.0"),
                initial_stop_price=Decimal("105.0"),
                retest_extreme=Decimal("100.0"),
                target_poc=None,
                is_trend_extension=True,
            )
        )
        eng_short.on_1m_bar(_bar(10, "104.0", "104.0", "102.0", "102.0", 50))
        eng_short.on_1m_bar(_bar(11, "102.5", "103.0", "102.5", "103.0", 50))  # pullback = 103.0
        # Bar 12: low=101.0 lowers stop to 103.5, high=104.0 (< prior 105.0, > new 103.5)
        evs_short = eng_short.on_1m_bar(_bar(12, "103.0", "104.0", "101.0", "101.5", 80))
        assert evs_short == []
        assert eng_short.position is not None
        assert eng_short.position.trailing_stop_price == Decimal("103.5")
        assert eng_short.position.stop_price == Decimal("103.5")

    def test_move_to_be_waits_until_price_strictly_clears_cost_adjusted_be(self) -> None:
        """Regression for 2891 live trade: never arm BE stop on breached side of market."""
        prior = _make_prior_profile("58.1", "58.3", "58.7")

        # SHORT (exact 2891 numbers): entry=57.7, retest_extreme=57.7, BE=57.5, stop=58.3
        eng_short = SymbolAuctionEngine("2891", prior_profile=prior, prior_pocs=[Decimal("55.7")])
        eng_short.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("58.3"),
                initial_stop_price=Decimal("58.3"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("55.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.5"),
            )
        )
        # 57.6 breaks retest_extreme (57.7) but is still above cost_adjusted_be (57.5)
        assert eng_short.on_trade(_trade(35, "57.6", 5, bid="57.6", ask="57.7")) == []
        assert eng_short.position is not None
        assert eng_short.position.stop_price == Decimal("58.3")
        assert eng_short.position.moved_to_be is False

        # 57.5 equals cost_adjusted_be (not strictly cleared) -> still must not arm stop at 57.5
        assert eng_short.on_trade(_trade(35, "57.5", 5, bid="57.5", ask="57.6")) == []
        assert eng_short.position.stop_price == Decimal("58.3")
        assert eng_short.position.moved_to_be is False

        # Rebound to 57.6 before clearing 57.5 must NOT stop out
        assert eng_short.on_trade(_trade(35, "57.6", 5, bid="57.5", ask="57.6")) == []
        assert eng_short.position is not None

        # 57.4 strictly clears cost_adjusted_be (57.5) -> arms protective BE stop at 57.5
        be_short = eng_short.on_trade(_trade(36, "57.4", 5, bid="57.4", ask="57.5"))
        assert [e.event_type for e in be_short] == [SignalEventType.MOVE_TO_BE]
        assert be_short[0].stop_price == Decimal("57.5")
        assert eng_short.position.stop_price == Decimal("57.5")
        assert eng_short.position.moved_to_be is True

        # Next print at 57.4 stays open; print at 57.5 exits cleanly at BE
        assert eng_short.on_trade(_trade(36, "57.4", 5, bid="57.4", ask="57.5")) == []
        exit_short = eng_short.on_trade(_trade(37, "57.5", 5, bid="57.4", ask="57.5"))
        assert [e.event_type for e in exit_short] == [SignalEventType.STOP_LOSS]
        assert exit_short[0].price == Decimal("57.5")

        # LONG mirror: entry=57.7, retest_extreme=57.7, BE=57.9, stop=57.1
        eng_long = SymbolAuctionEngine("2891", prior_profile=prior, prior_pocs=[Decimal("59.7")])
        eng_long.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("57.1"),
                initial_stop_price=Decimal("57.1"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("59.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.9"),
            )
        )
        assert eng_long.on_trade(_trade(35, "57.8", 5, bid="57.7", ask="57.8")) == []
        assert eng_long.on_trade(_trade(35, "57.9", 5, bid="57.8", ask="57.9")) == []
        assert eng_long.position is not None
        assert eng_long.position.stop_price == Decimal("57.1")
        assert eng_long.position.moved_to_be is False

        be_long = eng_long.on_trade(_trade(36, "58.0", 5, bid="57.9", ask="58.0"))
        assert [e.event_type for e in be_long] == [SignalEventType.MOVE_TO_BE]
        assert be_long[0].stop_price == Decimal("57.9")
        assert eng_long.position.stop_price == Decimal("57.9")
        assert eng_long.position.moved_to_be is True
        assert eng_long.on_trade(_trade(36, "58.0", 5, bid="57.9", ask="58.0")) == []
        exit_long = eng_long.on_trade(_trade(37, "57.9", 5, bid="57.9", ask="58.0"))
        assert [e.event_type for e in exit_long] == [SignalEventType.STOP_LOSS]
        assert exit_long[0].price == Decimal("57.9")

    def test_move_to_be_never_loosens_tighter_stop(self) -> None:
        prior = _make_prior_profile("100.0", "101.0", "102.0")

        eng_long = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_long.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("105.0"),
                initial_stop_price=Decimal("103.0"),
                retest_extreme=Decimal("106.0"),
                target_poc=None,
                is_trend_extension=True,
                cost_adjusted_be=Decimal("104.5"),
            )
        )
        assert eng_long.on_trade(_trade(10, "107.0", 5, bid="106.5", ask="107.0")) == []
        assert eng_long.position is not None
        assert eng_long.position.stop_price == Decimal("105.0")
        assert eng_long.position.moved_to_be is True

        eng_short = SymbolAuctionEngine("2330", prior_profile=prior)
        eng_short.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("104.0"),
                stop_price=Decimal("103.0"),
                initial_stop_price=Decimal("105.0"),
                retest_extreme=Decimal("102.0"),
                target_poc=None,
                is_trend_extension=True,
                cost_adjusted_be=Decimal("103.5"),
            )
        )
        assert eng_short.on_trade(_trade(10, "101.0", 5, bid="101.0", ask="101.5")) == []
        assert eng_short.position is not None
        assert eng_short.position.stop_price == Decimal("103.0")
        assert eng_short.position.moved_to_be is True

    def test_adverse_gap_stop_and_target_fills_use_open_or_trade_price(self) -> None:
        prior = _make_prior_profile("58.1", "58.3", "58.7")

        # 1) SHORT trade gapping above stop_price -> fills at worse trade price (58.5), not 58.3
        eng_s_trade = SymbolAuctionEngine("2891", prior_profile=prior)
        eng_s_trade.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("58.3"),
                initial_stop_price=Decimal("58.3"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("55.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.5"),
            )
        )
        sl_s = eng_s_trade.on_trade(_trade(20, "58.5", 10, bid="58.4", ask="58.5"))
        assert [e.event_type for e in sl_s] == [SignalEventType.STOP_LOSS]
        assert sl_s[0].price == Decimal("58.5")

        # 2) LONG trade gapping below stop_price -> fills at worse trade price (56.8), not 57.1
        eng_l_trade = SymbolAuctionEngine("2891", prior_profile=prior)
        eng_l_trade.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("57.1"),
                initial_stop_price=Decimal("57.1"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("59.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.9"),
            )
        )
        sl_l = eng_l_trade.on_trade(_trade(20, "56.8", 10, bid="56.8", ask="56.9"))
        assert [e.event_type for e in sl_l] == [SignalEventType.STOP_LOSS]
        assert sl_l[0].price == Decimal("56.8")

        # 3) SHORT 1m bar opening above stop_price -> fills at bar.open (58.6), not 58.3
        eng_s_bar = SymbolAuctionEngine("2891", prior_profile=prior)
        eng_s_bar.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("58.3"),
                initial_stop_price=Decimal("58.3"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("55.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.5"),
            )
        )
        sl_s_bar = eng_s_bar.on_1m_bar(_bar(20, "58.6", "58.7", "58.0", "58.1", 50))
        assert [e.event_type for e in sl_s_bar] == [SignalEventType.STOP_LOSS]
        assert sl_s_bar[0].price == Decimal("58.6")

        # 4) LONG 1m bar opening below stop_price -> fills at bar.open (56.9), not 57.1
        eng_l_bar = SymbolAuctionEngine("2891", prior_profile=prior)
        eng_l_bar.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.LONG,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("57.1"),
                initial_stop_price=Decimal("57.1"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("59.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.9"),
            )
        )
        sl_l_bar = eng_l_bar.on_1m_bar(_bar(20, "56.9", "57.5", "56.8", "57.4", 50))
        assert [e.event_type for e in sl_l_bar] == [SignalEventType.STOP_LOSS]
        assert sl_l_bar[0].price == Decimal("56.9")

        # 5) Intrabar stop (open safely inside position) still fills at exact stop_price
        eng_intra = SymbolAuctionEngine("2891", prior_profile=prior)
        eng_intra.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("58.3"),
                initial_stop_price=Decimal("58.3"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("55.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.5"),
            )
        )
        sl_intra = eng_intra.on_1m_bar(_bar(20, "58.0", "58.5", "57.9", "58.4", 50))
        assert [e.event_type for e in sl_intra] == [SignalEventType.STOP_LOSS]
        assert sl_intra[0].price == Decimal("58.3")

        # 6) Gap open past target_poc fills at bar.open before any later intrabar reversal
        eng_tp_gap = SymbolAuctionEngine("2891", prior_profile=prior)
        eng_tp_gap.confirm_position_opened(
            ActivePositionPlan(
                side=TradeSide.SHORT,
                entry_price=Decimal("57.7"),
                stop_price=Decimal("58.3"),
                initial_stop_price=Decimal("58.3"),
                retest_extreme=Decimal("57.7"),
                target_poc=Decimal("55.7"),
                is_trend_extension=False,
                cost_adjusted_be=Decimal("57.5"),
            )
        )
        tp_gap = eng_tp_gap.on_1m_bar(_bar(20, "55.5", "58.5", "55.4", "58.4", 50))
        assert [e.event_type for e in tp_gap] == [SignalEventType.TAKE_PROFIT_POC]
        assert tp_gap[0].price == Decimal("55.5")

    def test_lvn_retest_default_exact_touch_eliminates_narrow_range_2891_false_alert(self) -> None:
        """Issue #39 regression: 2891 narrow-range 6-tick impulse must not alert at 58.0/58.1."""
        prior = _make_prior_profile("58.1", "58.3", "58.7")
        engine = SymbolAuctionEngine(
            symbol="2891",
            prior_profile=prior,
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        )
        assert engine.lvn_proximity_ticks == 0

        # Seed negative CVD baseline (sell prints) + 1m impulse bars creating Q1 LVN at 58.2
        for sec in range(30):
            engine.on_trade(_trade(0, "58.3", 20, second=sec, bid="58.3", ask="58.4"))
        # Bins 57.8..58.4: high vol on 58.3, 58.1, 58.0, 57.9; sharp trough on 58.2
        engine.on_1m_bar(_bar(0, "58.3", "58.4", "58.3", "58.3", 200))
        engine.on_1m_bar(_bar(1, "58.2", "58.2", "58.2", "58.2", 5))
        engine.on_1m_bar(_bar(2, "58.1", "58.1", "57.8", "58.0", 400))

        # 09:00 5m bar breaks below VAL=58.1 with negative CVD -> OUT_OF_BALANCE SHORT, LVN=58.2
        ev_oob = engine.on_5m_bar(_bar(0, "58.2", "58.4", "57.8", "58.0", 605, timeframe=5))
        assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]
        assert ev_oob[0].side == TradeSide.SHORT
        assert Decimal("58.2") in engine.active_lvns

        # Same-millisecond 58.0 print, 58.1 tick, and 57.7-58.0 sideways chop must NOT alert
        assert engine.on_trade(_trade(5, "58.0", 10, second=0, bid="58.0", ask="58.1")) == []
        assert engine.on_trade(_trade(5, "58.1", 10, second=5, bid="58.0", ask="58.1")) == []
        assert engine.on_1m_bar(_bar(5, "58.0", "58.1", "57.9", "58.0", 100)) == []
        assert engine.on_trade(_trade(6, "57.7", 10, second=1, bid="57.7", ask="57.8")) == []
        assert engine.on_trade(_trade(6, "58.0", 10, second=10, bid="57.9", ask="58.0")) == []
        assert engine.state == EngineState.IMBALANCE_SHORT

        # Exact retest to 58.2 DOES trigger LVN_ALERT
        alert_ev = engine.on_trade(_trade(7, "58.2", 10, second=0, bid="58.1", ask="58.2"))
        assert [e.event_type for e in alert_ev] == [SignalEventType.LVN_ALERT]
        assert alert_ev[0].lvn_price == Decimal("58.2")
        assert engine.state == EngineState.LVN_ALERT_SHORT

    def test_lvn_retest_requires_clearance_before_retest_on_close_overlap_and_override(
        self,
    ) -> None:
        """Breakout closing inside LVN band (prox=0 or explicit prox=2) cannot immediately alert."""
        prior = _make_prior_profile("58.1", "58.3", "58.7")

        # Case 1: explicit lvn_proximity_ticks=2 where breakout closes at 58.0 == lower(58.2)
        eng_p2 = SymbolAuctionEngine(
            symbol="2891",
            prior_profile=prior,
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
            lvn_proximity_ticks=2,
        )
        for sec in range(30):
            eng_p2.on_trade(_trade(0, "58.3", 20, second=sec, bid="58.3", ask="58.4"))
        eng_p2.on_1m_bar(_bar(0, "58.3", "58.4", "58.3", "58.3", 200))
        eng_p2.on_1m_bar(_bar(1, "58.2", "58.2", "58.2", "58.2", 5))
        eng_p2.on_1m_bar(_bar(2, "58.1", "58.1", "57.8", "58.0", 400))
        ev_oob = eng_p2.on_5m_bar(_bar(0, "58.2", "58.4", "57.8", "58.0", 605, timeframe=5))
        assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]
        assert Decimal("58.2") in eng_p2.active_lvns

        # Same-print 58.0 and 58.1 must NOT trigger because price never cleared strictly < 58.0
        assert eng_p2.on_trade(_trade(5, "58.0", 10, second=0, bid="58.0", ask="58.1")) == []
        assert eng_p2.on_trade(_trade(5, "58.1", 10, second=5, bid="58.0", ask="58.1")) == []
        # Strictly clear below lower(58.2) = 58.0 -> arms 58.2, still no alert on the arming print
        assert eng_p2.on_trade(_trade(5, "57.9", 10, second=10, bid="57.9", ask="58.0")) == []
        assert eng_p2.state == EngineState.IMBALANCE_SHORT
        # Subsequent retrace back into [58.0, 58.4] triggers LVN_ALERT
        alert_p2 = eng_p2.on_trade(_trade(5, "58.0", 10, second=20, bid="57.9", ask="58.0"))
        assert [e.event_type for e in alert_p2] == [SignalEventType.LVN_ALERT]
        assert alert_p2[0].lvn_price == Decimal("58.2")

        # Case 2: default prox=0 where breakout closes directly ON the LVN (103.5) in BAR_PROXY
        prior_long = _make_prior_profile("99.0", "100.5", "102.0")
        eng_p0 = SymbolAuctionEngine(
            symbol="2330",
            prior_profile=prior_long,
            orderflow_mode=OrderflowMode.BAR_PROXY,
        )
        eng_p0.on_1m_bar(_bar(0, "102.0", "103.0", "102.0", "103.0", 300))
        eng_p0.on_1m_bar(_bar(1, "103.5", "103.5", "103.5", "103.5", 5))
        eng_p0.on_1m_bar(_bar(2, "104.0", "105.0", "104.0", "104.5", 300))
        ev_long = eng_p0.on_5m_bar(_bar(0, "102.0", "105.0", "102.0", "103.5", 605, timeframe=5))
        assert [e.event_type for e in ev_long] == [SignalEventType.OUT_OF_BALANCE]
        assert Decimal("103.5") in eng_p0.active_lvns

        # Bar touching 103.5 without prior clearance strictly > 103.5 cannot alert (even if bar
        # also prints high 104.0 — zero intrabar order assumption!)
        assert eng_p0.on_1m_bar(_bar(5, "103.5", "104.0", "103.5", "104.0", 50)) == []
        assert eng_p0.state == EngineState.IMBALANCE_LONG
        # Bar 5 armed 103.5 (high 104.0 > 103.5); bar 6 retracing to 103.5 triggers LVN_ALERT
        alert_p0 = eng_p0.on_1m_bar(_bar(6, "104.0", "104.0", "103.5", "103.5", 50))
        assert [e.event_type for e in alert_p0] == [SignalEventType.LVN_ALERT]
        assert alert_p0[0].lvn_price == Decimal("103.5")

    def test_lvn_retest_tick_sweep_cross_and_no_midbar_prearm_false_alert(self) -> None:
        """Live tick gap across armed LVN triggers alert; mid-bar arming does not leak to bar."""
        prior = _make_prior_profile("58.1", "58.3", "58.7")

        # 1) Tick-sweep across armed LVN (58.1 -> 58.3 skips 58.2) still triggers LVN_ALERT
        eng_gap = SymbolAuctionEngine(
            symbol="2891",
            prior_profile=prior,
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        )
        for sec in range(30):
            eng_gap.on_trade(_trade(0, "58.3", 20, second=sec, bid="58.3", ask="58.4"))
        eng_gap.on_1m_bar(_bar(0, "58.3", "58.4", "58.3", "58.3", 200))
        eng_gap.on_1m_bar(_bar(1, "58.2", "58.2", "58.2", "58.2", 5))
        eng_gap.on_1m_bar(_bar(2, "58.1", "58.1", "57.8", "58.0", 400))
        eng_gap.on_5m_bar(_bar(0, "58.2", "58.4", "57.8", "58.0", 605, timeframe=5))
        assert eng_gap.on_trade(_trade(5, "58.1", 10, second=1, bid="58.0", ask="58.1")) == []
        gap_ev = eng_gap.on_trade(_trade(5, "58.3", 10, second=2, bid="58.2", ask="58.3"))
        assert [e.event_type for e in gap_ev] == [SignalEventType.LVN_ALERT]
        assert gap_ev[0].lvn_price == Decimal("58.2")

        # 2) In-progress 1m bar whose earlier print sat at LVN before a mid-bar trade armed it
        #    must NOT trigger LVN_ALERT when that 1m bar closes.
        prior_exact = _make_prior_profile("58.3", "58.5", "58.8")
        eng_mid = SymbolAuctionEngine(
            symbol="2891",
            prior_profile=prior_exact,
            allow_short=True,
            can_day_trade=True,
            orderflow_mode=OrderflowMode.TICK_AGGRESSOR,
        )
        for sec in range(30):
            eng_mid.on_trade(_trade(0, "58.4", 20, second=sec, bid="58.4", ask="58.5"))
        eng_mid.on_1m_bar(_bar(0, "58.3", "58.5", "58.3", "58.3", 200))
        eng_mid.on_1m_bar(_bar(1, "58.2", "58.2", "58.2", "58.2", 5))
        eng_mid.on_1m_bar(_bar(2, "58.1", "58.1", "57.8", "58.0", 400))
        ev_oob = eng_mid.on_5m_bar(_bar(0, "58.4", "58.5", "57.8", "58.2", 605, timeframe=5))
        assert [e.event_type for e in ev_oob] == [SignalEventType.OUT_OF_BALANCE]
        assert Decimal("58.2") in eng_mid.active_lvns

        # Minute 5: opens at 58.2 (not armed), drops to 58.0 at :30 (arms 58.2), closes at 58.0
        assert eng_mid.on_trade(_trade(5, "58.2", 10, second=1, bid="58.1", ask="58.2")) == []
        assert eng_mid.on_trade(_trade(5, "58.0", 10, second=30, bid="58.0", ask="58.1")) == []
        assert eng_mid.on_trade(_trade(5, "58.0", 10, second=55, bid="58.0", ask="58.1")) == []
        # Completed minute-5 1m bar has high=58.2 from :01, BEFORE arming at :30 -> must NOT alert
        assert eng_mid.on_1m_bar(_bar(5, "58.2", "58.2", "58.0", "58.0", 30)) == []
        assert eng_mid.state == EngineState.IMBALANCE_SHORT
        # Minute-6 1m bar genuinely retracing to 58.2 DOES alert
        ev_m6 = eng_mid.on_1m_bar(_bar(6, "58.0", "58.2", "58.0", "58.1", 30))
        assert [e.event_type for e in ev_m6] == [SignalEventType.LVN_ALERT]
        assert ev_m6[0].lvn_price == Decimal("58.2")

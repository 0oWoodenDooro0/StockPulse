"""Long-only multi-day Cash Swing Auction Market Theory state machine (ADR-0005)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel

from stockpulse.config import normalize_tw_symbol
from stockpulse.engine.orderflow import (
    BarOrderflowProxy,
    BigTradeEvent,
    OrderflowTracker,
    is_full_body_confirmation,
)
from stockpulse.engine.state_machine import (
    EngineState,
    SignalEvent,
    SignalEventType,
    _safe_step_down,
    _to_taipei,
)
from stockpulse.engine.volume_profile import (
    VolumeProfile,
    build_volume_profile_from_bars,
    find_impulse_lvns,
)
from stockpulse.market.models import (
    SESSION_MARKER_SERIAL,
    AggressorSide,
    CandleBar,
    OrderflowMode,
    TradePrint,
    TradeSide,
)
from stockpulse.market.ticks import round_to_tick, step_ticks

_TREND_EXTENSION_RANGE_MULTIPLIER = Decimal("2")


class SwingPositionPlan(BaseModel):
    """Mutable state tracking an approved, open Cash Swing long position."""

    entry_price: Decimal
    stop_price: Decimal
    initial_stop_price: Decimal
    entry_date: date
    cost_adjusted_be: Decimal
    target_price: Decimal | None = None
    is_trend_extension: bool = False
    retest_swing_high: Decimal | None = None
    moved_to_be: bool = False
    t0_stop_breached: bool = False
    trailing_stop_price: Decimal | None = None


class SwingAuctionEngine:
    """Deterministic long-only Cash Swing AMT engine (60m Direction, 15m Location/Trigger)."""

    def __init__(
        self,
        symbol: str,
        weekly_profile: VolumeProfile,
        prior_pocs: Sequence[Decimal] | None = None,
        *,
        orderflow_mode: OrderflowMode = OrderflowMode.TICK_AGGRESSOR,
        lvn_proximity_ticks: int = 0,
    ) -> None:
        self.symbol = normalize_tw_symbol(symbol)
        self.weekly_profile = weekly_profile
        raw_pocs = (
            [weekly_profile.poc, weekly_profile.vah] if prior_pocs is None else list(prior_pocs)
        )
        self.prior_pocs: list[Decimal] = sorted(
            {round_to_tick(p, "nearest") for p in raw_pocs}
        )
        self.orderflow_mode = orderflow_mode
        self.lvn_proximity_ticks = max(0, lvn_proximity_ticks)

        self.state: EngineState = EngineState.BALANCED
        self.active_position: SwingPositionPlan | None = None
        self.active_lvns: list[Decimal] = []
        self.active_lvn: Decimal | None = None
        self.impulse_origin: Decimal | None = None
        self.impulse_extreme: Decimal | None = None

        self._tick_tracker = OrderflowTracker(self.symbol)
        self._bar_proxy_15m = BarOrderflowProxy(self.symbol)
        self._bar_proxy_60m = BarOrderflowProxy(self.symbol)

        self._seen_15m_bars: list[CandleBar] = []
        self._seen_60m_bars: list[CandleBar] = []
        self._touched_pocs: set[Decimal] = set()
        self._impulse_start_ts: datetime | None = None
        self._swing_high: Decimal | None = None
        self._swing_low: Decimal | None = None

        # Retest tracking state
        self._armed_lvns: dict[Decimal, datetime | None] = {}
        self._last_imbalance_price: Decimal | None = None
        self._retest_delta_acc: int = 0
        self._retest_counter_flow_seen: bool = False
        self._retest_big_trade: BigTradeEvent | None = None

        # Structural 60m trailing stop state for Trend Extension
        self._trail_best_high: Decimal | None = None
        self._trail_swing_low: Decimal | None = None

    def update_weekly_profile(
        self,
        weekly_profile: VolumeProfile,
        prior_pocs: Sequence[Decimal] | None = None,
    ) -> None:
        """Roll the weekly Volume Profile across days without clobbering an active position."""
        self.weekly_profile = weekly_profile
        raw_pocs = (
            [weekly_profile.poc, weekly_profile.vah] if prior_pocs is None else list(prior_pocs)
        )
        self.prior_pocs = sorted({round_to_tick(p, "nearest") for p in raw_pocs})
        self._touched_pocs &= set(self.prior_pocs)
        if self.state != EngineState.IN_POSITION_LONG:
            self._swing_high = None
            self._swing_low = None
            self._reset_to_balanced()

    def restore_open_position(
        self,
        entry_price: Decimal,
        stop_price: Decimal,
        entry_date: date,
        cost_adjusted_be: Decimal,
        target_price: Decimal | None = None,
        is_trend_extension: bool = False,
        retest_swing_high: Decimal | None = None,
        *,
        initial_stop_price: Decimal | None = None,
        moved_to_be: bool = False,
        t0_stop_breached: bool = False,
        trailing_stop_price: Decimal | None = None,
    ) -> None:
        """Restore a persisted open position (e.g., after restart) into ``IN_POSITION_LONG``."""
        self.active_position = SwingPositionPlan(
            entry_price=entry_price,
            stop_price=stop_price,
            initial_stop_price=stop_price if initial_stop_price is None else initial_stop_price,
            entry_date=entry_date,
            cost_adjusted_be=cost_adjusted_be,
            target_price=target_price,
            is_trend_extension=is_trend_extension,
            retest_swing_high=retest_swing_high,
            moved_to_be=moved_to_be,
            t0_stop_breached=t0_stop_breached,
            trailing_stop_price=trailing_stop_price,
        )
        self.state = EngineState.IN_POSITION_LONG
        self._trail_best_high = entry_price
        self._trail_swing_low = None
        self._reset_retest_state()

    def update_stop_price(self, new_stop: Decimal, *, moved_to_be: bool = False) -> None:
        """Update the active position's stop price (no-op when flat)."""
        if self.active_position is None:
            return
        self.active_position.stop_price = new_stop
        if moved_to_be:
            self.active_position.moved_to_be = True

    def confirm_position_opened(
        self,
        entry_price: Decimal,
        stop_price: Decimal,
        entry_date: date,
        cost_adjusted_be: Decimal,
        target_price: Decimal | None = None,
        is_trend_extension: bool = False,
        retest_swing_high: Decimal | None = None,
    ) -> None:
        """Transition into ``IN_POSITION_LONG`` once RiskEngine approves and opens the trade."""
        self.restore_open_position(
            entry_price=entry_price,
            stop_price=stop_price,
            entry_date=entry_date,
            cost_adjusted_be=cost_adjusted_be,
            target_price=target_price,
            is_trend_extension=is_trend_extension,
            retest_swing_high=retest_swing_high,
        )

    def mark_position_closed(self) -> None:
        """Clear active position state and return to ``BALANCED``."""
        self.active_position = None
        self._trail_best_high = None
        self._trail_swing_low = None
        self._reset_to_balanced()

    def _is_trailing_stop_active(self, pos: SwingPositionPlan) -> bool:
        return (
            pos.is_trend_extension
            and pos.trailing_stop_price is not None
            and pos.stop_price == pos.trailing_stop_price
        )

    def _position_event(
        self,
        ts: datetime,
        pos: SwingPositionPlan,
        event_type: SignalEventType,
        price: Decimal,
        reason: str,
    ) -> SignalEvent:
        return SignalEvent(
            timestamp=_to_taipei(ts),
            symbol=self.symbol,
            event_type=event_type,
            side=TradeSide.LONG,
            price=price,
            orderflow_mode=self.orderflow_mode,
            stop_price=pos.stop_price,
            target_poc=pos.target_price,
            retest_extreme=pos.retest_swing_high,
            is_trend_extension=pos.is_trend_extension,
            cvd=self.current_cvd,
            reason=reason,
        )

    def _check_position_bar(
        self,
        ts: datetime,
        open_price: Decimal,
        high: Decimal,
        low: Decimal,
    ) -> list[SignalEvent]:
        pos = self.active_position
        if pos is None:
            return []

        bar_date = _to_taipei(ts).date()
        if bar_date <= pos.entry_date:
            # T+1 Sellability: same-day exits are strictly forbidden.
            if low <= pos.stop_price and not pos.t0_stop_breached:
                pos.t0_stop_breached = True
                return [
                    self._position_event(
                        ts,
                        pos,
                        SignalEventType.STOP_BREACHED_T0_LOCKED,
                        low,
                        "t0_stop_breached_queued_for_t1_open",
                    )
                ]
            return []

        is_trail = self._is_trailing_stop_active(pos)
        stop_event_type = (
            SignalEventType.TRAILING_STOP if is_trail else SignalEventType.STOP_LOSS
        )

        # 1) Queued T+0 breach or overnight gap-down exits immediately at actual bar.open.
        if pos.t0_stop_breached or open_price <= pos.stop_price:
            reason = (
                "t0_breached_exit_at_t1_open" if pos.t0_stop_breached else "overnight_gap_stop_hit"
            )
            event = self._position_event(ts, pos, stop_event_type, open_price, reason)
            self.mark_position_closed()
            return [event]

        # 2) Gap-up past target fills at actual bar.open before any later intrabar low.
        if (
            not pos.is_trend_extension
            and pos.target_price is not None
            and open_price >= pos.target_price
        ):
            event = self._position_event(
                ts, pos, SignalEventType.TAKE_PROFIT_POC, open_price, "gap_up_target_reached"
            )
            self.mark_position_closed()
            return [event]

        # 3) Intrabar stop hit.
        if low <= pos.stop_price:
            reason = "trailing_stop_hit" if is_trail else "stop_loss_hit"
            event = self._position_event(ts, pos, stop_event_type, pos.stop_price, reason)
            self.mark_position_closed()
            return [event]

        # 4) Intrabar target hit.
        if (
            not pos.is_trend_extension
            and pos.target_price is not None
            and high >= pos.target_price
        ):
            exit_price = max(open_price, pos.target_price)
            event = self._position_event(
                ts, pos, SignalEventType.TAKE_PROFIT_POC, exit_price, "prior_weekly_target_reached"
            )
            self.mark_position_closed()
            return [event]

        # 5) Monotonic promotion to Cost-Adjusted Break-Even once price clears both
        #    retest_swing_high and cost_adjusted_be.
        if (
            not pos.moved_to_be
            and pos.retest_swing_high is not None
            and high > pos.retest_swing_high
            and high > pos.cost_adjusted_be
        ):
            pos.moved_to_be = True
            if pos.cost_adjusted_be > pos.stop_price:
                pos.stop_price = pos.cost_adjusted_be
                return [
                    self._position_event(
                        ts,
                        pos,
                        SignalEventType.MOVE_TO_BE,
                        high,
                        "retest_swing_high_broken",
                    )
                ]

        return []

    def _update_trailing_stop_60m(self, bar: CandleBar) -> None:
        """Advance Trend Extension stop monotonically to 1 tick below confirmed 60m swing low."""
        pos = self.active_position
        if pos is None or not pos.is_trend_extension or pos.t0_stop_breached:
            return

        if self._trail_best_high is None:
            self._trail_best_high = bar.high
            return
        if bar.high > self._trail_best_high:
            if self._trail_swing_low is not None:
                pullback_tick = round_to_tick(self._trail_swing_low, "nearest")
                candidate = _safe_step_down(pullback_tick, 1)
                if candidate > pos.stop_price:
                    pos.stop_price = candidate
                    pos.trailing_stop_price = candidate
            self._trail_best_high = bar.high
            self._trail_swing_low = None
        else:
            self._trail_swing_low = (
                bar.low
                if self._trail_swing_low is None
                else min(self._trail_swing_low, bar.low)
            )

    @property
    def current_cvd(self) -> int:
        if self.orderflow_mode == OrderflowMode.TICK_AGGRESSOR:
            return self._tick_tracker.cvd
        if self._bar_proxy_15m.observed_count > 0:
            return self._bar_proxy_15m.cvd
        return self._bar_proxy_60m.cvd

    def _reset_retest_state(self) -> None:
        self.active_lvn = None
        self._armed_lvns.clear()
        self._last_imbalance_price = None
        self._retest_delta_acc = 0
        self._retest_counter_flow_seen = False
        self._retest_big_trade = None

    def _reset_to_balanced(self) -> None:
        self.state = EngineState.BALANCED
        self.active_lvns = []
        self.impulse_origin = None
        self.impulse_extreme = None
        self._impulse_start_ts = None
        self._reset_retest_state()

    def _update_swing_range(self, low: Decimal, high: Decimal) -> None:
        self._swing_low = low if self._swing_low is None else min(self._swing_low, low)
        self._swing_high = high if self._swing_high is None else max(self._swing_high, high)
        for poc in self.prior_pocs:
            if low <= poc <= high:
                self._touched_pocs.add(poc)

    def _find_ahead_target(self, price: Decimal) -> Decimal | None:
        candidates = [p for p in self.prior_pocs if p > price and p not in self._touched_pocs]
        return min(candidates) if candidates else None

    def _is_trend_extension(self, price: Decimal) -> tuple[bool, Decimal | None]:
        ahead_target = self._find_ahead_target(price)
        range_exceeded = False
        if self._swing_high is not None and self._swing_low is not None:
            swing_range = self._swing_high - self._swing_low
            range_exceeded = (
                swing_range > _TREND_EXTENSION_RANGE_MULTIPLIER * self.weekly_profile.va_width
            )
        if ahead_target is None or range_exceeded:
            return True, None
        return False, ahead_target

    def _lvn_band(self, lvn: Decimal) -> tuple[Decimal, Decimal]:
        return (
            _safe_step_down(lvn, self.lvn_proximity_ticks),
            step_ticks(lvn, self.lvn_proximity_ticks),
        )

    def _arm_cleared_lvns(
        self,
        high: Decimal,
        *,
        armed_at: datetime | None,
    ) -> None:
        """Arm active LVNs that price has strictly cleared above on the pro-trend side."""
        for lvn in self.active_lvns:
            if lvn in self._armed_lvns:
                continue
            _, upper = self._lvn_band(lvn)
            if high > upper:
                self._armed_lvns[lvn] = armed_at

    def _find_nearby_lvn(
        self,
        low: Decimal,
        high: Decimal,
        *,
        bar_start: datetime | None = None,
    ) -> Decimal | None:
        bar_start_tw = _to_taipei(bar_start) if bar_start is not None else None
        for lvn in self.active_lvns:
            if lvn not in self._armed_lvns:
                continue
            armed_at = self._armed_lvns[lvn]
            if bar_start_tw is not None and armed_at is not None and bar_start_tw < armed_at:
                continue
            lower, upper = self._lvn_band(lvn)
            if low <= upper and high >= lower:
                return lvn
        return None

    def _recompute_impulse_lvns(self) -> None:
        if self.impulse_origin is None or self.impulse_extreme is None:
            return
        start_ts = self._impulse_start_ts
        source_bars = (
            [b for b in self._seen_15m_bars if start_ts is None or b.timestamp >= start_ts]
            if self._seen_15m_bars
            else [b for b in self._seen_60m_bars if start_ts is None or b.timestamp >= start_ts]
        )
        impulse_vp = build_volume_profile_from_bars(source_bars)
        if impulse_vp is None:
            self.active_lvns = []
            return
        self.active_lvns = find_impulse_lvns(impulse_vp, self.impulse_origin, self.impulse_extreme)

    def _emit_lvn_alert(self, ts: datetime, price: Decimal, lvn: Decimal) -> SignalEvent:
        self.state = EngineState.LVN_ALERT_LONG
        self._reset_retest_state()
        self.active_lvn = lvn
        is_ext, target_poc = self._is_trend_extension(price)
        return SignalEvent(
            timestamp=_to_taipei(ts),
            symbol=self.symbol,
            event_type=SignalEventType.LVN_ALERT,
            side=TradeSide.LONG,
            price=price,
            orderflow_mode=self.orderflow_mode,
            target_poc=target_poc,
            lvn_price=lvn,
            is_trend_extension=is_ext,
            cvd=self.current_cvd,
            reason="impulse_lvn_retest",
        )

    def on_trade(self, trade: TradePrint) -> list[SignalEvent]:
        """Process one live non-trial trade print in ``TICK_AGGRESSOR`` mode."""
        if trade.is_trial or trade.serial == SESSION_MARKER_SERIAL:
            return []
        self._update_swing_range(trade.price, trade.price)
        big_trade = (
            self._tick_tracker.ingest_trade(trade)
            if self.orderflow_mode == OrderflowMode.TICK_AGGRESSOR
            else None
        )

        if self.state == EngineState.IN_POSITION_LONG:
            return self._check_position_bar(
                trade.timestamp, trade.price, trade.price, trade.price
            )

        events: list[SignalEvent] = []
        if self.state == EngineState.IMBALANCE_LONG:
            sweep_low = (
                min(self._last_imbalance_price, trade.price)
                if self._last_imbalance_price is not None
                else trade.price
            )
            sweep_high = (
                max(self._last_imbalance_price, trade.price)
                if self._last_imbalance_price is not None
                else trade.price
            )
            lvn = self._find_nearby_lvn(sweep_low, sweep_high)
            if lvn is not None:
                events.append(self._emit_lvn_alert(trade.timestamp, trade.price, lvn))
            else:
                self._arm_cleared_lvns(trade.price, armed_at=_to_taipei(trade.timestamp))
                self._last_imbalance_price = trade.price

        if self.state == EngineState.LVN_ALERT_LONG:
            agg = self._tick_tracker.last_aggressor
            if (
                big_trade is not None
                and big_trade.aggressor == AggressorSide.BUY
                and self._retest_delta_acc < 0
            ):
                self._retest_big_trade = big_trade
                self._retest_counter_flow_seen = True
            if agg == AggressorSide.SELL:
                self._retest_delta_acc -= trade.size
            elif agg == AggressorSide.BUY:
                self._retest_delta_acc += trade.size

        return events

    def on_15m_bar(self, bar: CandleBar) -> list[SignalEvent]:
        """Process a completed 15-minute bar for LVN retest and Entry Trigger."""
        self._update_swing_range(bar.low, bar.high)
        self._seen_15m_bars.append(bar)

        bar_big_trade: BigTradeEvent | None = None
        bar_delta = 0
        if self.orderflow_mode == OrderflowMode.BAR_PROXY:
            bar_big_trade = self._bar_proxy_15m.ingest_bar(bar)
            bar_delta = self._bar_proxy_15m.last_delta

        if self.state == EngineState.IN_POSITION_LONG:
            return self._check_position_bar(bar.timestamp, bar.open, bar.high, bar.low)

        events: list[SignalEvent] = []
        if self.state == EngineState.IMBALANCE_LONG:
            lvn = self._find_nearby_lvn(bar.low, bar.high, bar_start=bar.timestamp)
            if lvn is not None:
                events.append(self._emit_lvn_alert(bar.timestamp, bar.close, lvn))
            else:
                self._arm_cleared_lvns(bar.high, armed_at=None)
                self._last_imbalance_price = bar.close

        if self.state == EngineState.LVN_ALERT_LONG and self.active_lvn is not None:
            if self.orderflow_mode == OrderflowMode.BAR_PROXY:
                if (
                    bar_big_trade is not None
                    and bar_big_trade.aggressor == AggressorSide.BUY
                    and self._retest_delta_acc < 0
                ):
                    self._retest_big_trade = bar_big_trade
                    self._retest_counter_flow_seen = True
                self._retest_delta_acc += bar_delta

            if bar.close < self.active_lvn:
                self._retest_big_trade = None
                self._retest_counter_flow_seen = False
                self._retest_delta_acc = 0
                return events

            aligned_flow = (
                bar_delta > 0
                if self.orderflow_mode == OrderflowMode.BAR_PROXY
                else self.current_cvd > 0
            )
            if (
                self._retest_counter_flow_seen
                and self._retest_big_trade is not None
                and aligned_flow
                and is_full_body_confirmation(bar, TradeSide.LONG, self.active_lvn)
            ):
                stop_anchor = min(self._retest_big_trade.price, self.active_lvn)
                stop_price = _safe_step_down(round_to_tick(stop_anchor, "down"), 1)
                is_ext, target_poc = self._is_trend_extension(bar.close)
                retest_swing = (
                    max(self.impulse_extreme, bar.high)
                    if self.impulse_extreme is not None
                    else bar.high
                )
                events.append(
                    SignalEvent(
                        timestamp=_to_taipei(bar.timestamp),
                        symbol=self.symbol,
                        event_type=SignalEventType.ENTRY_TRIGGER,
                        side=TradeSide.LONG,
                        price=bar.close,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=stop_price,
                        target_poc=target_poc,
                        retest_extreme=retest_swing,
                        lvn_price=self.active_lvn,
                        is_trend_extension=is_ext,
                        cvd=self.current_cvd,
                        reason="absorption_big_trade_full_body_long",
                    )
                )
                self._retest_big_trade = None
            return events

        return events

    def on_60m_bar(self, bar: CandleBar) -> list[SignalEvent]:
        """Process a completed 60-minute bar for long-only Direction and Impulse updates."""
        self._update_swing_range(bar.low, bar.high)
        self._seen_60m_bars.append(bar)

        delta_aligned = False
        if self.orderflow_mode == OrderflowMode.BAR_PROXY:
            self._bar_proxy_60m.ingest_bar(bar)
            delta_aligned = self._bar_proxy_60m.last_delta > 0
        else:
            delta_aligned = self.current_cvd > 0

        if self.state == EngineState.IN_POSITION_LONG:
            events = self._check_position_bar(bar.timestamp, bar.open, bar.high, bar.low)
            pos = self.active_position
            if pos is None:
                return events
            bar_date = _to_taipei(bar.timestamp).date()
            if bar_date > pos.entry_date and bar.close < self.weekly_profile.vah:
                exit_ev = self._position_event(
                    bar.timestamp,
                    pos,
                    SignalEventType.BALANCE_RETURN_EXIT,
                    bar.close,
                    "60m_close_below_weekly_vah",
                )
                self.mark_position_closed()
                events.append(exit_ev)
                return events
            self._update_trailing_stop_60m(bar)
            return events

        if (
            self.state == EngineState.BALANCED
            and bar.close > self.weekly_profile.vah
            and delta_aligned
        ):
            self.state = EngineState.IMBALANCE_LONG
            self._impulse_start_ts = bar.timestamp
            self.impulse_origin = min(bar.low, self.weekly_profile.vah)
            self.impulse_extreme = bar.high
            self._recompute_impulse_lvns()
            self._armed_lvns.clear()
            self._last_imbalance_price = bar.close
            self._arm_cleared_lvns(bar.close, armed_at=None)
            is_ext, target_poc = self._is_trend_extension(bar.close)
            return [
                SignalEvent(
                    timestamp=_to_taipei(bar.timestamp),
                    symbol=self.symbol,
                    event_type=SignalEventType.OUT_OF_BALANCE,
                    side=TradeSide.LONG,
                    price=bar.close,
                    orderflow_mode=self.orderflow_mode,
                    target_poc=target_poc,
                    is_trend_extension=is_ext,
                    cvd=self.current_cvd,
                    reason="60m_close_above_weekly_vah_with_positive_delta",
                )
            ]

        if self.state in (EngineState.IMBALANCE_LONG, EngineState.LVN_ALERT_LONG):
            if bar.close < self.weekly_profile.val:
                self._reset_to_balanced()
                return []
            self.impulse_extreme = (
                bar.high if self.impulse_extreme is None else max(self.impulse_extreme, bar.high)
            )
            if self.state == EngineState.IMBALANCE_LONG:
                self._recompute_impulse_lvns()
                active_set = set(self.active_lvns)
                self._armed_lvns = {k: v for k, v in self._armed_lvns.items() if k in active_set}
                self._arm_cleared_lvns(bar.close, armed_at=None)
            return []

        return []
